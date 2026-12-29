// Muse Glimmer 1.5 image encoder. Host FP32 reference, read-only BF16 sidecar.
// The public tower is fixed to the checkpoint. Only the tests use narrower matrices.
//
// CPU speed (W46): linear() and attention() run on a persistent worker pool owned by each Encoder, started on the
// first encode. BANZ_MG_VISION_THREADS sets its size (1 to 64, the caller counts as one); the default is the hardware
// thread count, at most 16. Every output value is computed by one thread in a fixed order, so the result does not
// depend on the thread count. Built with AVX-512F and FMA (-march=native on such a CPU), linear() widens BF16
// weights to FP32 in a 4 row panel and runs a 4 x 6 register tile; attention() runs vector dots, a vector exp and a
// vector value sum. Without them, or with BANZ_MG_VISION_FORCE_SCALAR, the original scalar loops run on the pool,
// value for value the original order. norm(), gelu(), rope(), BF16 rounding, layout and SHA checks are unchanged.
#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>
#if defined(__AVX512F__) && defined(__FMA__) && !defined(BANZ_MG_VISION_FORCE_SCALAR)
#define BANZ_MG_VISION_AVX512 1
#include <immintrin.h>
#else
#define BANZ_MG_VISION_AVX512 0
#endif
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace mg_vision {
using Floats = std::vector<float>;
using Bytes = std::span<const uint8_t>;
namespace fs = std::filesystem;
inline constexpr int layers = 50, patch = 14, temporal = 2, channels = 3, merge = 2;
inline constexpr int patch_dim = temporal * channels * patch * patch;
inline constexpr int side = 32, max_tokens = 4096, lm_dim = 6656;
inline constexpr float eps = 1e-5f, theta = 10000.f;

inline constexpr bool full_attention(int layer) {
    if (layer < 0 || layer >= layers) throw std::out_of_range("vision layer");
    return layer % 4 == 3 || layer == 49;
}

struct Grid {
    int h, w; // unmerged patches
    int count() const {
        if (h <= 0 || w <= 0 || h % merge || w % merge ||
            int64_t(h)*w > max_tokens*merge*merge)
            throw std::invalid_argument("expected even patch grid with 1..4096 merged tokens");
        return h*w;
    }
};

// Return a patch grid. Convert to RGB and resize to (h*14, w*14) with
// antialiased Lanczos (PIL resample=1) before calling patchify_rgb8.
inline Grid resize_grid(int height, int width) {
    if (height <= 0 || width <= 0) throw std::invalid_argument("empty image");
    double h = height / 28., w = width / 28., ratio = w/h;
    if (h*w > max_tokens) {
        h = std::sqrt(max_tokens/ratio);
        w = h*ratio;
    }
    Grid best{0, 0};
    double error = std::numeric_limits<double>::infinity();
    for (double i : {std::floor(h), std::ceil(h)})
        for (double j : {std::floor(w), std::ceil(w)}) {
            if (i < 1 || j < 1 || i*j > max_tokens) continue;
            const double e = std::abs(i/j - double(height)/width);
            if (e < error) {
                error = e;
                best = {2*int(i), 2*int(j)};
            }
        }
    if (!best.h) throw std::invalid_argument("aspect ratio exceeds image token budget");
    return best;
}

inline Floats patchify_rgb8(Bytes rgb, Grid g) {
    const int n = g.count();
    if (rgb.size() != size_t(n)*patch*patch*channels)
        throw std::invalid_argument("wrong RGB8 buffer length");
    Floats out(size_t(n)*patch_dim);
    size_t dst = 0;
    for (int p = 0; p < n; ++p)
        for (int t = 0; t < temporal; ++t)
            for (int c = 0; c < channels; ++c)
                for (int y = 0; y < patch; ++y)
                    for (int x = 0; x < patch; ++x) {
                        int row = (p/g.w)*patch+y, col = (p%g.w)*patch+x;
                        out[dst++] = (rgb[(row*g.w*patch+col)*3+c]/255.f - .5f)/.5f;
                    }
    return out;
}

inline float from_bf16(uint16_t v) { return std::bit_cast<float>(uint32_t(v)<<16); }
inline uint16_t to_bf16(float v) {
    uint32_t b = std::bit_cast<uint32_t>(v);
    return uint16_t((b + 0x7fffu + ((b>>16)&1u)) >> 16);
}

namespace detail {
inline void require(bool ok, const std::string& message) {
    if (!ok) throw std::runtime_error(message);
}

inline unsigned default_threads() {
    return std::min(16u, std::max(1u, std::thread::hardware_concurrency()));
}

// BANZ_MG_VISION_THREADS: unset or empty for the default, else a whole number clamped to [1, 64].
inline unsigned threads_from_env() {
    const char* raw = std::getenv("BANZ_MG_VISION_THREADS");
    if (raw == nullptr || *raw == '\0') return default_threads();
    char* end = nullptr;
    const long value = std::strtol(raw, &end, 10);
    if (end == raw || *end != '\0') {
        std::fprintf(stderr, "[WARN] BANZ_MG_VISION_THREADS=%s is not a whole number; using %u threads\n",
                     raw, default_threads());
        return default_threads();
    }
    return unsigned(std::clamp(value, 1L, 64L));
}

// A fixed set of worker threads, started by the first parallel run and joined by the destructor. run() hands out
// task numbers from one counter and returns when every task is done; the calling thread works too. Runs from
// several threads take turns; a run from inside a task (or with one thread) runs inline.
class Pool {
public:
    explicit Pool(unsigned threads) : size_(std::clamp(threads, 1u, 64u)) {}
    Pool(const Pool&) = delete;
    Pool& operator=(const Pool&) = delete;
    ~Pool() {
        {
            const std::lock_guard<std::mutex> lock(mu_);
            stop_ = true;
        }
        wake_.notify_all();
        for (std::thread& worker : workers_) worker.join();
    }
    unsigned size() const noexcept { return size_; }

    template <class F>
    void run(size_t tasks, F&& f) {
        if (tasks == 0) return;
        if (tasks == 1 || size_ == 1 || in_task()) return run_inline(tasks, f);
        using Fn = std::remove_reference_t<F>;
        Job job;
        job.ctx = const_cast<void*>(static_cast<const void*>(std::addressof(f)));
        job.call = [](void* ctx, size_t task) { (*static_cast<Fn*>(ctx))(task); };
        job.total = tasks;
        const std::lock_guard<std::mutex> turn(turn_mu_);
        start_workers();
        dispatch(job);
    }

private:
    struct Job {
        void* ctx = nullptr;
        void (*call)(void*, size_t) = nullptr;
        size_t total = 0;
        std::atomic<size_t> next{0};
        std::atomic<bool> failed{false};
        std::exception_ptr error;  // written once, by the thread that set `failed`
    };

    static bool& in_task_flag() noexcept {
        thread_local bool flag = false;
        return flag;
    }
    static bool in_task() noexcept { return in_task_flag(); }
    struct InTask {
        bool before = in_task_flag();
        InTask() { in_task_flag() = true; }
        ~InTask() { in_task_flag() = before; }
    };

    template <class F>
    static void run_inline(size_t tasks, F& f) {
        const InTask guard;
        for (size_t task = 0; task < tasks; ++task) f(task);
    }

    static void drain(Job& job) noexcept {
        const InTask guard;
        for (size_t task = job.next.fetch_add(1); task < job.total; task = job.next.fetch_add(1)) {
            if (job.failed.load(std::memory_order_relaxed)) break;
            try {
                job.call(job.ctx, task);
            } catch (...) {
                if (!job.failed.exchange(true)) job.error = std::current_exception();
            }
        }
    }

    void start_workers() {
        if (!workers_.empty()) return;
        uint64_t seen = 0;
        {
            const std::lock_guard<std::mutex> lock(mu_);
            seen = generation_;
        }
        workers_.reserve(size_ - 1);
        for (unsigned i = 1; i < size_; ++i) {
            try {
                workers_.emplace_back([this, seen] { work(seen); });
            } catch (const std::exception& e) {
                std::fprintf(stderr, "[WARN] vision pool: thread %u of %u failed to start (%s)\n", i, size_, e.what());
                break;
            }
        }
    }

    void dispatch(Job& job) {
        {
            const std::lock_guard<std::mutex> lock(mu_);
            job_ = &job;
            busy_ = unsigned(workers_.size());
            ++generation_;
        }
        wake_.notify_all();
        drain(job);
        std::unique_lock<std::mutex> lock(mu_);
        done_.wait(lock, [this] { return busy_ == 0; });
        job_ = nullptr;
        lock.unlock();
        if (job.error) std::rethrow_exception(job.error);
    }

    void work(uint64_t seen) {
        std::unique_lock<std::mutex> lock(mu_);
        for (;;) {
            wake_.wait(lock, [&] { return stop_ || generation_ != seen; });
            if (stop_) return;
            seen = generation_;
            Job* job = job_;
            lock.unlock();
            drain(*job);
            lock.lock();
            if (--busy_ == 0) done_.notify_one();
        }
    }

    const unsigned size_;
    std::mutex turn_mu_;  // one run at a time
    std::mutex mu_;
    std::condition_variable wake_, done_;
    std::vector<std::thread> workers_;
    Job* job_ = nullptr;
    unsigned busy_ = 0;
    uint64_t generation_ = 0;
    bool stop_ = false;
};

// SHA-256, FIPS 180-4. Process the mapping directly, copying only the tail.
inline std::string sha256(Bytes bytes) {
    constexpr uint32_t k[] = {
        0x428a2f98,0x71374491,0xb5c0fbcf,0xe9b5dba5,0x3956c25b,0x59f111f1,0x923f82a4,0xab1c5ed5,
        0xd807aa98,0x12835b01,0x243185be,0x550c7dc3,0x72be5d74,0x80deb1fe,0x9bdc06a7,0xc19bf174,
        0xe49b69c1,0xefbe4786,0x0fc19dc6,0x240ca1cc,0x2de92c6f,0x4a7484aa,0x5cb0a9dc,0x76f988da,
        0x983e5152,0xa831c66d,0xb00327c8,0xbf597fc7,0xc6e00bf3,0xd5a79147,0x06ca6351,0x14292967,
        0x27b70a85,0x2e1b2138,0x4d2c6dfc,0x53380d13,0x650a7354,0x766a0abb,0x81c2c92e,0x92722c85,
        0xa2bfe8a1,0xa81a664b,0xc24b8b70,0xc76c51a3,0xd192e819,0xd6990624,0xf40e3585,0x106aa070,
        0x19a4c116,0x1e376c08,0x2748774c,0x34b0bcb5,0x391c0cb3,0x4ed8aa4a,0x5b9cca4f,0x682e6ff3,
        0x748f82ee,0x78a5636f,0x84c87814,0x8cc70208,0x90befffa,0xa4506ceb,0xbef9a3f7,0xc67178f2};
    std::array<uint32_t,8> state{0x6a09e667,0xbb67ae85,0x3c6ef372,0xa54ff53a,
                                 0x510e527f,0x9b05688c,0x1f83d9ab,0x5be0cd19};
    auto block = [&](const uint8_t* src) {
        using std::rotr;
        uint32_t w[64];
        for (int i = 0; i < 16; ++i, src += 4)
            w[i] = uint32_t(src[0])<<24 | uint32_t(src[1])<<16 | uint32_t(src[2])<<8 | src[3];
        for (int i = 16; i < 64; ++i) {
            uint32_t x = w[i-15], y = w[i-2];
            w[i] = w[i-16] + (rotr(x,7)^rotr(x,18)^(x>>3)) +
                   w[i-7] + (rotr(y,17)^rotr(y,19)^(y>>10));
        }
        auto [a,b,c,d,e,f,g,h] = state;
        for (int i = 0; i < 64; ++i) {
            uint32_t t = h + (rotr(e,6)^rotr(e,11)^rotr(e,25)) + ((e&f)^(~e&g)) + k[i]+w[i];
            uint32_t u = (rotr(a,2)^rotr(a,13)^rotr(a,22)) + ((a&b)^(a&c)^(b&c));
            h=g; g=f; f=e; e=d+t; d=c; c=b; b=a; a=t+u;
        }
        const uint32_t v[]{a,b,c,d,e,f,g,h};
        for (int i = 0; i < 8; ++i) state[i] += v[i];
    };
    size_t n = bytes.size(), rem = n%64;
    for (size_t i = 0; i < n-rem; i += 64) block(bytes.data()+i);
    uint8_t tail[128]{};
    if (rem) std::memcpy(tail, bytes.data()+n-rem, rem);
    tail[rem] = 128;
    int len = rem < 56 ? 64 : 128;
    for (int i = 0; i < 8; ++i) tail[len-1-i] = uint8_t((uint64_t(n)*8)>>(8*i));
    block(tail);
    if (len == 128) block(tail+64);
    std::string result;
    for (uint32_t word : state)
        for (int shift = 28; shift >= 0; shift -= 4)
            result += "0123456789abcdef"[(word >> shift)&15];
    return result;
}

inline std::string sha256(std::string_view str) {
    return sha256(Bytes(reinterpret_cast<const uint8_t*>(str.data()), str.size()));
}

class Mapping {
    Bytes data_;
public:
    Mapping(const Mapping&) = delete;
    Mapping& operator=(const Mapping&) = delete;
    Mapping(const fs::path& path, size_t expected) {
#ifdef _WIN32
        HANDLE file = CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
                                  OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        require(file != INVALID_HANDLE_VALUE, "cannot open weights.bf16");
        LARGE_INTEGER size{};
        bool valid = GetFileSizeEx(file, &size) && size.QuadPart == int64_t(expected);
        HANDLE map = valid ? CreateFileMappingW(file, nullptr, PAGE_READONLY, 0, 0, nullptr) : nullptr;
        CloseHandle(file);
        require(map != nullptr, "invalid weights.bf16 size or mapping");
        auto ptr = static_cast<const uint8_t*>(MapViewOfFile(map, FILE_MAP_READ, 0, 0, expected));
        CloseHandle(map);
        require(ptr != nullptr, "MapViewOfFile failed");
#else
        int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
        require(fd >= 0, "cannot open weights.bf16");
        struct stat st{};
        bool valid = !::fstat(fd, &st) && S_ISREG(st.st_mode) && st.st_size == int64_t(expected);
        void* mapped = valid ? ::mmap(nullptr, expected, PROT_READ, MAP_PRIVATE, fd, 0) : MAP_FAILED;
        ::close(fd);
        require(mapped != MAP_FAILED, "invalid weights.bf16 size or mapping");
        auto ptr = static_cast<const uint8_t*>(mapped);
#endif
        data_ = Bytes(ptr, expected);
    }
    ~Mapping() {
#ifdef _WIN32
        UnmapViewOfFile(data_.data());
#else
        ::munmap(const_cast<uint8_t*>(data_.data()), data_.size());
#endif
    }
    Bytes bytes() const { return data_; }
};

struct Tensor {
    size_t offset;
    int rows, cols;
    std::string source;
    size_t count() const { return size_t(rows)*cols; }
};

template<int D, int Heads, int Inter, int Adapter>
struct Layout {
    static_assert(sizeof(size_t) >= 8 && D > 0 && Heads > 0 && D%(4*Heads) == 0);
    static constexpr int dim = D, heads = Heads, inter = Inter, adapter = Adapter;
    std::map<std::string, Tensor> tensors;
    size_t size = 0;
    std::string cfg, manifest, names;
    Layout() {
        using std::to_string;
        cfg = "model_type=muse_glimmer_vision\nlayers=50\ndim="+to_string(D)+
            "\nheads="+to_string(Heads)+"\ninter="+to_string(Inter)+
            "\npatch=14\nchannels=3\npatch_temporal=2\nmerge=2\nlm_dim=6656\nadapter_dim="+
            to_string(Adapter)+"\nout_hidden_size="+to_string(4*D)+
            "\npos_emb_height=32\npos_emb_width=32\nmax_position_embeddings=1024\n"
            "use_ij_pos_encoding=1\nrope_theta=10000\neps=1e-05\nnorm=layer_norm\n"
            "mlp=gelu\nwindow_patches=32\nlayer_types=";
        for (int i = 0; i < layers; ++i) {
            if (i) cfg += ',';
            cfg += full_attention(i) ? "full_attention" : "window_attention";
        }
        cfg += "\nmax_image_tokens=4096\nvideo_compression_ratio=4\n";
        auto add = [&](std::string name, std::string src, int rows, int cols = 1) {
            tensors.emplace(name, Tensor{0, rows, cols, "model.vision_"+src});
        };
        auto affine = [&](std::string key, std::string src, int rows, int cols = 1) {
            add(key+".w", "tower."+src+".weight", rows, cols);
            add(key+".b", "tower."+src+".bias", rows);
        };
        add("patch.w", "tower.patch_embedder.patch_embedding.weight", D, patch_dim);
        add("pos.w", "tower.patch_embedder.position_embedding_table.weight", side*side, D);
        affine("pre", "ln_pre", D);
        affine("post", "ln_post", D);
        for (int i = 0; i < layers; ++i) {
            auto p = "blk."+to_string(i)+".", s = "layers."+to_string(i)+".";
            affine(p+"n1", s+"norm1", D);
            affine(p+"n2", s+"norm2", D);
            for (char c : std::string("qkv")) affine(p+c, s+"attn."+c+"_proj", D, D);
            affine(p+"o", s+"attn.proj", D, D);
            affine(p+"fc1", s+"mlp.fc1", Inter, D);
            affine(p+"fc2", s+"mlp.fc2", D, Inter);
        }
        add("adapter.fc1.w", "adapter.fc1.weight", Adapter, 4*D);
        add("adapter.fc2.w", "adapter.fc2.weight", Adapter, Adapter);
        add("projection.w", "projection.weight", lm_dim, Adapter);
        for (auto& [key, t] : tensors) {
            t.offset = (size + 255) & ~size_t(255);
            size = t.offset + 2*t.count();
            manifest += key+"\t"+to_string(t.offset/2)+"\t"+to_string(t.count())+"\t"+to_string(t.rows);
            if (t.cols != 1) manifest += ","+to_string(t.cols);
            manifest += '\n';
            names += key+"\t"+t.source+"\n";
        }
    }
};

inline void check_text(const fs::path& file, const std::string& expected) {
    std::ifstream in(file, std::ios::binary);
    std::string actual(expected.size(), '\0');
    require(in.read(actual.data(), std::streamsize(actual.size())) &&
            in.peek() == std::char_traits<char>::eof() && !in.bad() && actual == expected,
            "invalid or missing "+file.filename().string());
}

template<class L>
inline std::string checksums(const L& layout, Bytes data) {
    return sha256(data)+"  weights.bf16\n"+sha256(layout.manifest)+"  manifest.tsv\n"+
           sha256(layout.names)+"  source_names.tsv\n"+sha256(layout.cfg)+"  vit.cfg\n";
}

struct Weight {
    Bytes data;
    int rows, cols;
    float operator[](size_t i) const {
        return from_bf16(uint16_t(data[2*i]) | uint16_t(data[2*i+1])<<8);
    }
};

template<class L>
class Weights {
    L layout_;
    std::unique_ptr<Mapping> map_;
public:
    explicit Weights(const fs::path& dir) {
        // Compare the complete canonical files before using any offsets. No
        // user-provided size, path or numeric string enters allocation arithmetic.
        check_text(dir/"vit.cfg", layout_.cfg);
        check_text(dir/"manifest.tsv", layout_.manifest);
        check_text(dir/"source_names.tsv", layout_.names);
        map_ = std::make_unique<Mapping>(dir/"weights.bf16", layout_.size);
        check_text(dir/"SHA256SUMS", checksums(layout_, map_->bytes()));
    }
    Weight get(const std::string& name) const {
        const auto& t = layout_.tensors.at(name);
        return {map_->bytes().subspan(t.offset, 2*t.count()), t.rows, t.cols};
    }
};

inline void gelu(std::span<float> x) {
    for (float& v : x) v = .5f*v*(1.f+std::erf(v/std::sqrt(2.f)));
}

inline void gelu(Floats& x) { gelu(std::span<float>(x)); }

// The same per value formula, split over the pool.
inline void gelu(Pool& pool, Floats& x) {
    constexpr size_t chunk = size_t(1) << 14;
    pool.run((x.size() + chunk - 1)/chunk, [&](size_t c) {
        gelu(std::span<float>(x).subspan(c*chunk, std::min(chunk, x.size() - c*chunk)));
    });
}

// One linear layer: out[p, j] = dot(x[p], w[j]) + bias[j], x [n, cols] FP32, w [rows, cols] BF16, out [n, rows].
#if BANZ_MG_VISION_AVX512
inline constexpr int kTileRows = 4, kTileTokens = 6, kRowBlock = 32;

// 16 BF16 values widened to FP32: the 16 bits become the high half, as in from_bf16.
inline __m512 widen_bf16x16(const uint8_t* src) {
    const __m256i raw = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src));
    return _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(raw), 16));
}

inline int panel_stride(int cols) { return (cols + 15) & ~15; }

// Rows [r, r + count) of w as FP32, kTileRows rows of panel_stride(cols); missing rows and the column tail are zero.
inline void widen_panel(const Weight& w, int r, int count, float* panel) {
    const int stride = panel_stride(w.cols), full = w.cols & ~15;
    for (int i = 0; i < kTileRows; ++i) {
        float* dst = panel + size_t(i)*stride;
        if (i >= count) {
            std::fill(dst, dst + stride, 0.f);
            continue;
        }
        const size_t base = size_t(r + i)*w.cols;
        for (int a = 0; a < full; a += 16) _mm512_storeu_ps(dst + a, widen_bf16x16(w.data.data() + 2*(base + a)));
        for (int a = full; a < w.cols; ++a) dst[a] = w[base + a];
        std::fill(dst + w.cols, dst + stride, 0.f);
    }
}

// One 16 column step of the tile: every accumulator takes one FMA. The tail step reads x under a mask.
template <int T, bool Tail>
inline void fma_chunk(const float* w, int stride, const float* x, int cols, __mmask16 mask,
                      __m512 (&acc)[kTileRows][T]) {
    __m512 wv[kTileRows];
    for (int i = 0; i < kTileRows; ++i) wv[i] = _mm512_loadu_ps(w + size_t(i)*stride);
    for (int t = 0; t < T; ++t) {
        __m512 xv;
        if constexpr (Tail) xv = _mm512_maskz_loadu_ps(mask, x + size_t(t)*cols);
        else xv = _mm512_loadu_ps(x + size_t(t)*cols);
        for (int i = 0; i < kTileRows; ++i) acc[i][t] = _mm512_fmadd_ps(wv[i], xv, acc[i][t]);
    }
}

// kTileRows x T dots of the panel with T token rows. Each dot runs the same steps whatever the tile shape, so a
// value never depends on its tile or thread.
template <int T>
inline void micro_tile(const float* panel, const float* x, int cols, float (&sums)[kTileRows][kTileTokens]) {
    const int stride = panel_stride(cols), full = cols & ~15;
    __m512 acc[kTileRows][T];
    for (auto& row : acc)
        for (auto& v : row) v = _mm512_setzero_ps();
    for (int a = 0; a < full; a += 16) fma_chunk<T, false>(panel + a, stride, x + a, cols, 0, acc);
    if (full < cols) {
        const auto mask = __mmask16((1u << (cols - full)) - 1u);
        fma_chunk<T, true>(panel + full, stride, x + full, cols, mask, acc);
    }
    for (int i = 0; i < kTileRows; ++i)
        for (int t = 0; t < T; ++t) sums[i][t] = _mm512_reduce_add_ps(acc[i][t]);
}

inline void run_tile(int tokens, const float* panel, const float* x, int cols, float (&sums)[kTileRows][kTileTokens]) {
    switch (tokens) {
        case 1: return micro_tile<1>(panel, x, cols, sums);
        case 2: return micro_tile<2>(panel, x, cols, sums);
        case 3: return micro_tile<3>(panel, x, cols, sums);
        case 4: return micro_tile<4>(panel, x, cols, sums);
        case 5: return micro_tile<5>(panel, x, cols, sums);
        default: return micro_tile<6>(panel, x, cols, sums);
    }
}

struct LinearBlock {
    int r0, r1;     // weight rows
    size_t p0, p1;  // tokens
};

inline void store_tile(const float (&sums)[kTileRows][kTileTokens], const Weight* b, float* out, int rows,
                       int r, int count, size_t p, int tokens) {
    for (int i = 0; i < count; ++i) {
        const float offset = b != nullptr ? (*b)[size_t(r + i)] : 0.f;
        for (int t = 0; t < tokens; ++t) out[(p + t)*rows + r + i] = sums[i][t] + offset;
    }
}

// A block of weight rows against a block of tokens: each 4 row panel is widened once, then swept over the tokens.
inline void linear_block(const Weight& w, const Weight* b, const float* x, float* out, const LinearBlock& blk) {
    thread_local std::vector<float> panel;
    panel.resize(size_t(kTileRows)*panel_stride(w.cols));
    float sums[kTileRows][kTileTokens];
    for (int r = blk.r0; r < blk.r1; r += kTileRows) {
        const int count = std::min(kTileRows, blk.r1 - r);
        widen_panel(w, r, count, panel.data());
        for (size_t p = blk.p0; p < blk.p1; p += kTileTokens) {
            const int tokens = int(std::min<size_t>(kTileTokens, blk.p1 - p));
            run_tile(tokens, panel.data(), x + p*size_t(w.cols), w.cols, sums);
            store_tile(sums, b, out, w.rows, r, count, p, tokens);
        }
    }
}

// Tokens per block: about 1 MiB of FP32 input, a whole number of tiles.
inline size_t linear_token_block(int cols) {
    const int tokens = (1 << 20)/(4*cols)/kTileTokens*kTileTokens;
    return size_t(std::clamp(tokens, 4*kTileTokens, 16*kTileTokens));
}

inline void linear_parallel(Pool& pool, const Weight& w, const Weight* b, std::span<const float> x, size_t n,
                            float* out) {
    const size_t tb = linear_token_block(w.cols);
    const size_t row_blocks = (size_t(w.rows) + kRowBlock - 1)/kRowBlock, token_blocks = (n + tb - 1)/tb;
    pool.run(row_blocks*token_blocks, [&](size_t task) {
        const size_t r = task % row_blocks, t = task / row_blocks;
        const LinearBlock blk{int(r)*kRowBlock, std::min(w.rows, int(r + 1)*kRowBlock), t*tb, std::min(n, (t + 1)*tb)};
        linear_block(w, b, x.data(), out, blk);
    });
}
#else
// The original loop for weight rows [r0, r1): each value is the dot over the columns in order, then the bias.
inline void linear_rows(const Weight& w, const Weight* b, std::span<const float> x, size_t n, float* out,
                        int r0, int r1) {
    thread_local Floats row;
    row.resize(size_t(w.cols));
    for (int j = r0; j < r1; ++j) {
        for (int a = 0; a < w.cols; ++a) row[a] = w[size_t(j)*w.cols+a];
        const float offset = b != nullptr ? (*b)[size_t(j)] : 0.f;
        for (size_t p = 0; p < n; ++p) {
            const float* in = x.data()+p*w.cols;
            float dot = 0;
            for (int a = 0; a < w.cols; ++a) dot += in[a]*row[a];
            out[p*w.rows+j] = dot+offset;
        }
    }
}

inline void linear_parallel(Pool& pool, const Weight& w, const Weight* b, std::span<const float> x, size_t n,
                            float* out) {
    const int per = std::max(1, (w.rows + int(pool.size())*4 - 1)/(int(pool.size())*4));
    pool.run(size_t((w.rows + per - 1)/per), [&](size_t task) {
        const int r0 = int(task)*per;
        linear_rows(w, b, x, n, out, r0, std::min(w.rows, r0 + per));
    });
}
#endif

inline void residual(Floats& x, const Floats& delta) {
    require(x.size() == delta.size(), "residual width");
    for (size_t i = 0; i < x.size(); ++i) x[i] += delta[i];
}

inline void rms_norm(Floats& x) {
    for (size_t i = 0; i < x.size(); i += lm_dim) {
        float sum = 0;
        for (int j = 0; j < lm_dim; ++j) sum += x[i+j]*x[i+j];
        float scale = 1.f/std::sqrt(sum/lm_dim+eps);
        for (int j = 0; j < lm_dim; ++j) x[i+j] *= scale;
    }
}

inline void rope(std::span<float> head, int row, int col) {
    // The model flips (i,j) and adds one before axial split-half rotation.
    const int q = int(head.size())/4;
    for (int i = 0; i < 2*q; ++i) {
        float angle = float(1+(i < q ? col : row))*std::pow(theta, -float(i%q)/q);
        float c = std::cos(angle), s = std::sin(angle);
        float x = head[i], y = head[i+2*q];
        head[i] = x*c-y*s;
        head[i+2*q] = y*c+x*s;
    }
}

struct Windows {
    std::vector<int> order, ends;
    explicit Windows(Grid grid) {
        order.reserve(grid.count());
        for (int y = 0; y < grid.h; y += side)
            for (int x = 0; x < grid.w; x += side) {
                for (int i = y; i < std::min(y+side,grid.h); ++i)
                    for (int j = x; j < std::min(x+side,grid.w); ++j)
                        order.push_back(i*grid.w+j);
                ends.push_back(int(order.size()));
            }
    }
};

// One attention task: queries [t0, t1) (window order) of head offset h against keys [first, last).
struct AttnTask {
    int t0, t1, first, last, h;
};

// The tensors of one attention call. Each (query, head) writes only its own head span of `out`.
struct AttnView {
    const float* q;
    const float* k;
    const float* v;
    const int* order;
    float* out;
    float scale;
};

inline constexpr int kQueryChunk = 64;

inline std::vector<AttnTask> attention_tasks(const Windows& win, int n, bool full, int dim, int head) {
    std::vector<AttnTask> tasks;
    int begin = 0;
    for (int end : win.ends) {
        const int first = full ? 0 : begin, last = full ? n : end;
        for (int h = 0; h < dim; h += head)
            for (int t = begin; t < end; t += kQueryChunk) tasks.push_back({t, std::min(end, t + kQueryChunk), first, last, h});
        begin = end;
    }
    return tasks;
}

// rope() of every token and head of q and k, split over the pool by tokens.
template <int D, int Head>
void rope_all(Pool& pool, Floats& q, Floats& k, Grid g) {
    const int n = g.count();
    constexpr int chunk = 64;
    pool.run(size_t((n + chunk - 1)/chunk), [&](size_t c) {
        const int last = std::min(n, int(c + 1)*chunk);
        for (int p = int(c)*chunk; p < last; ++p)
            for (int h = 0; h < D; h += Head) {
                rope({q.data()+p*D+h, Head}, p/g.w, p%g.w);
                rope({k.data()+p*D+h, Head}, p/g.w, p%g.w);
            }
    });
}

#if BANZ_MG_VISION_AVX512
inline constexpr int kAttnQueries = 4, kKeyBlock = 32;
template <int Head> inline constexpr int kChunks = (Head + 15)/16;
template <int Head> inline constexpr __mmask16 kLastMask =
    Head % 16 ? __mmask16((1u << (Head % 16)) - 1u) : __mmask16(0xFFFF);
// Queries per value sum pass, so the accumulators stay in the 32 vector registers.
template <int Head> inline constexpr int kSumQueries = kChunks<Head> <= 6 ? 4 : (kChunks<Head> <= 10 ? 2 : 1);

// exp(x) for x <= 0 (Cephes expf polynomial, about 1 ulp); exp(0) is exactly 1 and very small results go to zero.
inline __m512 exp512(__m512 x) {
    x = _mm512_max_ps(x, _mm512_set1_ps(-103.f));
    const __m512 fx = _mm512_roundscale_ps(_mm512_mul_ps(x, _mm512_set1_ps(1.44269504088896341f)),
                                           _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m512 r = _mm512_fnmadd_ps(fx, _mm512_set1_ps(0.693359375f), x);
    r = _mm512_fnmadd_ps(fx, _mm512_set1_ps(-2.12194440e-4f), r);
    __m512 y = _mm512_set1_ps(1.9875691500e-4f);
    y = _mm512_fmadd_ps(y, r, _mm512_set1_ps(1.3981999507e-3f));
    y = _mm512_fmadd_ps(y, r, _mm512_set1_ps(8.3334519073e-3f));
    y = _mm512_fmadd_ps(y, r, _mm512_set1_ps(4.1665795894e-2f));
    y = _mm512_fmadd_ps(y, r, _mm512_set1_ps(1.6666665459e-1f));
    y = _mm512_fmadd_ps(y, r, _mm512_set1_ps(5.0000001201e-1f));
    y = _mm512_fmadd_ps(y, _mm512_mul_ps(r, r), _mm512_add_ps(r, _mm512_set1_ps(1.f)));
    return _mm512_scalef_ps(y, fx);
}

// The task's keys of one head in window order, transposed: kt[a*stride + j]; the padding keys are zero.
template <int D, int Head>
void gather_keys(const AttnView& view, const AttnTask& job, int stride, float* kt) {
    const int m = job.last - job.first;
    for (int a = 0; a < Head; ++a) std::fill(kt + size_t(a)*stride + m, kt + size_t(a + 1)*stride, 0.f);
    for (int j = 0; j < m; ++j) {
        const float* key = view.k + size_t(view.order[job.first + j])*D + job.h;
        for (int a = 0; a < Head; ++a) kt[size_t(a)*stride + j] = key[a];
    }
}

// s[i*stride + j] = scale * dot(query i, key j) over the head in order, for kAttnQueries queries and 32 keys a pass.
template <int Head>
void score_block(const float* const* qrows, const float* kt, int stride, float scale, float* s) {
    const __m512 sc = _mm512_set1_ps(scale);
    for (int j = 0; j < stride; j += kKeyBlock) {
        __m512 acc[kAttnQueries][2];
        for (auto& row : acc) row[0] = row[1] = _mm512_setzero_ps();
        for (int a = 0; a < Head; ++a) {
            const __m512 k0 = _mm512_loadu_ps(kt + size_t(a)*stride + j);
            const __m512 k1 = _mm512_loadu_ps(kt + size_t(a)*stride + j + 16);
            for (int i = 0; i < kAttnQueries; ++i) {
                const __m512 qa = _mm512_set1_ps(qrows[i][a]);
                acc[i][0] = _mm512_fmadd_ps(qa, k0, acc[i][0]);
                acc[i][1] = _mm512_fmadd_ps(qa, k1, acc[i][1]);
            }
        }
        for (int i = 0; i < kAttnQueries; ++i) {
            _mm512_storeu_ps(s + size_t(i)*stride + j, _mm512_mul_ps(acc[i][0], sc));
            _mm512_storeu_ps(s + size_t(i)*stride + j + 16, _mm512_mul_ps(acc[i][1], sc));
        }
    }
}

// s[0, m) becomes exp(s - max); returns their sum. Lanes past m are zeroed in the last 16 lane step.
inline float exp_row(float* s, int m) {
    const int full = m & ~15;
    const auto tail = __mmask16((1u << (m - full)) - 1u);
    __m512 peak = _mm512_set1_ps(-std::numeric_limits<float>::infinity());
    for (int j = 0; j < full; j += 16) peak = _mm512_max_ps(peak, _mm512_loadu_ps(s + j));
    if (tail) peak = _mm512_mask_max_ps(peak, tail, peak, _mm512_loadu_ps(s + full));
    const __m512 top = _mm512_set1_ps(_mm512_reduce_max_ps(peak));
    __m512 sum = _mm512_setzero_ps();
    for (int j = 0; j < full; j += 16) {
        const __m512 e = exp512(_mm512_sub_ps(_mm512_loadu_ps(s + j), top));
        _mm512_storeu_ps(s + j, e);
        sum = _mm512_add_ps(sum, e);
    }
    if (tail) {
        const __m512 e = _mm512_maskz_mov_ps(tail, exp512(_mm512_sub_ps(_mm512_loadu_ps(s + full), top)));
        _mm512_storeu_ps(s + full, e);
        sum = _mm512_add_ps(sum, e);
    }
    return _mm512_reduce_add_ps(sum);
}

// Each score row becomes its probabilities, score / sum as in the original.
inline void softmax_rows(float* s, int m, int stride) {
    for (int i = 0; i < kAttnQueries; ++i) {
        float* row = s + size_t(i)*stride;
        const __m512 sum = _mm512_set1_ps(exp_row(row, m));
        for (int j = 0; j < stride; j += 16) _mm512_storeu_ps(row + j, _mm512_div_ps(_mm512_loadu_ps(row + j), sum));
    }
}

// dst[i][a] = sum over keys j in window order of p[i][j] * v[j][a], for Q queries.
template <int D, int Head, int Q>
void value_sum(const AttnView& view, const AttnTask& job, const float* p, int stride, float* const* dsts) {
    constexpr int C = kChunks<Head>;
    __m512 acc[Q][C];
    for (auto& row : acc)
        for (auto& v : row) v = _mm512_setzero_ps();
    const int m = job.last - job.first;
    for (int j = 0; j < m; ++j) {
        const float* val = view.v + size_t(view.order[job.first + j])*D + job.h;
        __m512 vv[C];
        for (int c = 0; c < C; ++c) vv[c] = _mm512_maskz_loadu_ps(c == C - 1 ? kLastMask<Head> : __mmask16(0xFFFF), val + 16*c);
        for (int i = 0; i < Q; ++i) {
            const __m512 pij = _mm512_set1_ps(p[size_t(i)*stride + j]);
            for (int c = 0; c < C; ++c) acc[i][c] = _mm512_fmadd_ps(pij, vv[c], acc[i][c]);
        }
    }
    for (int i = 0; i < Q; ++i)
        for (int c = 0; c < C; ++c)
            _mm512_mask_storeu_ps(dsts[i] + 16*c, c == C - 1 ? kLastMask<Head> : __mmask16(0xFFFF), acc[i][c]);
}

// One task with per thread scratch: keys gathered once, then 4 queries a pass. A short last pass repeats its last
// query and writes the extra rows to `sink`.
template <int D, int Head>
void attend(const AttnView& view, const AttnTask& job, size_t) {
    constexpr int Q = kSumQueries<Head>;
    const int m = job.last - job.first, stride = (m + kKeyBlock - 1)/kKeyBlock*kKeyBlock;
    thread_local std::vector<float> kt, s, sink;
    kt.resize(size_t(Head)*stride);
    s.resize(size_t(kAttnQueries)*stride);
    sink.resize(size_t(kChunks<Head>)*16);
    gather_keys<D, Head>(view, job, stride, kt.data());
    for (int t = job.t0; t < job.t1; t += kAttnQueries) {
        const float* qrows[kAttnQueries];
        float* dsts[kAttnQueries];
        for (int i = 0; i < kAttnQueries; ++i) {
            const bool real = t + i < job.t1;
            const size_t at = size_t(view.order[real ? t + i : job.t1 - 1])*D + job.h;
            qrows[i] = view.q + at;
            dsts[i] = real ? view.out + at : sink.data();
        }
        score_block<Head>(qrows, kt.data(), stride, view.scale, s.data());
        softmax_rows(s.data(), m, stride);
        for (int i = 0; i < kAttnQueries; i += Q) value_sum<D, Head, Q>(view, job, s.data() + size_t(i)*stride, stride, dsts + i);
    }
}
#else
// The original per (token, head) loop: dot over the head, softmax over keys in window order, then the value sum.
template <int D, int Head>
void attend_row(const AttnView& view, const AttnTask& job, int t, float* scores) {
    const int dst = view.order[t]*D + job.h;
    float peak = -std::numeric_limits<float>::infinity();
    for (int j = job.first; j < job.last; ++j) {
        const int src = view.order[j]*D + job.h;
        float dot = 0;
        for (int a = 0; a < Head; ++a) dot += view.q[dst+a]*view.k[src+a];
        scores[j] = dot*view.scale;
        peak = std::max(peak, scores[j]);
    }
    float sum = 0;
    for (int j = job.first; j < job.last; ++j) {
        scores[j] = std::exp(scores[j]-peak);
        sum += scores[j];
    }
    for (int j = job.first; j < job.last; ++j) {
        const float probability = scores[j]/sum;
        const int src = view.order[j]*D + job.h;
        for (int a = 0; a < Head; ++a) view.out[dst+a] += probability*view.v[src+a];
    }
}

template <int D, int Head>
void attend(const AttnView& view, const AttnTask& job, size_t n) {
    thread_local Floats scores;
    scores.resize(n);
    for (int t = job.t0; t < job.t1; ++t) attend_row<D, Head>(view, job, t, scores.data());
}
#endif

// Store activations in raster order. Traverse keys in window order even for
// full attention, preserving the model's reduction order without a dense mask.
// Tasks are (window, head, 64 queries); each output value has one writer.
template<int D, int Heads>
Floats attention(Pool& pool, Floats q, Floats k, const Floats& v, Grid g, const Windows& win, bool full) {
    constexpr int head = D/Heads;
    const int n = g.count();
    rope_all<D, head>(pool, q, k, g);
    Floats out(q.size());
    const AttnView view{q.data(), k.data(), v.data(), win.order.data(), out.data(), 1.f/std::sqrt(float(head))};
    const std::vector<AttnTask> tasks = attention_tasks(win, n, full, D, head);
    pool.run(tasks.size(), [&](size_t i) { attend<D, head>(view, tasks[i], size_t(n)); });
    return out;
}

// The original single thread entry point, kept for callers without a pool.
template<int D, int Heads>
Floats attention(Floats q, Floats k, const Floats& v, Grid g, const Windows& win, bool full) {
    Pool serial(1);
    return attention<D, Heads>(serial, std::move(q), std::move(k), v, g, win, full);
}

template<class L>
class Encoder {
    static constexpr int D = L::dim;
    Weights<L> weights_;
    std::unique_ptr<Pool> pool_;  // threads start on the first parallel run, join when the encoder goes

    Floats linear(std::span<const float> x, const std::string& key, bool bias = true) const {
        const Weight w = weights_.get(key+".w");
        const Weight b = bias ? weights_.get(key+".b") : Weight{};
        require(x.size()%w.cols == 0, "linear input width");
        const size_t n = x.size()/w.cols;
        Floats out(n*w.rows);
        linear_parallel(*pool_, w, bias ? &b : nullptr, x, n, out.data());
        return out;
    }

    // Layer norm of token rows [r0, r1), the original per row order.
    static void norm_rows(const Floats& x, Floats& y, const Weight& w, const Weight& b, size_t r0, size_t r1) {
        for (size_t i = r0*D; i < r1*D; i += D) {
            float mean = 0, variance = 0;
            for (int j = 0; j < D; ++j) mean += x[i+j];
            mean /= D;
            for (int j = 0; j < D; ++j) {
                float diff = x[i+j]-mean;
                variance += diff*diff;
            }
            float scale = 1.f/std::sqrt(variance/D+eps);
            for (int j = 0; j < D; ++j) y[i+j] = (x[i+j]-mean)*scale*w[j]+b[j];
        }
    }

    Floats norm(const Floats& x, const std::string& key) const {
        const auto w = weights_.get(key+".w"), b = weights_.get(key+".b");
        Floats y(x.size());
        const size_t rows = x.size()/D;
        constexpr size_t chunk = 64;
        pool_->run((rows + chunk - 1)/chunk, [&](size_t c) {
            norm_rows(x, y, w, b, c*chunk, std::min(rows, (c + 1)*chunk));
        });
        return y;
    }

    void add_position(Floats& x, Grid g) const {
        const auto table = weights_.get("pos.w");
        // The learned table uses grid_thw[:, [0,2,1]]. Decode the flat index
        // on the swapped grid, with half-pixel centres and zero padding.
        for (int p = 0; p < g.h*g.w; ++p) {
            float y = (p/g.h+.5f)*side/g.w-.5f, z = (p%g.h+.5f)*side/g.h-.5f;
            int iy = int(std::floor(y)), iz = int(std::floor(z));
            for (int c = 0; c < D; ++c) {
                float sum = 0;
                for (int i = iy; i <= iy+1; ++i)
                    for (int j = iz; j <= iz+1; ++j) {
                        if (i < 0 || j < 0 || i >= side || j >= side) continue;
                        float weight = (1.f-std::abs(y-i))*(1.f-std::abs(z-j));
                        sum += weight*table[(i*side+j)*D+c];
                    }
                x[p*D+c] += sum;
            }
        }
    }

    void block(Floats& x, Grid g, const Windows& windows, int layer) const {
        std::string p = "blk."+std::to_string(layer)+".";
        {
            auto a = norm(x, p+"n1");
            auto context = attention<D,L::heads>(*pool_, linear(a,p+"q"), linear(a,p+"k"),
                                                 linear(a,p+"v"), g, windows, full_attention(layer));
            residual(x, linear(context,p+"o"));
        }
        auto expanded = linear(norm(x,p+"n2"),p+"fc1");
        gelu(*pool_, expanded);
        residual(x, linear(expanded,p+"fc2"));
    }

    Floats project(const Floats& x, Grid g) const {
        Floats merged(x.size());
        size_t dst = 0;
        for (int i = 0; i < g.h; i += merge)
            for (int j = 0; j < g.w; j += merge)
                for (int c = 0; c < D; ++c)
                    for (int y = 0; y < merge; ++y)
                        for (int z = 0; z < merge; ++z)
                            merged[dst++] = x[((i+y)*g.w+j+z)*D+c];
        auto a = linear(merged,"adapter.fc1",false);
        gelu(*pool_, a);
        a = linear(a,"adapter.fc2",false);
        gelu(*pool_, a);
        auto out = linear(a,"projection",false);
        rms_norm(out);
        for (float v : out)
            if (!std::isfinite(v)) throw std::runtime_error("nonfinite image embedding");
        return out;
    }
public:
    explicit Encoder(const fs::path& dir) : weights_(dir), pool_(std::make_unique<Pool>(threads_from_env())) {}
    unsigned threads() const noexcept { return pool_->size(); }
    Floats encode(std::span<const float> patches, Grid g) const {
        const int n = g.count();
        require(patches.size() == size_t(n)*patch_dim, "wrong patch buffer length");
        for (float v : patches)
            if (!std::isfinite(v)) throw std::invalid_argument("nonfinite input patch");
        auto x = linear(patches,"patch",false);
        add_position(x,g);
        x = norm(x,"pre");
        const Windows windows(g);
        for (int i = 0; i < layers; ++i) block(x,g,windows,i);
        return project(norm(x,"post"),g);
    }
    std::vector<uint16_t> encode_bf16(std::span<const uint16_t> patches, Grid g) const {
        require(patches.size() == size_t(g.count())*patch_dim, "wrong BF16 patch length");
        Floats input(patches.size());
        std::transform(patches.begin(), patches.end(), input.begin(), from_bf16);
        auto fp = encode(input, g);
        std::vector<uint16_t> out(fp.size());
        std::transform(fp.begin(), fp.end(), out.begin(), to_bf16);
        return out;
    }
};
} // namespace detail

using ModelLayout = detail::Layout<1536,16,8960,4096>;
using MgVisionTower = detail::Encoder<ModelLayout>;
} // namespace mg_vision
