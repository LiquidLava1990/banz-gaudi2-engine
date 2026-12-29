// Tables of contents shared by their readers (banz/load/pack_table.hpp).
#include "banz/load/pack_table.hpp"

#include "banz/load/image_blocks.hpp"

#include <array>
#include <atomic>
#include <fstream>
#include <map>
#include <mutex>
#include <sys/stat.h>

namespace banz::load {
namespace {

using FileId = std::array<int64_t, 5>; // device, inode, size, seconds and nanoseconds of the last write

bool file_id(const std::string& path, FileId& id) {
    struct stat st {};
    if (::stat(path.c_str(), &st) != 0) return false;
#ifdef __linux__
    const int64_t ns = st.st_mtim.tv_nsec;
#else
    const int64_t ns = 0;
#endif
    id = {static_cast<int64_t>(st.st_dev), static_cast<int64_t>(st.st_ino), static_cast<int64_t>(st.st_size),
          static_cast<int64_t>(st.st_mtime), ns};
    return true;
}

struct Entry {
    std::mutex                          parsing; // held over a parse: later callers of the same file wait for it
    FileId                              id{};
    std::weak_ptr<const ge::BnzwLoader> table;
    PackTable                           kept; // set while a PackTableHold lives
};

struct Shelf {
    std::mutex                                    lock; // guards entries, holds and every Entry::kept
    std::map<std::string, std::shared_ptr<Entry>> entries;
    uint32_t                                      holds = 0u;
    std::atomic<uint64_t>                         parses{0u};
};

Shelf& shelf() {
    static Shelf s;
    return s;
}

std::shared_ptr<Entry> entry_of(const std::string& path) {
    const std::lock_guard<std::mutex> guard(shelf().lock);
    std::shared_ptr<Entry>&           e = shelf().entries[path];
    if (e == nullptr) e = std::make_shared<Entry>();
    return e;
}

bool fail(std::string* err, std::string why) {
    if (err != nullptr) *err = std::move(why);
    return false;
}

void keep_if_held(Entry& e, const PackTable& table) {
    const std::lock_guard<std::mutex> guard(shelf().lock);
    if (shelf().holds > 0u) e.kept = table;
}

} // namespace

PackTable pack_table(const std::string& path, std::string* err) {
    FileId                            now{};
    const bool                        known = file_id(path, now);
    const std::shared_ptr<Entry>      e     = entry_of(path);
    const std::lock_guard<std::mutex> guard(e->parsing);
    PackTable                         table = known && e->id == now ? e->table.lock() : nullptr;
    if (table == nullptr) {
        auto fresh = std::make_shared<ge::BnzwLoader>();
        shelf().parses.fetch_add(1u, std::memory_order_relaxed);
        if (!fresh->open(path, false, err)) return nullptr;
        table    = std::move(fresh);
        e->table = table;
        e->id    = now;
    }
    keep_if_held(*e, table);
    return table;
}

PackTableHold::PackTableHold() {
    const std::lock_guard<std::mutex> guard(shelf().lock);
    ++shelf().holds;
}

PackTableHold::~PackTableHold() {
    std::map<std::string, std::shared_ptr<Entry>> gone; // freed after the lock
    const std::lock_guard<std::mutex>             guard(shelf().lock);
    if (--shelf().holds == 0u) gone.swap(shelf().entries);
}

bool read_bf16(const ge::BnzwLoader& table, const std::string& name, const std::vector<int64_t>& shape,
               std::vector<float>& out, std::string* err) {
    uint64_t    n = 1u;
    std::string dims;
    for (const int64_t d : shape) {
        n *= static_cast<uint64_t>(d);
        dims += (dims.empty() ? "" : ", ") + std::to_string(d);
    }
    const ge::BnzwTensorEntry* e = table.find_entry(name);
    if (e == nullptr || e->dtype != ge::BnzwDType::BF16 || e->shape != shape || e->nbytes != n * 2u) {
        return fail(err, table.path() + " has no BF16 [" + dims + "] " + name);
    }
    std::vector<uint16_t> raw(n);
    std::ifstream         f(table.path(), std::ios::binary);
    f.seekg(static_cast<std::streamoff>(table.header().data_offset + e->offset));
    f.read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(e->nbytes));
    if (!f) return fail(err, "short read of " + name + " from " + table.path());
    out.resize(n);
    for (size_t i = 0u; i < n; ++i) out[i] = widen_bf16(raw[i]);
    return true;
}

uint64_t pack_table_parses() noexcept { return shelf().parses.load(std::memory_order_relaxed); }

} // namespace banz::load
