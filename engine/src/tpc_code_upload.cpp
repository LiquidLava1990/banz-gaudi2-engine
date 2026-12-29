// The one upload of TPC kernel texts (banz/tpc_code_upload.hpp).
#include "banz/tpc_code_upload.hpp"

#include "banz/core/chain/chain_record.hpp"

#include <algorithm>
#include <cstdio>

namespace ge {
namespace {

bool fail(std::string* err, const std::string& why) {
    if (err != nullptr) *err = why;
    return false;
}

// Bytes written for one text: its whole step or region when the loader pads its steps or the code load is on (the
// load never reads memory nobody wrote), else the text alone.
uint64_t written_bytes(uint64_t text_bytes, TpcCodeLoad mode, bool pad_steps) noexcept {
    return pad_steps ? tpc_code_slot_bytes(text_bytes, mode) : tpc_code_upload_bytes(text_bytes, mode);
}

// Each text's offset from the arena base; returns the span to the end of the last step or region.
uint64_t text_offsets(std::span<const TpcCodeText> texts, TpcCodeLoad mode, std::vector<uint64_t>& rel) {
    uint64_t span = 0ull;
    rel.clear();
    rel.reserve(texts.size());
    for (const TpcCodeText& t : texts) {
        rel.push_back(span);
        span += tpc_code_slot_bytes(t.bytes.size(), mode);
    }
    return span;
}

// One text and the zeros past its end, `total` bytes at `dst_va`, one staging buffer at a time.
bool write_text(TpcCodeCard& card, std::span<uint8_t> stage, uint64_t dst_va, std::span<const uint8_t> text,
                uint64_t total, std::string* err) {
    for (uint64_t off = 0ull; off < total;) {
        const uint64_t chunk = std::min<uint64_t>(stage.size(), total - off);
        tpc_code_fill_chunk(stage.data(), text.data(), text.size(), off, chunk);
        if (!card.send(dst_va + off, chunk, err)) return false;
        off += chunk;
    }
    return true;
}

bool check_texts(const TpcCodeUploadRequest& req, std::string* err) {
    for (const TpcCodeText& t : req.texts) {
        if (t.bytes.empty()) return fail(err, std::string(req.loader) + ": text " + std::string(t.name) + " is empty");
    }
    return true;
}

// The arena, then each text at its offset from the arena base.
bool place_texts(TpcCodeCard& card, const TpcCodeUploadRequest& req, TpcCodeLoad mode, TpcCodeArena& out,
                 std::string* err) {
    const std::string        loader(req.loader);
    const std::span<uint8_t> stage = card.stage();
    if (stage.empty()) return fail(err, loader + ": the card has no staging buffer for the code upload");
    std::vector<uint64_t> rel;
    out.span_bytes      = text_offsets(req.texts, mode, rel);
    const uint64_t want = std::max(out.span_bytes + tpc_code_arena_slack(mode), req.min_alloc_bytes);
    std::string    why;
    out.alloc = card.alloc(want, &why);
    if (!out.alloc.valid()) {
        return fail(err, loader + ": no HBM for " + std::to_string(want) + " B of code" + (why.empty() ? "" : ": " + why));
    }
    const uint64_t base = tpc_code_arena_base(out.alloc.dev_va, mode);
    for (size_t i = 0; i < req.texts.size(); ++i) {
        const std::span<const uint8_t> text = req.texts[i].bytes;
        out.text_va.push_back(base + rel[i]);
        if (!write_text(card, stage, base + rel[i], text, written_bytes(text.size(), mode, req.pad_steps), &why)) {
            return fail(err, loader + ": copying " + std::string(req.texts[i].name) + " failed: " + why);
        }
    }
    return true;
}

// "[TPC-CODE-FILTER] <loader>: <name> left out", with the reason and web row for a kernel of the never-load table.
std::string left_out_line(std::string_view loader, const std::string& name) {
    return "[TPC-CODE-FILTER] " + std::string(loader) + ": " + name + " left out" + tpc_code_never_load_note(name);
}

// The loader's [TPC-CODE-FILTER] lines (TpcCodeReport): a set's summary and one line for each kernel of the
// never-load table in it, or one line a text the filter leaves out.
std::string filter_lines(const TpcCodeUploadRequest& req, TpcCodeLoad mode, const TpcCodeKernelFilter& f,
                         const std::vector<std::string>& names) {
    std::string out = req.report == TpcCodeReport::kSet ? tpc_code_filter_line(mode, f, names, req.loader) : "";
    for (const std::string& name : names) {
        const bool each_left_out = req.report == TpcCodeReport::kEach && !tpc_code_kernel_loads(f, name);
        if (!each_left_out && tpc_code_never_load(name) == nullptr) continue;
        out += (out.empty() ? "" : "\n") + left_out_line(req.loader, name);
    }
    return out;
}

// Switch on: notes every text, prints the loader's lines, and refuses a text its filter lets load that did not get
// listed, so a loader can never run with the load on and nothing listed.
bool note_texts(const void* owner, const TpcCodeUploadRequest& req, const TpcCodeUploadSetting& s, TpcCodeArena& out,
                std::string* err) {
    if (s.mode == TpcCodeLoad::kOff) return true;
    static const TpcCodeKernelFilter kEveryKernel{};
    const TpcCodeKernelFilter&       f = s.filter != nullptr ? *s.filter : kEveryKernel;
    std::vector<std::string>         names;
    size_t                           may_load = 0u;
    for (size_t i = 0; i < req.texts.size(); ++i) {
        const TpcCodeText& t = req.texts[i];
        names.emplace_back(t.name);
        may_load += tpc_code_kernel_loads(f, t.name) ? 1u : 0u;
        out.listed += tpc_code_regions_note_kernel(owner, s.mode, t.name, out.text_va[i], t.bytes.size(), f) ? 1u : 0u;
    }
    out.filter_line = filter_lines(req, s.mode, f, names);
    if (!out.filter_line.empty()) std::fprintf(stderr, "%s\n", out.filter_line.c_str());
    const std::string loader(req.loader);
    if (out.listed != may_load) {
        return fail(err, loader + ": BANZ_TPC_CODE_LOAD is on, but only " + std::to_string(out.listed) + " of the " +
                             std::to_string(may_load) + " texts its kernel filter lets load got listed (see the "
                                                        "refusals above)");
    }
    if (req.report != TpcCodeReport::kSet) return true;
    std::fprintf(stderr, "[TPC-CODE-LOAD] %s: %zu of %zu texts listed, each alone at the start of its own 64 KB region "
                 "(%llu B)\n", loader.c_str(), out.listed, req.texts.size(),
                 static_cast<unsigned long long>(out.span_bytes));
    return true;
}

}  // namespace

const void* DirectScalCodeCard::owner() const noexcept { return &card_; }

int DirectScalCodeCard::module() const noexcept { return static_cast<int>(card_.module_id()); }

HbmAlloc DirectScalCodeCard::alloc(uint64_t bytes, std::string* err) { return card_.alloc_hbm(bytes, err); }

void DirectScalCodeCard::release(HbmAlloc& a) noexcept { card_.free_hbm(a); }

std::span<uint8_t> DirectScalCodeCard::stage() noexcept {
    if (card_.scratch_host_ptr() == nullptr || card_.scratch_dev_va() == 0ull) return {};
    return {static_cast<uint8_t*>(card_.scratch_host_ptr()), static_cast<size_t>(card_.scratch_bytes())};
}

bool DirectScalCodeCard::send(uint64_t dst_va, uint64_t bytes, std::string* err) {
    __atomic_thread_fence(__ATOMIC_RELEASE);  // the staged bytes before the copy reads them
    return card_.memcpy_h2d(dst_va, card_.scratch_dev_va(), bytes, nullptr, err);
}

TpcCodeUploadSetting tpc_code_upload_setting_from_env() {
    const TpcCodeLoad mode = tpc_code_load_from_env();
    return {mode, mode == TpcCodeLoad::kOff ? nullptr : &tpc_code_kernel_filter_from_env()};
}

bool upload_tpc_code_arena(TpcCodeCard& card, const TpcCodeUploadRequest& req, const TpcCodeUploadSetting& setting,
                           TpcCodeArena& out, std::string* err) {
    out = TpcCodeArena{};
    if (req.texts.empty()) return true;
    if (!check_texts(req, err)) return false;
    if (place_texts(card, req, setting.mode, out, err) && note_texts(card.owner(), req, setting, out, err)) {
        for (size_t i = 0u; i < req.texts.size() && i < out.text_va.size(); ++i) {
            chain_record::note_kernel(card.module(), out.text_va[i], req.texts[i].name);  // off: one bool
        }
        return true;
    }
    if (out.alloc.valid()) card.release(out.alloc);
    out = TpcCodeArena{};
    return false;
}

}  // namespace ge
