// Image plan bookkeeping: regions, addresses, validation and the two budget checks (banz/load/image_plan.hpp).
#include "banz/load/image_plan.hpp"

#include <algorithm>
#include <cstdio>

namespace banz::load {
namespace {

constexpr double kGib = 1024.0 * 1024.0 * 1024.0;

uint64_t round_up(uint64_t v, uint64_t a) { return (v + a - 1u) / a * a; }

std::string gib_text(uint64_t bytes) {
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%.2f GiB", static_cast<double>(bytes) / kGib);
    return buf;
}

bool fail(std::string* err, const std::string& why) {
    if (err != nullptr) *err = "image plan: " + why;
    return false;
}

// Blocks of one region in ascending offset order: aligned, inside the region, not overlapping.
bool region_blocks_ok(const ImagePlan& plan, uint32_t index, std::vector<const Block*>& blocks, std::string* err) {
    const Region& r = plan.regions[index];
    std::sort(blocks.begin(), blocks.end(), [](const Block* a, const Block* b) { return a->offset < b->offset; });
    uint64_t end = 0u;
    for (const Block* b : blocks) {
        if (b->offset % kMinAlign != 0u) return fail(err, "block " + b->name + " starts off a 4 byte boundary");
        if (b->offset < end) return fail(err, "block " + b->name + " overlaps the block before it in " + r.name);
        if (b->bytes > r.bytes || b->offset > r.bytes - b->bytes) {
            return fail(err, "block " + b->name + " ends past region " + r.name);
        }
        end = b->offset + b->bytes;
    }
    return true;
}

} // namespace

uint32_t add_region(ImagePlan& plan, const std::string& name, uint64_t bytes, RegionKind kind) {
    Region r;
    r.name  = name;
    r.bytes = round_up(bytes, kRegionAlign);
    r.base  = plan.regions.empty() ? 0u : plan.regions.back().base + plan.regions.back().bytes;
    r.kind  = kind;
    plan.regions.push_back(std::move(r));
    plan.placements.emplace_back();
    return static_cast<uint32_t>(plan.regions.size() - 1u);
}

uint64_t image_address(const ImagePlan& plan, const Block& b) { return plan.regions[b.region].base + b.offset; }

uint64_t image_bytes(const ImagePlan& plan) {
    return plan.regions.empty() ? 0u : plan.regions.back().base + plan.regions.back().bytes;
}

bool validate_image(const ImagePlan& plan, std::string* err) {
    std::vector<std::vector<const Block*>> per(plan.regions.size());
    for (const Block& b : plan.blocks) {
        if (b.region >= plan.regions.size()) return fail(err, "block " + b.name + " names a region that does not exist");
        per[b.region].push_back(&b);
    }
    for (uint32_t i = 0; i < plan.regions.size(); ++i) {
        if (plan.regions[i].bytes % kRegionAlign != 0u) return fail(err, "region " + plan.regions[i].name + " is not page sized");
        if (!region_blocks_ok(plan, i, per[i], err)) return false;
    }
    return true;
}

bool check_card_budget(const ImagePlan& plan, std::string* err) {
    const uint64_t weights = image_bytes(plan);
    if (weights > UINT64_MAX - plan.reserved_bytes) return fail(err, "the image size overflows 64 bits");
    const uint64_t need = weights + plan.reserved_bytes;
    if (need <= plan.capacity_bytes) return true;
    return fail(err, "rank " + std::to_string(plan.rank) + " needs " + gib_text(need) + " of card memory (weights " +
                         gib_text(weights) + " + plan " + gib_text(plan.reserved_bytes) + ") but the card has " +
                         gib_text(plan.capacity_bytes) + ": short by " + gib_text(need - plan.capacity_bytes) +
                         "; nothing was copied");
}

bool check_host_budget(const ImagePlan& plan, uint64_t host_free_bytes, std::string* err) {
    const uint64_t need = plan.host.staging_bytes + plan.host.working_bytes + plan.host.table_bytes;
    if (need <= host_free_bytes) return true;
    return fail(err, "the load needs " + gib_text(need) + " of host memory (staging " + gib_text(plan.host.staging_bytes) +
                         " + working " + gib_text(plan.host.working_bytes) + " + host tables " +
                         gib_text(plan.host.table_bytes) + ") but " + gib_text(host_free_bytes) +
                         " is free: short by " + gib_text(need - host_free_bytes) + "; nothing was copied");
}

std::string summary_line(const ImagePlan& plan) {
    return plan.model_id + " " + plan.layout + " rank " + std::to_string(plan.rank) + ": " +
           std::to_string(plan.regions.size()) + " regions, " + std::to_string(plan.blocks.size()) + " blocks, " +
           gib_text(image_bytes(plan));
}

} // namespace banz::load
