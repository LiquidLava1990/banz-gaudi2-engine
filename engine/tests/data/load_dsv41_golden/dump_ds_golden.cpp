// Dumps what today's DeepSeek card upload plans for every rank of a TP pack: for each file of dsv41::card_requests, the
// tensors (name, region offset, bytes, TOC CRC32) and the spans (file offset, bytes, region offset). Built against the
// base tree before the loader move, so it is the old code's answer.
// Use: dump_ds_golden <spec.json> <pack folder> <out folder> <layers> <world>
#if __has_include("banz/load/dsv41_upload.hpp")
#include "banz/load/dsv41_upload.hpp"
#include "banz/load/weight_upload.hpp"
#else
#include "banz/dsv41_upload.hpp"
#include "banz/weight_upload.hpp"
#endif
#include "banz/dsv41_weights.hpp"
#include "banz/layer_graph.hpp"

#include <cstdio>
#include <cstdlib>
#include <string>

namespace dw = banz::dsv41;
namespace bw = banz::weights;

namespace {

void dump_plan(std::FILE* f, size_t idx, const bw::PlacementPlan& p) {
    std::fprintf(f, "REQ\t%zu\t%u\t%llu\t%zu\t%zu\n", idx, p.rank, static_cast<unsigned long long>(p.weights_bytes), p.tensors.size(), p.spans.size());
    for (const auto& t : p.tensors) {
        std::fprintf(f, "T\t%zu\t%s\t%llu\t%llu\t%d\t%u\n", idx, t.name.c_str(), static_cast<unsigned long long>(t.hbm_offset),
                     static_cast<unsigned long long>(t.bytes), t.has_crc32 ? 1 : 0, t.crc32);
    }
    for (const auto& s : p.spans) {
        std::fprintf(f, "S\t%zu\t%llu\t%llu\t%llu\n", idx, static_cast<unsigned long long>(s.file_offset),
                     static_cast<unsigned long long>(s.bytes), static_cast<unsigned long long>(s.hbm_offset));
    }
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 6) return 2;
    ge::ModelGraphSpec spec;
    std::string        err;
    if (!ge::ModelGraphSpec::load_file(argv[1], spec, &err)) return std::fprintf(stderr, "spec: %s\n", err.c_str()), 3;
    const uint32_t layers = static_cast<uint32_t>(std::atoi(argv[4])), world = static_cast<uint32_t>(std::atoi(argv[5]));
    for (uint32_t rank = 0; rank < world; ++rank) {
        dw::CardUpload up;
        up.pack                  = argv[2];
        up.rank                  = rank;
        up.world                 = world;
        up.budget.capacity_bytes = 1ull << 40;
        for (uint32_t l = 0; l < layers; ++l) up.layers.push_back(static_cast<int32_t>(l));
        dw::MoePackLayout layout;
        const dw::MoeModelDims m = dw::moe_model_dims(spec, world);
        if (!dw::read_moe_pack_layout(up.pack, m, layout, &err, static_cast<int32_t>(rank))) return std::fprintf(stderr, "layout: %s\n", err.c_str()), 4;
        up = dw::with_moe_layout(std::move(up), layout);
        const std::string path = std::string(argv[3]) + "/ds_rank" + std::to_string(rank) + ".tsv";
        std::FILE*        f    = std::fopen(path.c_str(), "w");
        size_t            idx  = 0u;
        for (const bw::PlanRequest& req : dw::card_requests(up)) {
            bw::PlacementPlan plan;
            if (!bw::plan_rank_upload(req, plan, &err)) return std::fprintf(stderr, "rank %u: %s\n", rank, err.c_str()), 5;
            dump_plan(f, idx++, plan);
        }
        std::fclose(f);
        std::printf("rank %u: %zu files planned\n", rank, idx);
    }
    return 0;
}
