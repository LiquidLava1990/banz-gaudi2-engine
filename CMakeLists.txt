cmake_minimum_required(VERSION 3.22)
project(banz_f1 VERSION 0.1.0 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(CMAKE_BUILD_RPATH "$ORIGIN")

# The DeepSeek V4.1 add-on (addons/dsv41): its engine layouts keep their "banz/dsv41_*.hpp" names, its runner parts their
# "banz_dsv41_*.hpp" names; every target finds both. Its sources are listed in banz_f1 below.
include_directories(addons/dsv41/include addons/dsv41/runner)

option(BANZ_BUILD_TESTS "Build Banz F1 Phase 0/0C unit and contract tests" ON)

add_library(banz_f1 SHARED
    engine/src/sram_arena.cpp
    engine/src/fast_ar_shm.cpp
    engine/src/kv_int4.cpp
    engine/src/scal_packets.cpp
    engine/src/mme_cache.cpp
    engine/src/native_mme_desc.cpp
    engine/src/tpc_elf.cpp
    engine/src/tpc_variants.cpp
    engine/src/scal_loader.cpp
    engine/src/device_plumbing.cpp
    engine/src/direct_scal.cpp
    engine/src/hw_direct_scal.cpp
    engine/src/tpc_code_load.cpp
    engine/src/tpc_code_filter.cpp
    engine/src/tpc_code_upload.cpp
    engine/src/silicon_turbo.cpp
    engine/src/bnzw_loader.cpp
    engine/src/abort_coordinator.cpp
    engine/src/layer_graph.cpp
    engine/src/compile_report.cpp
    engine/src/autotune_cache.cpp
    engine/src/plan_budget_audit.cpp
    engine/src/kernel_binders.cpp
    engine/src/kernel_binders_pack.cpp
    engine/src/kernel_binders_ops.cpp
    engine/src/kernel_binders_fused.cpp
    engine/src/tpc_arg_bind_core.cpp
    engine/src/tpc_arg_bind_attention.cpp
    engine/src/tpc_arg_bind_sampling.cpp
    engine/src/tpc_arg_bind_mixer.cpp
    engine/src/core/tpc_arg_bind_core_mla.cpp
    engine/src/tpc_arg_bind_dsv4.cpp
    engine/src/core/tpc_arg_bind_core_moe.cpp
    engine/src/tpc_arg_bind_dsv4_moe.cpp
    engine/src/core/tpc_arg_bind_core_indexer.cpp
    addons/dsv41/src/tpc_arg_bind_dsv41_indexer.cpp
    engine/src/load/weight_upload.cpp
    engine/src/load/weight_upload_stream.cpp
    engine/src/load/record_rooms.cpp
    engine/src/load/weight_upload_sim.cpp
    engine/src/load/weight_upload_card.cpp
    engine/src/load/layout.cpp
    engine/src/load/image_plan.cpp
    engine/src/load/plan_card.cpp
    engine/src/load/plan_dense.cpp
    engine/src/load/plan_experts.cpp
    engine/src/load/plan_prep.cpp
    engine/src/load/image_blocks.cpp
    engine/src/load/rules_set.cpp
    engine/src/load/dry_run.cpp
    engine/src/load/execute_image.cpp
    engine/src/load/read_window.cpp
    engine/src/load/pack_load.cpp
    engine/src/load/pack_cache.cpp
    engine/src/load/pack_table.cpp
    engine/src/async_mtp.cpp
    engine/src/kv_ring_window.cpp
    engine/src/hybrid_allreduce.cpp
    engine/src/direct_roce_nic.cpp
    engine/src/roce_inchain_doorbell.cpp
    engine/src/runtime_patch.cpp
    engine/src/step_executor.cpp
    engine/src/activation_plan.cpp
    addons/dsv41/src/activation_routes_dsv41.cpp
    engine/src/core/decoder/block_drafter_rank.cpp
    engine/src/core/decoder/decoder_chain.cpp
    engine/src/core/decoder/decoder_joins.cpp
    engine/src/core/decoder/decoder_warm.cpp
    engine/src/core/decoder/decoder_crew.cpp
    engine/src/core/decoder/decoder_matrix_attn.cpp
    engine/src/core/decoder/shared_checks.cpp
    engine/src/core/decoder/card_pick.cpp
    engine/src/core/decoder/decoder_rank.cpp
    engine/src/core/decoder/step_bench.cpp
    engine/src/core/decoder/step_former.cpp
    engine/src/core/decoder/step_forms.cpp
    engine/src/core/player/chain_bench.cpp
    engine/src/core/player/forge_search.cpp
    engine/src/core/player/launch_edit.cpp
    engine/src/core/player/launch_rules.cpp
    engine/src/core/player/place_names.cpp
    engine/src/core/player/kernel_spans.cpp
    engine/src/core/player/step_file.cpp
    engine/src/core/player/step_graph.cpp
    engine/src/core/player/step_rules.cpp
    engine/src/core/player/step_text.cpp
    engine/src/core/player/play.cpp
    engine/src/core/player/ports.cpp
    engine/src/core/player/skeleton.cpp
    engine/src/core/player/variant.cpp
    engine/src/core/decoder/decoder_routes.cpp
    engine/src/core/decoder/decoder_weights.cpp
    engine/src/rope_table.cpp
    addons/dsv41/src/dsv41_weights.cpp
    addons/dsv41/src/dsv41_mtp_graph.cpp
    engine/src/core/session/ngram_gate.cpp
    addons/dsv41/src/dsv41_engram.cpp
    addons/dsv41/src/load/dsv41_upload.cpp
    addons/dsv41/src/dsv41_tiles.cpp
    addons/dsv41/src/dsv41_tile_records.cpp
    engine/src/record_passes.cpp
    engine/src/core/direct/model_driver.cpp
    addons/dsv41/src/dsv41_driver.cpp
    engine/src/rank_reduce.cpp
    addons/dsv41/src/dsv41_views.cpp
    engine/src/core/attention/sink_lean.cpp
    addons/dsv41/src/dsv41_sink_lean.cpp
    engine/src/chained_step_ecb.cpp
    engine/src/polar_qjl_kv.cpp
    engine/src/speed_levers.cpp
    engine/src/core/drafts/full_walk.cpp
    engine/src/core/drafts/pair_max_early.cpp
    engine/src/core/drafts/spec_verify.cpp
    engine/src/core/drafts/suffix_draft.cpp
    engine/src/core/layer_list.cpp
    engine/src/core/drafts/walk_width.cpp
    engine/src/core/drafts/wide_walk.cpp
    engine/src/core/file_reads.cpp
    engine/src/core/stream_mean.cpp
    engine/src/core/drafts/fast_walk.cpp
    engine/src/core/drafts/half_rows.cpp
    engine/src/c_abi.cpp
)

add_library(banz_hbm_stream_scheduler STATIC engine/src/hbm_stream_scheduler.cpp)
# The guard against orphaned engine sources (Hardening P1-30) runs at the end of this file, after the parts.

# The add-on's binder registers its rules with the engine's private rule header.
set_source_files_properties(addons/dsv41/src/tpc_arg_bind_dsv41_indexer.cpp PROPERTIES
                            INCLUDE_DIRECTORIES ${CMAKE_CURRENT_SOURCE_DIR}/engine/src)
target_include_directories(banz_f1
    PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/engine/include
)

target_compile_options(banz_f1 PRIVATE -Wall -Wextra -Wpedantic -O3)
if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
    target_compile_options(banz_f1 PRIVATE -march=native)
endif()
if(UNIX)
    target_link_libraries(banz_f1 PRIVATE dl pthread rt)
endif()

add_executable(banz_gate_bench tools/banz_gate_bench.cpp)
target_link_libraries(banz_gate_bench PRIVATE banz_f1)
target_compile_options(banz_gate_bench PRIVATE -Wall -Wextra -Wpedantic -O3)

# The spec runner: what the forge starts for a model without its own runner (banz_forge._unified_runner_cmd_args) and
# the --engine-compile-json report banz_card_gap reads. Built in the build folder (tools/unified_runner_bin.py finds
# it for the tests) with the flags of the other runners.
add_executable(banz_unified_runner tools/banz_unified_runner.cpp)
target_include_directories(banz_unified_runner PRIVATE engine/include tools)
target_compile_options(banz_unified_runner PRIVATE -O2 -march=native -Wall -Wextra -Werror
    $<$<CXX_COMPILER_ID:GNU>:-Wno-maybe-uninitialized>)
target_link_libraries(banz_unified_runner PRIVATE banz_f1 pthread dl rt)

add_executable(banz_dump_mme tools/banz_dump_mme.cpp)
add_executable(banz_compile_mme tools/banz_dump_mme.cpp)
target_compile_definitions(banz_compile_mme PRIVATE BANZ_NATIVE_OFFLINE=1)
target_compile_options(banz_compile_mme PRIVATE -Wall -Wextra -Wpedantic -O2)
target_link_libraries(banz_compile_mme PRIVATE banz_f1)
target_link_libraries(banz_dump_mme PRIVATE banz_f1)
target_compile_options(banz_dump_mme PRIVATE -Wall -Wextra -Wpedantic -O2)
if(EXISTS "/usr/include/habanalabs/synapse_api.h" AND EXISTS "/usr/lib/habanalabs/libSynapse.so")
    target_compile_definitions(banz_dump_mme PRIVATE BANZ_HAS_SYNAPSE_OFFLINE=1)
    target_include_directories(banz_dump_mme SYSTEM PRIVATE /usr/include/habanalabs)
    target_link_libraries(banz_dump_mme PRIVATE /usr/lib/habanalabs/libSynapse.so)
endif()

add_executable(banz_repack_c2_bnzw tools/banz_repack_c2_bnzw.cpp)
target_include_directories(banz_repack_c2_bnzw PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tools)
target_link_libraries(banz_repack_c2_bnzw PRIVATE banz_f1)
target_compile_options(banz_repack_c2_bnzw PRIVATE -Wall -Wextra -Wpedantic -Werror -O3)

add_executable(banz_repack_allfp8_dense tools/banz_repack_allfp8_dense.cpp)
target_include_directories(banz_repack_allfp8_dense PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tools)
target_link_libraries(banz_repack_allfp8_dense PRIVATE banz_f1)
target_compile_options(banz_repack_allfp8_dense PRIVATE -Wall -Wextra -Wpedantic -Werror -O3)

add_executable(banz_repack_ep4_bnzw tools/banz_repack_ep4_bnzw.cpp)
target_include_directories(banz_repack_ep4_bnzw PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tools)
target_link_libraries(banz_repack_ep4_bnzw PRIVATE banz_f1)
target_compile_options(banz_repack_ep4_bnzw PRIVATE -Wall -Wextra -Wpedantic -Werror -O3)

target_include_directories(banz_hbm_stream_scheduler PUBLIC engine/include tools)
target_compile_options(banz_hbm_stream_scheduler PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
add_executable(banz_e2e_compiler_report tools/banz_e2e_compiler_report.cpp)
target_link_libraries(banz_e2e_compiler_report PRIVATE banz_hbm_stream_scheduler)

option(BANZ_BUILD_DECODE_ELFS "Build isolated Gaudi 2 decode kernel overrides" OFF)
option(BANZ_BUILD_QWEN_DECODE "Build the isolated Qwen4 decode runner and kernel overrides" OFF)
option(BANZ_BUILD_WAVE_FP32 "Build isolated Qwen4 split-K prefill with FP32 partials" OFF)
if(BANZ_BUILD_WAVE_FP32)
    set(BANZ_BUILD_QWEN_DECODE ON)
endif()
option(BANZ_BUILD_EXPERT_ORDER "Build an isolated route-preserving FP8 expert schedule" OFF)
option(BANZ_BUILD_KDA_DECODE "Build isolated recurrent decode overrides" OFF)
option(BANZ_BUILD_C2_DECODE "Build isolated kernels for verified K-broadcast C2 packs" OFF)
if(BANZ_BUILD_QWEN_DECODE OR BANZ_BUILD_EXPERT_ORDER OR BANZ_BUILD_KDA_DECODE OR BANZ_BUILD_C2_DECODE)
    set(BANZ_BUILD_DECODE_ELFS ON)
endif()
if(BANZ_BUILD_DECODE_ELFS)
    find_program(BANZ_TPC_CLANG tpc-clang HINTS /opt/habanalabs/bin REQUIRED)
    set(decode_dir ${CMAKE_CURRENT_BINARY_DIR}/decode_elfs)
    file(GLOB decode_headers CONFIGURE_DEPENDS kernels/common/*.h)
    function(banz_decode_variant name source)
        set(src ${CMAKE_CURRENT_SOURCE_DIR}/kernels/src/${source}.c)
        add_custom_command(OUTPUT ${decode_dir}/${name}.o
            COMMAND ${CMAKE_COMMAND} -E make_directory ${decode_dir}
            COMMAND ${BANZ_TPC_CLANG} -march=gaudi2 -O2 -Wall -Wextra -Werror
                    ${ARGN} -c ${src} -o ${decode_dir}/${name}.o
            DEPENDS ${src} ${decode_headers} ${extra_decode_deps} VERBATIM)
    endfunction()
    function(banz_decode_object name)
        banz_decode_variant(${name} ${name} ${ARGN})
    endfunction()
    banz_decode_object(banz_native_scatter -Wno-unused-function)
    add_custom_target(banz_native_down_scatter DEPENDS ${decode_dir}/banz_native_scatter.o)
    # Diagnostic original-layout MoE chain. Keep the four kernel ABIs together.
    set(decode_dir ${CMAKE_CURRENT_BINARY_DIR}/c2_mix_elfs)
    banz_decode_object(banz_expert_pack)
    banz_decode_object(banz_expert_mix_select -DBANZ_MIX_BF16)
    banz_decode_variant(banz_expert_mix_select_paired banz_expert_mix_select
                        -DBANZ_MIX_BF16 -DBANZ_MIX_PAIRED_BOUNDS)
    add_custom_target(banz_c2_paired_bounds DEPENDS
        ${decode_dir}/banz_expert_mix_select_paired.o)
    banz_decode_object(banz_expert_column_repair -DBANZ_MIX_REPAIR -DBANZ_REPAIR_KXN)
    banz_decode_object(banz_expert_mix_merge -DBANZ_MIX_BF16)
    banz_decode_variant(banz_expert_column_repair_nxk banz_expert_column_repair -DBANZ_MIX_REPAIR)
    add_custom_target(banz_c2_mix DEPENDS
        ${decode_dir}/banz_expert_column_repair_nxk.o
        ${decode_dir}/banz_expert_pack.o ${decode_dir}/banz_expert_mix_select.o
        ${decode_dir}/banz_expert_column_repair.o ${decode_dir}/banz_expert_mix_merge.o)
    # C2 gate/up takes one 8-float scale row per 384-float expert stride.
    set(decode_dir ${CMAKE_CURRENT_BINARY_DIR}/c2_gate_elfs)
    banz_decode_object(banz_expert_gate_gather)
    # Separate four-tensor ABI for a single token with eight unique routes.
    banz_decode_object(banz_expert_gate_gather_one)
    add_custom_target(banz_c2_gate_gather_one DEPENDS
        ${decode_dir}/banz_expert_gate_gather_one.o)
    # Seven tensors. Requires matching validated gate and down command buffers.
    banz_decode_object(banz_expert_pair_one)
    add_custom_target(banz_c2_pair_one DEPENDS ${decode_dir}/banz_expert_pair_one.o)
    foreach(stage IN ITEMS select mask_repair epilogue)
        banz_decode_object(banz_expert_gate_${stage} -DBANZ_GATE_SCALE_PITCH=48 -Wno-unused-function)
    endforeach()
    banz_decode_variant(banz_expert_gate_grouped banz_expert_gate_epilogue
        -DBANZ_GATE_SCALE_PITCH=48 -DBANZ_GATE_GROUPED -Wno-unused-function)
    banz_decode_variant(banz_expert_gate_repair_nxk banz_expert_gate_mask_repair
        -DBANZ_GATE_SCALE_PITCH=48 -DBANZ_GATE_NXK -Wno-unused-function)
    add_custom_target(banz_c2_gate DEPENDS
        ${decode_dir}/banz_expert_gate_repair_nxk.o
        ${decode_dir}/banz_expert_gate_grouped.o
        ${decode_dir}/banz_expert_gate_gather.o ${decode_dir}/banz_expert_gate_select.o
        ${decode_dir}/banz_expert_gate_mask_repair.o ${decode_dir}/banz_expert_gate_epilogue.o)
    set(schedule_flags -DBANZ_GATE_SCALE_PITCH=48 -DBANZ_GATE_SCHEDULED -Wno-unused-function)
    banz_decode_variant(banz_gate_task_select banz_expert_gate_select ${schedule_flags})
    banz_decode_variant(banz_gate_task_repair banz_expert_gate_mask_repair ${schedule_flags})
    banz_decode_variant(banz_gate_task_repair_nxk banz_expert_gate_mask_repair
        ${schedule_flags} -DBANZ_GATE_NXK)
    banz_decode_variant(banz_gate_task_grouped banz_expert_gate_epilogue
        ${schedule_flags} -DBANZ_GATE_GROUPED)
    add_custom_target(banz_c2_gate_scheduled DEPENDS
        ${decode_dir}/banz_expert_gate_gather.o ${decode_dir}/banz_gate_task_select.o
        ${decode_dir}/banz_gate_task_repair.o ${decode_dir}/banz_gate_task_repair_nxk.o
        ${decode_dir}/banz_gate_task_grouped.o)
    set(decode_dir ${CMAKE_CURRENT_BINARY_DIR}/mhc_stream_elfs)
    banz_decode_object(banz_glm53_mhc_sink_norm_f8 -DBANZ_MHC_UNROLL_STREAMS=1)
    add_custom_target(banz_mhc_streams DEPENDS ${decode_dir}/banz_glm53_mhc_sink_norm_f8.o)
    set(decode_dir ${CMAKE_CURRENT_BINARY_DIR}/mhc_ordered_elfs)
    banz_decode_object(banz_glm53_mhc_24tpc_bf16 -I${CMAKE_CURRENT_SOURCE_DIR}/kernels/common -DBANZ_MHC_ORDERED_POST=1)
    add_custom_target(banz_mhc_ordered DEPENDS ${decode_dir}/banz_glm53_mhc_24tpc_bf16.o)
    set(decode_dir ${CMAKE_CURRENT_BINARY_DIR}/selection_elfs)
    banz_decode_object(moe_router_topk_bf16 -DBANZ_ROUTER_REGISTER_PICK=1)
    banz_decode_variant(banz_greedy_token_bf16 batched_sampler_penalty_bf16 -DBANZ_GREEDY_TOKEN_ONLY=1)
    add_custom_target(banz_decode_selection DEPENDS ${decode_dir}/moe_router_topk_bf16.o
                      ${decode_dir}/banz_greedy_token_bf16.o)
    set(decode_dir ${CMAKE_CURRENT_BINARY_DIR}/dsv41_elfs)
    set(dsv41_elf_outputs)
    foreach(dsv41_kernel IN ITEMS
            banz_dsv4_moe_active_plan_i32
            banz_dsv4_mxfp4_vmoe_bf16
            banz_dsv4_mxfp4_vmoe_f8
            banz_dsv4_mxfp4_unpack_sram_f8_pc
            banz_dsv4_mxfp8_to_f8_pc
            banz_dsv4_bf16_to_f8_row
            banz_dsv41_idx_q_to_f8
            banz_dsv41_idx_mme_reduce_f32
            banz_dsv4_kv_prep_fused_bf16
            banz_dsv4_mhc_pre_fused_bf16
            banz_dsv4_shared_mid_f8
            banz_dsv4_dec_attn_glue_bf16
            banz_dsv4_dec_dq_pcie_send_bf16
            banz_dsv4_dec_hc_fused_fp8
            banz_dsv4_dec_mla_pv_oq_bf16
            banz_dsv4_dec_rmw_2op_f8
            banz_dsv4_dec_route_rmw_i32
            banz_dsv4_tp4_sram_pack_qman
            banz_dsv4_mxfp4_deq_tp4_batched_f8
            banz_dsv4_sram_swiglu_f8
            banz_dsv4_mxfp4_mme_reduce_f8
            banz_dsv4_ep4_sram_pack_qman
            banz_dsv4_mxfp4_deq_ep4_batched_f8
            banz_dsv4_ep4_sram_swiglu_f8
            banz_dsv4_ep4_mxfp4_mme_reduce_f8
            banz_dsv4_dec_hc_stage_q32_bf16
            banz_hc_stage_q32_fast_bf16
            banz_dsv4_dec_dq_sinkhorn_bf16
            banz_dsv4_ep4_reduce_sinkhorn_f8
            banz_dsv4_ep4_router_pack_qman
            banz_dsv4_dd_kv_keylist
            banz_kv_slot_list_i32
            banz_ondev_spec_verify_i32
            banz_dsv41_idx_k_gather_bf16
            banz_dsv41_idx_cand_gather_bf16
            banz_dsv41_idx_k_gather_fp4
            banz_dsv41_idx_score_fp4
            banz_dsv41_kv_write_fp4
            banz_dsv4_kv_gather_fp4
            mla_dsa_attn_decode_sink_fp4
            mla_dsa_attn_decode_sink_lean_bf16
            mla_dsa_attn_decode_sink_lean_fp4
            banz_dsv41_idx_mme_reduce_bf16
            banz_dsv4_compact_b8_moe_f8
            banz_dsv4_compact_b8_route_i32
            banz_list_route_i32
            banz_block_scale_bf16
            banz_row_quant_cut_bf16
            banz_row_quant_plain_bf16
            banz_scaled_swiglu_f8quant_f32
            banz_ring_attn_f8_bf16
            banz_ring_attn_fp4_bf16
            banz_ring_kv_write_fp4
            banz_shard_top16_bf16
            banz_df2_topk_merge_sel_bf16
            dflash2_conv_bf16
            banz_grouped_mme_tile_bf16
            banz_grouped_mme_tile_fp4_bf16
            banz_grouped_mme_lines_fp4_bf16
            banz_grouped_mme_pairs_fp4_bf16
            banz_piece_attn_bf16
            banz_dsv4_mxfp4_repack_a2
            banz_dsv4_mxfp4_unpack_sram_f8_a2
            banz_dsv4_mxfp4_deq_ep4_fast_f8
            banz_dsv4_mxfp4_unpack_sram_f8_fast
            banz_dsv4_mxfp4_deq_ep4_fast_swz_f8
            banz_dsv4_mxfp4_unpack_sram_f8_fast_swz
            banz_dsv4_mxfp4_vmoe_a2_m0
            banz_dsv4_mxfp4_vmoe_a2_m1
            banz_dsv4_slice_shared_tp4
            banz_qwen4_df2_conv_res_norm_f8_bf16
            banz_qwen4_df2_split_topk_bf16
            banz_qwen4_df2_topk16_bf16
            banz_qwen4_df2_ring_attn_bf16
            banz_qwen4_embed_rep4_norm_bf16
            banz_qwen4_gdn_tile4_cow_w2
            banz_qwen4_hc_gmean_f8sc_bf16
            banz_qwen4_hc_mean_tap_bf16
            banz_qwen4_moe_prep_bf16
            banz_qwen4_op9_epilogue_bf16
            banz_qwen4_ple_fuse_bf16
            banz_qwen4_qsa_prep_kv_bf16
            banz_qwen4_spec_accept_i32
            banz_qwen4_splitkv_int4_gated_bf16
            banz_dsv4_mxfp4_deq_ep4_slut_f8
            banz_dsv4_mxfp4_deq_ep4_slut_half_f8
            banz_dsv4_mxfp4_unpack_sram_f8_slut_lu
            banz_dsv4_mxfp4_unpack_sram_f8_slut_ccv
            banz_moe_mme_ops_kperm_bf16
            banz_dsv41_cm_mid_ahead_kperm_bf16
            banz_dsv41_cm_mid_inline_kperm_bf16
            banz_dsv4_bf16_to_f8_row_kperm)
        banz_decode_object(${dsv41_kernel} -I${CMAKE_CURRENT_SOURCE_DIR}/kernels/common)
        list(APPEND dsv41_elf_outputs ${decode_dir}/${dsv41_kernel}.o)
    endforeach()
    # The slut kernel with the flags its file names (:11): live's .text 0443b432 byte for byte (firmware lane 12-23,
    # FW_LIVE_RESULT.md section 14); without them the defaults (0) give other machine code.
    banz_decode_object(banz_dsv4_mxfp4_unpack_sram_f8_slut -I${CMAKE_CURRENT_SOURCE_DIR}/kernels/common
                       -DSLUT_HALF=1 -DSLUT_CC_AHEAD=1)
    list(APPEND dsv41_elf_outputs ${decode_dir}/banz_dsv4_mxfp4_unpack_sram_f8_slut.o)
    # One program for the 6-row expert loop (BANZ_DSV41_EP4_JOIN6): it includes the three kernels it runs.
    set(extra_decode_deps ${CMAKE_CURRENT_SOURCE_DIR}/kernels/src/banz_dsv4_mxfp4_deq_ep4_slut_half_f8.c
        ${CMAKE_CURRENT_SOURCE_DIR}/kernels/src/banz_dsv4_ep4_sram_swiglu_f8.c
        ${CMAKE_CURRENT_SOURCE_DIR}/kernels/src/banz_dsv4_shared_mid_f8.c)
    banz_decode_object(banz_dsv4_ep4_join6_f8 -I${CMAKE_CURRENT_SOURCE_DIR}/kernels/common)
    # The same program with the column code read one trip early by one vector load (BANZ_TPC_VARIANTS=
    # banz_dsv4_ep4_join6_f8:banz_dsv4_ep4_join6_ccv_f8); bit equal in kernels/tests/join6_ccv.
    banz_decode_variant(banz_dsv4_ep4_join6_ccv_f8 banz_dsv4_ep4_join6_f8
                        -I${CMAKE_CURRENT_SOURCE_DIR}/kernels/common -DSLUT_CC_AHEAD=1 -DSLUT_CC_VEC=1)
    # Kernels with several independent chains in flight, read through BANZ_TPC_VARIANTS: from 12 rows a core on
    # banz_dsv4_router_f32:banz_route_rows4_f32 and banz_dsv4_shared_mid_f8:banz_shared_act_pair_f8, for the four card
    # sum in BF16 banz_dsv4_moe_combine_f32:banz_moe_combine_rx4_f32 (64 B under the text limit); bit equal in
    # kernels/tests/rows_abreast.
    banz_decode_variant(banz_route_rows4_f32 banz_dsv4_router_f32 -I${CMAKE_CURRENT_SOURCE_DIR}/kernels/common -DRT_ROWS4=1)
    banz_decode_variant(banz_shared_act_pair_f8 banz_dsv4_shared_mid_f8 -I${CMAKE_CURRENT_SOURCE_DIR}/kernels/common -DSMF_PAIR=1)
    banz_decode_variant(banz_moe_combine_rx4_f32 banz_dsv4_moe_combine_f32
                        -I${CMAKE_CURRENT_SOURCE_DIR}/kernels/common -DCB_RX4=1)
    list(APPEND dsv41_elf_outputs ${decode_dir}/banz_route_rows4_f32.o ${decode_dir}/banz_shared_act_pair_f8.o
                ${decode_dir}/banz_moe_combine_rx4_f32.o)
    # The K-permuted pair of that loop (BANZ_DSV41_EP4_JOIN6_LU=1): the LU unpack and the SwiGLU rows in its K order in
    # one program, the routed rows in the same order in the pack; kernels/tests/ep4_lu.
    banz_decode_variant(banz_dsv4_ep4_join6_lu_f8 banz_dsv4_ep4_join6_f8 -I${CMAKE_CURRENT_SOURCE_DIR}/kernels/common
                        -DSLUT_CC_AHEAD=1 -DSLUT_CC_VEC=1 -DSLUT_LU=1 -DEP4SW_KPERM=1)
    unset(extra_decode_deps)
    banz_decode_variant(banz_dsv4_ep4_sram_pack_qman_kperm banz_dsv4_ep4_sram_pack_qman
                        -I${CMAKE_CURRENT_SOURCE_DIR}/kernels/common -DEP4Q_KPERM=1)
    list(APPEND dsv41_elf_outputs ${decode_dir}/banz_dsv4_ep4_join6_lu_f8.o
                                  ${decode_dir}/banz_dsv4_ep4_sram_pack_qman_kperm.o)
    list(APPEND dsv41_elf_outputs ${decode_dir}/banz_dsv4_ep4_join6_f8.o)
    list(APPEND dsv41_elf_outputs ${decode_dir}/banz_dsv4_ep4_join6_ccv_f8.o)
    # Same file as banz_hc_stage_q32_fast_bf16 plus L0 prefetch (BANZ_DSV41_DD_HC_STAGE_FAST=2).
    banz_decode_variant(banz_hc_stage_q32_fast_pf_bf16 banz_hc_stage_q32_fast_bf16
                        -I${CMAKE_CURRENT_SOURCE_DIR}/kernels/common -DHCQ_PREFETCH=1)
    list(APPEND dsv41_elf_outputs ${decode_dir}/banz_hc_stage_q32_fast_pf_bf16.o)
    # Its steered build (BANZ_CORE_STEER in direct decode, engine/include/banz/core/steer/steer_stage.hpp).
    banz_decode_variant(banz_hc_stage_steer_q32_bf16 banz_hc_stage_q32_fast_bf16
                        -I${CMAKE_CURRENT_SOURCE_DIR}/kernels/common -DHCQ_PREFETCH=1 -DHCQ_STEER=1)
    list(APPEND dsv41_elf_outputs ${decode_dir}/banz_hc_stage_steer_q32_bf16.o)
    # Stage counts (core part banz/core/stage_counts.hpp, writer kernels/common/banz_stage_counts_tpc.h): the EP4 pack
    # kernels that also write one count word per list section; the session loads them only with
    # BANZ_DSV41_STAGE_COUNTS=1. The plain builds keep their text.
    banz_decode_variant(banz_dsv4_ep4_sram_pack_qman_counts banz_dsv4_ep4_sram_pack_qman
                        -I${CMAKE_CURRENT_SOURCE_DIR}/kernels/common -DBANZ_PACK_STAGE_COUNTS=1)
    banz_decode_variant(banz_dsv4_ep4_router_pack_qman_counts banz_dsv4_ep4_router_pack_qman
                        -I${CMAKE_CURRENT_SOURCE_DIR}/kernels/common -DBANZ_PACK_STAGE_COUNTS=1)
    list(APPEND dsv41_elf_outputs ${decode_dir}/banz_dsv4_ep4_sram_pack_qman_counts.o
                                  ${decode_dir}/banz_dsv4_ep4_router_pack_qman_counts.o)
    # The K-permuted pack with the counts (BANZ_DSV41_EP4_JOIN6_LU=1 with the stage counts wanted).
    banz_decode_variant(banz_dsv4_ep4_sram_pack_qman_kperm_counts banz_dsv4_ep4_sram_pack_qman
                        -I${CMAKE_CURRENT_SOURCE_DIR}/kernels/common -DEP4Q_KPERM=1 -DBANZ_PACK_STAGE_COUNTS=1)
    list(APPEND dsv41_elf_outputs ${decode_dir}/banz_dsv4_ep4_sram_pack_qman_kperm_counts.o)
    # The K-permuted pack that also picks the card of an expert with a second copy (BANZ_CORE_HOLDER_LIST;
    # banz/core/experts/holder_device.hpp, kernels/tests/holder_pack).
    banz_decode_variant(banz_dsv4_ep4_sram_pack_qman_kperm_holder banz_dsv4_ep4_sram_pack_qman
                        -I${CMAKE_CURRENT_SOURCE_DIR}/kernels/common -DEP4Q_KPERM=1 -DBANZ_PACK_HOLDER=1)
    list(APPEND dsv41_elf_outputs ${decode_dir}/banz_dsv4_ep4_sram_pack_qman_kperm_holder.o)
    add_custom_target(banz_dsv41_elfs DEPENDS ${dsv41_elf_outputs})
    set(decode_dir ${CMAKE_CURRENT_BINARY_DIR}/decode_elfs)
    if(BANZ_BUILD_C2_DECODE)
        set(c2_flags -DBANZ_C2_BROADCAST_SCALES=1 -DBANZ_F8MAC_TWO_GROUPS=1 -DBANZ_F8MAC_DIRECT_ROUTE=1)
        set(decode_dir ${CMAKE_CURRENT_BINARY_DIR}/paired_down_elfs)
        banz_decode_variant(banz_paired_down banz_prmoe_f8mac_fast
                            -DBANZ_F8MAC_PAIR_N=1 -Wno-unused-function)
        add_custom_target(banz_paired_down DEPENDS ${decode_dir}/banz_paired_down.o)
        # Same optional slot, exclusively for packs verified to have K-invariant scales.
        set(decode_dir ${CMAKE_CURRENT_BINARY_DIR}/c2_paired_down_elfs)
        banz_decode_variant(banz_paired_down banz_prmoe_f8mac_fast
                            -DBANZ_F8MAC_PAIR_N=1 -DBANZ_C2_BROADCAST_SCALES=1 -Wno-unused-function)
        add_custom_target(banz_c2_paired_down DEPENDS ${decode_dir}/banz_paired_down.o)
        set(decode_dir ${CMAKE_CURRENT_BINARY_DIR}/c2_elfs)
        banz_decode_object(banz_prmoe_f8mac_fast ${c2_flags})
        banz_decode_object(banz_prmoe_f8mac_gu_swiglu_fp8 -DBANZ_GU_DIRECT_ROUTE=1 -DBANZ_C2_BROADCAST_SCALES=1)
        add_custom_target(banz_c2_decode DEPENDS ${decode_dir}/banz_prmoe_f8mac_fast.o
                          ${decode_dir}/banz_prmoe_f8mac_gu_swiglu_fp8.o)
        set(decode_dir ${CMAKE_CURRENT_BINARY_DIR}/c2_gu2_elfs)
        banz_decode_object(banz_prmoe_f8mac_gu_swiglu_fp8 -DBANZ_GU_DIRECT_ROUTE=1
                           -DBANZ_C2_BROADCAST_SCALES=1 -DBANZ_GU_TWO_STEPS=1)
        add_custom_target(banz_c2_gu2 DEPENDS ${decode_dir}/banz_prmoe_f8mac_gu_swiglu_fp8.o)
        # Optional overlay for independent routes with verified K-broadcast scales.
        set(decode_dir ${CMAKE_CURRENT_BINARY_DIR}/c2_gu_direct_elfs)
        banz_decode_object(banz_prmoe_f8mac_gu_swiglu_fp8 -DBANZ_GU_DIRECT_ROUTE=1
                           -DBANZ_C2_BROADCAST_SCALES=1 -DBANZ_GU_TWO_STEPS=1
                           -DBANZ_GU_INDEPENDENT_ROUTES=1)
        add_custom_target(banz_c2_gu_direct DEPENDS ${decode_dir}/banz_prmoe_f8mac_gu_swiglu_fp8.o)
        set(decode_dir ${CMAKE_CURRENT_BINARY_DIR}/gu_split_elfs)
        banz_decode_variant(banz_gu_split_n banz_prmoe_f8mac_gu_swiglu_fp8
                            -DBANZ_GU_SPLIT_N=1 -DBANZ_GU_TWO_STEPS=1)
        add_custom_target(banz_gu_split DEPENDS ${decode_dir}/banz_gu_split_n.o)
        # Separate overlay for verified K-broadcast expert scales only.
        # Keep the two tile launches but use the shorter inner MAC loop.
        set(decode_dir ${CMAKE_CURRENT_BINARY_DIR}/c2_gu_split_elfs)
        banz_decode_variant(banz_gu_split_n banz_prmoe_f8mac_gu_swiglu_fp8
                            -DBANZ_GU_SPLIT_N=1 -DBANZ_C2_BROADCAST_SCALES=1)
        add_custom_target(banz_c2_gu_split DEPENDS ${decode_dir}/banz_gu_split_n.o)
        set(decode_dir ${CMAKE_CURRENT_BINARY_DIR}/packed_gu_elfs)
        banz_decode_variant(banz_packed_gu banz_prmoe_f8mac_gu_swiglu_fp8
                            -DBANZ_PACKED_GU_BF16=1 -DBANZ_F8MAC_TWO_GROUPS=1 -DBANZ_GU_DIRECT_ROUTE=1)
        add_custom_target(banz_packed_gu DEPENDS ${decode_dir}/banz_packed_gu.o)
        set(decode_dir ${CMAKE_CURRENT_BINARY_DIR}/packed_gu_shared_elfs)
        banz_decode_variant(banz_packed_gu banz_prmoe_f8mac_gu_swiglu_fp8
                            -DBANZ_PACKED_GU_BF16=1 -DBANZ_PACKED_GU_SHARED_X=1
                            -DBANZ_F8MAC_TWO_GROUPS=1 -DBANZ_GU_DIRECT_ROUTE=1)
        add_custom_target(banz_packed_gu_shared DEPENDS ${decode_dir}/banz_packed_gu.o)
        foreach(threshold IN ITEMS 64 128)
            set(decode_dir ${CMAKE_CURRENT_BINARY_DIR}/c2_order${threshold}_elfs)
            banz_decode_object(banz_prmoe_f8mac_fast ${c2_flags} -DBANZ_F8MAC_EXPERT_ORDER=1
                               -DBANZ_F8MAC_ORDER_MIN=${threshold})
            add_custom_target(banz_c2_order${threshold} DEPENDS ${decode_dir}/banz_prmoe_f8mac_fast.o)
        endforeach()
        set(decode_dir ${CMAKE_CURRENT_BINARY_DIR}/c2_route_outer_elfs)
        banz_decode_object(banz_prmoe_f8mac_fast ${c2_flags} -DBANZ_F8MAC_EXPERT_ORDER=1
                           -DBANZ_F8MAC_ORDER_MIN=128 -DBANZ_F8MAC_ROUTE_OUTER=1)
        add_custom_target(banz_c2_route_outer DEPENDS ${decode_dir}/banz_prmoe_f8mac_fast.o)
        set(decode_dir ${CMAKE_CURRENT_BINARY_DIR}/decode_elfs)
    endif()
    if(BANZ_BUILD_KDA_DECODE)
        set(decode_dir ${CMAKE_CURRENT_BINARY_DIR}/kda_elfs)
        banz_decode_object(banz_glm53_kda_mega_bf16)
        banz_decode_object(banz_decode_slim_kda_bf16 -DBANZ_KDA_UNROLL_PASSES=1)
        add_custom_target(banz_kda_decode DEPENDS
            ${decode_dir}/banz_glm53_kda_mega_bf16.o ${decode_dir}/banz_decode_slim_kda_bf16.o)
        set(decode_dir ${CMAKE_CURRENT_BINARY_DIR}/kda_balanced_elfs)
        banz_decode_object(banz_glm53_kda_mega_bf16 -DBANZ_KDA_BALANCED_DECODE=1)
        add_custom_target(banz_kda_balanced DEPENDS ${decode_dir}/banz_glm53_kda_mega_bf16.o)
        set(decode_dir ${CMAKE_CURRENT_BINARY_DIR}/kda_one_elfs)
        banz_decode_variant(banz_kda_one banz_glm53_kda_mega_bf16
            -DBANZ_KDA_SINGLE_STEP -DBANZ_KDA_BALANCED_DECODE)
        add_custom_target(banz_kda_single_step DEPENDS ${decode_dir}/banz_kda_one.o)
        # Separate overlay for single-step models with a negative KDA lower bound.
        set(decode_dir ${CMAKE_CURRENT_BINARY_DIR}/kda_safe_elfs)
        banz_decode_variant(banz_kda_one banz_glm53_kda_mega_bf16
            -DBANZ_KDA_SINGLE_STEP -DBANZ_KDA_BALANCED_DECODE -DBANZ_KDA_SAFE_DECODE)
        add_custom_target(banz_kda_safe_step DEPENDS ${decode_dir}/banz_kda_one.o)
        set(decode_dir ${CMAKE_CURRENT_BINARY_DIR}/decode_elfs)
    endif()
    if(BANZ_BUILD_EXPERT_ORDER)
        set(decode_dir ${CMAKE_CURRENT_BINARY_DIR}/expert_order_elfs)
        banz_decode_object(banz_prmoe_f8mac_fast -DBANZ_F8MAC_TWO_GROUPS=1
                           -DBANZ_F8MAC_DIRECT_ROUTE=1 -DBANZ_F8MAC_EXPERT_ORDER=1)
        add_custom_target(banz_expert_order DEPENDS ${decode_dir}/banz_prmoe_f8mac_fast.o)
        set(decode_dir ${CMAKE_CURRENT_BINARY_DIR}/expert_order64_elfs)
        banz_decode_object(banz_prmoe_f8mac_fast -DBANZ_F8MAC_TWO_GROUPS=1
                           -DBANZ_F8MAC_DIRECT_ROUTE=1 -DBANZ_F8MAC_EXPERT_ORDER=1
                           -DBANZ_F8MAC_ORDER_MIN=64)
        add_custom_target(banz_expert_order64 DEPENDS ${decode_dir}/banz_prmoe_f8mac_fast.o)
        set(decode_dir ${CMAKE_CURRENT_BINARY_DIR}/decode_elfs)
    endif()
    banz_decode_object(banz_prmoe_f8mac_fast -DBANZ_F8MAC_TWO_GROUPS=1 -DBANZ_F8MAC_DIRECT_ROUTE=1)
    if(BANZ_BUILD_QWEN_DECODE)
        banz_decode_object(banz_prmoe_f8mac_gu_swiglu_fp8 -DBANZ_GU_DIRECT_ROUTE=1)
        set(gu_override ${decode_dir}/banz_prmoe_f8mac_gu_swiglu_fp8.o)
        set(gdn_range -DBANZ_GDN_BATCH_RANGE=1)
    endif()
    set(extra_decode_deps ${CMAKE_CURRENT_SOURCE_DIR}/kernels/src/banz_qwen4_gdn_update.inc)
    if(BANZ_BUILD_QWEN_DECODE)
        set(decode_dir ${CMAKE_CURRENT_BINARY_DIR}/hc_decode_elfs)
        banz_decode_variant(banz_hc_act qwen4_hc_ops_bf16 -DBANZ_HC_MODE=0)
        banz_decode_variant(banz_hc_mean qwen4_hc_ops_bf16 -DBANZ_HC_MODE=1)
        banz_decode_variant(banz_hc_epi qwen4_hc_pre_fused_bf16 -DBANZ_HC_EPILOGUE_ONLY=1)
        add_custom_target(banz_hc_decode DEPENDS ${decode_dir}/banz_hc_act.o
                          ${decode_dir}/banz_hc_mean.o ${decode_dir}/banz_hc_epi.o)
        set(decode_dir ${CMAKE_CURRENT_BINARY_DIR}/gdn_decode_elfs)
        banz_decode_variant(banz_gdn_decode banz_qwen4_gdn_mega_24tpc_bf16
                            -DBANZ_GDN_SINGLE_STEP=1 -DBANZ_GDN_BATCH_RANGE=1
                            -DBANZ_GDN_DECODE_ONLY=1)
        add_custom_target(banz_gdn_decode DEPENDS ${decode_dir}/banz_gdn_decode.o)
        set(decode_dir ${CMAKE_CURRENT_BINARY_DIR}/decode_elfs)
    endif()
    banz_decode_object(banz_qwen4_gdn_mega_24tpc_bf16 -DBANZ_GDN_SINGLE_STEP=1 ${gdn_range})
    add_custom_target(banz_decode_fast_elfs DEPENDS
        ${decode_dir}/banz_prmoe_f8mac_fast.o ${decode_dir}/banz_qwen4_gdn_mega_24tpc_bf16.o ${gu_override})
    if(BANZ_BUILD_QWEN_DECODE)
        add_executable(banz_qwen4_decode tools/banz_qwen4_runner.cpp)
        target_compile_definitions(banz_qwen4_decode PRIVATE BANZ_GDN_BATCH_RANGE=1)
        target_include_directories(banz_qwen4_decode PRIVATE engine/include tools)
        target_compile_options(banz_qwen4_decode PRIVATE -O2 -march=native -Wall -Wextra -Werror
            $<$<CXX_COMPILER_ID:GNU>:-Wno-maybe-uninitialized>)
        target_link_libraries(banz_qwen4_decode PRIVATE banz_f1 pthread dl rt)
        add_dependencies(banz_qwen4_decode banz_decode_fast_elfs)
        if(BANZ_BUILD_C2_DECODE)
            # Isolated overlay for verified K-broadcast Qwen C2 packs. Select
            # the two-step GU explicitly so a directory copy cannot replace
            # it with the generic kernel of the same name.
            set(qwen_c2_dir ${CMAKE_CURRENT_BINARY_DIR}/qwen_c2_elfs)
            set(qwen_c2_inputs
                c2_elfs/banz_prmoe_f8mac_fast.o
                c2_gu2_elfs/banz_prmoe_f8mac_gu_swiglu_fp8.o
                decode_elfs/banz_qwen4_gdn_mega_24tpc_bf16.o
                gdn_decode_elfs/banz_gdn_decode.o
                gu_split_elfs/banz_gu_split_n.o
                selection_elfs/banz_greedy_token_bf16.o
                selection_elfs/moe_router_topk_bf16.o)
            add_custom_target(banz_qwen_c2_overlay
                COMMAND ${CMAKE_COMMAND} -E make_directory ${qwen_c2_dir}
                COMMAND ${CMAKE_COMMAND} -E copy_if_different ${qwen_c2_inputs} ${qwen_c2_dir}
                WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
                VERBATIM)
            add_dependencies(banz_qwen_c2_overlay banz_c2_decode banz_c2_gu2
                banz_decode_fast_elfs banz_gdn_decode banz_gu_split banz_decode_selection)
        endif()
        if(BANZ_BUILD_WAVE_FP32)
            set(wave_src ${CMAKE_CURRENT_SOURCE_DIR}/kernels/src/banz_moe_mme_ops_bf16.c)
            set(wave_obj ${decode_dir}/banz_moe_mme_ops_wide.o)
            add_custom_command(OUTPUT ${wave_obj}
                COMMAND ${CMAKE_COMMAND} -E make_directory ${decode_dir}
                COMMAND ${BANZ_TPC_CLANG} -march=gaudi2 -O2 -Wall -Wextra -Werror
                    -DBANZ_WAVE_FP32_PARTIALS=1 -c ${wave_src} -o ${wave_obj}
                DEPENDS ${wave_src} ${decode_headers} VERBATIM)
            add_executable(banz_qwen4_wave_fp32 tools/banz_qwen4_runner.cpp)
            target_include_directories(banz_qwen4_wave_fp32 PRIVATE engine/include tools)
            add_custom_target(banz_wave_fp32_elf DEPENDS ${wave_obj})
            add_dependencies(banz_qwen4_wave_fp32 banz_decode_fast_elfs banz_wave_fp32_elf)
            target_compile_definitions(banz_qwen4_wave_fp32 PRIVATE BANZ_GDN_BATCH_RANGE=1 BANZ_WAVE_FP32_PARTIALS=1)
            target_compile_options(banz_qwen4_wave_fp32 PRIVATE -O2 -march=native -Wall -Wextra -Werror
                $<$<CXX_COMPILER_ID:GNU>:-Wno-maybe-uninitialized>)
            target_link_libraries(banz_qwen4_wave_fp32 PRIVATE banz_f1 pthread dl rt)
        endif()
    endif()
endif()

option(BANZ_BUILD_COMPACT_RUNNERS "Build isolated v5 compact expert runners and matching packer" OFF)
if(BANZ_BUILD_COMPACT_RUNNERS)
    find_program(BANZ_TPC_CLANG tpc-clang HINTS /opt/habanalabs/bin REQUIRED)
    set(pack_src ${CMAKE_CURRENT_SOURCE_DIR}/kernels/src/banz_moe_dedup_pack_f8_bf16.c)
    set(pack_obj ${CMAKE_CURRENT_BINARY_DIR}/compact_elfs/banz_moe_dedup_pack_compact_v5.o)
    file(GLOB pack_headers CONFIGURE_DEPENDS kernels/common/*.h)
    add_custom_command(OUTPUT ${pack_obj}
        COMMAND ${CMAKE_COMMAND} -E make_directory ${CMAKE_CURRENT_BINARY_DIR}/compact_elfs
        COMMAND ${BANZ_TPC_CLANG} -march=gaudi2 -O2 -Wall -Wextra -Werror
                -I${CMAKE_CURRENT_SOURCE_DIR}/kernels/common -c ${pack_src} -o ${pack_obj}
        DEPENDS ${pack_src} ${pack_headers} VERBATIM)
    add_custom_target(banz_compact_packer DEPENDS ${pack_obj})
    add_custom_target(banz_compact_runners)
    foreach(model IN ITEMS qwen4 glm53)
        set(runner banz_${model}_compact_runner)
        add_executable(${runner} tools/banz_${model}_runner.cpp)
        target_compile_definitions(${runner} PRIVATE BANZ_COMPACT_V5=1)
        target_include_directories(${runner} PRIVATE engine/include tools)
        target_compile_options(${runner} PRIVATE -O2 -march=native -Wall -Wextra -Werror
            $<$<CXX_COMPILER_ID:GNU>:-Wno-maybe-uninitialized>)
        target_link_libraries(${runner} PRIVATE banz_f1 pthread dl rt)
        add_dependencies(${runner} banz_compact_packer)
        add_dependencies(banz_compact_runners ${runner})
    endforeach()
endif()

option(BANZ_BUILD_COMPACT_BENCH "Build CPU single-layer OpenBLAS benchmark" OFF)
if(BANZ_BUILD_COMPACT_BENCH)
    find_library(BANZ_OPENBLAS openblas REQUIRED)
    add_executable(banz_compact_expert_bench tools/banz_compact_expert_bench.cpp)
    target_link_libraries(banz_compact_expert_bench PRIVATE ${BANZ_OPENBLAS})
    target_include_directories(banz_compact_expert_bench PRIVATE engine/include)
    target_compile_options(banz_compact_expert_bench PRIVATE -O2 -Wall -Wextra -Werror)
endif()
if(BANZ_BUILD_TESTS)
    enable_testing()
    foreach(component IN ITEMS hbm_stream_scheduler layer_fusion_planner layer_graph_trace prepared_trace compact_experts hbm_window)
        set(test_target test_banz_${component})
        add_executable(${test_target} tests/${test_target}.cpp)
        target_link_libraries(${test_target} PRIVATE banz_hbm_stream_scheduler)
        target_compile_options(${test_target} PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
        add_test(NAME ${test_target} COMMAND ${test_target})
    endforeach()
    # The trace bridge calls ge::LayerOpNode::referenced_kernels(), which lives in banz_f1.
    target_link_libraries(test_banz_layer_graph_trace PRIVATE banz_f1)
    add_executable(test_banz_phase0
        engine/tests/test_phase0_contracts.cpp
    )
    target_link_libraries(test_banz_phase0 PRIVATE banz_f1)
    target_compile_options(test_banz_phase0 PRIVATE -Wall -Wextra -Wpedantic -O2)
    add_test(NAME banz_phase0_contracts COMMAND test_banz_phase0)

    add_executable(test_banz_async_mtp
        engine/tests/test_async_mtp.cpp
    )
    target_link_libraries(test_banz_async_mtp PRIVATE banz_f1)
    target_compile_options(test_banz_async_mtp PRIVATE -Wall -Wextra -Wpedantic -O2)
    add_test(NAME banz_async_mtp COMMAND test_banz_async_mtp)

    add_executable(test_banz_step_executor
        engine/tests/test_step_executor.cpp
    )
    target_compile_definitions(test_banz_step_executor PRIVATE BANZ_REPO_ROOT="${CMAKE_CURRENT_SOURCE_DIR}")
    target_link_libraries(test_banz_step_executor PRIVATE banz_f1)
    target_compile_options(test_banz_step_executor PRIVATE -Wall -Wextra -Wpedantic -O2)
    add_test(NAME banz_step_executor COMMAND test_banz_step_executor)

    add_executable(test_banz_spec_coverage
        engine/tests/test_spec_coverage.cpp
    )
    target_link_libraries(test_banz_spec_coverage PRIVATE banz_f1)
    target_compile_options(test_banz_spec_coverage PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME banz_spec_coverage COMMAND test_banz_spec_coverage ${CMAKE_CURRENT_SOURCE_DIR}/models)

    # F-2 spec fields (docs/plans/dsv41-tp4.md): each key read, lowered, or refused by name.
    add_executable(test_banz_spec_fields
        engine/tests/test_spec_fields.cpp
    )
    target_link_libraries(test_banz_spec_fields PRIVATE banz_f1)
    target_compile_options(test_banz_spec_fields PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME banz_spec_fields COMMAND test_banz_spec_fields ${CMAKE_CURRENT_SOURCE_DIR}/models)

    # Kernel argument binders and weight upload (B8). Each test takes the tree root.
    # DeepSeek V4.1 kernel binders (B11).
    add_executable(test_dsv4_binders engine/tests/test_dsv4_binders.cpp)
    target_link_libraries(test_dsv4_binders PRIVATE banz_f1)
    target_compile_options(test_dsv4_binders PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME test_dsv4_binders COMMAND test_dsv4_binders)
    # DeepSeek V4.1 P1 kernel binders: FP8 expand, sparse dispatch, FP4 routed GEMV.
    add_executable(test_dsv4_moe_binders engine/tests/test_dsv4_moe_binders.cpp)
    target_link_libraries(test_dsv4_moe_binders PRIVATE banz_f1)
    target_compile_options(test_dsv4_moe_binders PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME test_dsv4_moe_binders COMMAND test_dsv4_moe_binders)
    # The live step dispatch against a recording LaunchPort, no card (docs/plans/dsv41-step-driver.md step 1).
    add_executable(test_launch_port engine/tests/test_launch_port.cpp)
    target_link_libraries(test_launch_port PRIVATE banz_f1)
    target_compile_options(test_launch_port PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME test_launch_port COMMAND test_launch_port ${CMAKE_CURRENT_SOURCE_DIR})
    add_executable(test_core_part_launch engine/tests/test_core_part_launch.cpp)
    target_link_libraries(test_core_part_launch PRIVATE banz_f1)
    target_compile_options(test_core_part_launch PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME test_core_part_launch COMMAND test_core_part_launch)
    add_executable(test_core_steer_hook engine/tests/test_core_steer_hook.cpp)
    target_link_libraries(test_core_steer_hook PRIVATE banz_f1)
    target_compile_options(test_core_steer_hook PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME test_core_steer_hook COMMAND test_core_steer_hook)
    add_executable(test_core_steer_chain engine/tests/test_core_steer_chain.cpp)
    target_link_libraries(test_core_steer_chain PRIVATE banz_f1)
    target_compile_options(test_core_steer_chain PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME test_core_steer_chain COMMAND test_core_steer_chain ${CMAKE_CURRENT_SOURCE_DIR})
    add_executable(test_core_steer_stage engine/tests/test_core_steer_stage.cpp)
    target_link_libraries(test_core_steer_stage PRIVATE banz_f1)
    target_compile_options(test_core_steer_stage PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME test_core_steer_stage COMMAND test_core_steer_stage)
    add_executable(test_core_steer_session engine/tests/test_core_steer_session.cpp)
    target_link_libraries(test_core_steer_session PRIVATE banz_f1)
    target_compile_options(test_core_steer_session PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME test_core_steer_session COMMAND test_core_steer_session)
    # Core dry launch lines (engine/include/banz/core/dry_launch.hpp): the format the integrator's dry check diffs.
    add_executable(test_core_dry_launch engine/tests/test_core_dry_launch.cpp)
    target_link_libraries(test_core_dry_launch PRIVATE banz_f1)
    target_compile_options(test_core_dry_launch PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME test_core_dry_launch COMMAND test_core_dry_launch)
    # The rows of a step against the seats of their chats (engine/include/banz/core/serve/seat_rows.hpp, BANZ_CORE_SEAT_ROWS).
    add_executable(test_core_seat_rows engine/tests/test_core_seat_rows.cpp)
    target_link_libraries(test_core_seat_rows PRIVATE banz_f1)
    target_compile_options(test_core_seat_rows PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME test_core_seat_rows COMMAND test_core_seat_rows)
    # The rows of one prompt step (engine/include/banz/core/prompt_rows.hpp).
    add_executable(test_core_prompt_rows engine/tests/test_core_prompt_rows.cpp)
    target_include_directories(test_core_prompt_rows PRIVATE engine/include)
    target_compile_options(test_core_prompt_rows PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME test_core_prompt_rows COMMAND test_core_prompt_rows)
    # Core stdio protocol (engine/include/banz/core/stdio): escape, cancel set, parser settings, frames.
    add_executable(test_core_stdio engine/tests/test_core_stdio.cpp)
    target_link_libraries(test_core_stdio PRIVATE banz_f1)
    target_compile_options(test_core_stdio PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME test_core_stdio COMMAND test_core_stdio)
    # Core chat end rule (engine/include/banz/core/serve/chat_end.hpp): stop, length or error after a sent token.
    add_executable(test_core_chat_end engine/tests/test_core_chat_end.cpp)
    target_link_libraries(test_core_chat_end PRIVATE banz_f1)
    target_compile_options(test_core_chat_end PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME test_core_chat_end COMMAND test_core_chat_end)
    # A card replaced by written replies (engine/include/banz/core/serve/stand_in.hpp), for rehearsals of a card session.
    add_executable(test_core_stand_in engine/tests/test_core_stand_in.cpp)
    target_link_libraries(test_core_stand_in PRIVATE banz_f1)
    target_compile_options(test_core_stand_in PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME test_core_stand_in COMMAND test_core_stand_in)
    # How a runner ends (engine/include/banz/core/serve/line_reader.hpp): by itself after "shutdown", stdin open or not.
    add_executable(test_core_stdin_end engine/tests/test_core_stdin_end.cpp)
    target_link_libraries(test_core_stdin_end PRIVATE banz_f1 pthread)
    target_compile_options(test_core_stdin_end PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME core_stdin_end COMMAND test_core_stdin_end)
    set_tests_properties(core_stdin_end PROPERTIES TIMEOUT 120)
    # Card attention decisions (engine/include/banz/core/attention/card_attn.hpp): key list runs, step admission.
    add_executable(test_core_card_attn engine/tests/test_core_card_attn.cpp)
    target_link_libraries(test_core_card_attn PRIVATE banz_f1)
    target_compile_options(test_core_card_attn PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME test_core_card_attn COMMAND test_core_card_attn)
    # Live short-MLA 6x128 dispatch checks and host reference (engine/include/banz/core/attention/dd_mme_attn.hpp).
    add_executable(test_core_dd_short_mla engine/tests/test_core_dd_short_mla.cpp)
    target_include_directories(test_core_dd_short_mla PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
    target_compile_options(test_core_dd_short_mla PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME test_core_dd_short_mla COMMAND test_core_dd_short_mla)
    # EP4 skew balance holder planning checks (engine/include/banz/core/experts/holder_copies.hpp).
    add_executable(test_core_ep4_skew_balance engine/tests/test_core_ep4_skew_balance.cpp)
    target_link_libraries(test_core_ep4_skew_balance PRIVATE banz_f1)
    target_compile_options(test_core_ep4_skew_balance PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME test_core_ep4_skew_balance COMMAND test_core_ep4_skew_balance)
    # The serve loop's one request type (engine/include/banz/core/serve/request.hpp), filled by both protocol parsers.
    add_executable(test_serve_request tools/test_serve_request.cpp)
    target_link_libraries(test_serve_request PRIVATE banz_f1)
    target_compile_options(test_serve_request PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME test_serve_request COMMAND test_serve_request)
    # A reply held to its request's answer format (engine/include/banz/core/guided), alone and in the serve loop.
    foreach(name test_core_guided test_core_guided_serve)
        add_executable(${name} engine/tests/${name}.cpp)
        target_link_libraries(${name} PRIVATE banz_f1)
        target_compile_options(${name} PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
        add_test(NAME ${name} COMMAND ${name})
    endforeach()
    add_executable(test_core_spec_decoder engine/tests/test_core_spec_decoder.cpp)
    target_link_libraries(test_core_spec_decoder PRIVATE banz_f1)
    target_compile_options(test_core_spec_decoder PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME test_core_spec_decoder COMMAND test_core_spec_decoder)
    # Every word drawn at a temperature lies in its chat's min_p, top_k, top_p set and has its chances, drafts or not.
    add_executable(test_core_picker_set engine/tests/test_core_picker_set.cpp)
    target_link_libraries(test_core_picker_set PRIVATE banz_f1)
    target_compile_options(test_core_picker_set PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME test_core_picker_set COMMAND test_core_picker_set)
    # The final logits softcap on every draw, draft and check (engine/include/banz/core/sampling/logit_softcap.hpp).
    add_executable(test_logit_softcap tools/test_logit_softcap.cpp)
    target_link_libraries(test_logit_softcap PRIVATE banz_f1)
    target_compile_options(test_logit_softcap PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME test_logit_softcap COMMAND test_logit_softcap ${CMAKE_CURRENT_SOURCE_DIR}/models)
    # The position plan a layer: rope theta (0 = none) and window (engine/include/banz/core/attention/layer_position_plan.hpp).
    add_executable(test_layer_position_plan tools/test_layer_position_plan.cpp)
    target_include_directories(test_layer_position_plan PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/engine/tests)
    target_link_libraries(test_layer_position_plan PRIVATE banz_f1)
    target_compile_options(test_layer_position_plan PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME test_layer_position_plan COMMAND test_layer_position_plan ${CMAKE_CURRENT_SOURCE_DIR}/models)
    # Norm, gate and head factor forms of a dense gated model, spec to launch arguments (engine/src/layer_graph.cpp).
    add_executable(test_core_norm_forms engine/tests/test_core_norm_forms.cpp)
    target_link_libraries(test_core_norm_forms PRIVATE banz_f1)
    target_compile_options(test_core_norm_forms PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME test_core_norm_forms COMMAND test_core_norm_forms ${CMAKE_CURRENT_SOURCE_DIR}/engine/tests/data
             ${CMAKE_CURRENT_SOURCE_DIR}/models)
    # The step launches both Qwen4 runners share (tools/banz_qwen4_step_launches.hpp) against their frozen fields.
    add_executable(test_qwen4_step_launches tests/test_qwen4_step_launches.cpp)
    target_include_directories(test_qwen4_step_launches PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tools)
    target_link_libraries(test_qwen4_step_launches PRIVATE banz_f1)
    target_compile_options(test_qwen4_step_launches PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME test_qwen4_step_launches COMMAND test_qwen4_step_launches)
    # Qwen4 on the core serve loop with a fake engine and a fake cluster (tools/banz_qwen4_core_serve.hpp).
    add_executable(test_qwen4_core_serve_loop tools/test_qwen4_core_serve_loop.cpp)
    target_link_libraries(test_qwen4_core_serve_loop PRIVATE banz_f1 banz_core_kv_pool pthread)
    target_compile_options(test_qwen4_core_serve_loop PRIVATE -O2 -march=native -Wall -Wextra -Werror
                           $<$<CXX_COMPILER_ID:GNU>:-Wno-maybe-uninitialized>)
    add_test(NAME test_qwen4_core_serve_loop COMMAND test_qwen4_core_serve_loop)
    # Its start of the loop on a recording cluster, the launches of lone chats against those of its deleted own loop.
    add_executable(test_qwen4_tp_core_card tools/test_qwen4_tp_core_card.cpp)
    target_link_libraries(test_qwen4_tp_core_card PRIVATE banz_f1 banz_core_kv_pool banz_core_sched pthread)
    target_compile_options(test_qwen4_tp_core_card PRIVATE -O2 -march=native -Wall -Wextra -Werror
                           $<$<CXX_COMPILER_ID:GNU>:-Wno-maybe-uninitialized>)
    add_test(NAME test_qwen4_tp_core_card COMMAND test_qwen4_tp_core_card
             ${CMAKE_CURRENT_SOURCE_DIR}/tools/data/qwen4_tp_own_loop_calls.txt)
    # The same for the one card runner: its start of the loop on a recording engine, against its deleted own loop.
    add_executable(test_qwen4_core_card tools/test_qwen4_core_card.cpp)
    target_link_libraries(test_qwen4_core_card PRIVATE banz_f1 banz_core_sched pthread)
    target_compile_options(test_qwen4_core_card PRIVATE -O2 -march=native -Wall -Wextra -Werror
                           $<$<CXX_COMPILER_ID:GNU>:-Wno-maybe-uninitialized>)
    add_test(NAME test_qwen4_core_card COMMAND test_qwen4_core_card
             ${CMAKE_CURRENT_SOURCE_DIR}/tools/data/qwen4_card_own_loop_calls.txt)
    add_test(NAME test_qwen4_core_card_pictures COMMAND test_qwen4_core_card pictures)

    # Key lists once a KV group (engine/include/banz/core/attention/kv_group_keys.hpp, BANZ_ATTN_GROUP_KEYS).
    add_executable(test_core_kv_group_keys engine/tests/test_core_kv_group_keys.cpp)
    target_link_libraries(test_core_kv_group_keys PRIVATE banz_f1)
    target_compile_options(test_core_kv_group_keys PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME test_core_kv_group_keys COMMAND test_core_kv_group_keys)
    # Window aware KV bytes (engine/include/banz/core/kv_window_bytes.hpp), no card.
    add_executable(test_core_kv_window_bytes engine/tests/test_core_kv_window_bytes.cpp)
    target_link_libraries(test_core_kv_window_bytes PRIVATE banz_f1)
    target_compile_options(test_core_kv_window_bytes PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME test_core_kv_window_bytes COMMAND test_core_kv_window_bytes)
    # Rope theta a layer, none on some (engine/include/banz/core/attention/layer_position_plan.hpp), no card.
    add_executable(test_core_layer_position_plan engine/tests/test_core_layer_position_plan.cpp)
    target_link_libraries(test_core_layer_position_plan PRIVATE banz_f1)
    target_compile_options(test_core_layer_position_plan PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME test_core_layer_position_plan COMMAND test_core_layer_position_plan)
    # Final logits softcap (engine/include/banz/core/sampling/logit_softcap.hpp), no card.
    add_executable(test_core_logit_softcap engine/tests/test_core_logit_softcap.cpp)
    target_link_libraries(test_core_logit_softcap PRIVATE banz_f1)
    target_compile_options(test_core_logit_softcap PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME test_core_logit_softcap COMMAND test_core_logit_softcap)
    # The activation plan of a compiled step, no card (docs/plans/dsv41-step-driver.md step 2).
    add_executable(test_activation_plan engine/tests/test_activation_plan.cpp)
    target_link_libraries(test_activation_plan PRIVATE banz_f1)
    target_compile_options(test_activation_plan PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME test_activation_plan COMMAND test_activation_plan ${CMAKE_CURRENT_SOURCE_DIR})
    # In place all-reduce bytes held until the next all-reduce (common plan rule), no card.
    add_executable(test_plan_hold_inplace engine/tests/test_plan_hold_inplace.cpp)
    target_include_directories(test_plan_hold_inplace PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tools)
    target_link_libraries(test_plan_hold_inplace PRIVATE banz_f1 pthread)
    target_compile_options(test_plan_hold_inplace PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME test_plan_hold_inplace COMMAND test_plan_hold_inplace ${CMAKE_CURRENT_SOURCE_DIR})
    # The RoPE tables of the 1214 against model.py, no card (docs/plans/dsv41-step-driver.md step 6).
    add_executable(test_rope_table engine/tests/test_rope_table.cpp)
    target_link_libraries(test_rope_table PRIVATE banz_f1)
    target_compile_options(test_rope_table PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME test_rope_table COMMAND test_rope_table ${CMAKE_CURRENT_SOURCE_DIR})
    # The 1214 weight slots of a compiled graph and their binding, no card (docs/plans/dsv41-step-driver.md step 5).
    add_executable(test_dsv41_weights engine/tests/test_dsv41_weights.cpp)
    target_link_libraries(test_dsv41_weights PRIVATE banz_f1)
    target_compile_options(test_dsv41_weights PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME test_dsv41_weights COMMAND test_dsv41_weights ${CMAKE_CURRENT_SOURCE_DIR})
    add_executable(test_dsv41_mtp_graph engine/tests/test_dsv41_mtp_graph.cpp)
    target_link_libraries(test_dsv41_mtp_graph PRIVATE banz_f1)
    target_compile_options(test_dsv41_mtp_graph PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME test_dsv41_mtp_graph COMMAND test_dsv41_mtp_graph)
    # The 1214 card upload: own rank file plus every rank's shared expert pieces, no card (step 5, owner 12-16 11:3x PM).
    add_executable(test_dsv41_upload engine/tests/test_dsv41_upload.cpp)
    target_link_libraries(test_dsv41_upload PRIVATE banz_f1)
    target_compile_options(test_dsv41_upload PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME test_dsv41_upload COMMAND test_dsv41_upload)
    add_executable(test_load_plan engine/tests/test_load_plan.cpp)
    target_link_libraries(test_load_plan PRIVATE banz_f1)
    target_compile_options(test_load_plan PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME test_load_plan COMMAND test_load_plan ${CMAKE_CURRENT_BINARY_DIR}/load_plan_scratch)
    add_executable(test_load_dryrun engine/tests/test_load_dryrun.cpp)
    target_link_libraries(test_load_dryrun PRIVATE banz_f1)
    target_compile_options(test_load_dryrun PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME test_load_dryrun COMMAND test_load_dryrun)
    add_executable(test_load_exec engine/tests/test_load_exec.cpp)
    target_link_libraries(test_load_exec PRIVATE banz_f1)
    target_compile_options(test_load_exec PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME test_load_exec COMMAND test_load_exec ${CMAKE_CURRENT_BINARY_DIR}/load_exec_scratch)
    add_executable(test_pack_load engine/tests/test_pack_load.cpp)
    target_link_libraries(test_pack_load PRIVATE banz_f1)
    target_compile_options(test_pack_load PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME test_pack_load COMMAND test_pack_load ${CMAKE_CURRENT_BINARY_DIR}/pack_load_scratch)
    add_executable(test_pack_table engine/tests/test_pack_table.cpp)
    target_link_libraries(test_pack_table PRIVATE banz_f1)
    target_compile_options(test_pack_table PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME test_pack_table COMMAND test_pack_table ${CMAKE_CURRENT_BINARY_DIR}/pack_table_scratch)
    add_executable(test_load_real engine/tests/test_load_real.cpp)
    target_link_libraries(test_load_real PRIVATE banz_f1)
    target_compile_options(test_load_real PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    # The live Qwen4 pack against the runner's loader, when the pack is mounted (reads 38 GB read only, minutes).
    if(EXISTS /data/banz-packs/qwen4_tp1_g2fp8_nfast_c2/rank0.bnzw)
        add_test(NAME test_load_real_qwen4 COMMAND test_load_real qwen4 ${CMAKE_CURRENT_SOURCE_DIR}/models/qwen4_35b_a3b.json
                 /data/banz-packs/qwen4_tp1_g2fp8_nfast_c2 262144 8)
        set_tests_properties(test_load_real_qwen4 PROPERTIES RUN_SERIAL TRUE TIMEOUT 1800)
    endif()
    # Dry runs of every layout from the live packs' tables (no tensor data is read), the Qwen4 TP1, TP2 and TP4 and the
    # DeepSeek TP4 against the real packs.
    set(QWEN4_PACKS /data/banz-packs)
    if(EXISTS ${QWEN4_PACKS}/qwen4_tp4_g2fp8_nfast/rank0.bnzw AND EXISTS ${QWEN4_PACKS}/qwen4_tp2_g2fp8_nfast/rank0.bnzw
       AND EXISTS ${QWEN4_PACKS}/qwen4_tp1_g2fp8_nfast/rank0.bnzw)
        add_test(NAME test_load_dryrun_qwen4 COMMAND test_load_real dryrun ${CMAKE_CURRENT_SOURCE_DIR}/models/qwen4_35b_a3b.json qwen4
                 ${QWEN4_PACKS}/qwen4_tp4_g2fp8_nfast TP1=${QWEN4_PACKS}/qwen4_tp1_g2fp8_nfast TP2=${QWEN4_PACKS}/qwen4_tp2_g2fp8_nfast
                 TP4=${QWEN4_PACKS}/qwen4_tp4_g2fp8_nfast TP8 EP4 EP8)
    endif()
    # The DeepSeek TP4 plan, every block of all four ranks, against what today code planned (golden dumped from the code
    # before the loader move, engine/tests/data/load_dsv41_golden; reads the pack tables only, seconds).
    if(EXISTS /mnt/data1/banz-packs/deepseek_v4_1_flash_1214_tp4/manifest.json)
        add_test(NAME test_load_real_dsv41 COMMAND test_load_real dsv41 ${CMAKE_CURRENT_SOURCE_DIR}/models/deepseek_v4_1_flash_1214.json
                 /mnt/data1/banz-packs/deepseek_v4_1_flash_1214_tp4 ${CMAKE_CURRENT_SOURCE_DIR}/engine/tests/data/load_dsv41_golden)
        set_tests_properties(test_load_real_dsv41 PROPERTIES TIMEOUT 600)
    endif()
    if(EXISTS /mnt/data1/banz-packs/deepseek_v4_1_flash_1214_tp4/manifest.json)
        add_test(NAME test_load_dryrun_dsv41 COMMAND test_load_real dryrun ${CMAKE_CURRENT_SOURCE_DIR}/models/deepseek_v4_1_flash_1214.json dsv41
                 /mnt/data1/banz-packs/deepseek_v4_1_flash_1214_tp4 TP1 TP2 TP4=/mnt/data1/banz-packs/deepseek_v4_1_flash_1214_tp4 TP8 EP4 EP8)
    endif()
    # The 1214 expanded GEMMs as N tiles of SRAM buffers, no card (step 5d part 2, owner 12-16 11:3x PM ET).
    add_executable(test_dsv41_tiles engine/tests/test_dsv41_tiles.cpp)
    target_link_libraries(test_dsv41_tiles PRIVATE banz_f1)
    target_compile_options(test_dsv41_tiles PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME test_dsv41_tiles COMMAND test_dsv41_tiles ${CMAKE_CURRENT_SOURCE_DIR})
    add_executable(test_dsv41_tile_records engine/tests/test_dsv41_tile_records.cpp)
    target_link_libraries(test_dsv41_tile_records PRIVATE banz_f1)
    target_compile_options(test_dsv41_tile_records PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME test_dsv41_tile_records COMMAND test_dsv41_tile_records ${CMAKE_CURRENT_SOURCE_DIR})

    # P6: the 1214 engram host side (n-gram hash, host table gather) against engram.py and model.py on P2's prompts.
    # The row checks read the 203 GB host table: -DBANZ_DSV41_ENGRAM_TABLE=<pack>/engram_host_table.bin (- skips them).
    set(BANZ_DSV41_ENGRAM_TABLE "-" CACHE STRING "The 1214 engram host table for test_dsv41_engram ('-': hash only)")
    add_executable(test_dsv41_engram engine/tests/test_dsv41_engram.cpp)
    target_link_libraries(test_dsv41_engram PRIVATE banz_f1)
    target_compile_options(test_dsv41_engram PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME test_dsv41_engram COMMAND test_dsv41_engram
              "${CMAKE_CURRENT_SOURCE_DIR}/engine/tests/data/dsv41_engram" "${BANZ_DSV41_ENGRAM_TABLE}" "${CMAKE_CURRENT_BINARY_DIR}")
    add_executable(banz_dsv41_engram_bench addons/dsv41/tools/banz_dsv41_engram_bench.cpp)
    target_include_directories(banz_dsv41_engram_bench PRIVATE engine/tests)
    target_link_libraries(banz_dsv41_engram_bench PRIVATE banz_f1)
    target_compile_options(banz_dsv41_engram_bench PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    # P6: the engram rows' host to card copy per step on rank 0's module (sync and async PDMA), one card, no kernels.
    add_executable(banz_dsv41_engram_h2d addons/dsv41/tools/banz_dsv41_engram_h2d.cpp)
    target_link_libraries(banz_dsv41_engram_h2d PRIVATE banz_f1)
    target_compile_options(banz_dsv41_engram_h2d PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)

    add_executable(banz_engram_keeper tools/banz_engram_keeper.cpp)
    target_link_libraries(banz_engram_keeper PRIVATE banz_f1)
    target_compile_options(banz_engram_keeper PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)

    add_executable(test_engram_residency engine/tests/test_engram_residency.cpp)
    target_include_directories(test_engram_residency PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tools)
    target_link_libraries(test_engram_residency PRIVATE banz_f1)
    target_compile_options(test_engram_residency PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME test_engram_residency COMMAND test_engram_residency
             "${CMAKE_CURRENT_BINARY_DIR}/test_scratch/engram_residency")

    # coreshare2: the core n-gram host table (banz/core/ngram_table.hpp) and both model forms on it against the frozen
    # DeepSeek engram and Qwen4 PLE forms (synthetic tables, the Qwen4 one sparse in its real 20 GB layout).
    add_executable(test_core_ngram_table engine/tests/test_core_ngram_table.cpp)
    target_include_directories(test_core_ngram_table PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tools)
    target_link_libraries(test_core_ngram_table PRIVATE banz_f1)
    target_compile_options(test_core_ngram_table PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME core_ngram_table COMMAND test_core_ngram_table
             "${CMAKE_CURRENT_BINARY_DIR}/test_scratch/core_ngram_table")

    # docs/plans/dsv41-step-driver.md step 3 (e2 HANDOFF C1): the 1214 rank driver runs the layer 0 probe through the
    # live dispatch on the recording port at TP4.
    add_executable(test_dsv41_driver engine/tests/test_dsv41_driver.cpp)
    target_link_libraries(test_dsv41_driver PRIVATE banz_f1)
    target_compile_options(test_dsv41_driver PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME test_dsv41_driver COMMAND test_dsv41_driver ${CMAKE_CURRENT_SOURCE_DIR})
    # BANZ_DSV41_SINK_LEAN (dsv41_sink_lean.hpp): the lean sink build's fit per bound launch, the binder switch and the
    # boot load; given a kernel folder as its argument also the folder's lean ELF. CPU only.
    add_executable(test_dsv41_sink_lean engine/tests/test_dsv41_sink_lean.cpp)
    target_link_libraries(test_dsv41_sink_lean PRIVATE banz_f1)
    target_compile_options(test_dsv41_sink_lean PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME test_dsv41_sink_lean COMMAND test_dsv41_sink_lean)
    # The 1214 serving fast path: the MME output C row pitch (P13), sparse routed experts, padded row buckets with the
    # reused plan and kept prepared launches, the fallback counter and the one row dual-step bypass. CPU only.
    add_executable(test_dsv41_fast_path engine/tests/test_dsv41_fast_path.cpp)
    target_link_libraries(test_dsv41_fast_path PRIVATE banz_f1)
    target_compile_options(test_dsv41_fast_path PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME test_dsv41_fast_path COMMAND test_dsv41_fast_path ${CMAKE_CURRENT_SOURCE_DIR})

    add_executable(test_core_tight_m_packing engine/tests/test_core_tight_m_packing.cpp)
    target_include_directories(test_core_tight_m_packing PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tools)
    target_link_libraries(test_core_tight_m_packing PRIVATE banz_f1)
    target_compile_options(test_core_tight_m_packing PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME test_core_tight_m_packing COMMAND test_core_tight_m_packing)

    # The expert loop's tables made on the card (BANZ_CORE_MOE_ONCARD_ROUTE) on a card made of host memory.
    add_executable(test_core_moe_oncard_route engine/tests/test_core_moe_oncard_route.cpp)
    target_include_directories(test_core_moe_oncard_route PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tools)
    target_link_libraries(test_core_moe_oncard_route PRIVATE banz_f1)
    target_compile_options(test_core_moe_oncard_route PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME test_core_moe_oncard_route_off COMMAND test_core_moe_oncard_route 0)
    add_test(NAME test_core_moe_oncard_route_on COMMAND test_core_moe_oncard_route 1)
    set_tests_properties(test_core_moe_oncard_route_off PROPERTIES ENVIRONMENT "BANZ_CORE_MOE_ONCARD_ROUTE=0")
    set_tests_properties(test_core_moe_oncard_route_on PROPERTIES ENVIRONMENT "BANZ_CORE_MOE_ONCARD_ROUTE=1")

    add_executable(test_dsv41_swarm_prefix engine/tests/test_dsv41_swarm_prefix.cpp)
    target_include_directories(test_dsv41_swarm_prefix PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tools)
    target_link_libraries(test_dsv41_swarm_prefix PRIVATE banz_f1)
    target_compile_options(test_dsv41_swarm_prefix PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME test_dsv41_swarm_prefix COMMAND test_dsv41_swarm_prefix)


    # Core rows split rule (banz/core/split_rule.hpp): which round kinds take the split, from their prices.
    add_executable(test_core_split_rule engine/tests/test_core_split_rule.cpp)
    target_link_libraries(test_core_split_rule PRIVATE banz_f1)
    target_compile_options(test_core_split_rule PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME test_core_split_rule COMMAND test_core_split_rule)
    add_executable(test_core_prompt_dump engine/tests/test_core_prompt_dump.cpp)
    target_link_libraries(test_core_prompt_dump PRIVATE banz_f1)
    target_compile_options(test_core_prompt_dump PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME test_core_prompt_dump COMMAND test_core_prompt_dump)

    # Core score room of a rows split round (banz/core/split_reach.hpp): planes sized from a position reach.
    add_executable(test_core_split_reach engine/tests/test_core_split_reach.cpp)
    target_link_libraries(test_core_split_reach PRIVATE banz_f1)
    target_compile_options(test_core_split_reach PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME test_core_split_reach COMMAND test_core_split_reach)

    # Core launch without waiting (banz/core/chain/link_run.hpp): steps between host stops go with no host wait.
    add_executable(test_core_link_run engine/tests/test_core_link_run.cpp)
    target_link_libraries(test_core_link_run PRIVATE banz_f1)
    target_compile_options(test_core_link_run PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME test_core_link_run COMMAND test_core_link_run)

    # Core direct decode rows, layouts and banks (banz/core/direct/) for a made up model.
    add_executable(test_core_direct_rows engine/tests/test_core_direct_rows.cpp)
    target_link_libraries(test_core_direct_rows PRIVATE banz_f1)
    target_compile_options(test_core_direct_rows PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME core_direct_rows COMMAND test_core_direct_rows)

    add_executable(test_dsv41_direct_decode engine/tests/test_dsv41_direct_decode.cpp)
    target_include_directories(test_dsv41_direct_decode PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tools)
    target_link_libraries(test_dsv41_direct_decode PRIVATE banz_f1)
    target_compile_options(test_dsv41_direct_decode PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME test_dsv41_direct_decode COMMAND test_dsv41_direct_decode)

    # The EP4 and TP4-sharded routed expert layouts of a 1214 pack, from the pack tag to the Direct Decode launches.
    add_executable(test_dsv41_tp4_moe_loader engine/tests/test_dsv41_tp4_moe_loader.cpp)
    target_include_directories(test_dsv41_tp4_moe_loader PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tools)
    target_link_libraries(test_dsv41_tp4_moe_loader PRIVATE banz_f1)
    target_compile_options(test_dsv41_tp4_moe_loader PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME test_dsv41_tp4_moe_loader COMMAND test_dsv41_tp4_moe_loader ${CMAKE_CURRENT_SOURCE_DIR})
    set_tests_properties(test_dsv41_tp4_moe_loader PROPERTIES
                         ENVIRONMENT "BANZ_TEST_SCRATCH=${CMAKE_CURRENT_BINARY_DIR}/test_scratch")

    add_executable(test_qwen4_direct_decode engine/tests/test_qwen4_direct_decode.cpp)
    target_include_directories(test_qwen4_direct_decode PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tools)
    target_link_libraries(test_qwen4_direct_decode PRIVATE banz_f1)
    target_compile_options(test_qwen4_direct_decode PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME test_qwen4_direct_decode COMMAND test_qwen4_direct_decode)

    # WP4 Qwen4 parts: decode chain hashes against the q5a reference, the decode part contract, the prompt launch
    # capture, and the runner entry points (runner built with BANZ_QWEN4_NO_MAIN, flags as banz_qwen4_decode).
    foreach(wp4_test test_qwen4_parts_chain_hash test_qwen4_decode_part)
        add_executable(${wp4_test} engine/tests/${wp4_test}.cpp)
        target_include_directories(${wp4_test} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tools
                                                       ${CMAKE_CURRENT_SOURCE_DIR}/engine/tests)
        target_link_libraries(${wp4_test} PRIVATE banz_f1)
        target_compile_options(${wp4_test} PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
        add_test(NAME ${wp4_test} COMMAND ${wp4_test})
    endforeach()
    add_executable(test_qwen4_prompt_capture engine/tests/test_qwen4_prompt_capture.cpp)
    target_compile_options(test_qwen4_prompt_capture PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME test_qwen4_prompt_capture COMMAND test_qwen4_prompt_capture)
    add_executable(test_qwen4_entry engine/tests/test_qwen4_entry.cpp tools/banz_qwen4_runner.cpp)
    target_compile_definitions(test_qwen4_entry PRIVATE BANZ_QWEN4_NO_MAIN BANZ_GDN_BATCH_RANGE=1)
    target_include_directories(test_qwen4_entry PRIVATE engine/include tools)
    target_compile_options(test_qwen4_entry PRIVATE -O2 -march=native -Wall -Wextra -Werror
        $<$<CXX_COMPILER_ID:GNU>:-Wno-maybe-uninitialized>)
    target_link_libraries(test_qwen4_entry PRIVATE banz_f1 pthread dl rt)
    add_test(NAME test_qwen4_entry COMMAND test_qwen4_entry)
    # Qwen4's prompt step on a dry engine against the calls kept in engine/tests/ref: with no settings, and with the prompt
    # settings of deploy/qwen4_nodea_runner_wrap.sh.
    add_executable(test_qwen4_prompt_step engine/tests/test_qwen4_prompt_step.cpp)
    target_compile_definitions(test_qwen4_prompt_step PRIVATE BANZ_QWEN4_NO_MAIN BANZ_GDN_BATCH_RANGE=1)
    target_include_directories(test_qwen4_prompt_step PRIVATE engine/include tools)
    target_compile_options(test_qwen4_prompt_step PRIVATE -O1 -march=native -Wall -Wextra -Werror
        $<$<CXX_COMPILER_ID:GNU>:-Wno-maybe-uninitialized>)
    target_link_libraries(test_qwen4_prompt_step PRIVATE banz_f1 pthread dl rt)
    add_test(NAME test_qwen4_prompt_step COMMAND test_qwen4_prompt_step ${CMAKE_CURRENT_SOURCE_DIR}/engine/tests/ref/qwen4_prompt_step.txt)
    add_test(NAME test_qwen4_prompt_step_served COMMAND test_qwen4_prompt_step ${CMAKE_CURRENT_SOURCE_DIR}/engine/tests/ref/qwen4_prompt_step_served.txt)
    set_tests_properties(test_qwen4_prompt_step_served PROPERTIES ENVIRONMENT
        "BANZ_PF_WY_FUSED8=1;BANZ_PF_SKIP_DEAD_AB=1;BANZ_PF_PLE_ASYNC=1;BANZ_PF_PAR_OPS=1;BANZ_PF_BATCH_WY_MIN_T=16;BANZ_PF_FAST_CONV=1;BANZ_PF_CONV_CHUNK=512;BANZ_PF_CONV_3W=1;BANZ_PF_CONV_ALL_T=1;BANZ_PF_HC_SILU_B2=1;BANZ_PF_HC_WINJ_OVL=1;BANZ_PF_HC_PN_BOX4=1;BANZ_PF_SH_SW_QUAD=1;BANZ_PF_SH_ASYNC=1;BANZ_PF_SH_ASYNC_PRE=1;BANZ_QWEN4_PREFILL_MOE_C2=0")

    add_executable(test_ondev_spec_loop engine/tests/test_ondev_spec_loop.cpp)
    target_link_libraries(test_ondev_spec_loop PRIVATE banz_f1)
    target_compile_options(test_ondev_spec_loop PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME test_ondev_spec_loop COMMAND test_ondev_spec_loop)


    add_executable(test_unified_kv_pool engine/tests/test_unified_kv_pool.cpp)
    target_include_directories(test_unified_kv_pool PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tools)
    target_link_libraries(test_unified_kv_pool PRIVATE banz_f1)
    target_compile_options(test_unified_kv_pool PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME test_unified_kv_pool COMMAND test_unified_kv_pool)

    add_executable(test_dsv41_kv_pages engine/tests/test_dsv41_kv_pages.cpp)
    target_include_directories(test_dsv41_kv_pages PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tools)
    target_link_libraries(test_dsv41_kv_pages PRIVATE banz_f1)
    target_compile_options(test_dsv41_kv_pages PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME test_dsv41_kv_pages COMMAND test_dsv41_kv_pages)

    add_executable(test_dsv41_kv_quant engine/tests/test_dsv41_kv_quant.cpp)
    target_link_libraries(test_dsv41_kv_quant PRIVATE banz_f1)
    target_compile_options(test_dsv41_kv_quant PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME test_dsv41_kv_quant COMMAND test_dsv41_kv_quant)

    add_executable(test_dsv41_kv_host engine/tests/test_dsv41_kv_host.cpp)
    target_link_libraries(test_dsv41_kv_host PRIVATE banz_f1)
    target_compile_options(test_dsv41_kv_host PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME test_dsv41_kv_host COMMAND test_dsv41_kv_host)

    # The host RAM tier over pages in several paged regions (full size chat pages): out, back, byte equal.
    add_executable(test_core_kv_host_regions engine/tests/test_core_kv_host_regions.cpp)
    target_link_libraries(test_core_kv_host_regions PRIVATE banz_f1)
    target_compile_options(test_core_kv_host_regions PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME test_core_kv_host_regions COMMAND test_core_kv_host_regions)

    # e2 HANDOFF C3: the rank order all-reduce of the 1214 parity runs and the driver's collective callback.
    add_executable(test_rank_reduce engine/tests/test_rank_reduce.cpp)
    target_link_libraries(test_rank_reduce PRIVATE banz_f1)
    target_compile_options(test_rank_reduce PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME test_rank_reduce COMMAND test_rank_reduce)

    # e2 HANDOFF C3: the RoPE tables and the dense test KV of a 1214 step (whole layer 0 on the recording port).
    add_executable(test_dsv41_views engine/tests/test_dsv41_views.cpp)
    target_link_libraries(test_dsv41_views PRIVATE banz_f1)
    target_compile_options(test_dsv41_views PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME test_dsv41_views COMMAND test_dsv41_views ${CMAKE_CURRENT_SOURCE_DIR})
    add_executable(test_dsv41_indexer engine/tests/test_dsv41_indexer.cpp)
    target_link_libraries(test_dsv41_indexer PRIVATE banz_f1)
    target_compile_options(test_dsv41_indexer PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME test_dsv41_indexer COMMAND test_dsv41_indexer ${CMAKE_CURRENT_SOURCE_DIR})

    # e2 HANDOFF C2: the first DeepSeek 1214 card numbers (one rank on its card, teacher forced from P2's golden);
    # C3e7b: the chain, every layer and the head a token over the prompt then greedy decode (tools/banz_dsv41_card.hpp).
    # C3e9a: the runner behind banz-f1-server's --serve-stdio (tools/banz_dsv41_session.hpp, banz_dsv41_serve.hpp)
    # and its request loop's CPU test.
    foreach(dsv41_tool IN ITEMS addons/dsv41/tools/banz_dsv41_probe addons/dsv41/tools/banz_dsv41_chain
            tools/banz_dsv41_runner tools/test_banz_dsv41_serve
            tools/test_dsv41_batch_sched tools/test_dsv41_adaptive_zos tools/test_dsv41_mtp
            tools/test_dsv41_skip_in_quant_min_rows tools/test_dsv41_penalty_drafts tools/test_dsv41_last_row_probe
            tools/test_dsv41_rw_order)
        set(dsv41_source ${dsv41_tool}.cpp)
        get_filename_component(dsv41_tool ${dsv41_tool} NAME)
        add_executable(${dsv41_tool} ${dsv41_source})
        target_include_directories(${dsv41_tool} PRIVATE tools)
        target_link_libraries(${dsv41_tool} PRIVATE banz_f1 banz_core_swap)
        target_compile_options(${dsv41_tool} PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    endforeach()
    # L4 step 4 hook 3: the runner and its loop test hold the core KV pool's bookkeeping copy (BANZ_CORE_KV_POOL=1).
    target_link_libraries(banz_dsv41_runner PRIVATE banz_core_kv_pool)
    target_link_libraries(test_banz_dsv41_serve PRIVATE banz_core_kv_pool)
    foreach(dsv41_test IN ITEMS test_banz_dsv41_serve test_dsv41_batch_sched test_dsv41_adaptive_zos test_dsv41_mtp
            test_dsv41_skip_in_quant_min_rows test_dsv41_penalty_drafts test_dsv41_last_row_probe test_dsv41_rw_order)
        add_test(NAME ${dsv41_test} COMMAND ${dsv41_test})
    endforeach()
    # BANZ_DSV41_PREFIX_STOPS: shared beginnings in the request loop on a fake card (tools/banz_dsv41_prefix_stops.hpp).
    add_executable(test_dsv41_prefix_stops tools/test_dsv41_prefix_stops.cpp)
    target_link_libraries(test_dsv41_prefix_stops PRIVATE banz_f1)
    target_compile_options(test_dsv41_prefix_stops PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME test_dsv41_prefix_stops COMMAND test_dsv41_prefix_stops ${CMAKE_CURRENT_SOURCE_DIR})
    # The held chats against a stream on the wall clock (the counted cases above run on the fake card's steps).
    add_test(NAME test_dsv41_prefix_stops_timing COMMAND test_dsv41_prefix_stops ${CMAKE_CURRENT_SOURCE_DIR} --timing)
    set_tests_properties(test_dsv41_prefix_stops_timing PROPERTIES RUN_SERIAL TRUE)  # host CPU timing check
    # BANZ_CORE_SOLO_PIECE on a rank: launch shape, rings, tails, truncate room, refusals (tools/banz_dsv41_session.hpp).
    add_executable(test_dsv41_solo_piece tools/test_dsv41_solo_piece.cpp)
    target_link_libraries(test_dsv41_solo_piece PRIVATE banz_f1)
    target_compile_options(test_dsv41_solo_piece PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME test_dsv41_solo_piece COMMAND test_dsv41_solo_piece)
    # The card copies of a prefix stop byte for byte against the kernel tables (tools/banz_dsv41_session.hpp).
    add_executable(test_dsv41_stop_pages tools/test_dsv41_stop_pages.cpp)
    target_link_libraries(test_dsv41_stop_pages PRIVATE banz_f1)
    target_compile_options(test_dsv41_stop_pages PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME test_dsv41_stop_pages COMMAND test_dsv41_stop_pages ${CMAKE_CURRENT_SOURCE_DIR})
    # The layers a launch runs under the prompt ladder (BANZ_CORE_LADDER_LAYERS, tools/banz_dsv41_session.hpp).
    add_executable(test_dsv41_ladder_layers tools/test_dsv41_ladder_layers.cpp)
    target_link_libraries(test_dsv41_ladder_layers PRIVATE banz_f1)
    target_compile_options(test_dsv41_ladder_layers PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME test_dsv41_ladder_layers COMMAND test_dsv41_ladder_layers ${CMAKE_CURRENT_SOURCE_DIR})
    foreach(b8_test IN ITEMS test_kernel_binders test_kernel_binder_ops test_weight_upload)
        add_executable(${b8_test} engine/tests/${b8_test}.cpp)
        target_link_libraries(${b8_test} PRIVATE banz_f1)
        target_compile_options(${b8_test} PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
        add_test(NAME ${b8_test} COMMAND ${b8_test} ${CMAKE_CURRENT_SOURCE_DIR})
    endforeach()
    # The fused FP8 row quant kernels' arguments (BANZ_CORE_FUSED_ROW_QUANT_F8), switch off and on.
    add_executable(test_core_fused_rq_binders engine/tests/test_core_fused_rq_binders.cpp)
    target_link_libraries(test_core_fused_rq_binders PRIVATE banz_f1)
    target_compile_options(test_core_fused_rq_binders PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME core_fused_rq_binders COMMAND test_core_fused_rq_binders)
    set_tests_properties(test_weight_upload test_kernel_binder_ops PROPERTIES
                         ENVIRONMENT "BANZ_TEST_SCRATCH=${CMAKE_CURRENT_BINARY_DIR}/test_scratch")
    add_executable(banz_gen_kernel_layouts tools/banz_gen_kernel_layouts.cpp)
    target_link_libraries(banz_gen_kernel_layouts PRIVATE banz_f1)
    add_test(NAME kernel_arg_layouts_generate
             COMMAND banz_gen_kernel_layouts ${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_CURRENT_BINARY_DIR}/kernel_arg_layouts.inc)
    # Binder launches stay byte-equal to the runners' own launch code: the GLM and Qwen call sites named in the cases
    # file are copied at build time, so a runner edit that moves or changes one fails here instead of on a card.
    find_package(Python3 COMPONENTS Interpreter REQUIRED)
    set(binder_golden_dir ${CMAKE_CURRENT_BINARY_DIR}/binder_golden)
    file(MAKE_DIRECTORY ${binder_golden_dir})
    add_custom_command(OUTPUT ${binder_golden_dir}/runner_golden_calls.inc
        COMMAND ${Python3_EXECUTABLE} -B ${CMAKE_CURRENT_SOURCE_DIR}/tools/banz_binder_golden_extract.py
                --root ${CMAKE_CURRENT_SOURCE_DIR}
                --cases ${CMAKE_CURRENT_SOURCE_DIR}/engine/tests/kernel_binder_golden_cases.txt
                --out ${binder_golden_dir}/runner_golden_calls.inc --arity ${binder_golden_dir}/runner_call_arity.tsv
        DEPENDS tools/banz_binder_golden_extract.py engine/tests/kernel_binder_golden_cases.txt
                tools/banz_glm53_runner.cpp tools/banz_qwen4_runner.cpp tools/banz_qwen4_step_launches.hpp
                tools/banz_qwen4_drafter.hpp
        COMMENT "Copying the runners' launch sites for the binder golden")
    add_executable(test_kernel_binder_golden engine/tests/test_kernel_binder_golden.cpp
                   ${binder_golden_dir}/runner_golden_calls.inc)
    target_include_directories(test_kernel_binder_golden PRIVATE ${binder_golden_dir} ${CMAKE_CURRENT_SOURCE_DIR}/tools)
    target_link_libraries(test_kernel_binder_golden PRIVATE banz_f1)
    target_compile_options(test_kernel_binder_golden PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME test_kernel_binder_golden COMMAND test_kernel_binder_golden ${CMAKE_CURRENT_SOURCE_DIR})

    add_executable(test_banz_chained_step_ecb
        engine/tests/test_chained_step_ecb.cpp
    )
    target_link_libraries(test_banz_chained_step_ecb PRIVATE banz_f1)
    target_compile_options(test_banz_chained_step_ecb PRIVATE -Wall -Wextra -Wpedantic -O2)
    add_test(NAME banz_chained_step_ecb COMMAND test_banz_chained_step_ecb)

    add_executable(test_banz_polar_qjl_kv
        engine/tests/test_polar_qjl_kv.cpp
    )
    target_link_libraries(test_banz_polar_qjl_kv PRIVATE banz_f1)
    target_compile_options(test_banz_polar_qjl_kv PRIVATE -Wall -Wextra -Wpedantic -O2)
    add_test(NAME banz_polar_qjl_kv COMMAND test_banz_polar_qjl_kv)

    add_executable(test_banz_speed_levers
        engine/tests/test_speed_levers.cpp
    )
    target_link_libraries(test_banz_speed_levers PRIVATE banz_f1)
    target_compile_options(test_banz_speed_levers PRIVATE -Wall -Wextra -Wpedantic -O2)
    add_test(NAME banz_speed_levers COMMAND test_banz_speed_levers)

    add_executable(test_banz_sync_recipe_base
        engine/tests/test_sync_recipe_base.cpp
    )
    target_link_libraries(test_banz_sync_recipe_base PRIVATE banz_f1)
    target_compile_options(test_banz_sync_recipe_base PRIVATE -Wall -Wextra -Wpedantic -O2)
    add_test(NAME banz_sync_recipe_base COMMAND test_banz_sync_recipe_base)

    add_executable(test_banz_pchain_fable_w12
        engine/tests/test_pchain_fable_w12.cpp
    )
    target_include_directories(test_banz_pchain_fable_w12 PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tools)
    target_link_libraries(test_banz_pchain_fable_w12 PRIVATE banz_f1)
    target_compile_options(test_banz_pchain_fable_w12 PRIVATE -Wall -Wextra -Wpedantic -O2)
    add_test(NAME banz_pchain_fable_w12 COMMAND test_banz_pchain_fable_w12)

    add_executable(test_banz_flash_resident_template
        engine/tests/test_flash_resident_template.cpp
    )
    target_include_directories(test_banz_flash_resident_template PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tools)
    target_link_libraries(test_banz_flash_resident_template PRIVATE banz_f1)
    target_compile_options(test_banz_flash_resident_template PRIVATE -Wall -Wextra -Wpedantic -O2)
    add_test(NAME banz_flash_resident_template COMMAND test_banz_flash_resident_template)

    add_executable(test_banz_flash_template_inline_box
        engine/tests/test_flash_template_inline_box.cpp
    )
    target_include_directories(test_banz_flash_template_inline_box PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tools)
    target_link_libraries(test_banz_flash_template_inline_box PRIVATE banz_f1)
    target_compile_options(test_banz_flash_template_inline_box PRIVATE -Wall -Wextra -Wpedantic -O2)
    add_test(NAME banz_flash_template_inline_box COMMAND test_banz_flash_template_inline_box)

    add_executable(test_banz_tpc_icache_prefetch_order
        engine/tests/test_tpc_icache_prefetch_order.cpp
    )
    target_link_libraries(test_banz_tpc_icache_prefetch_order PRIVATE banz_f1)
    target_compile_options(test_banz_tpc_icache_prefetch_order PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME banz_tpc_icache_prefetch_order COMMAND test_banz_tpc_icache_prefetch_order)
    add_test(NAME banz_tpc_code_load_env_wait COMMAND test_banz_tpc_icache_prefetch_order env 32 wait)
    add_test(NAME banz_tpc_code_load_env_nowait COMMAND test_banz_tpc_icache_prefetch_order env 32nowait nowait)

    add_executable(test_banz_list_route_abi
        engine/tests/test_list_route_abi.cpp
    )
    target_include_directories(test_banz_list_route_abi PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/engine/include
        ${CMAKE_CURRENT_SOURCE_DIR}/arc_fw/fw_list)
    target_compile_options(test_banz_list_route_abi PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME banz_list_route_abi COMMAND test_banz_list_route_abi)

    add_executable(test_banz_tpc_code_filter
        engine/tests/test_tpc_code_filter.cpp
    )
    target_link_libraries(test_banz_tpc_code_filter PRIVATE banz_f1)
    target_compile_options(test_banz_tpc_code_filter PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME banz_tpc_code_filter COMMAND test_banz_tpc_code_filter)
    add_test(NAME banz_tpc_code_filter_env_unset COMMAND test_banz_tpc_code_filter env all 0)
    add_test(NAME banz_tpc_code_filter_env_skip COMMAND test_banz_tpc_code_filter env skip 0)
    set_tests_properties(banz_tpc_code_filter_env_skip PROPERTIES
        ENVIRONMENT "BANZ_TPC_CODE_LOAD_SKIP=banz_moe_dedup_pack_f8_bf16")
    add_test(NAME banz_tpc_code_filter_env_only COMMAND test_banz_tpc_code_filter env only 0)
    set_tests_properties(banz_tpc_code_filter_env_only PROPERTIES
        ENVIRONMENT "BANZ_TPC_CODE_LOAD_ONLY=swiglu_bf16")
    add_test(NAME banz_tpc_code_filter_env_only_never COMMAND test_banz_tpc_code_filter env refused 0)
    set_tests_properties(banz_tpc_code_filter_env_only_never PROPERTIES
        ENVIRONMENT "BANZ_TPC_CODE_LOAD_ONLY=banz_moe_dedup_pack_f8_bf16")
    add_test(NAME banz_tpc_code_filter_env_both COMMAND test_banz_tpc_code_filter env refused 0)
    set_tests_properties(banz_tpc_code_filter_env_both PROPERTIES
        ENVIRONMENT "BANZ_TPC_CODE_LOAD_SKIP=a;BANZ_TPC_CODE_LOAD_ONLY=b")

    # BANZ_PROMPT_LADDER (banz/core/prompt_pass.hpp): the ladder arithmetic, the rule from the model specs, the cut of
    # a compiled DeepSeek step, and the reference stack: full prompt against ladder, later turns, negative controls.
    # -march=native: the host row sampler golden bits are those of the runner build (vector loops)
    add_executable(test_core_host_row engine/tests/test_core_host_row.cpp)
    target_link_libraries(test_core_host_row PRIVATE banz_f1)
    target_compile_options(test_core_host_row PRIVATE -Wall -Wextra -Wpedantic -Werror -O2 -march=native)
    add_test(NAME core_host_row COMMAND test_core_host_row)

    add_executable(test_core_prompt_pass engine/tests/test_core_prompt_pass.cpp)
    target_link_libraries(test_core_prompt_pass PRIVATE banz_f1)
    target_compile_options(test_core_prompt_pass PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME core_prompt_pass COMMAND test_core_prompt_pass ${CMAKE_CURRENT_SOURCE_DIR})
    # What a ladder launch takes along into a smaller row bucket's plan (core/ladder_carry.hpp), on real plans.
    add_executable(test_core_ladder_carry engine/tests/test_core_ladder_carry.cpp)
    target_link_libraries(test_core_ladder_carry PRIVATE banz_f1)
    target_compile_options(test_core_ladder_carry PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME core_ladder_carry COMMAND test_core_ladder_carry ${CMAKE_CURRENT_SOURCE_DIR})
    # BANZ_CORE_SOLO_PIECE: a lone reader's larger prompt pieces in the serve scheduler (core/serve/solo_piece.hpp).
    add_executable(test_core_solo_piece engine/tests/test_core_solo_piece.cpp)
    target_link_libraries(test_core_solo_piece PRIVATE banz_f1)
    target_compile_options(test_core_solo_piece PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME core_solo_piece COMMAND test_core_solo_piece)
    # The serve scheduler's piece rules beside writers and at a prompt's end (core/serve/batch_sched.hpp).
    add_executable(test_core_sched_pieces engine/tests/test_core_sched_pieces.cpp)
    target_link_libraries(test_core_sched_pieces PRIVATE banz_f1)
    target_compile_options(test_core_sched_pieces PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME core_sched_pieces COMMAND test_core_sched_pieces)
    # The serve loop's token lines written by a thread of their own (core/serve/lines_behind.hpp).
    add_executable(test_core_lines_behind engine/tests/test_core_lines_behind.cpp)
    target_link_libraries(test_core_lines_behind PRIVATE banz_f1 pthread)
    target_compile_options(test_core_lines_behind PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME core_lines_behind COMMAND test_core_lines_behind)
    # Byte buffers for saved states, touched before they are asked for (core/serve/warm_bytes.hpp).
    add_executable(test_core_warm_bytes engine/tests/test_core_warm_bytes.cpp)
    target_link_libraries(test_core_warm_bytes PRIVATE banz_f1 pthread)
    target_compile_options(test_core_warm_bytes PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME core_warm_bytes COMMAND test_core_warm_bytes)
    # The token line's bytes against a stream's (core/stdio/frames.hpp).
    add_executable(test_core_token_line engine/tests/test_core_token_line.cpp)
    target_link_libraries(test_core_token_line PRIVATE banz_f1)
    target_compile_options(test_core_token_line PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME core_token_line COMMAND test_core_token_line)
    # BANZ_CORE_SHORT_FIRST: a lone reader's short prompt piece first, not last (core/serve/short_first.hpp).
    add_executable(test_core_short_first engine/tests/test_core_short_first.cpp)
    target_link_libraries(test_core_short_first PRIVATE banz_f1)
    target_compile_options(test_core_short_first PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME core_short_first COMMAND test_core_short_first)
    add_executable(test_core_seat_order engine/tests/test_core_seat_order.cpp)
    target_link_libraries(test_core_seat_order PRIVATE banz_f1)
    target_compile_options(test_core_seat_order PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME core_seat_order COMMAND test_core_seat_order)
    # BANZ_CORE_SUFFIX_BEHIND: the prompt's draft index filled behind the loop (core/jobs_behind.hpp), same drafts.
    add_executable(test_core_suffix_behind engine/tests/test_core_suffix_behind.cpp)
    target_link_libraries(test_core_suffix_behind PRIVATE banz_f1)
    target_compile_options(test_core_suffix_behind PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME core_suffix_behind COMMAND test_core_suffix_behind)
    # BANZ_CORE_GIVEN_TEXT: a chat writes a given text and its drafts are checked against it (core/serve/given_text.hpp).
    add_executable(test_core_given_text engine/tests/test_core_given_text.cpp)
    target_link_libraries(test_core_given_text PRIVATE banz_f1)
    target_compile_options(test_core_given_text PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME core_given_text COMMAND test_core_given_text)
    add_executable(test_core_rows_split_shards engine/tests/test_core_rows_split_shards.cpp)
    target_link_libraries(test_core_rows_split_shards PRIVATE banz_f1)
    target_compile_options(test_core_rows_split_shards PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME core_rows_split_shards COMMAND test_core_rows_split_shards)

    # banz/core/key_search/run_windows.hpp: a step with rows of several chat slots scored in whole tile windows
    # inside each slot's run (short runs first on the slow score); host model: same picks as the slow score.
    add_executable(test_core_run_windows engine/tests/test_core_run_windows.cpp)
    target_compile_options(test_core_run_windows PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME core_run_windows COMMAND test_core_run_windows)

    # BANZ_TPC_VARIANTS (banz/tpc_variants.hpp): parsing, the file a load reads, and one process a switch value through
    # the ELF loader every kernel load takes (on, bad, unset), each in its own scratch folder of the build tree.
    add_executable(test_banz_tpc_variants engine/tests/test_tpc_variants.cpp)
    target_link_libraries(test_banz_tpc_variants PRIVATE banz_f1)
    target_compile_options(test_banz_tpc_variants PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME banz_tpc_variants COMMAND test_banz_tpc_variants)
    add_test(NAME banz_tpc_variants_env_on
        COMMAND test_banz_tpc_variants env on ${CMAKE_CURRENT_BINARY_DIR}/tpc_variants_on)
    set_tests_properties(banz_tpc_variants_env_on PROPERTIES
        ENVIRONMENT "BANZ_TPC_VARIANTS=banz_dsv4_hc_norm_q32_bf16:banz_dsv4_hc_norm_q32_bf16_v2")
    # The line a variant file read prints (banz_tpc_variants_env_on's run, its stderr before its stdout PASS).
    add_test(NAME banz_tpc_variants_env_on_read_line
        COMMAND test_banz_tpc_variants env on ${CMAKE_CURRENT_BINARY_DIR}/tpc_variants_on_line)
    set_tests_properties(banz_tpc_variants_env_on_read_line PROPERTIES
        ENVIRONMENT "BANZ_TPC_VARIANTS=banz_dsv4_hc_norm_q32_bf16:banz_dsv4_hc_norm_q32_bf16_v2"
        PASS_REGULAR_EXPRESSION "BANZ_TPC_VARIANTS: read [^\n]*/banz_dsv4_hc_norm_q32_bf16_v2\\.o for banz_dsv4_hc_norm_q32_bf16\\.o.*\\[PASS\\] env on"
        FAIL_REGULAR_EXPRESSION "\\[FAIL\\]")
    add_test(NAME banz_tpc_variants_env_bad
        COMMAND test_banz_tpc_variants env bad ${CMAKE_CURRENT_BINARY_DIR}/tpc_variants_bad)
    set_tests_properties(banz_tpc_variants_env_bad PROPERTIES
        ENVIRONMENT "BANZ_TPC_VARIANTS=banz_dsv4_hc_norm_q32_bf16")
    add_test(NAME banz_tpc_variants_env_unset
        COMMAND test_banz_tpc_variants env unset ${CMAKE_CURRENT_BINARY_DIR}/tpc_variants_unset)
    # The proof that a variant RAN (banz/core/variant_runs.hpp): the book's lines and counts, and the executor's count of
    # the variant kernel's launches on the recording port (chain segments, kept chain images, lone ops, rank 0 only).
    add_executable(test_tpc_variants_ran engine/tests/test_tpc_variants_ran.cpp)
    target_link_libraries(test_tpc_variants_ran PRIVATE banz_f1)
    target_compile_options(test_tpc_variants_ran PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME tpc_variants_ran COMMAND test_tpc_variants_ran ${CMAKE_CURRENT_SOURCE_DIR})

    # The one TPC text upload of every loader (banz/tpc_code_upload.hpp); the env runs are the card arms' setting with
    # and without the pack skip (the never-load table leaves it out either way).
    add_executable(test_banz_tpc_code_upload
        engine/tests/test_tpc_code_upload.cpp
    )
    target_link_libraries(test_banz_tpc_code_upload PRIVATE banz_f1)
    target_compile_options(test_banz_tpc_code_upload PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME banz_tpc_code_upload COMMAND test_banz_tpc_code_upload)
    add_test(NAME banz_tpc_code_upload_env COMMAND test_banz_tpc_code_upload env)
    set_tests_properties(banz_tpc_code_upload_env PROPERTIES
        ENVIRONMENT "BANZ_TPC_CODE_LOAD=32wait;BANZ_TPC_CODE_LOAD_SKIP=banz_moe_dedup_pack_f8_bf16")
    add_test(NAME banz_tpc_code_upload_env_noskip COMMAND test_banz_tpc_code_upload env)
    set_tests_properties(banz_tpc_code_upload_env_noskip PROPERTIES ENVIRONMENT "BANZ_TPC_CODE_LOAD=32wait")

    # Core MME template lookup rule (banz/core/mme_template_find.hpp): every row count of a 4 card step finds or
    # builds a template for every shape of the pack (lane q4boot).
    add_executable(test_core_mme_template_find engine/tests/test_core_mme_template_find.cpp)
    target_include_directories(test_core_mme_template_find PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tools)
    target_link_libraries(test_core_mme_template_find PRIVATE banz_f1)
    target_compile_options(test_core_mme_template_find PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME core_mme_template_find COMMAND test_core_mme_template_find)

    # Prompt piece templates through the core rule: the expert template bank and the flash tile fill (lane q4prompt).
    add_executable(test_core_prompt_templates engine/tests/test_core_prompt_templates.cpp)
    target_link_libraries(test_core_prompt_templates PRIVATE banz_f1)
    target_compile_options(test_core_prompt_templates PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME core_prompt_templates COMMAND test_core_prompt_templates)
    add_executable(test_core_flash_tile_fill engine/tests/test_core_flash_tile_fill.cpp)
    target_link_libraries(test_core_flash_tile_fill PRIVATE banz_f1)
    target_compile_options(test_core_flash_tile_fill PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME core_flash_tile_fill COMMAND test_core_flash_tile_fill)
    # One chain for a run of launches with no host step between them (lane q4prompt step 3).
    add_executable(test_core_op_run engine/tests/test_core_op_run.cpp)
    target_link_libraries(test_core_op_run PRIVATE banz_f1)
    target_compile_options(test_core_op_run PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME core_op_run COMMAND test_core_op_run)

    add_executable(test_core_chunk_scan_cache engine/tests/test_core_chunk_scan_cache.cpp)
    target_link_libraries(test_core_chunk_scan_cache PRIVATE banz_f1)
    target_compile_options(test_core_chunk_scan_cache PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME core_chunk_scan_cache COMMAND test_core_chunk_scan_cache)
    # Key ranges a box of a paged attention launch (lane q4two).
    add_executable(test_core_key_split engine/tests/test_core_key_split.cpp)
    target_link_libraries(test_core_key_split PRIVATE banz_f1)
    target_compile_options(test_core_key_split PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME core_key_split COMMAND test_core_key_split)

    # The row mix of a sum: the per row stream update between the reduce-scatter and all-gather halves (lane q4mix).
    add_executable(test_core_sum_row_mix engine/tests/test_core_sum_row_mix.cpp)
    target_link_libraries(test_core_sum_row_mix PRIVATE banz_f1)
    target_compile_options(test_core_sum_row_mix PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME core_sum_row_mix COMMAND test_core_sum_row_mix)

    add_executable(test_banz_engine_hang_report
        engine/tests/test_engine_hang_report.cpp
    )
    target_compile_options(test_banz_engine_hang_report PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    target_include_directories(test_banz_engine_hang_report PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/engine/include)
    add_test(NAME banz_engine_hang_report COMMAND test_banz_engine_hang_report)

    add_executable(test_banz_chain_slab_allocator
        engine/tests/test_chain_slab_allocator.cpp
    )
    target_link_libraries(test_banz_chain_slab_allocator PRIVATE banz_f1)
    target_compile_options(test_banz_chain_slab_allocator PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME banz_chain_slab_allocator COMMAND test_banz_chain_slab_allocator)

    add_executable(test_banz_spec_write_stats
        engine/tests/test_spec_write_stats.cpp
    )
    target_compile_options(test_banz_spec_write_stats PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    target_include_directories(test_banz_spec_write_stats PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/engine/include)
    add_test(NAME banz_spec_write_stats COMMAND test_banz_spec_write_stats)

    add_executable(test_banz_device_timeline_slots
        engine/tests/test_device_timeline_slots.cpp
    )
    target_compile_options(test_banz_device_timeline_slots PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    target_compile_definitions(test_banz_device_timeline_slots PRIVATE BANZ_DECODE_TRACE)
    target_include_directories(test_banz_device_timeline_slots PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/engine/include)
    add_test(NAME banz_device_timeline_slots COMMAND test_banz_device_timeline_slots)
    add_executable(test_core_ring_rearm engine/tests/test_core_ring_rearm.cpp)
    target_compile_options(test_core_ring_rearm PRIVATE -std=c++20 -Wall -Wextra -Wpedantic -Werror -O2)
    target_include_directories(test_core_ring_rearm PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/engine/include)
    add_test(NAME test_core_ring_rearm COMMAND test_core_ring_rearm)

    add_executable(test_banz_qwen4_read_shadow
        engine/tests/test_qwen4_read_shadow.cpp
    )
    target_compile_options(test_banz_qwen4_read_shadow PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    target_include_directories(test_banz_qwen4_read_shadow PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/engine/include)
    add_test(NAME banz_qwen4_read_shadow COMMAND test_banz_qwen4_read_shadow)

    add_executable(test_banz_qwen4_idx_rule
        engine/tests/test_qwen4_idx_rule.cpp
    )
    target_compile_options(test_banz_qwen4_idx_rule PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    target_include_directories(test_banz_qwen4_idx_rule PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/engine/include)
    add_test(NAME banz_qwen4_idx_rule COMMAND test_banz_qwen4_idx_rule)

    add_executable(test_banz_qwen4_long_batch
        engine/tests/test_qwen4_long_batch.cpp
    )
    target_compile_options(test_banz_qwen4_long_batch PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    target_include_directories(test_banz_qwen4_long_batch PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/engine/include)
    add_test(NAME banz_qwen4_long_batch COMMAND test_banz_qwen4_long_batch)

    add_executable(test_banz_step_wait_stats
        engine/tests/test_step_wait_stats.cpp
    )
    target_compile_options(test_banz_step_wait_stats PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    target_include_directories(test_banz_step_wait_stats PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/engine/include)
    add_test(NAME banz_step_wait_stats COMMAND test_banz_step_wait_stats)

    add_executable(test_banz_qsa_pick_dump
        engine/tests/test_qsa_pick_dump.cpp
    )
    target_compile_options(test_banz_qsa_pick_dump PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    target_include_directories(test_banz_qsa_pick_dump PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/engine/include)
    add_test(NAME banz_qsa_pick_dump COMMAND test_banz_qsa_pick_dump)

    add_executable(test_banz_qwen4_pf_breakdown
        engine/tests/test_qwen4_pf_breakdown.cpp
    )
    target_compile_options(test_banz_qwen4_pf_breakdown PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    target_include_directories(test_banz_qwen4_pf_breakdown PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/engine/include)
    add_test(NAME banz_qwen4_pf_breakdown COMMAND test_banz_qwen4_pf_breakdown)

    add_executable(test_banz_qwen4_ckpt_reserve
        engine/tests/test_qwen4_ckpt_reserve.cpp
    )
    target_compile_options(test_banz_qwen4_ckpt_reserve PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    target_include_directories(test_banz_qwen4_ckpt_reserve PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/engine/include)
    add_test(NAME banz_qwen4_ckpt_reserve COMMAND test_banz_qwen4_ckpt_reserve)

    foreach(spec_test IN ITEMS spec_verify suffix_draft)
        add_executable(test_banz_${spec_test} engine/tests/test_${spec_test}.cpp)
        target_compile_options(test_banz_${spec_test} PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
        target_link_libraries(test_banz_${spec_test} PRIVATE banz_f1)
        add_test(NAME banz_${spec_test} COMMAND test_banz_${spec_test})
    endforeach()

    add_executable(test_banz_autotune_tier0
        engine/tests/test_autotune_tier0.cpp
    )
    target_compile_options(test_banz_autotune_tier0 PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    target_include_directories(test_banz_autotune_tier0 PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/engine/include)
    add_test(NAME banz_autotune_tier0 COMMAND test_banz_autotune_tier0)

    add_executable(test_banz_autotune_cache
        engine/tests/test_autotune_cache.cpp
    )
    target_link_libraries(test_banz_autotune_cache PRIVATE banz_f1)
    target_compile_options(test_banz_autotune_cache PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME banz_autotune_cache COMMAND test_banz_autotune_cache ${CMAKE_CURRENT_BINARY_DIR})

    file(GLOB _BANZ_MODEL_SPECS CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/models/*.json")
    list(FILTER _BANZ_MODEL_SPECS EXCLUDE REGEX "/schema\\.json$")
    add_executable(test_banz_plan_compile_all_specs
        engine/tests/test_plan_compile_all_specs.cpp
    )
    target_link_libraries(test_banz_plan_compile_all_specs PRIVATE banz_f1)
    target_compile_options(test_banz_plan_compile_all_specs PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME banz_plan_compile_all_specs
             COMMAND test_banz_plan_compile_all_specs ${CMAKE_CURRENT_BINARY_DIR}/plan_compile_all_specs.json
                     ${_BANZ_MODEL_SPECS})

    # The compile HBM estimate's chat memory (ge::CompileOptions::kv_card_bytes, ge::kv_mapped_fits) on every spec
    # and listed TP, and DeepSeek V4.1's 16 places at 262,144 tokens a chat over the shared pool. CPU only.
    add_executable(test_kv_card_budget engine/tests/test_kv_card_budget.cpp)
    target_include_directories(test_kv_card_budget PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tools)
    target_link_libraries(test_kv_card_budget PRIVATE banz_f1)
    target_compile_options(test_kv_card_budget PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME kv_card_budget COMMAND test_kv_card_budget ${CMAKE_CURRENT_SOURCE_DIR} ${_BANZ_MODEL_SPECS})

    add_executable(test_banz_shared_m64_dispatch
        engine/tests/test_shared_m64_dispatch.cpp
    )
    target_include_directories(test_banz_shared_m64_dispatch PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tools)
    target_compile_definitions(test_banz_shared_m64_dispatch PRIVATE BANZ_REPO_ROOT="${CMAKE_CURRENT_SOURCE_DIR}")
    target_link_libraries(test_banz_shared_m64_dispatch PRIVATE banz_f1)
    target_compile_options(test_banz_shared_m64_dispatch PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME banz_shared_m64_dispatch COMMAND test_banz_shared_m64_dispatch)

    add_executable(test_banz_qman_roce_doorbell_probes
        engine/tests/test_qman_roce_doorbell_probes.cpp
    )
    target_include_directories(test_banz_qman_roce_doorbell_probes PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tools)
    target_link_libraries(test_banz_qman_roce_doorbell_probes PRIVATE banz_f1)
    target_compile_options(test_banz_qman_roce_doorbell_probes PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME banz_qman_roce_doorbell_probes COMMAND test_banz_qman_roce_doorbell_probes)

    add_executable(test_banz_native_tpc tests/test_native_tpc.cpp)
    target_link_libraries(test_banz_native_tpc PRIVATE banz_f1)
    target_include_directories(test_banz_native_tpc PRIVATE engine/include)
    target_compile_options(test_banz_native_tpc PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME banz_native_tpc COMMAND test_banz_native_tpc)
    # Intentionally manual, requires an isolated Gaudi 2 test device.
    add_executable(banz_native_tpc_silicon EXCLUDE_FROM_ALL tests/native_tpc_silicon.cpp)
    target_link_libraries(banz_native_tpc_silicon PRIVATE banz_f1)
    add_executable(banz_linear_control EXCLUDE_FROM_ALL tests/linear_control.cpp)
    target_link_libraries(banz_linear_control PRIVATE banz_f1)
    add_executable(banz_moe_engine_comparison EXCLUDE_FROM_ALL tests/moe_engine_comparison.cpp)
    target_link_libraries(banz_moe_engine_comparison PRIVATE banz_f1)

    add_executable(test_banz_native_mme_desc
        tests/test_banz_native_mme_desc.cpp
    )
    target_link_libraries(test_banz_native_mme_desc PRIVATE banz_f1)
    target_compile_options(test_banz_native_mme_desc PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME banz_native_mme_desc COMMAND test_banz_native_mme_desc)
    add_test(NAME banz_compile_mme_roundtrip COMMAND ${CMAKE_COMMAND}
        -DCOMPILER=$<TARGET_FILE:banz_compile_mme>
        -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_compile_mme.cmake)

    add_executable(test_banz_edma_sram_prefetch
        engine/tests/test_edma_sram_prefetch.cpp
    )
    target_link_libraries(test_banz_edma_sram_prefetch PRIVATE banz_f1)
    target_compile_options(test_banz_edma_sram_prefetch PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME banz_edma_sram_prefetch COMMAND test_banz_edma_sram_prefetch)

    add_executable(test_banz_roce_inchain_doorbell
        tests/test_banz_roce_inchain_doorbell.cpp
    )
    target_link_libraries(test_banz_roce_inchain_doorbell PRIVATE banz_f1)
    target_compile_options(test_banz_roce_inchain_doorbell PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME banz_roce_inchain_doorbell COMMAND test_banz_roce_inchain_doorbell)

    add_executable(test_banz_repack_c2_bnzw
        tests/test_banz_repack_c2_bnzw.cpp
    )
    target_include_directories(test_banz_repack_c2_bnzw PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tools)
    target_link_libraries(test_banz_repack_c2_bnzw PRIVATE banz_f1)
    target_compile_options(test_banz_repack_c2_bnzw PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME banz_repack_c2_bnzw COMMAND test_banz_repack_c2_bnzw "${CMAKE_CURRENT_BINARY_DIR}/c2_repack_test_tmp")
    add_test(NAME banz_repack_c2_bnzw_rerun COMMAND ${CMAKE_COMMAND} -DBIN=$<TARGET_FILE:test_banz_repack_c2_bnzw>
        -DDIR=${CMAKE_CURRENT_BINARY_DIR}/c2_repack_rerun_tmp -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/run_twice.cmake)

    add_executable(test_banz_wy_c16_exact
        tests/test_banz_wy_c16_exact.cpp
    )
    target_include_directories(test_banz_wy_c16_exact PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tools)
    target_compile_definitions(test_banz_wy_c16_exact PRIVATE BANZ_WY_TEST_HOST_HEADER=1)
    target_link_libraries(test_banz_wy_c16_exact PRIVATE banz_f1)
    target_compile_options(test_banz_wy_c16_exact PRIVATE -Wall -Wextra -Werror -O2)
    add_test(NAME banz_wy_c16_exact COMMAND test_banz_wy_c16_exact)

    add_executable(test_grouped_wait tests/test_grouped_wait.cpp)
    target_include_directories(test_grouped_wait PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/engine/include)
    add_test(NAME grouped_wait COMMAND test_grouped_wait)

    add_executable(test_banz_pchain_v2_dag
        tests/test_banz_pchain_v2_dag.cpp
    )
    target_include_directories(test_banz_pchain_v2_dag PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tools)
    target_link_libraries(test_banz_pchain_v2_dag PRIVATE banz_f1)
    target_compile_options(test_banz_pchain_v2_dag PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME banz_pchain_v2_dag COMMAND test_banz_pchain_v2_dag)

    add_executable(test_banz_w23_kernels_cpu
        tests/test_banz_w23_kernels_cpu.cpp
    )
    target_compile_options(test_banz_w23_kernels_cpu PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME banz_w23_kernels_cpu COMMAND test_banz_w23_kernels_cpu)

    add_executable(test_banz_w23_r2_kernels_cpu
        tests/test_banz_w23_r2_kernels_cpu.cpp
    )
    target_compile_options(test_banz_w23_r2_kernels_cpu PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME banz_w23_r2_kernels_cpu COMMAND test_banz_w23_r2_kernels_cpu)

    add_executable(test_banz_w24_mega_kernels_cpu
        tests/test_banz_w24_mega_kernels_cpu.cpp
    )
    target_compile_options(test_banz_w24_mega_kernels_cpu PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME banz_w24_mega_kernels_cpu COMMAND test_banz_w24_mega_kernels_cpu)

    add_executable(test_banz_runtime_patch
        tests/test_banz_runtime_patch.cpp
    )
    target_link_libraries(test_banz_runtime_patch PRIVATE banz_f1)
    target_compile_options(test_banz_runtime_patch PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME banz_runtime_patch COMMAND test_banz_runtime_patch "${CMAKE_CURRENT_BINARY_DIR}/runtime_patch_test_tmp")

    add_executable(test_banz_repack_allfp8_dense
        tests/test_banz_repack_allfp8_dense.cpp
    )
    target_include_directories(test_banz_repack_allfp8_dense PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tools)
    target_link_libraries(test_banz_repack_allfp8_dense PRIVATE banz_f1)
    target_compile_options(test_banz_repack_allfp8_dense PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME banz_repack_allfp8_dense COMMAND test_banz_repack_allfp8_dense "${CMAKE_CURRENT_BINARY_DIR}/dense_fp8_repack_test_tmp")

    add_executable(test_banz_fw_v14_even_odd
        tests/test_banz_fw_v14_even_odd.cpp
    )
    target_link_libraries(test_banz_fw_v14_even_odd PRIVATE banz_f1)
    target_compile_options(test_banz_fw_v14_even_odd PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME banz_fw_v14_even_odd COMMAND test_banz_fw_v14_even_odd)

    add_executable(test_banz_fw_v15_waveloop
        tests/test_banz_fw_v15_waveloop.cpp
    )
    target_link_libraries(test_banz_fw_v15_waveloop PRIVATE banz_f1)
    target_compile_options(test_banz_fw_v15_waveloop PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME banz_fw_v15_waveloop COMMAND test_banz_fw_v15_waveloop)

    add_executable(test_banz_ep4_repack_and_ksob
        tests/test_banz_ep4_repack_and_ksob.cpp
    )
    target_include_directories(test_banz_ep4_repack_and_ksob PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tools)
    target_link_libraries(test_banz_ep4_repack_and_ksob PRIVATE banz_f1)
    target_compile_options(test_banz_ep4_repack_and_ksob PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME banz_ep4_repack_and_ksob COMMAND test_banz_ep4_repack_and_ksob)

    add_executable(test_banz_fw_v16_slim
        tests/test_banz_fw_v16_slim.cpp
    )
    target_link_libraries(test_banz_fw_v16_slim PRIVATE banz_f1)
    target_compile_options(test_banz_fw_v16_slim PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME banz_fw_v16_slim COMMAND test_banz_fw_v16_slim)

    add_executable(test_banz_v16_engine_and_roce
        tests/test_banz_v16_engine_and_roce.cpp
    )
    target_link_libraries(test_banz_v16_engine_and_roce PRIVATE banz_f1)
    target_compile_options(test_banz_v16_engine_and_roce PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME banz_v16_engine_and_roce COMMAND test_banz_v16_engine_and_roce)

    add_executable(test_banz_v16_layer_ccb
        tests/test_banz_v16_layer_ccb.cpp
    )
    target_include_directories(test_banz_v16_layer_ccb PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tools)
    target_link_libraries(test_banz_v16_layer_ccb PRIVATE banz_f1)
    target_compile_options(test_banz_v16_layer_ccb PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME banz_v16_layer_ccb COMMAND test_banz_v16_layer_ccb)

    add_executable(test_banz_fw_v17_turbo
        tests/test_banz_fw_v17_turbo.cpp
    )
    target_link_libraries(test_banz_fw_v17_turbo PRIVATE banz_f1)
    target_compile_options(test_banz_fw_v17_turbo PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME banz_fw_v17_turbo COMMAND test_banz_fw_v17_turbo)

    add_executable(test_banz_v17_dsa_and_halfwave
        tests/test_banz_v17_dsa_and_halfwave.cpp
    )
    target_include_directories(test_banz_v17_dsa_and_halfwave PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tools)
    target_link_libraries(test_banz_v17_dsa_and_halfwave PRIVATE banz_f1)
    target_compile_options(test_banz_v17_dsa_and_halfwave PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME banz_v17_dsa_and_halfwave COMMAND test_banz_v17_dsa_and_halfwave)

    add_executable(test_banz_v19_dsa_dev_chain
        tests/test_banz_v19_dsa_dev_chain.cpp
    )
    target_include_directories(test_banz_v19_dsa_dev_chain PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/tools
        ${CMAKE_CURRENT_SOURCE_DIR}
    )
    target_link_libraries(test_banz_v19_dsa_dev_chain PRIVATE banz_f1)
    target_compile_options(test_banz_v19_dsa_dev_chain PRIVATE -Wall -Wextra -Werror -O2)
    add_test(NAME banz_v19_dsa_dev_chain COMMAND test_banz_v19_dsa_dev_chain)

    add_executable(test_banz_v20_lane_speed
        tests/test_banz_v20_lane_speed.cpp
    )
    target_include_directories(test_banz_v20_lane_speed PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tools)
    target_link_libraries(test_banz_v20_lane_speed PRIVATE banz_f1)
    target_compile_options(test_banz_v20_lane_speed PRIVATE -Wall -Wextra -Werror -O2)
    add_test(NAME banz_v20_lane_speed COMMAND test_banz_v20_lane_speed)

    add_executable(test_banz_v110_glm
        tests/test_banz_v110_glm.cpp
    )
    target_include_directories(test_banz_v110_glm PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tools
                               ${CMAKE_CURRENT_SOURCE_DIR}/engine/include)
    target_compile_definitions(test_banz_v110_glm PRIVATE BANZ_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
    target_compile_options(test_banz_v110_glm PRIVATE -Wall -Wextra -Werror -O2)
    find_package(Threads REQUIRED)
    target_link_libraries(test_banz_v110_glm PRIVATE Threads::Threads)
    add_test(NAME banz_v110_glm COMMAND test_banz_v110_glm)

    add_executable(test_banz_v110_dsv41_shapes
        tests/test_banz_v110_dsv41_shapes.cpp
    )
    target_include_directories(test_banz_v110_dsv41_shapes PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tools)
    target_link_libraries(test_banz_v110_dsv41_shapes PRIVATE banz_f1)
    target_compile_options(test_banz_v110_dsv41_shapes PRIVATE -Wall -Wextra -Werror -O2)
    add_test(NAME banz_v110_dsv41_shapes COMMAND test_banz_v110_dsv41_shapes)

    add_executable(test_banz_spec_goodput
        tests/test_banz_spec_goodput.cpp
    )
    target_link_libraries(test_banz_spec_goodput PRIVATE banz_f1)
    target_compile_options(test_banz_spec_goodput PRIVATE -Wall -Wextra -Werror -O2)
    add_test(NAME banz_spec_goodput COMMAND test_banz_spec_goodput)

    add_executable(test_banz_topk64
        tests/test_banz_topk64.cpp
    )
    target_include_directories(test_banz_topk64 PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tools)
    target_link_libraries(test_banz_topk64 PRIVATE banz_f1)
    target_compile_options(test_banz_topk64 PRIVATE -Wall -Wextra -Werror -O2)
    add_test(NAME banz_topk64 COMMAND test_banz_topk64)

    add_executable(test_banz_index_regions
        tests/test_banz_index_regions.cpp
    )
    target_include_directories(test_banz_index_regions PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tools)
    target_compile_options(test_banz_index_regions PRIVATE -Wall -Wextra -Werror -O2)
    add_test(NAME banz_index_regions COMMAND test_banz_index_regions)

    add_executable(test_banz_workspace_census
        tests/test_banz_workspace_census.cpp
    )
    target_link_libraries(test_banz_workspace_census PRIVATE banz_f1)
    target_compile_options(test_banz_workspace_census PRIVATE -Wall -Wextra -Werror -O2)
    add_test(NAME banz_workspace_census COMMAND test_banz_workspace_census)

    add_executable(test_banz_ar_world
        tests/test_banz_ar_world.cpp
    )
    target_link_libraries(test_banz_ar_world PRIVATE banz_f1)
    target_compile_options(test_banz_ar_world PRIVATE -Wall -Wextra -Werror -O2)
    add_test(NAME banz_ar_world COMMAND test_banz_ar_world)

    add_executable(banz_ar_world_bench
        tools/banz_ar_world_bench.cpp
    )
    target_link_libraries(banz_ar_world_bench PRIVATE banz_f1 pthread)
    target_compile_options(banz_ar_world_bench PRIVATE -Wall -Wextra -Werror -O2 -march=native)

    add_executable(test_dsv41_a2_sram_unpack
        tests/test_dsv41_a2_sram_unpack.cpp
    )
    target_include_directories(test_dsv41_a2_sram_unpack PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tools)
    target_link_libraries(test_dsv41_a2_sram_unpack PRIVATE banz_f1)
    target_compile_options(test_dsv41_a2_sram_unpack PRIVATE -Wall -Wextra -Werror -O2)
    add_test(NAME dsv41_a2_sram_unpack COMMAND test_dsv41_a2_sram_unpack)

    add_executable(test_qwen4_roof_w1
        tests/test_qwen4_roof_w1.cpp
    )
    target_include_directories(test_qwen4_roof_w1 PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tools)
    target_link_libraries(test_qwen4_roof_w1 PRIVATE banz_f1)
    target_compile_options(test_qwen4_roof_w1 PRIVATE -Wall -Wextra -Werror -O2)
    add_test(NAME qwen4_roof_w1 COMMAND test_qwen4_roof_w1)

    add_executable(test_banz_dyn_hbm_qman
        tests/test_banz_dyn_hbm_qman.cpp
    )
    target_link_libraries(test_banz_dyn_hbm_qman PRIVATE banz_f1)
    target_compile_options(test_banz_dyn_hbm_qman PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME banz_dyn_hbm_qman COMMAND test_banz_dyn_hbm_qman)


    add_executable(test_dsv41_ep4_pingpong
        tests/test_dsv41_ep4_pingpong.cpp
    )
    target_include_directories(test_dsv41_ep4_pingpong PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tools)
    target_link_libraries(test_dsv41_ep4_pingpong PRIVATE banz_f1)
    target_compile_options(test_dsv41_ep4_pingpong PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME dsv41_ep4_pingpong COMMAND test_dsv41_ep4_pingpong)

    add_executable(test_dsv41_ep4_join6 tests/test_dsv41_ep4_join6.cpp)
    target_include_directories(test_dsv41_ep4_join6 PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tools)
    target_link_libraries(test_dsv41_ep4_join6 PRIVATE banz_f1)
    target_compile_options(test_dsv41_ep4_join6 PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME dsv41_ep4_join6 COMMAND test_dsv41_ep4_join6)

    add_executable(test_dsv41_ep4_latch tests/test_dsv41_ep4_latch.cpp)
    target_include_directories(test_dsv41_ep4_latch PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tools ${CMAKE_CURRENT_SOURCE_DIR}/engine/include)
    target_compile_options(test_dsv41_ep4_latch PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    target_compile_definitions(test_dsv41_ep4_latch PRIVATE BANZ_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
    target_link_libraries(test_dsv41_ep4_latch PRIVATE Threads::Threads)
    add_test(NAME dsv41_ep4_latch COMMAND test_dsv41_ep4_latch)

    add_executable(test_dsv41_ep4_latch_late_clear tests/test_dsv41_ep4_latch_late_clear.cpp)
    target_include_directories(test_dsv41_ep4_latch_late_clear PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tools ${CMAKE_CURRENT_SOURCE_DIR}/engine/include)
    target_compile_options(test_dsv41_ep4_latch_late_clear PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    target_link_libraries(test_dsv41_ep4_latch_late_clear PRIVATE Threads::Threads)
    add_test(NAME dsv41_ep4_latch_late_clear COMMAND test_dsv41_ep4_latch_late_clear 200)

    add_executable(test_core_card_idle tests/test_core_card_idle.cpp)
    target_include_directories(test_core_card_idle PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/engine/include)
    target_compile_options(test_core_card_idle PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    target_compile_definitions(test_core_card_idle PRIVATE BANZ_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
    add_test(NAME core_card_idle COMMAND test_core_card_idle)

    foreach(hc core_wait_nap core_rank_place)  # hostcure: card waits that sleep, ranks on free cores (both off)
        add_executable(test_${hc} tests/test_${hc}.cpp)
        target_include_directories(test_${hc} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/engine/include)
        target_compile_options(test_${hc} PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
        target_compile_definitions(test_${hc} PRIVATE BANZ_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
        target_link_libraries(test_${hc} PRIVATE Threads::Threads)
        add_test(NAME ${hc} COMMAND test_${hc})
    endforeach()
    target_sources(test_core_rank_place PRIVATE engine/src/core/worker_pool.cpp engine/src/core/watchdog.cpp)
    add_test(NAME core_rank_place_helpers COMMAND test_core_rank_place helpers)

    # idxcache: kept key index launch cache (BANZ_CORE_LAUNCH_KEEP, off)
    add_executable(test_core_launch_keep tests/test_core_launch_keep.cpp)
    target_include_directories(test_core_launch_keep PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/engine/include)
    target_compile_options(test_core_launch_keep PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    target_compile_definitions(test_core_launch_keep PRIVATE BANZ_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
    add_test(NAME core_launch_keep_unset COMMAND test_core_launch_keep 0)
    add_test(NAME core_launch_keep_on COMMAND test_core_launch_keep 1)
    add_test(NAME core_launch_keep_bad COMMAND test_core_launch_keep 0)
    set_tests_properties(core_launch_keep_on PROPERTIES ENVIRONMENT "BANZ_CORE_LAUNCH_KEEP=1")
    set_tests_properties(core_launch_keep_bad PROPERTIES ENVIRONMENT "BANZ_CORE_LAUNCH_KEEP=yes")

    add_executable(test_core_ab_turns tests/test_core_ab_turns.cpp)  # BANZ_CORE_AB: two forms of a step take turns
    target_include_directories(test_core_ab_turns PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/engine/include)
    target_compile_options(test_core_ab_turns PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    target_compile_definitions(test_core_ab_turns PRIVATE BANZ_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
    target_link_libraries(test_core_ab_turns PRIVATE Threads::Threads)
    add_test(NAME core_ab_turns COMMAND test_core_ab_turns)

    add_executable(test_core_dyn_qman_fetch tests/test_core_dyn_qman_fetch.cpp)
    target_include_directories(test_core_dyn_qman_fetch PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/engine/include)
    target_compile_options(test_core_dyn_qman_fetch PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME core_dyn_qman_fetch COMMAND test_core_dyn_qman_fetch)
    add_executable(test_core_finite_guard tests/test_core_finite_guard.cpp)
    target_include_directories(test_core_finite_guard PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/engine/include)
    target_compile_options(test_core_finite_guard PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME core_finite_guard COMMAND test_core_finite_guard)
    add_executable(test_core_finite_finder tests/test_core_finite_finder.cpp)
    target_include_directories(test_core_finite_finder PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/engine/include)
    target_compile_options(test_core_finite_finder PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME core_finite_finder COMMAND test_core_finite_finder)
    add_executable(test_core_step_rerun tests/test_core_step_rerun.cpp)
    target_include_directories(test_core_step_rerun PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/engine/include)
    target_compile_options(test_core_step_rerun PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    target_link_libraries(test_core_step_rerun PRIVATE Threads::Threads)
    add_test(NAME core_step_rerun COMMAND test_core_step_rerun)
    add_executable(test_core_rank_crew tests/test_core_rank_crew.cpp)
    target_include_directories(test_core_rank_crew PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/engine/include)
    target_compile_options(test_core_rank_crew PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    target_link_libraries(test_core_rank_crew PRIVATE Threads::Threads)
    add_test(NAME core_rank_crew COMMAND test_core_rank_crew)
    add_executable(test_core_block_drafts tests/test_core_block_drafts.cpp)
    target_include_directories(test_core_block_drafts PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/engine/include)
    target_compile_options(test_core_block_drafts PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    target_link_libraries(test_core_block_drafts PRIVATE banz_f1 Threads::Threads)
    add_test(NAME core_block_drafts COMMAND test_core_block_drafts)
    add_executable(test_core_fresh_fill tests/test_core_fresh_fill.cpp)
    target_include_directories(test_core_fresh_fill PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/engine/include)
    target_compile_options(test_core_fresh_fill PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME core_fresh_fill COMMAND test_core_fresh_fill)

    # DirectScalCard::open on a fake driver: the program answers every driver entry point itself (its own dlopen hands
    # the library the program), so the open waits, the idle check and the refusal texts run through the real open and no
    # card is touched. ENABLE_EXPORTS makes the fake entry points visible to the library.
    add_executable(test_core_card_open tests/test_core_card_open.cpp)
    target_link_libraries(test_core_card_open PRIVATE banz_f1 ${CMAKE_DL_LIBS})
    set_target_properties(test_core_card_open PROPERTIES ENABLE_EXPORTS ON)
    target_compile_options(test_core_card_open PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME core_card_open COMMAND test_core_card_open)

    add_executable(test_dsv41_fused_tpc_ops
        tests/test_dsv41_fused_tpc_ops.cpp
    )
    target_include_directories(test_dsv41_fused_tpc_ops PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tools)
    target_link_libraries(test_dsv41_fused_tpc_ops PRIVATE banz_f1)
    target_compile_options(test_dsv41_fused_tpc_ops PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME dsv41_fused_tpc_ops COMMAND test_dsv41_fused_tpc_ops)

    add_executable(test_dsv41_single_chain_ar
        tests/test_dsv41_single_chain_ar.cpp
    )
    target_include_directories(test_dsv41_single_chain_ar PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tools)
    target_link_libraries(test_dsv41_single_chain_ar PRIVATE banz_f1)
    target_compile_options(test_dsv41_single_chain_ar PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME dsv41_single_chain_ar COMMAND test_dsv41_single_chain_ar)
    add_executable(test_qwen4_tp_step_chain
        tests/test_qwen4_tp_step_chain.cpp
    )
    target_include_directories(test_qwen4_tp_step_chain PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tools)
    target_link_libraries(test_qwen4_tp_step_chain PRIVATE banz_f1)
    target_compile_options(test_qwen4_tp_step_chain PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    target_compile_definitions(test_qwen4_tp_step_chain PRIVATE BANZ_SRC_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
    add_test(NAME qwen4_tp_step_chain COMMAND test_qwen4_tp_step_chain)

    add_executable(test_dsv41_sum_chain_frozen
        tests/test_dsv41_sum_chain_frozen.cpp
    )
    target_include_directories(test_dsv41_sum_chain_frozen PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tools)
    target_link_libraries(test_dsv41_sum_chain_frozen PRIVATE banz_f1)
    target_compile_options(test_dsv41_sum_chain_frozen PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME dsv41_sum_chain_frozen COMMAND test_dsv41_sum_chain_frozen)

    add_executable(test_dsv41_draft_chain
        tests/test_dsv41_draft_chain.cpp
    )
    target_include_directories(test_dsv41_draft_chain PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tools)
    target_link_libraries(test_dsv41_draft_chain PRIVATE banz_f1)
    target_compile_options(test_dsv41_draft_chain PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME dsv41_draft_chain COMMAND test_dsv41_draft_chain)

    add_executable(test_dsv41_boot_kernels
        tests/test_dsv41_boot_kernels.cpp
    )
    target_include_directories(test_dsv41_boot_kernels PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tools)
    target_link_libraries(test_dsv41_boot_kernels PRIVATE banz_f1)
    target_compile_options(test_dsv41_boot_kernels PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME dsv41_boot_kernels COMMAND test_dsv41_boot_kernels)

    add_executable(test_dsv41_pool_reuse tests/test_dsv41_pool_reuse.cpp)
    target_include_directories(test_dsv41_pool_reuse PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tools)
    target_link_libraries(test_dsv41_pool_reuse PRIVATE banz_f1 pthread)
    target_compile_options(test_dsv41_pool_reuse PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME dsv41_pool_reuse COMMAND test_dsv41_pool_reuse)

    add_executable(test_core_union_table engine/tests/test_core_union_table.cpp)
    target_include_directories(test_core_union_table PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/engine/include)
    target_compile_options(test_core_union_table PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME test_core_union_table COMMAND test_core_union_table)

    add_executable(test_core_tile_plan_threads engine/tests/test_core_tile_plan_threads.cpp)
    target_include_directories(test_core_tile_plan_threads PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/engine/include)
    target_compile_options(test_core_tile_plan_threads PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME test_core_tile_plan_threads
             COMMAND test_core_tile_plan_threads ${CMAKE_CURRENT_SOURCE_DIR}/engine/include/banz/core/attention/mme_attn.hpp)

    add_executable(test_core_tile_plan_verify engine/tests/test_core_tile_plan_verify.cpp)
    target_include_directories(test_core_tile_plan_verify PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/engine/include)
    target_compile_options(test_core_tile_plan_verify PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME test_core_tile_plan_verify
             COMMAND test_core_tile_plan_verify ${CMAKE_CURRENT_SOURCE_DIR}/engine/include/banz/core/attention/mme_attn.hpp)

    add_executable(test_core_first_tiles engine/tests/test_core_first_tiles.cpp)
    target_include_directories(test_core_first_tiles PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/engine/include)
    target_compile_options(test_core_first_tiles PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME test_core_first_tiles
             COMMAND test_core_first_tiles ${CMAKE_CURRENT_SOURCE_DIR}/engine/include/banz/core/attention/mme_attn.hpp)

    # The faster FP4 key gather (BANZ_CORE_KV_UNPACK_FP4_FAST): grid, choice and the way back; one run per switch value.
    add_executable(test_core_key_gather engine/tests/test_core_key_gather.cpp)
    target_include_directories(test_core_key_gather PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/engine/include)
    target_compile_options(test_core_key_gather PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME test_core_key_gather_off COMMAND test_core_key_gather 0)
    add_test(NAME test_core_key_gather_on COMMAND test_core_key_gather 1)
    set_tests_properties(test_core_key_gather_off PROPERTIES ENVIRONMENT "BANZ_CORE_KV_UNPACK_FP4_FAST=0")
    set_tests_properties(test_core_key_gather_on PROPERTIES ENVIRONMENT "BANZ_CORE_KV_UNPACK_FP4_FAST=1")

    add_executable(test_core_early_shard engine/tests/test_core_early_shard.cpp)
    target_include_directories(test_core_early_shard PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/engine/include)
    target_compile_options(test_core_early_shard PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME test_core_early_shard
             COMMAND test_core_early_shard ${CMAKE_CURRENT_SOURCE_DIR}/engine/include/banz/core/attention/mme_attn.hpp
                     ${CMAKE_CURRENT_SOURCE_DIR}/engine/include/banz/core/key_search/mme_idx.hpp
                     ${CMAKE_CURRENT_SOURCE_DIR}/tools/banz_dsv41_session.hpp
                     ${CMAKE_CURRENT_SOURCE_DIR}/engine/include/banz/core/key_search/early_emit.hpp
                     ${CMAKE_CURRENT_SOURCE_DIR}/engine/include/banz/core/session/key_index_hooks.hpp
                     ${CMAKE_CURRENT_SOURCE_DIR}/engine/include/banz/core/session/attention_step.hpp)

    add_executable(test_core_list_need engine/tests/test_core_list_need.cpp)
    target_include_directories(test_core_list_need PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/engine/include)
    target_compile_options(test_core_list_need PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME test_core_list_need
             COMMAND test_core_list_need ${CMAKE_CURRENT_SOURCE_DIR}/engine/include/banz/core/attention/mme_attn.hpp
                     ${CMAKE_CURRENT_SOURCE_DIR}/tools/banz_dsv41_session.hpp
                     ${CMAKE_CURRENT_SOURCE_DIR}/engine/include/banz/core/key_search/slot_launch.hpp
                     ${CMAKE_CURRENT_SOURCE_DIR}/engine/include/banz/core/key_search/early_emit.hpp
                     ${CMAKE_CURRENT_SOURCE_DIR}/engine/include/banz/core/session/attention_step.hpp)

    add_executable(test_core_rows_split_chain engine/tests/test_core_rows_split_chain.cpp)
    target_include_directories(test_core_rows_split_chain PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/engine/include)
    target_compile_options(test_core_rows_split_chain PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME test_core_rows_split_chain
             COMMAND test_core_rows_split_chain ${CMAKE_CURRENT_SOURCE_DIR}/engine/include/banz/core/attention/mme_attn.hpp)

    add_executable(test_core_plan_facts engine/tests/test_core_plan_facts.cpp)
    target_include_directories(test_core_plan_facts PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/engine/include)
    target_compile_options(test_core_plan_facts PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME test_core_plan_facts
             COMMAND test_core_plan_facts ${CMAKE_CURRENT_SOURCE_DIR}/tools/banz_dsv41_session.hpp
                     ${CMAKE_CURRENT_SOURCE_DIR}/addons/dsv41/src/dsv41_driver.cpp
                     ${CMAKE_CURRENT_SOURCE_DIR}/engine/src/step_executor.cpp
                     ${CMAKE_CURRENT_SOURCE_DIR}/engine/include/banz/core/session/live_step.hpp)

    add_executable(test_core_bank_order engine/tests/test_core_bank_order.cpp)
    target_include_directories(test_core_bank_order PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/engine/include)
    target_compile_options(test_core_bank_order PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME test_core_bank_order COMMAND test_core_bank_order)

    add_executable(test_core_index_coverage engine/tests/test_core_index_coverage.cpp)
    target_include_directories(test_core_index_coverage PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/engine/include)
    target_compile_options(test_core_index_coverage PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME test_core_index_coverage COMMAND test_core_index_coverage)

    add_executable(test_core_draft_pay engine/tests/test_core_draft_pay.cpp)
    target_include_directories(test_core_draft_pay PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/engine/include)
    target_compile_options(test_core_draft_pay PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME test_core_draft_pay COMMAND test_core_draft_pay)

    add_executable(test_core_draft_rows engine/tests/test_core_draft_rows.cpp)
    target_include_directories(test_core_draft_rows PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/engine/include)
    target_compile_options(test_core_draft_rows PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME test_core_draft_rows COMMAND test_core_draft_rows)

    add_executable(test_core_draft_prices engine/tests/test_core_draft_prices.cpp)
    target_include_directories(test_core_draft_prices PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/engine/include)
    target_compile_options(test_core_draft_prices PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME test_core_draft_prices COMMAND test_core_draft_prices)

    # What a prompt beside writers is owed: the scheduler and the drafter replayed over measured step times.
    add_executable(test_core_prompt_owed engine/tests/test_core_prompt_owed.cpp)
    target_link_libraries(test_core_prompt_owed PRIVATE banz_f1)
    target_compile_options(test_core_prompt_owed PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME test_core_prompt_owed COMMAND test_core_prompt_owed)

    add_executable(test_core_step_chain engine/tests/test_core_step_chain.cpp)
    target_include_directories(test_core_step_chain PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/engine/include)
    target_compile_options(test_core_step_chain PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME test_core_step_chain COMMAND test_core_step_chain)

    add_executable(test_core_masked_pick engine/tests/test_core_masked_pick.cpp)
    target_include_directories(test_core_masked_pick PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/engine/include)
    target_compile_options(test_core_masked_pick PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME test_core_masked_pick COMMAND test_core_masked_pick)

    add_executable(test_core_row_fill engine/tests/test_core_row_fill.cpp)
    target_link_libraries(test_core_row_fill PRIVATE banz_f1)
    target_compile_options(test_core_row_fill PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME test_core_row_fill COMMAND test_core_row_fill)

    add_executable(test_core_slack_probe engine/tests/test_core_slack_probe.cpp)
    target_include_directories(test_core_slack_probe PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/engine/include)
    target_compile_options(test_core_slack_probe PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME test_core_slack_probe COMMAND test_core_slack_probe)

    add_executable(test_qwen4_long_step engine/tests/test_qwen4_long_step.cpp)
    target_include_directories(test_qwen4_long_step PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/engine/include)
    target_compile_options(test_qwen4_long_step PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME test_qwen4_long_step COMMAND test_qwen4_long_step)

    add_executable(test_core_stage_counts engine/tests/test_core_stage_counts.cpp)
    target_include_directories(test_core_stage_counts PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/engine/include)
    target_compile_options(test_core_stage_counts PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME test_core_stage_counts COMMAND test_core_stage_counts)

    add_executable(test_dsv41_many_chats tests/test_dsv41_many_chats.cpp)
    target_include_directories(test_dsv41_many_chats PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tools)
    target_link_libraries(test_dsv41_many_chats PRIVATE banz_f1)
    target_compile_options(test_dsv41_many_chats PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME dsv41_many_chats COMMAND test_dsv41_many_chats)

    add_executable(test_dsv41_topk_team
        tests/test_dsv41_topk_team.cpp
    )
    target_include_directories(test_dsv41_topk_team PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tools)
    target_link_libraries(test_dsv41_topk_team PRIVATE banz_f1 pthread)
    target_compile_options(test_dsv41_topk_team PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME dsv41_topk_team COMMAND test_dsv41_topk_team)
    add_test(NAME dsv41_topk_team_on COMMAND test_dsv41_topk_team on)

    add_executable(test_dsv41_kv_targets
        tests/test_dsv41_kv_targets.cpp
    )
    target_include_directories(test_dsv41_kv_targets PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tools)
    target_link_libraries(test_dsv41_kv_targets PRIVATE banz_f1)
    target_compile_options(test_dsv41_kv_targets PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME dsv41_kv_targets COMMAND test_dsv41_kv_targets)

    add_executable(test_dsv41_dd_mme_attn
        tests/test_dsv41_dd_mme_attn.cpp
    )
    target_include_directories(test_dsv41_dd_mme_attn PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/tools
        ${CMAKE_CURRENT_SOURCE_DIR}
    )
    target_link_libraries(test_dsv41_dd_mme_attn PRIVATE banz_f1)
    target_compile_options(test_dsv41_dd_mme_attn PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME dsv41_dd_mme_attn COMMAND test_dsv41_dd_mme_attn)

    # Writing step card attention binder over route b (banz/core/attention/card_attn_chains.hpp, BANZ_CORE_CARD_ATTN).
    add_executable(test_dsv41_card_attn
        tests/test_dsv41_card_attn.cpp
    )
    target_include_directories(test_dsv41_card_attn PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/tools
        ${CMAKE_CURRENT_SOURCE_DIR}
    )
    target_link_libraries(test_dsv41_card_attn PRIVATE banz_f1)
    target_compile_options(test_dsv41_card_attn PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME dsv41_card_attn COMMAND test_dsv41_card_attn)

    add_executable(test_dsv41_tp4_compact_moe
        tests/test_dsv41_tp4_compact_moe.cpp
    )
    target_include_directories(test_dsv41_tp4_compact_moe PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tools)
    target_link_libraries(test_dsv41_tp4_compact_moe PRIVATE banz_f1)
    target_compile_options(test_dsv41_tp4_compact_moe PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME dsv41_tp4_compact_moe COMMAND test_dsv41_tp4_compact_moe)

    # MmeAttnCache::BuildThreadPool: no published share stays unclaimed (live ds3b hang 12-22 23:17)
    add_executable(test_dsv41_build_pool
        engine/tests/test_dsv41_build_pool.cpp
    )
    target_include_directories(test_dsv41_build_pool PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tools)
    target_link_libraries(test_dsv41_build_pool PRIVATE banz_f1 pthread)
    target_compile_options(test_dsv41_build_pool PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME dsv41_build_pool COMMAND test_dsv41_build_pool)

    add_executable(test_dsv41_list_ready tests/test_dsv41_list_ready.cpp)
    target_include_directories(test_dsv41_list_ready PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tools ${CMAKE_CURRENT_SOURCE_DIR}/engine/include)
    target_compile_options(test_dsv41_list_ready PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    target_compile_definitions(test_dsv41_list_ready PRIVATE BANZ_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
    add_test(NAME dsv41_list_ready COMMAND test_dsv41_list_ready)

    # BANZ_DSV41_IDX_REAL_ROWS: TPC index op grids on the step's real rows; one process a switch value.
    add_executable(test_dsv41_idx_real_rows tests/test_dsv41_idx_real_rows.cpp)
    target_include_directories(test_dsv41_idx_real_rows PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tools ${CMAKE_CURRENT_SOURCE_DIR}/engine/include)
    target_compile_options(test_dsv41_idx_real_rows PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    target_compile_definitions(test_dsv41_idx_real_rows PRIVATE BANZ_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
    add_test(NAME dsv41_idx_real_rows_unset COMMAND test_dsv41_idx_real_rows 0)
    add_test(NAME dsv41_idx_real_rows_on COMMAND test_dsv41_idx_real_rows 1)
    add_test(NAME dsv41_idx_real_rows_bad COMMAND test_dsv41_idx_real_rows 0)
    set_tests_properties(dsv41_idx_real_rows_on PROPERTIES ENVIRONMENT "BANZ_DSV41_IDX_REAL_ROWS=1")
    set_tests_properties(dsv41_idx_real_rows_bad PROPERTIES ENVIRONMENT "BANZ_DSV41_IDX_REAL_ROWS=yes")
    set_tests_properties(dsv41_build_pool PROPERTIES TIMEOUT 300)

    # CompactMoE Up-phase overlap flag: one run per environment, expected schedule on the command line
    # (<up pair at decode rows> <down pair> <up pair at prefill rows>).
    add_executable(test_dsv41_cm_up_overlap
        tests/test_dsv41_cm_up_overlap.cpp
    )
    target_include_directories(test_dsv41_cm_up_overlap PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tools)
    target_link_libraries(test_dsv41_cm_up_overlap PRIVATE banz_f1)
    target_compile_options(test_dsv41_cm_up_overlap PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    # Case format: name|expected|overlap flag value|pair flag value ("-" leaves a flag empty, i.e. unset).
    foreach(cm_case IN ITEMS
            "unset|1 1 0|-|-"
            "on|0 1 0|1|-"
            "zero|1 1 0|0|-"
            "junk|1 1 0|yes|-"
            "on_vs_forced_pairs|0 1 0|1|2"
            "forced_pairs_today|1 1 1|-|2"
            "pairs_off_today|0 0 0|-|0")
        string(REPLACE "|" ";" cm_fields "${cm_case}")
        list(GET cm_fields 0 cm_name)
        list(GET cm_fields 1 cm_expect)
        list(GET cm_fields 2 cm_overlap)
        list(GET cm_fields 3 cm_pair)
        string(REPLACE "-" "" cm_overlap "${cm_overlap}")
        string(REPLACE "-" "" cm_pair "${cm_pair}")
        separate_arguments(cm_expect_args UNIX_COMMAND "${cm_expect}")
        add_test(NAME dsv41_cm_up_overlap_${cm_name} COMMAND test_dsv41_cm_up_overlap ${cm_expect_args})
        set_tests_properties(dsv41_cm_up_overlap_${cm_name} PROPERTIES ENVIRONMENT
            "BANZ_DSV41_CM_UP_OVERLAP=${cm_overlap};BANZ_DSV41_COMPACT_MOE_PAIR_UNPACK=${cm_pair}")
    endforeach()

    # Scaled-LUT CompactMoE unpack flag: kernel choice table plus one run per flag value.
    add_executable(test_dsv41_cm_unpack_slut
        tests/test_dsv41_cm_unpack_slut.cpp
    )
    target_include_directories(test_dsv41_cm_unpack_slut PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tools)
    target_link_libraries(test_dsv41_cm_unpack_slut PRIVATE banz_f1)
    target_compile_options(test_dsv41_cm_unpack_slut PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    foreach(cm_slut IN ITEMS "unset|0|" "on|1|1" "zero|0|0")
        string(REPLACE "|" ";" cm_fields "${cm_slut}")
        list(GET cm_fields 0 cm_name)
        list(GET cm_fields 1 cm_expect)
        list(GET cm_fields 2 cm_value)
        add_test(NAME dsv41_cm_unpack_slut_${cm_name} COMMAND test_dsv41_cm_unpack_slut ${cm_expect})
        set_tests_properties(dsv41_cm_unpack_slut_${cm_name} PROPERTIES ENVIRONMENT
            "BANZ_DSV41_CM_UNPACK_SLUT=${cm_value}")
    endforeach()

    # Vector code read form of the scaled-LUT unpack (BANZ_DSV41_CM_UNPACK_CCV): choice, the unpack table's load
    # order and fallbacks, Direct Decode's tables unchanged; one run per pair of switch values (ccv, slut).
    add_executable(test_dsv41_cm_unpack_ccv tests/test_dsv41_cm_unpack_ccv.cpp)
    target_include_directories(test_dsv41_cm_unpack_ccv PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tools)
    target_link_libraries(test_dsv41_cm_unpack_ccv PRIVATE banz_f1)
    target_compile_options(test_dsv41_cm_unpack_ccv PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    foreach(cm_ccv IN ITEMS "unset|0|0||" "on|1|1|1|1" "noslut|1|0|1|0" "zero|0|1|0|1")
        string(REPLACE "|" ";" ccv_fields "${cm_ccv}")
        list(GET ccv_fields 0 ccv_name)
        list(GET ccv_fields 1 ccv_expect)
        list(GET ccv_fields 2 ccv_slut_expect)
        list(GET ccv_fields 3 ccv_value)
        list(GET ccv_fields 4 ccv_slut_value)
        add_test(NAME dsv41_cm_unpack_ccv_${ccv_name}
                 COMMAND test_dsv41_cm_unpack_ccv ${ccv_expect} ${ccv_slut_expect})
        set_tests_properties(dsv41_cm_unpack_ccv_${ccv_name} PROPERTIES ENVIRONMENT
            "BANZ_DSV41_CM_UNPACK_CCV=${ccv_value};BANZ_DSV41_CM_UNPACK_SLUT=${ccv_slut_value}")
    endforeach()

    # The fast linear expert unpack (BANZ_CORE_MXFP4_UNPACK_FAST_F8): which tables load it, its launch, the way back.
    add_executable(test_dsv41_unpack_fast_f8 tests/test_dsv41_unpack_fast_f8.cpp)
    target_include_directories(test_dsv41_unpack_fast_f8 PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tools)
    target_link_libraries(test_dsv41_unpack_fast_f8 PRIVATE banz_f1)
    target_compile_options(test_dsv41_unpack_fast_f8 PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME dsv41_unpack_fast_f8_off COMMAND test_dsv41_unpack_fast_f8 0)
    add_test(NAME dsv41_unpack_fast_f8_on COMMAND test_dsv41_unpack_fast_f8 1)
    set_tests_properties(dsv41_unpack_fast_f8_off PROPERTIES ENVIRONMENT "BANZ_CORE_MXFP4_UNPACK_FAST_F8=0")
    set_tests_properties(dsv41_unpack_fast_f8_on PROPERTIES ENVIRONMENT "BANZ_CORE_MXFP4_UNPACK_FAST_F8=1")

    # Dense candidate scores above 16K positions (BANZ_DSV41_IDX_CAND_DENSE): the gather rule against
    # idx_score_bf16's candidate host reference, rows with differing candidate lists.
    add_executable(test_dsv41_idx_cand_dense tests/test_dsv41_idx_cand_dense.cpp)
    target_include_directories(test_dsv41_idx_cand_dense PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tools)
    target_link_libraries(test_dsv41_idx_cand_dense PRIVATE banz_f1)
    target_compile_options(test_dsv41_idx_cand_dense PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME dsv41_idx_cand_dense COMMAND test_dsv41_idx_cand_dense)
    # Byte check of the dense candidate scores against the TPC fallback (BANZ_DSV41_IDX_CAND_DENSE_CHECK).
    add_executable(test_dsv41_idx_cand_check tests/test_dsv41_idx_cand_check.cpp)
    target_include_directories(test_dsv41_idx_cand_check PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tools ${CMAKE_CURRENT_SOURCE_DIR}/engine/include)
    target_compile_options(test_dsv41_idx_cand_check PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    target_compile_definitions(test_dsv41_idx_cand_check PRIVATE BANZ_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
    add_test(NAME dsv41_idx_cand_check COMMAND test_dsv41_idx_cand_check)

    # Expert route count (banz/core/experts/route_count.hpp): counts per layer and expert, prompt and decode apart,
    # windows, padding dropped, off without its setting. Writes only inside a fresh folder in the build dir.
    add_executable(test_core_route_count tests/test_core_route_count.cpp)
    target_include_directories(test_core_route_count PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/engine/include)
    target_compile_options(test_core_route_count PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME core_route_count COMMAND test_core_route_count ${CMAKE_CURRENT_BINARY_DIR})

    # Scaled CompactMoE kickoff flag: k_up table, today's selector kept, one run per flag value.
    add_executable(test_dsv41_cm_kickoff_scale
        tests/test_dsv41_cm_kickoff_scale.cpp
    )
    target_include_directories(test_dsv41_cm_kickoff_scale PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tools)
    target_link_libraries(test_dsv41_cm_kickoff_scale PRIVATE banz_f1)
    target_compile_options(test_dsv41_cm_kickoff_scale PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    foreach(cm_kick IN ITEMS "unset|0|" "on|1|1" "zero|0|0")
        string(REPLACE "|" ";" cm_fields "${cm_kick}")
        list(GET cm_fields 0 cm_name)
        list(GET cm_fields 1 cm_expect)
        list(GET cm_fields 2 cm_value)
        add_test(NAME dsv41_cm_kickoff_scale_${cm_name} COMMAND test_dsv41_cm_kickoff_scale ${cm_expect})
        set_tests_properties(dsv41_cm_kickoff_scale_${cm_name} PROPERTIES ENVIRONMENT
            "BANZ_DSV41_CM_KICKOFF_SCALE=${cm_value}")
    endforeach()
    # Decode-aware FP8 hot-expert set and the PROF_CM_REUSE counters: presence scores, halving, interval,
    # selection against token counts, reuse shares.
    add_executable(test_dsv41_cm_hot_decode
        tests/test_dsv41_cm_hot_decode.cpp
    )
    target_include_directories(test_dsv41_cm_hot_decode PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tools)
    target_link_libraries(test_dsv41_cm_hot_decode PRIVATE banz_f1)
    target_compile_options(test_dsv41_cm_hot_decode PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    foreach(cm_hot IN ITEMS "unset|0|" "on16|16|16" "zero|0|0")
        string(REPLACE "|" ";" cm_fields "${cm_hot}")
        list(GET cm_fields 0 cm_name)
        list(GET cm_fields 1 cm_expect)
        list(GET cm_fields 2 cm_value)
        add_test(NAME dsv41_cm_hot_decode_${cm_name} COMMAND test_dsv41_cm_hot_decode ${cm_expect})
        set_tests_properties(dsv41_cm_hot_decode_${cm_name} PROPERTIES ENVIRONMENT
            "BANZ_DSV41_CM_HOT_DECODE=${cm_value}")
    endforeach()

    # Hot FP8 slot refill: a slot takes its new expert only after the chain copying it completed; a failed chain
    # leaves its slots empty and is counted.
    add_executable(test_dsv41_cm_hot_publish tests/test_dsv41_cm_hot_publish.cpp)
    target_include_directories(test_dsv41_cm_hot_publish PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tools)
    target_link_libraries(test_dsv41_cm_hot_publish PRIVATE banz_f1)
    target_compile_options(test_dsv41_cm_hot_publish PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME dsv41_cm_hot_publish COMMAND test_dsv41_cm_hot_publish)

    # BANZ_DSV41_HOT_CHAT_FIRST: chat floor first, then fixed scratch, then the FP8 hot set; refusal numbers.
    add_executable(test_dsv41_hot_budget tests/test_dsv41_hot_budget.cpp)
    target_include_directories(test_dsv41_hot_budget PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tools)
    target_link_libraries(test_dsv41_hot_budget PRIVATE banz_f1)
    target_compile_options(test_dsv41_hot_budget PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME dsv41_hot_budget COMMAND test_dsv41_hot_budget)

    # Second expert copies reserved before the FP8 hot set (core hot_budget): keep, guard, copy bytes, lines.
    add_executable(test_core_hot_budget_copies tests/test_core_hot_budget_copies.cpp)
    target_link_libraries(test_core_hot_budget_copies PRIVATE banz_f1)
    target_compile_options(test_core_hot_budget_copies PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME core_hot_budget_copies COMMAND test_core_hot_budget_copies)
    # Hook points of the copies' room: the session's hot_chat_first and the dry start's per rank line.
    add_executable(test_core_holdroom_hook tests/test_core_holdroom_hook.cpp)
    target_compile_options(test_core_holdroom_hook PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    target_compile_definitions(test_core_holdroom_hook PRIVATE BANZ_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
    add_test(NAME core_holdroom_hook COMMAND test_core_holdroom_hook)

    # Hot expert matrix launches spread in the cold chain (BANZ_DSV41_CM_HOT_INTERLEAVE): flag and schedule.
    add_executable(test_dsv41_cm_hot_interleave tests/test_dsv41_cm_hot_interleave.cpp)
    target_include_directories(test_dsv41_cm_hot_interleave PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/engine/include)
    target_compile_options(test_dsv41_cm_hot_interleave PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    foreach(cm_hi IN ITEMS "unset|0|" "on|1|1" "zero|0|0" "two|0|2")
        string(REPLACE "|" ";" cm_fields "${cm_hi}")
        list(GET cm_fields 0 cm_name)
        list(GET cm_fields 1 cm_expect)
        list(GET cm_fields 2 cm_value)
        add_test(NAME dsv41_cm_hot_interleave_${cm_name} COMMAND test_dsv41_cm_hot_interleave ${cm_expect})
        set_tests_properties(dsv41_cm_hot_interleave_${cm_name} PROPERTIES ENVIRONMENT
            "BANZ_DSV41_CM_HOT_INTERLEAVE=${cm_value}")
    endforeach()

    # Hot (HBM) and cold (SRAM) expert matrix templates must be equal, so hot and cold give the same bytes.
    add_executable(test_dsv41_hot_cold_mme tests/test_dsv41_hot_cold_mme.cpp)
    target_include_directories(test_dsv41_hot_cold_mme PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tools)
    target_link_libraries(test_dsv41_hot_cold_mme PRIVATE banz_f1)
    target_compile_options(test_dsv41_hot_cold_mme PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME dsv41_hot_cold_mme COMMAND test_dsv41_hot_cold_mme)

    # Core expert unpack interface: the registered model form gives the same launches as the FP8 unpack builders.
    add_executable(test_core_experts_unpack tests/test_core_experts_unpack.cpp)
    target_include_directories(test_core_experts_unpack PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tools)
    target_link_libraries(test_core_experts_unpack PRIVATE banz_f1)
    target_compile_options(test_core_experts_unpack PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME core_experts_unpack COMMAND test_core_experts_unpack)
    # Core route observer: no-op when none is registered, every argument passed, the model registers its route count.
    add_executable(test_core_experts_route_observer tests/test_core_experts_route_observer.cpp)
    target_include_directories(test_core_experts_route_observer PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tools)
    target_link_libraries(test_core_experts_route_observer PRIVATE banz_f1)
    target_compile_options(test_core_experts_route_observer PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME core_experts_route_observer COMMAND test_core_experts_route_observer)
    # Core expert kernel names: the model registers the kernel and op names the expert loop looks up.
    add_executable(test_core_experts_kernel_names tests/test_core_experts_kernel_names.cpp)
    target_include_directories(test_core_experts_kernel_names PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tools)
    target_link_libraries(test_core_experts_kernel_names PRIVATE banz_f1)
    target_compile_options(test_core_experts_kernel_names PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME core_experts_kernel_names COMMAND test_core_experts_kernel_names)

    # CompactMoE fused mid body flag: parse, ELF names, live kernel kept when off or not loaded, one run per value.
    add_executable(test_dsv41_cm_mid_ahead
        tests/test_dsv41_cm_mid_ahead.cpp
    )
    target_include_directories(test_dsv41_cm_mid_ahead PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tools)
    target_link_libraries(test_dsv41_cm_mid_ahead PRIVATE banz_f1)
    target_compile_options(test_dsv41_cm_mid_ahead PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    foreach(cm_mid IN ITEMS "unset|0|" "ahead|1|1" "inline|2|2" "zero|0|0" "bad|0|7")
        string(REPLACE "|" ";" cm_fields "${cm_mid}")
        list(GET cm_fields 0 cm_name)
        list(GET cm_fields 1 cm_expect)
        list(GET cm_fields 2 cm_value)
        add_test(NAME dsv41_cm_mid_ahead_${cm_name} COMMAND test_dsv41_cm_mid_ahead ${cm_expect})
        set_tests_properties(dsv41_cm_mid_ahead_${cm_name} PROPERTIES ENVIRONMENT
            "BANZ_DSV41_CM_MID_AHEAD=${cm_value}")
    endforeach()

    # One builder of banz_moe_mme_ops_bf16 launches: bit equal to the hand written builders it replaced.
    add_executable(test_moe_ops_params tests/test_moe_ops_params.cpp)
    target_include_directories(test_moe_ops_params PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tools)
    target_link_libraries(test_moe_ops_params PRIVATE banz_f1)
    target_compile_options(test_moe_ops_params PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME test_moe_ops_params COMMAND test_moe_ops_params)

    # One builder of expert matrix job templates: bit equal to the three compile paths it replaced.
    add_executable(test_expert_mme tests/test_expert_mme.cpp)
    target_include_directories(test_expert_mme PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tools)
    target_link_libraries(test_expert_mme PRIVATE banz_f1)
    target_compile_options(test_expert_mme PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME test_expert_mme COMMAND test_expert_mme)

    # CompactMoE SLUT_LU switch: refusals, launch and kernel set checks, one K order through a whole expert.
    add_executable(test_dsv41_cm_slut_lu
        tests/test_dsv41_cm_slut_lu.cpp
    )
    target_include_directories(test_dsv41_cm_slut_lu PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tools)
    target_link_libraries(test_dsv41_cm_slut_lu PRIVATE banz_f1)
    target_compile_options(test_dsv41_cm_slut_lu PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    foreach(cm_lu IN ITEMS "unset|0|" "on|1|1" "zero|0|0")
        string(REPLACE "|" ";" lu_fields "${cm_lu}")
        list(GET lu_fields 0 lu_name)
        list(GET lu_fields 1 lu_expect)
        list(GET lu_fields 2 lu_value)
        add_test(NAME dsv41_cm_slut_lu_${lu_name} COMMAND test_dsv41_cm_slut_lu ${lu_expect})
        set_tests_properties(dsv41_cm_slut_lu_${lu_name} PROPERTIES ENVIRONMENT
            "BANZ_DSV41_CM_SLUT_LU=${lu_value}")
    endforeach()

    # Three-stage CompactMoE kickoff flag: head rule, today's two stages kept, one run per flag value.
    add_executable(test_dsv41_cm_kickoff_3stage
        tests/test_dsv41_cm_kickoff_3stage.cpp
    )
    target_include_directories(test_dsv41_cm_kickoff_3stage PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tools)
    target_link_libraries(test_dsv41_cm_kickoff_3stage PRIVATE banz_f1)
    target_compile_options(test_dsv41_cm_kickoff_3stage PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    foreach(cm_k3 IN ITEMS "unset|0|" "on|1|1" "zero|0|0" "two|0|2")
        string(REPLACE "|" ";" cm_fields "${cm_k3}")
        list(GET cm_fields 0 cm_name)
        list(GET cm_fields 1 cm_expect)
        list(GET cm_fields 2 cm_value)
        add_test(NAME dsv41_cm_kickoff_3stage_${cm_name} COMMAND test_dsv41_cm_kickoff_3stage ${cm_expect})
        set_tests_properties(dsv41_cm_kickoff_3stage_${cm_name} PROPERTIES ENVIRONMENT
            "BANZ_DSV41_CM_KICKOFF_3STAGE=${cm_value}")
    endforeach()

    # CompactMoE turn overlap flag: half planner, today's halves kept when off, moved unpacks avoid running GEMMs.
    add_executable(test_dsv41_cm_turn_overlap
        tests/test_dsv41_cm_turn_overlap.cpp
    )
    target_include_directories(test_dsv41_cm_turn_overlap PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tools)
    target_link_libraries(test_dsv41_cm_turn_overlap PRIVATE banz_f1)
    target_compile_options(test_dsv41_cm_turn_overlap PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    foreach(cm_turn IN ITEMS "unset|0|" "both|3|3" "down|1|1" "stage|2|2" "zero|0|0")
        string(REPLACE "|" ";" cm_fields "${cm_turn}")
        list(GET cm_fields 0 cm_name)
        list(GET cm_fields 1 cm_expect)
        list(GET cm_fields 2 cm_value)
        add_test(NAME dsv41_cm_turn_overlap_${cm_name} COMMAND test_dsv41_cm_turn_overlap ${cm_expect})
        set_tests_properties(dsv41_cm_turn_overlap_${cm_name} PROPERTIES ENVIRONMENT
            "BANZ_DSV41_CM_TURN_OVERLAP=${cm_value}")
    endforeach()

    # MME indexer chains built ahead flag: exact-key take, once only, next layer pick, release waits and frees.
    add_executable(test_dsv41_idx_paths tests/test_dsv41_idx_paths.cpp)
    target_include_directories(test_dsv41_idx_paths PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tools ${CMAKE_CURRENT_SOURCE_DIR}/engine/include)
    target_compile_options(test_dsv41_idx_paths PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    target_compile_definitions(test_dsv41_idx_paths PRIVATE BANZ_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
    add_test(NAME dsv41_idx_paths COMMAND test_dsv41_idx_paths)
    add_executable(test_dsv41_idx_runs tests/test_dsv41_idx_runs.cpp)
    target_include_directories(test_dsv41_idx_runs PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tools ${CMAKE_CURRENT_SOURCE_DIR}/engine/include)
    target_compile_options(test_dsv41_idx_runs PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    target_compile_definitions(test_dsv41_idx_runs PRIVATE BANZ_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
    add_test(NAME dsv41_idx_runs COMMAND test_dsv41_idx_runs)
    # BANZ_DSV41_IDX_RUNS: moved windows and slow ranges, chains inside their rows, picks equal on the references
    add_executable(test_dsv41_idx_windows tests/test_dsv41_idx_windows.cpp)
    target_include_directories(test_dsv41_idx_windows PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tools)
    target_link_libraries(test_dsv41_idx_windows PRIVATE banz_f1)
    target_compile_options(test_dsv41_idx_windows PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    target_compile_definitions(test_dsv41_idx_windows PRIVATE BANZ_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
    add_test(NAME dsv41_idx_windows COMMAND test_dsv41_idx_windows)
    # BANZ_CORE_KEY_TILE: wide key tiles of the prompt key score, every row and key once, no race in the chain's waits
    add_executable(test_key_tile tests/test_key_tile.cpp)
    target_include_directories(test_key_tile PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tools)
    target_link_libraries(test_key_tile PRIVATE banz_f1)
    target_compile_options(test_key_tile PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME key_tile COMMAND test_key_tile)
    add_executable(test_dsv41_idx_prebuild
        tests/test_dsv41_idx_prebuild.cpp
    )
    target_include_directories(test_dsv41_idx_prebuild PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tools)
    target_compile_options(test_dsv41_idx_prebuild PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    foreach(idx_pre IN ITEMS "unset|0|" "on|1|1" "zero|0|0" "two|0|2")
        string(REPLACE "|" ";" idx_fields "${idx_pre}")
        list(GET idx_fields 0 idx_name)
        list(GET idx_fields 1 idx_expect)
        list(GET idx_fields 2 idx_value)
        add_test(NAME dsv41_idx_prebuild_${idx_name} COMMAND test_dsv41_idx_prebuild ${idx_expect})
        set_tests_properties(dsv41_idx_prebuild_${idx_name} PROPERTIES ENVIRONMENT
            "BANZ_DSV41_IDX_PREBUILD=${idx_value}")
    endforeach()

    add_executable(test_dsv41_fp8_mme_attn
        tests/test_dsv41_fp8_mme_attn.cpp
    )
    target_include_directories(test_dsv41_fp8_mme_attn PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tools)
    target_link_libraries(test_dsv41_fp8_mme_attn PRIVATE banz_f1)
    target_compile_definitions(test_dsv41_fp8_mme_attn PRIVATE BANZ_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
    target_compile_options(test_dsv41_fp8_mme_attn PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME dsv41_fp8_mme_attn COMMAND test_dsv41_fp8_mme_attn)

    add_executable(test_dsv41_roce_ksob_ring128
        tests/test_dsv41_roce_ksob_ring128.cpp
    )
    target_include_directories(test_dsv41_roce_ksob_ring128 PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tools)
    target_link_libraries(test_dsv41_roce_ksob_ring128 PRIVATE banz_f1 pthread)
    target_compile_options(test_dsv41_roce_ksob_ring128 PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME dsv41_roce_ksob_ring128 COMMAND test_dsv41_roce_ksob_ring128)

    add_executable(test_dsv41_ksob_early_send
        tests/test_dsv41_ksob_early_send.cpp
    )
    target_include_directories(test_dsv41_ksob_early_send PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tools)
    target_link_libraries(test_dsv41_ksob_early_send PRIVATE banz_f1)
    target_compile_options(test_dsv41_ksob_early_send PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME dsv41_ksob_early_send COMMAND test_dsv41_ksob_early_send)
    # Chain recorder (BANZ_CHAIN_RECORD_DIR) and the offline hazard check of recorded chains.
    add_executable(test_chain_record engine/tests/test_chain_record.cpp)
    target_include_directories(test_chain_record PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/engine/include)
    target_compile_options(test_chain_record PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    target_compile_definitions(test_chain_record PRIVATE BANZ_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
    target_link_libraries(test_chain_record PRIVATE banz_f1)
    add_test(NAME chain_record COMMAND test_chain_record)
    add_test(NAME chain_hazard_check COMMAND ${Python3_EXECUTABLE} -I
             ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_chain_hazard_check.py ${CMAKE_CURRENT_BINARY_DIR}/chain_hazard_tmp)
    # Every BANZ_ switch the code reads has a lever register entry (levers/register.json): a new switch without one, a
    # removed switch still registered, or a stale levers/SPEED_LEVERS.md fails here, before the round, not after it.
    add_test(NAME ab_read COMMAND ${Python3_EXECUTABLE} -I ${CMAKE_CURRENT_SOURCE_DIR}/tools/test_ab_read.py)
    add_test(NAME lever_register_check COMMAND ${Python3_EXECUTABLE} -I ${CMAKE_CURRENT_SOURCE_DIR}/tools/lever_register.py
             check --root ${CMAKE_CURRENT_SOURCE_DIR})
    # Boot prewarm list: every bucket up to the largest batch bucket, refusals printed.
    add_executable(test_dsv41_prewarm tests/test_dsv41_prewarm.cpp)
    target_include_directories(test_dsv41_prewarm PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tools
                                                              ${CMAKE_CURRENT_SOURCE_DIR}/engine/include)
    target_compile_options(test_dsv41_prewarm PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    target_compile_definitions(test_dsv41_prewarm PRIVATE BANZ_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
    add_test(NAME dsv41_prewarm COMMAND test_dsv41_prewarm ${CMAKE_CURRENT_BINARY_DIR}/prewarm_marks)
    add_executable(test_compact_gu_rows tests/test_compact_gu_rows.cpp)
    target_include_directories(test_compact_gu_rows PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/engine/include
                               ${CMAKE_CURRENT_SOURCE_DIR}/tools)
    target_compile_options(test_compact_gu_rows PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    target_link_libraries(test_compact_gu_rows PRIVATE banz_f1)
    add_test(NAME compact_gu_rows COMMAND ${Python3_EXECUTABLE} -I ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_compact_gu_rows.py
             $<TARGET_FILE:test_compact_gu_rows> ${CMAKE_CURRENT_BINARY_DIR}/compact_gu_tmp)
    # Both models read BANZ_CORE_SUFFIX_INDEX: every tools suffix config sets child_index from the switch (gap40).
    add_test(NAME suffix_index_models COMMAND ${Python3_EXECUTABLE} -I ${CMAKE_CURRENT_SOURCE_DIR}/tests/test_suffix_index_models.py)
    # The core steer tool (direction, settings, strength pick) on made up activations; scratch in the build folder.
    add_test(NAME steer_tune COMMAND ${Python3_EXECUTABLE} -I ${CMAKE_CURRENT_SOURCE_DIR}/tools/steer/test_steer_tune.py)
    set_tests_properties(steer_tune PROPERTIES ENVIRONMENT "TMPDIR=${CMAKE_CURRENT_BINARY_DIR}")
    # Every cmake/<part>.cmake is included below, so its library and tests are in the normal build.
    add_test(NAME cmake_parts_included COMMAND ${CMAKE_COMMAND} -DSRC=${CMAKE_CURRENT_SOURCE_DIR} -P ${CMAKE_CURRENT_SOURCE_DIR}/cmake/check_parts_included.cmake)

    # Core card layout of the parts registry (WP-S): the six required layouts and the refusals (WP3 c86fd60).
    add_executable(test_core_card_layout engine/tests/test_core_card_layout.cpp)
    target_link_libraries(test_core_card_layout PRIVATE banz_f1)
    target_compile_options(test_core_card_layout PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME core_card_layout COMMAND test_core_card_layout)

    # Core Gaudi 2 eFuse TPC mapping (Mod 6 spare TPC24 skew) and 16K vs 80K VLM occupancy selector.
    add_executable(test_core_efuse_tpc_map engine/tests/test_core_efuse_tpc_map.cpp)
    target_include_directories(test_core_efuse_tpc_map PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/engine/include)
    target_compile_options(test_core_efuse_tpc_map PRIVATE -std=c++20 -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME core_efuse_tpc_map COMMAND test_core_efuse_tpc_map)

    add_executable(test_core_spec_tree_oncard engine/tests/test_core_spec_tree_oncard.cpp)
    target_link_libraries(test_core_spec_tree_oncard PRIVATE banz_f1)
    target_include_directories(test_core_spec_tree_oncard PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/engine/include)
    target_compile_options(test_core_spec_tree_oncard PRIVATE -std=c++20 -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME core_spec_tree_oncard COMMAND test_core_spec_tree_oncard)

    add_executable(test_core_w21_spec_prefill engine/tests/test_core_w21_spec_prefill.cpp)
    target_link_libraries(test_core_w21_spec_prefill PRIVATE banz_f1)
    target_include_directories(test_core_w21_spec_prefill PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/engine/include)
    target_compile_options(test_core_w21_spec_prefill PRIVATE -std=c++20 -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME core_w21_spec_prefill COMMAND test_core_w21_spec_prefill)

    add_executable(test_core_qkv_spectree_live engine/tests/test_core_qkv_spectree_live.cpp)
    target_link_libraries(test_core_qkv_spectree_live PRIVATE banz_f1)
    target_include_directories(test_core_qkv_spectree_live PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/engine/include)
    target_compile_options(test_core_qkv_spectree_live PRIVATE -std=c++20 -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME core_qkv_spectree_live COMMAND test_core_qkv_spectree_live)

    add_executable(test_core_chain_autofuse engine/tests/test_core_chain_autofuse.cpp)
    target_link_libraries(test_core_chain_autofuse PRIVATE banz_f1)
    target_include_directories(test_core_chain_autofuse PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/engine/include)
    target_compile_options(test_core_chain_autofuse PRIVATE -std=c++20 -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME core_chain_autofuse COMMAND test_core_chain_autofuse)

    add_executable(test_core_dual_microbatch engine/tests/test_core_dual_microbatch.cpp)
    target_include_directories(test_core_dual_microbatch PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/engine/include)
    target_compile_options(test_core_dual_microbatch PRIVATE -std=c++20 -Wall -Wextra -Wpedantic -Werror -O2)

    add_executable(test_core_dual_microbatch_encoder engine/tests/test_core_dual_microbatch_encoder.cpp)
    target_include_directories(test_core_dual_microbatch_encoder PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/engine/include)
    target_compile_options(test_core_dual_microbatch_encoder PRIVATE -std=c++20 -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME core_dual_microbatch_encoder COMMAND test_core_dual_microbatch_encoder)

    set(_dual_mb_wire_inc "${CMAKE_CURRENT_BINARY_DIR}/generated/dual_mb_wire_core.inc")
    add_custom_command(
        OUTPUT "${_dual_mb_wire_inc}"
        COMMAND ${CMAKE_COMMAND} -E make_directory "${CMAKE_CURRENT_BINARY_DIR}/generated"
        COMMAND ${CMAKE_COMMAND} -DSRC=${CMAKE_CURRENT_SOURCE_DIR}/tools/banz_dsv41_session.hpp
                -DDST=${_dual_mb_wire_inc}
                -P ${CMAKE_CURRENT_SOURCE_DIR}/cmake/extract_dual_mb_wire_core.cmake
        DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/tools/banz_dsv41_session.hpp
                ${CMAKE_CURRENT_SOURCE_DIR}/cmake/extract_dual_mb_wire_core.cmake
        VERBATIM
    )
    add_custom_target(gen_dual_mb_wire_core DEPENDS "${_dual_mb_wire_inc}")
    add_executable(test_dual_mb_runner_wire tools/test_dual_mb_runner_wire.cpp)
    add_dependencies(test_dual_mb_runner_wire gen_dual_mb_wire_core)
    target_include_directories(test_dual_mb_runner_wire PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/engine/include
        ${CMAKE_CURRENT_BINARY_DIR}/generated)
    target_compile_options(test_dual_mb_runner_wire PRIVATE -std=c++20 -Wall -Wextra -Wpedantic -Werror -Wno-missing-field-initializers -O2)
    target_link_libraries(test_dual_mb_runner_wire PRIVATE pthread)
    add_test(NAME dual_mb_runner_wire COMMAND test_dual_mb_runner_wire)

    add_executable(test_dual_mb_live_binding tests/test_dual_mb_live_binding.cpp)
    target_link_libraries(test_dual_mb_live_binding PRIVATE banz_f1)
    target_compile_options(test_dual_mb_live_binding PRIVATE -std=c++20 -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME test_dual_mb_live_binding COMMAND test_dual_mb_live_binding)

    add_executable(test_core_multistep_chain engine/tests/test_core_multistep_chain.cpp)
    target_include_directories(test_core_multistep_chain PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/engine/include)
    target_compile_options(test_core_multistep_chain PRIVATE -std=c++20 -Wall -Wextra -Wpedantic -Werror -O2 -UNDEBUG)
    add_test(NAME core_multistep_chain COMMAND test_core_multistep_chain)
    set_tests_properties(core_multistep_chain PROPERTIES ENVIRONMENT "BANZ_CORE_MULTISTEP_CHAIN=8")
endif()

# Core parts (coordinator 12-23, keeper round 5): each part file adds its own library and tests; every switch stays
# off by default, so the parts are built and tested but sit on no serving path.
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/wp3.cmake)
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/wp3_engine.cmake)
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/wp3_sched.cmake)
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/core_sched.cmake)
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/core_kv_page_pool.cmake)
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/core_kv_slot_list.cmake)
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/shape_planner.cmake)
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/collectives.cmake)
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/dense_split.cmake)
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/core_decoder.cmake)
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/block_drafter.cmake)
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/tp8_exchange.cmake)
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/swap_exchange.cmake)
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/wp_s.cmake)
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/core_attn_gather.cmake)
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/core_attn_softmax4.cmake)
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/ds52_l02.cmake)
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/core_merge_r4.cmake)
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/core_plan_keep.cmake)
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/core_chain_pool.cmake)
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/core_kept_lookup.cmake)
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/core_state.cmake)
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/core_chain_join.cmake)
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/core_weight_windows.cmake)
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/qwen4_selftest.cmake)
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/stream_mix_sim.cmake)
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/sim_kernel_checks.cmake)
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/core_chain_home.cmake)
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/core_refusal_log.cmake)
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/core_scratch_region.cmake)
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/core_idx_wide.cmake)
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/qwen4_prompt_scratch.cmake)
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/core_slot_plan.cmake)
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/core_shared_in_route.cmake)
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/core_neighbour_plans.cmake)
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/core_gated_ffn.cmake)
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/core_rope_quant.cmake)
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/core_job_program.cmake)
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/core_stage1_shape.cmake)
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/core_stage_image.cmake)
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/ds52_l04.cmake)
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/core_holder_plan.cmake)
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/core_join6_plan.cmake)
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/core_holder_route.cmake)
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/core_last_words.cmake)
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/core_cg_watch.cmake)
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/core_nic_watch.cmake)
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/core_chain.cmake)
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/core_staged_copy.cmake)
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/qwen4_pack_kind.cmake)
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/core_host_sum.cmake)
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/core_session.cmake)
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/core_walk_width.cmake)
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/core_file_reads.cmake)
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/core_dense_window.cmake)
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/core_commit_behind.cmake)
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/core_full_walk.cmake)
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/core_host_pages.cmake)
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/core_cards_first.cmake)
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/core_step_fusions.cmake)
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/core_setup_watch.cmake)
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/dsv41_host_tables.cmake)
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/core_idx_score_mme.cmake)
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/core_idx_score_mme_jobs.cmake)
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/core_idx_score_mme_check.cmake)
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/core_idx_exec.cmake)
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/core_idx_score_mme_stable.cmake)
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/dsv41_dd_idx_mme.cmake)
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/core_idx_score_mme_readback.cmake)
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/core_tight_host_pipe.cmake)
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/ds52_l01.cmake)
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/ds52_l03.cmake)
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/ds52_l05.cmake)
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/ds52_l06.cmake)
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/ds52_l07.cmake)
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/ds52_l08.cmake)
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/ds52_l11.cmake)
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/ds52_l12.cmake)
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/ds52_l13.cmake)
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/ds52_l15.cmake)
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/ds52_l14.cmake)
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/ds52_l16.cmake)
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/ds52_l17.cmake)
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/ds53_l18a.cmake)
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/ds53_l18b.cmake)
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/ds53_l19.cmake)
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/ds53_l21.cmake)
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/ds53_l20.cmake)

# Guard against orphaned C++20 engine sources (Hardening P1-30): every engine/src/*.cpp and addons/<model>/src/*.cpp is a source of some target
# of this build (banz_f1, banz_hbm_stream_scheduler or a part's library), compared as absolute paths.
file(GLOB _BANZ_ENGINE_SRCS CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/engine/src/*.cpp"
     "${CMAKE_CURRENT_SOURCE_DIR}/addons/*/src/*.cpp")
get_property(_BANZ_TARGETS DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}" PROPERTY BUILDSYSTEM_TARGETS)
set(_BANZ_LISTED_SRCS "")
foreach(_tgt IN LISTS _BANZ_TARGETS)
    get_target_property(_tgt_srcs ${_tgt} SOURCES)
    foreach(_s IN LISTS _tgt_srcs)
        get_filename_component(_abs "${_s}" ABSOLUTE BASE_DIR "${CMAKE_CURRENT_SOURCE_DIR}")
        list(APPEND _BANZ_LISTED_SRCS "${_abs}")
    endforeach()
endforeach()
foreach(_src IN LISTS _BANZ_ENGINE_SRCS)
    get_filename_component(_abs "${_src}" ABSOLUTE)
    if(NOT _abs IN_LIST _BANZ_LISTED_SRCS)
        file(RELATIVE_PATH _rel "${CMAKE_CURRENT_SOURCE_DIR}" "${_abs}")
        message(FATAL_ERROR "Orphaned engine source not listed in CMakeLists.txt or a cmake/ part: ${_rel}")
    endif()
endforeach()
