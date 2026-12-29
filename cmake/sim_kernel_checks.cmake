# The kernel simulator checks of the DeepSeek fast parts as CTests with the label "sim", so the landing run holds them:
# kernels/tests/cm_unpack_ccv (BANZ_DSV41_CM_UNPACK_CCV), kernels/tests/sink_lean_holes (BANZ_DSV41_SINK_LEAN) and
# kernels/tests/attn_softmax4 (BANZ_ATTN_SOFTMAX4), kernels/tests/attn_softmax_deal (whole launches with the rows dealt over
# the cores, BANZ_CORE_ATTN_DEAL), kernels/tests/attn_merge (the merge v16 through BANZ_TPC_VARIANTS) and
# kernels/tests/rope_tail (BANZ_ROPE_TAIL_SKIP_PREFIX), kernels/tests/idx_rows (BANZ_DSV41_IDX_REAL_ROWS) and
# kernels/tests/dd_mme_keys (BANZ_DSV41_DD_MME_ATTN reads the sink kernel's keys, BF16 and 4-bit pages), each
# kernels/tests/dyn_qman_early (the early fetch stages of the pack kernels' QMAN code, banz/core/dyn_qman_fetch.hpp),
# kernels/tests/act_quant and kernels/tests/hc_norm_grid (the block quant and the norm on the BF16 block grid, both read
# through BANZ_TPC_VARIANTS),
# kernels/tests/idx_pick (the indexer pick against idx_select plus idx_emit, BANZ_DECODE_IDX_PICK),
# kernels/tests/key_list_squeeze (the key list 64 slots a pass, BANZ_KEY_LIST_SQUEEZE, and the emit v2, BANZ_TPC_VARIANTS, against
# the first emit; the selection comes from the host, held against the select kernel by its kind select),
# kernels/tests/key_score_reduce (the key score reduce variant against the live index matrix reduce, BANZ_TPC_VARIANTS),
# kernels/tests/key_tile (one wide key tile of the prompt key score against today's launches in a row, BANZ_CORE_KEY_TILE),
# kernels/tests/kv_slot_list (the vector key list of the decode attention against the live scalar one, BANZ_KV_SLOT_LIST_VECTOR),
# kernels/tests/key_score_exact (the decode key score with slots on the lanes against the live lane tree, BANZ_TPC_VARIANTS),
# kernels/tests/rows_abreast (the router with four rows, the shared expert's act with two chunks and the expert combine
# with four chunks in flight against the live builds of their sources, BANZ_TPC_VARIANTS),
# kernels/tests/cand_union (the common candidate list union and per row compact against
# engine/include/banz/core/cand_union.hpp),
# kernels/tests/idx_score_mme (the score records on the real key gather and reduce against idx_score,
# BANZ_DECODE_IDX_MME and BANZ_DECODE_IDX_MME_WIDE),
# kernels/tests/join6_ccv (the join6 vector code read through BANZ_TPC_VARIANTS),
# kernels/tests/pack_counts (the pack builds that also write the stage counts against the ones that do not, rows held
# against engine/include/banz/core/stage_counts.hpp),
# kernels/tests/attn_heads8 (softmax and merge at 8 heads a card against the same kernel at 16, correctness only),
# kernels/tests/attn_merge_q4 (the core merge's four row build r4 against its row by row build at Qwen4 shapes, bytes and
# cycles; live_same: the live merge and Qwen4 prompt builds keep their machine code),
# kernels/tests/pair_walk (one position of the drafter walk over the whole vocabulary on one card, against the core host
# form engine/src/core/drafts/full_walk.cpp, BANZ_DRAFT_FULL_WALK; BF16 and FP8_143 tables; three planted faults),
# kernels/tests/fp4_pages (FP4 chat pages: fake quant, the card FP4 write and both gathers give back every bit; check: the
# start check of banz/core/attention/kv_page_check.hpp with a card start's own rows),
# kernels/tests/steer_project (the optional steer kernel against the core CPU form engine/include/banz/core/steer/steer_ref.hpp,
# BANZ_CORE_STEER; eight planted faults and a host plant),
# kernels/tests/steer_stage (steering inside the launch that ends a layer in direct decode, against scatter, steer kernel and
# stage run one after the other, and with every gate off against the plain stage; four planted faults and a host plant),
# kernels/tests/list_route (the list route kernel of the card written expert list, against
# its CPU reference and the host plan),
# kernels/tests/holder_pack (the few row pack with second expert copies, against the host's own choice of the card),
# kernels/tests/guest_unpack (its unpack of a copy behind the layer's own records, at the layout's real distances),
# kernels/tests/norm_forms (norms and gate of a dense gated model against a plain FP64 reference),
# kernels/tests/ring_attn (decode attention of grouped heads of 128 with FP8 K and V, window ring and full context,
# against a numpy reference by position; two planted faults; and the same over FP4 pages, which the KV write kernel of the
# row decoder fills first, held byte for byte; two planted faults),
# kernels/tests/grouped_mme (the same attention with scores and sums on the matrix engine: the plan's own launch list with
# banz_grouped_mme_tile_bf16 and the core softmax, against the same reference; two planted faults),
# kernels/tests/block_scale (the scale pass after an FP8 matrix product, bit for bit against the host; a planted fault),
# kernels/tests/row_quant_cut (SwiGLU and row FP8 cut over the cores and the plain row quant, byte for byte against the live kernel; two planted faults),
# kernels/tests/scaled_row_quant (the scales, SwiGLU and row FP8 behind a gate and up matrix in one launch, byte for byte
# against the three launches; a planted fault),
# kernels/tests/norm_fuse (the fused launches of a layer with norms before and after each block against the live chain),
# kernels/tests/plain_rows (the row kernels live launches that had no check: row codes and rescale, stream seams, the rows
# around attention, expert rows; streams, norms, delta rule, index picks and 4-bit attention of the second model; each
# against plain host formulas, one planted fault a kernel; f8_row, stage, attn and control round toward zero: they need a
# numerics library with that mode, else they are red),
# each with its control (a planted wrong build that must be found). They run when the simulator's numerics folder is given
# (BANZ_SIM_NUMERICS at configure, or NUMERICS in the environment at test time); else each prints "SIM_CHECK SKIPPED"
# and CTest lists it as skipped (exit 77). Included from CMakeLists.txt after stream_mix_sim.cmake.
#
# The slow checks run cut into shards (kernels/tests/sim_common.sh: shard i of n takes about 1/n of the case lines, packed by
# the seconds in kernels/tests/sim_costs.tsv), each shard its own CTest entry <check>_sim_<kind>_s<i>of<n> in its own folder,
# so ctest -j runs them side by side. One entry <check>_sim_<kind>_build compiles for all of them (a CTest fixture), and
# <check>_sim_<kind>_cover (no simulator, no label sim) lists every shard and fails when a case is missing or run twice. A shard
# runs JOBS cases at a time and counts PROCESSORS processors (JOBS, or JOBS times 2 where a case holds 0.5 GB: join6_ccv, so
# that 60 processors stay inside the 16 GiB of a box), so ctest -j N means N processors (kernels/tests/sim_ctest.sh starts
# it for every cpu of the box). Entries are <check>:<kind>:<shards>:<JOBS>:<PROCESSORS>:<ordering cost in seconds>: the
# shards of a check hold about the same cases' seconds, the cost only starts the longest checks first.
# A plain variable under a new name, never a cache entry: a changed plan reaches every build folder, also one seeded earlier.
set(BANZ_SIM_SHARD_PLAN idx_score_mme:wide:38:1:1:900 idx_score_mme:wide_control:6:1:1:900 join6_ccv:ccv:16:2:4:700
    join6_ccv:control:16:2:4:700 ep4_lu:lu:6:2:4:600 ep4_lu:control:6:2:4:600 idx_pick:all:16:2:2:500
    idx_score_mme:all:24:1:1:500 key_list_squeeze:equal:14:4:4:500
    key_score_reduce:v2:4:2:2:900 idx_rows:real:4:2:2:800 idx_rows:control:4:2:2:800
    dirty_state:join6_ccv.ccv:16:2:4:700 dirty_state:ep4_lu.lu:6:2:4:600)
set(BANZ_SIM_SHARD_DIR "${CMAKE_CURRENT_BINARY_DIR}/kernel_sim")
set(BANZ_SIM_TESTS "${CMAKE_CURRENT_SOURCE_DIR}/kernels/tests")
# Whole-check entries that take minutes start with the shards: <entry>:<ordering cost in seconds>.
set(BANZ_SIM_WHOLE_COST cand_union_sim_all:300 cand_union_sim_control:150 idx_score_mme_sim_control:150)

# One entry for a whole check: every case, JOBS 8 side by side (as before), counted as 8 processors.
function(banz_add_sim_check check kind)
    set(name "${check}_sim_${kind}")
    file(MAKE_DIRECTORY "${BANZ_SIM_SHARD_DIR}/${name}")
    add_test(NAME ${name} COMMAND bash "${BANZ_SIM_TESTS}/${check}/sim_check.sh" ${kind}
             WORKING_DIRECTORY "${BANZ_SIM_SHARD_DIR}/${name}")
    set_tests_properties(${name} PROPERTIES LABELS sim SKIP_RETURN_CODE 77 TIMEOUT 3600 PROCESSORS 8)
    foreach(entry IN LISTS BANZ_SIM_WHOLE_COST)
        if(entry MATCHES "^${name}:([0-9]+)$")
            set_tests_properties(${name} PROPERTIES COST ${CMAKE_MATCH_1})
        endif()
    endforeach()
    if(BANZ_SIM_NUMERICS)  # else NUMERICS from the environment at test time
        set_tests_properties(${name} PROPERTIES ENVIRONMENT "NUMERICS=${BANZ_SIM_NUMERICS};JOBS=8")
    endif()
endfunction()

# A check cut into <shards> entries beside its build entry and its cover entry.
function(banz_add_sim_shards check kind shards jobs processors cost)
    set(name "${check}_sim_${kind}")
    set(script "${BANZ_SIM_TESTS}/${check}/sim_check.sh")
    set(build_dir "${BANZ_SIM_SHARD_DIR}/${name}_build")
    file(MAKE_DIRECTORY "${build_dir}" "${BANZ_SIM_SHARD_DIR}/${name}_cover")
    add_test(NAME ${name}_build COMMAND bash "${script}" ${kind} build WORKING_DIRECTORY "${build_dir}")
    set_tests_properties(${name}_build PROPERTIES LABELS sim SKIP_RETURN_CODE 77 TIMEOUT 600 COST 100000 FIXTURES_SETUP ${name})
    add_test(NAME ${name}_cover COMMAND bash "${BANZ_SIM_TESTS}/sim_shards_cover.sh" ${check} ${kind} ${shards}
             WORKING_DIRECTORY "${BANZ_SIM_SHARD_DIR}/${name}_cover")
    set_tests_properties(${name}_cover PROPERTIES TIMEOUT 600)
    set(environment "JOBS=${jobs};SIM_BUILD_DIR=${build_dir}")
    if(BANZ_SIM_NUMERICS)  # else NUMERICS from the environment at test time
        list(APPEND environment "NUMERICS=${BANZ_SIM_NUMERICS}")
        set_tests_properties(${name}_build PROPERTIES ENVIRONMENT "NUMERICS=${BANZ_SIM_NUMERICS}")
    endif()
    foreach(shard RANGE 1 ${shards})
        set(shard_name "${name}_s${shard}of${shards}")
        file(MAKE_DIRECTORY "${BANZ_SIM_SHARD_DIR}/${shard_name}")
        add_test(NAME ${shard_name} COMMAND bash "${script}" ${kind} ${shard} ${shards}
                 WORKING_DIRECTORY "${BANZ_SIM_SHARD_DIR}/${shard_name}")
        set_tests_properties(${shard_name} PROPERTIES LABELS sim SKIP_RETURN_CODE 77 TIMEOUT 3600 COST ${cost}
                             PROCESSORS ${processors} FIXTURES_REQUIRED ${name} ENVIRONMENT "${environment}")
    endforeach()
endfunction()

set(BANZ_SIM_NUMERICS "$ENV{BANZ_SIM_NUMERICS}" CACHE PATH "folder with the TPC simulator numerics library")
if(NOT DEFINED BANZ_BUILD_TESTS OR BANZ_BUILD_TESTS)
    enable_testing()
    file(MAKE_DIRECTORY "${BANZ_SIM_SHARD_DIR}")
    # The planted faults of the shard cover check itself: a case missing, a case twice and an empty shard must each be refused.
    add_test(NAME sim_shards_cover_control COMMAND bash "${BANZ_SIM_TESTS}/sim_shards_cover.sh" control
             WORKING_DIRECTORY "${BANZ_SIM_SHARD_DIR}")
    foreach(check_kind cm_unpack_ccv:ccv cm_unpack_ccv:control sink_lean_holes:lean sink_lean_holes:control
                       sink_lean_holes:fp4 sink_lean_holes:fp4_control kv_gather_fp4:all kv_gather_fp4:control
                       attn_softmax4:quad attn_softmax4:control attn_softmax_deal:deal attn_softmax_deal:control
                       attn_softmax_deal:vmask attn_softmax_deal:vcontrol
                       attn_merge:v16 attn_merge:control attn_merge:r4
                       rope_tail:v2 rope_tail:control rope_tail:turn rope_tail:turn_control rope_tail:turn_stored act_quant:v2 act_quant:control
                       act_quant:factor_control act_quant:row_control hc_norm_grid:grid hc_norm_grid:control
                       hc_norm_grid:factor_control hc_norm_grid:tail_control hc_norm_split:v2 hc_norm_split:control
                       idx_rows:real idx_rows:control list_rows:rows list_rows:control
                       stop_tails:reset stop_tails:control dyn_qman_early:fixed dyn_qman_early:control
                       dd_mme_keys:bf16 dd_mme_keys:fp4 dd_mme_keys:lean_fp4 dd_mme_keys:control fp4_pages:all fp4_pages:control
                       fp4_pages:check fp4_pages:check_control
                       idx_pick:all key_list_squeeze:equal key_list_squeeze:select key_list_squeeze:control
                       key_score_reduce:v2 key_score_reduce:control
                       key_tile:wide key_tile:control kv_slot_list:equal kv_slot_list:control
                       key_score_exact:v2 key_score_exact:dirty key_score_exact:control
                       rows_abreast:route rows_abreast:route_control rows_abreast:act rows_abreast:act_control
                       rows_abreast:comb rows_abreast:comb_control
                       cand_union:all cand_union:control
                       idx_score_mme:all idx_score_mme:control
                       idx_score_mme:wide idx_score_mme:wide_control
                       join6_ccv:ccv join6_ccv:control ep4_lu:lu ep4_lu:control
                       pack_counts:plain pack_counts:kperm pack_counts:control
                       attn_heads8:check attn_heads8:control attn_merge_q4:r4 attn_merge_q4:control
                       attn_merge_q4:live_same
                       skv_dense:check skv_dense:control
                       norm_forms:forms norm_forms:control
                       norm_fuse:fused norm_fuse:control
                       list_route:exact list_route:control holder_pack:exact holder_pack:control guest_unpack:exact guest_unpack:control pair_walk:walk pair_walk:control
                       pair_walk:fp8 pair_walk:wide pair_walk:widecontrol pair_walk:widetiecontrol pair_walk:fp8control pair_walk:tiecontrol
                       pair_walk:fp8tiecontrol pair_walk:fp8subcontrol
                       ring_attn:f8 ring_attn:edge_control ring_attn:ring_control
                       ring_attn:fp4 ring_attn:fp4_edge_control ring_attn:fp4_scale_control
                       grouped_mme:f16 grouped_mme:edge_control grouped_mme:merge_control
                       grouped_mme:fp4 grouped_mme:fp4_edge_control
                       grouped_mme:share grouped_mme:share2 grouped_mme:share4 grouped_mme:share8 grouped_mme:share_control grouped_mme:wide
                       grouped_mme:lines_share grouped_mme:lines_share2 grouped_mme:lines_share4 grouped_mme:lines_share8 grouped_mme:lines_wide grouped_mme:lines_share_control grouped_mme:lines_merge_control
                       grouped_mme:piece grouped_mme:piece_edge_control grouped_mme:piece_join_control grouped_mme:lines_piece
                       block_scale:f32 block_scale:block_control
                       row_quant_cut:equal row_quant_cut:peak_control row_quant_cut:tail_control
                        scaled_row_quant:equal scaled_row_quant:scale_control
                       steer_project:exact steer_project:control steer_stage:exact steer_stage:control
                       plain_rows:f8_row plain_rows:stage plain_rows:attn plain_rows:expert
                       plain_rows:q4_rows plain_rows:q4_index plain_rows:control
                       # the checks of joined and long warm programs once more, registers and local memory not clean
                       dirty_state:leak dirty_state:leak_clean
                       dirty_state:attn_merge.v16 dirty_state:attn_softmax4.quad dirty_state:attn_softmax_deal.vmask
                       dirty_state:fp4_pages.all dirty_state:hc_norm_grid.grid dirty_state:hc_norm_split.v2
                       dirty_state:ep4_lu.lu dirty_state:join6_ccv.ccv dirty_state:cm_unpack_ccv.ccv
                       dirty_state:rope_tail.v2 dirty_state:act_quant.v2 dirty_state:sink_lean_holes.lean
                       dirty_state:key_score_reduce.v2 dirty_state:pair_walk.walk dirty_state:pair_walk.fp8
                       dirty_state:dd_mme_keys.bf16 dirty_state:dd_mme_keys.fp4 dirty_state:steer_stage.exact
                       dirty_state:attn_heads8.check dirty_state:attn_merge_q4.r4 dirty_state:key_tile.wide
                       dirty_state:kv_slot_list.equal dirty_state:key_list_squeeze.equal
                       dirty_state:grouped_mme.f16 dirty_state:grouped_mme.fp4
                       dirty_state:ring_attn.f8 dirty_state:ring_attn.fp4 dirty_state:norm_fuse.fused
                       dirty_state:plain_rows.f8_row dirty_state:plain_rows.stage dirty_state:plain_rows.attn
                       dirty_state:plain_rows.expert dirty_state:plain_rows.q4_rows dirty_state:plain_rows.q4_index)
        string(REPLACE ":" ";" parts "${check_kind}")
        list(GET parts 0 check)
        list(GET parts 1 kind)
        set(cut FALSE)
        foreach(entry IN LISTS BANZ_SIM_SHARD_PLAN)
            string(REPLACE ":" ";" cut_parts "${entry}")
            list(GET cut_parts 0 cut_check)
            list(GET cut_parts 1 cut_kind)
            if(cut_check STREQUAL check AND cut_kind STREQUAL kind)
                list(GET cut_parts 2 cut_shards)
                list(GET cut_parts 3 cut_jobs)
                list(GET cut_parts 4 cut_processors)
                list(GET cut_parts 5 cut_cost)
                set(cut TRUE)
            endif()
        endforeach()
        if(cut)
            banz_add_sim_shards(${check} ${kind} ${cut_shards} ${cut_jobs} ${cut_processors} ${cut_cost})
        else()
            banz_add_sim_check(${check} ${kind})
        endif()
    endforeach()
    # Without the library a check must skip loudly: exit 77 and the SKIPPED line, never a silent pass.
    add_test(NAME kernel_sim_skips_loudly COMMAND bash -c
             "out=$(NUMERICS=/nonexistent bash '${CMAKE_CURRENT_SOURCE_DIR}/kernels/tests/cm_unpack_ccv/sim_check.sh' \
ccv 2>&1); rc=$?; echo \"$out\"; [ \"$rc\" -eq 77 ] && grep -q '^SIM_CHECK SKIPPED: ' <<< \"$out\"")
    set_tests_properties(kernel_sim_skips_loudly PROPERTIES LABELS sim)
endif()
