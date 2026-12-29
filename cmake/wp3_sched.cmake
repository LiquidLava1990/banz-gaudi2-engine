# BANZ_CORE_SCHED in the DeepSeek runner's start (WP3 entry owner; the switch is engine/include/banz/core/serve/sched_switch.hpp of
# the scheduler seat). Both start paths read the mode first: the old runner (banz_dsv41_runner) and banz_engine (its
# module banz_backend_dsv41); the Qwen4 module links it too (its runner holds the switch). Included from CMakeLists.txt after cmake/wp3_engine.cmake, which defines the module.
foreach(ds_target IN ITEMS banz_dsv41_runner banz_backend_dsv41 banz_backend_qwen4)
    if(TARGET ${ds_target})
        target_link_libraries(${ds_target} PRIVATE banz_core_sched)
    endif()
endforeach()

# The Qwen4 TP runner, built for releases by tools/banz_forge.py, is a target here too so its start is built and
# tested (the BANZ_CORE_SCHED refusal); the Qwen4 release line of cmake/wp3_engine.cmake.
if(NOT TARGET banz_qwen4_tp_runner)
    add_executable(banz_qwen4_tp_runner tools/banz_qwen4_tp_runner.cpp)
    target_compile_definitions(banz_qwen4_tp_runner PRIVATE BANZ_GDN_BATCH_RANGE=1)
    target_include_directories(banz_qwen4_tp_runner PRIVATE engine/include tools)
    target_compile_options(banz_qwen4_tp_runner PRIVATE ${BANZ_QWEN4_RELEASE_OPTIONS})
    target_link_libraries(banz_qwen4_tp_runner PRIVATE banz_f1 pthread dl rt)
endif()

if(BANZ_BUILD_TESTS AND TARGET banz_dsv41_runner AND TARGET banz_engine)
    # BANZ_ENGINE_FIRMWARE=stock: these test the start, not our firmware folder (core_engine_front checks that on a
    # scratch copy), so they pass on a host without /data/models.
    # Through the real start, no card: a misspelt mode stops the start with the reason before anything loads, on
    # both start paths; the dry run names the mode the serve loop will run.
    set(ds_base_args --tp 4 --modules 0,1,2,3 --pack-dir /nonexistent --model-spec models/deepseek_v4_1_flash_1214.json
        --tpc-dir /nonexistent --kv-tokens 65536 --serve-stdio)
    set(ds_start_args ${ds_base_args} --max-seqs 8)
    set(ds_refusal "BANZ_CORE_SCHED=shadw: use off, shadow or on")
    add_test(NAME dsv41_core_sched_start_refused_runner COMMAND banz_dsv41_runner ${ds_start_args}
             WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
    add_test(NAME dsv41_core_sched_start_refused_engine COMMAND banz_engine ${ds_start_args}
             WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
    add_test(NAME dsv41_core_sched_dry_shadow_engine COMMAND banz_engine --dry-run ${ds_start_args}
             WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
    set_tests_properties(dsv41_core_sched_start_refused_runner dsv41_core_sched_start_refused_engine PROPERTIES
                         ENVIRONMENT "BANZ_CORE_SCHED=shadw;BANZ_ENGINE_FIRMWARE=stock"
                         PASS_REGULAR_EXPRESSION "${ds_refusal}"
                         FAIL_REGULAR_EXPRESSION "pack|/nonexistent")
    set_tests_properties(dsv41_core_sched_dry_shadow_engine PROPERTIES
                         ENVIRONMENT "BANZ_CORE_SCHED=shadow;BANZ_ENGINE_FIRMWARE=stock" PASS_REGULAR_EXPRESSION "\\[DRYRUN\\] core_sched shadow")

    # Where the core cannot take part, on or shadow stops the start (read_start_mode's no_core reason): DeepSeek with
    # one slot (protocol v1) on both start paths. The refusal comes before any file is read.
    foreach(v1_path IN ITEMS banz_dsv41_runner banz_engine)
        add_test(NAME core_sched_no_core_dsv41_v1_${v1_path} COMMAND ${v1_path} --dry-run ${ds_base_args} --max-seqs 1
                 WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
        set_tests_properties(core_sched_no_core_dsv41_v1_${v1_path} PROPERTIES
                             ENVIRONMENT "BANZ_CORE_SCHED=on;BANZ_ENGINE_FIRMWARE=stock"
                             PASS_REGULAR_EXPRESSION "cannot take part here: one slot runs protocol v1"
                             FAIL_REGULAR_EXPRESSION "\\[DRYRUN\\] core_sched")
    endforeach()
    # The Qwen4 runners have only the core loop: shadow and on stop their start (nothing loads before the check).
    if(TARGET banz_qwen4_runner)
        foreach(mode IN ITEMS on shadow)
            add_test(NAME core_sched_no_core_qwen4_${mode} COMMAND banz_qwen4_runner --serve-stdio --pack /nonexistent
                     WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
            set_tests_properties(core_sched_no_core_qwen4_${mode} PROPERTIES ENVIRONMENT "BANZ_CORE_SCHED=${mode}"
                                 PASS_REGULAR_EXPRESSION
                                 "BANZ_CORE_SCHED=${mode} but the core scheduler cannot take part here: this runner has"
                                 FAIL_REGULAR_EXPRESSION "nonexistent")
        endforeach()
        if(TARGET test_core_stdin_end)
            add_test(NAME core_stdin_end_qwen4 COMMAND test_core_stdin_end $<TARGET_FILE:banz_qwen4_runner> --serve-stdio --dry-run)
            set_tests_properties(core_stdin_end_qwen4 PROPERTIES TIMEOUT 120)
        endif()
        # A dry start reads the core serve loop's switches with the parsers a card start uses: a refused value is
        # said at once (no ready frame), else the loop serves its written reply.
        foreach(dry_case IN ITEMS refused taken bad_loop)
            add_test(NAME core_serve_qwen4_dry_${dry_case}
                     COMMAND /bin/sh -c "\"$<TARGET_FILE:banz_qwen4_runner>\" --serve-stdio --dry-run < /dev/null"
                     WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
        endforeach()
        set_tests_properties(core_serve_qwen4_dry_refused PROPERTIES
                             ENVIRONMENT "BANZ_CORE_SERVE_LOOP=1;BANZ_CORE_RW_ORDER=mixed;BANZ_CORE_RW_ORDER_K=1"
                             PASS_REGULAR_EXPRESSION "\\[CORE_SERVE_LOOP\\] refused: BANZ_CORE_RW_ORDER_K=1 needs BANZ_CORE_RW_ORDER=on"
                             FAIL_REGULAR_EXPRESSION "\"event\":\"ready\"")
        set_tests_properties(core_serve_qwen4_dry_taken PROPERTIES ENVIRONMENT "BANZ_CORE_SERVE_LOOP=1"
                             PASS_REGULAR_EXPRESSION "\\[CORE_SERVE_LOOP\\] on: seats"
                             FAIL_REGULAR_EXPRESSION "refused")
        set_tests_properties(core_serve_qwen4_dry_bad_loop PROPERTIES ENVIRONMENT "BANZ_CORE_SERVE_LOOP=yes"
                             PASS_REGULAR_EXPRESSION "BANZ_CORE_SERVE_LOOP=yes: this runner has only the core loop"
                             FAIL_REGULAR_EXPRESSION "\"event\":\"ready\"")
    endif()

    # The Qwen4 TP runner has no core switch: shadow and on stop its start (no arguments reach the check, nothing
    # loads before it).
    foreach(tp_mode IN ITEMS on shadow)
        add_test(NAME core_sched_no_core_qwen4_tp_${tp_mode} COMMAND banz_qwen4_tp_runner
                 WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
        set_tests_properties(core_sched_no_core_qwen4_tp_${tp_mode} PROPERTIES ENVIRONMENT "BANZ_CORE_SCHED=${tp_mode}"
                             PASS_REGULAR_EXPRESSION
                             "BANZ_CORE_SCHED=${tp_mode} but the core scheduler cannot take part here: the TP runner")
    endforeach()

    # The TP runner has only the core serve loop: a start that asks for its own loop is refused before anything loads.
    add_test(NAME core_serve_qwen4_tp_own_loop_refused COMMAND banz_qwen4_tp_runner --tp 2 --serve-stdio --pack /nonexistent
             WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
    set_tests_properties(core_serve_qwen4_tp_own_loop_refused PROPERTIES ENVIRONMENT "BANZ_CORE_SERVE_LOOP=0"
                         PASS_REGULAR_EXPRESSION "BANZ_CORE_SERVE_LOOP=0: this runner has only the core loop"
                         FAIL_REGULAR_EXPRESSION "nonexistent")

    # The Qwen4 TP geometry splits 1, 2 or 4 ways (TpGeom::make). A dry start at any other card count refuses
    # like the real start does, instead of a ready frame for a count the real start aborts on; 1, 2, 4 stay ready.
    foreach(tp_bad IN ITEMS 3 8)
        add_test(NAME qwen4_tp_dry_refuses_tp${tp_bad} COMMAND banz_qwen4_tp_runner --tp ${tp_bad} --serve-stdio --dry-run
                 WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
        set_tests_properties(qwen4_tp_dry_refuses_tp${tp_bad} PROPERTIES
                             PASS_REGULAR_EXPRESSION "Unsupported --tp ${tp_bad} [(]must be 1, 2, or 4[)]"
                             FAIL_REGULAR_EXPRESSION "\"event\":\"ready\"")
    endforeach()
    foreach(tp_ok IN ITEMS 1 2 4)
        add_test(NAME qwen4_tp_dry_ready_tp${tp_ok} COMMAND banz_qwen4_tp_runner --tp ${tp_ok} --serve-stdio --dry-run
                 WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
        set_tests_properties(qwen4_tp_dry_ready_tp${tp_ok} PROPERTIES
                             PASS_REGULAR_EXPRESSION "\"tp\":${tp_ok},")
    endforeach()

    # The start's pieces: every mode value, the switch a mode makes, the loop settings, the plan count.
    add_executable(test_dsv41_core_start tools/test_dsv41_core_start.cpp)
    target_include_directories(test_dsv41_core_start PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tools)
    target_link_libraries(test_dsv41_core_start PRIVATE banz_f1 banz_core_sched banz_core_kv_pool)
    target_compile_options(test_dsv41_core_start PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME dsv41_core_start COMMAND test_dsv41_core_start)
endif()
