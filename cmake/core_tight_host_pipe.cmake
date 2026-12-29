# BANZ_CORE_TIGHT_STEP_BUCKETS (core/tight_step_buckets.hpp) and BANZ_CORE_ASYNC_HOST_PIPE (core/async_host_pipe.hpp): the
# rules alone, then the session parts on the toy model and the row decoder on simulated cards. A switch is read once a
# process, so a test starts itself again with and without it and holds the two against each other.
if(BANZ_BUILD_TESTS)
    foreach(one tight_buckets async_host_pipe)
        add_executable(test_core_${one} engine/tests/test_core_${one}.cpp)
        target_include_directories(test_core_${one} PRIVATE tests engine/tests)
        target_link_libraries(test_core_${one} PRIVATE banz_f1 pthread)
        target_compile_options(test_core_${one} PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
        add_test(NAME core_${one} COMMAND test_core_${one})
    endforeach()
    # What the runner makes of the switch: its launch sizes, the direct decode's guard, and a plan of every finer size.
    add_executable(test_dsv41_tight_buckets tools/test_dsv41_tight_buckets.cpp)
    target_link_libraries(test_dsv41_tight_buckets PRIVATE banz_f1 pthread)
    target_compile_options(test_dsv41_tight_buckets PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME dsv41_tight_buckets COMMAND test_dsv41_tight_buckets)
    # The runner's dry run plans the launches of every warmed size on every rank: with the switch the finer ones too.
    add_test(NAME dsv41_tight_buckets_dry COMMAND banz_dsv41_runner --dry-run --tp 4 --modules 0,1,2,3 --pack-dir /nonexistent
             --model-spec ${CMAKE_CURRENT_SOURCE_DIR}/models/deepseek_v4_1_flash_1214.json --tpc-dir /nonexistent --kv-tokens 65536
             --max-seqs 48)
    set_tests_properties(dsv41_tight_buckets_dry PROPERTIES WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR} ENVIRONMENT
        "BANZ_CORE_TIGHT_STEP_BUCKETS=1;BANZ_DSV41_BATCH_STEP=1;BANZ_DSV41_MAX_BATCH_BUCKET=64;BANZ_DSV41_BUCKETS=1,6,8,16,24,32,48,64;BANZ_DSV41_PREWARM_BUCKETS=6,8,16,24,32,48,64"
        PASS_REGULAR_EXPRESSION "rank=3 rows=12 .*rank=3 rows=20 .*rank=3 rows=28 .*rank=3 rows=36 .*rank=3 rows=40 .*rank=3 rows=44 .*rank=3 rows=56 .*DRYRUN. done")
    # The row decoder's chats and chains with both switches on: every text and every sum as without them.
    foreach(cards 1 4)
        add_test(NAME core_tight_pipe_decoder_serve_${cards}card COMMAND test_core_decoder_serve ${cards})
    endforeach()
    add_test(NAME core_tight_pipe_decoder_chain COMMAND test_core_decoder_chain 2)
    add_test(NAME core_tight_pipe_step_forms COMMAND test_core_step_forms serve)
    set_tests_properties(core_tight_pipe_decoder_serve_1card core_tight_pipe_decoder_serve_4card core_tight_pipe_decoder_chain
        core_tight_pipe_step_forms PROPERTIES ENVIRONMENT "BANZ_CORE_TIGHT_STEP_BUCKETS=1;BANZ_CORE_ASYNC_HOST_PIPE=1")
endif()
