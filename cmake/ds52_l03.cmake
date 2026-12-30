# deploy/dsv41/ds52_tp4.env as a whole, no card: BANZ_DSV41_MTP_MAX_SLOTS=16, BANZ_CORE_ASYNC_HOST_PIPE=1 and
# BANZ_CORE_TIGHT_STEP_BUCKETS=1 together on 24 chat slots (engine/tests/test_dsv41_mtp16_async_pipe.cpp).
if(BANZ_BUILD_TESTS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/deploy/dsv41/ds52_tp4.env")
    add_executable(test_dsv41_mtp16_async_pipe engine/tests/test_dsv41_mtp16_async_pipe.cpp)
    target_include_directories(test_dsv41_mtp16_async_pipe PRIVATE tests engine/tests tools)
    target_link_libraries(test_dsv41_mtp16_async_pipe PRIVATE banz_f1 pthread)
    # -Wno-missing-template-keyword: with -DBANZ_CORE_DSPINE2=1 GCC takes a plain "less than" in
    # tools/banz_dsv41_dspine2_committed.hpp for a template (a false positive its manual names).
    target_compile_options(test_dsv41_mtp16_async_pipe PRIVATE -Wall -Wextra -Wpedantic -Werror -O2 -Wno-missing-template-keyword)
    add_test(NAME dsv41_mtp16_async_pipe COMMAND test_dsv41_mtp16_async_pipe ${CMAKE_CURRENT_SOURCE_DIR})
    add_test(NAME dsv41_mtp16_async_pipe_grid COMMAND test_dsv41_mtp16_async_pipe ${CMAKE_CURRENT_SOURCE_DIR} --grid)
    set_tests_properties(dsv41_mtp16_async_pipe dsv41_mtp16_async_pipe_grid PROPERTIES TIMEOUT 600)

    # The runner's own checks and plans under the file (its dry run), 24 slots of 262,144 tokens in the serve's KV pool.
    # Drafts are off here: their check reads the real weights. 16 rows is a finer size, however few of them there are.
    set(ds52_dry "set -e; export REPO=\"$PWD\"; . deploy/dsv41/best_config.env; . deploy/dsv41/ds52_tp4.env"
        "export BANZ_DSV41_NEXTN=off BANZ_UNIFIED_KV_POOL=1 BANZ_CORE_KV_POOL=1 BANZ_DSV41_KV_POOL_TOKENS=1638400")
    set(ds52_flags --dry-run --tp 4 --modules 0,1,2,3 --pack-dir /nonexistent --tpc-dir /nonexistent
        --model-spec models/deepseek_v4_1_flash_1214.json --kv-tokens 262144 --max-seqs 24 --indexer-on-card 1)
    list(JOIN ds52_dry "; " ds52_dry)
    add_test(NAME dsv41_ds52_dry COMMAND bash -c "${ds52_dry}; exec \"$0\" \"$@\"" $<TARGET_FILE:banz_dsv41_runner> ${ds52_flags})
    set_tests_properties(dsv41_ds52_dry PROPERTIES WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR} PASS_REGULAR_EXPRESSION
        "max_slots=24 .*prewarm on buckets=6,8,16,[0-9,]*24,[0-9,]*48,[0-9,]*64,[0-9,]*96,[0-9,]*2048.*rank=3 rows=16 .*DRYRUN. done")
    add_test(NAME dsv41_ds52_dry_kv_quant COMMAND bash -c "${ds52_dry}; export BANZ_DSV41_KV_QUANT=1; exec \"$0\" \"$@\""
             $<TARGET_FILE:banz_dsv41_runner> ${ds52_flags})
    set_tests_properties(dsv41_ds52_dry_kv_quant PROPERTIES WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
        PASS_REGULAR_EXPRESSION "1638400 tokens .floor 1638400, 1400 MiB a card.*DRYRUN. done")
endif()
