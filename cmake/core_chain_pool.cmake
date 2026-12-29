# Core chain pool budget (engine/include/banz/core/chain_pool_budget.hpp): one bound in bytes over every chain cache
# of a card's host pool, in libbanz_f1 so the card and the step executor use it, and its host test. Included from
# CMakeLists.txt with one include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/core_chain_pool.cmake) line. Off unless
# BANZ_CHAIN_POOL_BUDGET=1.
target_sources(banz_f1 PRIVATE ${CMAKE_CURRENT_LIST_DIR}/../engine/src/core/chain_pool_budget.cpp)

if(BANZ_BUILD_TESTS)
    add_executable(test_core_chain_pool ${CMAKE_CURRENT_LIST_DIR}/../engine/tests/test_core_chain_pool.cpp)
    target_link_libraries(test_core_chain_pool PRIVATE banz_f1 pthread)
    target_compile_options(test_core_chain_pool PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME core_chain_pool COMMAND test_core_chain_pool)
    set_tests_properties(core_chain_pool PROPERTIES TIMEOUT 600)
    # DeepSeek direct decode's Host-ECB arena slabs placed through the same budget.
    add_executable(test_dsv41_host_ecb_budget ${CMAKE_CURRENT_LIST_DIR}/../engine/tests/test_dsv41_host_ecb_budget.cpp)
    target_include_directories(test_dsv41_host_ecb_budget PRIVATE ${CMAKE_CURRENT_LIST_DIR}/../tools)
    target_link_libraries(test_dsv41_host_ecb_budget PRIVATE banz_f1)
    target_compile_options(test_dsv41_host_ecb_budget PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME test_dsv41_host_ecb_budget COMMAND test_dsv41_host_ecb_budget)
    # Both switches on: the 88 case Qwen4 chain hash reference through the step route with the budget on.
    if(TARGET test_qwen4_parts_chain_hash)
        add_test(NAME test_qwen4_parts_chain_hash_routed_budget COMMAND test_qwen4_parts_chain_hash)
        set_tests_properties(test_qwen4_parts_chain_hash_routed_budget PROPERTIES ENVIRONMENT
            "BANZ_QWEN4_STEP_ROUTE=${CMAKE_CURRENT_LIST_DIR}/../models/qwen4_35b_a3b.json;BANZ_CHAIN_POOL_BUDGET=1")
    endif()
endif()
