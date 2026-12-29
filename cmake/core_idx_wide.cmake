# Core wide decode key search plan (engine/include/banz/core/idx_wide_plan.hpp): chat groups, SRAM room and refusals
# of a 6 to 144 row decode launch (1 to 24 chats) for the matrix engine score, header only, and its host test; the DeepSeek step
# path's hook (engine/include/banz/core/key_search/wide_hook.hpp) with its hook test, run off and on. Included from CMakeLists.txt
# with one include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/core_idx_wide.cmake) line. Off unless BANZ_DECODE_IDX_MME_WIDE=1.
# The launch builder (engine/include/banz/core/key_search/wide_launch.hpp) and the executor call
# (engine/include/banz/core/key_search/wide_exec.hpp) have their own host tests. The common candidate list union
# (engine/include/banz/core/cand_union.hpp) has its host test core_cand_union.
if(BANZ_BUILD_TESTS)
    add_executable(test_core_idx_wide_plan ${CMAKE_CURRENT_LIST_DIR}/../engine/tests/test_core_idx_wide_plan.cpp)
    target_include_directories(test_core_idx_wide_plan PRIVATE ${CMAKE_CURRENT_LIST_DIR}/../engine/include)
    target_compile_options(test_core_idx_wide_plan PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME core_idx_wide_plan COMMAND test_core_idx_wide_plan)
    set_tests_properties(core_idx_wide_plan PROPERTIES TIMEOUT 120)

    add_executable(test_dsv41_idx_wide_hook ${CMAKE_CURRENT_LIST_DIR}/../engine/tests/test_dsv41_idx_wide_hook.cpp)
    target_include_directories(test_dsv41_idx_wide_hook PRIVATE ${CMAKE_CURRENT_LIST_DIR}/../tools)
    target_compile_definitions(test_dsv41_idx_wide_hook PRIVATE BANZ_SRC_DIR="${CMAKE_CURRENT_LIST_DIR}/..")
    target_link_libraries(test_dsv41_idx_wide_hook PRIVATE banz_f1 pthread)
    target_compile_options(test_dsv41_idx_wide_hook PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME dsv41_idx_wide_hook_off COMMAND test_dsv41_idx_wide_hook)
    add_test(NAME dsv41_idx_wide_hook_on COMMAND test_dsv41_idx_wide_hook)
    set_tests_properties(dsv41_idx_wide_hook_on PROPERTIES ENVIRONMENT "BANZ_DECODE_IDX_MME_WIDE=1")
    add_test(NAME dsv41_idx_wide_hook_on_cand COMMAND test_dsv41_idx_wide_hook)
    set_tests_properties(dsv41_idx_wide_hook_on_cand PROPERTIES ENVIRONMENT
                         "BANZ_DECODE_IDX_MME_WIDE=1;BANZ_DECODE_IDX_MME_WIDE_CAND=1;BANZ_DECODE_IDX_MME_WIDE_CHECK=1")

    add_executable(test_dsv41_idx_wide_launch ${CMAKE_CURRENT_LIST_DIR}/../engine/tests/test_dsv41_idx_wide_launch.cpp)
    target_include_directories(test_dsv41_idx_wide_launch PRIVATE ${CMAKE_CURRENT_LIST_DIR}/../tools)
    target_link_libraries(test_dsv41_idx_wide_launch PRIVATE banz_f1 pthread)
    target_compile_options(test_dsv41_idx_wide_launch PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME dsv41_idx_wide_launch COMMAND test_dsv41_idx_wide_launch)
    add_test(NAME dsv41_idx_wide_hook_lists COMMAND test_dsv41_idx_wide_hook)
    set_tests_properties(dsv41_idx_wide_hook_lists PROPERTIES ENVIRONMENT "BANZ_DECODE_IDX_LIST_READ=1")

    add_executable(test_dsv41_idx_wide_exec ${CMAKE_CURRENT_LIST_DIR}/../engine/tests/test_dsv41_idx_wide_exec.cpp)
    target_include_directories(test_dsv41_idx_wide_exec PRIVATE ${CMAKE_CURRENT_LIST_DIR}/../tools)
    target_link_libraries(test_dsv41_idx_wide_exec PRIVATE banz_f1 pthread)
    target_compile_options(test_dsv41_idx_wide_exec PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME dsv41_idx_wide_exec COMMAND test_dsv41_idx_wide_exec)

    add_executable(test_dsv41_idx_wide_sets ${CMAKE_CURRENT_LIST_DIR}/../engine/tests/test_dsv41_idx_wide_sets.cpp)
    target_include_directories(test_dsv41_idx_wide_sets PRIVATE ${CMAKE_CURRENT_LIST_DIR}/../tools)
    target_link_libraries(test_dsv41_idx_wide_sets PRIVATE banz_f1 pthread)
    target_compile_options(test_dsv41_idx_wide_sets PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME dsv41_idx_wide_sets COMMAND test_dsv41_idx_wide_sets)

    add_executable(test_core_cand_union ${CMAKE_CURRENT_LIST_DIR}/../engine/tests/test_core_cand_union.cpp)
    target_include_directories(test_core_cand_union PRIVATE ${CMAKE_CURRENT_LIST_DIR}/../engine/include)
    target_compile_options(test_core_cand_union PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME core_cand_union COMMAND test_core_cand_union)
endif()
