# WP-S: parts in the step loop (engine/include/banz/core/step_parts.hpp, header only, compiled into
# step_executor.cpp) and its host tests. Joins the main build through include(cmake/wp_s.cmake) at the end of
# CMakeLists.txt; a lane build of a tree without that line can add it through
# -DCMAKE_PROJECT_INCLUDE=<this file>.
set(BANZ_WP_S_ROOT "${CMAKE_CURRENT_LIST_DIR}/..")

if(BANZ_BUILD_TESTS)
    add_executable(test_step_parts_hooks "${BANZ_WP_S_ROOT}/engine/tests/test_step_parts_hooks.cpp")
    target_link_libraries(test_step_parts_hooks PRIVATE banz_f1)
    target_compile_options(test_step_parts_hooks PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME test_step_parts_hooks COMMAND test_step_parts_hooks "${BANZ_WP_S_ROOT}")

    # Step 8: the Qwen4 writing step through StepExecutor (the core chain route, banz/core/chain_route.hpp), and WP4's
    # 88 case chain hash reference again with every chain built through the route.
    add_executable(test_qwen4_step_route "${BANZ_WP_S_ROOT}/engine/tests/test_qwen4_step_route.cpp")
    target_include_directories(test_qwen4_step_route PRIVATE "${BANZ_WP_S_ROOT}/tools"
                                                             "${BANZ_WP_S_ROOT}/engine/tests")
    target_link_libraries(test_qwen4_step_route PRIVATE banz_f1)
    target_compile_options(test_qwen4_step_route PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME test_qwen4_step_route COMMAND test_qwen4_step_route "${BANZ_WP_S_ROOT}")
    add_test(NAME test_qwen4_parts_chain_hash_routed COMMAND test_qwen4_parts_chain_hash)
    set_tests_properties(test_qwen4_parts_chain_hash_routed PROPERTIES
                         ENVIRONMENT "BANZ_QWEN4_STEP_ROUTE=${BANZ_WP_S_ROOT}/models/qwen4_35b_a3b.json")

    # Step 9: DeepSeek's fused KV prep overlay as a per record part (engine/parts/dsv41/kv_prep_part.hpp), byte equal
    # to the hand hook on each rank of 4.
    add_executable(test_dsv41_kv_prep_part "${BANZ_WP_S_ROOT}/engine/tests/test_dsv41_kv_prep_part.cpp")
    target_include_directories(test_dsv41_kv_prep_part PRIVATE "${BANZ_WP_S_ROOT}/tools"
                                                               "${BANZ_WP_S_ROOT}/engine/tests"
                                                               "${BANZ_WP_S_ROOT}/engine/parts")
    target_link_libraries(test_dsv41_kv_prep_part PRIVATE banz_f1)
    target_compile_options(test_dsv41_kv_prep_part PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME test_dsv41_kv_prep_part COMMAND test_dsv41_kv_prep_part "${BANZ_WP_S_ROOT}")
endif()
