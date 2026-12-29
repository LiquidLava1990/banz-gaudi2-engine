# The core four row merge and its seat in the shared prompt dispatch: host test (banz/core/attention/merge_r4.hpp,
# PrefillFlashConfig::merge_kernel_va). Included from CMakeLists.txt with one include line. The kernel itself is
# checked in the TPC simulator by kernels/tests/attn_merge_q4 (r4, control, live_same) and kernels/tests/attn_merge (r4).
if(NOT DEFINED BANZ_BUILD_TESTS OR BANZ_BUILD_TESTS)
    add_executable(test_core_merge_r4 ${CMAKE_CURRENT_LIST_DIR}/../engine/tests/test_core_merge_r4.cpp)
    target_link_libraries(test_core_merge_r4 PRIVATE banz_f1)
    target_compile_options(test_core_merge_r4 PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME core_merge_r4 COMMAND test_core_merge_r4)
endif()
