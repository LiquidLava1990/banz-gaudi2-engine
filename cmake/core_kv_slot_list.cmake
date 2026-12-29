# The vector key list of the decode attention (BANZ_KV_SLOT_LIST_VECTOR): host test of the key list's plain reference, the
# switch (banz/core/attention/kv_slot_list.hpp) and the two sides of one chain image (banz/core/chain/image_sides.hpp).
# The kernel itself: kernels/tests/kv_slot_list. Included from CMakeLists.txt with one include line.
if(NOT DEFINED BANZ_BUILD_TESTS OR BANZ_BUILD_TESTS)
    enable_testing()
    add_executable(test_core_kv_slot_list ${CMAKE_CURRENT_LIST_DIR}/../engine/tests/test_core_kv_slot_list.cpp)
    target_include_directories(test_core_kv_slot_list PRIVATE ${CMAKE_CURRENT_LIST_DIR}/../engine/include)
    target_compile_features(test_core_kv_slot_list PRIVATE cxx_std_20)
    target_compile_options(test_core_kv_slot_list PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME core_kv_slot_list COMMAND test_core_kv_slot_list)
endif()
