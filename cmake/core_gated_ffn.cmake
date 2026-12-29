# A gated feed forward block's fused middle (core/ffn/gated_ffn_mid.hpp) and the slot waits of a launch block
# (core/chain/slot_waits.hpp) on made up ops. Included from CMakeLists.txt with one include line.
if(BANZ_BUILD_TESTS)
    add_executable(test_core_gated_ffn ${CMAKE_CURRENT_LIST_DIR}/../tests/test_core_gated_ffn.cpp)
    target_include_directories(test_core_gated_ffn PRIVATE ${CMAKE_CURRENT_LIST_DIR}/../engine/include)
    target_compile_options(test_core_gated_ffn PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    target_link_libraries(test_core_gated_ffn PRIVATE banz_f1)
    add_test(NAME core_gated_ffn COMMAND test_core_gated_ffn)
endif()
