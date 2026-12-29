# The launches around an attention's rotary tails taken into one (core/attention/rope_quant_fuse.hpp) on a made up layer.
# Included from CMakeLists.txt with one include line.
if(BANZ_BUILD_TESTS)
    add_executable(test_core_rope_quant ${CMAKE_CURRENT_LIST_DIR}/../tests/test_core_rope_quant.cpp)
    target_include_directories(test_core_rope_quant PRIVATE ${CMAKE_CURRENT_LIST_DIR}/../engine/include)
    target_compile_options(test_core_rope_quant PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    target_link_libraries(test_core_rope_quant PRIVATE banz_f1)
    add_test(NAME core_rope_quant COMMAND test_core_rope_quant)
endif()
