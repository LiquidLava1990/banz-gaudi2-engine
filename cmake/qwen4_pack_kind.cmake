# The pack kinds the Qwen4 weight loader refuses (tools/banz_qwen4_pack_kind.hpp), header only. Included from
# CMakeLists.txt with one include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/qwen4_pack_kind.cmake) line.
if(BANZ_BUILD_TESTS)
    add_executable(test_qwen4_pack_kind ${CMAKE_CURRENT_LIST_DIR}/../engine/tests/test_qwen4_pack_kind.cpp)
    target_include_directories(test_qwen4_pack_kind PRIVATE ${CMAKE_CURRENT_LIST_DIR}/../tools)
    target_compile_features(test_qwen4_pack_kind PRIVATE cxx_std_20)
    target_compile_options(test_qwen4_pack_kind PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME qwen4_pack_kind COMMAND test_qwen4_pack_kind)
endif()
