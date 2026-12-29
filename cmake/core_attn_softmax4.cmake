# Bitmask softmax, 4 heads a pass: host test of its switch and hook points (banz/attn_softmax4.hpp). Included from
# CMakeLists.txt with one include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/core_attn_softmax4.cmake) line. The kernel bytes are
# proven in the TPC simulator (softmax_ab against banz_mme_dsa_softmax_bf16), which needs the vendor image and no card.
if(NOT DEFINED BANZ_BUILD_TESTS OR BANZ_BUILD_TESTS)
    enable_testing()
    add_executable(test_attn_softmax4 ${CMAKE_CURRENT_LIST_DIR}/../engine/tests/test_attn_softmax4.cpp)
    target_include_directories(test_attn_softmax4 PRIVATE ${CMAKE_CURRENT_LIST_DIR}/../engine/include)
    target_compile_features(test_attn_softmax4 PRIVATE cxx_std_20)
    target_compile_options(test_attn_softmax4 PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME core_attn_softmax4 COMMAND test_attn_softmax4 ${CMAKE_CURRENT_LIST_DIR}/..)
endif()
