# Common gather attention: host test of the launch rules (banz/core/attention/attn_gather.hpp). Included from CMakeLists.txt with one
# include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/core_attn_gather.cmake) line; owned by the attention seat. The kernels are
# tested in the TPC simulator by kernels/tests/attn_gather/run.sh, which needs the vendor image and no card.
if(NOT DEFINED BANZ_BUILD_TESTS OR BANZ_BUILD_TESTS)
    enable_testing()
    add_executable(test_attn_gather ${CMAKE_CURRENT_LIST_DIR}/../engine/tests/test_attn_gather.cpp)
    target_include_directories(test_attn_gather PRIVATE ${CMAKE_CURRENT_LIST_DIR}/../engine/include)
    target_compile_features(test_attn_gather PRIVATE cxx_std_20)
    target_compile_options(test_attn_gather PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME core_attn_gather COMMAND test_attn_gather)
endif()
