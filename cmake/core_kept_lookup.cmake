# Core lookup of a kept chain (banz/core/kept_lookup.hpp): host test of the rule and of its use in the Qwen4 runner.
# Included from CMakeLists.txt with one include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/core_kept_lookup.cmake) line.
if(NOT DEFINED BANZ_BUILD_TESTS OR BANZ_BUILD_TESTS)
    enable_testing()
    add_executable(test_core_kept_lookup ${CMAKE_CURRENT_LIST_DIR}/../engine/tests/test_core_kept_lookup.cpp)
    target_include_directories(test_core_kept_lookup PRIVATE ${CMAKE_CURRENT_LIST_DIR}/../engine/include)
    target_compile_features(test_core_kept_lookup PRIVATE cxx_std_20)
    target_compile_options(test_core_kept_lookup PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME core_kept_lookup COMMAND test_core_kept_lookup ${CMAKE_CURRENT_LIST_DIR}/..)
endif()
