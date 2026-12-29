# The Qwen4 runner's own selftest (host only, no card) as a CTest, so a red line in it fails the suite. Included from
# CMakeLists.txt with one include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/qwen4_selftest.cmake) line, after wp3_engine.cmake.
if((NOT DEFINED BANZ_BUILD_TESTS OR BANZ_BUILD_TESTS) AND TARGET banz_qwen4_runner)
    enable_testing()
    add_test(NAME qwen4_runner_selftest COMMAND banz_qwen4_runner --selftest)
    set_tests_properties(qwen4_runner_selftest PROPERTIES TIMEOUT 600)
endif()
