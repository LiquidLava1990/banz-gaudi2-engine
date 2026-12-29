# Core file reads (engine/include/banz/core/file_reads.hpp, switch BANZ_CORE_UPLOAD_READS): several reads in flight,
# direct reads past the page cache for uncached ranges, and the weight upload with the switch on against off.
# Included from CMakeLists.txt with one include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/core_file_reads.cmake) line.
if(BANZ_BUILD_TESTS)
    add_executable(test_core_file_reads ${CMAKE_CURRENT_LIST_DIR}/../engine/tests/test_core_file_reads.cpp)
    target_link_libraries(test_core_file_reads PRIVATE banz_f1)
    target_compile_options(test_core_file_reads PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME test_core_file_reads COMMAND test_core_file_reads)
    set_tests_properties(test_core_file_reads PROPERTIES
                         ENVIRONMENT "BANZ_TEST_SCRATCH=${CMAKE_CURRENT_BINARY_DIR}/test_scratch")
endif()
# Host bench of the upload read path on a real pack file (a tool, not a test: it needs the pack and reads the disk).
add_executable(banz_core_read_bench ${CMAKE_CURRENT_LIST_DIR}/../tools/banz_core_read_bench.cpp)
target_link_libraries(banz_core_read_bench PRIVATE banz_f1)
target_compile_options(banz_core_read_bench PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
