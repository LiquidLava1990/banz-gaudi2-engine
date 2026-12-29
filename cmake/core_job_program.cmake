# One expert job program for every model (tests/test_core_job_program.cpp): its callers give what the frozen job code
# gave. Included from CMakeLists.txt with one include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/core_job_program.cmake) line.
if(BANZ_BUILD_TESTS)
    add_executable(test_core_job_program ${CMAKE_CURRENT_LIST_DIR}/../tests/test_core_job_program.cpp)
    target_link_libraries(test_core_job_program PRIVATE banz_f1 pthread)
    target_compile_options(test_core_job_program PRIVATE -O2 -march=native -Wall -Wextra -Werror
                           $<$<CXX_COMPILER_ID:GNU>:-Wno-maybe-uninitialized>)
    add_test(NAME core_job_program COMMAND test_core_job_program)
endif()
