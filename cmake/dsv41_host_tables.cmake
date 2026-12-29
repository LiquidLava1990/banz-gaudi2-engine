# DeepSeek launch tables on the core host pages (HOST_TABLES_RESULT.md step 2): the hook point test reads the session.
# Included from CMakeLists.txt with one include(...dsv41_host_tables.cmake) line.
if(BANZ_BUILD_TESTS)
    add_executable(test_dsv41_host_tables ${CMAKE_CURRENT_LIST_DIR}/../tests/test_dsv41_host_tables.cpp)
    target_compile_options(test_dsv41_host_tables PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME dsv41_host_tables COMMAND test_dsv41_host_tables ${CMAKE_CURRENT_LIST_DIR}/..)
endif()
