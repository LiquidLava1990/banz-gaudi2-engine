# Core setup watch (engine/include/banz/core/setup_watch.hpp): setups a runner does once for a size it serves, counted
# before and after it says ready; a late one prints one line. In libbanz_f1, with its host test. Included from
# CMakeLists.txt with one include(...core_setup_watch.cmake) line.
target_sources(banz_f1 PRIVATE ${CMAKE_CURRENT_LIST_DIR}/../engine/src/core/setup_watch.cpp)

if(BANZ_BUILD_TESTS)
    add_executable(test_core_setup_watch ${CMAKE_CURRENT_LIST_DIR}/../engine/tests/test_core_setup_watch.cpp)
    target_link_libraries(test_core_setup_watch PRIVATE banz_f1 pthread)
    target_compile_options(test_core_setup_watch PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME core_setup_watch COMMAND test_core_setup_watch)
endif()
