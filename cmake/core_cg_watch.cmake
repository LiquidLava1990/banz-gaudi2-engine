# Core completion watch (engine/include/banz/core/cg_watch.hpp): with the hang report on, a completion group timeout
# names the submit holding the first missing completion and every card stream's counters on one [FAULT] line. In
# libbanz_f1, so every runner has it. Included from CMakeLists.txt with one
# include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/core_cg_watch.cmake) line.
target_sources(banz_f1 PRIVATE ${CMAKE_CURRENT_LIST_DIR}/../engine/src/core/cg_watch.cpp)

if(BANZ_BUILD_TESTS)
    add_executable(test_core_cg_watch ${CMAKE_CURRENT_LIST_DIR}/../engine/tests/test_core_cg_watch.cpp
                   ${CMAKE_CURRENT_LIST_DIR}/../engine/src/core/cg_watch.cpp)
    target_include_directories(test_core_cg_watch PRIVATE ${CMAKE_CURRENT_LIST_DIR}/../engine/include)
    target_link_libraries(test_core_cg_watch PRIVATE pthread)
    target_compile_options(test_core_cg_watch PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME core_cg_watch COMMAND test_core_cg_watch)
endif()
