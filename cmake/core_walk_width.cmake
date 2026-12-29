# Drafter walk width (common core, engine/include/banz/core/drafts/walk_width.hpp and wide_walk.hpp): the CPU tests of
# the spec number, the lever and the bounds, and of the wide walk (top select, merged select, pair bound, bounded
# step); and the host tool that checks the runner's walk at widths 64, 1,024 and 4,096 against a dump replay and
# prices the width on this CPU (a tool, not a test: it needs a drafter dump and rank0.bnzw).
# Included from CMakeLists.txt with one include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/core_walk_width.cmake) line.
if(BANZ_BUILD_TESTS)
    add_executable(test_core_walk_width ${CMAKE_CURRENT_LIST_DIR}/../engine/tests/test_core_walk_width.cpp)
    target_link_libraries(test_core_walk_width PRIVATE banz_f1)
    target_compile_definitions(test_core_walk_width PRIVATE BANZ_SOURCE_DIR="${CMAKE_CURRENT_LIST_DIR}/..")
    target_compile_options(test_core_walk_width PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME test_core_walk_width COMMAND test_core_walk_width)
    add_executable(test_core_wide_walk ${CMAKE_CURRENT_LIST_DIR}/../engine/tests/test_core_wide_walk.cpp)
    target_link_libraries(test_core_wide_walk PRIVATE banz_f1)
    target_compile_options(test_core_wide_walk PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME test_core_wide_walk COMMAND test_core_wide_walk)
    add_executable(test_core_pair_max_early ${CMAKE_CURRENT_LIST_DIR}/../engine/tests/test_core_pair_max_early.cpp)
    target_link_libraries(test_core_pair_max_early PRIVATE banz_f1)
    target_compile_options(test_core_pair_max_early PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME test_core_pair_max_early COMMAND test_core_pair_max_early)
    add_executable(test_core_fast_walk ${CMAKE_CURRENT_LIST_DIR}/../engine/tests/test_core_fast_walk.cpp)
    target_link_libraries(test_core_fast_walk PRIVATE banz_f1)
    target_compile_options(test_core_fast_walk PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME test_core_fast_walk COMMAND test_core_fast_walk)
endif()
add_executable(banz_dsv41_walk_width_tool ${CMAKE_CURRENT_LIST_DIR}/../addons/dsv41/tools/banz_dsv41_walk_width_tool.cpp)
target_include_directories(banz_dsv41_walk_width_tool PRIVATE ${CMAKE_CURRENT_LIST_DIR}/../tools)
target_link_libraries(banz_dsv41_walk_width_tool PRIVATE banz_f1)
target_compile_options(banz_dsv41_walk_width_tool PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
