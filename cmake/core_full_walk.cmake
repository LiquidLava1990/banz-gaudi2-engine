# Drafter walk over the whole vocabulary (common core, engine/include/banz/core/drafts/full_walk.hpp): the CPU test of
# the switch, the vocabulary parts, the pair dot order against the runner's AVX-512 dot and the card form's walk against
# the host walk over every word at 1, 2, 4, 8 cards and 1 to 24 chats.
# Included from CMakeLists.txt with one include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/core_full_walk.cmake) line.
if(BANZ_BUILD_TESTS)
    add_executable(test_core_full_walk ${CMAKE_CURRENT_LIST_DIR}/../engine/tests/test_core_full_walk.cpp)
    target_include_directories(test_core_full_walk PRIVATE ${CMAKE_CURRENT_LIST_DIR}/../tools)
    target_link_libraries(test_core_full_walk PRIVATE banz_f1)
    target_compile_options(test_core_full_walk PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME test_core_full_walk COMMAND test_core_full_walk)
endif()
