# Staged host to card copy (banz/core/staged_copy.hpp): the one rotation of staging slots a weight loader streams
# through, model free, header only. Included from CMakeLists.txt with one
# include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/core_staged_copy.cmake) line.
if(BANZ_BUILD_TESTS)
    add_executable(test_core_staged_copy ${CMAKE_CURRENT_LIST_DIR}/../engine/tests/test_core_staged_copy.cpp)
    target_include_directories(test_core_staged_copy PRIVATE ${CMAKE_CURRENT_LIST_DIR}/../engine/include)
    target_compile_features(test_core_staged_copy PRIVATE cxx_std_20)
    target_compile_options(test_core_staged_copy PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME core_staged_copy COMMAND test_core_staged_copy)
endif()
