# Decode indexer executor (banz/core/key_search/idx_exec.hpp): host test of the card ops its score records and pick turn into. Included
# from CMakeLists.txt with one include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/core_idx_exec.cmake) line.
if(NOT DEFINED BANZ_BUILD_TESTS OR BANZ_BUILD_TESTS)
    enable_testing()
    add_executable(test_idx_exec ${CMAKE_CURRENT_LIST_DIR}/../engine/tests/test_idx_exec.cpp)
    target_link_libraries(test_idx_exec PRIVATE banz_f1)
    target_compile_features(test_idx_exec PRIVATE cxx_std_20)
    target_compile_options(test_idx_exec PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME core_idx_exec COMMAND test_idx_exec)
    set_tests_properties(core_idx_exec PROPERTIES TIMEOUT 300)
endif()
