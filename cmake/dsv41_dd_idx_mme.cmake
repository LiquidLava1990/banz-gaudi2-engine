# Direct Decode score on the matrix engine (tools/banz_dsv41_dd_idx_mme.hpp, BANZ_DECODE_IDX_MME, off by default): hook
# test run off and on, with the SRAM layout of the 1 to 6 row bucket and the hook points in the session. Included from
# CMakeLists.txt with one include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/dsv41_dd_idx_mme.cmake) line.
if(NOT DEFINED BANZ_BUILD_TESTS OR BANZ_BUILD_TESTS)
    enable_testing()
    add_executable(test_dsv41_dd_idx_mme ${CMAKE_CURRENT_LIST_DIR}/../engine/tests/test_dsv41_dd_idx_mme.cpp)
    target_include_directories(test_dsv41_dd_idx_mme PRIVATE ${CMAKE_CURRENT_LIST_DIR}/../tools)
    target_compile_definitions(test_dsv41_dd_idx_mme PRIVATE BANZ_SRC_DIR="${CMAKE_CURRENT_LIST_DIR}/..")
    target_link_libraries(test_dsv41_dd_idx_mme PRIVATE banz_f1 pthread)
    target_compile_features(test_dsv41_dd_idx_mme PRIVATE cxx_std_20)
    target_compile_options(test_dsv41_dd_idx_mme PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME dsv41_dd_idx_mme_off COMMAND test_dsv41_dd_idx_mme)
    add_test(NAME dsv41_dd_idx_mme_on COMMAND test_dsv41_dd_idx_mme)
    set_tests_properties(dsv41_dd_idx_mme_on PROPERTIES ENVIRONMENT "BANZ_DECODE_IDX_MME=1")
    add_test(NAME dsv41_dd_idx_mme_pick COMMAND test_dsv41_dd_idx_mme)
    set_tests_properties(dsv41_dd_idx_mme_pick PROPERTIES ENVIRONMENT "BANZ_DECODE_IDX_MME=1;BANZ_DECODE_IDX_PICK=1")
endif()
