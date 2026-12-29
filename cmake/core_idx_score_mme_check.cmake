# Check mode of decode indexer scoring on the matrix engine: host test of the spread count and its limit
# (banz/core/key_search/idx_score_mme_check.hpp, BANZ_DECODE_IDX_MME_CHECK, off by default). Included from CMakeLists.txt
# with one include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/core_idx_score_mme_check.cmake) line. Header only.
if(NOT DEFINED BANZ_BUILD_TESTS OR BANZ_BUILD_TESTS)
    enable_testing()
    add_executable(test_idx_score_mme_check ${CMAKE_CURRENT_LIST_DIR}/../engine/tests/test_idx_score_mme_check.cpp)
    target_include_directories(test_idx_score_mme_check PRIVATE ${CMAKE_CURRENT_LIST_DIR}/../engine/include)
    target_compile_features(test_idx_score_mme_check PRIVATE cxx_std_20)
    target_compile_options(test_idx_score_mme_check PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME core_idx_score_mme_check COMMAND test_idx_score_mme_check)
    set_tests_properties(core_idx_score_mme_check PROPERTIES TIMEOUT 900)
endif()
