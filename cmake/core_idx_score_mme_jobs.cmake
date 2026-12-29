# Records of decode indexer scoring on the matrix engine: host test of gathers, matrix jobs, reduces, the -inf bound
# and the templates (banz/core/key_search/idx_score_mme_jobs.hpp, BANZ_DECODE_IDX_MME, off by default). Included from CMakeLists.txt
# with one include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/core_idx_score_mme_jobs.cmake) line. The test reads the model
# spec for its shapes and compiles matrix templates, so it links the engine library.
if(NOT DEFINED BANZ_BUILD_TESTS OR BANZ_BUILD_TESTS)
    enable_testing()
    add_executable(test_idx_score_mme_jobs ${CMAKE_CURRENT_LIST_DIR}/../engine/tests/test_idx_score_mme_jobs.cpp)
    target_link_libraries(test_idx_score_mme_jobs PRIVATE banz_f1)
    target_compile_features(test_idx_score_mme_jobs PRIVATE cxx_std_20)
    target_compile_options(test_idx_score_mme_jobs PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME core_idx_score_mme_jobs COMMAND test_idx_score_mme_jobs ${CMAKE_CURRENT_LIST_DIR}/..)
    set_tests_properties(core_idx_score_mme_jobs PROPERTIES TIMEOUT 900)
endif()
