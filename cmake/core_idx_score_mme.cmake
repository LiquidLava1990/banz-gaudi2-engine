# Decode indexer scoring on the matrix engine: host test of its switch, plan and exactness rule (banz/core/key_search/idx_score_mme.hpp,
# BANZ_DECODE_IDX_MME, off by default). Included from CMakeLists.txt with one
# include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/core_idx_score_mme.cmake) line. The test reads the model spec for its shapes,
# so it links the engine library.
if(NOT DEFINED BANZ_BUILD_TESTS OR BANZ_BUILD_TESTS)
    enable_testing()
    add_executable(test_idx_score_mme ${CMAKE_CURRENT_LIST_DIR}/../engine/tests/test_idx_score_mme.cpp)
    target_link_libraries(test_idx_score_mme PRIVATE banz_f1)
    target_compile_features(test_idx_score_mme PRIVATE cxx_std_20)
    target_compile_options(test_idx_score_mme PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME core_idx_score_mme COMMAND test_idx_score_mme ${CMAKE_CURRENT_LIST_DIR}/..)
    set_tests_properties(core_idx_score_mme PROPERTIES TIMEOUT 900)
endif()
