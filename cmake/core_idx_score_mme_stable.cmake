# Decode score records that stay the same while each row keeps its tile end (banz/core/key_search/idx_score_mme_stable.hpp): host test
# of the records against today's score on a slot model. Included from CMakeLists.txt with one
# include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/core_idx_score_mme_stable.cmake) line.
if(NOT DEFINED BANZ_BUILD_TESTS OR BANZ_BUILD_TESTS)
    enable_testing()
    add_executable(test_idx_score_mme_stable ${CMAKE_CURRENT_LIST_DIR}/../engine/tests/test_idx_score_mme_stable.cpp)
    target_link_libraries(test_idx_score_mme_stable PRIVATE banz_f1)
    target_compile_features(test_idx_score_mme_stable PRIVATE cxx_std_20)
    target_compile_options(test_idx_score_mme_stable PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME core_idx_score_mme_stable COMMAND test_idx_score_mme_stable)
    set_tests_properties(core_idx_score_mme_stable PROPERTIES TIMEOUT 300)
endif()
