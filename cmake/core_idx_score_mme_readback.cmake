# Check mode readback of decode indexer scoring on the matrix engine: host test of the bound launch read back
# (banz/core/key_search/idx_score_mme_readback.hpp, BANZ_DECODE_IDX_MME_CHECK, off by default). Included from CMakeLists.txt
# with one include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/core_idx_score_mme_readback.cmake) line. Header only;
# the card part (tools/banz_idx_mme_check.hpp) builds as an object.
if(NOT DEFINED BANZ_BUILD_TESTS OR BANZ_BUILD_TESTS)
    enable_testing()
    add_executable(test_idx_score_mme_readback ${CMAKE_CURRENT_LIST_DIR}/../engine/tests/test_idx_score_mme_readback.cpp)
    target_include_directories(test_idx_score_mme_readback PRIVATE ${CMAKE_CURRENT_LIST_DIR}/../engine/include)
    target_compile_features(test_idx_score_mme_readback PRIVATE cxx_std_20)
    target_compile_options(test_idx_score_mme_readback PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME core_idx_score_mme_readback COMMAND test_idx_score_mme_readback)
    set_tests_properties(core_idx_score_mme_readback PROPERTIES TIMEOUT 900)
    add_library(idx_mme_check_card_compile OBJECT ${CMAKE_CURRENT_LIST_DIR}/../engine/tests/idx_mme_check_card_compile.cpp)
    target_include_directories(idx_mme_check_card_compile PRIVATE ${CMAKE_CURRENT_LIST_DIR}/../engine/include
                                                                ${CMAKE_CURRENT_LIST_DIR}/../tools)
    target_compile_features(idx_mme_check_card_compile PRIVATE cxx_std_20)
    target_compile_options(idx_mme_check_card_compile PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
endif()
