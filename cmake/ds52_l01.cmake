# The chain slab by launch size (hbm_slab in core/session/bucket_plans.hpp): its rules, what the batched session plans
# beside it, and a trace of prompts and writing chats on the recording card, with BANZ_CORE_TIGHT_STEP_BUCKETS and
# without. Included from CMakeLists.txt with one include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/ds52_l01.cmake) line.
if(BANZ_BUILD_TESTS)
    add_executable(test_dsv41_hbm_lru_slab ${CMAKE_CURRENT_LIST_DIR}/../engine/tests/test_dsv41_hbm_lru_slab.cpp)
    target_include_directories(test_dsv41_hbm_lru_slab PRIVATE ${CMAKE_CURRENT_LIST_DIR}/../tools
                                                               ${CMAKE_CURRENT_LIST_DIR}/../engine/tests)
    target_link_libraries(test_dsv41_hbm_lru_slab PRIVATE banz_f1 pthread ${CMAKE_DL_LIBS})
    set_target_properties(test_dsv41_hbm_lru_slab PROPERTIES ENABLE_EXPORTS ON)  # the library finds the fake card in it
    # banz_dsv41_dspine2_committed.hpp:175 warns under GCC 13 when BANZ_CORE_DSPINE2=1; every other warning stays an error.
    target_compile_options(test_dsv41_hbm_lru_slab PRIVATE -Wall -Wextra -Wpedantic -Werror -O2
                           -Wno-error=missing-template-keyword)
    add_test(NAME dsv41_hbm_lru_slab COMMAND test_dsv41_hbm_lru_slab)
endif()
