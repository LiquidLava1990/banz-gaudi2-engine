# DSpine2-b8 drafter: the rescore of its candidates on the matrix engine (BANZ_CORE_DSPINE2_MME=1), on a CPU.
# Include it after cmake/ds52_l13.cmake: the test builds on the simulated cards of test_dspine2_mme_head.cpp.
if(BANZ_BUILD_TESTS)
    banz_dspine2_test(test_ds52_l15_rescore_mme)
    # The kernels and the test it includes are not this test's own code.
    target_include_directories(test_ds52_l15_rescore_mme SYSTEM PRIVATE kernels/tpc engine/tests)
    # gcc 13 takes a < in a drafter header for a template bracket.
    target_compile_options(test_ds52_l15_rescore_mme PRIVATE -O3 -Wno-missing-template-keyword)
    target_link_libraries(test_ds52_l15_rescore_mme PRIVATE banz_f1 pthread)

    foreach(section descriptors pick)
        add_test(NAME ds52_l15_rescore_mme_${section} COMMAND test_ds52_l15_rescore_mme ${section})
    endforeach()
    foreach(chats 1 4 8 12 16)
        add_test(NAME ds52_l15_rescore_mme_parity_${chats}c COMMAND test_ds52_l15_rescore_mme parity ${chats}
            ${CMAKE_CURRENT_BINARY_DIR}/ds52_l15_rescore_scratch)
        set_tests_properties(ds52_l15_rescore_mme_parity_${chats}c PROPERTIES PROCESSORS 8 TIMEOUT 900)
    endforeach()
endif()
