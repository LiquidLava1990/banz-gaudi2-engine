# DSpine2-b8 drafter: its two vocabulary scans on the matrix engine and the memory check at its start, on a CPU, and the
# accuracy tests of the whole drafter once more with the matrix engine on (BANZ_CORE_DSPINE2_MME=1).
if(BANZ_BUILD_TESTS)
    banz_dspine2_test(test_dspine2_mme_head)
    # The kernels are C for another compiler, so their own warnings are not this test's.
    target_include_directories(test_dspine2_mme_head SYSTEM PRIVATE kernels/tpc)
    # gcc 13 takes a < in a drafter header for a template bracket.
    target_compile_options(test_dspine2_mme_head PRIVATE -O3 -Wno-missing-template-keyword)
    target_link_libraries(test_dspine2_mme_head PRIVATE banz_f1 pthread)

    set(scratch ${CMAKE_CURRENT_BINARY_DIR}/dspine2_mme_head_scratch)
    foreach(section descriptors select merge)
        add_test(NAME dspine2_mme_head_${section} COMMAND test_dspine2_mme_head ${section})
    endforeach()
    add_test(NAME dspine2_mme_head_boot COMMAND test_dspine2_mme_head boot ${scratch})
    foreach(chats 1 4 8 12 16)
        add_test(NAME dspine2_mme_head_parity_${chats}c COMMAND test_dspine2_mme_head parity ${chats} ${scratch})
        set_tests_properties(dspine2_mme_head_parity_${chats}c PROPERTIES PROCESSORS 8 TIMEOUT 600)
    endforeach()

    add_test(NAME dspine2_mme_head_fixes COMMAND test_dspine2_5bug_fixes fixes ${scratch}_fixes)
    if(BANZ_DSPINE2_PACK_DIR)
        add_test(NAME dspine2_mme_head_replay COMMAND test_dspine2_5bug_fixes replay ${scratch}_replay ${BANZ_DSPINE2_PACK_DIR}
            "${BANZ_DSPINE2_RECORDINGS_DIR}")
        set_tests_properties(dspine2_mme_head_fixes dspine2_mme_head_replay PROPERTIES ENVIRONMENT "BANZ_CORE_DSPINE2_MME=1")
        # Up to a minute a recorded position.
        set_tests_properties(dspine2_mme_head_replay PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 3600)
    endif()
    set_tests_properties(dspine2_mme_head_fixes PROPERTIES ENVIRONMENT "BANZ_CORE_DSPINE2_MME=1")
endif()
