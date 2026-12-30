# DSpine2-b8 drafter, accuracy: each fix against the published formula, on the real kernel sources and the op streams
# the lowering emits, and whole drafts on the real pack where a folder of recorded positions is given.
if(BANZ_BUILD_TESTS)
    set(BANZ_DSPINE2_RECORDINGS_DIR "" CACHE PATH "Recorded drafting positions for the drafter replay test, empty to skip it")

    banz_dspine2_test(test_dspine2_5bug_fixes)
    # The kernels are C for another compiler, so their own warnings are not this test's.
    target_include_directories(test_dspine2_5bug_fixes SYSTEM PRIVATE kernels/tpc)
    target_compile_options(test_dspine2_5bug_fixes PRIVATE -O3)
    target_link_libraries(test_dspine2_5bug_fixes PRIVATE banz_f1 pthread)
    set(scratch ${CMAKE_CURRENT_BINARY_DIR}/dspine2_fixes_scratch)
    add_test(NAME dspine2_5bug_fixes COMMAND test_dspine2_5bug_fixes fixes ${scratch})
    if(BANZ_DSPINE2_PACK_DIR)
        add_test(NAME dspine2_5bug_replay COMMAND test_dspine2_5bug_fixes replay ${scratch}_replay ${BANZ_DSPINE2_PACK_DIR}
            "${BANZ_DSPINE2_RECORDINGS_DIR}")
        # About a minute a recorded position.
        set_tests_properties(dspine2_5bug_replay PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 3600)
    endif()
endif()
