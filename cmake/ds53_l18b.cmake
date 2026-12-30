# DSpine2-b8 drafter: what it reads after live steps (capture, rings, epochs, rollback, pin), the TP4 exchange, and the ids
# its matrix engine head picks, on simulated ranks. Include it after cmake/ds52_l08.cmake, which defines banz_dspine2_test.
if(BANZ_BUILD_TESTS)
    banz_dspine2_test(test_ds53_l18b_dspine2_capture)
    # gcc 13 takes a < in a drafter header for a template bracket.
    target_compile_options(test_ds53_l18b_dspine2_capture PRIVATE -Wno-missing-template-keyword)
    # The scoring kernel is C for another compiler, so its own warnings are not this test's.
    target_include_directories(test_ds53_l18b_dspine2_capture SYSTEM PRIVATE kernels/tpc)
    target_link_libraries(test_ds53_l18b_dspine2_capture PRIVATE banz_f1 pthread)
    # The smallest ring the drafter accepts, and a live one: the window and a prompt chunk of 2048 rows.
    foreach(ring 136 2176)
        add_test(NAME ds53_l18b_dspine2_live_ring${ring} COMMAND test_ds53_l18b_dspine2_capture live ${ring})
    endforeach()
    foreach(section epochs exchange head)
        add_test(NAME ds53_l18b_dspine2_${section} COMMAND test_ds53_l18b_dspine2_capture ${section})
    endforeach()
endif()
