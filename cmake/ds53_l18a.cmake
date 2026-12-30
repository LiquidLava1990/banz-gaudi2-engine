# DSpine2-b8 drafter: its matrix engine descriptors read back from their words, and the barriers of its chains, on a CPU.
# Include it after cmake/ds52_l11.cmake, which defines the simulated cards this test builds on.
if(BANZ_BUILD_TESTS)
    # That test undefines main after its kernels, so a macro cannot rename its entry: this makes a copy that has no main.
    set(ds53_l18a_cards ${CMAKE_CURRENT_SOURCE_DIR}/engine/tests/test_dspine2_5bug_fixes.cpp)
    set(ds53_l18a_made ${CMAKE_CURRENT_BINARY_DIR}/ds53_l18a_include)
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${ds53_l18a_cards})
    file(READ ${ds53_l18a_cards} ds53_l18a_text)
    string(REPLACE "\nint main(int argc, char** argv) {" "\n[[maybe_unused]] static int cards_main(int argc, char** argv) {"
        ds53_l18a_renamed "${ds53_l18a_text}")
    if(ds53_l18a_renamed STREQUAL ds53_l18a_text)
        message(FATAL_ERROR "ds53_l18a: test_dspine2_5bug_fixes.cpp has no main to rename")
    endif()
    file(CONFIGURE OUTPUT ${ds53_l18a_made}/ds53_l18a_cards.hpp CONTENT "${ds53_l18a_renamed}" @ONLY)

    banz_dspine2_test(test_ds53_l18a_dspine2_mme_hw)
    # The kernels and the test it includes are not this test's own code.
    target_include_directories(test_ds53_l18a_dspine2_mme_hw SYSTEM PRIVATE ${ds53_l18a_made} kernels/tpc engine/tests)
    # gcc 13 takes a < in a drafter header for a template bracket.
    target_compile_options(test_ds53_l18a_dspine2_mme_hw PRIVATE -O3 -Wno-missing-template-keyword)
    target_link_libraries(test_ds53_l18a_dspine2_mme_hw PRIVATE banz_f1 pthread)

    foreach(section descriptors chains)
        add_test(NAME ds53_l18a_dspine2_mme_hw_${section} COMMAND test_ds53_l18a_dspine2_mme_hw ${section}
            ${CMAKE_CURRENT_BINARY_DIR}/ds53_l18a_${section}_scratch)
    endforeach()
    add_test(NAME ds53_l18a_dspine2_mme_hw_checker COMMAND test_ds53_l18a_dspine2_mme_hw checker)
    set_tests_properties(ds53_l18a_dspine2_mme_hw_descriptors ds53_l18a_dspine2_mme_hw_chains
        ds53_l18a_dspine2_mme_hw_checker PROPERTIES ENVIRONMENT "BANZ_CORE_DSPINE2_MME=1" TIMEOUT 600)
endif()
