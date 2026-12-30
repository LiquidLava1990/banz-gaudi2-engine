# DSpine2-b8 drafter: the opt-in matrix engine lowering (BANZ_CORE_DSPINE2_MME=1) on a CPU. Its chains run through the
# tracked kernel sources and are compared with a scalar reference. The kernel objects are only loaded and checked, so
# the tests skip where no release holds them.
if(BANZ_BUILD_TESTS)
    set(BANZ_DSPINE2_ELF_DIR "" CACHE PATH "Drafter kernel objects")

    function(banz_dspine2_mme_test name)
        add_executable(${name} engine/tests/test_dspine2_mme_lower.cpp)
        target_include_directories(${name} PRIVATE ${ARGN} engine/include engine/include/banz/core/drafts tools kernels/tpc kernels/src)
        target_compile_definitions(${name} PRIVATE BANZ_CORE_DSPINE2=1 BANZ_DSPINE2_ELF_DIR="${BANZ_DSPINE2_ELF_DIR}")
        # The kernels carry vector compiler pragmas and a wrapped comment, and gcc 13 takes a < in a drafter header for a template bracket.
        target_compile_options(${name} PRIVATE -std=c++20 -Wall -Wextra -Wpedantic -Werror -O3 -UNDEBUG -Wno-unknown-pragmas -Wno-comment -Wno-missing-template-keyword)
        target_link_libraries(${name} PRIVATE banz_f1 pthread)
    endfunction()
    function(banz_dspine2_mme_case target name)
        add_test(NAME ${name} COMMAND ${target} ${ARGN})
        set_tests_properties(${name} PROPERTIES SKIP_RETURN_CODE 77 PROCESSORS 8 TIMEOUT 300)
    endfunction()

    banz_dspine2_mme_test(test_dspine2_mme_lower)
    foreach(section descriptors routes sums refusals model)
        banz_dspine2_mme_case(test_dspine2_mme_lower dspine2_mme_lower_${section} ${section})
    endforeach()
    foreach(chats 1 4 8 12 16)
        banz_dspine2_mme_case(test_dspine2_mme_lower dspine2_mme_lower_parity_${chats}c parity ${chats})
    endforeach()

    # The call sites in banz_dsv41_dspine2_compile.hpp: the tracked header once it has them, or a patched copy named here.
    set(BANZ_DSPINE2_GLUED_DIR "" CACHE PATH "Directory of a banz_dsv41_dspine2_compile.hpp that calls the matrix lowering")
    set(_glued "${BANZ_DSPINE2_GLUED_DIR}")
    file(STRINGS tools/banz_dsv41_dspine2_compile.hpp _calls REGEX "mme_lower::")
    if(_calls)
        set(_glued "${CMAKE_CURRENT_SOURCE_DIR}/tools")
    endif()
    if(_glued)
        banz_dspine2_mme_test(test_dspine2_mme_glue "${_glued}")
        target_compile_definitions(test_dspine2_mme_glue PRIVATE BANZ_DSPINE2_GLUED=1)
        foreach(on 0 1)
            banz_dspine2_mme_case(test_dspine2_mme_glue dspine2_mme_glue_${on} glue ${CMAKE_CURRENT_BINARY_DIR}/dspine2_mme_glue_${on})
            set_property(TEST dspine2_mme_glue_${on} PROPERTY ENVIRONMENT "BANZ_CORE_DSPINE2_MME=${on}")
        endforeach()
    endif()
endif()
