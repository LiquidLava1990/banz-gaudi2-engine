# Tail pruning inside the expert router's launch (kernels/src/banz_dsv4_router_f32.c with RT_TAIL_PRUNE), with no card:
# engine/tests/test_ds53_l21_fused_prune.cpp. Builds tpc_out/banz_route_rows4_prune_f32.o, which the direct decode takes in the
# plain router's place while BANZ_DSV41_MOE_TAIL_PRUNE_CUMPROB is set. The sim entry runs the compiled kernels in the vendor
# TPC simulator (label sim; skipped, exit 77, without BANZ_SIM_NUMERICS or NUMERICS, see cmake/sim_kernel_checks.cmake).
# Included from CMakeLists.txt with one line.
if(BANZ_TPC_CLANG)
    set(BANZ_L21_KERNELS "${CMAKE_CURRENT_LIST_DIR}/../kernels")
    set(BANZ_L21_ROUTER "${BANZ_L21_KERNELS}/src/banz_dsv4_router_f32.c")
    set(BANZ_L21_SIM_DIR "${CMAKE_CURRENT_BINARY_DIR}/l21_sim")
    set(BANZ_L21_ELF "${CMAKE_CURRENT_BINARY_DIR}/tpc_out/banz_route_rows4_prune_f32.o")
    file(MAKE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/tpc_out" "${BANZ_L21_SIM_DIR}")
    # <object> <source> [flags]
    function(banz_l21_object out src)
        add_custom_command(OUTPUT "${out}"
            COMMAND ${BANZ_TPC_CLANG} ${ARGN} -march=gaudi2 -O2 -Wall -Wextra -Werror -I${BANZ_L21_KERNELS}/src
                    -I${BANZ_L21_KERNELS}/common -c ${src} -o ${out}
            DEPENDS ${src} ${BANZ_L21_KERNELS}/common/banz_dsv4_lanes.h ${BANZ_L21_KERNELS}/common/banz_lanes.h
                    ${BANZ_L21_KERNELS}/common/tpc_math_safe.h VERBATIM)
    endfunction()
    banz_l21_object("${BANZ_L21_ELF}" "${BANZ_L21_ROUTER}" -DRT_ROWS4 -DRT_TAIL_PRUNE)
    add_custom_target(ds53_l21_fused_prune_elf ALL DEPENDS "${BANZ_L21_ELF}")
    # The two default builds of the same source and the separate pruning kernel, for the checks only (never the deployed files).
    banz_l21_object("${BANZ_L21_SIM_DIR}/plain.o" "${BANZ_L21_ROUTER}")
    banz_l21_object("${BANZ_L21_SIM_DIR}/rows4.o" "${BANZ_L21_ROUTER}" -DRT_ROWS4=1)
    banz_l21_object("${BANZ_L21_SIM_DIR}/prune.o" "${BANZ_L21_KERNELS}/src/banz_dsv4_router_prune_f32.c")
endif()

if(NOT DEFINED BANZ_BUILD_TESTS OR BANZ_BUILD_TESTS)
    enable_testing()
    set(BANZ_L21_ROOT "${CMAKE_CURRENT_LIST_DIR}/..")
    add_executable(test_ds53_l21_fused_prune ${BANZ_L21_ROOT}/engine/tests/test_ds53_l21_fused_prune.cpp)
    target_include_directories(test_ds53_l21_fused_prune PRIVATE ${BANZ_L21_ROOT}/tools)
    target_include_directories(test_ds53_l21_fused_prune SYSTEM PRIVATE ${BANZ_L21_ROOT}/kernels/tests/flash_rows4)
    target_link_libraries(test_ds53_l21_fused_prune PRIVATE banz_f1 pthread ${CMAKE_DL_LIBS})
    target_compile_features(test_ds53_l21_fused_prune PRIVATE cxx_std_20)
    target_compile_options(test_ds53_l21_fused_prune PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    foreach(what rule take rows bind)
        add_test(NAME ds53_l21_${what} COMMAND test_ds53_l21_fused_prune ${what})
        set_tests_properties(ds53_l21_${what} PROPERTIES TIMEOUT 300)
    endforeach()
    if(BANZ_TPC_CLANG)
        add_custom_target(ds53_l21_check_elfs DEPENDS "${BANZ_L21_SIM_DIR}/plain.o" "${BANZ_L21_SIM_DIR}/rows4.o" "${BANZ_L21_SIM_DIR}/prune.o")
        add_dependencies(test_ds53_l21_fused_prune ds53_l21_fused_prune_elf ds53_l21_check_elfs)
        add_test(NAME ds53_l21_elf COMMAND test_ds53_l21_fused_prune elf ${BANZ_L21_SIM_DIR}/plain.o ${BANZ_L21_SIM_DIR}/rows4.o ${BANZ_L21_ELF})
        foreach(part spread dense shapes)
            add_test(NAME ds53_l21_sim_${part} COMMAND bash -c
                     ". \"$1/kernels/tests/sim_common.sh\"; sim_require banz_route_rows4_prune_f32; export LD_LIBRARY_PATH=\"$NUMERICS:$LD_LIBRARY_PATH\"; exec \"$2\" sim $5 \"$SIM\" \"$3/rows4.o\" \"$3/prune.o\" \"$4\""
                     ds53_l21_sim ${BANZ_L21_ROOT} $<TARGET_FILE:test_ds53_l21_fused_prune> ${BANZ_L21_SIM_DIR} ${BANZ_L21_ELF} ${part})
            set_tests_properties(ds53_l21_sim_${part} PROPERTIES LABELS sim SKIP_RETURN_CODE 77 TIMEOUT 900)
            if(BANZ_SIM_NUMERICS)  # else NUMERICS from the environment at test time
                set_tests_properties(ds53_l21_sim_${part} PROPERTIES ENVIRONMENT "NUMERICS=${BANZ_SIM_NUMERICS}")
            endif()
        endforeach()
    endif()
endif()
