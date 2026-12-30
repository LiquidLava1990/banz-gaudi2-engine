# The FP8 chains of the DeepSeek V4.1 matrix attention (BANZ_DSV41_MME_ATTN_FP8, core/attention/mme_attn.hpp) with no card:
# engine/tests/test_mme_attn_fp8_parity.cpp. `plan` runs once a switch setting (each is read once a process), `parity` holds
# the BF16 and FP8 answers against an FP64 reference, and the sim entry runs the same op lists on the compiled kernels in
# the vendor TPC simulator (label sim; skipped, exit 77, without BANZ_SIM_NUMERICS or NUMERICS, see
# cmake/sim_kernel_checks.cmake). The quantizers convert with SW_RZ: a numerics library without that rounding mode aborts
# the run. Included from CMakeLists.txt with one line.
if(NOT DEFINED BANZ_BUILD_TESTS OR BANZ_BUILD_TESTS)
    enable_testing()
    set(BANZ_L02_ROOT "${CMAKE_CURRENT_LIST_DIR}/..")
    add_executable(test_mme_attn_fp8_parity ${BANZ_L02_ROOT}/engine/tests/test_mme_attn_fp8_parity.cpp)
    target_include_directories(test_mme_attn_fp8_parity SYSTEM PRIVATE ${BANZ_L02_ROOT}/kernels/tests/flash_rows4)
    target_link_libraries(test_mme_attn_fp8_parity PRIVATE banz_f1 Threads::Threads ${CMAKE_DL_LIBS})
    target_compile_definitions(test_mme_attn_fp8_parity PRIVATE BANZ_SOURCE_DIR="${CMAKE_CURRENT_SOURCE_DIR}")
    target_compile_options(test_mme_attn_fp8_parity PRIVATE -Wall -Wextra -Wpedantic -Werror -O3)

    function(banz_add_fp8_attn_test name what)  # further arguments: the switches
        add_test(NAME ${name} COMMAND test_mme_attn_fp8_parity ${what})
        set_tests_properties(${name} PROPERTIES ENVIRONMENT "${ARGN}" TIMEOUT 900)
    endfunction()
    banz_add_fp8_attn_test(mme_attn_fp8_plan plan BANZ_DSV41_MME_ATTN_FP8=1)
    banz_add_fp8_attn_test(mme_attn_fp8_plan_off plan BANZ_DSV41_MME_ATTN_FP8=0)
    banz_add_fp8_attn_test(mme_attn_fp8_plan_qk_only plan BANZ_DSV41_MME_ATTN_FP8=1 BANZ_DSV41_MME_ATTN_FP8_PV=0)
    banz_add_fp8_attn_test(mme_attn_fp8_plan_colscale_refused plan BANZ_DSV41_MME_ATTN_FP8=1
                           BANZ_DSV41_MME_ATTN_FP8_PV_COLSCALE=1)
    banz_add_fp8_attn_test(mme_attn_fp8_parity parity BANZ_DSV41_MME_ATTN_FP8=1)
    set_tests_properties(mme_attn_fp8_parity PROPERTIES PROCESSORS 8)
    set_tests_properties(mme_attn_fp8_plan_colscale_refused PROPERTIES PASS_REGULAR_EXPRESSION
                         "COLSCALE=1 refused.*mme_attn_fp8 plan: [0-9]+ passed, 0 failed")

    if(BANZ_TPC_CLANG)
        set(BANZ_L02_ELF_DIR "${CMAKE_CURRENT_BINARY_DIR}/mme_attn_fp8_elfs")
        file(MAKE_DIRECTORY "${BANZ_L02_ELF_DIR}")
        set(BANZ_L02_ELFS)
        foreach(kernel banz_dsv4_kv_gather_bf16 banz_mme_dsa_softmax_bf16 banz_mme_prefill_flash_sink_bf16
                banz_dsv4_bf16_to_f8_row)
            add_custom_command(OUTPUT "${BANZ_L02_ELF_DIR}/${kernel}.o"
                COMMAND ${BANZ_TPC_CLANG} -march=gaudi2 -O2 -Wall -Wextra -Werror -I${BANZ_L02_ROOT}/kernels/common
                        -c ${BANZ_L02_ROOT}/kernels/src/${kernel}.c -o ${BANZ_L02_ELF_DIR}/${kernel}.o
                DEPENDS ${BANZ_L02_ROOT}/kernels/src/${kernel}.c VERBATIM)
            list(APPEND BANZ_L02_ELFS "${BANZ_L02_ELF_DIR}/${kernel}.o")
        endforeach()
        add_custom_target(mme_attn_fp8_elfs ALL DEPENDS ${BANZ_L02_ELFS})
        add_dependencies(test_mme_attn_fp8_parity mme_attn_fp8_elfs)
        add_test(NAME mme_attn_fp8_sim COMMAND bash -c
                 ". \"$1/kernels/tests/sim_common.sh\"; sim_require mme_attn_fp8; export LD_LIBRARY_PATH=\"$NUMERICS:$LD_LIBRARY_PATH\"; exec \"$2\" sim \"$SIM\" \"$3\""
                 mme_attn_fp8_sim ${BANZ_L02_ROOT} $<TARGET_FILE:test_mme_attn_fp8_parity> ${BANZ_L02_ELF_DIR})
        set_tests_properties(mme_attn_fp8_sim PROPERTIES LABELS sim SKIP_RETURN_CODE 77 TIMEOUT 3600 PROCESSORS 8)
        if(BANZ_SIM_NUMERICS)  # else NUMERICS from the environment at test time
            set_tests_properties(mme_attn_fp8_sim PROPERTIES ENVIRONMENT "NUMERICS=${BANZ_SIM_NUMERICS}")
        endif()
    endif()
endif()
