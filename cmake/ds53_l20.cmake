# The matrix key index over 4 bit key pages (BANZ_DSV41_KV_QUANT=1 beside BANZ_DSV41_MME_IDX=1), no card:
# engine/tests/test_ds53_l20_kvq_mme_idx.cpp. The sim entries (label sim) run the engine's own ops through the compiled
# kernels in the vendor TPC simulator, BF16 blocks against 4 bit pages of the same keys, a CTest entry a case; skipped,
# exit 77, without BANZ_SIM_NUMERICS or NUMERICS (cmake/sim_kernel_checks.cmake). Included from CMakeLists.txt with one line.
if(NOT DEFINED BANZ_BUILD_TESTS OR BANZ_BUILD_TESTS)
    enable_testing()
    get_filename_component(BANZ_L20_ROOT "${CMAKE_CURRENT_LIST_DIR}/.." ABSOLUTE)
    add_executable(test_ds53_l20_kvq_mme_idx ${BANZ_L20_ROOT}/engine/tests/test_ds53_l20_kvq_mme_idx.cpp)
    target_include_directories(test_ds53_l20_kvq_mme_idx SYSTEM PRIVATE ${BANZ_L20_ROOT}/kernels/tests/flash_rows4)
    target_link_libraries(test_ds53_l20_kvq_mme_idx PRIVATE banz_f1 pthread ${CMAKE_DL_LIBS})
    target_compile_features(test_ds53_l20_kvq_mme_idx PRIVATE cxx_std_20)
    target_compile_options(test_ds53_l20_kvq_mme_idx PRIVATE -Wall -Wextra -Wpedantic -Werror -O3)
    add_test(NAME ds53_l20_rules COMMAND test_ds53_l20_kvq_mme_idx rules ${BANZ_L20_ROOT})

    if(BANZ_TPC_CLANG)
        # The kernels as they are in the tree, for the simulator alone (never the deployed files).
        set(BANZ_L20_ELFS "${CMAKE_CURRENT_BINARY_DIR}/l20_sim")
        set(BANZ_L20_KERNELS "${BANZ_L20_ROOT}/kernels")
        set(outputs)
        file(MAKE_DIRECTORY "${BANZ_L20_ELFS}")
        foreach(kernel banz_dsv41_idx_q_to_f8 banz_dsv41_idx_k_gather_fp4 banz_dsv41_idx_k_gather_bf16
                       banz_dsv41_idx_mme_reduce_f32 banz_dsv41_idx_mme_reduce_bf16)
            add_custom_command(OUTPUT "${BANZ_L20_ELFS}/${kernel}.o"
                COMMAND ${BANZ_TPC_CLANG} -march=gaudi2 -O2 -Wall -Wextra -Werror -I${BANZ_L20_KERNELS}/src
                        -I${BANZ_L20_KERNELS}/common -c ${BANZ_L20_KERNELS}/src/${kernel}.c -o ${BANZ_L20_ELFS}/${kernel}.o
                DEPENDS ${BANZ_L20_KERNELS}/src/${kernel}.c ${BANZ_L20_KERNELS}/src/banz_dsv41_idx_k_gather_bf16.c
                        ${BANZ_L20_KERNELS}/common/core_kv_fp4.h ${BANZ_L20_KERNELS}/common/banz_dsv41_kv_fp4.h
                        ${BANZ_L20_KERNELS}/common/banz_e2m1.h ${BANZ_L20_KERNELS}/common/tpc_math_safe.h VERBATIM)
            list(APPEND outputs "${BANZ_L20_ELFS}/${kernel}.o")
        endforeach()
        add_custom_target(ds53_l20_elfs DEPENDS ${outputs})
        add_dependencies(test_ds53_l20_kvq_mme_idx ds53_l20_elfs)
        # `list` of the test names the cases; a control changes one stored key, which must show.
        set(cases fp8_r2_300_64_one fp8_r1_300_64_pool fp8_r2_9000_128_pool fp8_r1_26000_64_pool fp8_r2_60000_64_one
            fp8_cl_700_64_one fp8_cl_30000_128_pool
            bf16_r2_300_64_one bf16_r1_9000_128_pool bf16_r1_26000_64_one bf16_r2_5000_128_mix bf16_r1_7000_192_mix
            bf16_cl_30000_64_pool
            dd_r2_300_6_one dd_r1_20000_6_pool dd_r2_9000_24_mix dd_r1_5000_12_mix dd_cl_30000_6_pool dd_cl_6000_12_mix
            fp8_r2_300_64_one:control fp8_cl_700_64_one:control bf16_r2_300_64_one:control dd_r2_300_6_one:control
            fp8_r2_9000_128_pool:barriers)
        foreach(entry IN LISTS cases)
            string(REPLACE ":" ";" parts "${entry}")
            list(GET parts 0 case)
            string(REPLACE ":" "_" name "ds53_l20_sim_${entry}")
            set(control)
            if(entry MATCHES ":control$")
                set(control control)
            endif()
            add_test(NAME ${name} COMMAND bash -c
                     ". \"$1/kernels/tests/sim_common.sh\"; sim_require \"$4\"; export LD_LIBRARY_PATH=\"$NUMERICS:$LD_LIBRARY_PATH\"; exec \"$2\" sim \"$SIM\" \"$3\" \"$4\" $5"
                     ${name} ${BANZ_L20_ROOT} $<TARGET_FILE:test_ds53_l20_kvq_mme_idx> ${BANZ_L20_ELFS} ${case} ${control})
            set(environment)
            if(BANZ_SIM_NUMERICS)  # else NUMERICS from the environment at test time
                list(APPEND environment "NUMERICS=${BANZ_SIM_NUMERICS}")
            endif()
            if(entry MATCHES ":barriers$")  # the chains that wait on whole engines, not on slots
                list(APPEND environment "BANZ_DSV41_MME_IDX_EXPLICIT_SOB=0")
            endif()
            set_tests_properties(${name} PROPERTIES LABELS sim SKIP_RETURN_CODE 77 TIMEOUT 900 ENVIRONMENT "${environment}")
        endforeach()
    endif()
endif()
