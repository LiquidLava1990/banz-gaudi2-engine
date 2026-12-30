# Tail pruning of the expert router's picks (kernels/src/banz_dsv4_router_prune_f32.c, BANZ_DSV41_MOE_TAIL_PRUNE_CUMPROB and
# BANZ_DSV41_MOE_MIN_TOPK) and the key indexer's smaller top-k (BANZ_DSV41_DSA_TOPK), with no card:
# engine/tests/test_ds52_l17_prune_topk.cpp. The sim entry runs the compiled kernels in the vendor TPC simulator (label sim;
# skipped, exit 77, without BANZ_SIM_NUMERICS or NUMERICS, see cmake/sim_kernel_checks.cmake). Included from
# CMakeLists.txt with one line.
if(BANZ_TPC_CLANG)
    set(BANZ_L17_SRC "${CMAKE_CURRENT_LIST_DIR}/../kernels")
    set(BANZ_L17_ELF_DIR "${CMAKE_CURRENT_BINARY_DIR}/tpc_out")
    set(BANZ_L17_ELF "${BANZ_L17_ELF_DIR}/banz_dsv4_router_prune_f32.o")
    file(MAKE_DIRECTORY "${BANZ_L17_ELF_DIR}")
    add_custom_command(OUTPUT "${BANZ_L17_ELF}"
        COMMAND ${BANZ_TPC_CLANG} -march=gaudi2 -O2 -Wall -Wextra -Werror -I${BANZ_L17_SRC}/src -I${BANZ_L17_SRC}/common
                -c ${BANZ_L17_SRC}/src/banz_dsv4_router_prune_f32.c -o ${BANZ_L17_ELF}
        DEPENDS ${BANZ_L17_SRC}/src/banz_dsv4_router_prune_f32.c ${BANZ_L17_SRC}/common/banz_dsv4_lanes.h
                ${BANZ_L17_SRC}/common/banz_lanes.h ${BANZ_L17_SRC}/common/tpc_math_safe.h VERBATIM)
    add_custom_target(ds52_l17_router_prune_elf ALL DEPENDS "${BANZ_L17_ELF}")
    # The shipped select kernel, unchanged, for the simulator check of its top 256 and 384 (never the deployed file).
    set(BANZ_L17_SELECT_ELF "${CMAKE_CURRENT_BINARY_DIR}/l17_sim/banz_dsv41_idx_select_bf16.o")
    file(MAKE_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/l17_sim")
    add_custom_command(OUTPUT "${BANZ_L17_SELECT_ELF}"
        COMMAND ${BANZ_TPC_CLANG} -march=gaudi2 -O2 -Wall -Wextra -Werror -I${BANZ_L17_SRC}/src -I${BANZ_L17_SRC}/common
                -c ${BANZ_L17_SRC}/src/banz_dsv41_idx_select_bf16.c -o ${BANZ_L17_SELECT_ELF}
        DEPENDS ${BANZ_L17_SRC}/src/banz_dsv41_idx_select_bf16.c ${BANZ_L17_SRC}/common/banz_dsv4_lanes.h VERBATIM)
endif()

if(NOT DEFINED BANZ_BUILD_TESTS OR BANZ_BUILD_TESTS)
    enable_testing()
    set(BANZ_L17_ROOT "${CMAKE_CURRENT_LIST_DIR}/..")
    add_executable(test_ds52_l17_prune_topk ${BANZ_L17_ROOT}/engine/tests/test_ds52_l17_prune_topk.cpp)
    target_include_directories(test_ds52_l17_prune_topk PRIVATE ${BANZ_L17_ROOT}/tools)
    target_include_directories(test_ds52_l17_prune_topk SYSTEM PRIVATE ${BANZ_L17_ROOT}/kernels/tests/flash_rows4)
    target_link_libraries(test_ds52_l17_prune_topk PRIVATE banz_f1 pthread ${CMAKE_DL_LIBS})
    target_compile_features(test_ds52_l17_prune_topk PRIVATE cxx_std_20)
    target_compile_options(test_ds52_l17_prune_topk PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    foreach(what rule readers picks spec)
        add_test(NAME ds52_l17_${what} COMMAND test_ds52_l17_prune_topk ${what} ${BANZ_L17_ROOT})
        set_tests_properties(ds52_l17_${what} PROPERTIES TIMEOUT 600)
    endforeach()
    # The switches as a process reads them: <keys the indexer keeps> <pruning on or off> <least experts a row>.
    set(BANZ_L17_UNSET --unset=BANZ_DSV41_DSA_TOPK --unset=BANZ_DSV41_MOE_TAIL_PRUNE_CUMPROB --unset=BANZ_DSV41_MOE_MIN_TOPK)
    add_test(NAME ds52_l17_env_unset COMMAND ${CMAKE_COMMAND} -E env ${BANZ_L17_UNSET}
             $<TARGET_FILE:test_ds52_l17_prune_topk> env 512 off 4)
    add_test(NAME ds52_l17_env_bad COMMAND ${CMAKE_COMMAND} -E env BANZ_DSV41_DSA_TOPK=300
             BANZ_DSV41_MOE_TAIL_PRUNE_CUMPROB=0.5 BANZ_DSV41_MOE_MIN_TOPK=9 $<TARGET_FILE:test_ds52_l17_prune_topk> env 512 off 4)
    foreach(keys 256 384 512)
        add_test(NAME ds52_l17_env_${keys} COMMAND ${CMAKE_COMMAND} -E env BANZ_DSV41_DSA_TOPK=${keys}
                 BANZ_DSV41_MOE_TAIL_PRUNE_CUMPROB=0.90 BANZ_DSV41_MOE_MIN_TOPK=3
                 $<TARGET_FILE:test_ds52_l17_prune_topk> env ${keys} on 3)
        add_test(NAME ds52_l17_graph_${keys} COMMAND ${CMAKE_COMMAND} -E env BANZ_DSV41_DSA_TOPK=${keys}
                 $<TARGET_FILE:test_ds52_l17_prune_topk> graph ${BANZ_L17_ROOT} ${keys})
        set_tests_properties(ds52_l17_graph_${keys} PROPERTIES TIMEOUT 600)
    endforeach()

    if(BANZ_TPC_CLANG)
        add_custom_target(ds52_l17_select_elf DEPENDS "${BANZ_L17_SELECT_ELF}")
        add_dependencies(test_ds52_l17_prune_topk ds52_l17_router_prune_elf ds52_l17_select_elf)
        add_test(NAME ds52_l17_elf COMMAND test_ds52_l17_prune_topk elf ${BANZ_L17_ELF})
        add_test(NAME ds52_l17_sim COMMAND bash -c
                 ". \"$1/kernels/tests/sim_common.sh\"; sim_require banz_dsv4_router_prune_f32; export LD_LIBRARY_PATH=\"$NUMERICS:$LD_LIBRARY_PATH\"; exec \"$2\" sim \"$SIM\" \"$3\" \"$4\""
                 ds52_l17_sim ${BANZ_L17_ROOT} $<TARGET_FILE:test_ds52_l17_prune_topk> ${BANZ_L17_ELF} ${BANZ_L17_SELECT_ELF})
        set_tests_properties(ds52_l17_sim PROPERTIES LABELS sim SKIP_RETURN_CODE 77 TIMEOUT 900)
        if(BANZ_SIM_NUMERICS)  # else NUMERICS from the environment at test time
            set_tests_properties(ds52_l17_sim PROPERTIES ENVIRONMENT "NUMERICS=${BANZ_SIM_NUMERICS}")
        endif()
    endif()
endif()
