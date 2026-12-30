# The expert router of 24 engines as two kernels of under 64 KB each (kernels/tpc/core_moe_route_24tpc_part1.c, _part2.c,
# BANZ_CORE_MOE_ONCARD_ROUTE) and the direct decode step under few doorbells (tools/banz_dsv41_multistep.hpp LiveLane,
# BANZ_CORE_MULTISTEP_CHAIN=1), with no card: engine/tests/test_dsv41_router2k_flat.cpp. The sim entries run the compiled
# kernels in the vendor TPC simulator (label sim; skipped, exit 77, without BANZ_SIM_NUMERICS or NUMERICS, see
# cmake/sim_kernel_checks.cmake). Included from CMakeLists.txt with one line.
if(BANZ_TPC_CLANG)
    set(BANZ_L14_KERNELS "${CMAKE_CURRENT_LIST_DIR}/../kernels/tpc")
    set(BANZ_L14_ELF_DIR "${CMAKE_CURRENT_BINARY_DIR}/tpc_out")
    file(MAKE_DIRECTORY "${BANZ_L14_ELF_DIR}")
    set(BANZ_L14_ELFS)
    foreach(part core_moe_route_24tpc_part1 core_moe_route_24tpc_part2)
        add_custom_command(OUTPUT "${BANZ_L14_ELF_DIR}/${part}.o"
            COMMAND ${BANZ_TPC_CLANG} -march=gaudi2 -O2 -Wall -Wextra -Werror
                    -c ${BANZ_L14_KERNELS}/${part}.c -o ${BANZ_L14_ELF_DIR}/${part}.o
            DEPENDS ${BANZ_L14_KERNELS}/${part}.c ${BANZ_L14_KERNELS}/core_moe_route_24tpc.h VERBATIM)
        list(APPEND BANZ_L14_ELFS "${BANZ_L14_ELF_DIR}/${part}.o")
    endforeach()
    add_custom_target(core_moe_route_24tpc_elfs ALL DEPENDS ${BANZ_L14_ELFS})
endif()

if(NOT DEFINED BANZ_BUILD_TESTS OR BANZ_BUILD_TESTS)
    enable_testing()
    set(BANZ_L14_ROOT "${CMAKE_CURRENT_LIST_DIR}/..")
    add_executable(test_dsv41_router2k_flat ${BANZ_L14_ROOT}/engine/tests/test_dsv41_router2k_flat.cpp)
    target_include_directories(test_dsv41_router2k_flat PRIVATE ${BANZ_L14_ROOT}/tools)
    target_include_directories(test_dsv41_router2k_flat SYSTEM PRIVATE ${BANZ_L14_ROOT}/kernels/tests/flash_rows4)
    target_link_libraries(test_dsv41_router2k_flat PRIVATE banz_f1 pthread ${CMAKE_DL_LIBS})
    target_compile_features(test_dsv41_router2k_flat PRIVATE cxx_std_20)
    target_compile_options(test_dsv41_router2k_flat PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    foreach(what router flat failures)
        add_test(NAME dsv41_router2k_flat_${what} COMMAND test_dsv41_router2k_flat ${what})
        set_tests_properties(dsv41_router2k_flat_${what} PROPERTIES TIMEOUT 600)
    endforeach()
    add_test(NAME dsv41_router2k_flat_switch_unset COMMAND ${CMAKE_COMMAND} -E env --unset=BANZ_CORE_MULTISTEP_CHAIN
             $<TARGET_FILE:test_dsv41_router2k_flat> switch)
    foreach(value 0 1 4)
        add_test(NAME dsv41_router2k_flat_switch_${value} COMMAND test_dsv41_router2k_flat switch)
        set_tests_properties(dsv41_router2k_flat_switch_${value} PROPERTIES ENVIRONMENT "BANZ_CORE_MULTISTEP_CHAIN=${value}")
    endforeach()

    if(BANZ_TPC_CLANG)
        add_dependencies(test_dsv41_router2k_flat core_moe_route_24tpc_elfs)
        add_test(NAME dsv41_router2k_flat_elfs COMMAND test_dsv41_router2k_flat elfs ${BANZ_L14_ELF_DIR})
        foreach(shard RANGE 7)
            add_test(NAME dsv41_router2k_flat_sim_${shard} COMMAND bash -c
                     ". \"$1/kernels/tests/sim_common.sh\"; sim_require core_moe_route_24tpc; export LD_LIBRARY_PATH=\"$NUMERICS:$LD_LIBRARY_PATH\"; exec \"$2\" sim \"$SIM\" \"$3\" \"$4\" 8"
                     dsv41_router2k_flat_sim ${BANZ_L14_ROOT} $<TARGET_FILE:test_dsv41_router2k_flat> ${BANZ_L14_ELF_DIR} ${shard})
            set_tests_properties(dsv41_router2k_flat_sim_${shard} PROPERTIES LABELS sim SKIP_RETURN_CODE 77 TIMEOUT 1800)
            if(BANZ_SIM_NUMERICS)  # else NUMERICS from the environment at test time
                set_tests_properties(dsv41_router2k_flat_sim_${shard} PROPERTIES ENVIRONMENT "NUMERICS=${BANZ_SIM_NUMERICS}")
            endif()
        endforeach()
    endif()
endif()
