# Core host sum of the cards' parts (engine/include/banz/core/exchange_host_sum.hpp): header only, its host test
# here, its simulator check against banz_roce_reduce_bf16 and banz_fp32_sumw_ordered in kernels/tests/host_sum.
# Included from CMakeLists.txt with one include line.
if(BANZ_BUILD_TESTS)
    add_executable(test_core_host_sum ${CMAKE_CURRENT_LIST_DIR}/../engine/tests/test_core_host_sum.cpp)
    target_include_directories(test_core_host_sum PRIVATE ${CMAKE_CURRENT_LIST_DIR}/../engine/include)
    target_compile_options(test_core_host_sum PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME core_host_sum COMMAND test_core_host_sum)
    foreach(kind equal control)
        set(work "${CMAKE_CURRENT_BINARY_DIR}/kernel_sim/host_sum_sim_${kind}")
        file(MAKE_DIRECTORY "${work}")
        add_test(NAME host_sum_sim_${kind} COMMAND bash
                 "${CMAKE_CURRENT_LIST_DIR}/../kernels/tests/host_sum/sim_check.sh" ${kind} WORKING_DIRECTORY "${work}")
        set_tests_properties(host_sum_sim_${kind} PROPERTIES LABELS sim SKIP_RETURN_CODE 77 TIMEOUT 3600)
        if(BANZ_SIM_NUMERICS)
            set_tests_properties(host_sum_sim_${kind} PROPERTIES ENVIRONMENT "NUMERICS=${BANZ_SIM_NUMERICS};JOBS=8")
        endif()
    endforeach()
endif()
