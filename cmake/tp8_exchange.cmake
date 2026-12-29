# TP8 seat: the core exchange probe (all-reduce and all-gather over 2 to 8 cards, bytes compared, calls timed). Kept
# out of banz_f1, so the library and both runners keep their bytes. Included from CMakeLists.txt by its owner (one line).
add_library(banz_core_xprobe STATIC engine/src/core/exchange_probe.cpp)
target_link_libraries(banz_core_xprobe PUBLIC banz_f1)
target_compile_options(banz_core_xprobe PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)

# Card program, started by the coordinator only (core/tp8_exchange_card.sh).
add_executable(banz_core_exchange_probe tools/banz_core_exchange_probe.cpp)
target_link_libraries(banz_core_exchange_probe PRIVATE banz_core_xprobe pthread)
target_compile_options(banz_core_exchange_probe PRIVATE -Wall -Wextra -Werror -O2)

if(BANZ_BUILD_TESTS)
    add_executable(test_core_exchange_probe engine/tests/test_core_exchange_probe.cpp)
    target_link_libraries(test_core_exchange_probe PRIVATE banz_core_xprobe pthread)
    target_compile_options(test_core_exchange_probe PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME test_core_exchange_probe COMMAND test_core_exchange_probe)
endif()

# Pack view (banz/load/pack_view.hpp): a 4 card pack read by 8 cards, switch BANZ_CORE_PACK_VIEW=1, off by default.
target_sources(banz_f1 PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/engine/src/load/pack_view.cpp)
if(BANZ_BUILD_TESTS)
    add_executable(test_pack_view engine/tests/test_pack_view.cpp)
    target_link_libraries(test_pack_view PRIVATE banz_f1)
    target_compile_options(test_pack_view PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME test_pack_view COMMAND test_pack_view)
endif()

# Rank order FP32 sum over 2 to 8 ranks (kernels/src/banz_fp32_sumw_ordered.c): its simulator check and control as
# CTests labelled "sim", skipped loudly (77) without the numerics library, as cmake/sim_kernel_checks.cmake does.
set(BANZ_SIM_NUMERICS "$ENV{BANZ_SIM_NUMERICS}" CACHE PATH "folder with the TPC simulator numerics library")
if(NOT DEFINED BANZ_BUILD_TESTS OR BANZ_BUILD_TESTS)
    foreach(kind sumw control)
        set(work "${CMAKE_CURRENT_BINARY_DIR}/kernel_sim/fp32_sumw_sim_${kind}")
        file(MAKE_DIRECTORY "${work}")
        add_test(NAME fp32_sumw_sim_${kind} COMMAND bash
                 "${CMAKE_CURRENT_SOURCE_DIR}/kernels/tests/fp32_sumw/sim_check.sh" ${kind} WORKING_DIRECTORY "${work}")
        set_tests_properties(fp32_sumw_sim_${kind} PROPERTIES LABELS sim SKIP_RETURN_CODE 77 TIMEOUT 3600)
        if(BANZ_SIM_NUMERICS)
            set_tests_properties(fp32_sumw_sim_${kind} PROPERTIES ENVIRONMENT "NUMERICS=${BANZ_SIM_NUMERICS};JOBS=8")
        endif()
    endforeach()
endif()
