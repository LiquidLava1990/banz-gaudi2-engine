# The two stream kernels in the vendor TPC simulator (kernels/tests/stream_mix/sim_check.sh) as CTests. They run when
# the simulator's numerics folder is given (BANZ_SIM_NUMERICS at configure, or NUMERICS in the environment at test time)
# and the image has tpc-clang and libtpcsim_shared.so; else each prints "STREAM_MIX_SIM SKIPPED: <reason>" and CTest
# lists it as skipped (exit 77), never as passed. Included from CMakeLists.txt after qwen4_selftest.cmake.
set(BANZ_SIM_NUMERICS "$ENV{BANZ_SIM_NUMERICS}" CACHE PATH "folder with the TPC simulator numerics library")
if(NOT DEFINED BANZ_BUILD_TESTS OR BANZ_BUILD_TESTS)
    enable_testing()
    set(_banz_stream_mix "${CMAKE_CURRENT_SOURCE_DIR}/kernels/tests/stream_mix/sim_check.sh")
    foreach(kind gated_mean add_norm control)
        set(_work "${CMAKE_CURRENT_BINARY_DIR}/stream_mix_sim/${kind}")
        file(MAKE_DIRECTORY "${_work}")
        add_test(NAME stream_mix_sim_${kind} COMMAND bash "${_banz_stream_mix}" ${kind} WORKING_DIRECTORY "${_work}")
        set_tests_properties(stream_mix_sim_${kind} PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 3600)
        if(BANZ_SIM_NUMERICS)  # else NUMERICS from the environment at test time
            set_tests_properties(stream_mix_sim_${kind} PROPERTIES ENVIRONMENT "NUMERICS=${BANZ_SIM_NUMERICS}")
        endif()
    endforeach()
    # Without the library the check must skip loudly: exit 77 and the SKIPPED line, not a silent pass.
    add_test(NAME stream_mix_sim_skips_loudly COMMAND bash -c
             "out=$(NUMERICS=/nonexistent bash '${_banz_stream_mix}' control 2>&1); rc=$?; echo \"$out\"; \
[ \"$rc\" -eq 77 ] && grep -q '^STREAM_MIX_SIM SKIPPED: ' <<< \"$out\"")
endif()
