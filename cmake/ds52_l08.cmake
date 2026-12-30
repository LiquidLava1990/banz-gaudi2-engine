# DSpine2-b8 drafter, host side: the capture, index list, phase and verify contracts, the real pack against the stage
# runner, and the two older host tests of the drafter. All need the drafter compiled in (BANZ_CORE_DSPINE2=1).
if(BANZ_BUILD_TESTS)
    set(BANZ_DSPINE2_PACK_DIR "" CACHE PATH "DSpine2 TP4 pack for the offline pack test")
    set(BANZ_DSPINE2_CHECKPOINT_DIR "" CACHE PATH "DSpine2 checkpoint, its index lists the tensor names")
    # The wire plan the stage runner test is checked against stays with its desk, not in this tree.
    find_path(BANZ_DSPINE2_WIRE_PLAN_DIR w36b_dspine2_pack_and_wire_plan.hpp NO_DEFAULT_PATH PATHS
        "${CMAKE_CURRENT_SOURCE_DIR}/../desks/w37_stage/w36_b" "${CMAKE_CURRENT_SOURCE_DIR}/../../desks/w37_stage/w36_b")

    function(banz_dspine2_test name)
        add_executable(${name} engine/tests/${name}.cpp)
        target_include_directories(${name} PRIVATE engine/include engine/include/banz/core/drafts)
        target_compile_definitions(${name} PRIVATE BANZ_CORE_DSPINE2=1)
        target_compile_options(${name} PRIVATE -std=c++20 -Wall -Wextra -Wpedantic -Werror -O2 -UNDEBUG)
    endfunction()

    banz_dspine2_test(test_dspine2_offline_parity)
    target_link_libraries(test_dspine2_offline_parity PRIVATE banz_f1 pthread)
    # tools/banz_dsv41_dspine2_committed.hpp compares a member with <, which gcc 13 takes for a missing template keyword.
    target_compile_options(test_dspine2_offline_parity PRIVATE -Wno-missing-template-keyword)
    add_test(NAME dspine2_offline_parity COMMAND test_dspine2_offline_parity contracts)
    if(BANZ_DSPINE2_PACK_DIR)
        add_test(NAME dspine2_offline_parity_pack COMMAND test_dspine2_offline_parity pack ${BANZ_DSPINE2_PACK_DIR})
        set_tests_properties(dspine2_offline_parity_pack PROPERTIES SKIP_RETURN_CODE 77)
    endif()

    banz_dspine2_test(test_w38_dspine2_runtime)
    add_test(NAME w38_dspine2_runtime COMMAND test_w38_dspine2_runtime ${CMAKE_CURRENT_BINARY_DIR}/w38_dspine2_scratch)

    if(BANZ_DSPINE2_WIRE_PLAN_DIR AND EXISTS "${BANZ_DSPINE2_CHECKPOINT_DIR}/model.safetensors.index.json")
        banz_dspine2_test(test_dspine2_stage_runner)
        target_include_directories(test_dspine2_stage_runner PRIVATE ${BANZ_DSPINE2_WIRE_PLAN_DIR})
        add_test(NAME dspine2_stage_runner COMMAND test_dspine2_stage_runner ${BANZ_DSPINE2_CHECKPOINT_DIR}/model.safetensors.index.json)
    else()
        message(STATUS "test_dspine2_stage_runner left out: no wire plan header or checkpoint index")
    endif()
endif()
