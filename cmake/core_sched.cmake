# Core scheduler: the library, its tests and the DeepSeek schedule recorder.
# Joins the main build with one line in CMakeLists.txt (include(cmake/core_sched.cmake)); a lane build can add it
# without that line through -DCMAKE_PROJECT_INCLUDE=<this file>.
set(BANZ_CORE_SCHED_ROOT "${CMAKE_CURRENT_LIST_DIR}/..")
set(BANZ_CORE_SCHED_FLAGS -Wall -Wextra -Wpedantic -Werror -O2)

add_library(banz_core_sched STATIC "${BANZ_CORE_SCHED_ROOT}/engine/src/core/scheduler.cpp")
set_target_properties(banz_core_sched PROPERTIES POSITION_INDEPENDENT_CODE ON)

target_include_directories(banz_core_sched PUBLIC "${BANZ_CORE_SCHED_ROOT}/engine/include")
target_compile_features(banz_core_sched PUBLIC cxx_std_20)
target_compile_options(banz_core_sched PRIVATE ${BANZ_CORE_SCHED_FLAGS})

if(BANZ_BUILD_TESTS)
    enable_testing()
    add_executable(test_core_scheduler "${BANZ_CORE_SCHED_ROOT}/engine/tests/test_core_scheduler.cpp")
    target_link_libraries(test_core_scheduler PRIVATE banz_core_sched)
    target_compile_definitions(test_core_scheduler PRIVATE BANZ_SCHED_SOURCE_DIR="${BANZ_CORE_SCHED_ROOT}")
    target_compile_options(test_core_scheduler PRIVATE ${BANZ_CORE_SCHED_FLAGS})
    add_test(NAME test_core_scheduler COMMAND test_core_scheduler)
    # BANZ_CORE_RW_ORDER: the core read and write order (banz/core/read_write_order.hpp), rule, steps and switch.
    add_executable(test_core_read_write_order "${BANZ_CORE_SCHED_ROOT}/engine/tests/test_core_read_write_order.cpp")
    target_link_libraries(test_core_read_write_order PRIVATE banz_core_sched)
    target_compile_options(test_core_read_write_order PRIVATE ${BANZ_CORE_SCHED_FLAGS})
    add_test(NAME test_core_read_write_order COMMAND test_core_read_write_order "${BANZ_CORE_SCHED_ROOT}")

    add_executable(test_core_scheduler_replay "${BANZ_CORE_SCHED_ROOT}/engine/tests/test_core_scheduler_replay.cpp")
    target_include_directories(test_core_scheduler_replay PRIVATE "${BANZ_CORE_SCHED_ROOT}/engine/tests")
    target_link_libraries(test_core_scheduler_replay PRIVATE banz_core_sched)
    target_compile_options(test_core_scheduler_replay PRIVATE ${BANZ_CORE_SCHED_FLAGS})
    file(GLOB BANZ_SCHED_TRACES "${BANZ_CORE_SCHED_ROOT}/engine/tests/data/sched/*.jsonl")
    add_test(NAME test_core_scheduler_replay COMMAND test_core_scheduler_replay ${BANZ_SCHED_TRACES})

    add_executable(sched_dsv41_trace "${BANZ_CORE_SCHED_ROOT}/tools/sched_dsv41_trace.cpp")
    target_include_directories(sched_dsv41_trace PRIVATE "${BANZ_CORE_SCHED_ROOT}/tools"
                                                         "${BANZ_CORE_SCHED_ROOT}/engine/tests")
    target_link_libraries(sched_dsv41_trace PRIVATE banz_core_sched)
    target_compile_options(sched_dsv41_trace PRIVATE ${BANZ_CORE_SCHED_FLAGS})
    add_test(NAME sched_dsv41_trace_compare COMMAND sched_dsv41_trace --compare 200)
endif()

# BANZ_CORE_SCHED through the DeepSeek serve loop (engine/include/banz/core/serve/sched_switch.hpp): needs banz_f1, so it is added
# once the main build has defined it (at the end of the top directory when this file comes in before it).
function(banz_core_switch_targets)
    if(NOT BANZ_BUILD_TESTS OR NOT TARGET banz_f1 OR TARGET test_dsv41_core_switch)
        return()
    endif()
    add_executable(test_dsv41_core_switch "${BANZ_CORE_SCHED_ROOT}/tools/test_dsv41_core_switch.cpp")
    target_include_directories(test_dsv41_core_switch PRIVATE "${BANZ_CORE_SCHED_ROOT}/tools")
    target_link_libraries(test_dsv41_core_switch PRIVATE banz_f1 banz_core_sched banz_core_kv_pool)
    target_compile_options(test_dsv41_core_switch PRIVATE ${BANZ_CORE_SCHED_FLAGS})
    add_test(NAME test_dsv41_core_switch COMMAND test_dsv41_core_switch)
    # The KV bytes of models/qwen4_35b_a3b.json against the Qwen4 runner's own arena (banz_qwen4_kv_arena.hpp).
    add_executable(test_qwen4_kv_bytes "${BANZ_CORE_SCHED_ROOT}/tools/test_qwen4_kv_bytes.cpp")
    target_include_directories(test_qwen4_kv_bytes PRIVATE "${BANZ_CORE_SCHED_ROOT}/tools")
    target_compile_definitions(test_qwen4_kv_bytes PRIVATE BANZ_SCHED_SOURCE_DIR="${BANZ_CORE_SCHED_ROOT}")
    target_link_libraries(test_qwen4_kv_bytes PRIVATE banz_f1)
    target_compile_options(test_qwen4_kv_bytes PRIVATE ${BANZ_CORE_SCHED_FLAGS})
    add_test(NAME test_qwen4_kv_bytes COMMAND test_qwen4_kv_bytes)
    add_executable(test_qwen4_experts "${BANZ_CORE_SCHED_ROOT}/tools/test_qwen4_experts.cpp")
    target_include_directories(test_qwen4_experts PRIVATE "${BANZ_CORE_SCHED_ROOT}/tools")
    target_link_libraries(test_qwen4_experts PRIVATE banz_f1)
    target_compile_options(test_qwen4_experts PRIVATE -O2 -march=native -Wall -Wextra -Werror)
    add_test(NAME test_qwen4_experts COMMAND test_qwen4_experts)
endfunction()
if(TARGET banz_f1)
    banz_core_switch_targets()
else()
    cmake_language(DEFER DIRECTORY "${CMAKE_SOURCE_DIR}" CALL banz_core_switch_targets)
endif()

if(TARGET banz_f1)
    target_link_libraries(banz_f1 PUBLIC banz_core_sched)
endif()
