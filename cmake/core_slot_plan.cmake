# One expert slot planner for every model (tests/test_core_slot_plan.cpp): its callers give what the frozen planners gave.
# Included from CMakeLists.txt with one include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/core_slot_plan.cmake) line.
if(BANZ_BUILD_TESTS)
    add_executable(test_core_slot_plan ${CMAKE_CURRENT_LIST_DIR}/../tests/test_core_slot_plan.cpp)
    target_include_directories(test_core_slot_plan PRIVATE ${CMAKE_CURRENT_LIST_DIR}/../tools)
    target_link_libraries(test_core_slot_plan PRIVATE banz_f1 pthread)
    target_compile_options(test_core_slot_plan PRIVATE -O2 -march=native -Wall -Wextra -Werror
                           $<$<CXX_COMPILER_ID:GNU>:-Wno-maybe-uninitialized>)
    add_test(NAME core_slot_plan COMMAND test_core_slot_plan)
endif()
