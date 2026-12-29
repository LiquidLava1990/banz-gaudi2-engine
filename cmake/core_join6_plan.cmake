# One program for the few row ping pong loop (engine/include/banz/core/experts/join6_plan.hpp) on a made up shape.
# Included from CMakeLists.txt with one include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/core_join6_plan.cmake) line.
if(BANZ_BUILD_TESTS)
    add_executable(test_core_join6_plan ${CMAKE_CURRENT_LIST_DIR}/../tests/test_core_join6_plan.cpp)
    target_link_libraries(test_core_join6_plan PRIVATE banz_f1)
    target_compile_options(test_core_join6_plan PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME core_join6_plan COMMAND test_core_join6_plan)
endif()
