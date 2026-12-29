# Second holder of the busiest experts (tests/test_core_holder_plan.cpp): fixed copy list and the whole expert choice.
# Included from CMakeLists.txt with one include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/core_holder_plan.cmake) line.
if(BANZ_BUILD_TESTS)
    add_executable(test_core_holder_plan ${CMAKE_CURRENT_LIST_DIR}/../tests/test_core_holder_plan.cpp)
    target_link_libraries(test_core_holder_plan PRIVATE banz_f1 pthread)
    target_compile_options(test_core_holder_plan PRIVATE -O2 -march=native -Wall -Wextra -Werror
                           $<$<CXX_COMPILER_ID:GNU>:-Wno-maybe-uninitialized>)
    add_test(NAME core_holder_plan COMMAND test_core_holder_plan)
endif()
