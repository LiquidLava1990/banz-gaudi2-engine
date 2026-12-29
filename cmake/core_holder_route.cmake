# Second holder hook (tests/test_core_holder_route.cpp): the list from BANZ_CORE_HOLDER_LIST, the plan from it and the
# router's whole expert routing. Included from CMakeLists.txt with one include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/core_holder_route.cmake) line.
if(BANZ_BUILD_TESTS)
    add_executable(test_core_holder_route ${CMAKE_CURRENT_LIST_DIR}/../tests/test_core_holder_route.cpp)
    target_link_libraries(test_core_holder_route PRIVATE banz_f1 pthread)
    target_include_directories(test_core_holder_route PRIVATE ${CMAKE_CURRENT_LIST_DIR}/../tools)
    target_compile_definitions(test_core_holder_route PRIVATE
                               HOLDER_DATA_DIR="${CMAKE_CURRENT_LIST_DIR}/../tests/data/holder_lists")
    target_compile_options(test_core_holder_route PRIVATE -O2 -march=native -Wall -Wextra -Werror
                           $<$<CXX_COMPILER_ID:GNU>:-Wno-maybe-uninitialized>)
    add_test(NAME core_holder_route COMMAND test_core_holder_route)
endif()
