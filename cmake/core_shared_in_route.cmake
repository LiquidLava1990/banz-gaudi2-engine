# The shared expert in the route wait (engine/include/banz/core/experts/shared_in_route.hpp, header only): its test.
# Included from CMakeLists.txt with one include(...core_shared_in_route.cmake) line.
if(BANZ_BUILD_TESTS)
    add_executable(test_core_shared_in_route ${CMAKE_CURRENT_LIST_DIR}/../engine/tests/test_core_shared_in_route.cpp)
    target_include_directories(test_core_shared_in_route PRIVATE ${CMAKE_CURRENT_LIST_DIR}/../tools)
    target_link_libraries(test_core_shared_in_route PRIVATE banz_f1 pthread)
    target_compile_options(test_core_shared_in_route PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME core_shared_in_route COMMAND test_core_shared_in_route)
endif()
