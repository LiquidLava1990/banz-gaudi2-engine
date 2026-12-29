# Core chain home (engine/include/banz/launch_port.hpp, LaunchPort::chain_home): every kept chain goes back to a home,
# never through a raw pointer to the port that prepared it; the host test of the route's stage port. Included from
# CMakeLists.txt with one include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/core_chain_home.cmake) line.
if(BANZ_BUILD_TESTS)
    add_executable(test_core_chain_home ${CMAKE_CURRENT_LIST_DIR}/../engine/tests/test_core_chain_home.cpp)
    target_link_libraries(test_core_chain_home PRIVATE banz_f1)
    target_compile_options(test_core_chain_home PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME core_chain_home COMMAND test_core_chain_home ${CMAKE_CURRENT_LIST_DIR}/..)
endif()
