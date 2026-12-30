# DeepSeek V4.1 decode under one doorbell (tools/banz_dsv41_multistep.hpp, BANZ_CORE_MULTISTEP_CHAIN, off by default): host
# test on a functional simulator of the compute queue. Included from CMakeLists.txt with one include line.
if(NOT DEFINED BANZ_BUILD_TESTS OR BANZ_BUILD_TESTS)
    enable_testing()
    add_executable(test_dsv41_multistep_chain ${CMAKE_CURRENT_LIST_DIR}/../engine/tests/test_dsv41_multistep_chain.cpp)
    target_include_directories(test_dsv41_multistep_chain PRIVATE ${CMAKE_CURRENT_LIST_DIR}/../tools)
    target_link_libraries(test_dsv41_multistep_chain PRIVATE banz_f1 pthread)
    target_compile_features(test_dsv41_multistep_chain PRIVATE cxx_std_20)
    target_compile_options(test_dsv41_multistep_chain PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME test_dsv41_multistep_chain COMMAND test_dsv41_multistep_chain)
endif()
