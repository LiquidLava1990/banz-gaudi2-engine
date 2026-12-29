# Core admission of a block to a one-submission chain (banz/core/chain/signal_slots.hpp, single_chain_admit.hpp)
# and the row meta block of the decode attention kernels (banz/core/attention/row_meta.hpp): host test of the rules
# and of their use in the model files. Included from CMakeLists.txt with one include line.
if(NOT DEFINED BANZ_BUILD_TESTS OR BANZ_BUILD_TESTS)
    enable_testing()
    add_executable(test_core_chain_join ${CMAKE_CURRENT_LIST_DIR}/../engine/tests/test_core_chain_join.cpp)
    target_include_directories(test_core_chain_join PRIVATE ${CMAKE_CURRENT_LIST_DIR}/../engine/include)
    target_compile_features(test_core_chain_join PRIVATE cxx_std_20)
    target_compile_options(test_core_chain_join PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME core_chain_join COMMAND test_core_chain_join ${CMAKE_CURRENT_LIST_DIR}/..)
endif()
