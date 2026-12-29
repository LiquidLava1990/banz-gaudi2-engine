# Weight windows: the bank plan and order (banz/core/weight_windows.hpp) and its chain ops (banz/window_chain.hpp),
# and the expert part of a prompt piece that uses them (tools/banz_moe_windows.hpp), also inside the shared prompt
# scratch region with the one rule for a piece that could not run as planned (banz/core/piece_run.hpp). moe_call_record
# compares every submit of whole calls on a recording card with the source of the live release.
# Included from CMakeLists.txt with one include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/core_weight_windows.cmake) line.
if(NOT DEFINED BANZ_BUILD_TESTS OR BANZ_BUILD_TESTS)
    enable_testing()
    add_executable(test_core_weight_windows ${CMAKE_CURRENT_LIST_DIR}/../engine/tests/test_core_weight_windows.cpp)
    target_include_directories(test_core_weight_windows PRIVATE ${CMAKE_CURRENT_LIST_DIR}/../engine/include)
    target_compile_features(test_core_weight_windows PRIVATE cxx_std_20)
    add_executable(test_window_chain ${CMAKE_CURRENT_LIST_DIR}/../engine/tests/test_window_chain.cpp)
    target_link_libraries(test_window_chain PRIVATE banz_f1)
    add_executable(test_moe_windows ${CMAKE_CURRENT_LIST_DIR}/../engine/tests/test_moe_windows.cpp)
    target_include_directories(test_moe_windows PRIVATE ${CMAKE_CURRENT_LIST_DIR}/../tools)
    target_link_libraries(test_moe_windows PRIVATE banz_f1)
    add_executable(test_core_piece_run ${CMAKE_CURRENT_LIST_DIR}/../engine/tests/test_core_piece_run.cpp)
    target_include_directories(test_core_piece_run PRIVATE ${CMAKE_CURRENT_LIST_DIR}/../engine/include)
    target_compile_features(test_core_piece_run PRIVATE cxx_std_20)
    add_executable(test_moe_windows_scratch ${CMAKE_CURRENT_LIST_DIR}/../engine/tests/test_moe_windows_scratch.cpp)
    target_include_directories(test_moe_windows_scratch PRIVATE ${CMAKE_CURRENT_LIST_DIR}/../tools)
    target_link_libraries(test_moe_windows_scratch PRIVATE banz_f1 pthread)
    add_executable(test_moe_call_record ${CMAKE_CURRENT_LIST_DIR}/../engine/tests/test_moe_call_record.cpp)
    target_include_directories(test_moe_call_record PRIVATE ${CMAKE_CURRENT_LIST_DIR}/../tools)
    target_link_libraries(test_moe_call_record PRIVATE banz_f1 pthread ${CMAKE_DL_LIBS})
    set_target_properties(test_moe_call_record PROPERTIES ENABLE_EXPORTS ON) # the library finds the recording card in it
    foreach(t test_core_weight_windows test_window_chain test_core_piece_run)
        target_compile_options(${t} PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    endforeach()
    add_test(NAME core_weight_windows COMMAND test_core_weight_windows)
    add_test(NAME window_chain COMMAND test_window_chain)
    add_test(NAME moe_windows COMMAND test_moe_windows)
    add_test(NAME core_piece_run COMMAND test_core_piece_run)
    add_test(NAME moe_windows_scratch COMMAND test_moe_windows_scratch)
    add_test(NAME moe_call_record COMMAND test_moe_call_record)
    # Its reference table, printed again from the commit it names. Skipped where that commit cannot be reached.
    add_test(NAME moe_call_record_reference
             COMMAND bash ${CMAKE_CURRENT_LIST_DIR}/../engine/tests/moe_call_record_reference.sh ${CMAKE_BINARY_DIR})
    set_tests_properties(moe_call_record_reference PROPERTIES SKIP_RETURN_CODE 77 TIMEOUT 1800)
endif()
