# Branched verify trees out of the DSpark drafter's rows (engine/include/banz/core/drafts/dspark_branch_tree.hpp): host
# tests. Included from CMakeLists.txt with one include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/ds52_l07.cmake) line.
if(BANZ_BUILD_TESTS)
    add_executable(test_dspark_branch_tree ${CMAKE_CURRENT_LIST_DIR}/../engine/tests/test_dspark_branch_tree.cpp)
    target_include_directories(test_dspark_branch_tree PRIVATE ${CMAKE_CURRENT_LIST_DIR}/../tests)
    target_link_libraries(test_dspark_branch_tree PRIVATE banz_f1)
    target_compile_options(test_dspark_branch_tree PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    foreach(part rules parity model)
        add_test(NAME core_dspark_branch_tree_${part} COMMAND test_dspark_branch_tree ${part})
    endforeach()
    # The direct chain itself (direct_chain_tree.hpp) through the block draft sidecar's verify: nothing else runs it.
    add_executable(test_direct_chain_verify ${CMAKE_CURRENT_LIST_DIR}/../engine/tests/test_w38_dspine2_runtime.cpp)
    target_include_directories(test_direct_chain_verify PRIVATE ${CMAKE_CURRENT_LIST_DIR}/../engine/include/banz/core/drafts)
    target_link_libraries(test_direct_chain_verify PRIVATE banz_f1)
    target_compile_options(test_direct_chain_verify PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME core_direct_chain_verify COMMAND test_direct_chain_verify ${CMAKE_CURRENT_BINARY_DIR}/direct_chain_verify_files)
endif()
