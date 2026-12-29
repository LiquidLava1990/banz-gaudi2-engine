# State of a hybrid model in the core: the layer list (banz/core/layer_list.hpp), a chat's recurrent state
# (banz/core/state/chat_state.hpp) and the store of its checkpoints (banz/core/state/checkpoint_store.hpp): host tests.
# Included from CMakeLists.txt with one include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/core_state.cmake) line.
if(NOT DEFINED BANZ_BUILD_TESTS OR BANZ_BUILD_TESTS)
    enable_testing()
    foreach(t core_checkpoint_store core_hybrid_state)
        add_executable(test_${t} ${CMAKE_CURRENT_LIST_DIR}/../engine/tests/test_${t}.cpp)
        target_link_libraries(test_${t} PRIVATE banz_f1)
        target_compile_options(test_${t} PRIVATE -Wall -Wextra -Werror -O2)
        add_test(NAME ${t} COMMAND test_${t} ${CMAKE_CURRENT_LIST_DIR}/..)
    endforeach()
endif()
