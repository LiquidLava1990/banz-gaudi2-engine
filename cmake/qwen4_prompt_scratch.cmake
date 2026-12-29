# The Qwen4 prompt scratch region's size from the grouped MoE and WY GDN plans (tools/test_qwen4_prompt_scratch.cpp).
# Included from CMakeLists.txt with one include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/qwen4_prompt_scratch.cmake) line.
if(BANZ_BUILD_TESTS)
    add_executable(test_qwen4_prompt_scratch ${CMAKE_CURRENT_LIST_DIR}/../tools/test_qwen4_prompt_scratch.cpp)
    target_include_directories(test_qwen4_prompt_scratch PRIVATE ${CMAKE_CURRENT_LIST_DIR}/../tools)
    target_link_libraries(test_qwen4_prompt_scratch PRIVATE banz_f1 pthread)
    target_compile_options(test_qwen4_prompt_scratch PRIVATE -O2 -march=native -Wall -Wextra -Werror
                           $<$<CXX_COMPILER_ID:GNU>:-Wno-maybe-uninitialized>)
    add_test(NAME qwen4_prompt_scratch COMMAND test_qwen4_prompt_scratch)
endif()
