# Stage 1 shape of the many row expert loop (tests/test_core_stage1_shape.cpp): the key a prepared stage 1 image is
# reused by. Header only, no library. Included from CMakeLists.txt with one
# include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/core_stage1_shape.cmake) line.
if(BANZ_BUILD_TESTS)
    add_executable(test_core_stage1_shape ${CMAKE_CURRENT_LIST_DIR}/../tests/test_core_stage1_shape.cpp)
    target_include_directories(test_core_stage1_shape PRIVATE ${CMAKE_CURRENT_LIST_DIR}/../engine/include)
    target_compile_options(test_core_stage1_shape PRIVATE -O2 -march=native -Wall -Wextra -Werror)
    add_test(NAME core_stage1_shape COMMAND test_core_stage1_shape)
endif()
