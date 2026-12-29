# Core launch fusions (engine/include/banz/core/step_fusions.hpp): the norms around a block, the head norm and turn and the
# output gate of a layer in fewer vector launches (BANZ_CORE_FUSE_LAUNCHES, off by default). In libbanz_f1, with its test.
# Included from CMakeLists.txt with one include(...core_step_fusions.cmake) line.
target_sources(banz_f1 PRIVATE ${CMAKE_CURRENT_LIST_DIR}/../engine/src/core/step_fusions.cpp)

if(BANZ_BUILD_TESTS)
    add_executable(test_core_step_fusions ${CMAKE_CURRENT_LIST_DIR}/../engine/tests/test_core_step_fusions.cpp)
    target_link_libraries(test_core_step_fusions PRIVATE banz_f1)
    target_compile_options(test_core_step_fusions PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME core_step_fusions COMMAND test_core_step_fusions ${CMAKE_CURRENT_LIST_DIR}/../engine/tests/data
             ${CMAKE_CURRENT_LIST_DIR}/../models)
endif()
