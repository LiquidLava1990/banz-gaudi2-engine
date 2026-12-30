# The expert loop's chains from compiled templates (banz/core/experts/compact_ecb_patch.hpp) against the compiler: byte
# parity of every patched launch, the ways back to a compile, and 40 layer timing.
# Included from CMakeLists.txt with one include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/ds52_l04.cmake) line.
if(BANZ_BUILD_TESTS)
    add_executable(test_compact_ecb_patch ${CMAKE_CURRENT_LIST_DIR}/../engine/tests/test_compact_ecb_patch.cpp)
    target_include_directories(test_compact_ecb_patch PRIVATE ${CMAKE_CURRENT_LIST_DIR}/../tools
                                                              ${CMAKE_CURRENT_LIST_DIR}/../engine/tests
                                                              ${CMAKE_CURRENT_LIST_DIR}/../tests)
    target_link_libraries(test_compact_ecb_patch PRIVATE banz_f1 ${CMAKE_DL_LIBS})
    # The recording card answers the driver library's calls from the test program itself.
    set_target_properties(test_compact_ecb_patch PROPERTIES ENABLE_EXPORTS ON)
    target_compile_options(test_compact_ecb_patch PRIVATE -O2 -Wall -Wextra -Wpedantic -Werror)
    add_test(NAME test_compact_ecb_patch COMMAND test_compact_ecb_patch)
    # It measures times: no other test of the same run beside it.
    set_tests_properties(test_compact_ecb_patch PROPERTIES RUN_SERIAL TRUE TIMEOUT 600)
endif()
