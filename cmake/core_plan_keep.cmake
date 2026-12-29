# Core keep rule of prepared prompt attention plans (oldest stamp goes first) and the SRAM window room: host test
# (banz/core/attention/plan_keep.hpp). Included from CMakeLists.txt with one include line.
if(NOT DEFINED BANZ_BUILD_TESTS OR BANZ_BUILD_TESTS)
    add_executable(test_core_plan_keep ${CMAKE_CURRENT_LIST_DIR}/../engine/tests/test_core_plan_keep.cpp)
    target_link_libraries(test_core_plan_keep PRIVATE banz_f1)
    target_compile_options(test_core_plan_keep PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME core_plan_keep COMMAND test_core_plan_keep)
endif()
