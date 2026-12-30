# kSob's SRAM receive slots (BANZ_DSV41_ROCE_KSOB_SRAM). Included from CMakeLists.txt by one line.
if(BANZ_BUILD_TESTS)
    # The recording card answers for the driver libraries, so the test exports its own entry points.
    add_executable(test_roce_ksob_sram_slots engine/tests/test_roce_ksob_sram_slots.cpp)
    target_include_directories(test_roce_ksob_sram_slots PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tools)
    target_link_libraries(test_roce_ksob_sram_slots PRIVATE banz_f1 pthread ${CMAKE_DL_LIBS})
    set_target_properties(test_roce_ksob_sram_slots PROPERTIES ENABLE_EXPORTS ON)
    target_compile_options(test_roce_ksob_sram_slots PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME test_roce_ksob_sram_slots COMMAND test_roce_ksob_sram_slots)
    set_tests_properties(test_roce_ksob_sram_slots PROPERTIES TIMEOUT 300)
endif()
