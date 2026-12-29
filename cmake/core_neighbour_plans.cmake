# The core parts that let one op do a neighbour's work (core/chain/act_readers.hpp, core/ffn/quant_skip_plan.hpp and
# quant_skip_fill.hpp, core/residual/stream_mix.hpp and mix_stages.hpp) on small made up plans. Included from CMakeLists.txt with one line.
if(BANZ_BUILD_TESTS)
    foreach(part neighbour_plans quant_skip_fill mix_stages)
        add_executable(test_core_${part} ${CMAKE_CURRENT_LIST_DIR}/../tests/test_core_${part}.cpp)
        target_include_directories(test_core_${part} PRIVATE ${CMAKE_CURRENT_LIST_DIR}/../engine/include)
        target_compile_options(test_core_${part} PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
        target_link_libraries(test_core_${part} PRIVATE banz_f1)
        add_test(NAME core_${part} COMMAND test_core_${part})
    endforeach()
endif()
