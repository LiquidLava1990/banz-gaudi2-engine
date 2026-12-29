# Shape planner (graph compiler seat 1): host test and the banz_shape_plan tool. The planner is not linked into
# libbanz_f1 yet, so the library's bytes stay as they are; the step builder, the scheduler or the boot code links
# engine/src/autotune_shapes.cpp when it calls the planner. Include from the top CMakeLists.txt after
# enable_testing():
#   include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/shape_planner.cmake OPTIONAL)
set(_banz_shapes_root "${CMAKE_CURRENT_LIST_DIR}/..")
set(_banz_shapes_data "${_banz_shapes_root}/engine/tests/data/shapes")

add_library(banz_shapes STATIC ${_banz_shapes_root}/engine/src/autotune_shapes.cpp)
target_compile_features(banz_shapes PUBLIC cxx_std_20)
target_compile_options(banz_shapes PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
target_include_directories(banz_shapes PUBLIC ${_banz_shapes_root}/engine/include)

add_executable(test_banz_autotune_shapes ${_banz_shapes_root}/engine/tests/test_autotune_shapes.cpp)
target_compile_options(test_banz_autotune_shapes PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
target_link_libraries(test_banz_autotune_shapes PRIVATE banz_shapes)
add_test(NAME banz_autotune_shapes COMMAND test_banz_autotune_shapes ${_banz_shapes_data} ${_banz_shapes_root})

add_executable(banz_shape_plan ${_banz_shapes_root}/tools/banz_shape_plan.cpp)
target_compile_options(banz_shape_plan PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
target_link_libraries(banz_shape_plan PRIVATE banz_shapes)
add_test(NAME banz_shape_plan_smoke
         COMMAND banz_shape_plan ${_banz_shapes_data}/case_a_4card.cost EP4 16 16 d5,d3,d0 d5:8,d0)
set_tests_properties(banz_shape_plan_smoke PROPERTIES PASS_REGULAR_EXPRESSION "best \\([0-9] new shapes\\)")
