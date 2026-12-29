# Prepared images of short lived chains: a patched image against a fresh compile (test_core_stage_image), and images
# kept in card visible memory under the reuse rule (test_core_stage_store), launched by the expert loop
# (test_core_stage1_images). One command stream for all cores (test_core_shared_stream) and the ranges of the matrix
# jobs still running (test_core_inflight_ranges).
# Included from CMakeLists.txt with one include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/core_stage_image.cmake) line.
if(BANZ_BUILD_TESTS)
    foreach(name stage_image stage_store stage1_images shared_stream inflight_ranges)
        add_executable(test_core_${name} ${CMAKE_CURRENT_LIST_DIR}/../tests/test_core_${name}.cpp)
        target_include_directories(test_core_${name} PRIVATE ${CMAKE_CURRENT_LIST_DIR}/../tools)
        target_link_libraries(test_core_${name} PRIVATE banz_f1)
        target_compile_options(test_core_${name} PRIVATE -O2 -march=native -Wall -Wextra -Wpedantic -Werror)
        add_test(NAME core_${name} COMMAND test_core_${name})
    endforeach()
endif()
