# Core refusal log (engine/include/banz/core/refusal_log.hpp): a part that fails closed to its slow path prints the
# first refusal of each reason and layer, then counts. In libbanz_f1, with its host test. Included from CMakeLists.txt
# with one include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/core_refusal_log.cmake) line.
target_sources(banz_f1 PRIVATE ${CMAKE_CURRENT_LIST_DIR}/../engine/src/core/refusal_log.cpp)

if(BANZ_BUILD_TESTS)
    add_executable(test_core_refusal_log ${CMAKE_CURRENT_LIST_DIR}/../engine/tests/test_core_refusal_log.cpp)
    target_link_libraries(test_core_refusal_log PRIVATE banz_f1 pthread)
    target_compile_options(test_core_refusal_log PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME core_refusal_log COMMAND test_core_refusal_log)
endif()
