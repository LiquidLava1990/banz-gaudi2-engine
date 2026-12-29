# Core scratch region (engine/include/banz/core/scratch_region.hpp): one device scratch per card, reserved once at
# start, lent whole to one owner at a time; a second owner is a loud fault, a need over it is split by its owner.
# In libbanz_f1, with its host test. Included from CMakeLists.txt with one include(...core_scratch_region.cmake) line.
target_sources(banz_f1 PRIVATE ${CMAKE_CURRENT_LIST_DIR}/../engine/src/core/scratch_region.cpp)

if(BANZ_BUILD_TESTS)
    add_executable(test_core_scratch_region ${CMAKE_CURRENT_LIST_DIR}/../engine/tests/test_core_scratch_region.cpp)
    target_link_libraries(test_core_scratch_region PRIVATE banz_f1 pthread)
    target_compile_options(test_core_scratch_region PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME core_scratch_region COMMAND test_core_scratch_region)
endif()
