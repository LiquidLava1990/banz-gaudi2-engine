# Core last words (engine/include/banz/core/last_words.hpp): on a fatal signal the dying thread prints what it was
# doing (signal, address, its last card launch and op, its stack) with write(2) only and dies by the same signal; armed,
# the core limit is 0 so no core of many GB lands on the system disk. In libbanz_f1, so every runner has it; off
# unless BANZ_LAST_WORDS=1. Included from CMakeLists.txt with one
# include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/core_last_words.cmake) line.
target_sources(banz_f1 PRIVATE ${CMAKE_CURRENT_LIST_DIR}/../engine/src/core/last_words.cpp)

if(BANZ_BUILD_TESTS)
    add_executable(test_core_last_words ${CMAKE_CURRENT_LIST_DIR}/../engine/tests/test_core_last_words.cpp)
    target_link_libraries(test_core_last_words PRIVATE banz_f1 pthread dl)
    target_compile_options(test_core_last_words PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    # Its constructor holds the loader's lock, so the test can fault while the lock is taken.
    add_library(core_last_words_hold MODULE ${CMAKE_CURRENT_LIST_DIR}/../engine/tests/core_last_words_hold.cpp)
    target_compile_options(core_last_words_hold PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_dependencies(test_core_last_words core_last_words_hold)
    add_test(NAME core_last_words COMMAND test_core_last_words $<TARGET_FILE:core_last_words_hold>
             ${CMAKE_CURRENT_LIST_DIR}/..)
    set_tests_properties(core_last_words PROPERTIES TIMEOUT 300)
endif()
