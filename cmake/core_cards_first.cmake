# Every card open before any host pool (engine/include/banz/core/cards_first.hpp, switch BANZ_CORE_OPEN_FIRST). In
# libbanz_f1, with its host test over a budget of whole 2 MiB blocks (through the real card open: test_core_card_open).
# Included from CMakeLists.txt with one include(...core_cards_first.cmake) line.
target_sources(banz_f1 PRIVATE ${CMAKE_CURRENT_LIST_DIR}/../engine/src/core/cards_first.cpp)

if(BANZ_BUILD_TESTS)
    add_executable(test_core_cards_first ${CMAKE_CURRENT_LIST_DIR}/../tests/test_core_cards_first.cpp)
    target_link_libraries(test_core_cards_first PRIVATE banz_f1)
    target_compile_options(test_core_cards_first PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME core_cards_first COMMAND test_core_cards_first)
endif()
