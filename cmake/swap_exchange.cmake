# Core swap set (banz/core/exchange_swap.hpp): gathers, seams, broadcasts and sums of 2, 4 or 8 cards posted at once on
# every peer and link with one wait a set, switch BANZ_CORE_SWAP=1, off by default; and its probe case (the phased form
# of today beside it). Kept out of banz_f1, so the library and both runners keep their bytes until a caller links it.
# Included from CMakeLists.txt by its owner (one line).
add_library(banz_core_swap STATIC engine/src/core/exchange_swap.cpp engine/src/core/split_exchange.cpp)
target_link_libraries(banz_core_swap PUBLIC banz_f1)
target_compile_options(banz_core_swap PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)

add_library(banz_core_swapcase STATIC engine/src/core/swap_probe.cpp)
target_link_libraries(banz_core_swapcase PUBLIC banz_core_swap banz_core_xprobe)
target_compile_options(banz_core_swapcase PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)

# Card program, started by the coordinator only (core/fastswap/swap_probe_card.sh).
add_executable(banz_core_swap_probe tools/banz_core_swap_probe.cpp)
target_link_libraries(banz_core_swap_probe PRIVATE banz_core_swapcase pthread)
target_compile_options(banz_core_swap_probe PRIVATE -Wall -Wextra -Werror -O2)

if(BANZ_BUILD_TESTS)
    add_executable(test_core_exchange_swap engine/tests/test_core_exchange_swap.cpp)
    target_link_libraries(test_core_exchange_swap PRIVATE banz_core_swapcase pthread)
    target_compile_options(test_core_exchange_swap PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME test_core_exchange_swap COMMAND test_core_exchange_swap)
endif()

# Rows split collectives on the swap set (banz/core/split_exchange.hpp): one set a call, addresses handed over at the
# set gate.
if(BANZ_BUILD_TESTS)
    add_executable(test_core_split_exchange engine/tests/test_core_split_exchange.cpp)
    target_link_libraries(test_core_split_exchange PRIVATE banz_core_swap pthread)
    target_compile_options(test_core_split_exchange PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME test_core_split_exchange COMMAND test_core_split_exchange)
endif()
