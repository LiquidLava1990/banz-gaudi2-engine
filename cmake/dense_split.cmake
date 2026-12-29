# Dense model over several cards (core/MUSETP_RESULT.md): the card split and the two lane prompt piece, header only,
# with their host tests and the price sheet program (its caller). Included from CMakeLists.txt with one line.
add_executable(banz_split_price tools/banz_split_price.cpp)
target_link_libraries(banz_split_price PRIVATE banz_f1)
target_compile_options(banz_split_price PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
if(BANZ_BUILD_TESTS)
    foreach(t test_core_dense_split test_core_piece_lanes)
        add_executable(${t} engine/tests/${t}.cpp)
        target_link_libraries(${t} PRIVATE banz_f1)
        target_compile_options(${t} PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
        add_test(NAME ${t} COMMAND ${t})
    endforeach()
endif()
