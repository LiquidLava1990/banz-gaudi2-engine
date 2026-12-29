# Core host pages (engine/include/banz/core/host_pages.hpp): one huge page hint rule for host memory the card copies
# from (Always, the old rule; Free, only pieces that are free at once; Never) and a ledger of first touch time.
# In libbanz_f1, with its host test. Included from CMakeLists.txt with one include(...core_host_pages.cmake) line.
target_sources(banz_f1 PRIVATE ${CMAKE_CURRENT_LIST_DIR}/../engine/src/core/host_pages.cpp
                               ${CMAKE_CURRENT_LIST_DIR}/../engine/src/core/page_reserve.cpp)

if(BANZ_BUILD_TESTS)
    add_executable(test_core_host_pages ${CMAKE_CURRENT_LIST_DIR}/../engine/tests/test_core_host_pages.cpp)
    target_link_libraries(test_core_host_pages PRIVATE banz_f1 pthread)
    target_compile_options(test_core_host_pages PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME core_host_pages COMMAND test_core_host_pages)
    add_executable(test_core_page_reserve ${CMAKE_CURRENT_LIST_DIR}/../engine/tests/test_core_page_reserve.cpp)
    target_link_libraries(test_core_page_reserve PRIVATE banz_f1 pthread)
    target_compile_options(test_core_page_reserve PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME core_page_reserve COMMAND test_core_page_reserve)
    add_executable(test_core_pinned_host ${CMAKE_CURRENT_LIST_DIR}/../engine/tests/test_core_pinned_host.cpp)
    target_link_libraries(test_core_pinned_host PRIVATE banz_f1 pthread)
    target_compile_options(test_core_pinned_host PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME core_pinned_host COMMAND test_core_pinned_host)
endif()
