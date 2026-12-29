# The session parts every model's runner shares (engine/include/banz/core/session): their host tests run each part on a
# made up model (tests/core_session_toy.hpp). Included from CMakeLists.txt with one include line.
if(BANZ_BUILD_TESTS)
    foreach(part rows memory chains sums feed draft prewarm steps start hooks key_index expert_sum live_step card_sums residency)
        set(src ${CMAKE_CURRENT_LIST_DIR}/../tests/test_core_session_${part}.cpp)
        if(EXISTS ${src})
            add_executable(test_core_session_${part} ${src})
            target_include_directories(test_core_session_${part} PRIVATE ${CMAKE_CURRENT_LIST_DIR}/../engine/include)
            target_compile_options(test_core_session_${part} PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
            target_link_libraries(test_core_session_${part} PRIVATE banz_f1)
            add_test(NAME core_session_${part} COMMAND test_core_session_${part})
        endif()
    endforeach()
endif()
