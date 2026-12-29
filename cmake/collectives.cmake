# Collectives seat: core exchange plan, cost and chain emitter. Included from CMakeLists.txt by its owner (one line).
target_sources(banz_f1 PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/engine/src/core/exchange_plan.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/engine/src/core/exchange_cost.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/engine/src/core/exchange_chain.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/engine/src/core/exchange_mesh.cpp
    ${CMAKE_CURRENT_SOURCE_DIR}/engine/src/core/link_probe.cpp)

# Card program: the smallest link test of a group (no reduce), started by hand only.
add_executable(banz_core_link_probe tools/banz_core_link_probe.cpp)
target_link_libraries(banz_core_link_probe PRIVATE banz_f1)

if(BANZ_BUILD_TESTS)
    foreach(t test_core_exchange_plan test_core_exchange_cost test_core_exchange_chain test_core_exchange_mesh
              test_core_command_room test_core_exchange_choice test_core_exchange_ring test_core_exchange_early
              test_core_exchange_sobs test_core_exchange_ksob_settings test_core_link_probe
              test_core_ksob_split_ffn test_core_ksob_split_order)
        add_executable(${t} engine/tests/${t}.cpp)
        target_link_libraries(${t} PRIVATE banz_f1)
        target_compile_options(${t} PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
        add_test(NAME ${t} COMMAND ${t})
    endforeach()
    # The card's command memory: the rule alone, then DirectScalCard on the recording card (it finds the card in the test).
    add_executable(test_core_command_pool engine/tests/test_core_command_pool.cpp)
    target_link_libraries(test_core_command_pool PRIVATE banz_f1 ${CMAKE_DL_LIBS})
    set_target_properties(test_core_command_pool PROPERTIES ENABLE_EXPORTS ON)
    target_compile_options(test_core_command_pool PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME test_core_command_pool COMMAND test_core_command_pool)
    # Parity with today's four-card paths; these name the old files and go when those files move.
    foreach(t test_core_exchange_ksob_parity test_core_exchange_chain_parity)
        add_executable(${t} engine/tests/${t}.cpp)
        target_include_directories(${t} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tools)
        target_link_libraries(${t} PRIVATE banz_f1 pthread)
        target_compile_options(${t} PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
        add_test(NAME ${t} COMMAND ${t})
    endforeach()
endif()
