# A drafter that fills a block of tokens in one pass (engine/include/banz/core/drafts/block_drafter*.hpp).
if(BANZ_BUILD_TESTS)
    add_executable(test_core_block_drafter_spec engine/tests/test_core_block_drafter_spec.cpp)
    target_link_libraries(test_core_block_drafter_spec PRIVATE banz_f1)
    target_compile_options(test_core_block_drafter_spec PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME core_block_drafter_spec COMMAND test_core_block_drafter_spec)
    # Its launches beside a row decoder over simulated memory, against a plain reference.
    add_executable(test_core_block_drafter engine/tests/test_core_block_drafter.cpp)
    target_link_libraries(test_core_block_drafter PRIVATE banz_f1 pthread)
    target_compile_options(test_core_block_drafter PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME core_block_drafter COMMAND test_core_block_drafter)
    add_test(NAME core_block_drafter_pool COMMAND test_core_block_drafter pool)
    add_test(NAME core_block_drafter_matrix COMMAND test_core_block_drafter matrix)
    add_test(NAME core_block_drafter_matrix_lines COMMAND test_core_block_drafter matrix)
    set_tests_properties(core_block_drafter_matrix_lines PROPERTIES ENVIRONMENT "BANZ_CORE_DECODER_MERGE_LINES=1")

    # Chats that draw their words and check drafts keep the shares of drawing without.
    add_executable(test_core_draft_drawn engine/tests/test_core_draft_drawn.cpp)
    target_link_libraries(test_core_draft_drawn PRIVATE banz_f1)
    target_compile_options(test_core_draft_drawn PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME core_draft_drawn COMMAND test_core_draft_drawn)

    # Chats that check its drafts on the serve loop, the same texts as without.
    add_executable(test_core_decoder_drafts engine/tests/test_core_decoder_drafts.cpp)
    target_link_libraries(test_core_decoder_drafts PRIVATE banz_f1 pthread)
    target_compile_options(test_core_decoder_drafts PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    # Every switch of the row decoder at once, over chats that come back.
    add_executable(test_core_decoder_together engine/tests/test_core_decoder_together.cpp)
    target_link_libraries(test_core_decoder_together PRIVATE banz_f1 pthread)
    target_compile_options(test_core_decoder_together PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    foreach(part table price deep pieces)
        add_test(NAME core_decoder_together_${part} COMMAND test_core_decoder_together ${part})
    endforeach()
    foreach(part own right own_many right_many few)
        add_test(NAME core_decoder_drafts_${part} COMMAND test_core_decoder_drafts ${part})
    endforeach()
endif()
