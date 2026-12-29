# The row decoder (engine/include/banz/core/decoder): a dense, grouped attention decoder from its spec to its logits on
# the common step executor. Its host test runs every launch of a step over simulated memory against a plain reference.
if(BANZ_BUILD_TESTS)
    add_executable(test_core_decoder engine/tests/test_core_decoder.cpp)
    target_link_libraries(test_core_decoder PRIVATE banz_f1)
    target_compile_options(test_core_decoder PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME test_core_decoder COMMAND test_core_decoder)
    add_test(NAME core_decoder_whole_steps COMMAND test_core_decoder steps)
    add_test(NAME core_decoder_checks_beside COMMAND test_core_decoder beside)
    add_test(NAME core_decoder_fused_quants COMMAND test_core_decoder fused)
    # A gate or a norm and the row quant behind it as one launch (BANZ_CORE_FUSED_ROW_QUANT_F8), switch off and on.
    add_executable(test_core_decoder_fused_joins engine/tests/test_core_decoder_fused_joins.cpp)
    target_link_libraries(test_core_decoder_fused_joins PRIVATE banz_f1)
    target_compile_options(test_core_decoder_fused_joins PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME core_decoder_fused_joins COMMAND test_core_decoder_fused_joins)
    # Which two values of a head the rope turns: the rule, and its verdict on every shipped spec.
    add_executable(test_core_rope_order engine/tests/test_core_rope_order.cpp)
    target_link_libraries(test_core_rope_order PRIVATE banz_f1)
    target_compile_options(test_core_rope_order PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME test_core_rope_order COMMAND test_core_rope_order ${CMAKE_CURRENT_SOURCE_DIR}/models)
    # Chats on the core serve loop over the same decoder: request lines in, frames out.
    add_executable(test_core_decoder_serve engine/tests/test_core_decoder_serve.cpp)
    target_link_libraries(test_core_decoder_serve PRIVATE banz_f1 pthread)
    target_compile_options(test_core_decoder_serve PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME test_core_decoder_serve_1card COMMAND test_core_decoder_serve 1)
    add_test(NAME test_core_decoder_serve_4card COMMAND test_core_decoder_serve 4)
    # The two ways out of endless thinking (core/serve/think_guard.hpp), alone and on the loop, without and with drafts.
    add_executable(test_core_think_guard engine/tests/test_core_think_guard.cpp)
    target_link_libraries(test_core_think_guard PRIVATE banz_f1 pthread)
    target_compile_options(test_core_think_guard PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME core_think_guard COMMAND test_core_think_guard rules)
    add_test(NAME core_think_guard_cards COMMAND test_core_think_guard cards)
    # The same step as core step list chains with the card to card sums inside, held against launch by launch.
    add_executable(test_core_shared_checks engine/tests/test_core_shared_checks.cpp)
    target_link_libraries(test_core_shared_checks PRIVATE banz_f1 pthread)
    target_compile_options(test_core_shared_checks PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME core_shared_checks COMMAND test_core_shared_checks)
    add_test(NAME core_shared_checks_lines COMMAND test_core_shared_checks)
    set_tests_properties(core_shared_checks_lines PROPERTIES ENVIRONMENT
        "BANZ_CORE_DECODER_MERGE_LINES=1;BANZ_CORE_DECODER_KEY_QUARTERS=1;BANZ_CORE_DECODER_CARD_PICK=1;BANZ_CORE_DECODER_MERGE_SPREAD=1")
    add_executable(test_core_card_pick engine/tests/test_core_card_pick.cpp)
    target_link_libraries(test_core_card_pick PRIVATE banz_f1 pthread)
    target_compile_options(test_core_card_pick PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME core_card_pick COMMAND test_core_card_pick)
    add_executable(test_core_oncard_sample engine/tests/test_core_oncard_sample.cpp)
    target_include_directories(test_core_oncard_sample PRIVATE engine/include)
    target_compile_options(test_core_oncard_sample PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME core_oncard_sample COMMAND test_core_oncard_sample)
    add_executable(test_core_oncard_sample_exec engine/tests/test_core_oncard_sample_exec.cpp)
    target_include_directories(test_core_oncard_sample_exec PRIVATE engine/include)
    target_compile_options(test_core_oncard_sample_exec PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME core_oncard_sample_exec COMMAND test_core_oncard_sample_exec)
    add_executable(test_core_decoder_chain engine/tests/test_core_decoder_chain.cpp)
    target_link_libraries(test_core_decoder_chain PRIVATE banz_f1 pthread)
    target_compile_options(test_core_decoder_chain PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME test_core_decoder_chain_1card COMMAND test_core_decoder_chain 1)
    add_test(NAME test_core_decoder_chain_2card COMMAND test_core_decoder_chain 2)
    add_test(NAME test_core_decoder_chain_fused_1card COMMAND test_core_decoder_chain 1 fused)
    add_test(NAME test_core_decoder_chain_fused_2card COMMAND test_core_decoder_chain 2 fused)
    add_test(NAME test_core_decoder_chain_4card COMMAND test_core_decoder_chain 4)
    # The step player: one recorded step in many forms, on the made up card of the chain test; faults it has to call.
    add_executable(test_core_step_player engine/tests/test_core_step_player.cpp)
    target_link_libraries(test_core_step_player PRIVATE banz_f1 pthread)
    target_compile_options(test_core_step_player PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME core_step_player_rules COMMAND test_core_step_player rules)
    # Launch lists from a search: what may not run on a card is refused before (core/player/launch_rules.hpp).
    add_executable(test_core_launch_rules engine/tests/test_core_launch_rules.cpp)
    target_link_libraries(test_core_launch_rules PRIVATE banz_f1 pthread)
    target_compile_options(test_core_launch_rules PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME core_launch_rules COMMAND test_core_launch_rules)
    # The rules that rewrite a recorded step, and the search over them (docs in core/player/step_rules.hpp, forge_search.hpp).
    foreach(one core_step_rules core_forge_search)
        add_executable(test_${one} engine/tests/test_${one}.cpp)
        target_link_libraries(test_${one} PRIVATE banz_f1 pthread)
        target_compile_options(test_${one} PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
        add_test(NAME ${one} COMMAND test_${one})
    endforeach()
    # A rank that runs its steps in the forms of files (core/decoder/step_forms.hpp).
    add_executable(test_core_step_forms engine/tests/test_core_step_forms.cpp)
    target_link_libraries(test_core_step_forms PRIVATE banz_f1 pthread)
    target_compile_options(test_core_step_forms PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    foreach(part rules serve nearest check refuse drafter)
        add_test(NAME core_step_forms_${part} COMMAND test_core_step_forms ${part})
    endforeach()
    foreach(part decode piece1 piece2 piece3 piece4 loss chain forge1 forge2 forge3)
        add_test(NAME core_step_player_${part} COMMAND test_core_step_player ${part})
    endforeach()
endif()

# Many forms of one real step on one card, with one start (core/player/play.hpp).
add_executable(banz_step_player tools/banz_step_player.cpp)
target_link_libraries(banz_step_player PRIVATE banz_f1 pthread)
target_compile_options(banz_step_player PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
# The timing desk: opens one card once and times the forms a search puts into a folder (docs/DESK.md).
add_executable(banz_desk tools/banz_desk.cpp)
target_link_libraries(banz_desk PRIVATE banz_f1 pthread)
target_compile_options(banz_desk PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)

# Its runner: a dry start without a card, or a text through the cards with every layer's stream dumped.
add_executable(banz_decoder_runner tools/banz_decoder_runner.cpp)
target_link_libraries(banz_decoder_runner PRIVATE banz_f1 pthread)
target_compile_options(banz_decoder_runner PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)

# Chats on it: the core stdio protocol on stdin and stdout.
add_executable(banz_decoder_serve tools/banz_decoder_serve.cpp)
target_link_libraries(banz_decoder_serve PRIVATE banz_f1 pthread)
# AVX2 for the best words of a row (core/serve/best_ids.hpp), without FMA: the draw's sums keep their bits.
target_compile_options(banz_decoder_serve PRIVATE -Wall -Wextra -Wpedantic -Werror -O2 -mavx2)

# From a pack to the logits: the packer's synthetic model in two FP8 scale forms against its own reference.
if(BANZ_BUILD_TESTS)
    find_program(BANZ_DECODER_PYTHON NAMES python3)
    add_test(NAME test_banz_decoder_host COMMAND ${BANZ_DECODER_PYTHON} -E
             ${CMAKE_CURRENT_SOURCE_DIR}/tools/test_banz_decoder_host.py $<TARGET_FILE:test_core_decoder>)
    add_test(NAME test_banz_decoder_chat COMMAND ${BANZ_DECODER_PYTHON} -I
             ${CMAKE_CURRENT_SOURCE_DIR}/tools/test_banz_decoder_chat.py)
endif()
