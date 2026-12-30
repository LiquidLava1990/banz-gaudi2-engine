# DSpine2-b8 drafter beside prompt pieces, pictures and full command memory: what a launch does to a chat's draft state
# (tools/banz_dsv41_session.hpp) and which buckets keep their chains on the card (core/session/bucket_plans.hpp).
# Included from CMakeLists.txt with one include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/ds53_l19.cmake) line.
if(BANZ_BUILD_TESTS)
    add_executable(test_ds53_l19_dspine2_prefill_vision
                   ${CMAKE_CURRENT_LIST_DIR}/../engine/tests/test_ds53_l19_dspine2_prefill_vision.cpp)
    target_include_directories(test_ds53_l19_dspine2_prefill_vision PRIVATE ${CMAKE_CURRENT_LIST_DIR}/../tools)
    target_compile_definitions(test_ds53_l19_dspine2_prefill_vision PRIVATE BANZ_CORE_DSPINE2=1)
    target_link_libraries(test_ds53_l19_dspine2_prefill_vision PRIVATE banz_f1 pthread)
    # tools/banz_dsv41_dspine2_committed.hpp compares a member with <, which gcc 13 takes for a missing template keyword.
    target_compile_options(test_ds53_l19_dspine2_prefill_vision PRIVATE -Wall -Wextra -Wpedantic -Werror -O2
                           -Wno-missing-template-keyword)
    foreach(part prompts pictures slab)
        add_test(NAME ds53_l19_dspine2_${part} COMMAND test_ds53_l19_dspine2_prefill_vision ${part})
    endforeach()
endif()
