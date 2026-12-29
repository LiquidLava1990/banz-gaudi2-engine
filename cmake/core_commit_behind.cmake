# Commit behind the check (common core, engine/include/banz/core/drafts/commit_behind.hpp, BANZ_CORE_DRAFT_BEHIND):
# the CPU test of the plan, the settle, the lever and the same words as today on a fake drafter ring on 1, 2, 4 and 8
# cards. Included from CMakeLists.txt with one include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/core_commit_behind.cmake) line.
if(BANZ_BUILD_TESTS)
    add_executable(test_core_commit_behind ${CMAKE_CURRENT_LIST_DIR}/../engine/tests/test_core_commit_behind.cpp)
    target_include_directories(test_core_commit_behind PRIVATE ${CMAKE_CURRENT_LIST_DIR}/../engine/include)
    target_compile_options(test_core_commit_behind PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME test_core_commit_behind COMMAND test_core_commit_behind)
endif()
# DeepSeek's side (tools/banz_dsv41_draft_behind.hpp): the plan of a check's chats and the drafter ring's books on the
# real MtpRing and MtpTapLog, today against behind.
if(BANZ_BUILD_TESTS)
    add_executable(test_dsv41_draft_behind ${CMAKE_CURRENT_LIST_DIR}/../tests/test_dsv41_draft_behind.cpp)
    target_include_directories(test_dsv41_draft_behind PRIVATE ${CMAKE_CURRENT_LIST_DIR}/../tools)
    target_link_libraries(test_dsv41_draft_behind PRIVATE banz_f1)
    target_compile_options(test_dsv41_draft_behind PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME dsv41_draft_behind COMMAND test_dsv41_draft_behind)
endif()
