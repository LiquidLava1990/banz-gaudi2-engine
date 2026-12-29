# Dense windowed gated form on the common core (header only, no card): the dense FFN stage and output gate plan
# (engine/include/banz/core/ffn/dense_stage_plan.hpp) and the decode window ring slot math
# (engine/include/banz/core/attention/window_ring.hpp) with the launch plan of the attention that reads it
# (engine/include/banz/core/attention/ring_attn_plan.hpp). Included from CMakeLists.txt with one
# include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/core_dense_window.cmake) line.
if(BANZ_BUILD_TESTS)
    foreach(t test_dense_stage_plan test_window_ring)
        add_executable(${t} ${CMAKE_CURRENT_LIST_DIR}/../tools/${t}.cpp)
        target_include_directories(${t} PRIVATE ${CMAKE_CURRENT_LIST_DIR}/../engine/include)
        target_compile_options(${t} PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    endforeach()
    add_test(NAME core_dense_stage_plan COMMAND test_dense_stage_plan)
    add_test(NAME core_window_ring COMMAND test_window_ring)
    add_executable(test_core_ring_attn_plan ${CMAKE_CURRENT_LIST_DIR}/../engine/tests/test_core_ring_attn_plan.cpp)
    target_include_directories(test_core_ring_attn_plan PRIVATE ${CMAKE_CURRENT_LIST_DIR}/../engine/include)
    target_compile_features(test_core_ring_attn_plan PRIVATE cxx_std_20)
    target_compile_options(test_core_ring_attn_plan PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME core_ring_attn_plan COMMAND test_core_ring_attn_plan)
    # The same attention with its scores and sums on the matrix engine (banz/core/attention/grouped_mme_attn.hpp).
    add_executable(test_core_grouped_mme_attn ${CMAKE_CURRENT_LIST_DIR}/../engine/tests/test_core_grouped_mme_attn.cpp
        ${CMAKE_CURRENT_LIST_DIR}/../engine/src/native_mme_desc.cpp ${CMAKE_CURRENT_LIST_DIR}/../engine/src/mme_cache.cpp)
    target_include_directories(test_core_grouped_mme_attn PRIVATE ${CMAKE_CURRENT_LIST_DIR}/../engine/include)
    target_compile_features(test_core_grouped_mme_attn PRIVATE cxx_std_20)
    target_compile_options(test_core_grouped_mme_attn PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME core_grouped_mme_attn COMMAND test_core_grouped_mme_attn)
    # Prompt attention with small blocks of rows bundled in one launch (banz/core/attention/bundle_plan.hpp, bundle_chain.hpp).
    add_executable(test_core_bundle_attn ${CMAKE_CURRENT_LIST_DIR}/../engine/tests/test_core_bundle_attn.cpp
        ${CMAKE_CURRENT_LIST_DIR}/../engine/src/native_mme_desc.cpp ${CMAKE_CURRENT_LIST_DIR}/../engine/src/mme_cache.cpp ${CMAKE_CURRENT_LIST_DIR}/../engine/src/scal_packets.cpp)
    target_include_directories(test_core_bundle_attn PRIVATE ${CMAKE_CURRENT_LIST_DIR}/../engine/include)
    target_compile_features(test_core_bundle_attn PRIVATE cxx_std_20)
    target_compile_options(test_core_bundle_attn PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME core_bundle_attn COMMAND test_core_bundle_attn)
endif()
