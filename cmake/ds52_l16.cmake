# The skewed hot expert slots (BANZ_CORE_HOT_SKEW_ALLOC, engine/include/banz/core/experts/hot_set.hpp) with no card:
# engine/tests/test_ds52_l16_skewed_hot_fp8.cpp. Included from CMakeLists.txt with one line.
if(NOT DEFINED BANZ_BUILD_TESTS OR BANZ_BUILD_TESTS)
    enable_testing()
    set(BANZ_L16_ROOT "${CMAKE_CURRENT_LIST_DIR}/..")
    add_executable(test_ds52_l16_skewed_hot_fp8 ${BANZ_L16_ROOT}/engine/tests/test_ds52_l16_skewed_hot_fp8.cpp)
    target_include_directories(test_ds52_l16_skewed_hot_fp8 PRIVATE ${BANZ_L16_ROOT}/tools)
    target_link_libraries(test_ds52_l16_skewed_hot_fp8 PRIVATE banz_f1)
    target_compile_features(test_ds52_l16_skewed_hot_fp8 PRIVATE cxx_std_20)
    target_compile_options(test_ds52_l16_skewed_hot_fp8 PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)

    # The switches are read once a process, so every setting is its own entry.
    set(BANZ_L16_SERVE "BANZ_DSV41_HOT_EXPERT_FP8_MIB=auto;BANZ_DSV41_CM_HOT_DECODE=16;BANZ_DSV41_COMPACT_MOE_HOT_MIN_PCT=0")
    set(BANZ_L16_ON "${BANZ_L16_SERVE};BANZ_DSV41_COMPACT_MOE_HOT_PER_LAYER=1;BANZ_CORE_HOT_SKEW_ALLOC=1")
    foreach(what choice packing reserve serve failure)
        add_test(NAME ds52_l16_skewed_hot_${what} COMMAND test_ds52_l16_skewed_hot_fp8 ${what})
        set_tests_properties(ds52_l16_skewed_hot_${what} PROPERTIES ENVIRONMENT "${BANZ_L16_ON}")
    endforeach()
    if(EXISTS "${BANZ_L16_ROOT}/deploy/dsv41/holders_r14.txt")
        add_test(NAME ds52_l16_skewed_hot_list COMMAND test_ds52_l16_skewed_hot_fp8 list)
        set_tests_properties(ds52_l16_skewed_hot_list PROPERTIES ENVIRONMENT
            "${BANZ_L16_ON};BANZ_DSV41_HOT_EXPERT_FP8_WARMUP=0;BANZ_CORE_HOLDER_LIST=${BANZ_L16_ROOT}/deploy/dsv41/holders_r14.txt;BANZ_CORE_HOLDER_DIGEST=d78c9d244e5b5c6ef878a66ce83ad4819a7fbee0ef7e7f9b868ec3724f5e090e")
    endif()
    add_test(NAME ds52_l16_skewed_hot_needs_per_layer COMMAND test_ds52_l16_skewed_hot_fp8 even)
    set_tests_properties(ds52_l16_skewed_hot_needs_per_layer PROPERTIES ENVIRONMENT "${BANZ_L16_SERVE};BANZ_CORE_HOT_SKEW_ALLOC=1")
    # Off: unset, 0 and any text but 1.
    add_test(NAME ds52_l16_skewed_hot_off_unset COMMAND ${CMAKE_COMMAND} -E env --unset=BANZ_CORE_HOT_SKEW_ALLOC
             $<TARGET_FILE:test_ds52_l16_skewed_hot_fp8> off)
    set_tests_properties(ds52_l16_skewed_hot_off_unset PROPERTIES ENVIRONMENT "${BANZ_L16_SERVE};BANZ_DSV41_COMPACT_MOE_HOT_PER_LAYER=1")
    foreach(value 0 yes)
        add_test(NAME ds52_l16_skewed_hot_off_${value} COMMAND test_ds52_l16_skewed_hot_fp8 off)
        set_tests_properties(ds52_l16_skewed_hot_off_${value} PROPERTIES ENVIRONMENT
            "${BANZ_L16_SERVE};BANZ_DSV41_COMPACT_MOE_HOT_PER_LAYER=1;BANZ_CORE_HOT_SKEW_ALLOC=${value}")
    endforeach()
endif()
