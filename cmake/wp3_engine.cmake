# WP3 banz_engine and its backend modules (forge/NEW_MODEL_PLAN.md I.2 c and d), on the core of cmake/wp3.cmake: each
# module is a runner's unchanged source with its own main left out (BANZ_<MODEL>_NO_MAIN) and the C entry of
# tools/banz_backend_shim.cpp calling the runner's entry; banz_engine loads only the module of the spec's family, so the
# other model's static objects never run and the two runners never share a symbol table. Also the DeepSeek pools on the
# core WorkerPool (lane L1). Included from CMakeLists.txt (BANZ_CORE_PARTS, after wp3); owned by WP3.
add_executable(banz_engine tools/banz_engine_main.cpp)
target_link_libraries(banz_engine PRIVATE banz_f1)
target_compile_options(banz_engine PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
# The sha256 manifest of our engine firmware folder (fw_v17_full), compiled into banz_engine as a string literal;
# every folder banz_engine stages is checked against it unless a release names its own (--firmware-manifest).
file(READ ${CMAKE_CURRENT_SOURCE_DIR}/arc_fw/fw_v17_full.sha256 banz_fw_manifest)
file(CONFIGURE OUTPUT ${CMAKE_CURRENT_BINARY_DIR}/generated/banz_engine_firmware_manifest.inc
     CONTENT "R\"BANZFW(${banz_fw_manifest})BANZFW\"\n" @ONLY)
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/arc_fw/fw_v17_full.sha256)
target_include_directories(banz_engine PRIVATE ${CMAKE_CURRENT_BINARY_DIR}/generated)

# The 1214 runner's own options (CMakeLists.txt, banz_dsv41_runner).
add_library(banz_backend_dsv41 MODULE tools/banz_dsv41_runner.cpp tools/banz_backend_shim.cpp)
target_compile_definitions(banz_backend_dsv41 PRIVATE BANZ_DSV41_NO_MAIN=1
    BANZ_BACKEND_HEADER="banz_dsv41_entry.hpp" BANZ_BACKEND_ENTRY=banz::dsv41::runner_main)
target_include_directories(banz_backend_dsv41 PRIVATE tools)
target_link_libraries(banz_backend_dsv41 PRIVATE banz_f1)
# The module compiles the runner source, so it links what the runner links: the core KV pool of the L4 step 4 hooks and
# the core swap plan (swap_all_pairs) of the head split prompt piece.
target_link_libraries(banz_backend_dsv41 PRIVATE banz_core_kv_pool banz_core_swap)
target_compile_options(banz_backend_dsv41 PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)

# The Qwen4 release build line (speed4-q4long/any_x/rc_build.sh): -O2, no NDEBUG, -march=native, BANZ_GDN_BATCH_RANGE.
# The runner is compiled once without its main (WP4's banz/qwen4_entry.hpp) for the module and the entry test.
set(BANZ_QWEN4_RELEASE_OPTIONS -O2 -UNDEBUG -march=native -Wall -Wextra -Werror -Wno-maybe-uninitialized)
add_executable(banz_qwen4_runner tools/banz_qwen4_runner.cpp)
add_library(banz_qwen4_runner_obj OBJECT tools/banz_qwen4_runner.cpp)
target_compile_definitions(banz_qwen4_runner_obj PRIVATE BANZ_QWEN4_NO_MAIN=1)
foreach(q4 IN ITEMS banz_qwen4_runner banz_qwen4_runner_obj)
    target_compile_definitions(${q4} PRIVATE BANZ_GDN_BATCH_RANGE=1)
    target_include_directories(${q4} PRIVATE engine/include tools)
    target_compile_options(${q4} PRIVATE ${BANZ_QWEN4_RELEASE_OPTIONS})
    target_link_libraries(${q4} PRIVATE banz_f1 pthread dl rt)
endforeach()
add_library(banz_backend_qwen4 MODULE $<TARGET_OBJECTS:banz_qwen4_runner_obj> tools/banz_backend_shim.cpp)
target_compile_definitions(banz_backend_qwen4 PRIVATE
    BANZ_BACKEND_HEADER="banz/qwen4_entry.hpp" BANZ_BACKEND_ENTRY=banz::qwen4::runner_main)
target_link_libraries(banz_backend_qwen4 PRIVATE banz_f1 pthread dl rt)
# A module exports its C entry only: hidden by default in its own code, and the version script makes every other
# symbol local (the std templates it instantiates too).
set_target_properties(banz_backend_dsv41 banz_backend_qwen4 banz_qwen4_runner_obj PROPERTIES
    CXX_VISIBILITY_PRESET hidden VISIBILITY_INLINES_HIDDEN ON)
foreach(module IN ITEMS banz_backend_dsv41 banz_backend_qwen4)
    target_link_options(${module} PRIVATE -Wl,--version-script=${CMAKE_CURRENT_SOURCE_DIR}/cmake/backend_module.map)
    # No symbol left for the loader to find: a library the module needs and does not link fails the link itself.
    target_link_options(${module} PRIVATE -Wl,--no-undefined)
    set_property(TARGET ${module} APPEND PROPERTY LINK_DEPENDS ${CMAKE_CURRENT_SOURCE_DIR}/cmake/backend_module.map)
endforeach()
add_dependencies(banz_engine banz_backend_dsv41 banz_backend_qwen4)

if(BANZ_BUILD_TESTS)
    foreach(module IN ITEMS banz_backend_dsv41 banz_backend_qwen4)
        add_test(NAME core_exports_${module} COMMAND ${CMAKE_COMMAND} -DMODULE=$<TARGET_FILE:${module}>
                 -P ${CMAKE_CURRENT_SOURCE_DIR}/cmake/wp3_exports.cmake)
        add_test(NAME core_needs_${module} COMMAND ${CMAKE_COMMAND} -DMODULE=$<TARGET_FILE:${module}>
                 -DF1=$<TARGET_FILE:banz_f1> -P ${CMAKE_CURRENT_SOURCE_DIR}/cmake/wp3_needs.cmake)
    endforeach()

    # The dry run of banz_engine equals each old runner's (stdout bytes, exit code), arguments as a release passes.
    set(dry_ds_args "--dry-run|--tp|4|--modules|0,1,2,3|--pack-dir|/nonexistent|--model-spec|models/deepseek_v4_1_flash_1214.json|--tpc-dir|/nonexistent|--kv-tokens|65536|--max-seqs|8")
    set(dry_q4_args "--model-spec|models/qwen4_35b_a3b.json|--serve-stdio|--dry-run")
    foreach(dry IN ITEMS "dsv41|banz_dsv41_runner|${dry_ds_args}" "qwen4|banz_qwen4_runner|${dry_q4_args}")
        string(REPLACE "|" ";" dry_fields "${dry}")
        list(POP_FRONT dry_fields dry_name dry_old)
        string(REPLACE ";" "|" dry_args "${dry_fields}")
        add_test(NAME core_engine_dry_${dry_name} COMMAND ${CMAKE_COMMAND}
                 -DOLD=$<TARGET_FILE:${dry_old}> -DENGINE=$<TARGET_FILE:banz_engine> "-DARGS=${dry_args}"
                 -DOUT=${CMAKE_CURRENT_BINARY_DIR}/core_engine_scratch/dry_${dry_name}
                 -DWORKDIR=${CMAKE_CURRENT_SOURCE_DIR} -P ${CMAKE_CURRENT_SOURCE_DIR}/cmake/wp3_dry_compare.cmake)
    endforeach()

    # Each module loads with every symbol bound (RTLD_NOW) and exports its C entry: a core library the runner links but
    # the module does not shows here, not at a release start (cand7: banz::core::swap_all_pairs in the DeepSeek module).
    add_executable(test_core_engine_load engine/tests/test_core_engine_load.cpp)
    # Linked to banz_f1 as banz_engine is (its TLS is set up at start, not at the module load).
    target_link_options(test_core_engine_load PRIVATE -Wl,--no-as-needed)
    target_link_libraries(test_core_engine_load PRIVATE banz_f1 dl)
    target_compile_options(test_core_engine_load PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    foreach(model IN ITEMS dsv41 qwen4)
        add_test(NAME core_engine_load_${model} COMMAND test_core_engine_load $<TARGET_FILE:banz_backend_${model}>)
    endforeach()

    # Lane L1 (forge/MERGE_MAP.md row 1): the DeepSeek pools on the core WorkerPool behind BANZ_CORE_WORKER_POOL=1.
    add_executable(test_dsv41_build_pool_core engine/tests/test_dsv41_build_pool_core.cpp)
    target_include_directories(test_dsv41_build_pool_core PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tools)
    target_link_libraries(test_dsv41_build_pool_core PRIVATE banz_f1 pthread)
    target_compile_options(test_dsv41_build_pool_core PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    add_test(NAME dsv41_build_pool_core_on COMMAND test_dsv41_build_pool_core on)
    add_test(NAME dsv41_build_pool_core_off COMMAND test_dsv41_build_pool_core off)
    set_tests_properties(dsv41_build_pool_core_on dsv41_build_pool_core_off PROPERTIES TIMEOUT 300)
endif()
