# WP3 core skeleton (forge/NEW_MODEL_PLAN.md I.2): the core worker pool, watchdog, engine spec, backend registry and
# front (in libbanz_f1, so every runner can use them) and their host tests. banz_engine and the backend modules are
# cmake/wp3_engine.cmake. Included from CMakeLists.txt (BANZ_CORE_PARTS); owned by WP3.
target_sources(banz_f1 PRIVATE
    engine/src/core/worker_pool.cpp
    engine/src/core/watchdog.cpp
    engine/src/core/engine_spec.cpp
    engine/src/core/backend_registry.cpp
    engine/src/core/engine_front.cpp
    engine/src/core/firmware.cpp
    engine/src/core/sha256.cpp
)

if(BANZ_BUILD_TESTS)
    foreach(core_test IN ITEMS test_core_worker_pool test_core_watchdog test_core_engine_front)
        add_executable(${core_test} engine/tests/${core_test}.cpp)
        target_link_libraries(${core_test} PRIVATE banz_f1 pthread)
        target_compile_options(${core_test} PRIVATE -Wall -Wextra -Wpedantic -Werror -O2)
    endforeach()
    add_test(NAME core_worker_pool COMMAND test_core_worker_pool)
    # The planted old wake pattern runs in a forced order (test_core_worker_pool.cpp, mode "old"): it hangs on its
    # first run at any load, so one run is enough and it needs no cores of its own.
    add_test(NAME core_worker_pool_old_pattern_hangs COMMAND test_core_worker_pool old 1)
    add_test(NAME core_watchdog COMMAND test_core_watchdog)
    set_tests_properties(core_worker_pool core_worker_pool_old_pattern_hangs core_watchdog PROPERTIES TIMEOUT 300)

    add_library(core_fake_backend MODULE engine/tests/core_fake_backend.cpp)
    add_dependencies(test_core_engine_front core_fake_backend)
    file(MAKE_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}/core_engine_scratch)
    add_test(NAME core_engine_front COMMAND test_core_engine_front ${CMAKE_CURRENT_SOURCE_DIR}
             $<TARGET_FILE:core_fake_backend> ${CMAKE_CURRENT_BINARY_DIR}/core_engine_scratch)
endif()
