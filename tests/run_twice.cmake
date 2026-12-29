# Runs one test binary twice on one scratch folder (cmake -DBIN=<binary> -DDIR=<folder> -P run_twice.cmake): a test
# whose outputs from the first run make the second fail is red on every CTest rerun in the same build tree.
if(NOT BIN OR NOT DIR)
    message(FATAL_ERROR "run_twice.cmake: pass -DBIN=<test binary> and -DDIR=<scratch folder>")
endif()
foreach(pass 1 2)
    execute_process(COMMAND "${BIN}" "${DIR}" RESULT_VARIABLE status)
    if(NOT "${status}" STREQUAL "0")
        message(FATAL_ERROR "run ${pass} of ${BIN} on ${DIR} failed (exit ${status})")
    endif()
endforeach()
