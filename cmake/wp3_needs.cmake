# A backend module needs from outside only what libbanz_f1.so defines: banz_engine exports nothing (wp3_exports.cmake),
# so every banz symbol the module leaves undefined must be in libbanz_f1.so, else banz_engine refuses the module at
# dlopen. A module compiles a runner source, so it links every in-tree library the runner links (12-24: the DeepSeek
# module without banz_core_swap, "undefined symbol: banz::core::SplitExchange::abort()", four engine tests refused).
# Run as: cmake -DMODULE=<module> -DF1=<libbanz_f1.so> -P wp3_needs.cmake
foreach(var MODULE F1)
    if(NOT ${var})
        message(FATAL_ERROR "wp3_needs.cmake needs -D${var}=<path>")
    endif()
endforeach()

# The banz symbols (a mangled name naming namespace banz) of `nm -D <flag> <path>`, in out_var.
function(banz_symbols path flag out_var)
    execute_process(COMMAND nm -D ${flag} ${path} RESULT_VARIABLE rc OUTPUT_VARIABLE text ERROR_VARIABLE err)
    if(NOT rc EQUAL 0)
        message(FATAL_ERROR "nm -D ${flag} ${path} failed (${rc}): ${err}")
    endif()
    string(REPLACE "\n" ";" lines "${text}")
    set(names "")
    foreach(line IN LISTS lines)
        if(line MATCHES " [A-Za-z] (_Z[^ @]*4banz[^ @]*)")
            list(APPEND names "${CMAKE_MATCH_1}")
        endif()
    endforeach()
    set(${out_var} "${names}" PARENT_SCOPE)
endfunction()

banz_symbols(${MODULE} --undefined-only needs)
banz_symbols(${F1} --defined-only has)
set(missing "")
foreach(sym IN LISTS needs)
    list(FIND has "${sym}" at)
    if(at EQUAL -1)
        list(APPEND missing "${sym}")
    endif()
endforeach()
list(LENGTH needs n_needs)
list(LENGTH missing n_missing)
if(n_missing GREATER 0)
    list(SUBLIST missing 0 20 first)
    execute_process(COMMAND c++filt ${first} RESULT_VARIABLE frc OUTPUT_VARIABLE shown)
    if(NOT frc EQUAL 0)
        string(REPLACE ";" "\n" shown "${first}")
    endif()
    message(FATAL_ERROR "${MODULE} needs ${n_missing} banz symbols that libbanz_f1.so does not define (link the "
                        "in-tree library the runner links), first ones:\n${shown}")
endif()
message(STATUS "${MODULE}: all ${n_needs} banz symbols it needs are in libbanz_f1.so")
