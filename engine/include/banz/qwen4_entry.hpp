#pragma once
// Entry points of the Qwen4 runner, so one program can start both models. Build
// tools/banz_qwen4_runner.cpp with -DBANZ_QWEN4_NO_MAIN to leave out its own main and call these.
#include <vector>

namespace banz::qwen4 {

// The runner's whole command line, exactly as its main took it (argv[0] is the program name).
int runner_main(int argc, char** argv);

// The NDJSON serve loop: runner_main with --serve-stdio added when the arguments lack it.
int serve_main(int argc, char** argv);

// The argument list serve_main hands to runner_main, ending in a null pointer.
std::vector<char*> serve_args(int argc, char** argv);

}  // namespace banz::qwen4
