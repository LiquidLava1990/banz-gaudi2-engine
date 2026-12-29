#pragma once
// Entry point of the DeepSeek V4.1 1214 runner, so one program can start both models. Build
// tools/banz_dsv41_runner.cpp with -DBANZ_DSV41_NO_MAIN to leave out its own main and call this.

namespace banz::dsv41 {

// The runner's whole command line (--serve-stdio or --dry-run), exactly as its main took it.
int runner_main(int argc, char** argv);

}  // namespace banz::dsv41
