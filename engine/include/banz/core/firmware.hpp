// Core engine firmware: our folder, checked against a sha256 manifest, reaches the card library as a private copy.
//
// Which manifest: the one compiled into banz_engine checks every folder, a folder's own file never counts; a release
// names another one explicitly (--firmware-manifest). What passes: the folder holds exactly the listed files (none
// missing, none extra), each with its hash. Why a copy: the card library reads the folder later than the check, so each
// listed file is read once, hashed, and those very bytes are written into a new folder of this process (0700, under
// the copy root); HABANA_SCAL_BIN_PATH names that folder, and a file changed after the check never reaches the card.
//
// BANZ_ENGINE_FIRMWARE picks: unset, empty or "ours" is our checked copy; "stock" leaves HABANA_SCAL_BIN_PATH as the
// environment has it (the old folder); anything else is refused.
#pragma once

#include <string>

namespace banz::core {

struct FirmwareSource {
    std::string dir;            // the folder to check
    std::string manifest_path;  // a manifest the release names; empty: `builtin`
    std::string builtin;        // the manifest compiled into the program (sha256sum text)
    std::string copy_root;      // where the private copy folder is made (empty: the temp folder)
};

// Checks `src` and writes the checked bytes into a new private folder, named in `staged`; false with the reason
// (folder, manifest line or file) and nothing left behind.
bool stage_firmware(const FirmwareSource& src, std::string& staged, std::string* err);

// Removes a folder stage_firmware made (nothing when empty).
void remove_staged_firmware(const std::string& staged) noexcept;

struct FirmwareChoice {
    bool        set = false;  // set HABANA_SCAL_BIN_PATH to `dir`
    std::string dir;          // the private copy
    std::string source;       // the folder it was checked from
    std::string why;          // one line for the log
};

// From the environment values (nullptr: unset) and our source; false with the reason on an unknown
// BANZ_ENGINE_FIRMWARE or when our folder fails its check. With `set`, the caller removes `dir` when done.
bool choose_firmware(const char* scal_bin_path, const char* engine_firmware, const FirmwareSource& ours,
                     FirmwareChoice& out, std::string* err);

}  // namespace banz::core
