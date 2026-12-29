// Core engine firmware (firmware.hpp): manifest, folder check and the private copy of the checked bytes.
#include "banz/core/firmware.hpp"

#include "banz/core/sha256.hpp"

#include <stdlib.h>
#include <sys/stat.h>

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <map>
#include <sstream>
#include <vector>

namespace banz::core {

namespace {

namespace fs = std::filesystem;
using Files  = std::map<std::string, std::string>;  // file name -> sha256

bool refuse(std::string* err, std::string why) {
    if (err != nullptr) *err = std::move(why);
    return false;
}

bool is_hex64(const std::string& s) {
    return s.size() == 64u && std::all_of(s.begin(), s.end(), [](char c) {
               return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
           });
}

bool read_bytes(const std::string& path, std::string& out) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return false;
    std::ostringstream s;
    s << in.rdbuf();
    out = s.str();
    return !in.bad();
}

std::string manifest_name(const FirmwareSource& src) {
    return src.manifest_path.empty() ? std::string("the compiled firmware manifest") : "firmware manifest " + src.manifest_path;
}

// The manifest's "<sha256>  <name>" lines (sha256sum format, a '*' before the name allowed).
bool parse_manifest(const std::string& text, const std::string& name, Files& files, std::string* err) {
    std::istringstream in(text);
    std::string        line;
    for (size_t n = 1u; std::getline(in, line); ++n) {
        if (line.empty()) continue;
        const std::string hash = line.substr(0, 64u);
        const bool        sep  = line.size() > 66u && line[64] == ' ' && (line[65] == ' ' || line[65] == '*');
        const std::string file = sep ? line.substr(66u) : std::string();
        if (!is_hex64(hash) || file.empty() || file.find('/') != std::string::npos || !files.emplace(file, hash).second) {
            return refuse(err, name + " line " + std::to_string(n) + " is not '<sha256>  <file name>' (or names a file twice)");
        }
    }
    return !files.empty() || refuse(err, name + " lists no files");
}

bool load_manifest(const FirmwareSource& src, Files& files, std::string* err) {
    std::string text = src.builtin;
    if (!src.manifest_path.empty() && !read_bytes(src.manifest_path, text)) {
        return refuse(err, "firmware manifest " + src.manifest_path + " cannot be read");
    }
    if (text.empty() && src.manifest_path.empty()) {
        return refuse(err, "no manifest for firmware folder " + src.dir + ": none compiled in, name one with --firmware-manifest");
    }
    return parse_manifest(text, manifest_name(src), files, err);
}

// Every entry of the folder is listed (a named manifest may sit in it).
bool only_listed(const FirmwareSource& src, const Files& files, std::string* err) {
    std::error_code ec;
    for (const auto& e : fs::directory_iterator(src.dir, ec)) {
        const std::string name = e.path().filename().string();
        std::error_code   same_ec;
        const bool is_manifest = !src.manifest_path.empty() && fs::equivalent(e.path(), src.manifest_path, same_ec);
        if (files.count(name) == 0u && !is_manifest) {
            return refuse(err, "firmware folder " + src.dir + " holds " + name + ", which " + manifest_name(src) +
                                   " does not list");
        }
    }
    return !ec || refuse(err, "firmware folder " + src.dir + " cannot be listed: " + ec.message());
}

// A new folder of this process only (mkdtemp makes it 0700).
bool make_private_dir(const std::string& root, std::string& out, std::string* err) {
    std::error_code   ec;
    const std::string base = root.empty() ? fs::temp_directory_path(ec).string() : root;
    fs::create_directories(base, ec);
    std::vector<char> name(base.begin(), base.end());
    const std::string tail = "/banz_engine_fw_XXXXXX";
    name.insert(name.end(), tail.begin(), tail.end());
    name.push_back('\0');
    if (::mkdtemp(name.data()) == nullptr) return refuse(err, "cannot make a private firmware folder under " + base);
    out = name.data();
    return true;
}

// One listed file: read once, hash those bytes, write the same bytes into the copy (read only).
bool copy_checked(const FirmwareSource& src, const std::string& name, const std::string& want, const std::string& to,
                  std::string* err) {
    const std::string path = src.dir + "/" + name;
    std::string       bytes;
    if (!fs::is_regular_file(path) || !read_bytes(path, bytes)) {
        return refuse(err, "firmware folder " + src.dir + " is incomplete: " + name + " (listed in " +
                               manifest_name(src) + ") is missing or unreadable");
    }
    const std::string got = sha256_hex(bytes);
    if (got != want) {
        return refuse(err, "firmware file " + path + " differs from " + manifest_name(src) + " (sha256 " + got +
                               ", listed " + want + ")");
    }
    const std::string out_path = to + "/" + name;
    std::ofstream     out(out_path, std::ios::binary | std::ios::trunc);
    out.write(bytes.data(), std::streamsize(bytes.size()));
    out.close();
    if (!out) return refuse(err, "cannot write the private firmware copy " + out_path);
    return ::chmod(out_path.c_str(), S_IRUSR) == 0 || refuse(err, "cannot make " + out_path + " read only");
}

}  // namespace

bool stage_firmware(const FirmwareSource& src, std::string& staged, std::string* err) {
    staged.clear();
    if (!fs::is_directory(src.dir)) return refuse(err, "firmware folder " + src.dir + " is missing (or not a folder)");
    Files       files;
    std::string dir;
    if (!load_manifest(src, files, err) || !only_listed(src, files, err) || !make_private_dir(src.copy_root, dir, err)) {
        return false;
    }
    for (const auto& [name, want] : files) {
        if (!copy_checked(src, name, want, dir, err)) {
            remove_staged_firmware(dir);
            return false;
        }
    }
    staged = dir;
    return true;
}

void remove_staged_firmware(const std::string& staged) noexcept {
    if (staged.empty()) return;
    std::error_code ec;
    fs::remove_all(staged, ec);
}

bool choose_firmware(const char* scal_bin_path, const char* engine_firmware, const FirmwareSource& ours,
                     FirmwareChoice& out, std::string* err) {
    out                     = FirmwareChoice{};
    const bool        had   = scal_bin_path != nullptr && scal_bin_path[0] != '\0';
    const std::string old   = had ? std::string(scal_bin_path) : std::string("unset");
    const std::string which = engine_firmware != nullptr ? engine_firmware : "";
    if (which == "stock") {
        out.why = "BANZ_ENGINE_FIRMWARE=stock: HABANA_SCAL_BIN_PATH stays " + old;
        return true;
    }
    if (!which.empty() && which != "ours") {
        return refuse(err, "BANZ_ENGINE_FIRMWARE=" + which + " is not a choice: ours (default) or stock");
    }
    if (ours.dir.empty()) {
        return refuse(err, "no engine firmware folder: give --firmware-dir (or BANZ_ENGINE_FIRMWARE_DIR), or set "
                           "BANZ_ENGINE_FIRMWARE=stock for the old folder");
    }
    if (!stage_firmware(ours, out.dir, err)) return false;
    out.set    = true;
    out.source = ours.dir;
    out.why    = "our engine firmware " + ours.dir + " checked against " + manifest_name(ours) + ", private copy " +
              out.dir + " (HABANA_SCAL_BIN_PATH was " + old + ")";
    return true;
}

}  // namespace banz::core
