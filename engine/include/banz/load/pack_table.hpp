// The table of contents of a pack file, parsed once while somebody holds it (17 MB of JSON, 0.3 s and more a parse).
// Every reader of a table (the upload planner, the image planner, the layout and drafter checks) asks here.
#pragma once

#include "banz/bnzw_loader.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace banz::load {

using PackTable = std::shared_ptr<const ge::BnzwLoader>;

// The table of `path`: the one already parsed when the file is still the same (device, inode, size, time), else a new
// parse. Null with the cause when the file does not open. Callers on several threads wait for one parse of a file.
PackTable pack_table(const std::string& path, std::string* err);

// While one of these lives (they nest, on any thread), a table once parsed stays; the last one gone frees them. Without
// one a table lives as long as its holders.
class PackTableHold {
public:
    PackTableHold();
    ~PackTableHold();
    PackTableHold(const PackTableHold&)            = delete;
    PackTableHold& operator=(const PackTableHold&) = delete;
};

// Tensor `name` of `table`, BF16 of exactly `shape`, as FP32 read from the file's payload. False, naming both, when the
// file has none such or ends early.
bool read_bf16(const ge::BnzwLoader& table, const std::string& name, const std::vector<int64_t>& shape,
               std::vector<float>& out, std::string* err);

// Parses done by pack_table in this process.
uint64_t pack_table_parses() noexcept;

} // namespace banz::load
