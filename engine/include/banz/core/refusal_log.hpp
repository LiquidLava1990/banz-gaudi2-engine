#pragma once
// Why a part fell back to its slow path, loud but bounded: the first refusal of each reason on each unit (a layer)
// prints one line, later ones are counted, and a reason's count prints again at 64, 128, 256 ... Any model's part
// that fails closed to a slower path notes its reason here instead of falling back in silence.
#include <cstdint>
#include <cstdio>
#include <map>
#include <mutex>
#include <set>
#include <string>
#include <string_view>
#include <utility>

namespace banz::core {

class RefusalLog {
public:
    // `part` names the part in every line ("grouped MoE"); lines go to `out`.
    explicit RefusalLog(std::string part, std::FILE* out = stderr) : part_(std::move(part)), out_(out) {}

    // Notes one refusal of `reason` on `unit`. Returns true when it printed a line.
    bool note(std::string_view reason, uint32_t unit);

    uint64_t count(std::string_view reason) const;  // refusals of `reason` so far, every unit
    uint64_t total() const;                         // refusals so far, every reason
    std::string summary() const;                    // "reason xN; reason xM" in reason order, empty when none

private:
    std::string                                   part_;
    std::FILE*                                    out_;
    mutable std::mutex                            mu_;
    std::map<std::string, uint64_t, std::less<>>  counts_;
    std::set<std::pair<std::string, uint32_t>>    seen_;
};

}  // namespace banz::core
