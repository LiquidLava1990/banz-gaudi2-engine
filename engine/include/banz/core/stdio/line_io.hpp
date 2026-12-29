// SPDX-License-Identifier: Apache-2.0
// The stdio protocol's line plumbing: stdout taken over for JSON lines and the one line writer every frame goes
// through.
#pragma once

#include <cstdio>
#include <string_view>

#if defined(__unix__)
#include <unistd.h>
#endif

namespace banz::core::stdio {

// The process's stdout taken over for JSON lines: a FILE on a copy of fd 1, then fd 1 onto stderr, so prints from
// anywhere land on stderr. Named setting `line_buffered`: the redirected stdout line buffered. nullptr when dup, dup2
// or fdopen fails (each caller keeps its own answer: refuse to start, or write to stdout).
inline std::FILE* take_stdout(bool line_buffered) noexcept {
#if defined(__unix__)
    std::fflush(stdout);
    std::fflush(stderr);
    const int fd = ::dup(STDOUT_FILENO);
    if (fd < 0) return nullptr;
    if (::dup2(STDERR_FILENO, STDOUT_FILENO) < 0) {
        ::close(fd);
        return nullptr;
    }
    if (line_buffered) std::setvbuf(stdout, nullptr, _IOLBF, 0);
    std::FILE* f = ::fdopen(fd, "w");
    if (f == nullptr) ::close(fd);
    return f;
#else
    (void)line_buffered;
    return nullptr;
#endif
}

// One JSON line: the bytes, a newline, a flush. False when the bytes or the flush fail (a short write ends the line
// there, without its newline).
inline bool write_line(std::FILE* f, std::string_view json_line) noexcept {
    if (!json_line.empty() && std::fwrite(json_line.data(), 1u, json_line.size(), f) != json_line.size()) return false;
    std::fputc('\n', f);
    return std::fflush(f) == 0;
}

}  // namespace banz::core::stdio
