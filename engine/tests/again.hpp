// SPDX-License-Identifier: Apache-2.0
// A test that starts itself again with other switches: a switch is read once a process, so on and off need two.
#pragma once

#include <sys/wait.h>
#include <unistd.h>

#include <cstdio>
#include <string>
#include <vector>

namespace again {

struct Out {
    int         code = -1;
    std::string text;  // stdout
};

// This program with the argument `part`, NAME=VALUE pairs set before; stderr goes where ours goes.
inline Out run(const std::string& part, const std::vector<std::pair<std::string, std::string>>& env) {
    char          self[4096];
    const ssize_t n = ::readlink("/proc/self/exe", self, sizeof(self) - 1u);
    int           fd[2];
    Out           out;
    if (n <= 0 || ::pipe(fd) != 0) return out;
    self[n]         = '\0';
    const pid_t pid = ::fork();
    if (pid == 0) {
        for (const auto& [name, value] : env) ::setenv(name.c_str(), value.c_str(), 1);
        ::dup2(fd[1], 1);
        ::close(fd[0]), ::close(fd[1]);
        ::execl(self, self, part.c_str(), static_cast<char*>(nullptr));
        ::_exit(127);
    }
    ::close(fd[1]);
    char buf[4096];
    for (ssize_t got = 0; (got = ::read(fd[0], buf, sizeof(buf))) > 0;) out.text.append(buf, size_t(got));
    ::close(fd[0]);
    int status = 0;
    if (pid > 0 && ::waitpid(pid, &status, 0) == pid && WIFEXITED(status)) out.code = WEXITSTATUS(status);
    return out;
}

}  // namespace again
