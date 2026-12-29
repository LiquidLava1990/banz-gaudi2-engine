// SPDX-License-Identifier: Apache-2.0
// The thread that hands the lines of an input to its owner. It waits for the input and for its owner's end at once, so
// the owner's end stops and joins it while the input stays open: no line reaches an inbox that is gone, and no thread
// waits inside stdin's own lock, which the end of the process would wait for too. It reads the descriptor itself:
// nothing else may read the same input (std::cin would keep lines back).
#pragma once

#include <cerrno>
#include <cstdint>
#include <functional>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

#include <poll.h>
#include <sys/eventfd.h>
#include <unistd.h>

namespace banz::core::serve {

class LineReader {
public:
    // `line` gets each line without its newline (a last one without a newline too), `end` one call after the last.
    LineReader(int fd, std::function<void(std::string_view)> line, std::function<void()> end)
        : fd_(fd), line_(std::move(line)), end_(std::move(end)), wake_(::eventfd(0u, EFD_CLOEXEC)) {
        if (wake_ < 0) throw std::system_error(errno, std::generic_category(), "line reader: eventfd");
        thread_ = std::thread([this] { run(); });
    }
    ~LineReader() {
        const uint64_t one = 1u;
        while (::write(wake_, &one, sizeof one) < 0 && errno == EINTR) {}
        thread_.join();
        ::close(wake_);
    }
    LineReader(const LineReader&)            = delete;
    LineReader& operator=(const LineReader&) = delete;

private:
    // Waits for input; false: the owner ends.
    bool input_waits() const {
        pollfd on[2] = {{fd_, POLLIN, 0}, {wake_, POLLIN, 0}};
        while (::poll(on, 2u, -1) < 0 && errno == EINTR) {}
        return on[1].revents == 0;
    }

    void run() {
        std::vector<char> room(size_t(256u) << 10u);
        std::string       begun;  // a line whose newline has not come yet
        while (input_waits()) {
            const ssize_t n = ::read(fd_, room.data(), room.size());
            if (n < 0 && (errno == EINTR || errno == EAGAIN)) continue;
            if (n <= 0) {
                if (!begun.empty()) line_(begun);
                break;
            }
            split(std::string_view(room.data(), size_t(n)), begun);
        }
        end_();
    }

    void split(std::string_view got, std::string& begun) const {
        for (size_t nl = got.find('\n'); nl != std::string_view::npos; nl = got.find('\n')) {
            if (begun.empty()) {
                line_(got.substr(0u, nl));
            } else {
                line_(begun.append(got.substr(0u, nl)));
                begun.clear();
            }
            got.remove_prefix(nl + 1u);
        }
        begun.append(got);
    }

    int                                   fd_;
    std::function<void(std::string_view)> line_;
    std::function<void()>                 end_;
    int                                   wake_;
    std::thread                           thread_;
};

}  // namespace banz::core::serve
