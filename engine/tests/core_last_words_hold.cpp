// Test module of core_last_words: glibc runs a dlopen'ed module's constructors under the loader's lock, so this one
// holds that lock for good. It first writes one byte to the fd named by LW_HOLD_FD, which tells the test it is there.
#include <cstdlib>

#include <unistd.h>

namespace {

[[gnu::constructor]] void hold_loader_lock() {
    const char* fd = std::getenv("LW_HOLD_FD");
    if (fd == nullptr) return;
    const char one = '1';
    (void)!::write(std::atoi(fd), &one, 1u);
    for (;;) ::pause();
}

}  // namespace
