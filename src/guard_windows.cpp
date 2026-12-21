#include "fastnano.h"
#include <atomic>

// Preserve the engine's warm-up / replay boundary on Windows. The Linux
// glibc allocation interposer and GNU ld --wrap audit are Linux-only.
namespace fastnano {
static std::atomic<bool> frozen{false};
bool sealed() { return frozen.load(); }
void seal() { frozen.store(true); }
void unseal() { frozen.store(false); }
}
