#ifndef SPEXPLAIN_CORE_H
#define SPEXPLAIN_CORE_H

#include <utility>

#ifndef SPEXPLAIN_NETWORK_FLOAT
#error "SPEXPLAIN_NETWORK_FLOAT is not defined"
#endif

namespace spexplain {
using Float = double;

// The floating-point type of the parameters of the networks (weights and biases), i.e. the precision in which the
// networks are executed (set by CMake); their values are stored as Float, which represents them exactly
using NetworkFloat = SPEXPLAIN_NETWORK_FLOAT;
static_assert(sizeof(NetworkFloat) <= sizeof(Float));
} // namespace spexplain

#endif // SPEXPLAIN_CORE_H
