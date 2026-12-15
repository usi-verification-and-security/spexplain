#ifndef SPEXPLAIN_RATIONAL_H
#define SPEXPLAIN_RATIONAL_H

#include "Core.h"

//+ ideally get rid of these
#include <common/numbers/FastRational.h>

namespace spexplain {
using Rational = opensmt::FastRational;

// The number as the engine encodes it (the network, the data, the input domains and the bounds)
//+ convert exactly: std::to_string rounds to 6 decimals, which also applies to the samples and to the weights,
// biases and bounds of the network, e.g. tight explanations may then not contain the original sample
Rational floatToRational(Float);
} // namespace spexplain

#endif // SPEXPLAIN_RATIONAL_H
