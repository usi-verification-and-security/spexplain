#ifndef SPEXPLAIN_RATIONAL_H
#define SPEXPLAIN_RATIONAL_H

#include "Core.h"

//+ ideally get rid of these
#include <common/numbers/FastRational.h>

namespace spexplain {
using Rational = opensmt::FastRational;

// The exact value of the float (a dyadic rational): the semantics of the network parameters (cf. Network::Float)
Rational floatToRational(Float);

// The decimal that the float stands for, i.e. exactly the decimals of the input files (cf. floatToDecimalString):
// the semantics of the data, the input domains and the bounds
Rational decimalFloatToRational(Float);
} // namespace spexplain

#endif // SPEXPLAIN_RATIONAL_H
