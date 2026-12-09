#ifndef SPEXPLAIN_RATIONAL_H
#define SPEXPLAIN_RATIONAL_H

#include "Core.h"

#include <cstddef>

//+ ideally get rid of these
#include <common/numbers/FastRational.h>

namespace spexplain {
using Rational = opensmt::FastRational;

// The exact value of the float (a dyadic rational): the semantics of the network parameters (cf. Network::Float)
Rational floatToRational(Float);

// The decimal that the float stands for, i.e. exactly the decimals of the input files (cf. floatToDecimalString):
// the semantics of the data, the input domains and the bounds
Rational decimalFloatToRational(Float);

// The float whose decimal (cf. decimalFloatToRational) is the smallest one that is >= the value (resp. the largest <=)
Float rationalToUpperFloat(Rational const &);
Float rationalToLowerFloat(Rational const &);

// The fewest binary places s.t. rounding to them is within the absolute tolerance (i.e. half of their unit is)
std::size_t binaryPlacesWithin(Rational const & tolerance);

// The nearest multiple of 2^-places, half away from zero (e.g. the tiny values become zero)
Rational roundToBinaryPlaces(Rational const &, std::size_t places);
} // namespace spexplain

#endif // SPEXPLAIN_RATIONAL_H
