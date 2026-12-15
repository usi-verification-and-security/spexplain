#include "Rational.h"

#include <common/StringConv.h>

#include <cstdlib>
#include <string>

namespace spexplain {
Rational floatToRational(Float value) {
    auto s = std::to_string(value);
    char * rationalString;
    opensmt::stringToRational(rationalString, s.c_str());
    auto res = Rational(rationalString);
    free(rationalString);
    return res;
}
} // namespace spexplain
