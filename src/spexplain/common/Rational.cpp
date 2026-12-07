#include "Rational.h"

#include "String.h"

#include <common/StringConv.h>

#include <cassert>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <string>

namespace spexplain {
namespace {
    Rational decimalToRational(std::string const & decimal) {
        char * rationalString;
        opensmt::stringToRational(rationalString, decimal.c_str());
        auto res = Rational(rationalString);
        free(rationalString);
        return res;
    }
} // namespace

Rational floatToRational(Float value) {
    assert(std::isfinite(value));
    if (value == 0) { return 0; }
    // value = mantissa * 2^exponent with an integral mantissa (exact for any finite float)
    constexpr int digits = std::numeric_limits<Float>::digits;
    int exponent;
    auto const mantissa = static_cast<long long>(std::ldexp(std::frexp(value, &exponent), digits));
    exponent -= digits;

    mpz_t num;
    mpz_init_set_si(num, mantissa);
    mpz_t den;
    mpz_init_set_ui(den, 1);
    if (exponent >= 0) {
        mpz_mul_2exp(num, num, exponent);
    } else {
        mpz_mul_2exp(den, den, -exponent);
    }
    Rational res = Rational(num) / Rational(den);
    mpz_clear(num);
    mpz_clear(den);
    return res;
}

Rational decimalFloatToRational(Float value) {
    return decimalToRational(floatToDecimalString(value));
}
} // namespace spexplain
