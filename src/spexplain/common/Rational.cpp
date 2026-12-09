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

    Rational powerOfTwo(std::size_t exponent) {
        mpz_t pow;
        mpz_init_set_ui(pow, 1);
        mpz_mul_2exp(pow, pow, exponent);
        Rational res{pow};
        mpz_clear(pow);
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

namespace {
    template<bool upper>
    Float rationalToBoundingFloat(Rational const & val) {
        constexpr Float dir = upper ? std::numeric_limits<Float>::infinity() : -std::numeric_limits<Float>::infinity();
        Float res = val.get_d();
        assert(std::isfinite(res));
        // The conversion is approximate in both directions, so step until the decimal of the float bounds the value
        while (upper ? decimalFloatToRational(res) < val : val < decimalFloatToRational(res)) {
            res = std::nextafter(res, dir);
        }
        return res;
    }
} // namespace

Float rationalToUpperFloat(Rational const & val) {
    return rationalToBoundingFloat<true>(val);
}

Float rationalToLowerFloat(Rational const & val) {
    return rationalToBoundingFloat<false>(val);
}

std::size_t binaryPlacesWithin(Rational const & tolerance) {
    assert(tolerance > 0);
    Rational halfUnit{1, 2};
    std::size_t places = 0;
    for (; halfUnit > tolerance; ++places) {
        halfUnit /= 2;
    }
    return places;
}

Rational roundToBinaryPlaces(Rational const & value, std::size_t places) {
    Rational const scale = powerOfTwo(places);
    // Half away from zero
    Rational rounded = (abs(value) * scale + Rational{1, 2}).floor();
    if (value < 0) { rounded = -rounded; }
    return rounded / scale;
}
} // namespace spexplain
