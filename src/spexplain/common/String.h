#ifndef SPEXPLAIN_STRING_H
#define SPEXPLAIN_STRING_H

#include "Print.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <cctype>
#include <cerrno>
#include <charconv>
#include <cmath>
#include <cstdlib>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>

using namespace std::string_literals;
using namespace std::string_view_literals;

namespace spexplain {
constexpr char const * whitespace = " \t\n\f\r\v";

inline std::string toString(printable auto const & arg) {
    std::ostringstream oss;
    arg.print(oss);
    return std::move(oss).str();
}

inline std::string_view toStringView(printable auto const & arg) {
    std::ostringstream oss;
    arg.print(oss);
    return std::move(oss).view();
}

inline std::string toLower(std::string_view sv) {
    std::string str{sv};
    std::ranges::transform(str, str.begin(), [](unsigned char c) { return std::tolower(c); });
    return str;
}

inline std::string toUpper(std::string_view sv) {
    std::string str{sv};
    std::ranges::transform(str, str.begin(), [](unsigned char c) { return std::toupper(c); });
    return str;
}

constexpr std::string_view ltrim(std::string_view sv) {
    size_t const pos = sv.find_first_not_of(whitespace);
    if (pos == std::string_view::npos) { return {}; }
    sv.remove_prefix(pos);
    return sv;
}

constexpr std::string_view rtrim(std::string_view sv) {
    size_t const pos = sv.find_last_not_of(whitespace);
    if (pos == std::string_view::npos) { return {}; }
    sv.remove_suffix(sv.size() - pos - 1);
    return sv;
}

constexpr std::string_view trim(std::string_view sv) {
    return rtrim(ltrim(sv));
}

// The float nearest to the decimal (rounded once, directly to the given type)
template<typename T = Float>
T decimalToFloat(std::string_view sv) {
    sv = trim(sv);
    if (not sv.empty() and sv.front() == '+') { sv.remove_prefix(1); }
    T value;
#if defined(__cpp_lib_to_chars) && __cpp_lib_to_chars >= 201611L
    auto const [end, ec] = std::from_chars(sv.data(), sv.data() + sv.size(), value);
    bool const valid = ec == std::errc{} and end == sv.data() + sv.size();
#else
    // Floating-point std::from_chars is missing in some standard libraries (e.g. libc++ of Xcode 15): the C library,
    // which also rounds correctly (in the "C" locale, which the engine never changes), restricted to the forms that
    // std::from_chars accepts (decimals, infinity and NaN; no whitespace or hexadecimal)
    auto const isDigit = [](char c) { return std::isdigit(static_cast<unsigned char>(c)); };
    std::size_t i = (not sv.empty() and sv.front() == '-');
    auto const isSpecial = [rest = sv.substr(i)] {
        std::string lower{rest};
        std::ranges::transform(lower, lower.begin(), [](unsigned char c) { return std::tolower(c); });
        return lower == "inf" or lower == "infinity" or lower == "nan";
    };
    std::size_t const intBegin = i;
    while (i < sv.size() and isDigit(sv[i])) {
        ++i;
    }
    std::size_t nDigits = i - intBegin;
    if (i < sv.size() and sv[i] == '.') {
        std::size_t const fracBegin = ++i;
        while (i < sv.size() and isDigit(sv[i])) {
            ++i;
        }
        nDigits += i - fracBegin;
    }
    bool valid = nDigits > 0;
    if (valid and i < sv.size() and (sv[i] == 'e' or sv[i] == 'E')) {
        ++i;
        if (i < sv.size() and (sv[i] == '+' or sv[i] == '-')) { ++i; }
        std::size_t const expBegin = i;
        while (i < sv.size() and isDigit(sv[i])) {
            ++i;
        }
        valid = i > expBegin;
    }
    valid = (valid and i == sv.size()) or isSpecial();
    if (valid) {
        std::string const str{sv};
        char * end;
        errno = 0;
        if constexpr (std::is_same_v<T, float>) {
            value = std::strtof(str.c_str(), &end);
        } else if constexpr (std::is_same_v<T, double>) {
            value = std::strtod(str.c_str(), &end);
        } else {
            static_assert(std::is_same_v<T, long double>);
            value = std::strtold(str.c_str(), &end);
        }
        // As std::from_chars, out of range if it overflows or underflows to zero (a subnormal is in range)
        valid = end == str.c_str() + str.size() and
                not(errno == ERANGE and (std::isinf(value) or value == 0) and not isSpecial());
    }
#endif
    if (not valid) { throw std::invalid_argument{"Not a decimal number: "s + std::string{sv}}; }
    return value;
}

// The shortest decimal (in fixed notation) that converts back to the same value, i.e. exactly the decimals of the input
// files (e.g. the dataset and the input domains), as long as they have at most 17 significant digits
inline std::string floatToDecimalString(Float value) {
    assert(std::isfinite(value));
    // On the stack; enough for the fixed notation of any double (at most 327 characters, the smallest subnormal)
    std::array<char, 330> str;
    auto const [end, ec] = std::to_chars(str.data(), str.data() + str.size(), value, std::chars_format::fixed);
    assert(ec == std::errc{});
    return std::string(str.data(), end);
}
} // namespace spexplain

#endif // SPEXPLAIN_STRING_H
