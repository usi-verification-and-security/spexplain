#include "Print.h"

#include "Rational.h"

#include <ostream>

namespace spexplain {
void printSmtLib2AsRational(std::ostream & os, Float val) {
    //+ to be consistent with BasicVerix, but ideally should not depend on OpenSMT
    auto const rat = decimalFloatToRational(val);
    // FastRational prints the large non-integer rationals as `n/d`, not in SMT-LIB, unlike integers
    auto const num = rat.get_num();
    auto const den = rat.get_den();
    if (den == 1) {
        os << num;
        return;
    }
    os << "(/ " << num << ' ' << den << ')';
}
} // namespace spexplain
