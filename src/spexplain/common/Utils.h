#ifndef SPEXPLAIN_COMMON_UTILS_H
#define SPEXPLAIN_COMMON_UTILS_H

#include "Macro.h"

#include <concepts>
#include <memory>

namespace spexplain {
template<typename Derived, typename Base>
    requires std::derived_from<Derived, Base>
void assignNew(std::unique_ptr<Base> & ptr, auto &&... args) {
    /*! not safe if Base is actually an even more derived type than Derived
    if (auto * derivedPtr = dynamic_cast<Derived *>(ptr.get())) {
        *derivedPtr = Derived{FORWARD(args)...};
        return;
    }
    */

    ptr = std::make_unique<Derived>(FORWARD(args)...);
}

// An overload set of function objects, e.g. of lambdas
template<typename... Fs>
struct Overloaded : Fs... {
    using Fs::operator()...;
};
// Not deduced without it by compilers without the class template argument deduction for aggregates (e.g. Apple Clang)
template<typename... Fs>
Overloaded(Fs...) -> Overloaded<Fs...>;
} // namespace spexplain

#endif // SPEXPLAIN_COMMON_UTILS_H
