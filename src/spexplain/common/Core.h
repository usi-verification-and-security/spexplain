#ifndef SPEXPLAIN_CORE_H
#define SPEXPLAIN_CORE_H

#include <utility>
#include <vector>

namespace spexplain {
using Float = double;

// The container of numeric values (e.g. of a sample, of the weights of a neuron), with the type of the values explicit
// at each use; the single place to change the container
template<typename T>
using Vector = std::vector<T>;
} // namespace spexplain

#endif // SPEXPLAIN_CORE_H
