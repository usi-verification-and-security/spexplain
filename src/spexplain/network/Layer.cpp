#include "Layer.h"

#include <algorithm>
#include <numeric>
#include <ranges>
#include <stdexcept>

namespace spexplain {
AffineLayer::AffineLayer(std::size_t inputSize, std::vector<Row> rows_)
    : Layer{inputSize, rows_.size()},
      rows{std::move(rows_)} {
    for (Row const & row : rows) {
        if (row.isDense() and row.size() != inputSize) {
            throw std::invalid_argument{"Dense row of an affine layer does not match the size of its input"};
        }
        if (not row.isDense() and row.indices.size() != row.weights.size()) {
            throw std::invalid_argument{"Sparse row of an affine layer has different numbers of indices and weights"};
        }
        if (std::ranges::any_of(row.indices, [&](std::size_t idx) { return idx >= inputSize; })) {
            throw std::invalid_argument{"Sparse row of an affine layer refers to a node outside its input"};
        }
    }
}

bool AffineLayer::isDense() const {
    return std::ranges::all_of(rows, [](Row const & row) { return row.isDense(); });
}

Vector<AffineLayer::Float> AffineLayer::evaluate(Vector<Float> const & input) const {
    assert(input.size() == inputSize());
    Vector<Float> output;
    output.reserve(outputSize());
    for (Row const & row : rows) {
        Vector<Float> addends;
        addends.reserve(row.size());
        for (std::size_t i = 0; i < row.size(); ++i) {
            addends.push_back(row.weights[i] * input[row.inputIndex(i)]);
        }
        output.push_back(std::accumulate(addends.begin(), addends.end(), row.bias));
    }
    return output;
}

MaxPoolLayer::MaxPoolLayer(std::size_t inputSize, std::vector<Window> windows_)
    : Layer{inputSize, windows_.size()},
      windows{std::move(windows_)} {
    for (Window const & window : windows) {
        if (window.empty()) { throw std::invalid_argument{"Empty window of a max-pool layer"}; }
        if (std::ranges::any_of(window, [&](std::size_t idx) { return idx >= inputSize; })) {
            throw std::invalid_argument{"Window of a max-pool layer refers to a node outside its input"};
        }
    }
}

Vector<MaxPoolLayer::Float> MaxPoolLayer::evaluate(Vector<Float> const & input) const {
    assert(input.size() == inputSize());
    Vector<Float> output;
    output.reserve(outputSize());
    for (Window const & window : windows) {
        Float max = input[window.front()];
        for (std::size_t idx : window) {
            max = std::max(max, input[idx]);
        }
        output.push_back(max);
    }
    return output;
}

Vector<ReLULayer::Float> ReLULayer::evaluate(Vector<Float> const & input) const {
    assert(input.size() == inputSize());
    Vector<Float> output(input.size());
    std::ranges::transform(input, output.begin(), [](Float val) { return std::max(Float{0}, val); });
    return output;
}
} // namespace spexplain
