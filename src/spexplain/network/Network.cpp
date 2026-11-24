#include "Network.h"

#include <spexplain/common/Print.h>
#include <spexplain/common/Rational.h>
#include <spexplain/common/String.h>
#include <spexplain/common/Utils.h>

#include <algorithm>
#include <cassert>
#include <fstream>
#include <iostream>
#include <numeric>
#include <ranges>
#include <sstream>
#include <stdexcept>

namespace spexplain {
using namespace std::string_literals;

namespace {
    std::vector<std::string> split(std::string const & s, char delimiter) {
        std::vector<std::string> tokens;
        std::string token;
        std::istringstream tokenStream(s);
        while (std::getline(tokenStream, token, delimiter)) {
            tokens.push_back(token);
        }
        return tokens;
    }
    template<typename TTransform>
    auto parseValues(std::string const & str, TTransform transformation, char delimiter = ',') {
        auto valueRange =
            split(str, delimiter) | std::ranges::views::transform([&](auto const & s) { return transformation(s); });
        using valType = std::invoke_result_t<TTransform, std::string>;
        std::vector<valType> values;
        std::ranges::copy(valueRange, std::back_inserter(values));
        return values;
    }

} // namespace

std::unique_ptr<Network> Network::fromFile(std::string_view filename) {
    if (filename.ends_with(".onnx")) { return fromONNXFile(filename); }
    return fromNNetFile(filename);
}

/// Load neural network from .nnet file.
/// \param filename the path to the .nnet file
/// \return In-memory representation of the network
/// The file begins with header lines, some information about the network architecture, normalization information, and then model parameters. Line by line:
/// 1: Header text. This can be any number of lines so long as they begin with "//"
/// 2: Four values: Number of layers, number of inputs, number of outputs, and maximum layer size
/// 3: A sequence of values describing the network layer sizes. Begin with the input size, then the size of the first layer, second layer, and so on until the output layer size
/// 4: A flag that is no longer used, can be ignored
/// 5: Minimum values of inputs (used to keep inputs within expected range)
/// 6: Maximum values of inputs (used to keep inputs within expected range)
/// 7: Mean values of inputs and one value for all outputs (used for normalization)
/// 8: Range values of inputs and one value for all outputs (used for normalization)
/// 9+: Begin defining the weight matrix for the first layer, followed by the bias vector. The weights and biases for the second layer follow after, until the weights and biases for the output layer are defined.
std::unique_ptr<Network> Network::fromNNetFile(std::string_view filename) {
    std::ifstream file{std::string{filename}};
    if (not file.good()) { throw std::ifstream::failure{"Could not open model file " + std::string{filename}}; }

    std::string line;

    // Skip header lines
    while (std::getline(file, line)) {
        if (line.find("//") == std::string::npos) { break; }
    }

    std::vector<std::string> networkArchitecture = split(line, ',');
    assert(networkArchitecture.size() == 4);
    std::size_t numLayers =
        std::stoull(networkArchitecture[0]) + 1; // The format does not include input layer, but we do
    [[maybe_unused]] std::size_t numInputs = std::stoull(networkArchitecture[1]);
    [[maybe_unused]] std::size_t numOutputs = std::stoull(networkArchitecture[2]);

    // Specify layer sizes
    std::getline(file, line);
    auto layer_sizes = parseValues(line, [](auto const & val) { return std::stoull(val); });
    assert(layer_sizes.size() == numLayers);
    assert(layer_sizes.front() == numInputs);
    assert(layer_sizes.back() == numOutputs);

    // Flag that can be ignored
    std::getline(file, line);

    // Min and max input values
    auto transformation = [](auto const & val) { return decimalToFloat(val); };
    std::getline(file, line);
    auto inputMinValues = parseValues(line, transformation);
    std::getline(file, line);
    auto inputMaxValues = parseValues(line, transformation);
    assert(inputMinValues.size() == numInputs and inputMaxValues.size() == numInputs);

    // Skip normalization information
    for (int i = 0; i < 2; i++) {
        std::getline(file, line);
    }

    // Parse model parameters: fully connected layers, with ReLU after each but the last one
    Layers layers;
    for (auto layer = 0u; layer < numLayers - 1; layer++) {
        auto layerSize = layer_sizes.at(layer + 1);
        std::vector<AffineLayer::Row> rows(layerSize);

        // Parse weights
        for (auto i = 0u; i < layerSize; i++) {
            std::getline(file, line);
            std::vector<std::string> weightStrings = split(line, ',');
            for (auto const & weightString : weightStrings) {
                // The precision in which the network is executed
                rows[i].weights.push_back(decimalToFloat<Float>(weightString));
            }
        }

        // Parse biases
        for (auto i = 0u; i < layerSize; i++) {
            std::getline(file, line);
            std::vector<std::string> biasStrings = split(line, ',');
            std::string biasString = biasStrings[0];
            rows[i].bias = decimalToFloat<Float>(biasString);
        }

        layers.push_back(std::make_unique<AffineLayer>(layer_sizes.at(layer), std::move(rows)));
        if (layer + 1 < numLayers - 1) { layers.push_back(std::make_unique<ReLULayer>(layerSize)); }
    }
    file.close();

    return std::make_unique<Network>(std::move(inputMinValues), std::move(inputMaxValues), std::move(layers));
}

Network::Network(Vector<spexplain::Float> inputMinimums_, Vector<spexplain::Float> inputMaximums_, Layers layers_)
    : inputMinimums{std::move(inputMinimums_)},
      inputMaximums{std::move(inputMaximums_)},
      originalLayers{std::move(layers_)} {
    if (inputMinimums.size() != inputMaximums.size()) {
        throw std::invalid_argument{"The numbers of the input minimums and maximums differ"};
    }
    if (originalLayers.empty()) { throw std::invalid_argument{"The network has no layers"}; }
    if (originalLayers.back()->outputSize() == 2) {
        throw std::invalid_argument{"Networks with two outputs are not supported: a binary classifier has one output"};
    }

    initLayers();
}

void Network::initLayers() {
    layers.clear();
    layers.reserve(originalLayers.size());
    auto roundedIt = roundedLayers.begin();
    for (auto const & layerPtr : originalLayers) {
        Layer const * ptr = layerPtr.get();
        layerPtr->accept(Overloaded{
            [&](AffineLayer const &) {
                if (not isRounded()) { return; }
                assert(roundedIt != roundedLayers.end());
                ptr = roundedIt++->get();
            },
            [](ReLULayer const &) {},
            [](MaxPoolLayer const &) {},
        });
        layers.push_back(ptr);
    }
    assert(roundedIt == roundedLayers.end());

    reluLayerIndices.clear();
    fullyConnectedLayers.clear();
    std::size_t size = nInputs();
    bool fullyConnected = layers.size() % 2 == 1;
    for (std::size_t idx = 0; idx < layers.size(); ++idx) {
        Layer const & layer = *layers[idx];
        if (layer.inputSize() != size) {
            throw std::invalid_argument{"The input size of layer "s + std::to_string(idx) +
                                        " does not match the output size of the previous one: " +
                                        std::to_string(layer.inputSize()) + " != " + std::to_string(size)};
        }
        size = layer.outputSize();
        bool const affineExpected = idx % 2 == 0;
        layer.accept(Overloaded{
            [&](AffineLayer const & affineLayer) {
                fullyConnected = fullyConnected and affineExpected and affineLayer.isDense();
                if (fullyConnected) { fullyConnectedLayers.push_back(&affineLayer); }
            },
            [&](ReLULayer const &) {
                fullyConnected = fullyConnected and not affineExpected;
                reluLayerIndices.push_back(idx);
            },
            [&](MaxPoolLayer const &) { fullyConnected = false; },
        });
    }
    if (not fullyConnected) { fullyConnectedLayers.clear(); }
}

std::size_t Network::nClasses() const {
    std::size_t nOutputs_ = nOutputs();
    assert(nOutputs_ > 0);
    assert(nOutputs_ != 2);
    if (nOutputs_ == 1) { return 2; }
    return nOutputs_;
}

std::size_t Network::getLayerSize(std::size_t layerNum) const {
    if (layerNum == 0) { return nInputs(); }
    if (layerNum == nLayers() - 1) { return nOutputs(); }
    assert(layerNum <= nHiddenLayers());
    return layers[reluLayerIndices[layerNum - 1]]->outputSize();
}

AffineLayer const & Network::getFullyConnectedLayer(std::size_t layerNum) const {
    assert(isFullyConnected());
    assert(layerNum > 0 and layerNum < nLayers());
    return *fullyConnectedLayers[layerNum - 1];
}

void Network::setInputBounds(Vector<spexplain::Float> minimums, Vector<spexplain::Float> maximums) {
    if (minimums.size() != nInputs() or maximums.size() != nInputs()) {
        throw std::invalid_argument{
            "The numbers of the input minimums and maximums must be the number of the inputs: "s +
            std::to_string(nInputs())};
    }
    for (std::size_t idx = 0; idx < nInputs(); ++idx) {
        if (minimums[idx] > maximums[idx]) {
            throw std::invalid_argument{"The input minimum of x"s + std::to_string(idx + 1) +
                                        " is greater than its maximum"};
        }
    }
    inputMinimums = std::move(minimums);
    inputMaximums = std::move(maximums);

    // Computed over the input domain
    domainNeuronInputBoundsCache.clear();
    roundingErrorsCache.clear();
    if (isRounded()) { roundingErrorsCache.emplace(*roundingPlaces, computeRoundingErrors()); }
}

spexplain::Float Network::getInputLowerBound(std::size_t nodeIndex) const {
    assert(nodeIndex < getLayerSize(0));
    return inputMinimums.at(nodeIndex);
}

spexplain::Float Network::getInputUpperBound(std::size_t nodeIndex) const {
    assert(nodeIndex < getLayerSize(0));
    return inputMaximums.at(nodeIndex);
}

namespace {
    // The bounds of the row over the box of the inputs
    std::pair<Rational, Rational> affineBounds(AffineLayer::Row const & row, std::vector<Rational> const & prevLowers,
                                               std::vector<Rational> const & prevUppers) {
        assert(prevLowers.size() == prevUppers.size());
        Rational const b = floatToRational(row.bias);
        Rational lower = b;
        Rational upper = b;
        for (std::size_t i = 0; i < row.size(); ++i) {
            std::size_t const inIdx = row.inputIndex(i);
            assert(inIdx < prevLowers.size());
            Rational const w = floatToRational(row.weights[i]);
            if (w >= 0) {
                lower += w * prevLowers[inIdx];
                upper += w * prevUppers[inIdx];
            } else {
                lower += w * prevUppers[inIdx];
                upper += w * prevLowers[inIdx];
            }
        }
        return {std::move(lower), std::move(upper)};
    }
} // namespace

std::vector<Network::NeuronInputBounds> Network::computeHiddenNeuronInputBounds(Vector<spexplain::Float> const & inputLowers,
                                                                                Vector<spexplain::Float> const & inputUppers) const {
    assert(inputLowers.size() == nInputs());
    assert(inputUppers.size() == nInputs());

    std::vector<NeuronInputBounds> res;
    res.reserve(nHiddenLayers());
    if (nHiddenLayers() == 0) { return res; }

    NeuronInputBounds bounds;
    for (std::size_t i = 0; i < nInputs(); ++i) {
        bounds.lowers.push_back(decimalFloatToRational(inputLowers[i]));
        bounds.uppers.push_back(decimalFloatToRational(inputUppers[i]));
    }
    // The layers after the last hidden one do not matter
    for (std::size_t idx = 0; idx <= reluLayerIndices.back(); ++idx) {
        layers[idx]->accept(Overloaded{
            [&](AffineLayer const & layer) {
                NeuronInputBounds nextBounds;
                for (std::size_t node = 0; node < layer.outputSize(); ++node) {
                    auto [lower, upper] = affineBounds(layer.getRow(node), bounds.lowers, bounds.uppers);
                    nextBounds.lowers.push_back(std::move(lower));
                    nextBounds.uppers.push_back(std::move(upper));
                }
                bounds = std::move(nextBounds);
            },
            [&](ReLULayer const &) {
                res.push_back(bounds);
                // ReLU, monotone
                for (auto & lower : bounds.lowers) {
                    if (lower < 0) { lower = 0; }
                }
                for (auto & upper : bounds.uppers) {
                    if (upper < 0) { upper = 0; }
                }
            },
            // Monotone
            [&](MaxPoolLayer const & layer) {
                NeuronInputBounds nextBounds;
                for (std::size_t node = 0; node < layer.outputSize(); ++node) {
                    auto const & window = layer.getWindow(node);
                    assert(not window.empty());
                    Rational lower = bounds.lowers[window.front()];
                    Rational upper = bounds.uppers[window.front()];
                    for (std::size_t inIdx : window) {
                        if (bounds.lowers[inIdx] > lower) { lower = bounds.lowers[inIdx]; }
                        if (bounds.uppers[inIdx] > upper) { upper = bounds.uppers[inIdx]; }
                    }
                    nextBounds.lowers.push_back(std::move(lower));
                    nextBounds.uppers.push_back(std::move(upper));
                }
                bounds = std::move(nextBounds);
            },
        });
    }

    assert(res.size() == nHiddenLayers());
    return res;
}

std::vector<Network::NeuronInputBounds> const & Network::getHiddenNeuronInputBoundsInDomain() const {
    auto it = domainNeuronInputBoundsCache.find(roundingPlaces);
    if (it == domainNeuronInputBoundsCache.end()) {
        it = domainNeuronInputBoundsCache
                 .emplace(roundingPlaces, computeHiddenNeuronInputBounds(inputMinimums, inputMaximums))
                 .first;
    }
    return it->second;
}

std::size_t Network::roundingPlacesWithin(spexplain::Float tolerance) {
    assert(tolerance > 0);
    return binaryPlacesWithin(decimalFloatToRational(tolerance));
}

namespace {
    // The nearest multiple of 2^-places, half away from zero; exact in floats: the scaling by a power of two is exact,
    // and the result has at most the significant bits of the value
    Network::Float roundFloatToBinaryPlaces(Network::Float value, std::size_t places) {
        int const exp = static_cast<int>(places);
        Network::Float const res = std::ldexp(std::round(std::ldexp(value, exp)), -exp);
        assert(floatToRational(res) == roundToBinaryPlaces(floatToRational(value), places));
        return res;
    }
} // namespace

void Network::setRounding(std::optional<std::size_t> places) {
    if (places == roundingPlaces) { return; }
    roundingPlaces = places;
    roundedLayers.clear();
    if (not places) {
        initLayers();
        return;
    }

    for (auto const & layerPtr : originalLayers) {
        layerPtr->accept(Overloaded{
            [&](AffineLayer const & layer) {
                std::vector<AffineLayer::Row> rows;
                rows.reserve(layer.outputSize());
                for (std::size_t node = 0; node < layer.outputSize(); ++node) {
                    AffineLayer::Row row = layer.getRow(node);
                    for (auto & weight : row.weights) {
                        weight = roundFloatToBinaryPlaces(weight, *places);
                    }
                    row.bias = roundFloatToBinaryPlaces(row.bias, *places);
                    rows.push_back(std::move(row));
                }
                roundedLayers.push_back(std::make_unique<AffineLayer>(layer.inputSize(), std::move(rows)));
            },
            [](ReLULayer const &) {},
            [](MaxPoolLayer const &) {},
        });
    }
    initLayers();

    if (not roundingErrorsCache.contains(*places)) { roundingErrorsCache.emplace(*places, computeRoundingErrors()); }
}

std::size_t Network::getExactRoundingPlaces() const {
    std::size_t places = 0;
    auto const update = [&](Float val) {
        if (val == 0) { return; }
        // val = mantissa * 2^(exp - digits) with an integral mantissa
        int exp;
        std::frexp(val, &exp);
        int const fractionalBits = std::numeric_limits<Float>::digits - exp;
        if (fractionalBits > 0) { places = std::max(places, static_cast<std::size_t>(fractionalBits)); }
    };
    for (auto const & layerPtr : originalLayers) {
        layerPtr->accept(Overloaded{
            [&](AffineLayer const & layer) {
                for (std::size_t node = 0; node < layer.outputSize(); ++node) {
                    auto const & row = layer.getRow(node);
                    std::ranges::for_each(row.weights, update);
                    update(row.bias);
                }
            },
            [](ReLULayer const &) {},
            [](MaxPoolLayer const &) {},
        });
    }
    return places;
}

spexplain::Float Network::getOutputRoundingError() const {
    if (not isRounded()) { return 0; }
    return roundingErrorsCache.at(*roundingPlaces).output;
}

spexplain::Float Network::getOutputDifferenceRoundingError() const {
    if (not isRounded()) { return 0; }
    return roundingErrorsCache.at(*roundingPlaces).outputDifference;
}

Network::RoundingErrors Network::computeRoundingErrors() const {
    assert(isRounded());
    assert(layers.size() == originalLayers.size());

    // The bounds of the values of the previous layer of the original network, and of their errors in the rounded
    // network; rounded outwards to floats, s.t. the rationals do not grow across the layers
    Vector<spexplain::Float> lowerBounds = inputMinimums;
    Vector<spexplain::Float> upperBounds = inputMaximums;
    Vector<spexplain::Float> errors(nInputs(), 0);
    for (std::size_t idx = 0; idx < layers.size(); ++idx) {
        originalLayers[idx]->accept(Overloaded{
            [&](AffineLayer const & layer) {
                auto const & roundedLayer = static_cast<AffineLayer const &>(*layers[idx]);
                std::size_t const prevLayerSize = layer.inputSize();
                assert(lowerBounds.size() == prevLayerSize);

                std::vector<Rational> prevLowers, prevUppers, prevMagnitudes, prevErrors;
                for (std::size_t i = 0; i < prevLayerSize; ++i) {
                    prevLowers.push_back(decimalFloatToRational(lowerBounds[i]));
                    prevUppers.push_back(decimalFloatToRational(upperBounds[i]));
                    prevMagnitudes.push_back(std::max(abs(prevLowers.back()), abs(prevUppers.back())));
                    prevErrors.push_back(decimalFloatToRational(errors[i]));
                }

                Vector<spexplain::Float> currentLowerBounds, currentUpperBounds, currentErrors;
                for (std::size_t node = 0; node < layer.outputSize(); ++node) {
                    auto const & row = layer.getRow(node);
                    auto const & roundedRow = roundedLayer.getRow(node);
                    assert(roundedRow.size() == row.size());

                    Rational const b = floatToRational(row.bias);
                    Rational const roundedB = floatToRational(roundedRow.bias);

                    auto [lower, upper] = affineBounds(row, prevLowers, prevUppers);
                    // |W~ h~ + b~ - W h - b| <= |W~| |h~ - h| + |W~ - W| |h| + |b~ - b|
                    Rational error = abs(roundedB - b);
                    for (std::size_t i = 0; i < row.size(); ++i) {
                        std::size_t const inIdx = row.inputIndex(i);
                        assert(roundedRow.inputIndex(i) == inIdx);
                        Rational const w = floatToRational(row.weights[i]);
                        Rational const roundedW = floatToRational(roundedRow.weights[i]);
                        error += abs(roundedW) * prevErrors[inIdx] + abs(roundedW - w) * prevMagnitudes[inIdx];
                    }

                    currentLowerBounds.push_back(rationalToLowerFloat(lower));
                    currentUpperBounds.push_back(rationalToUpperFloat(upper));
                    currentErrors.push_back(rationalToUpperFloat(error));
                }

                lowerBounds = std::move(currentLowerBounds);
                upperBounds = std::move(currentUpperBounds);
                errors = std::move(currentErrors);
            },
            // ReLU is monotone and 1-Lipschitz (the errors stay)
            [&](ReLULayer const &) {
                for (auto & lower : lowerBounds) {
                    if (lower < 0) { lower = 0; }
                }
                for (auto & upper : upperBounds) {
                    if (upper < 0) { upper = 0; }
                }
            },
            // The maximum is monotone, and its error is at most the maximum error of the window
            [&](MaxPoolLayer const & layer) {
                Vector<spexplain::Float> currentLowerBounds, currentUpperBounds, currentErrors;
                for (std::size_t node = 0; node < layer.outputSize(); ++node) {
                    auto const & window = layer.getWindow(node);
                    assert(not window.empty());
                    spexplain::Float lower = lowerBounds[window.front()];
                    spexplain::Float upper = upperBounds[window.front()];
                    spexplain::Float error = errors[window.front()];
                    for (std::size_t inIdx : window) {
                        lower = std::max(lower, lowerBounds[inIdx]);
                        upper = std::max(upper, upperBounds[inIdx]);
                        error = std::max(error, errors[inIdx]);
                    }
                    currentLowerBounds.push_back(lower);
                    currentUpperBounds.push_back(upper);
                    currentErrors.push_back(error);
                }
                lowerBounds = std::move(currentLowerBounds);
                upperBounds = std::move(currentUpperBounds);
                errors = std::move(currentErrors);
            },
        });
    }

    assert(errors.size() == nOutputs());
    RoundingErrors res;
    res.output = *std::ranges::max_element(errors);
    // Not twice the maximum in floats: the decimal of the float may be below twice the rational
    Rational maxDifferenceError = 0;
    for (std::size_t i = 0; i < nOutputs(); ++i) {
        for (std::size_t j = i + 1; j < nOutputs(); ++j) {
            Rational const differenceError = decimalFloatToRational(errors[i]) + decimalFloatToRational(errors[j]);
            if (differenceError > maxDifferenceError) { maxDifferenceError = differenceError; }
        }
    }
    res.outputDifference = rationalToUpperFloat(maxDifferenceError);
    return res;
}

Network::Output Network::evaluate(Sample const & sample, EvalConfig const & conf) const {
    if (sample.size() != nInputs()) { throw std::logic_error("Input values do not have expected size!"); }

    bool const storeHiddenNeuronValues = conf.storeHiddenNeuronValues;

    std::vector<Vector<Float>> hiddenNeuronInputValues;
    std::vector<Vector<Float>> hiddenNeuronOutputValues;
    if (storeHiddenNeuronValues) {
        hiddenNeuronInputValues.reserve(nHiddenLayers());
        hiddenNeuronOutputValues.reserve(nHiddenLayers());
    }

    // As executed: the inputs converted to Float, and all the arithmetic in Float
    Vector<Float> values;
    values.reserve(sample.size());
    for (spexplain::Float val : sample) {
        values.push_back(static_cast<Float>(val));
    }
    for (std::size_t idx = 0; idx < layers.size(); ++idx) {
        Vector<Float> nextValues = layers[idx]->evaluate(values);
        if (storeHiddenNeuronValues and std::ranges::binary_search(reluLayerIndices, idx)) {
            hiddenNeuronInputValues.push_back(std::move(values));
            hiddenNeuronOutputValues.push_back(nextValues);
        }
        values = std::move(nextValues);
    }
    assert(values.size() == nOutputs());

    Classification cls = computeClassification(values);

    return {.classification = std::move(cls),
            .values = std::move(values),
            .hiddenNeuronInputValues = std::move(hiddenNeuronInputValues),
            .hiddenNeuronOutputValues = std::move(hiddenNeuronOutputValues)};
}

Network::Classification Network::computeClassification(Vector<Float> const & values) const {
    assert(nClasses() >= 2);
    if (nClasses() == 2) {
        return computeBinaryClassification(values);
    } else {
        return computeNonBinaryClassification(values);
    }
}

Network::Classification Network::computeBinaryClassification(Vector<Float> const & values) const {
    assert(values.size() == 1);
    auto const val = values.front();
    Network::Classification::Label label = (val < 0) ? 0 : 1;

    assert(label == 0 or label == 1);
    assert(label == (val >= 0));

    return {.label = label};
}

Network::Classification Network::computeNonBinaryClassification(Vector<Float> const & values) const {
    auto const it = std::ranges::max_element(values);
    auto dist = std::distance(values.begin(), it);
    Classification::Label label = dist;
    return {.label = label};
}

void Network::Sample::print(std::ostream & os) const {
    spexplain::print(os, *this);
}

Network::Float getOutputValue(Vector<Network::Float> const & values, std::size_t nodeIndex) {
    assert(nodeIndex < values.size());
    return values[nodeIndex];
}

Network::Float getHiddenNeuronValue(std::vector<Vector<Network::Float>> const & values, std::size_t layerNum,
                                    std::size_t nodeIndex) {
    std::size_t const hiddenLayerIdx = layerNum - 1;
    if (hiddenLayerIdx >= values.size()) {
        throw std::out_of_range{"Hidden layer index is out of range: "s + std::to_string(layerNum) +
                                " >= " + std::to_string(values.size() + 1)};
    }

    auto & layerNeuronValues = values[hiddenLayerIdx];
    return getOutputValue(layerNeuronValues, nodeIndex);
}

bool activatedHiddenNeuron(Network::Output const & output, std::size_t layerNum, std::size_t nodeIndex) {
    Network::Float const value = getHiddenNeuronOutputValue(output, layerNum, nodeIndex);
    assert(value >= 0);
    return value > Network::Float{0};
}

bool borderlineHiddenNeuron(Network::Output const & output, std::size_t layerNum, std::size_t nodeIndex) {
    static constexpr Network::Float epsilon = 1e-3;

    Network::Float const value = getHiddenNeuronInputValue(output, layerNum, nodeIndex);
    return value >= -epsilon and value <= epsilon;
}
} // namespace spexplain
