#include "Network.h"

#include <spexplain/common/Rational.h>
#include <spexplain/common/String.h>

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
    std::size_t numInputs = std::stoull(networkArchitecture[1]);
    std::size_t numOutputs = std::stoull(networkArchitecture[2]);
    std::size_t maxLayerSize = std::stoull(networkArchitecture[3]);

    // Specify layer sizes
    std::getline(file, line);
    auto layer_sizes = parseValues(line, [](auto const & val) { return std::stoull(val); });
    assert(layer_sizes.size() == numLayers);

    // Flag that can be ignored
    std::getline(file, line);

    // Min and max input values
    auto transformation = [](auto const & val) { return decimalToFloat(val); };
    std::getline(file, line);
    auto inputMinValues = static_cast<Values &&>(parseValues(line, transformation));
    std::getline(file, line);
    auto inputMaxValues = static_cast<Values &&>(parseValues(line, transformation));
    assert(inputMinValues.size() == numInputs and inputMaxValues.size() == numInputs);

    // Skip normalization information
    for (int i = 0; i < 2; i++) {
        std::getline(file, line);
    }

    // Parse model parameters
    Weights weights(numLayers);
    Biases biases(numLayers);
    for (auto layer = 0u; layer < numLayers - 1; layer++) {
        // Parse weights
        auto layerSize = layer_sizes.at(layer + 1);
        for (auto i = 0u; i < layerSize; i++) {
            std::getline(file, line);
            std::vector<std::string> weightStrings = split(line, ',');
            weights[layer].emplace_back();
            for (auto const & weightString : weightStrings) {
                // The precision in which the network is executed
                weights[layer][i].push_back(decimalToFloat<Float>(weightString));
            }
        }

        // Parse biases
        for (auto i = 0u; i < layerSize; i++) {
            std::getline(file, line);
            std::vector<std::string> biasStrings = split(line, ',');
            std::string biasString = biasStrings[0];
            biases[layer].push_back(decimalToFloat<Float>(biasString));
        }
    }
    file.close();

    return std::unique_ptr<Network>{new Network(numInputs, numOutputs, numLayers, maxLayerSize,
                                                std::move(inputMinValues), std::move(inputMaxValues),
                                                std::move(weights), std::move(biases))};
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
    assert(layerNum <= biases.size());
    return biases[layerNum - 1].size();
}

Network::Floats const & Network::getWeights(std::size_t layerNum, std::size_t nodeIndex) const {
    assert(layerNum > 0);
    assert(nodeIndex < getLayerSize(layerNum));
    return weights[layerNum - 1][nodeIndex];
}

Network::Float Network::getBias(std::size_t layerNum, std::size_t nodeIndex) const {
    assert(layerNum > 0);
    assert(nodeIndex < getLayerSize(layerNum));
    return biases[layerNum - 1][nodeIndex];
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
    // The bounds of w x + b over the box of x
    std::pair<Rational, Rational> affineBounds(Network::Floats const & nodeWeights, Network::Float bias,
                                               std::vector<Rational> const & prevLowers,
                                               std::vector<Rational> const & prevUppers) {
        assert(nodeWeights.size() == prevLowers.size());
        assert(nodeWeights.size() == prevUppers.size());
        Rational const b = floatToRational(bias);
        Rational lower = b;
        Rational upper = b;
        for (std::size_t i = 0; i < nodeWeights.size(); ++i) {
            Rational const w = floatToRational(nodeWeights[i]);
            if (w >= 0) {
                lower += w * prevLowers[i];
                upper += w * prevUppers[i];
            } else {
                lower += w * prevUppers[i];
                upper += w * prevLowers[i];
            }
        }
        return {std::move(lower), std::move(upper)};
    }
} // namespace

std::vector<Network::NeuronInputBounds> Network::computeHiddenNeuronInputBounds(Values const & inputLowers,
                                                                                Values const & inputUppers) const {
    assert(inputLowers.size() == nInputs());
    assert(inputUppers.size() == nInputs());
    std::size_t const nLayers_ = nLayers();

    std::vector<NeuronInputBounds> res;
    res.reserve(nHiddenLayers());
    std::vector<Rational> prevLowers, prevUppers;
    for (std::size_t i = 0; i < nInputs(); ++i) {
        prevLowers.push_back(decimalFloatToRational(inputLowers[i]));
        prevUppers.push_back(decimalFloatToRational(inputUppers[i]));
    }
    for (std::size_t layer = 1; layer < nLayers_ - 1; ++layer) {
        assert(prevLowers.size() == getLayerSize(layer - 1));
        NeuronInputBounds bounds;
        std::size_t const layerSize = getLayerSize(layer);
        for (std::size_t node = 0; node < layerSize; ++node) {
            auto [lower, upper] =
                affineBounds(weights[layer - 1][node], biases[layer - 1][node], prevLowers, prevUppers);
            bounds.lowers.push_back(std::move(lower));
            bounds.uppers.push_back(std::move(upper));
        }

        // ReLU, monotone
        prevLowers.clear();
        prevUppers.clear();
        for (std::size_t node = 0; node < layerSize; ++node) {
            prevLowers.push_back(bounds.lowers[node] < 0 ? Rational{0} : bounds.lowers[node]);
            prevUppers.push_back(bounds.uppers[node] < 0 ? Rational{0} : bounds.uppers[node]);
        }
        res.push_back(std::move(bounds));
    }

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
    if (not isRounded()) {
        originalWeights = weights;
        originalBiases = biases;
    }
    roundingPlaces = places;
    if (not places) {
        weights = std::move(originalWeights);
        biases = std::move(originalBiases);
        originalWeights.clear();
        originalBiases.clear();
        return;
    }

    for (std::size_t layer = 0; layer < weights.size(); ++layer) {
        for (std::size_t node = 0; node < weights[layer].size(); ++node) {
            for (std::size_t i = 0; i < weights[layer][node].size(); ++i) {
                weights[layer][node][i] = roundFloatToBinaryPlaces(originalWeights[layer][node][i], *places);
            }
            biases[layer][node] = roundFloatToBinaryPlaces(originalBiases[layer][node], *places);
        }
    }

    if (not roundingErrorsCache.contains(*places)) { roundingErrorsCache.emplace(*places, computeRoundingErrors()); }
}

std::size_t Network::getExactRoundingPlaces() const {
    Weights const & ws = isRounded() ? originalWeights : weights;
    Biases const & bs = isRounded() ? originalBiases : biases;
    std::size_t places = 0;
    auto const update = [&](Float val) {
        if (val == 0) { return; }
        // val = mantissa * 2^(exp - digits) with an integral mantissa
        int exp;
        std::frexp(val, &exp);
        int const fractionalBits = std::numeric_limits<Float>::digits - exp;
        if (fractionalBits > 0) { places = std::max(places, static_cast<std::size_t>(fractionalBits)); }
    };
    for (auto const & layerWeights : ws) {
        for (auto const & nodeWeights : layerWeights) {
            std::ranges::for_each(nodeWeights, update);
        }
    }
    for (auto const & layerBiases : bs) {
        std::ranges::for_each(layerBiases, update);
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
    std::size_t const nLayers_ = nLayers();

    // The bounds of the values of the previous layer of the original network, and of their errors in the rounded
    // network; rounded outwards to floats, s.t. the rationals do not grow across the layers
    Values lowerBounds = inputMinimums;
    Values upperBounds = inputMaximums;
    Values errors(nInputs(), 0);
    for (std::size_t layer = 1; layer < nLayers_; ++layer) {
        std::size_t const layerSize = getLayerSize(layer);
        std::size_t const prevLayerSize = getLayerSize(layer - 1);
        assert(lowerBounds.size() == prevLayerSize);

        std::vector<Rational> prevLowers, prevUppers, prevMagnitudes, prevErrors;
        for (std::size_t i = 0; i < prevLayerSize; ++i) {
            prevLowers.push_back(decimalFloatToRational(lowerBounds[i]));
            prevUppers.push_back(decimalFloatToRational(upperBounds[i]));
            prevMagnitudes.push_back(std::max(abs(prevLowers.back()), abs(prevUppers.back())));
            prevErrors.push_back(decimalFloatToRational(errors[i]));
        }

        Values currentLowerBounds, currentUpperBounds, currentErrors;
        for (std::size_t node = 0; node < layerSize; ++node) {
            auto const & nodeWeights = originalWeights[layer - 1][node];
            auto const & nodeRoundedWeights = weights[layer - 1][node];
            assert(nodeWeights.size() == prevLayerSize);
            assert(nodeRoundedWeights.size() == prevLayerSize);

            Rational const b = floatToRational(originalBiases[layer - 1][node]);
            Rational const roundedB = floatToRational(biases[layer - 1][node]);

            auto [lower, upper] = affineBounds(nodeWeights, originalBiases[layer - 1][node], prevLowers, prevUppers);
            // |W~ h~ + b~ - W h - b| <= |W~| |h~ - h| + |W~ - W| |h| + |b~ - b|
            Rational error = abs(roundedB - b);
            for (std::size_t i = 0; i < prevLayerSize; ++i) {
                Rational const w = floatToRational(nodeWeights[i]);
                Rational const roundedW = floatToRational(nodeRoundedWeights[i]);
                error += abs(roundedW) * prevErrors[i] + abs(roundedW - w) * prevMagnitudes[i];
            }

            bool const isOutputLayer = (layer == nLayers_ - 1);
            // ReLU is monotone and 1-Lipschitz
            if (not isOutputLayer) {
                if (lower < 0) { lower = 0; }
                if (upper < 0) { upper = 0; }
            }
            currentLowerBounds.push_back(rationalToLowerFloat(lower));
            currentUpperBounds.push_back(rationalToUpperFloat(upper));
            currentErrors.push_back(rationalToUpperFloat(error));
        }

        lowerBounds = std::move(currentLowerBounds);
        upperBounds = std::move(currentUpperBounds);
        errors = std::move(currentErrors);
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
    std::vector<Output::Values> allValues = computeOutputValues(sample, conf);
    assert(allValues.size() >= 1);
    assert(conf.storeHiddenNeuronValues or allValues.size() == 1);
    Output::Values values = std::move(allValues.back());
    assert(values.size() == nOutputs());

    Classification cls = computeClassification(values);

    std::vector<Output::Values> hiddenNeuronInputValues;
    std::vector<Output::Values> hiddenNeuronOutputValues;
    if (conf.storeHiddenNeuronValues) {
        allValues.pop_back();
        std::size_t const nHiddenLayers_ = nHiddenLayers();
        assert(allValues.size() == 2 * nHiddenLayers_);
        hiddenNeuronInputValues.reserve(nHiddenLayers_);
        hiddenNeuronOutputValues.reserve(nHiddenLayers_);
        for (std::size_t i = 0; i < nHiddenLayers_; ++i) {
            hiddenNeuronInputValues.push_back(std::move(allValues[i * 2]));
            hiddenNeuronOutputValues.push_back(std::move(allValues[i * 2 + 1]));
        }
    }

    return {.classification = std::move(cls),
            .values = std::move(values),
            .hiddenNeuronInputValues = std::move(hiddenNeuronInputValues),
            .hiddenNeuronOutputValues = std::move(hiddenNeuronOutputValues)};
}

std::vector<Network::Output::Values> Network::computeOutputValues(Sample const & sample,
                                                                  EvalConfig const & evalConf) const {
    std::size_t const nVars = nInputs();
    if (sample.size() != nVars) { throw std::logic_error("Input values do not have expected size!"); }

    bool const storeHiddenNeuronValues = evalConf.storeHiddenNeuronValues;

    static_assert(std::is_same_v<Floats, Output::Values>);

    std::size_t const nLayers_ = nLayers();
    std::size_t const nHiddenLayers_ = nHiddenLayers();

    // As executed: the inputs converted to Float, and all the arithmetic in Float
    Floats previousLayerValues;
    previousLayerValues.reserve(nVars);
    for (spexplain::Float val : sample) {
        previousLayerValues.push_back(static_cast<Float>(val));
    }
    Floats currentLayerValues;
    std::vector<Floats> outputValues;
    if (not storeHiddenNeuronValues) {
        outputValues.reserve(1);
    } else {
        outputValues.reserve(2 * nHiddenLayers_ + 1);
    }
    assert(nLayers_ == nHiddenLayers_ + 2);
    for (std::size_t layer = 1;; ++layer) {
        std::size_t const layerSize = getLayerSize(layer);
        for (std::size_t node = 0; node < layerSize; ++node) {
            auto const & incomingWeights = getWeights(layer, node);
            assert(incomingWeights.size() == previousLayerValues.size());
            Floats addends;
            for (auto i = 0u; i < incomingWeights.size(); ++i) {
                addends.push_back(incomingWeights[i] * previousLayerValues[i]);
            }
            Float sum = std::accumulate(addends.begin(), addends.end(), getBias(layer, node));
            currentLayerValues.push_back(sum);
        }

        assert(layer <= nLayers_ - 1);
        if (layer == nLayers_ - 1) { break; }

        if (storeHiddenNeuronValues) { outputValues.push_back(currentLayerValues); }
        std::transform(currentLayerValues.begin(), currentLayerValues.end(), currentLayerValues.begin(),
                       [](Float val) { return std::max(Float{0}, val); });
        if (storeHiddenNeuronValues) { outputValues.push_back(currentLayerValues); }
        previousLayerValues = std::move(currentLayerValues);
        currentLayerValues.clear();
    }
    assert(not storeHiddenNeuronValues or outputValues.size() == 2 * nHiddenLayers_);

    outputValues.push_back(std::move(currentLayerValues));

    return outputValues;
}

Network::Classification Network::computeClassification(Output::Values const & values) const {
    assert(nClasses() >= 2);
    if (nClasses() == 2) {
        return computeBinaryClassification(values);
    } else {
        return computeNonBinaryClassification(values);
    }
}

Network::Classification Network::computeBinaryClassification(Output::Values const & values) const {
    assert(values.size() == 1);
    auto const val = values.front();
    Network::Classification::Label label = (val < 0) ? 0 : 1;

    assert(label == 0 or label == 1);
    assert(label == (val >= 0));

    return {.label = label};
}

Network::Classification Network::computeNonBinaryClassification(Output::Values const & values) const {
    auto const it = std::ranges::max_element(values);
    auto dist = std::distance(values.begin(), it);
    Classification::Label label = dist;
    return {.label = label};
}

void Network::Values::print(std::ostream & os) const {
    assert(not empty());
    os << front();
    for (spexplain::Float val : *this | std::views::drop(1)) {
        os << ',' << val;
    }
}

Network::Float getOutputValue(Network::Output::Values const & values, std::size_t nodeIndex) {
    assert(nodeIndex < values.size());
    return values[nodeIndex];
}

Network::Float getHiddenNeuronValue(std::vector<Network::Output::Values> const & values, std::size_t layerNum,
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
