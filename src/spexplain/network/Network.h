#ifndef SPEXPLAIN_NETWORK_H
#define SPEXPLAIN_NETWORK_H

#include <spexplain/common/Core.h>
#include <spexplain/common/Rational.h>

#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <string_view>
#include <vector>

#ifndef SPEXPLAIN_NETWORK_FLOAT
#error "SPEXPLAIN_NETWORK_FLOAT is not defined"
#endif

namespace spexplain {
class Network {
public:
    // The floating-point type of the network as executed (set by CMake): of its parameters (weights and biases) and
    // of the values of its neurons. Overrides spexplain::Float within Network, which is kept for the data (the samples,
    // the input domain) and for the bounds; the floats are converted to spexplain::Float exactly
    using Float = SPEXPLAIN_NETWORK_FLOAT;
    static_assert(std::numeric_limits<Float>::radix == std::numeric_limits<spexplain::Float>::radix);
    static_assert(std::numeric_limits<Float>::digits <= std::numeric_limits<spexplain::Float>::digits);
    static_assert(std::numeric_limits<Float>::max_exponent <= std::numeric_limits<spexplain::Float>::max_exponent);
    static_assert(std::numeric_limits<Float>::min_exponent >= std::numeric_limits<spexplain::Float>::min_exponent);

    struct Classification {
        using Label = std::size_t;

        Label label;
    };

    using Classifications = std::vector<Classification>;

    // The values of the data (the samples, the input domain) are Vector<spexplain::Float>, as read; in computations
    // they are either exact rationals, or converted to Float as the inputs of the executed network
    struct Sample : Vector<spexplain::Float> {
        using Base = Vector<spexplain::Float>;
        using Idx = size_type;

        using Base::Base;

        void print(std::ostream &) const;
    };

    struct Output {
        Classification classification;
        Vector<Float> values{};

        std::vector<Vector<Float>> hiddenNeuronInputValues{};
        std::vector<Vector<Float>> hiddenNeuronOutputValues{};
    };

    class Dataset;

    static std::unique_ptr<Network> fromNNetFile(std::string_view filename);

    std::size_t nInputs() const { return numInputs; }
    std::size_t nOutputs() const { return numOutputs; }
    std::size_t nLayers() const { return numLayers; }
    std::size_t nHiddenLayers() const { return nLayers() - 2; }

    std::size_t nClasses() const;

    std::size_t getLayerSize(std::size_t layerNum) const;

    Vector<Float> const & getWeights(std::size_t layerNum, std::size_t nodeIndex) const;

    Float getBias(std::size_t layerNum, std::size_t nodeIndex) const;

    spexplain::Float getInputLowerBound(std::size_t node) const;
    spexplain::Float getInputUpperBound(std::size_t node) const;

    // The fewest binary places s.t. rounding to them is within the absolute tolerance (i.e. half of their unit is)
    static std::size_t roundingPlacesWithin(spexplain::Float tolerance);

    // Rounds the weights and biases of the original network to the nearest multiples of 2^-places (half away from
    // zero; e.g. the tiny ones become zero), which are again Float; and computes sound bounds of
    // the resulting error of the outputs over the input domain (by interval bound propagation in exact rationals,
    // cached per places); without places, restores the original network
    void setRounding(std::optional<std::size_t> places);
    std::optional<std::size_t> getRoundingPlaces() const { return roundingPlaces; }
    bool isRounded() const { return roundingPlaces.has_value(); }

    // The places from which the rounding does not change the original network
    std::size_t getExactRoundingPlaces() const;

    // Upper bounds (the decimals of the floats are) of the absolute difference of any output, resp. of the difference
    // of any two outputs, of the rounded network from the original network over the input domain (zero if not rounded)
    spexplain::Float getOutputRoundingError() const;
    spexplain::Float getOutputDifferenceRoundingError() const;

    // Sound bounds of the inputs of the hidden neurons (before the ReLU) over the box of the inputs (their decimals),
    // of the network as the engine encodes it (cf. floatToRational, decimalFloatToRational), by interval bound
    // propagation in exact rationals; per hidden layer (the first is layer 1)
    struct NeuronInputBounds {
        std::vector<Rational> lowers{};
        std::vector<Rational> uppers{};
    };
    std::vector<NeuronInputBounds> computeHiddenNeuronInputBounds(Vector<spexplain::Float> const & inputLowers,
                                                                  Vector<spexplain::Float> const & inputUppers) const;
    // The same over the input domain, cached per rounding places
    std::vector<NeuronInputBounds> const & getHiddenNeuronInputBoundsInDomain() const;

    struct EvalConfig {
        bool storeHiddenNeuronValues{false};
    };
    Output operator()(Sample const & sample) const { return evaluate(sample); }
    Output evaluate(Sample const & sample, EvalConfig const &) const;
    Output evaluate(Sample const & sample) const { return evaluate(sample, {}); }

protected:
    std::vector<Vector<Float>> computeOutputValues(Sample const &, EvalConfig const &) const;

    Classification computeClassification(Vector<Float> const &) const;
    Classification computeBinaryClassification(Vector<Float> const &) const;
    Classification computeNonBinaryClassification(Vector<Float> const &) const;

private:
    using Weights = std::vector<std::vector<Vector<Float>>>;
    using Biases = std::vector<Vector<Float>>;

    Network(std::size_t numInputs_, std::size_t numOutputs_, std::size_t numLayers_, std::size_t maxLayerSize_,
            Vector<spexplain::Float> inputMinimums_, Vector<spexplain::Float> inputMaximums_, Weights weights_,
            Biases biases_)
        : numInputs{numInputs_},
          numOutputs{numOutputs_},
          numLayers{numLayers_},
          maxLayerSize{maxLayerSize_},
          inputMinimums{std::move(inputMinimums_)},
          inputMaximums{std::move(inputMaximums_)},
          weights{std::move(weights_)},
          biases{std::move(biases_)} {}

    std::size_t numInputs;
    std::size_t numOutputs;
    std::size_t numLayers;
    std::size_t maxLayerSize;
    Vector<spexplain::Float> inputMinimums;
    Vector<spexplain::Float> inputMaximums;
    Weights weights;
    Biases biases;

    struct RoundingErrors {
        spexplain::Float output;
        spexplain::Float outputDifference;
    };

    RoundingErrors computeRoundingErrors() const;

    std::optional<std::size_t> roundingPlaces{};
    // The original parameters while rounded
    Weights originalWeights{};
    Biases originalBiases{};
    std::map<std::size_t, RoundingErrors> roundingErrorsCache{};
    // Keyed by the rounding places (none: the original network)
    mutable std::map<std::optional<std::size_t>, std::vector<NeuronInputBounds>> domainNeuronInputBoundsCache{};
};

Network::Float getOutputValue(Vector<Network::Float> const &, std::size_t nodeIndex);
inline Network::Float getOutputValue(Network::Output const & output, std::size_t nodeIndex) {
    return getOutputValue(output.values, nodeIndex);
}

Network::Float getHiddenNeuronValue(std::vector<Vector<Network::Float>> const &, std::size_t layerNum,
                                    std::size_t nodeIndex);
inline Network::Float getHiddenNeuronInputValue(Network::Output const & output, std::size_t layerNum,
                                                std::size_t nodeIndex) {
    return getHiddenNeuronValue(output.hiddenNeuronInputValues, layerNum, nodeIndex);
}
inline Network::Float getHiddenNeuronOutputValue(Network::Output const & output, std::size_t layerNum,
                                                 std::size_t nodeIndex) {
    return getHiddenNeuronValue(output.hiddenNeuronOutputValues, layerNum, nodeIndex);
}

bool activatedHiddenNeuron(Network::Output const &, std::size_t layerNum, std::size_t nodeIndex);
// Borderline: the neuron's input at the sample is close to the threshold of its activation
// (called unstable in the prior notation, ATVA'26)
bool borderlineHiddenNeuron(Network::Output const &, std::size_t layerNum, std::size_t nodeIndex);
} // namespace spexplain

#endif // SPEXPLAIN_NETWORK_H
