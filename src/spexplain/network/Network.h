#ifndef SPEXPLAIN_NETWORK_H
#define SPEXPLAIN_NETWORK_H

#include <spexplain/common/Core.h>
#include <spexplain/common/Rational.h>

#include <map>
#include <memory>
#include <optional>
#include <string_view>
#include <vector>

namespace spexplain {
class Network {
public:
    struct Values : std::vector<Float> {
        using Idx = size_type;

        using vector::vector;

        void print(std::ostream &) const;
    };

    struct Classification {
        using Label = std::size_t;

        Label label;
    };

    using Classifications = std::vector<Classification>;

    using Sample = Values;

    struct Output {
        using Values = Network::Values;

        Classification classification;
        Values values{};

        std::vector<Values> hiddenNeuronInputValues{};
        std::vector<Values> hiddenNeuronOutputValues{};
    };

    class Dataset;

    static std::unique_ptr<Network> fromNNetFile(std::string_view filename);

    std::size_t nInputs() const { return numInputs; }
    std::size_t nOutputs() const { return numOutputs; }
    std::size_t nLayers() const { return numLayers; }
    std::size_t nHiddenLayers() const { return nLayers() - 2; }

    std::size_t nClasses() const;

    std::size_t getLayerSize(std::size_t layerNum) const;

    Values const & getWeights(std::size_t layerNum, std::size_t nodeIndex) const;

    Float getBias(std::size_t layerNum, std::size_t nodeIndex) const;

    Float getInputLowerBound(std::size_t node) const;
    Float getInputUpperBound(std::size_t node) const;

    // The fewest binary places s.t. rounding to them is within the absolute tolerance (i.e. half of their unit is)
    static std::size_t roundingPlacesWithin(Float tolerance);

    // Rounds the weights and biases of the original network to the nearest multiples of 2^-places (half away from
    // zero; e.g. the tiny ones become zero), which are again floats (cf. NetworkFloat); and computes sound bounds of
    // the resulting error of the outputs over the input domain (by interval bound propagation in exact rationals,
    // cached per places); without places, restores the original network
    void setRounding(std::optional<std::size_t> places);
    std::optional<std::size_t> getRoundingPlaces() const { return roundingPlaces; }
    bool isRounded() const { return roundingPlaces.has_value(); }

    // The places from which the rounding does not change the original network
    std::size_t getExactRoundingPlaces() const;

    // Upper bounds (the decimals of the floats are) of the absolute difference of any output, resp. of the difference
    // of any two outputs, of the rounded network from the original network over the input domain (zero if not rounded)
    Float getOutputRoundingError() const;
    Float getOutputDifferenceRoundingError() const;

    // Sound bounds of the inputs of the hidden neurons (before the ReLU) over the box of the inputs (their decimals),
    // of the network as the engine encodes it (cf. floatToRational, decimalFloatToRational), by interval bound
    // propagation in exact rationals; per hidden layer (the first is layer 1)
    struct NeuronInputBounds {
        std::vector<Rational> lowers{};
        std::vector<Rational> uppers{};
    };
    std::vector<NeuronInputBounds> computeHiddenNeuronInputBounds(Values const & inputLowers,
                                                                  Values const & inputUppers) const;
    // The same over the input domain, cached per rounding places
    std::vector<NeuronInputBounds> const & getHiddenNeuronInputBoundsInDomain() const;

    struct EvalConfig {
        bool storeHiddenNeuronValues{false};
    };
    Output operator()(Sample const & sample) const { return evaluate(sample); }
    Output evaluate(Sample const & sample, EvalConfig const &) const;
    Output evaluate(Sample const & sample) const { return evaluate(sample, {}); }

protected:
    std::vector<Output::Values> computeOutputValues(Sample const &, EvalConfig const &) const;

    Classification computeClassification(Output::Values const &) const;
    Classification computeBinaryClassification(Output::Values const &) const;
    Classification computeNonBinaryClassification(Output::Values const &) const;

private:
    using Weights = std::vector<std::vector<Values>>;
    using Biases = std::vector<Values>;

    Network(std::size_t numInputs_, std::size_t numOutputs_, std::size_t numLayers_, std::size_t maxLayerSize_,
            Values inputMinimums_, Values inputMaximums_, Weights weights_, Biases biases_)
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
    Values inputMinimums;
    Values inputMaximums;
    Weights weights;
    Biases biases;

    struct RoundingErrors {
        Float output;
        Float outputDifference;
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

Float getOutputValue(Network::Output::Values const &, std::size_t nodeIndex);
inline Float getOutputValue(Network::Output const & output, std::size_t nodeIndex) {
    return getOutputValue(output.values, nodeIndex);
}

Float getHiddenNeuronValue(std::vector<Network::Output::Values> const &, std::size_t layerNum, std::size_t nodeIndex);
inline Float getHiddenNeuronInputValue(Network::Output const & output, std::size_t layerNum, std::size_t nodeIndex) {
    return getHiddenNeuronValue(output.hiddenNeuronInputValues, layerNum, nodeIndex);
}
inline Float getHiddenNeuronOutputValue(Network::Output const & output, std::size_t layerNum, std::size_t nodeIndex) {
    return getHiddenNeuronValue(output.hiddenNeuronOutputValues, layerNum, nodeIndex);
}

bool activatedHiddenNeuron(Network::Output const &, std::size_t layerNum, std::size_t nodeIndex);
// Borderline: the neuron's input at the sample is close to the threshold of its activation
// (called unstable in the prior notation, ATVA'26)
bool borderlineHiddenNeuron(Network::Output const &, std::size_t layerNum, std::size_t nodeIndex);
} // namespace spexplain

#endif // SPEXPLAIN_NETWORK_H
