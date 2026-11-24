#ifndef SPEXPLAIN_NETWORK_H
#define SPEXPLAIN_NETWORK_H

#include "Layer.h"

#include <spexplain/common/Core.h>
#include <spexplain/common/Rational.h>

#include <iosfwd>
#include <map>
#include <memory>
#include <optional>
#include <string_view>
#include <vector>

namespace spexplain {
// A feedforward network: a chain of layers; the hidden layers are its ReLU layers
class Network {
public:
    // The floating-point type of the network as executed (cf. Layer::Float): of its parameters (weights and biases)
    // and of the values of its neurons. Overrides spexplain::Float within Network, which is kept for the data (the
    // samples, the input domain) and for the bounds; the floats are converted to spexplain::Float exactly
    using Float = Layer::Float;

    // The values of the data (the samples, the input domain) are Vector<spexplain::Float>, as read; in computations
    // they are either exact rationals, or converted to Float as the inputs of the executed network
    struct Sample : Vector<spexplain::Float> {
        using Base = Vector<spexplain::Float>;
        using Idx = size_type;

        using Base::Base;

        void print(std::ostream &) const;
    };

    // Owned by the network
    using Layers = std::vector<std::unique_ptr<Layer const>>;
    // The chain in use: the original layers, or, while rounded, the rounded affine layers in place of theirs (the
    // layers without parameters are shared with the original network); valid as long as the network
    using LayerPtrs = std::vector<Layer const *>;

    struct Classification {
        using Label = std::size_t;

        Label label;
    };

    using Classifications = std::vector<Classification>;

    struct Output {
        Classification classification;
        Vector<Float> values{};

        std::vector<Vector<Float>> hiddenNeuronInputValues{};
        std::vector<Vector<Float>> hiddenNeuronOutputValues{};
    };

    class Dataset;

    // By the file extension: .onnx, otherwise .nnet
    static std::unique_ptr<Network> fromFile(std::string_view filename);
    static std::unique_ptr<Network> fromNNetFile(std::string_view filename);
    // Implemented in OnnxParser.cpp
    static std::unique_ptr<Network> fromONNXFile(std::string_view filename);

    Network(Vector<spexplain::Float> inputMinimums, Vector<spexplain::Float> inputMaximums, Layers);

    std::size_t nInputs() const { return inputMinimums.size(); }
    std::size_t nOutputs() const { return layers.back()->outputSize(); }
    // Including the input and the output layer
    std::size_t nLayers() const { return nHiddenLayers() + 2; }
    std::size_t nHiddenLayers() const { return reluLayerIndices.size(); }

    std::size_t nClasses() const;

    // The input layer (0), the hidden layers (1, ..., nHiddenLayers()) and the output layer (nLayers() - 1)
    std::size_t getLayerSize(std::size_t layerNum) const;

    LayerPtrs const & getLayers() const { return layers; }

    // Affine and ReLU layers alternate, starting and ending with an affine layer, all the rows are dense
    bool isFullyConnected() const { return not fullyConnectedLayers.empty(); }
    // Only if isFullyConnected(): the affine layer that computes the inputs of the layer layerNum > 0
    AffineLayer const & getFullyConnectedLayer(std::size_t layerNum) const;

    spexplain::Float getInputLowerBound(std::size_t node) const;
    spexplain::Float getInputUpperBound(std::size_t node) const;
    Vector<spexplain::Float> const & getInputLowerBounds() const { return inputMinimums; }
    Vector<spexplain::Float> const & getInputUpperBounds() const { return inputMaximums; }

    // Replaces the input domain (and recomputes what is computed over it, e.g. the rounding errors)
    void setInputBounds(Vector<spexplain::Float> minimums, Vector<spexplain::Float> maximums);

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
    Classification computeClassification(Vector<Float> const &) const;
    Classification computeBinaryClassification(Vector<Float> const &) const;
    Classification computeNonBinaryClassification(Vector<Float> const &) const;

private:
    Vector<spexplain::Float> inputMinimums;
    Vector<spexplain::Float> inputMaximums;
    Layers originalLayers;
    // While rounded: the rounded affine layers
    Layers roundedLayers{};
    LayerPtrs layers{};
    // The positions in layers of the hidden (ReLU) layers
    std::vector<std::size_t> reluLayerIndices{};
    // Only if the network is fully connected: its affine layers
    std::vector<AffineLayer const *> fullyConnectedLayers{};

    // Sets layers from originalLayers and roundedLayers, and reluLayerIndices and fullyConnectedLayers from layers
    void initLayers();

    struct RoundingErrors {
        spexplain::Float output;
        spexplain::Float outputDifference;
    };

    RoundingErrors computeRoundingErrors() const;

    std::optional<std::size_t> roundingPlaces{};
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
