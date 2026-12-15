#ifndef XAI_SMT_VERIFIER_H
#define XAI_SMT_VERIFIER_H

#include <spexplain/network/Containers.h>
#include <spexplain/network/Network.h>

#include <chrono>
#include <memory>
#include <optional>
#include <vector>

namespace spexplain {
class Explanation;
class Framework;
} // namespace spexplain

//++ move into spexplain namespace
namespace xai::verifiers {

using NodeIndex = std::size_t;
using LayerIndex = std::size_t;

using spexplain::Float;

class Verifier {
public:
    enum class Answer { SAT, UNSAT, UNKNOWN, ERROR };

    Verifier() = default;
    virtual ~Verifier() = default;
    Verifier(Verifier const &) = delete;
    Verifier & operator=(Verifier const &) = delete;
    Verifier(Verifier &&) = default;
    Verifier & operator=(Verifier &&) = default;

    // Whether the verifier should encode hidden/output neurons, resp., using auxiliary variables
    void setEncodingNeuronVars(bool val = true) { _encodingNeuronVars = val; }
    void setEncodingOutputVars(bool val = true) { _encodingOutputVars = val; }
    void setEncodingReluLowerBounds(bool val = true) { _encodingReluLowerBounds = val; }

    bool encodingNeuronVars() const { return _encodingNeuronVars.value_or(defaultEncodingNeuronVars()); }
    bool encodingOutputVars() const { return _encodingOutputVars.value_or(defaultEncodingOutputVars()); }
    bool encodingReluLowerBounds() const { return _encodingReluLowerBounds.value_or(defaultEncodingReluLowerBounds()); }

    void allowNeuronVarsInExplanations(bool val = true) { _allowNeuronVarsInExplanations = val; }

    bool allowedNeuronVarsInExplanations() const { return _allowNeuronVarsInExplanations; }

    void fixNeuronActivation(LayerIndex, NodeIndex, bool activation);
    // Fixed, and implied by the scope (the scope constraints, incl. the box of --domain-epsilon, and the input domain),
    // hence its condition is not part of the explanation; unlike the explicitly fixed ones, it does not affect the
    // default encoding
    void fixImpliedNeuronActivation(LayerIndex, NodeIndex, bool activation);
    void guideNeuronActivation(LayerIndex, NodeIndex, bool activation);
    // Do not insert neuron activation if one already exists
    bool tryFixNeuronActivation(LayerIndex, NodeIndex, bool activation);
    bool tryGuideNeuronActivation(LayerIndex, NodeIndex, bool activation);

    // Explicitly fixed or implied
    std::optional<bool> getFixedNeuronActivation(LayerIndex, NodeIndex) const;
    bool isImpliedNeuronActivation(LayerIndex layer, NodeIndex node) const {
        return impliedNeuronActivations.contains(layer, node);
    }
    std::optional<bool> getGuidedNeuronActivation(LayerIndex, NodeIndex) const;

    virtual void assertGroundModel() {}
    virtual void assertSampleModel() = 0;

    void addUpperBound(LayerIndex layer, NodeIndex var, Float value, bool explanationTerm = false) {
        return addUpperBoundImpl(layer, var, value, false, explanationTerm);
    }
    void addLowerBound(LayerIndex layer, NodeIndex var, Float value, bool explanationTerm = false) {
        return addLowerBoundImpl(layer, var, value, false, explanationTerm);
    }
    void addStrictUpperBound(LayerIndex layer, NodeIndex var, Float value, bool explanationTerm = false) {
        return addUpperBoundImpl(layer, var, value, true, explanationTerm);
    }
    void addStrictLowerBound(LayerIndex layer, NodeIndex var, Float value, bool explanationTerm = false) {
        return addLowerBoundImpl(layer, var, value, true, explanationTerm);
    }
    virtual void addEquality(LayerIndex layer, NodeIndex var, Float value, bool explanationTerm = false) {
        addInterval(layer, var, value, value, explanationTerm);
    }
    virtual void addInterval(LayerIndex layer, NodeIndex var, Float lo, Float hi, bool explanationTerm = false) {
        addUpperBound(layer, var, hi, explanationTerm);
        addLowerBound(layer, var, lo, explanationTerm);
    }

    virtual void addClassificationConstraint(NodeIndex node, Float threshold) = 0;

    virtual void addConstraint(LayerIndex layer, std::vector<std::pair<NodeIndex, int>> lhs, Float rhs) = 0;

    virtual void init(spexplain::Network const &);

    virtual void push() { pushImpl(); }
    virtual void pop() { popImpl(); }

    virtual void setTimeLimit(std::chrono::milliseconds) {}

    virtual Answer check() {
        ++checksCount;
        return checkImpl();
    }

    std::size_t getChecksCount() const { return checksCount; }

    virtual std::unique_ptr<spexplain::Explanation> getScopeConstraints(spexplain::Framework const &);

    virtual void resetSampleQuery() {}
    virtual void resetSample();
    virtual void resetSampleModel() { resetSample(); }
    virtual void resetGroundModel() {}

    virtual void reset() {
        resetSampleModel();
        resetGroundModel();
    }

    virtual void printSmtLib2Query(std::ostream &) const = 0;

protected:
    spexplain::Network const & getNetwork() const;

    virtual bool defaultEncodingNeuronVars() const;
    virtual bool defaultEncodingOutputVars() const;
    virtual bool defaultEncodingReluLowerBounds() const;

    virtual void initImpl(spexplain::Network const &);

    // Explicitly fixed (not the implied ones, see impliedNeuronActivations)
    spexplain::NetworkMap<bool> fixedNeuronActivations;
    spexplain::NetworkMap<bool> impliedNeuronActivations;
    spexplain::NetworkMap<bool> guidedNeuronActivations;

    std::size_t checksCount{};

private:
    virtual void addUpperBoundImpl(LayerIndex layer, NodeIndex var, Float value, bool strict = false,
                                   bool explanationTerm = false) = 0;
    virtual void addLowerBoundImpl(LayerIndex layer, NodeIndex var, Float value, bool strict = false,
                                   bool explanationTerm = false) = 0;

    virtual void pushImpl() = 0;
    virtual void popImpl() = 0;

    virtual Answer checkImpl() = 0;

    spexplain::Network const * networkPtr;

    std::optional<bool> _encodingNeuronVars;
    std::optional<bool> _encodingOutputVars;
    std::optional<bool> _encodingReluLowerBounds;

    bool _allowNeuronVarsInExplanations{true};
};
} // namespace xai::verifiers

#endif // XAI_SMT_VERIFIER_H
