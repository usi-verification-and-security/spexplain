#include "OpenSMTVerifier.h"

#include <api/MainSolver.h>
#include <common/StringConv.h>
#include <common/TreeOps.h>
#include <logics/ArithLogic.h>
#include <logics/LogicFactory.h>
#include <rewriters/Substitutor.h>

#include <spexplain/common/Macro.h>
#include <spexplain/common/Rational.h>
#include <spexplain/common/Utils.h>
#include <spexplain/framework/explanation/ConjunctExplanation.h>
#include <spexplain/framework/explanation/opensmt/FormulaExplanation.h>

#include <algorithm>
#include <ranges>
#include <string>
#include <unordered_map>
#include <unordered_set>

namespace xai::verifiers {

using namespace opensmt;

// The data, the input domains and the bounds are decimals (the network parameters are the exact values of the floats,
// cf. spexplain::Network::Float)
using spexplain::AffineLayer;
using spexplain::decimalFloatToRational;
using spexplain::MaxPoolLayer;
using spexplain::Overloaded;
using spexplain::ReLULayer;

class OpenSMTVerifier::OpenSMTImpl {
public:
    OpenSMTImpl(OpenSMTVerifier & verifier_) : verifier{verifier_} {}

    bool contains(PTRef const &, NodeIndex) const;

    std::size_t termSizeOf(PTRef const &) const;

    void assertSampleModel();

    void setUnsatCoreFilter(std::vector<NodeIndex> const &);

    void addTerm(PTRef const &);
    void addExplanationTerm(PTRef const &, std::string termNamePrefix = "");

    PTRef makeUpperBound(LayerIndex layer, NodeIndex node, Float value, bool strict = false) {
        return makeUpperBound(layer, node, decimalFloatToRational(value), strict);
    }
    PTRef makeLowerBound(LayerIndex layer, NodeIndex node, Float value, bool strict = false) {
        return makeLowerBound(layer, node, decimalFloatToRational(value), strict);
    }
    PTRef makeEquality(LayerIndex layer, NodeIndex node, Float value) {
        return makeEquality(layer, node, decimalFloatToRational(value));
    }
    PTRef makeInterval(LayerIndex layer, NodeIndex node, Float lo, Float hi) {
        return makeInterval(layer, node, decimalFloatToRational(lo), decimalFloatToRational(hi));
    }
    PTRef makeUpperBound(LayerIndex layer, NodeIndex node, FastRational value, bool strict = false);
    PTRef makeLowerBound(LayerIndex layer, NodeIndex node, FastRational value, bool strict = false);
    PTRef makeEquality(LayerIndex layer, NodeIndex node, FastRational value) {
        FastRational valueCp = value;
        return makeInterval(layer, node, std::move(value), std::move(valueCp));
    }
    PTRef makeInterval(LayerIndex layer, NodeIndex node, FastRational lo, FastRational hi);

    PTRef addUpperBound(LayerIndex layer, NodeIndex node, Float value, bool strict = false,
                        bool explanationTerm = false);
    PTRef addLowerBound(LayerIndex layer, NodeIndex node, Float value, bool strict = false,
                        bool explanationTerm = false);
    PTRef addEquality(LayerIndex layer, NodeIndex node, Float value, bool explanationTerm = false);
    PTRef addInterval(LayerIndex layer, NodeIndex node, Float lo, Float hi, bool explanationTerm = false);

    void addClassificationConstraint(NodeIndex node, Float threshold);

    void addConstraint(LayerIndex layer, std::vector<std::pair<NodeIndex, int>> lhs, Float rhs);

    void addGuidance(PTRef const &);

    void init();

    void push();
    void pop();

    void setTimeLimit(std::chrono::milliseconds);

    Answer check();

    void resetSampleQuery();
    void resetSample();
    void resetSampleModel();

    std::unique_ptr<spexplain::Explanation> getScopeConstraints(spexplain::Framework const &);

    std::unique_ptr<UnsatCore> getUnsatCore() const;

    opensmt::MainSolver const & getSolver() const { return *solver; }
    opensmt::MainSolver & getSolver() { return *solver; }

    void printSmtLib2Query(std::ostream &) const;

    std::string explanationTermToSmtLib2String(PTRef const &) const;

private:
    //! sync with the framework
    static std::string inputVarName(NodeIndex node) { return "x" + std::to_string(node + 1); }

    static std::string neuronVarName(LayerIndex layer, NodeIndex node, std::string basename = "n") {
        return "l" + std::to_string(layer) + "_" + std::move(basename) + std::to_string(node + 1);
    }

    // The neuron variables of explanations are their own auxiliaries, not the neurons of the network
    static std::string explanationNeuronVarName(LayerIndex layer, NodeIndex node) {
        return "_" + neuronVarName(layer, node);
    }

    std::string makeExplanationTermName(std::string prefix = "") {
        return prefix + "t" + std::to_string(explanationTerms.size() - 1);
    }

    bool storingNeuronTerms() const {
        if (not verifier.encodingNeuronVars()) { return true; }
        if (verifier.fixedNeuronActivations.empty()) { return false; }
        return not verifier.allowedNeuronVarsInExplanations();
    }

    bool containsInputLowerBound(PTRef term) const { return inputVarLowerBoundToIndex.contains(term); }
    bool containsInputUpperBound(PTRef term) const { return inputVarUpperBoundToIndex.contains(term); }
    bool containsInputEquality(PTRef term) const { return inputVarEqualityToIndex.contains(term); }
    bool containsInputInterval(PTRef term) const { return inputVarIntervalToIndex.contains(term); }
    NodeIndex nodeIndexOfInputLowerBound(PTRef term) const { return inputVarLowerBoundToIndex.at(term); }
    NodeIndex nodeIndexOfInputUpperBound(PTRef term) const { return inputVarUpperBoundToIndex.at(term); }
    NodeIndex nodeIndexOfInputEquality(PTRef term) const { return inputVarEqualityToIndex.at(term); }
    NodeIndex nodeIndexOfInputInterval(PTRef term) const { return inputVarIntervalToIndex.at(term); }

    PTRef encodeNeuron(LayerIndex layer, NodeIndex node, PTRef neuronVar, PTRef varInput, PTRef termInput);

    std::vector<PTRef> makeDefinitionsOfUsedNeuronVars() const;

    OpenSMTVerifier & verifier;

    std::unique_ptr<ArithLogic> logic;
    std::unique_ptr<MainSolver> solver;
    std::unique_ptr<SMTConfig> config;

    std::vector<PTRef> inputVars;
    std::vector<std::vector<PTRef>> neuronVars;
    std::vector<std::vector<PTRef>> neuronTerms;
    std::vector<PTRef> outputVarsOrTerms;
    std::vector<std::size_t> layerSizes;
    // Whether the inputs of the next neurons may contain if-then-else terms of an encoded max-pool layer
    bool maxPoolEncoded = false;

    std::unordered_map<PTRef, NodeIndex, PTRefHash> inputVarsMap;
    std::unordered_map<PTRef, std::pair<LayerIndex, NodeIndex>, PTRefHash> neuronVarsMap;
    std::unordered_map<PTRef, PTRef, PTRefHash> neuronVarInputsMap;
    std::unordered_map<PTRef, PTRef, PTRefHash> fixedNeuronVarDefinitionsMap;
    std::unordered_map<PTRef, NodeIndex, PTRefHash> outputVarsMap;

    std::vector<PTRef> scopeConstraints;

    std::vector<NodeIndex> unsatCoreNodeFilter;

    std::vector<PTRef> explanationTerms;
    std::unordered_map<PTRef, std::size_t, PTRefHash> unsatCoreNonFilteredTermsToIndex;
    std::unordered_map<PTRef, std::size_t, PTRefHash> unsatCoreFilteredTermsToIndex;

    std::unordered_map<PTRef, NodeIndex, PTRefHash> inputVarLowerBoundToIndex;
    std::unordered_map<PTRef, NodeIndex, PTRefHash> inputVarUpperBoundToIndex;
    std::unordered_map<PTRef, NodeIndex, PTRefHash> inputVarEqualityToIndex;
    std::unordered_map<PTRef, NodeIndex, PTRefHash> inputVarIntervalToIndex;
};

OpenSMTVerifier::OpenSMTVerifier() : pimpl{std::make_unique<OpenSMTImpl>(*this)} {}

OpenSMTVerifier::~OpenSMTVerifier() {}

bool OpenSMTVerifier::contains(PTRef const & term, NodeIndex node) const {
    return pimpl->contains(term, node);
}

std::size_t OpenSMTVerifier::termSizeOf(PTRef const & term) const {
    return pimpl->termSizeOf(term);
}

void OpenSMTVerifier::assertSampleModel() {
    pimpl->assertSampleModel();
}

void OpenSMTVerifier::setUnsatCoreFilter(std::vector<NodeIndex> const & filter) {
    pimpl->setUnsatCoreFilter(filter);
}

void OpenSMTVerifier::addTerm(PTRef const & term) {
    pimpl->addTerm(term);
}

void OpenSMTVerifier::addExplanationTerm(PTRef const & term, std::string termNamePrefix) {
    pimpl->addExplanationTerm(term, std::move(termNamePrefix));
}

void OpenSMTVerifier::addUpperBoundImpl(LayerIndex layer, NodeIndex var, Float value, bool strict,
                                        bool explanationTerm) {
    pimpl->addUpperBound(layer, var, value, strict, explanationTerm);
}

void OpenSMTVerifier::addLowerBoundImpl(LayerIndex layer, NodeIndex var, Float value, bool strict,
                                        bool explanationTerm) {
    pimpl->addLowerBound(layer, var, value, strict, explanationTerm);
}

void OpenSMTVerifier::addEquality(LayerIndex layer, NodeIndex var, Float value, bool explanationTerm) {
    pimpl->addEquality(layer, var, value, explanationTerm);
}

void OpenSMTVerifier::addInterval(LayerIndex layer, NodeIndex var, Float lo, Float hi, bool explanationTerm) {
    pimpl->addInterval(layer, var, lo, hi, explanationTerm);
}

void OpenSMTVerifier::addClassificationConstraint(NodeIndex node, Float threshold = 0) {
    pimpl->addClassificationConstraint(node, threshold);
}

void OpenSMTVerifier::addConstraint(LayerIndex layer, std::vector<std::pair<NodeIndex, int>> lhs, Float rhs) {
    pimpl->addConstraint(layer, lhs, rhs);
}

void OpenSMTVerifier::addGuidance(PTRef const & term) {
    pimpl->addGuidance(term);
}

void OpenSMTVerifier::initImpl(spexplain::Network const & nw) {
    UnsatCoreVerifier::initImpl(nw);
    pimpl->init();
}

void OpenSMTVerifier::pushImpl() {
    pimpl->push();
}

void OpenSMTVerifier::popImpl() {
    pimpl->pop();
}

void OpenSMTVerifier::setTimeLimit(std::chrono::milliseconds limit) {
    pimpl->setTimeLimit(limit);
}

Verifier::Answer OpenSMTVerifier::checkImpl() {
    return pimpl->check();
}

void OpenSMTVerifier::resetSampleQuery() {
    pimpl->resetSampleQuery();
    UnsatCoreVerifier::resetSampleQuery();
}

void OpenSMTVerifier::resetSample() {
    pimpl->resetSample();
    UnsatCoreVerifier::resetSample();
}

void OpenSMTVerifier::resetSampleModel() {
    pimpl->resetSampleModel();
    UnsatCoreVerifier::resetSampleModel();
}

std::unique_ptr<spexplain::Explanation> OpenSMTVerifier::getScopeConstraints(spexplain::Framework const & fw) {
    return pimpl->getScopeConstraints(fw);
}

std::unique_ptr<UnsatCore> OpenSMTVerifier::getUnsatCore() const {
    return pimpl->getUnsatCore();
}

opensmt::MainSolver const & OpenSMTVerifier::getSolver() const {
    return pimpl->getSolver();
}

opensmt::MainSolver & OpenSMTVerifier::getSolver() {
    return pimpl->getSolver();
}

void OpenSMTVerifier::printSmtLib2Query(std::ostream & os) const {
    return pimpl->printSmtLib2Query(os);
}

std::string OpenSMTVerifier::explanationTermToSmtLib2String(PTRef const & term) const {
    return pimpl->explanationTermToSmtLib2String(term);
}

/*
 * Actual implementation
 */

namespace { // Helper methods
    Verifier::Answer toAnswer(sstat res) {
        if (res == s_False) { return Verifier::Answer::UNSAT; }
        if (res == s_True) { return Verifier::Answer::SAT; }
        if (res == s_Error) { return Verifier::Answer::ERROR; }
        if (res == s_Undef) { return Verifier::Answer::UNKNOWN; }
        return Verifier::Answer::UNKNOWN;
    }
} // namespace

bool OpenSMTVerifier::OpenSMTImpl::contains(PTRef const & term, NodeIndex node) const {
    auto & inputVar = inputVars.at(node);
    return logic->contains(term, inputVar);
}

std::size_t OpenSMTVerifier::OpenSMTImpl::termSizeOf(PTRef const & term) const {
    Pterm const & pterm = logic->getPterm(term);

    if (logic->isAtom(term)) { return 1; }

    if (logic->isNot(term)) {
        assert(pterm.size() == 1);
        auto & negTerm = *pterm.begin();
        assert(not logic->isNot(negTerm));
        // just care about no. literals, so ignore the negations themselves
        return termSizeOf(negTerm);
    }

    assert(logic->isAnd(term) or logic->isOr(term));
    std::size_t totalSize{};
    for (PTRef const & argTerm : pterm) {
        totalSize += termSizeOf(argTerm);
    }
    return totalSize;
}

//+ move some common parts into assertGroundModel, but incremental assertions seem much slower
void OpenSMTVerifier::OpenSMTImpl::assertSampleModel() {
    auto const & network = verifier.getNetwork();
    std::size_t const nLayers = network.nLayers();

    bool const encodeNeuronVars = verifier.encodingNeuronVars();
    bool const encodeOutputVars = verifier.encodingOutputVars();
    bool const storeNeuronTerms = storingNeuronTerms();

    // Store information about layer sizes
    layerSizes.clear();
    for (LayerIndex layer = 0u; layer < nLayers; ++layer) {
        layerSizes.push_back(network.getLayerSize(layer));
    }

    // create input variables
    for (NodeIndex i = 0u; i < network.getLayerSize(0); ++i) {
        auto name = inputVarName(i);
        PTRef var = logic->mkRealVar(name.c_str());
        inputVars.push_back(var);
        auto [it, inserted] = inputVarsMap.emplace(var, i);
        assert(inserted);
    }

    // Collect hard bounds on inputs
    std::vector<PTRef> bounds;
    assert(network.getLayerSize(0) == inputVars.size());
    for (NodeIndex i = 0; i < inputVars.size(); ++i) {
        Float lb = network.getInputLowerBound(i);
        Float ub = network.getInputUpperBound(i);
        bounds.push_back(logic->mkGeq(inputVars[i], logic->mkRealConst(decimalFloatToRational(lb))));
        bounds.push_back(logic->mkLeq(inputVars[i], logic->mkRealConst(decimalFloatToRational(ub))));
    }
    addTerm(logic->mkAnd(bounds));

    auto makeInputF = [this](std::vector<PTRef> const & previousLayerRefs, AffineLayer::Row const & row,
                             PTRef biasTerm) {
        std::vector<PTRef> addends;
        addends.reserve(row.size() + 1);
        addends.push_back(biasTerm);

        for (std::size_t j = 0; j < row.size(); ++j) {
            PTRef weightTerm = logic->mkRealConst(spexplain::floatToRational(row.weights[j]));
            std::size_t const idx = row.inputIndex(j);
            assert(idx < previousLayerRefs.size());
            PTRef addend = logic->mkTimes(weightTerm, previousLayerRefs[idx]);
            addends.push_back(addend);
        }

        return logic->mkPlus(addends);
    };

    // The values of the previous layer as neuron variables and/or terms, starting with the input variables
    std::vector<PTRef> previousLayerVars = inputVars;
    std::vector<PTRef> previousLayerTerms = inputVars;
    // An affine layer is applied only by the next layer, node by node (the order of the created terms is then the same
    // as if the affine layer were part of the next one)
    AffineLayer const * pendingAffineLayerPtr = nullptr;
    // The inputs of the node of the next layer, as terms over the neuron variables and/or over the terms
    auto makeNodeInputsF = [&](NodeIndex node, bool overVars, bool overTerms) -> std::pair<PTRef, PTRef> {
        if (not pendingAffineLayerPtr) {
            return {overVars ? previousLayerVars.at(node) : PTRef_Undef,
                    overTerms ? previousLayerTerms.at(node) : PTRef_Undef};
        }

        auto const & row = pendingAffineLayerPtr->getRow(node);
        PTRef biasTerm = logic->mkRealConst(spexplain::floatToRational(row.bias));
        PTRef varsInput = overVars ? makeInputF(previousLayerVars, row, biasTerm) : PTRef_Undef;
        PTRef termsInput = overTerms ? makeInputF(previousLayerTerms, row, biasTerm) : PTRef_Undef;
        return {varsInput, termsInput};
    };
    auto applyPendingAffineLayerF = [&] {
        if (not pendingAffineLayerPtr) { return; }
        std::size_t const layerSize = pendingAffineLayerPtr->outputSize();
        std::vector<PTRef> currentLayerVars;
        std::vector<PTRef> currentLayerTerms;
        for (NodeIndex node = 0u; node < layerSize; ++node) {
            auto [varsInput, termsInput] = makeNodeInputsF(node, encodeNeuronVars, storeNeuronTerms);
            currentLayerVars.push_back(varsInput);
            currentLayerTerms.push_back(termsInput);
        }
        previousLayerVars = std::move(currentLayerVars);
        previousLayerTerms = std::move(currentLayerTerms);
        pendingAffineLayerPtr = nullptr;
    };
    // The maximum of a window as nested if-then-else terms (no auxiliary variables that could appear in explanations)
    auto makeMaxF = [this](std::vector<PTRef> const & previousLayerRefs, MaxPoolLayer::Window const & window) {
        PTRef max = previousLayerRefs.at(window.front());
        for (std::size_t idx : window | std::views::drop(1)) {
            PTRef const ref = previousLayerRefs.at(idx);
            max = logic->mkIte(logic->mkGeq(max, ref), max, ref);
        }
        return max;
    };
    auto applyMaxPoolLayerF = [&](MaxPoolLayer const & maxPoolLayer) {
        applyPendingAffineLayerF();
        std::size_t const layerSize = maxPoolLayer.outputSize();
        std::vector<PTRef> currentLayerVars;
        std::vector<PTRef> currentLayerTerms;
        for (NodeIndex node = 0u; node < layerSize; ++node) {
            auto const & window = maxPoolLayer.getWindow(node);
            if (encodeNeuronVars) { currentLayerVars.push_back(makeMaxF(previousLayerVars, window)); }
            if (storeNeuronTerms) { currentLayerTerms.push_back(makeMaxF(previousLayerTerms, window)); }
        }
        if (encodeNeuronVars) { previousLayerVars = std::move(currentLayerVars); }
        if (storeNeuronTerms) { previousLayerTerms = std::move(currentLayerTerms); }
        maxPoolEncoded = true;
    };

    // Create representation for each neuron in hidden layers, from input to output layers
    std::size_t const nHiddenLayers = network.nHiddenLayers();
    if (encodeNeuronVars) {
        neuronVars.reserve(nHiddenLayers + 1);
        neuronVars.emplace_back();
    }
    if (storeNeuronTerms) {
        neuronTerms.reserve(nHiddenLayers + 1);
        neuronTerms.emplace_back();
    }
    LayerIndex layer = 0u;
    auto applyReLULayerF = [&](ReLULayer const & reluLayer) {
        ++layer;
        std::size_t const layerSize = reluLayer.outputSize();
        assert(layerSize == network.getLayerSize(layer));
        [[maybe_unused]]
        std::vector<PTRef> currentLayerVars;
        [[maybe_unused]]
        std::vector<PTRef> currentLayerTerms;
        if (encodeNeuronVars) { currentLayerVars.reserve(layerSize); }
        if (storeNeuronTerms) { currentLayerTerms.reserve(layerSize); }
        for (NodeIndex node = 0u; node < layerSize; ++node) {
            auto [neuronVarsInput, neuronTermsInput] = makeNodeInputsF(node, encodeNeuronVars, storeNeuronTerms);

            PTRef neuronVar = PTRef_Undef;
            if (encodeNeuronVars) {
                auto neuronName = neuronVarName(layer, node);
                neuronVar = logic->mkRealVar(neuronName.c_str());
                currentLayerVars.push_back(neuronVar);
                auto [it, inserted] = neuronVarsMap.emplace(neuronVar, std::make_pair(layer, node));
                assert(inserted);
                neuronVarInputsMap.emplace(neuronVar, neuronVarsInput);
            }

            [[maybe_unused]]
            PTRef neuronTerm = encodeNeuron(layer, node, neuronVar, neuronVarsInput, neuronTermsInput);
            assert(storeNeuronTerms == (neuronTerm != PTRef_Undef));
            if (not storeNeuronTerms) { continue; }
            assert(not logic->isVar(neuronTerm));
            assert(logic->getSortRef(neuronTerm) != logic->getSort_bool());
            currentLayerTerms.push_back(neuronTerm);
        }
        pendingAffineLayerPtr = nullptr;

        assert(encodeNeuronVars or currentLayerVars.empty());
        if (encodeNeuronVars) {
            neuronVars.push_back(currentLayerVars);
            previousLayerVars = std::move(currentLayerVars);
        }
        assert(storeNeuronTerms or currentLayerTerms.empty());
        if (storeNeuronTerms) {
            neuronTerms.push_back(currentLayerTerms);
            previousLayerTerms = std::move(currentLayerTerms);
        }
    };
    for (auto const & layerPtr : network.getLayers()) {
        layerPtr->accept(Overloaded{
            [&](AffineLayer const & affineLayer) {
                applyPendingAffineLayerF();
                pendingAffineLayerPtr = &affineLayer;
            },
            applyReLULayerF,
            applyMaxPoolLayerF,
        });
    }
    assert(layer == nHiddenLayers);

    // Create representation of the outputs (without RELU!)
    auto lastLayerSize = network.nOutputs();
    outputVarsOrTerms.clear();
    for (NodeIndex node = 0u; node < lastLayerSize; ++node) {
        PTRef input = [&] {
            if (encodeNeuronVars) {
                return makeNodeInputsF(node, true, false).first;
            } else {
                assert(storeNeuronTerms);
                return makeNodeInputsF(node, false, true).second;
            }
        }();

        if (encodeOutputVars) {
            auto name = "o" + std::to_string(node + 1);
            PTRef var = logic->mkRealVar(name.c_str());
            outputVarsOrTerms.push_back(var);
            auto [it, inserted] = outputVarsMap.emplace(var, node);
            assert(inserted);

            addTerm(logic->mkEq(var, input));
        } else {
            outputVarsOrTerms.push_back(input);
        }
    }
}

PTRef OpenSMTVerifier::OpenSMTImpl::encodeNeuron(LayerIndex layer, NodeIndex node, PTRef neuronVar, PTRef varInput,
                                                 PTRef termInput) {
    assert(layer > 0);

    // Construct lazily on demand, input may be large
    static auto const activeCondF = [](ArithLogic & logic_, PTRef input, PTRef zero) {
        return logic_.mkGeq(input, zero);
    };
    static auto const inactiveCondF = [](ArithLogic & logic_, PTRef input, PTRef zero) {
        return logic_.mkNot(activeCondF(logic_, input, zero));
    };

    static auto const activeEqF = [](ArithLogic & logic_, PTRef neuronVar_, PTRef varInput) {
        return logic_.mkEq(neuronVar_, varInput);
    };
    static auto const inactiveEqF = [](ArithLogic & logic_, PTRef neuronVar_, PTRef zero) {
        return logic_.mkEq(neuronVar_, zero);
    };

    static auto const iteF = [](ArithLogic & logic_, PTRef activeCond, PTRef input, PTRef zero) {
        return logic_.mkIte(activeCond, input, zero);
    };

    bool const encodeNeuronVars = verifier.encodingNeuronVars();
    bool const encodeReluLowerBounds = verifier.encodingReluLowerBounds();
    bool const storeNeuronTerms = storingNeuronTerms();
    assert(encodeNeuronVars or storeNeuronTerms);

    assert(encodeNeuronVars == (neuronVar != PTRef_Undef));
    assert(encodeNeuronVars == (varInput != PTRef_Undef));
    assert(storeNeuronTerms == (termInput != PTRef_Undef));

    auto const & network = verifier.getNetwork();

    PTRef zero = logic->getTerm_RealZero();

    PTRef condInput = storeNeuronTerms ? termInput : varInput;

    if (auto optFixedActivation = verifier.getFixedNeuronActivation(layer, node)) {
        PTRef cond;
        PTRef neuronTerm;
        PTRef def;
        if (*optFixedActivation) {
            if (encodeNeuronVars) { def = activeEqF(*logic, neuronVar, varInput); }
            cond = activeCondF(*logic, condInput, zero);
            assert(not storeNeuronTerms or condInput == termInput);
            neuronTerm = storeNeuronTerms ? termInput : PTRef_Undef;
        } else {
            if (encodeNeuronVars) { def = inactiveEqF(*logic, neuronVar, zero); }
            cond = inactiveCondF(*logic, condInput, zero);
            neuronTerm = storeNeuronTerms ? zero : PTRef_Undef;
        }
        if (encodeNeuronVars) {
            addTerm(def);
            // The explanations contain the definition only if they use the neuron variable
            fixedNeuronVarDefinitionsMap.emplace(neuronVar, def);
        }

        // This can happen if there is a mismatch between float and real computation of the activation
        // We only detect the cases when it is simplified to false
        if (logic->isFalse(cond)) {
            throw std::runtime_error{"Attempt to fix "s + (*optFixedActivation ? "active" : "inactive") +
                                     " neuron condition that is false: layer=" + std::to_string(layer) +
                                     " node=" + std::to_string(node)};
        }
        // An implied condition is not part of the explanation
        if (not logic->isTrue(cond) and not verifier.isImpliedNeuronActivation(layer, node)) {
            scopeConstraints.push_back(cond);
        }

        return neuronTerm;
    }

    PTRef activeCond;
    PTRef inactiveCond;
    if (storeNeuronTerms or not(encodeNeuronVars and encodeReluLowerBounds)) {
        activeCond = activeCondF(*logic, condInput, zero);
        inactiveCond = inactiveCondF(*logic, condInput, zero);
    }

    PTRef activeLeq;
    PTRef inactiveLeq;
    if (encodeNeuronVars) {
        if (encodeReluLowerBounds) {
            // Hard constraints
            PTRef activeGeq = logic->mkGeq(neuronVar, varInput);
            PTRef inactiveGeq = logic->mkGeq(neuronVar, zero);

            // Constraints that depend on activation
            activeLeq = logic->mkLeq(neuronVar, varInput);
            inactiveLeq = logic->mkLeq(neuronVar, zero);

            addTerm(activeGeq);
            addTerm(inactiveGeq);

            addTerm(logic->mkOr(activeLeq, inactiveLeq));
        } else {
            // Constraints that depend on activation
            PTRef activeEq = activeEqF(*logic, neuronVar, varInput);
            PTRef inactiveEq = inactiveEqF(*logic, neuronVar, zero);

            PTRef activeImpl = logic->mkImpl(activeCond, activeEq);
            PTRef inactiveImpl = logic->mkImpl(inactiveCond, inactiveEq);

            addTerm(activeImpl);
            addTerm(inactiveImpl);
        }
    }

    if (auto optGuidedActivation = verifier.getGuidedNeuronActivation(layer, node)) {
        PTRef guidance;
        if (*optGuidedActivation) {
            guidance = encodeNeuronVars and encodeReluLowerBounds ? activeLeq : activeCond;
        } else {
            guidance = encodeNeuronVars and encodeReluLowerBounds ? inactiveLeq : inactiveCond;
        }
        // The condition is not present in the assertions literally if it is only a part of the neuron term (without
        // the neuron variables) or if it contains if-then-else terms (of the max-pool layers or of the neuron terms),
        // which OpenSMT rewrites. A decision preference of a term that is not asserted crashes OpenSMT with
        // interpolation (partition index -1 in MainSolver::giveToSolver), so a fresh Boolean variable equivalent to
        // the condition is guided instead.
        //+ guide the condition directly once OpenSMT supports such decision preferences
        if (not encodeNeuronVars or maxPoolEncoded or (storeNeuronTerms and layer > 1)) {
            PTRef guidanceVar = logic->mkBoolVar(neuronVarName(layer, node, "g").c_str());
            addTerm(logic->mkEq(guidanceVar, guidance));
            guidance = guidanceVar;
        }
        addGuidance(guidance);
    }

    if (not storeNeuronTerms) { return PTRef_Undef; }

    return iteF(*logic, activeCond, termInput, zero);
}

void OpenSMTVerifier::OpenSMTImpl::setUnsatCoreFilter(std::vector<NodeIndex> const & filter) {
    unsatCoreNodeFilter = filter;
}

void OpenSMTVerifier::OpenSMTImpl::addTerm(PTRef const & term) {
    solver->addAssertion(term);
}

void OpenSMTVerifier::OpenSMTImpl::addExplanationTerm(PTRef const & term, std::string termNamePrefix) {
    addTerm(term);
    std::size_t const termIdx = explanationTerms.size();
    explanationTerms.push_back(term);

    if (not unsatCoreNodeFilter.empty()) {
        if (std::ranges::none_of(unsatCoreNodeFilter, [this, &term](NodeIndex node) { return contains(term, node); })) {
            unsatCoreFilteredTermsToIndex[term] = termIdx;
            return;
        }
    }
    unsatCoreNonFilteredTermsToIndex[term] = termIdx;

    [[maybe_unused]] bool const success =
        solver->tryAddTermNameFor(term, makeExplanationTermName(std::move(termNamePrefix)));
    assert(success);
}

PTRef OpenSMTVerifier::OpenSMTImpl::makeUpperBound(LayerIndex layer, NodeIndex node, FastRational value, bool strict) {
    if (layer != 0 and layer != layerSizes.size() - 1) { throw std::logic_error("Unimplemented!"); }
    PTRef var = layer == 0 ? inputVars.at(node) : outputVarsOrTerms.at(node);
    PTRef val = logic->mkRealConst(value);
    return strict ? logic->mkLt(var, val) : logic->mkLeq(var, val);
}

PTRef OpenSMTVerifier::OpenSMTImpl::makeLowerBound(LayerIndex layer, NodeIndex node, FastRational value, bool strict) {
    if (layer != 0 and layer != layerSizes.size() - 1) { throw std::logic_error("Unimplemented!"); }
    PTRef var = layer == 0 ? inputVars.at(node) : outputVarsOrTerms.at(node);
    PTRef val = logic->mkRealConst(value);
    return strict ? logic->mkGt(var, val) : logic->mkGeq(var, val);
}

PTRef OpenSMTVerifier::OpenSMTImpl::makeInterval(LayerIndex layer, NodeIndex node, FastRational lo, FastRational hi) {
    PTRef lterm = makeLowerBound(layer, node, std::move(lo));
    PTRef uterm = makeUpperBound(layer, node, std::move(hi));
    return logic->mkAnd(lterm, uterm);
}

PTRef OpenSMTVerifier::OpenSMTImpl::addUpperBound(LayerIndex layer, NodeIndex node, Float value, bool strict,
                                                  bool explanationTerm) {
    PTRef term = makeUpperBound(layer, node, value, strict);
    if (not explanationTerm) {
        addTerm(term);
        return term;
    }

    assert(layer == 0);
    assert(not(strict and explanationTerm));
    addExplanationTerm(term, "u_");
    auto const [_, inserted] = inputVarUpperBoundToIndex.emplace(term, node);
    assert(inserted);

    return term;
}

PTRef OpenSMTVerifier::OpenSMTImpl::addLowerBound(LayerIndex layer, NodeIndex node, Float value, bool strict,
                                                  bool explanationTerm) {
    PTRef term = makeLowerBound(layer, node, value, strict);
    if (not explanationTerm) {
        addTerm(term);
        return term;
    }

    assert(layer == 0);
    assert(not(strict and explanationTerm));
    addExplanationTerm(term, "l_");
    auto const [_, inserted] = inputVarLowerBoundToIndex.emplace(term, node);
    assert(inserted);

    return term;
}

PTRef OpenSMTVerifier::OpenSMTImpl::addEquality(LayerIndex layer, NodeIndex node, Float value, bool explanationTerm) {
    PTRef term = makeEquality(layer, node, value);
    if (not explanationTerm) {
        addTerm(term);
        return term;
    }

    assert(layer == 0);
    addExplanationTerm(term, "e_");
    auto const [_, inserted] = inputVarEqualityToIndex.emplace(term, node);
    assert(inserted);

    return term;
}

PTRef OpenSMTVerifier::OpenSMTImpl::addInterval(LayerIndex layer, NodeIndex node, Float lo, Float hi,
                                                bool explanationTerm) {
    PTRef term = makeInterval(layer, node, lo, hi);
    if (not explanationTerm) {
        addTerm(term);
        return term;
    }

    assert(layer == 0);
    addExplanationTerm(term, "i_");
    auto const [_, inserted] = inputVarIntervalToIndex.emplace(term, node);
    assert(inserted);

    return term;
}

void OpenSMTVerifier::OpenSMTImpl::addClassificationConstraint(NodeIndex node, Float threshold = 0.0) {
    // Ensure the node index is within the range of outputVarsOrTerms
    if (node >= outputVarsOrTerms.size()) {
        throw std::out_of_range("Node index is out of range for outputVarsOrTerms.");
    }

    PTRef targetNodeVar = outputVarsOrTerms[node];
    std::vector<PTRef> constraints;

    for (size_t i = 0; i < outputVarsOrTerms.size(); ++i) {
        if (i != node) {
            // Create a constraint: (outputVarsOrTerms[i] - targetNodeVar) >= threshold
            // The other classes must not reach the class (non-strict: regardless of how ties are broken)
            PTRef diff = logic->mkMinus(outputVarsOrTerms[i], targetNodeVar);
            PTRef thresholdConst = logic->mkRealConst(decimalFloatToRational(threshold));
            PTRef constraint = logic->mkGeq(diff, thresholdConst);
            constraints.push_back(constraint);
        }
    }

    if (!constraints.empty()) {
        PTRef combinedConstraint = logic->mkOr(constraints);
        addTerm(combinedConstraint);
    }
}

void OpenSMTVerifier::OpenSMTImpl::addConstraint(LayerIndex layer, std::vector<std::pair<NodeIndex, int>> lhs,
                                                 Float rhs) {
    throw std::logic_error("Unimplemented!");
}

void OpenSMTVerifier::OpenSMTImpl::addGuidance(PTRef const & term) {
    solver->addDecisionPreference(term);
}

void OpenSMTVerifier::OpenSMTImpl::push() {
    solver->push();
}

void OpenSMTVerifier::OpenSMTImpl::pop() {
    solver->pop();
}

void OpenSMTVerifier::OpenSMTImpl::setTimeLimit(std::chrono::milliseconds limit) {
    solver->setTimeLimit(limit);
}

Verifier::Answer OpenSMTVerifier::OpenSMTImpl::check() {
    auto res = solver->check();
    return toAnswer(res);
}

void OpenSMTVerifier::OpenSMTImpl::init() {
    config = std::make_unique<SMTConfig>();
    char const * msg = "ok";

    // Must be set before initialization
    config->setProduceProofs();
    config->setOption(SMTConfig::o_produce_inter, SMTOption(true), msg);

    // reset() is called by Verifier
}

void OpenSMTVerifier::OpenSMTImpl::resetSampleQuery() {
    explanationTerms.clear();
    unsatCoreNonFilteredTermsToIndex.clear();
    unsatCoreFilteredTermsToIndex.clear();

    inputVarLowerBoundToIndex.clear();
    inputVarUpperBoundToIndex.clear();
    inputVarEqualityToIndex.clear();
    inputVarIntervalToIndex.clear();
}

void OpenSMTVerifier::OpenSMTImpl::resetSample() {
    // resetSampleQuery() is called by Verifier
}

//+ move sth. common into resetGroundModel
void OpenSMTVerifier::OpenSMTImpl::resetSampleModel() {
    logic = std::make_unique<ArithLogic>(opensmt::Logic_t::QF_LRA);
    solver = std::make_unique<MainSolver>(*logic, *config, "verifier");
    inputVars.clear();
    neuronVars.clear();
    outputVarsOrTerms.clear();
    inputVarsMap.clear();
    neuronVarsMap.clear();
    neuronVarInputsMap.clear();
    fixedNeuronVarDefinitionsMap.clear();
    outputVarsMap.clear();
    neuronTerms.clear();
    maxPoolEncoded = false;

    scopeConstraints.clear();

    // resetSample() is called by Verifier
}

std::unique_ptr<spexplain::Explanation>
OpenSMTVerifier::OpenSMTImpl::getScopeConstraints(spexplain::Framework const & framework) {
    spexplain::ConjunctExplanation cexplanation{framework};
    for (PTRef constr : scopeConstraints) {
        auto phiexplanationPtr = std::make_unique<spexplain::opensmt::FormulaExplanation>(framework, constr);
        cexplanation.insertExplanation(std::move(phiexplanationPtr));
    }

    // The explanations define the neuron variables that they use, and only those
    for (PTRef def : makeDefinitionsOfUsedNeuronVars()) {
        auto phiexplanationPtr = std::make_unique<spexplain::opensmt::FormulaExplanation>(framework, def);
        cexplanation.insertExplanation(std::move(phiexplanationPtr));
    }

    return MAKE_UNIQUE(std::move(cexplanation));
}

// The definitions of the neuron variables that the scope constraints use, transitively (the variables of the
// definitions too): of the fixed neurons (explicitly or implied) the linear ones, of the others their ReLUs
std::vector<PTRef> OpenSMTVerifier::OpenSMTImpl::makeDefinitionsOfUsedNeuronVars() const {
    // The other explanation terms are over the inputs only
    if (scopeConstraints.empty()) { return {}; }
    // Otherwise the scope constraints contain the terms of the neurons, not their variables
    if (storingNeuronTerms()) { return {}; }
    assert(verifier.encodingNeuronVars());

    PTRef zero = logic->getTerm_RealZero();
    auto const makeDefinition = [&](PTRef var) {
        if (auto it = fixedNeuronVarDefinitionsMap.find(var); it != fixedNeuronVarDefinitionsMap.end()) {
            return it->second;
        }
        PTRef input = neuronVarInputsMap.at(var);
        PTRef relu = logic->mkIte(logic->mkGeq(input, zero), input, zero);
        return logic->mkEq(var, relu);
    };

    std::vector<std::pair<std::pair<LayerIndex, NodeIndex>, PTRef>> definitions;
    std::vector<PTRef> stack;
    std::unordered_set<PTRef, PTRefHash> visited;
    auto const pushUsedNeuronVars = [&](PTRef term) {
        for (PTRef var : variables(*logic, term)) {
            auto it = neuronVarsMap.find(var);
            if (it == neuronVarsMap.end()) { continue; }
            if (not visited.insert(var).second) { continue; }
            definitions.emplace_back(it->second, makeDefinition(var));
            stack.push_back(definitions.back().second);
        }
    };

    for (PTRef constr : scopeConstraints) {
        pushUsedNeuronVars(constr);
    }
    while (not stack.empty()) {
        PTRef def = stack.back();
        stack.pop_back();
        pushUsedNeuronVars(def);
    }

    std::ranges::sort(definitions, {}, [](auto const & posDef) { return posDef.first; });

    std::vector<PTRef> res;
    res.reserve(definitions.size());
    for (auto & [pos, def] : definitions) {
        res.push_back(def);
    }

    return res;
}

std::unique_ptr<UnsatCore> OpenSMTVerifier::OpenSMTImpl::getUnsatCore() const {
    auto const unsatCore = solver->getUnsatCore();
    if (not unsatCore) { return {}; }

    auto const & unsatCoreTerms = unsatCore->getTerms();

    // The core may be empty if the constraints that are not explanation terms suffice (e.g. the box of
    // --domain-epsilon)

    std::size_t const termsSize = explanationTerms.size();
    assert(termsSize >= unsatCoreTerms.size());
    assert(termsSize > 0);

    UnsatCore unsatCoreRes;
    auto & [includedIndices, excludedIndices, lowerBounds, upperBounds, equalities, intervals] = unsatCoreRes;
    includedIndices.reserve(termsSize);

    auto const includeTerm = [&](PTRef term, std::size_t termIdx) {
        includedIndices.push_back(termIdx);

        bool const containsLower = containsInputLowerBound(term);
        if (containsLower) {
            lowerBounds.push_back(nodeIndexOfInputLowerBound(term));
            return;
        }

        bool const containsUpper = containsInputUpperBound(term);
        if (containsUpper) {
            upperBounds.push_back(nodeIndexOfInputUpperBound(term));
            return;
        }

        bool const containsEquality = containsInputEquality(term);
        if (containsEquality) {
            equalities.push_back(nodeIndexOfInputEquality(term));
            return;
        }

        bool const containsInterval = containsInputInterval(term);
        if (containsInterval) {
            intervals.push_back(nodeIndexOfInputInterval(term));
            return;
        }

        // formulas not related to particular variables must be handled via (in|ex)cluded indices
    };

    assert(not unsatCoreNodeFilter.empty() or unsatCoreFilteredTermsToIndex.empty());
    for (auto & [term, termIdx] : unsatCoreFilteredTermsToIndex) {
        includeTerm(term, termIdx);
    }

    for (PTRef term : unsatCoreTerms) {
        assert(unsatCoreNonFilteredTermsToIndex.contains(term));
        std::size_t const termIdx = unsatCoreNonFilteredTermsToIndex.at(term);
        includeTerm(term, termIdx);
    }

    std::ranges::sort(includedIndices);

    assert(termsSize >= includedIndices.size());
    excludedIndices.reserve(termsSize - includedIndices.size());
    std::ranges::set_difference(std::views::iota(0UL, termsSize), includedIndices, std::back_inserter(excludedIndices));

    assert(excludedIndices.size() == termsSize - includedIndices.size());
    assert(std::ranges::is_sorted(excludedIndices));

#ifndef NDEBUG
    decltype(includedIndices) xorIndices;
    std::ranges::set_symmetric_difference(includedIndices, excludedIndices, std::back_inserter(xorIndices));
    assert(std::ranges::equal(xorIndices, std::views::iota(0UL, termsSize)));
#endif

    std::ranges::sort(lowerBounds);
    std::ranges::sort(upperBounds);
    std::ranges::sort(equalities);
    std::ranges::sort(intervals);

    return MAKE_UNIQUE(std::move(unsatCoreRes));
}

void OpenSMTVerifier::OpenSMTImpl::printSmtLib2Query(std::ostream & os) const {
    logic->dumpHeaderToFile(os);

    for (PTRef phi : solver->getCurrentAssertionsView()) {
        // necessary for removing auxiliary ITE terms but yields redundant constraints
        // phi = logic->removeAuxVars(phi);
        os << "(assert " << logic->termToSMT2String(phi) << " )\n";
    }

    logic->dumpChecksatToFile(os);
}

std::string OpenSMTVerifier::OpenSMTImpl::explanationTermToSmtLib2String(PTRef const & term) const {
    Logic::SubstMap substs;
    for (PTRef var : variables(*logic, term)) {
        auto it = neuronVarsMap.find(var);
        if (it == neuronVarsMap.end()) { continue; }
        auto const [layer, node] = it->second;
        auto auxName = explanationNeuronVarName(layer, node);
        substs.insert(var, logic->mkRealVar(auxName.c_str()));
    }

    if (substs.getSize() == 0) { return logic->termToSMT2String(term); }

    PTRef auxTerm = Substitutor(*logic, substs).rewrite(term);
    return logic->termToSMT2String(auxTerm);
}

} // namespace xai::verifiers
