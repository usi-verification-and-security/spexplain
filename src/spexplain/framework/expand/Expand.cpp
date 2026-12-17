#include "Expand.h"

#include "../Config.h"
#include "../Preprocess.h"
#include "../Print.h"
#include "../Utils.h"
#include "../explanation/Explanation.h"
#include "../explanation/IntervalExplanation.h"
#include "../explanation/VarBound.h"
#include "strategy/Factory.h"
#include "strategy/Strategies.h"

#include <spexplain/common/Core.h>
#include <spexplain/common/String.h>

#include <verifiers/Verifier.h>
#include <verifiers/opensmt/OpenSMTVerifier.h>
#ifdef MARABOU
#include <verifiers/marabou/MarabouVerifier.h>
#endif

#include <algorithm>
#include <cassert>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <limits>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>

namespace spexplain {
Framework::Expand::Expand(Framework & fw) : framework{fw} {}

void Framework::Expand::setStrategies() {
    auto strategyPtr = std::make_unique<expand::opensmt::InterpolationStrategy>(*this);
    addStrategy(std::move(strategyPtr));
}

void Framework::Expand::setStrategies(std::istream & is) {
    // pipe character '|' reserved for disjunctions
    static constexpr char strategyDelim = ';';

    is >> std::ws;
    if (is.eof()) { return setStrategies(); }
    assert(is.good());

    auto const & config = framework.getConfig();

    VarOrdering defaultVarOrder{};
    if (config.isReverseVarOrdering()) { defaultVarOrder.type = VarOrdering::Type::reverse; }

    Strategy::Factory factory{*this, defaultVarOrder};

    std::string line;
    while (std::getline(is, line, strategyDelim)) {
        auto strategyPtr = factory.parse(line);
        addStrategy(std::move(strategyPtr));
    }
}

void Framework::Expand::addStrategy(std::unique_ptr<Strategy> strategy) {
    requiresSMTSolver |= strategy->requiresSMTSolver();

    strategies.push_back(std::move(strategy));
}

std::unique_ptr<xai::verifiers::Verifier> Framework::Expand::makeVerifier(std::string_view name) const {
#ifdef MARABOU
    //+ Marabou could assert the box as scoped bounds
    bool const restrictingDomain = framework.getConfig().getDomainEpsilon().has_value();
    // The rounding of the network is sound only with exact rationals
    bool const roundingNetwork = framework.getConfig().getNetworkRoundingTolerance().has_value();
    if (name.empty() and not requiresSMTSolver and not restrictingDomain and not roundingNetwork) {
        name = "marabou"sv;
    }
#endif

    if (name.empty() or toLower(name) == "opensmt") {
        return std::make_unique<xai::verifiers::OpenSMTVerifier>();
#ifdef MARABOU
    } else if (toLower(name) == "marabou") {
        if (requiresSMTSolver) {
            throw std::invalid_argument{
                "Verifier marabou is not compatible with strategies that require an SMT solver: "s +
                expand::opensmt::UnsatCoreStrategy::name() + ", " + expand::opensmt::InterpolationStrategy::name()};
        }
        if (restrictingDomain) {
            throw std::invalid_argument{"Verifier marabou is not compatible with --domain-epsilon"};
        }
        if (roundingNetwork) {
            throw std::invalid_argument{
                "Verifier marabou is not compatible with --round-network: the rounding is sound "
                "only with exact rationals"};
        }
        return std::make_unique<xai::verifiers::MarabouVerifier>();
#endif
    }

    throw std::invalid_argument{"Unrecognized verifier name: "s + std::string{name}};
}

void Framework::Expand::setVerifier() {
    auto const & config = framework.getConfig();
    auto verifierName = config.getVerifierName();

    setVerifier(verifierName);
}

void Framework::Expand::setVerifier(std::string_view name) {
    setVerifier(makeVerifier(name));
}

void Framework::Expand::setVerifier(std::unique_ptr<xai::verifiers::Verifier> vf) {
    assert(vf);
    verifierPtr = std::move(vf);
}

Network::Dataset::SampleIndices Framework::Expand::makeSampleIndices(Network::Dataset const & data) const {
    auto indices = getSampleIndices(data);
    assert(indices.size() <= data.size());
    std::size_t const filteredSize = indices.size();

    auto const & config = framework.getConfig();

    if (config.shufflingSamples()) { std::ranges::shuffle(indices, std::default_random_engine{}); }

    assert(not config.limitingLastSample() || config.limitingFirstSample());
    if (config.limitingFirstSample()) {
        auto const firstIdx = config.getFirstSampleIdx() - 1;
        assert(firstIdx < indices.size());
        auto const firstIt = indices.begin() + firstIdx;
        auto const lastIdx_ = config.limitingLastSample() ? config.getLastSampleIdx() : indices.size();
        assert(lastIdx_ <= indices.size());
        auto const lastIt = indices.begin() + lastIdx_;
        indices = decltype(indices)(firstIt, lastIt);
    }

    if (config.limitingMaxSamples()) {
        auto const maxSamples = config.getMaxSamples();
        assert(maxSamples > 0);
        if (maxSamples < indices.size()) { indices.resize(maxSamples); }
    }

    // Shuffling only selects the samples, they are processed in the order of the dataset
    if (config.shufflingSamples()) {
        if (indices.size() == filteredSize) {
            auto & cwarn = framework.getPrint().warn();
            cwarn << "Warning: shuffling the samples has no effect: no samples are left out by -i or -n\n";
        }
        std::ranges::sort(indices);
    }

    return indices;
}

Network::Dataset::SampleIndices Framework::Expand::getSampleIndices(Network::Dataset const & data) const {
    auto const & config = framework.getConfig();

    if (not config.filteringSamplesOfExpectedClass()) {
        if (config.filteringCorrectSamples()) { return data.getCorrectSampleIndices(); }
        if (config.filteringIncorrectSamples()) { return data.getIncorrectSampleIndices(); }
        return data.getSampleIndices();
    }

    auto const & label = config.getSamplesExpectedClassFilter();
    if (config.filteringCorrectSamples()) { return data.getCorrectSampleIndicesOfExpectedClass(label); }
    if (config.filteringIncorrectSamples()) { return data.getIncorrectSampleIndicesOfExpectedClass(label); }
    return data.getSampleIndicesOfExpectedClass(label);
}

void Framework::Expand::dumpDomainsAsSmtLib2Query() {
    auto & print = framework.getPrint();
    auto & cinfo = print.info();

    std::string const fname = "psi_d.smt2";
    std::ofstream ofs{fname};

    printDomainsAsSmtLib2Query(ofs);

    cinfo << "Dumped domains SMT query to: " << fname << '\n';
}

void Framework::Expand::dumpClassificationsAsSmtLib2Queries() {
    auto & print = framework.getPrint();
    auto & cinfo = print.info();

    auto & network = framework.getNetwork();
    std::size_t const nClasses = network.nClasses();

    for (Network::Classification::Label l = 0; l < nClasses; ++l) {
        Network::Classification cls{.label = l};

        std::string const fname = "psi_c" + std::to_string(l) + ".smt2";
        std::ofstream ofs{fname};

        printClassificationAsSmtLib2Query(ofs, cls);

        cinfo << "Dumped classification " << l << " SMT query to: " << fname << '\n';
    }
}

void Framework::Expand::printDomainsAsSmtLib2Query(std::ostream & os) {
    auto & verifier = getVerifier();

    initVerifier();

    assertGroundModel();
    assertSampleModel();

    verifier.printSmtLib2Query(os);
}

void Framework::Expand::printClassificationAsSmtLib2Query(std::ostream & os, Network::Classification const & cls) {
    auto & verifier = getVerifier();

    auto & label = cls.label;

    initVerifier();

    os << "(set-info :source \"class " << label << "\")\n";
    assertGroundModel();
    assertSampleModel();
    assertClassification(cls);

    verifier.printSmtLib2Query(os);
}

void Framework::Expand::operator()(Explanations & explanations, Network::Dataset const & data) {
    assert(not strategies.empty());

    assert(explanations.size() <= data.size());
    //+ if we start from file where filtering (and possibly also shuffling) happened,
    // we would have to sync the explanations with the sample points in the dataset
    // The output variable must also be compatible with this, now we always keep all
    if (explanations.size() < data.size()) {
        throw std::invalid_argument{"Expansion of lower no. explanations than the dataset size is not supported: "s +
                                    std::to_string(explanations.size()) + " < " + std::to_string(data.size())};
    }

    auto const & config = framework.getConfig();
    bool const timeoutPerIsSet = config.timeLimitPerExplanationIsSet();
    [[maybe_unused]]
    auto const timeoutPer = config.getTimeLimitPerExplanation();

    auto const roundingFallback = config.getNetworkRoundingFallback();
    // A refinement of the rounding for a sample is undone after the sample
    auto const baseRoundingPlaces = framework.getNetwork().getRoundingPlaces();

    auto & print = framework.getPrint();
    bool const printingInfo = not print.ignoringInfo();
    bool const printingExplanations = not print.ignoringExplanations();
    bool const printingStats = not print.ignoringStats();
    bool const printingTimes = not print.ignoringTimes();
    auto & cwarn = print.warn();
    auto & cinfo = print.info();
    auto & cexp = print.explanations();
    auto & cstats = print.stats();
    auto & ctimes = print.times();
    assert(printingExplanations);

    if (printingInfo) {
        cinfo << "Writing explanations to: " << config.getExplanationsFileName() << '\n';
        if (printingStats) { cinfo << "Writing statistics to: " << config.getStatsFileName() << '\n'; }
        if (printingTimes) { cinfo << "Writing runtimes per explanation to: " << config.getTimesFileName() << '\n'; }
        cinfo << '\n';
        printHead(cinfo, data);
    }

    if (printingStats) { printHead(cstats, data); }

    auto const startTimeF = [printingTimes]() -> std::chrono::time_point<std::chrono::steady_clock> {
        if (not printingTimes) { return {}; }
        return std::chrono::steady_clock::now();
    };

    initVerifier();
    preprocessGroundModel(data);
    assertGroundModel();

    std::size_t const size = data.size();
    char const delim = config.getPrintingIntervalExplanationsDelim();

    // The explanations and the runtimes match the dataset (otherwise, e.g. `spexplain interpret` fails on the mismatch
    // with the dataset): the samples that are not processed (e.g. due to -i, -n or filtering) are printed as
    // invalidExplanationString and skippedString, respectively, and are omitted in the statistics;
    // prints the skipped samples before the sample idx, which is to be processed next (or is the end)
    auto printSkippedBefore = [&, nextIdx = Sample::Idx{0}](Sample::Idx idx) mutable {
        assert(idx >= nextIdx);
        assert(idx <= size);
        for (; nextIdx < idx; ++nextIdx) {
            if (printingExplanations) { cexp << invalidExplanationString << delim << '\n'; }
            if (printingTimes) { ctimes << skippedString << '\n'; }
        }
        ++nextIdx;
    };

    std::size_t nInvalid = 0;
    std::size_t nMissing = 0;

    // Sorted, s.t. the outputs are in the order of the dataset
    Network::Dataset::SampleIndices const indices = makeSampleIndices(data);
    for (auto idx : indices) {
        printSkippedBefore(idx);

        [[maybe_unused]]
        auto const start = startTimeF();

        if (printingInfo) {
            printProgress(cinfo, data, idx);
            cinfo << " ... ";
            cinfo.flush();
        }

        // On a failure, the string in the statistics and the runtimes
        char const * failureString = nullptr;
        if (timeoutPerIsSet) { verifierPtr->setTimeLimit(timeoutPer); }

        // A missing input explanation (-E: e.g. a timeout of the run that wrote it)
        if (not getExplanationPtr(explanations, idx)) {
            failureString = skippedString;
            ++nMissing;
        }

        Network::Output const * outputPtr = &data.getComputedOutput(idx);

        // The original network may classify the sample differently within the rounding error of the network
        std::optional<Network::Output> refinedOutput;
        bool const withinRoundingError = not failureString and withinOutputRoundingError(*outputPtr);
        if (withinRoundingError) {
            if (roundingFallback == Config::NetworkRoundingFallback::skip) {
                cwarn << "Warning: the output of sample #" << idx + 1
                      << " is within the rounding error of the network, skipped\n";
                failureString = skippedString;
            } else {
                assert(roundingFallback == Config::NetworkRoundingFallback::refine);
                refinedOutput = refineNetworkRounding(data.getSample(idx));
                outputPtr = &*refinedOutput;
                auto const & network = framework.getNetwork();
                cinfo << "(the rounding refined to ";
                if (auto optPlaces = network.getRoundingPlaces()) {
                    cinfo << *optPlaces << " binary places) ";
                } else {
                    cinfo << "the original network) ";
                }
            }
        }
        auto const & output = *outputPtr;

        bool const processing = not failureString;
        if (processing) {
            setSampleDomain(data.getSample(idx));
            preprocessSampleModel(idx, output);
            assertSampleModel();
            assertSampleDomain();

            auto const & cls = output.classification;
            assertClassification(cls);

            try {
                for (auto & strategy : strategies) {
                    strategy->execute(explanations, data, idx);
                }
            } catch (UnknownResultInternalException) {
                assert(timeoutPerIsSet);
                failureString = timeoutString;
            } catch (InvalidExplanationInternalException) {
                assert(not getExplanation(explanations, idx).isVerified());
                failureString = invalidString;
                ++nInvalid;
            }
        }

        if (not failureString) {
            // The scope constraints do not count towards the features of the explanation
            std::size_t const nFeatures = getExplanation(explanations, idx).varSize();
            postprocessExplanation(explanations, idx);

            auto & explanation = getExplanation(explanations, idx);
            cinfo << "done";
            //+ get rid of the conditionals
            if (printingStats) { printStatsOf(explanation, nFeatures, data, idx); }
            if (printingExplanations) {
                explanation.print(cexp);
                cexp << std::endl;
            }
        } else {
            std::string_view failureSv{failureString};
            assert(failureSv.size() > 2 and failureSv.front() == '<' and failureSv.back() == '>');
            // Without the angle brackets
            failureSv.remove_prefix(1);
            failureSv.remove_suffix(1);
            cinfo << failureSv;
            if (printingStats) {
                printStatsHeadOf(data, idx);
                cstats << failureString << '\n';
            }
            if (printingExplanations) { cexp << invalidExplanationString << delim << std::endl; }
        }
        cinfo << std::endl;

        if (processing) {
            resetClassification();
            resetSampleDomain();
            resetSampleModel();
        }

        if (refinedOutput) { framework.networkPtr->setRounding(baseRoundingPlaces); }

        if (not printingTimes) { continue; }

        if (not failureString) {
            auto const finish = std::chrono::steady_clock::now();
            std::chrono::duration<double> const duration = finish - start;
            ctimes << std::setprecision(3) << duration.count();
        } else {
            ctimes << failureString;
        }
        ctimes << std::endl;
    }

    printSkippedBefore(size);
    if (printingExplanations) { cexp.flush(); }
    if (printingTimes) { ctimes.flush(); }

    if (nMissing > 0) {
        cwarn << "Warning: " << nMissing << " of the input explanations are missing (" << invalidExplanationString
              << "), the samples skipped\n";
    }
    if (nInvalid > 0) {
        cwarn << "Warning: " << nInvalid << " of the input explanations are not explanations "
              << "(the classification can change within them), written as " << invalidExplanationString << '\n';
    }

    resetGroundModel();

    // resetVerifier() not needed here

    cinfo << "\nDone." << std::endl;
}

void Framework::Expand::initVerifier() {
    assert(verifierPtr);
    auto & network = framework.getNetwork();
    verifierPtr->init(network);

    auto const & config = framework.getConfig();
    if (auto optEncodingNeuronVars = config.encodingNeuronVars()) {
        verifierPtr->setEncodingNeuronVars(*optEncodingNeuronVars);
    }
    if (auto optEncodingOutputVars = config.encodingOutputVars()) {
        verifierPtr->setEncodingOutputVars(*optEncodingOutputVars);
    }
    if (auto optEncodingReluLowerBounds = config.encodingReluLowerBounds()) {
        verifierPtr->setEncodingReluLowerBounds(*optEncodingReluLowerBounds);
    }

    if (auto optAllowedNeuronVars = config.allowedNeuronVarsInExplanations()) {
        verifierPtr->allowNeuronVarsInExplanations(*optAllowedNeuronVars);
    }
}

void Framework::Expand::preprocessGroundModel(Network::Dataset const &) {
    assert(verifierPtr);
}

void Framework::Expand::preprocessSampleModel(Sample::Idx idx, Network::Output const & output) {
    assert(verifierPtr);
    auto & verifier = *verifierPtr;
    auto & network = framework.getNetwork();

    using DefaultSampleNeuronActivations = Config::DefaultSampleNeuronActivations;
    auto const & config = framework.getConfig();
    DefaultSampleNeuronActivations const defaultFixingOfSampleNeuronActivations =
        config.getDefaultFixingOfSampleNeuronActivations();
    DefaultSampleNeuronActivations const defaultGuidanceOfSampleNeuronActivations =
        config.getDefaultGuidanceOfSampleNeuronActivations();

    xai::verifiers::LayerIndex const nHiddenLayers = network.nHiddenLayers();
    assert(nHiddenLayers == network.nLayers() - 2);
    for (xai::verifiers::LayerIndex layer = 1; layer < nHiddenLayers + 1; ++layer) {
        xai::verifiers::NodeIndex const nNodes = network.getLayerSize(layer);
        for (xai::verifiers::NodeIndex node = 0; node < nNodes; ++node) {
            bool const borderline = borderlineHiddenNeuron(output, layer, node);
            bool const activated = activatedHiddenNeuron(output, layer, node);

            // Guide even on borderline neurons
            if (auto optGuideOne = config.tryGetGuidanceOfSampleNeuronActivationAt(idx, layer, node)) {
                if (*optGuideOne) { verifier.guideNeuronActivation(layer, node, activated); }
            } else if (auto optGuideAll = config.tryGetGuidanceOfAllSampleNeuronActivationsAt(layer, node)) {
                if (*optGuideAll) { verifier.guideNeuronActivation(layer, node, activated); }
            } else if (usingSampleNeuronActivations(defaultGuidanceOfSampleNeuronActivations, activated)) {
                verifier.tryGuideNeuronActivation(layer, node, activated);
            }

            // Do not fix borderline neurons
            if (borderline) { continue; }

            if (auto optFixOne = config.tryGetFixingOfSampleNeuronActivationAt(idx, layer, node)) {
                if (*optFixOne) { verifier.fixNeuronActivation(layer, node, activated); }
            } else if (auto optFixAll = config.tryGetFixingOfAllSampleNeuronActivationsAt(layer, node)) {
                if (*optFixAll) { verifier.fixNeuronActivation(layer, node, activated); }
            } else if (usingSampleNeuronActivations(defaultFixingOfSampleNeuronActivations, activated)) {
                verifier.tryFixNeuronActivation(layer, node, activated);
            }
        }
    }

    // Regardless of the above: stable within the domain or the box, hence a sound simplification
    std::size_t const nStable = fixStableNeuronActivations();
    if (nStable > 0) { framework.getPrint().info() << "(" << nStable << " stable neurons) "; }
}

void Framework::Expand::assertGroundModel() {
    assert(verifierPtr);
    verifierPtr->assertGroundModel();
}

void Framework::Expand::assertSampleModel() {
    assert(verifierPtr);
    verifierPtr->assertSampleModel();
}

void Framework::Expand::resetSampleModel() {
    assert(verifierPtr);
    verifierPtr->resetSampleModel();
}

void Framework::Expand::resetGroundModel() {
    assert(verifierPtr);
    verifierPtr->resetGroundModel();
}

void Framework::Expand::resetVerifier() {
    assert(verifierPtr);
    verifierPtr->reset();
}

void Framework::Expand::setSampleDomain(Network::Sample const & sample) {
    assert(sampleDomainIntervals.empty());
    auto const optEpsilon = framework.getConfig().getDomainEpsilon();
    if (not optEpsilon) { return; }

    Float const epsilon = *optEpsilon;
    assert(epsilon > 0 and epsilon <= 1);
    std::size_t const nVars = framework.varSize();
    assert(sample.size() == nVars);
    sampleDomainIntervals.reserve(nVars);
    for (VarIdx idx = 0; idx < nVars; ++idx) {
        auto const [dLo, dHi] = framework.getDomainInterval(idx).getBounds();
        Float const radius = epsilon * (dHi - dLo);
        Float const val = sample[idx];
        Float const lo = std::max(dLo, val - radius);
        Float const hi = std::min(dHi, val + radius);
        assert(lo <= val and val <= hi);
        sampleDomainIntervals.emplace_back(lo, hi);
    }
}

void Framework::Expand::assertSampleDomain() {
    if (sampleDomainIntervals.empty()) { return; }

    std::size_t const nVars = framework.varSize();
    assert(sampleDomainIntervals.size() == nVars);
    for (VarIdx idx = 0; idx < nVars; ++idx) {
        auto const [dLo, dHi] = framework.getDomainInterval(idx).getBounds();
        auto const [lo, hi] = sampleDomainIntervals[idx].getBounds();
        // Not explanation terms: the strategies cannot relax them, they are added to the explanation in the end
        if (lo > dLo) { verifierPtr->addLowerBound(0, idx, lo); }
        if (hi < dHi) { verifierPtr->addUpperBound(0, idx, hi); }
    }
}

std::size_t Framework::Expand::fixStableNeuronActivations() {
    assert(verifierPtr);
    // The bounds are of the network as encoded by OpenSMT
    if (not dynamic_cast<xai::verifiers::OpenSMTVerifier *>(verifierPtr.get())) { return 0; }

    auto const & network = framework.getNetwork();
    // Without the box, the same for all samples
    std::vector<Network::NeuronInputBounds> sampleDomainBounds;
    if (not sampleDomainIntervals.empty()) {
        std::size_t const nVars = framework.varSize();
        Network::Values lowers, uppers;
        lowers.reserve(nVars);
        uppers.reserve(nVars);
        for (auto const & ival : sampleDomainIntervals) {
            lowers.push_back(ival.getLower());
            uppers.push_back(ival.getUpper());
        }
        sampleDomainBounds = network.computeHiddenNeuronInputBounds(lowers, uppers);
    }
    auto const & allBounds =
        sampleDomainIntervals.empty() ? network.getHiddenNeuronInputBoundsInDomain() : sampleDomainBounds;

    auto & verifier = *verifierPtr;
    std::size_t nStable = 0;
    for (std::size_t i = 0; i < allBounds.size(); ++i) {
        auto const layer = static_cast<xai::verifiers::LayerIndex>(i + 1);
        auto const & bounds = allBounds[i];
        for (std::size_t node = 0; node < bounds.lowers.size(); ++node) {
            // At zero both phases agree
            bool const active = (bounds.lowers[node] >= 0);
            bool const inactive = (bounds.uppers[node] <= 0);
            if (not active and not inactive) { continue; }
            verifier.fixImpliedNeuronActivation(layer, node, active);
            ++nStable;
        }
    }
    return nStable;
}

void Framework::Expand::resetSampleDomain() {
    sampleDomainIntervals.clear();
}

std::unique_ptr<IntervalExplanation> Framework::Expand::makeSampleDomainExplanation() const {
    if (sampleDomainIntervals.empty()) { return nullptr; }

    auto iexplanationPtr = std::make_unique<IntervalExplanation>(framework);
    std::size_t const nVars = framework.varSize();
    assert(sampleDomainIntervals.size() == nVars);
    for (VarIdx idx = 0; idx < nVars; ++idx) {
        if (auto optVarBnd = intervalToOptVarBound(framework, idx, sampleDomainIntervals[idx])) {
            iexplanationPtr->insertVarBound(std::move(*optVarBnd));
        }
    }
    return iexplanationPtr;
}

void Framework::Expand::assertClassification(Network::Classification const & cls) {
    verifierPtr->push();

    auto & network = framework.getNetwork();
    auto const outputLayerIndex = network.nLayers() - 1;

    auto const & label = cls.label;

    // If the network is rounded, the other classes must not even reach the class within the rounding error,
    // otherwise they could reach it in the original network
    Float const margin = network.getOutputRoundingError();
    assert(margin >= 0);

    assert(network.nClasses() >= 2);
    if (network.nClasses() > 2) {
        // o_i - o_c >= -differenceMargin
        Float const differenceMargin = network.getOutputDifferenceRoundingError();
        assert(differenceMargin >= 0);
        verifierPtr->addClassificationConstraint(label, -differenceMargin);
        return;
    }

    // With single output value, the flip in classification means flipping the value across 0
    // The other class must not reach the class, i.e. the value must not reach 0 (non-strict also for label 1)
    assert(label == 0 || label == 1);
    if (label == 1) {
        // >= 0 --> <= margin
        verifierPtr->addUpperBound(outputLayerIndex, 0, margin);
    } else {
        // < 0 --> >= -margin
        verifierPtr->addLowerBound(outputLayerIndex, 0, -margin);
    }
}

namespace {
    // The distance of the output from the decision boundary: of the value from 0 (binary), resp. of the class from
    // the closest other class
    Network::Float outputMargin(Network const & network, Network::Output const & output) {
        auto const & values = output.values;
        if (network.nClasses() == 2) {
            assert(values.size() == 1);
            return std::abs(values.front());
        }

        auto const label = output.classification.label;
        Network::Float margin = std::numeric_limits<Network::Float>::infinity();
        for (std::size_t i = 0; i < values.size(); ++i) {
            if (i != label) { margin = std::min(margin, values[label] - values[i]); }
        }
        return margin;
    }

    // The rounding error that applies to outputMargin
    Float outputMarginRoundingError(Network const & network) {
        if (network.nClasses() == 2) { return network.getOutputRoundingError(); }
        return network.getOutputDifferenceRoundingError();
    }
} // namespace

bool Framework::Expand::withinOutputRoundingError(Network::Output const & output) const {
    auto const & network = framework.getNetwork();
    if (not network.isRounded()) { return false; }

    return outputMargin(network, output) <= outputMarginRoundingError(network);
}

Network::Output Framework::Expand::refineNetworkRounding(Network::Sample const & sample) {
    auto & network = *framework.networkPtr;
    assert(network.isRounded());
    std::size_t const exactPlaces = network.getExactRoundingPlaces();
    std::size_t places = *network.getRoundingPlaces();

    // Each binary place halves the unit of the rounding, and roughly also the error, so the places are estimated from
    // the ratio of the error and the margin, and checked by the (cached) bounds of the error; at least twice the error
    // to also cover the inaccuracy of the evaluation in floats, at worst the original network
    while (true) {
        auto output = network.evaluate(sample, {.storeHiddenNeuronValues = true});
        Float const margin = outputMargin(network, output);
        Float const error = outputMarginRoundingError(network);
        if (margin > 2 * error) { return output; }
        if (not(margin > 0) or places >= exactPlaces) { break; }

        auto const step = static_cast<std::size_t>(std::max(1., std::ceil(std::log2(4 * error / margin))));
        places += step;
        if (places >= exactPlaces) { break; }
        network.setRounding(places);
    }

    network.setRounding(std::nullopt);
    return network.evaluate(sample, {.storeHiddenNeuronValues = true});
}

void Framework::Expand::resetClassification() {
    verifierPtr->pop();
    verifierPtr->resetSample();
}

void Framework::Expand::postprocessExplanation(Explanations & explanations, Sample::Idx idx) {
    auto & lastStrategy = getLastStrategy();
    auto & explanationPtr = getExplanationPtr(explanations, idx);

    // The box is explicitly part of the explanation; into interval explanations it is intersected per feature, so
    // the bounds implied by the explanation are not added
    if (auto boxExplanationPtr = makeSampleDomainExplanation()) {
        lastStrategy.intersectExplanation(explanationPtr, std::move(boxExplanationPtr));
    }

    if (auto cexplanationPtr = verifierPtr->getScopeConstraints(framework)) {
        lastStrategy.intersectExplanation(explanationPtr, std::move(cexplanationPtr));
    }
}

void Framework::Expand::printHead(std::ostream & os, Network::Dataset const & data) const {
    auto const & config = framework.getConfig();

    std::size_t const size = data.size();
    os << "Dataset size: " << size << '\n';
    os << "Number of variables: " << framework.varSize() << '\n';

    if (config.shufflingSamples()) { os << "Shuffled samples\n"; }
    if (config.limitingFirstSample()) {
        auto const firstIdx = config.getFirstSampleIdx();
        if (firstIdx > 1) { os << "Starting from sample " << firstIdx << '\n'; }
    }
    if (config.limitingLastSample()) {
        auto const lastIdx = config.getLastSampleIdx();
        if (lastIdx < size) { os << "Ending at sample " << lastIdx << '\n'; }
    }
    if (config.limitingMaxSamples()) {
        auto const maxSamples = config.getMaxSamples();
        if (maxSamples < size) { os << "Limited number of samples: " << maxSamples << '\n'; }
    }

    if (auto optEpsilon = config.getDomainEpsilon()) { os << "Domain epsilon: " << *optEpsilon << '\n'; }

    if (config.timeLimitPerExplanationIsSet()) {
        auto const timeLimitPer_ms = config.getTimeLimitPerExplanation().count();
        double const timeLimitPer_s = static_cast<double>(timeLimitPer_ms) / 1000;
        os << "Timeout per sample [s]: " << timeLimitPer_s << '\n';
    }

    os << std::string(60, '-') << std::endl;
}

void Framework::Expand::printProgress(std::ostream & os, Network::Dataset const & data, Sample::Idx idx,
                                      std::string_view caption) const {
    std::size_t const dataSize = data.size();
    os << caption << " [" << idx + 1 << '/' << dataSize << ']';
}

void Framework::Expand::printStatsOf(Explanation const & explanation, std::size_t nFeatures,
                                     Network::Dataset const & data, Sample::Idx idx) const {

    printStatsHeadOf(data, idx);
    printStatsBodyOf(explanation, nFeatures);
}

void Framework::Expand::printStatsHeadOf(Network::Dataset const & data, Sample::Idx idx) const {
    auto & print = framework.getPrint();
    assert(not print.ignoringStats());
    auto & cstats = print.stats();

    auto const & sample = data.getSample(idx);
    auto const & expClass = data.getExpectedClassification(idx).label;
    auto const & compClass = data.getComputedOutput(idx).classification.label;

    cstats << '\n';
    printProgress(cstats, data, idx);
    cstats << ": " << sample << '\n';
    cstats << "expected output: " << expClass << '\n';
    cstats << "computed output: " << compClass << '\n';
    cstats << "#checks: " << verifierPtr->getChecksCount() << '\n';
}

void Framework::Expand::printStatsBodyOf(Explanation const & explanation, std::size_t nFeatures) const {
    auto & print = framework.getPrint();
    assert(not print.ignoringStats());
    auto & cstats = print.stats();
    auto const defaultPrecision = cstats.precision();

    std::size_t const varSize = framework.varSize();
    std::size_t const expVarSize = explanation.varSize();
    assert(expVarSize <= varSize);

    std::size_t const fixedCount = explanation.getFixedCount();
    assert(fixedCount <= expVarSize);

    std::size_t const termSize = explanation.termSize();
    assert(termSize > 0);

    assert(nFeatures <= expVarSize);
    cstats << "#features: " << nFeatures << '/' << varSize << std::endl;

    assert(not explanation.supportsVolume() or explanation.getRelativeVolumeSkipFixed() > 0);
    assert(explanation.getRelativeVolumeSkipFixed() <= 1);
    assert((explanation.getRelativeVolumeSkipFixed() < 1) == (fixedCount < expVarSize));

    bool const isAbductive = (fixedCount == expVarSize);
    if (isAbductive) {
        assert(termSize == expVarSize);
        assert(explanation.supportsVolume());
        assert(explanation.getRelativeVolumeSkipFixed() == 1);
        return;
    }

    cstats << "#fixed features: " << fixedCount << '/' << varSize << '\n';
    cstats << "#terms: " << termSize << std::endl;

    if (not explanation.supportsVolume()) { return; }

    Float const relVolume = explanation.getRelativeVolumeSkipFixed();

    cstats << "relVolume*: " << std::setprecision(1) << (relVolume * 100) << "%" << std::setprecision(defaultPrecision)
           << std::endl;
}
} // namespace spexplain
