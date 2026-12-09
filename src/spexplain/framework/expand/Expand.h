#ifndef SPEXPLAIN_EXPAND_H
#define SPEXPLAIN_EXPAND_H

#include "../Framework.h"

#include <spexplain/common/Var.h>
#include <spexplain/network/Dataset.h>

#include <memory>
#include <vector>

namespace xai::verifiers {
class Verifier;
}

namespace spexplain {
class Explanation;
class IntervalExplanation;

//! rename to `Explain`?
class Framework::Expand {
public:
    struct VarOrdering {
        enum class Type { regular, reverse, manual };

        Type type{Type::regular};
        std::vector<VarIdx> order{};
    };

    class Strategy;
    class NopStrategy;
    class AbductiveStrategy;
    class TrialAndErrorStrategy;
    class UnsatCoreStrategy;
    //! does not expand, it shrinks
    class SliceStrategy;

    using Strategies = std::vector<std::unique_ptr<Strategy>>;

    static constexpr char const * invalidExplanationString = "<null>";
    // In the statistics and the runtimes of the samples
    static constexpr char const * timeoutString = "<timeout>";
    static constexpr char const * skippedString = "<skipped>";
    // An input explanation (-E) that is not an explanation (the classification can change within it); in the
    // explanations, it is invalidExplanationString as with a timeout
    static constexpr char const * invalidString = "<invalid>";

    Expand(Framework &);

    Framework const & getFramework() const { return framework; }

    // Using default strategies
    void setStrategies();
    void setStrategies(std::istream &);

    // Based on Config
    void setVerifier();
    void setVerifier(std::string_view name);

    xai::verifiers::Verifier const & getVerifier() const {
        assert(verifierPtr);
        return *verifierPtr;
    }

    void dumpDomainsAsSmtLib2Query();
    void dumpClassificationsAsSmtLib2Queries();
    void printDomainsAsSmtLib2Query(std::ostream &);
    void printClassificationAsSmtLib2Query(std::ostream &, Network::Classification const &);

    void operator()(Explanations &, Network::Dataset const &);

    // The domain of the variable within the current sample: restricted by --domain-epsilon, otherwise of the network
    Interval const & getSampleDomainInterval(VarIdx idx) const {
        if (sampleDomainIntervals.empty()) { return framework.getDomainInterval(idx); }
        assert(idx < sampleDomainIntervals.size());
        return sampleDomainIntervals[idx];
    }

protected:
    struct UnknownResultInternalException {};
    struct InvalidExplanationInternalException {};

    void addStrategy(std::unique_ptr<Strategy>);

    std::unique_ptr<xai::verifiers::Verifier> makeVerifier(std::string_view name) const;
    void setVerifier(std::unique_ptr<xai::verifiers::Verifier>);

    Network::Dataset::SampleIndices makeSampleIndices(Network::Dataset const &) const;

    Strategy & getStrategy(std::size_t idx) {
        assert(idx < strategies.size());
        return *strategies[idx];
    }
    Strategy & getFirstStrategy() { return getStrategy(0); }
    Strategy & getLastStrategy() { return getStrategy(strategies.size() - 1); }

    void initVerifier();

    void preprocessGroundModel(Network::Dataset const &);
    void preprocessSampleModel(Sample::Idx, Network::Output const &);
    void assertGroundModel();
    void assertSampleModel();
    void resetSampleModel();
    void resetGroundModel();

    // The box of --domain-epsilon around the sample, asserted as fixed constraints outside the explanation terms
    void setSampleDomain(Network::Sample const &);
    void assertSampleDomain();
    void resetSampleDomain();
    // Fixes the neurons whose activation is stable within the input domain, or within the box if any (their
    // conditions are implied by the constraints that every explanation contains or assumes, so they are not part of
    // the explanation); returns their number
    std::size_t fixStableNeuronActivations();
    std::unique_ptr<IntervalExplanation> makeSampleDomainExplanation() const;

    void resetVerifier();

    void assertClassification(Network::Classification const &);
    bool withinOutputRoundingError(Network::Output const &) const;
    // Refines the rounding of the network until the output of the sample is safely outside the rounding error (at worst
    // the original network); returns the output in the refined network
    Network::Output refineNetworkRounding(Network::Sample const &);
    void resetClassification();

    void postprocessExplanation(Explanations &, Sample::Idx);

    void printHead(std::ostream &, Network::Dataset const &) const;
    void printProgress(std::ostream &, Network::Dataset const &, Sample::Idx,
                       std::string_view caption = "sample") const;

    void printStatsOf(Explanation const &, std::size_t nFeatures, Network::Dataset const &, Sample::Idx) const;
    void printStatsHeadOf(Network::Dataset const &, Sample::Idx) const;
    void printStatsBodyOf(Explanation const &, std::size_t nFeatures) const;

    Framework & framework;

    std::unique_ptr<xai::verifiers::Verifier> verifierPtr{};

    Strategies strategies{};

    bool requiresSMTSolver{false};

    // Empty unless --domain-epsilon
    std::vector<Interval> sampleDomainIntervals{};

private:
    Network::Dataset::SampleIndices getSampleIndices(Network::Dataset const &) const;
};
} // namespace spexplain

#endif // SPEXPLAIN_EXPAND_H
