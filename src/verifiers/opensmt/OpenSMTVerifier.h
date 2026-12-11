#ifndef XAI_SMT_OPENSMTVERIFIER_H
#define XAI_SMT_OPENSMTVERIFIER_H

#include <verifiers/UnsatCoreVerifier.h>

#include <memory>
#include <string>

namespace opensmt {
struct PTRef;
class MainSolver;
} // namespace opensmt

namespace xai::verifiers {

class OpenSMTVerifier : public UnsatCoreVerifier {
public:
    OpenSMTVerifier();
    virtual ~OpenSMTVerifier();
    OpenSMTVerifier(OpenSMTVerifier const &) = delete;
    OpenSMTVerifier & operator=(OpenSMTVerifier const &) = delete;
    OpenSMTVerifier(OpenSMTVerifier &&) = default;
    OpenSMTVerifier & operator=(OpenSMTVerifier &&) = default;

    bool contains(::opensmt::PTRef const &, NodeIndex) const;

    std::size_t termSizeOf(::opensmt::PTRef const &) const;

    void assertSampleModel() override;

    void setUnsatCoreFilter(std::vector<NodeIndex> const &) override;

    void addTerm(::opensmt::PTRef const &);
    void addExplanationTerm(::opensmt::PTRef const &, std::string termNamePrefix = "");

    // Ensure that equalities and intervals correspond to just one assertion
    void addEquality(LayerIndex layer, NodeIndex var, Float value, bool explanationTerm = false) override;
    void addInterval(LayerIndex layer, NodeIndex var, Float lo, Float hi, bool explanationTerm = false) override;

    void addClassificationConstraint(NodeIndex node, Float threshold) override;

    void addConstraint(LayerIndex layer, std::vector<std::pair<NodeIndex, int>> lhs, Float rhs) override;

    void addGuidance(::opensmt::PTRef const &);

    void setTimeLimit(std::chrono::milliseconds) override;

    std::unique_ptr<spexplain::Explanation> getScopeConstraints(spexplain::Framework const &) override;

    void resetSampleQuery() override;
    void resetSample() override;
    void resetSampleModel() override;

    std::unique_ptr<UnsatCore> getUnsatCore() const override;

    //+ remove from API
    opensmt::MainSolver const & getSolver() const;
    opensmt::MainSolver & getSolver();

    void printSmtLib2Query(std::ostream &) const override;

    // The neuron variables are printed as auxiliaries of the explanation, not as the neurons of the network
    std::string explanationTermToSmtLib2String(::opensmt::PTRef const &) const;

protected:
    void addUpperBoundImpl(LayerIndex layer, NodeIndex var, Float value, bool strict = false,
                           bool explanationTerm = false) override;
    void addLowerBoundImpl(LayerIndex layer, NodeIndex var, Float value, bool strict = false,
                           bool explanationTerm = false) override;

    void initImpl(spexplain::Network const &) override;

    void pushImpl() override;
    void popImpl() override;

    Answer checkImpl() override;

private:
    class OpenSMTImpl;
    std::unique_ptr<OpenSMTImpl> pimpl;
};

} // namespace xai::verifiers

#endif // XAI_SMT_OPENSMTVERIFIER_H
