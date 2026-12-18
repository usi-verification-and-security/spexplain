#ifndef SPEXPLAIN_EXPLANATION_H
#define SPEXPLAIN_EXPLANATION_H

#include "PartialExplanation.h"

#include <spexplain/common/Core.h>

#include <optional>

namespace spexplain {
class Explanation : public PartialExplanation {
public:
    using PartialExplanation::PartialExplanation;

    virtual void clear() {}

    void swap(Explanation &);

    std::optional<std::size_t> getFixedCount() const { return computeFixedCount(); }

    // Unknown unless directly computable (the intervals)
    virtual std::optional<Float> getRelativeVolume() const { return std::nullopt; }
    virtual std::optional<Float> getRelativeVolumeSkipFixed() const { return std::nullopt; }

    // Whether it is known to be an explanation, i.e. that the classification cannot change within it
    // (not e.g. if it is parsed from a file)
    bool isVerified() const { return verified; }
    void setVerified(bool v = true) { verified = v; }

protected:
    // Unknown unless directly detectable: in general, the terms may also fix features in combination
    virtual std::optional<std::size_t> computeFixedCount() const { return std::nullopt; }

    bool verified{false};
};
} // namespace spexplain

#endif // SPEXPLAIN_EXPLANATION_H
