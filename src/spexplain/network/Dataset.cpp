#include "Dataset.h"

#include <spexplain/common/String.h>

#include <fstream>
#include <numeric>
#include <ostream>
#include <ranges>
#include <sstream>
#include <string>
#include <type_traits>

#ifndef NDEBUG
#include <cmath>
#endif

namespace spexplain {
Network::Dataset::Dataset(Network const & network, std::string_view fileName)
    : Dataset(network.nInputs(), network.nClasses(), fileName) {
    // Otherwise, the sample would be outside the encoded network and anything would follow from it
    for (std::size_t sampleIdx = 0; sampleIdx < samples.size(); ++sampleIdx) {
        Sample const & sample = samples[sampleIdx];
        for (std::size_t idx = 0; idx < sample.size(); ++idx) {
            Float const val = sample[idx];
            Float const lo = network.getInputLowerBound(idx);
            Float const hi = network.getInputUpperBound(idx);
            if (val >= lo and val <= hi) { continue; }
            std::ostringstream oss;
            oss << "Sample " << sampleIdx + 1 << " of the dataset " << fileName << ": x" << idx + 1 << " = " << val
                << " is outside the input domain [" << lo << ", " << hi << "] (see --domain-min, --domain-max)";
            throw std::invalid_argument{oss.str()};
        }
    }
}

Network::Dataset::Dataset(std::size_t nInputs_, std::size_t nClasses_, std::string_view fileName)
    : _nInputs{nInputs_},
      _nClasses{nClasses_} {
    std::ifstream file{std::string{fileName}};
    if (not file.good()) { throw std::ifstream::failure{"Could not open dataset file "s + std::string{fileName}}; }

    for (std::size_t label = 0; label < nClasses_; ++label) {
        getSampleIndicesOfClass(label);
    }

    // Read the first line to skip the header
    std::string header;
    getline(file, header);

    std::string line;
    Sample::Idx idx{};
    while (std::getline(file, line)) {
        std::istringstream ss{line};
        std::string field;
        Sample sample;
        while (std::getline(ss, field, ',')) {
            sample.push_back(decimalToFloat(field));
        }
        assert(not sample.empty());
        //+ do not require the expected class: it is only used for filtering the samples and in the statistics,
        // e.g. determine its presence by the number of the inputs of the network
        spexplain::Float expectedClassFloat = sample.back();
        assert(expectedClassFloat == std::floor(expectedClassFloat));
        sample.pop_back();
        samples.push_back(std::move(sample));

        Classification::Label label = expectedClassFloat;
        expectedClassifications.push_back({.label = label});
#ifndef NDEBUG
        expectedClassificationLabels.insert(label);
#endif

        SampleIndices & sampleIndicesOfClass = getSampleIndicesOfClass(label);
        sampleIndicesOfClass.push_back(idx);

        ++idx;
    }

    assert(not samples.empty());
    assert(size() == samples.size());
    assert(size() == expectedClassifications.size());

    assert(nClasses_ >= 2);
    assert(expectedClassificationLabels.size() <= nClasses_);
    assert(*expectedClassificationLabels.rbegin() < nClasses_);
    assert(sampleIndicesOfClasses.size() == nClasses_);
}

Network::Dataset::SampleIndices Network::Dataset::getSampleIndices() const {
    SampleIndices indices(size());
    std::iota(indices.begin(), indices.end(), 0);
    return indices;
}

auto & Network::Dataset::getSampleIndicesOfClassTp(auto & vec, Classification::Label label) {
    if constexpr (not std::is_const_v<std::remove_reference_t<decltype(vec)>>) {
        std::size_t const requiredSize = label + 1;
        if (vec.size() < requiredSize) { vec.resize(requiredSize); }
    }

    return vec[label];
}

Network::Dataset::SampleIndices const & Network::Dataset::getSampleIndicesOfClass(Classification::Label label) const {
    return getSampleIndicesOfClassTp(sampleIndicesOfClasses, label);
}

Network::Dataset::SampleIndices & Network::Dataset::getSampleIndicesOfClass(Classification::Label label) {
    return getSampleIndicesOfClassTp(sampleIndicesOfClasses, label);
}

Network::Dataset::SampleIndices const &
Network::Dataset::getSampleIndicesOfExpectedClass(Classification::Label label) const {
    return getSampleIndicesOfClass(label);
}

void Network::Dataset::setComputedOutputs(Outputs outs) {
    assert(outs.size() == size());
    computedOutputs = std::move(outs);

#ifndef NDEBUG
    for (auto & output : computedOutputs) {
        assert(output.classification.label < nClasses());
        assert(not output.values.empty());
        if (nClasses() == 2) {
            assert(output.values.size() + 1 <= nClasses());
        } else {
            assert(output.values.size() <= nClasses());
        }
    }
#endif

    setCorrectAndIncorrectSamples();
}

bool Network::Dataset::isCorrect(Sample::Idx idx) {
    auto const expectedLabel = getExpectedClassification(idx).label;
    auto const computedLabel = getComputedOutput(idx).classification.label;

    return expectedLabel == computedLabel;
}

void Network::Dataset::setCorrectAndIncorrectSamples() {
    std::size_t const nClasses_ = nClasses();
    for (std::size_t label = 0; label < nClasses_; ++label) {
        getCorrectSampleIndicesOfClass(label);
        getIncorrectSampleIndicesOfClass(label);
    }

    std::size_t const size_ = size();
    for (Sample::Idx idx = 0; idx < size_; ++idx) {
        bool const correct = isCorrect(idx);

        auto & targetSampleIndices = correct ? correctSampleIndices : incorrectSampleIndices;
        targetSampleIndices.push_back(idx);

        auto const label = getExpectedClassification(idx).label;
        auto & targetSampleIndicesOfClass =
            correct ? getCorrectSampleIndicesOfClass(label) : getIncorrectSampleIndicesOfClass(label);
        targetSampleIndicesOfClass.push_back(idx);
    }

    assert(size() == correctSampleIndices.size() + incorrectSampleIndices.size());

    assert(correctSampleIndicesOfClasses.size() == nClasses_);
    assert(incorrectSampleIndicesOfClasses.size() == nClasses_);
}

Network::Dataset::SampleIndices const & Network::Dataset::getCorrectSampleIndices() const {
    return correctSampleIndices;
}

Network::Dataset::SampleIndices const & Network::Dataset::getIncorrectSampleIndices() const {
    return incorrectSampleIndices;
}

Network::Dataset::SampleIndices const &
Network::Dataset::getCorrectSampleIndicesOfClass(Classification::Label label) const {
    return getSampleIndicesOfClassTp(correctSampleIndicesOfClasses, label);
}

Network::Dataset::SampleIndices const &
Network::Dataset::getIncorrectSampleIndicesOfClass(Classification::Label label) const {
    return getSampleIndicesOfClassTp(incorrectSampleIndicesOfClasses, label);
}

Network::Dataset::SampleIndices & Network::Dataset::getCorrectSampleIndicesOfClass(Classification::Label label) {
    return getSampleIndicesOfClassTp(correctSampleIndicesOfClasses, label);
}

Network::Dataset::SampleIndices & Network::Dataset::getIncorrectSampleIndicesOfClass(Classification::Label label) {
    return getSampleIndicesOfClassTp(incorrectSampleIndicesOfClasses, label);
}

Network::Dataset::SampleIndices const &
Network::Dataset::getCorrectSampleIndicesOfExpectedClass(Classification::Label label) const {
    return getCorrectSampleIndicesOfClass(label);
}

Network::Dataset::SampleIndices const &
Network::Dataset::getIncorrectSampleIndicesOfExpectedClass(Classification::Label label) const {
    return getIncorrectSampleIndicesOfClass(label);
}
} // namespace spexplain
