#include <spexplain/framework/Config.h>
#include <spexplain/framework/Framework.h>
#include <spexplain/framework/expand/strategy/Strategies.h>
#include <spexplain/framework/explanation/Explanation.h>
#include <spexplain/network/Dataset.h>
#include <spexplain/network/Network.h>
#include <spexplain/common/String.h>

#include <algorithm>
#include <cctype>
#include <iomanip>
#include <iostream>
#include <optional>
#include <ranges>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>

#include <getopt.h>

namespace {
void printUsageStrategyRow(std::ostream & os, std::string_view name, std::vector<std::string_view> params = {},
                           std::vector<std::string_view> defaultParams = {}) {
    os << std::setw(12) << name;
    if (not params.empty()) {
        os << ": " << params.front();
        for (auto param : params | std::views::drop(1)) {
            os << ", " << param;
        }
        if (not defaultParams.empty()) {
            os << " (default: " << defaultParams.front();
            for (auto param : defaultParams | std::views::drop(1)) {
                os << ", " << param;
            }
            os << ')';
        }
    }
    os << '\n';
}

constexpr int optMaxWidth = 7;
constexpr int optArgMaxWidth = 7;

void printUsageOptRow(std::ostream & os, char opt, std::string_view arg = "", std::string_view desc = "") {
    os << "    -" << opt << ' ';
    os << std::left << std::setw(optArgMaxWidth);
    if (arg.empty()) {
        os << ' ';
    } else {
        os << arg;
        if (arg.size() >= optArgMaxWidth) { os << '\n' << std::left << std::setw(optMaxWidth + optArgMaxWidth) << ' '; }
    }
    os << desc << '\n';
}

void printUsageLongOptRow(std::ostream & os, std::string_view longOpt, std::string_view arg = "",
                          std::string_view desc = "") {
    os << "    --" << longOpt << " " << arg << '\n';
    if (desc.empty()) { return; }

    os << std::left << std::setw(optMaxWidth + optArgMaxWidth) << ' ' << desc << '\n';
}

bool stringViewToBool(std::string_view sw) {
    bool val;
    std::string str{sw};
    std::istringstream iss{str};
    iss >> std::boolalpha >> val;
    if (not iss) { throw std::invalid_argument{"Expected a boolean, got: "s + str}; }
    return val;
}

// A comma-separated list of numbers, e.g. "29,0,0,94"; a single number stands for all the inputs
spexplain::Vector<spexplain::Float> parseDomainBounds(std::string_view sw, std::size_t nInputs) {
    spexplain::Vector<spexplain::Float> values;
    std::istringstream iss{std::string{sw}};
    std::string token;
    while (std::getline(iss, token, ',')) {
        try {
            values.push_back(spexplain::decimalToFloat(token));
        } catch (std::invalid_argument const &) {
            throw std::invalid_argument{"Expected a comma-separated list of numbers, got: "s + std::string{sw}};
        }
    }
    if (values.size() == 1) { values.resize(nInputs, values.front()); }
    if (values.size() != nInputs) {
        throw std::invalid_argument{"Expected "s + std::to_string(nInputs) + " input bounds or a single one, got " +
                                    std::to_string(values.size())};
    }
    return values;
}

void printUsage(char * const argv[], std::ostream & os = std::cout) {
    using spexplain::Framework;
    using spexplain::expand::opensmt::InterpolationStrategy;
    using spexplain::expand::opensmt::UnsatCoreStrategy;

    assert(argv);
    std::string const cmd = argv[0];

    os << "USAGE: " << cmd;
    os << " [<action>] <args> [<options>]\n";

    os << "ACTIONS: [explain] dump-psi\n";
    os << "ARGS:\n";
    os << "\t explain:\t <nn_model_fn> <dataset_fn> [<exp_strategies_spec>]\n";
    os << "\t dump-psi:\t <nn_model_fn>\n";
    os << "<nn_model_fn>: a network in the NNet format (*.nnet) or in the ONNX format (*.onnx)\n";

    os << "STRATEGIES SPEC: '<spec1>[; <spec2>]...'\n";
    os << "Each spec: '<name>[ <param>[, <param>]...]'\n";
    os << "Strategies and possible parameters:\n";
    //+ template by the strategy and move the params to the classes as well
    printUsageStrategyRow(os, Framework::Expand::NopStrategy::name());
    printUsageStrategyRow(os, Framework::Expand::AbductiveStrategy::name());
    //+ also include 'vars'
    printUsageStrategyRow(os, Framework::Expand::TrialAndErrorStrategy::name(), {"n <int>"}, {"n 4"});
    printUsageStrategyRow(os, UnsatCoreStrategy::name(), {"interval", "min", "vars x<i>..."});
    printUsageStrategyRow(os, InterpolationStrategy::name(),
                          {"weak", "strong", "weaker", "stronger", "bweak", "bstrong", "aweak", "astrong", "aweaker",
                           "astronger", "afactor <factor>", "vars x<i>..."},
                          {"aweak", "bstrong"});
    printUsageStrategyRow(os, Framework::Expand::SliceStrategy::name(), {"[vars] x<i>..."});
    os << "Default strategy: " << InterpolationStrategy::name() << '\n';

    os << "VERIFIERS: opensmt";
#ifdef MARABOU
    os << " marabou";
#endif
    os << '\n';

    os << "OPTIONS:\n";
    printUsageLongOptRow(os, "help");
    printUsageOptRow(os, 'h', "", "Prints this help message and exits");
    printUsageLongOptRow(os, "verifier");
    printUsageOptRow(os, 'V', "<name>", "Set the verifier");
    printUsageLongOptRow(os, "input-explanations");
    printUsageOptRow(os, 'E', "<file>", "Use explanations from the file as starting points");
    printUsageLongOptRow(os, "output-explanations");
    printUsageOptRow(os, 'e', "<file>",
                     "Output explanations into the file (default: "s + Framework::Config::defaultExplanationsFileName +
                         ")");
    printUsageLongOptRow(os, "output-stats");
    printUsageOptRow(os, 's', "<file>", "Output statistics into the file");
    printUsageLongOptRow(os, "output-times", "<file>", "Output runtime splits into the file");
    printUsageLongOptRow(os, "verbose");
    printUsageOptRow(os, 'v', "", "Run in verbose mode");
    printUsageLongOptRow(os, "quiet");
    printUsageOptRow(os, 'q', "", "Run in quiet mode");
    printUsageLongOptRow(os, "reverse-var");
    printUsageOptRow(os, 'R', "", "Reverse the order of variables");
    printUsageLongOptRow(os, "encoding-neuron-vars", "true|false",
                         "Encode the internal neurons using (or not) auxiliary variables");
    printUsageLongOptRow(os, "encoding-output-vars", "true|false",
                         "Encode the output neurons using (or not) auxiliary variables");
    printUsageLongOptRow(os, "encoding-relu-lower-bounds", "true|false",
                         "Encode ReLUs using (or not) firm lower bounds");
    printUsageLongOptRow(os, "allow-neuron-vars-in-explanations", "true|false",
                         "Allow (or not) variables of internal neurons in explanations (regardless of used encoding)");
    printUsageLongOptRow(os, "domain-epsilon", "<fraction>",
                         "Restrict each explanation to the box around the sample of the radius given as a fraction of "
                         "the domain of each feature (relative, not absolute; L-inf, opensmt only); the box is part of "
                         "the explanation");
    printUsageLongOptRow(os, "round-network", "<tolerance>",
                         "Round the weights and biases to the fewest binary places within the absolute tolerance "
                         "(opensmt only); the classification is then asserted with a sound margin wrt. the original "
                         "network");
    printUsageLongOptRow(os, "round-network-fallback", "refine|skip",
                         "For the samples whose output is within the margin, refine the rounding (default; up to the "
                         "original network) or skip them");
    printUsageLongOptRow(
        os, "fix-default-sample-neuron-activations", "all|none|[in]active",
        "Set default fixing of given sample-based neuron activations (default: "s +
            defaultSampleNeuronActivationsToString(Framework::Config::defaultFixingOfSampleNeuronActivations) + ")");
    printUsageLongOptRow(
        os, "guide-default-sample-neuron-activations", "all|none|[in]active",
        "Set default guidance of given sample-based neuron activations (default: "s +
            defaultSampleNeuronActivationsToString(Framework::Config::defaultGuidanceOfSampleNeuronActivations) + ")");
    printUsageLongOptRow(os, "fix-all-sample-neuron-activations-at", "<l>,[-]<n>",
                         "Fix (or not with '-') sample neuron activation for given layer and neuron but all samples");
    printUsageLongOptRow(os, "guide-all-sample-neuron-activations-at", "<l>,[-]<n>",
                         "Guide (or not with '-') sample neuron activation for given layer and neuron but all samples");
    printUsageLongOptRow(os, "fix-sample-neuron-activation-at", "<idx>,<l>,[-]<n>",
                         "Fix (or not with '-') sample neuron activation for given sample, layer and neuron");
    printUsageLongOptRow(os, "guide-sample-neuron-activation-at", "<idx>,<l>,[-]<n>",
                         "Guide (or not with '-') sample neuron activation for given sample, layer and neuron");
    printUsageLongOptRow(os, "input-fix-sample-neuron-activations", "<file>",
                         "Fix sample neuron activations as specified in the file");
    printUsageLongOptRow(os, "input-guide-sample-neuron-activations", "<file>",
                         "Guide sample neuron activations as specified in the file");
    printUsageLongOptRow(os, "domain-min", "<v1>,<v2>,...|<v>",
                         "The minimums of the input domain (default: from the NNet file, 0 for ONNX)");
    printUsageLongOptRow(os, "domain-max", "<v1>,<v2>,...|<v>",
                         "The maximums of the input domain (default: from the NNet file, 1 for ONNX)");
    printUsageOptRow(os, 'S', "", "Print the resulting explanations in the SMT-LIB2 format");
    printUsageOptRow(os, 'I', "", "Print the resulting explanations in the form of intervals");
    printUsageOptRow(os, 'B', "", "Print the resulting explanations in the form of bounds");
    printUsageLongOptRow(os, "format", "smtlib2|intervals|bounds",
                         "Use one of the output explanation formats (default: smtlib2)");
    printUsageLongOptRow(os, "shuffle-samples");
    printUsageOptRow(os, 'r', "", "Shuffle (randomize) the samples selected by -i or -n");
    printUsageLongOptRow(os, "max-samples");
    printUsageOptRow(os, 'n', "<int>", "Maximum no. samples to be processed");
    printUsageLongOptRow(os, "samples");
    printUsageOptRow(os, 'i', "<idx>|[<idx>]-[<idx2>]",
                     "Only process sample <idx>, or samples from <idx> (default: 1) to <idx2> (default: last)");
    printUsageLongOptRow(os, "filter-samples", "[in]correct|class<c>",
                         "Only process sample points that match the given filter");
    printUsageLongOptRow(os, "time-limit-per");
    printUsageOptRow(os, 't', "<ms>", "Time limit per explanation in miliseconds");

    os << "\nEXAMPLES:\n";
    os << cmd << " data/models/toy.nnet data/datasets/toy.csv\n";
    os << cmd << " explain data/models/toy.nnet data/datasets/toy.csv abductive -e data/explanations/toy.phi.txt\n";
    os << cmd << " data/models/toy.nnet data/datasets/toy.csv 'ucore interval, min' -RS -e toy.phi.txt\n";
    os << cmd << " data/models/toy.nnet data/datasets/toy.csv 'itp aweaker, bstrong; ucore'\n";
    os << cmd << " data/models/toy.nnet data/datasets/toy.csv 'trial n 3' -n2 -s stats.txt\n";
    os << cmd << " dump-psi data/models/toy.nnet\n";

    os.flush();
}

std::optional<int> getOpts(int argc, char * argv[], spexplain::Framework::Config & config, spexplain::Network & network,
                           std::string * explanationsFnPtr = nullptr) {

    int selectedLongOpt = 0;
    // constexpr int versionLongOpt = 1;
    constexpr int formatLongOpt = 2;
    constexpr int filterLongOpt = 3;
    constexpr int outputTimesLongOpt = 4;
    constexpr int fixDefaultSampleNeuronActivationsLongOpt = 5;
    constexpr int guideDefaultSampleNeuronActivationsLongOpt = 6;
    constexpr int fixAllSampleNeuronActivationsLongOpt = 7;
    constexpr int guideAllSampleNeuronActivationsLongOpt = 8;
    constexpr int fixSampleNeuronActivationLongOpt = 9;
    constexpr int guideSampleNeuronActivationLongOpt = 10;
    constexpr int inputFixSampleNeuronActivationsLongOpt = 11;
    constexpr int inputGuideSampleNeuronActivationsLongOpt = 12;
    constexpr int encodingNeuronVarsLongOpt = 13;
    constexpr int encodingOutputVarsLongOpt = 14;
    constexpr int encodingReluLowerBoundsLongOpt = 15;
    constexpr int allowNeuronVarsInExplanationsLongOpt = 16;
    constexpr int domainEpsilonLongOpt = 17;
    constexpr int roundNetworkLongOpt = 18;
    constexpr int roundNetworkFallbackLongOpt = 19;
    constexpr int domainMinLongOpt = 20;
    constexpr int domainMaxLongOpt = 21;

    struct ::option longOptions[] = {
        {"help", no_argument, nullptr, 'h'},
        {"verifier", required_argument, nullptr, 'V'},
        {"input-explanations", required_argument, nullptr, 'E'},
        {"output-explanations", required_argument, nullptr, 'e'},
        {"output-stats", required_argument, nullptr, 's'},
        {"output-times", required_argument, &selectedLongOpt, outputTimesLongOpt},
        {"verbose", no_argument, nullptr, 'v'},
        {"quiet", no_argument, nullptr, 'q'},
        // {"version", no_argument, &selectedLongOpt, versionLongOpt},
        {"reverse-var", no_argument, nullptr, 'R'},
        {"encoding-neuron-vars", required_argument, &selectedLongOpt, encodingNeuronVarsLongOpt},
        {"encoding-output-vars", required_argument, &selectedLongOpt, encodingOutputVarsLongOpt},
        {"encoding-relu-lower-bounds", required_argument, &selectedLongOpt, encodingReluLowerBoundsLongOpt},
        {"allow-neuron-vars-in-explanations", required_argument, &selectedLongOpt,
         allowNeuronVarsInExplanationsLongOpt},
        {"domain-epsilon", required_argument, &selectedLongOpt, domainEpsilonLongOpt},
        {"round-network", required_argument, &selectedLongOpt, roundNetworkLongOpt},
        {"round-network-fallback", required_argument, &selectedLongOpt, roundNetworkFallbackLongOpt},
        {"fix-default-sample-neuron-activations", required_argument, &selectedLongOpt,
         fixDefaultSampleNeuronActivationsLongOpt},
        {"guide-default-sample-neuron-activations", required_argument, &selectedLongOpt,
         guideDefaultSampleNeuronActivationsLongOpt},
        {"fix-all-sample-neuron-activations-at", required_argument, &selectedLongOpt,
         fixAllSampleNeuronActivationsLongOpt},
        {"guide-all-sample-neuron-activations-at", required_argument, &selectedLongOpt,
         guideAllSampleNeuronActivationsLongOpt},
        {"fix-sample-neuron-activation-at", required_argument, &selectedLongOpt, fixSampleNeuronActivationLongOpt},
        {"guide-sample-neuron-activation-at", required_argument, &selectedLongOpt, guideSampleNeuronActivationLongOpt},
        {"input-fix-sample-neuron-activations", required_argument, &selectedLongOpt,
         inputFixSampleNeuronActivationsLongOpt},
        {"input-guide-sample-neuron-activations", required_argument, &selectedLongOpt,
         inputGuideSampleNeuronActivationsLongOpt},
        {"domain-min", required_argument, &selectedLongOpt, domainMinLongOpt},
        {"domain-max", required_argument, &selectedLongOpt, domainMaxLongOpt},
        {"format", required_argument, &selectedLongOpt, formatLongOpt},
        {"shuffle-samples", no_argument, nullptr, 'r'},
        {"max-samples", required_argument, nullptr, 'n'},
        {"samples", required_argument, nullptr, 'i'},
        {"filter-samples", required_argument, &selectedLongOpt, filterLongOpt},
        {"time-limit-per", required_argument, nullptr, 't'},
        {0, 0, 0, 0}};

    // getopt_long reports the errors itself (with the names of the options)
    std::string optString = "hV:E:e:s:vqRSIBrn:i:t:";

    config.init(network);

    std::optional<spexplain::Vector<spexplain::Float>> optDomainMinimums;
    std::optional<spexplain::Vector<spexplain::Float>> optDomainMaximums;

    while (true) {
        int optIndex = 0;
        int c = getopt_long(argc, argv, optString.c_str(), longOptions, &optIndex);
        if (c == -1) { break; }

        switch (c) {
            case 0: {
                bool const hasArgument = optarg;
                std::string_view optargStr;
                if (hasArgument) { optargStr = optarg; }
                switch (selectedLongOpt) {
                    case outputTimesLongOpt:
                        config.setTimesFileName(optargStr);
                        break;
                    case formatLongOpt:
                        if (optargStr == "smtlib2") {
                            config.printIntervalExplanationsInSmtLib2Format();
                        } else if (optargStr == "intervals") {
                            config.printIntervalExplanationsInIntervalFormat();
                        } else {
                            assert(optargStr == "bounds");
                            config.printIntervalExplanationsInBoundFormat();
                        }
                        break;
                    case filterLongOpt: {
                        std::optional<bool> optCorrectnessFilter{};
                        if (optargStr.starts_with("in")) {
                            optargStr.remove_prefix(2);
                            optCorrectnessFilter = false;
                        }
                        if (optargStr == "correct") {
                            if (not optCorrectnessFilter.has_value()) { optCorrectnessFilter = true; }
                        } else {
                            assert(not optCorrectnessFilter.has_value());
                        }
                        if (optCorrectnessFilter.has_value()) {
                            if (*optCorrectnessFilter) {
                                config.filterCorrectSamples();
                            } else {
                                config.filterIncorrectSamples();
                            }
                            break;
                        }

                        if (optargStr.starts_with("class")) {
                            optargStr.remove_prefix(5);
                            spexplain::Network::Classification::Label l;
                            l = std::stoi(std::string{optargStr});
                            config.filterSamplesOfExpectedClass(l);
                            break;
                        }

                        assert(false);
                        break;
                    }
                    case domainMinLongOpt:
                        assert(hasArgument);
                        optDomainMinimums = parseDomainBounds(optargStr, network.nInputs());
                        break;
                    case domainMaxLongOpt:
                        assert(hasArgument);
                        optDomainMaximums = parseDomainBounds(optargStr, network.nInputs());
                        break;
                    case encodingNeuronVarsLongOpt:
                        assert(hasArgument);
                        config.setEncodingNeuronVars(stringViewToBool(optargStr));
                        break;
                    case encodingOutputVarsLongOpt:
                        assert(hasArgument);
                        config.setEncodingOutputVars(stringViewToBool(optargStr));
                        break;
                    case encodingReluLowerBoundsLongOpt:
                        assert(hasArgument);
                        config.setEncodingReluLowerBounds(stringViewToBool(optargStr));
                        break;
                    case allowNeuronVarsInExplanationsLongOpt:
                        assert(hasArgument);
                        config.allowNeuronVarsInExplanations(stringViewToBool(optargStr));
                        break;
                    case domainEpsilonLongOpt: {
                        assert(hasArgument);
                        spexplain::Float const epsilon = std::stod(std::string{optargStr});
                        if (not(epsilon > 0 and epsilon <= 1)) {
                            throw std::invalid_argument{"Expected a fraction of the domain in (0, 1], got: "s +
                                                        std::string{optargStr}};
                        }
                        // The box of the whole domain is redundant: the same as without the option
                        if (epsilon < 1) { config.setDomainEpsilon(epsilon); }
                        break;
                    }
                    case roundNetworkLongOpt: {
                        assert(hasArgument);
                        auto const tolerance = spexplain::decimalToFloat(optargStr);
                        if (not(tolerance > 0)) {
                            throw std::invalid_argument{"Expected a positive tolerance, got: "s +
                                                        std::string{optargStr}};
                        }
                        config.setNetworkRoundingTolerance(tolerance);
                        break;
                    }
                    case roundNetworkFallbackLongOpt: {
                        assert(hasArgument);
                        using Fallback = spexplain::Framework::Config::NetworkRoundingFallback;
                        if (optargStr == "refine") {
                            config.setNetworkRoundingFallback(Fallback::refine);
                        } else if (optargStr == "skip") {
                            config.setNetworkRoundingFallback(Fallback::skip);
                        } else {
                            throw std::invalid_argument{"Expected refine or skip, got: "s + std::string{optargStr}};
                        }
                        break;
                    }
                    case fixDefaultSampleNeuronActivationsLongOpt:
                        config.fixDefaultSampleNeuronActivations(
                            spexplain::makeDefaultSampleNeuronActivations(optargStr));
                        break;
                    case guideDefaultSampleNeuronActivationsLongOpt:
                        config.guideDefaultSampleNeuronActivations(
                            spexplain::makeDefaultSampleNeuronActivations(optargStr));
                        break;
                    case fixAllSampleNeuronActivationsLongOpt: {
                        auto pos = spexplain::makeHiddenNeuronPosition(optargStr);
                        config.fixAllSampleNeuronActivationsAt(pos);
                        break;
                    }
                    case guideAllSampleNeuronActivationsLongOpt: {
                        auto pos = spexplain::makeHiddenNeuronPosition(optargStr);
                        config.guideAllSampleNeuronActivationsAt(pos);
                        break;
                    }
                    case fixSampleNeuronActivationLongOpt: {
                        auto [idx, pos] = spexplain::makeHiddenNeuronPositionOfSample(optargStr);
                        config.fixSampleNeuronActivationAt(idx, pos);
                        break;
                    }
                    case guideSampleNeuronActivationLongOpt: {
                        auto [idx, pos] = spexplain::makeHiddenNeuronPositionOfSample(optargStr);
                        config.guideSampleNeuronActivationAt(idx, pos);
                        break;
                    }
                    case inputFixSampleNeuronActivationsLongOpt:
                        spexplain::parseFixSampleNeuronActivations(config, optargStr);
                        break;
                    case inputGuideSampleNeuronActivationsLongOpt:
                        spexplain::parseGuideSampleNeuronActivations(config, optargStr);
                        break;
                }
                break;
            }
            case 'h':
                printUsage(argv);
                return 0;
            case 'V':
                config.setVerifierName(optarg);
                break;
            case 'E':
                if (not explanationsFnPtr) {
                    std::cerr << "Option '-" << char(c) << "' is invalid in this context\n";
                    printUsage(argv, std::cerr);
                    return 1;
                }
                *explanationsFnPtr = optarg;
                break;
            case 'e':
                config.setExplanationsFileName(optarg);
                break;
            case 's':
                config.setStatsFileName(optarg);
                break;
            case 'v':
                config.beVerbose();
                break;
            case 'q':
                config.beQuiet();
                break;
            case 'R':
                config.reverseVarOrdering();
                break;
            case 'S':
                config.printIntervalExplanationsInSmtLib2Format();
                break;
            case 'I':
                config.printIntervalExplanationsInIntervalFormat();
                break;
            case 'B':
                config.printIntervalExplanationsInBoundFormat();
                break;
            case 'r':
                config.shuffleSamples();
                break;
            case 'n': {
                auto const n = std::stoull(optarg);
                config.setMaxSamples(n);
                break;
            }
            case 'i': {
                // <idx> | <idx>-<idx2> | <idx>- | -<idx2>
                std::string_view const sw{optarg};
                auto const parseIdx = [](std::string_view idxSw) -> std::optional<std::size_t> {
                    if (idxSw.empty() or
                        not std::ranges::all_of(idxSw, [](unsigned char ch) { return std::isdigit(ch); })) {
                        return std::nullopt;
                    }
                    std::size_t const idx = std::stoull(std::string{idxSw});
                    if (idx == 0) { return std::nullopt; }
                    return idx;
                };
                auto const dashPos = sw.find('-');
                std::string_view const firstSw = sw.substr(0, dashPos);
                std::string_view const lastSw = (dashPos == std::string_view::npos) ? firstSw : sw.substr(dashPos + 1);
                auto const optFirstIdx = firstSw.empty() ? std::optional<std::size_t>{1} : parseIdx(firstSw);
                auto const optLastIdx = lastSw.empty() ? std::optional<std::size_t>{} : parseIdx(lastSw);
                bool const lastIsValid = lastSw.empty() ? not firstSw.empty() : optLastIdx.has_value();
                if (not optFirstIdx or not lastIsValid or (optLastIdx and *optLastIdx < *optFirstIdx)) {
                    std::cerr << "Option '-" << char(c) << "': invalid samples specification: " << sw << '\n';
                    printUsage(argv, std::cerr);
                    return 1;
                }
                config.setFirstSampleIdx(*optFirstIdx);
                if (optLastIdx) { config.setLastSampleIdx(*optLastIdx); }
                break;
            }
            case 't': {
                auto const limit = std::stoull(optarg);
                config.setTimeLimitPerExplanation(limit);
                break;
            }
            default:
                // An unrecognized or ambiguous option, or a missing argument
                assert(c == '?');
                std::cerr << '\n';
                printUsage(argv, std::cerr);
                return 1;
        }
    }

    if (optDomainMinimums or optDomainMaximums) {
        network.setInputBounds(optDomainMinimums.value_or(network.getInputLowerBounds()),
                               optDomainMaximums.value_or(network.getInputUpperBounds()));
    }

    return std::nullopt;
}

void roundNetwork(spexplain::Network & network, spexplain::Framework::Config const & config) {
    auto const optTolerance = config.getNetworkRoundingTolerance();
    if (not optTolerance) { return; }

    std::size_t const places = spexplain::Network::roundingPlacesWithin(*optTolerance);
    network.setRounding(places);
    if (not config.isQuiet()) {
        // The exact decimals of the margins (cf. floatToDecimalString)
        std::cout << "Rounded the network with tolerance " << *optTolerance << " (" << places
                  << " binary places), the error of the outputs is at most "
                  << spexplain::floatToDecimalString(network.getOutputRoundingError());
        if (network.nOutputs() > 1) {
            std::cout << ", of their differences "
                      << spexplain::floatToDecimalString(network.getOutputDifferenceRoundingError());
        }
        std::cout << '\n';
    }
}

int mainExplain(int argc, char * argv[], int i, int nArgs) {
    assert(nArgs >= 1);

    constexpr int minArgs = 2;
    if (nArgs < minArgs) {
        std::cerr << "Expected at least " << minArgs << " arguments for explain, got: " << nArgs << '\n';
        printUsage(argv, std::cerr);
        return 1;
    }

    std::string_view const nnModelFn = argv[++i];
    auto networkPtr = spexplain::Network::fromFile(nnModelFn);
    assert(networkPtr);

    std::string_view const datasetFn = argv[++i];

    // The strategies spec is optional, options may directly follow the dataset
    bool const hasStrategiesSpec = (i + 1 < argc) and argv[i + 1][0] != '-';
    std::string_view const strategiesSpec = hasStrategiesSpec ? argv[++i] : "";

    std::string explanationsFn;

    spexplain::Framework::Config config;

    if (auto optRet = getOpts(argc, argv, config, *networkPtr, &explanationsFn)) { return *optRet; }
    roundNetwork(*networkPtr, config);

    std::istringstream strategiesSpecIss{std::string{strategiesSpec}};
    spexplain::Framework framework{config, std::move(networkPtr), strategiesSpecIss};

    auto dataset = spexplain::Network::Dataset{framework.getNetwork(), datasetFn};
    std::size_t const size = dataset.size();

    spexplain::Explanations explanations =
        explanationsFn.empty() ? framework.explain(dataset) : framework.expand(explanationsFn, dataset);
    assert(explanations.size() == size);

    return 0;
}

int mainDumpPsi(int argc, char * argv[], int i, [[maybe_unused]] int nArgs) {
    assert(nArgs >= 1);

    std::string_view const nnModelFn = argv[++i];
    auto networkPtr = spexplain::Network::fromFile(nnModelFn);
    assert(networkPtr);

    spexplain::Framework::Config config;

    if (auto optRet = getOpts(argc, argv, config, *networkPtr)) { return *optRet; }
    roundNetwork(*networkPtr, config);

    if (config.getDomainEpsilon() and not config.isQuiet()) {
        std::cerr << "Warning: --domain-epsilon has no effect on dump-psi (no samples)\n";
    }

    spexplain::Framework framework{config};
    framework.setNetwork(std::move(networkPtr));
    //+ default to opensmt unless set explicitly: implicitly selected marabou does not implement the dump
    framework.setVerifier();

    framework.dumpDomainsAsSmtLib2Query();
    framework.dumpClassificationsAsSmtLib2Queries();

    return 0;
}
} // namespace

int main(int argc, char * argv[]) try {
    constexpr int minArgs = 2;

    int nArgs = argc - 1;
    assert(nArgs >= 0);
    if (nArgs == 0) {
        printUsage(argv);
        return 0;
    }

    if (nArgs < minArgs) {
        std::cerr << "Expected at least " << minArgs << " arguments, got: " << nArgs << '\n';
        printUsage(argv, std::cerr);
        return 1;
    }

    int i = 0;
    std::string_view const maybeAction = argv[++i];
    --nArgs;

    if (maybeAction == "explain") { return mainExplain(argc, argv, i, nArgs); }
    if (maybeAction == "dump-psi") { return mainDumpPsi(argc, argv, i, nArgs); }

    // Assume the default action
    --i;
    ++nArgs;
    return mainExplain(argc, argv, i, nArgs);

} catch (std::system_error const & e) {
    std::cerr << "Terminated with a system error:\n" << e.what() << '\n' << std::endl;
    printUsage(argv, std::cerr);
    return e.code().value();
} catch (std::logic_error const & e) {
    std::cerr << "Terminated with a logic error:\n" << e.what() << '\n' << std::endl;
    printUsage(argv, std::cerr);
    return 1;
} catch (std::exception const & e) {
    std::cerr << "Terminated with an exception:\n" << e.what() << '\n' << std::endl;
    printUsage(argv, std::cerr);
    return 2;
}
