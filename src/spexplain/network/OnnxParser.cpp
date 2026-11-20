#include "OnnxParser.h"

#ifdef MARABOU
// Marabou links its own protobuf and the ONNX protocol code generated with it, which must be reused: two versions
// cannot be linked together
#include <onnx.proto3.pb.h>
#else
#include <onnx.pb.h>
#endif

#include <algorithm>
#include <bit>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <functional>
#include <map>
#include <numeric>
#include <optional>
#include <ranges>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

namespace spexplain {
using namespace std::string_literals;

std::unique_ptr<Network> Network::fromONNXFile(std::string_view filename) {
    return OnnxParser::parse(filename);
}

namespace {
    using Shape = std::vector<std::size_t>;
    using Row = AffineLayer::Row;
    using Window = MaxPoolLayer::Window;

    std::size_t sizeOf(Shape const & shape) {
        return std::accumulate(shape.begin(), shape.end(), std::size_t{1}, std::multiplies<>{});
    }

    std::string toString(Shape const & shape) {
        std::string str = "[";
        for (std::size_t i = 0; i < shape.size(); ++i) {
            if (i > 0) { str += ","; }
            str += std::to_string(shape[i]);
        }
        return str + "]";
    }

    // The strides of the dimensions of a row-major tensor
    std::vector<std::size_t> stridesOf(Shape const & shape) {
        std::vector<std::size_t> strides(shape.size(), 1);
        for (std::size_t i = shape.size(); i-- > 1;) {
            strides[i - 1] = strides[i] * shape[i];
        }
        return strides;
    }

    // A floating-point number of the model as the float of the executed network (cf. Network::Float); the tensors
    // keep it in Float, which represents it exactly. The parameters folded from several operators (e.g.
    // BatchNormalization) are computed in Float and converted to Network::Float in the layers: approximations, which
    // may differ from the execution by the framework, e.g. the weights 1/k of AveragePool and 1/c of Div (exact only
    // for powers of two), alpha of Gemm applied to the weights, BatchNormalization not computed step by step in Float
    template<typename T>
    Network::Float toNetworkFloat(T val) {
        return static_cast<Network::Float>(val);
    }

    // A tensor known at load time (weights, biases, shapes, ...)
    struct Constant {
        Shape shape;
        Vector<spexplain::Float> values;
    };

    class Parser {
    public:
        explicit Parser(std::string_view filename);

        std::unique_ptr<Network> parse();

    private:
        [[noreturn]] void error(std::string const & msg) const;
        [[noreturn]] void error(onnx::NodeProto const &, std::string const & msg) const;

        onnx::AttributeProto const * findAttribute(onnx::NodeProto const &, std::string const & name,
                                                   onnx::AttributeProto_AttributeType) const;
        std::int64_t getInt(onnx::NodeProto const &, std::string const & name, std::int64_t defaultValue) const;
        Float getFloat(onnx::NodeProto const &, std::string const & name, Float defaultValue) const;
        std::string getString(onnx::NodeProto const &, std::string const & name, std::string defaultValue) const;
        std::vector<std::int64_t> getInts(onnx::NodeProto const &, std::string const & name,
                                          std::vector<std::int64_t> defaultValue) const;
        std::vector<std::size_t> getSizes(onnx::NodeProto const &, std::string const & name,
                                          std::vector<std::size_t> defaultValue) const;

        Constant readTensor(onnx::TensorProto const &) const;
        Shape readInputShape(onnx::ValueInfoProto const &) const;

        Constant const & getConstant(onnx::NodeProto const &, int inputIdx) const;
        bool hasInput(onnx::NodeProto const & node, int inputIdx) const {
            return node.input_size() > inputIdx and not node.input(inputIdx).empty();
        }
        // The index of the input that is the output of the previous operator
        int variableInputIdx(onnx::NodeProto const &) const;

        std::size_t normalizeAxis(onnx::NodeProto const &, std::int64_t axis, std::size_t rank) const;
        Shape reshapedShape(onnx::NodeProto const &, Shape const &, Constant const & templ) const;
        Shape flattenedShape(onnx::NodeProto const &, Shape const &) const;
        Shape squeezedShape(onnx::NodeProto const &, Shape const &) const;
        Shape unsqueezedShape(onnx::NodeProto const &, Shape const &) const;
        // The permuted shape and the indices of the input of each output
        std::pair<Shape, std::vector<std::size_t>> transposed(onnx::NodeProto const &, Shape const &) const;
        // The index of the constant for each output of an elementwise operation with the variable
        std::vector<std::size_t> broadcastIndices(onnx::NodeProto const &, Shape const & constShape) const;
        // The windows of a pooling layer (without the padding) and the output shape
        std::pair<std::vector<Window>, Shape> poolWindows(onnx::NodeProto const &) const;

        void processNode(onnx::NodeProto const &);
        void processConstantNode(onnx::NodeProto const &);
        void processVariableNode(onnx::NodeProto const &);

        void gemm(onnx::NodeProto const &);
        void matMul(onnx::NodeProto const &);
        void conv(onnx::NodeProto const &);
        void averagePool(onnx::NodeProto const &);
        void maxPool(onnx::NodeProto const &);
        void batchNormalization(onnx::NodeProto const &);
        void elementwise(onnx::NodeProto const &);

        void addAffineLayer(std::vector<Row>, Shape outputShape);

        std::string filename;
        onnx::ModelProto model;

        std::map<std::string, Constant> constants{};

        // All the outputs of the operators on the chain
        std::set<std::string> variables{};
        // The output of the last operator on the chain
        std::string current{};
        Shape currentShape{};
        bool hasTrailingSigmoid{};

        Network::Layers layers{};
    };

    Parser::Parser(std::string_view filename_) : filename{filename_} {
        std::ifstream file{filename, std::ios::binary};
        if (not file.good()) { throw std::ifstream::failure{"Could not open model file " + filename}; }
        if (not model.ParseFromIstream(&file)) { error("could not parse the file"); }
    }

    void Parser::error(std::string const & msg) const {
        throw std::invalid_argument{"ONNX model " + filename + ": " + msg};
    }

    void Parser::error(onnx::NodeProto const & node, std::string const & msg) const {
        error("node '" + node.name() + "' (" + node.op_type() + "): " + msg);
    }

    onnx::AttributeProto const * Parser::findAttribute(onnx::NodeProto const & node, std::string const & name,
                                                       onnx::AttributeProto_AttributeType type) const {
        for (auto const & attr : node.attribute()) {
            if (attr.name() != name) { continue; }
            if (attr.type() != type) { error(node, "unexpected type of attribute '" + name + "'"); }
            return &attr;
        }
        return nullptr;
    }

    std::int64_t Parser::getInt(onnx::NodeProto const & node, std::string const & name,
                                std::int64_t defaultValue) const {
        auto const * attr = findAttribute(node, name, onnx::AttributeProto_AttributeType_INT);
        return attr ? attr->i() : defaultValue;
    }

    Float Parser::getFloat(onnx::NodeProto const & node, std::string const & name, Float defaultValue) const {
        auto const * attr = findAttribute(node, name, onnx::AttributeProto_AttributeType_FLOAT);
        return attr ? toNetworkFloat(attr->f()) : defaultValue;
    }

    std::string Parser::getString(onnx::NodeProto const & node, std::string const & name,
                                  std::string defaultValue) const {
        auto const * attr = findAttribute(node, name, onnx::AttributeProto_AttributeType_STRING);
        return attr ? attr->s() : defaultValue;
    }

    std::vector<std::int64_t> Parser::getInts(onnx::NodeProto const & node, std::string const & name,
                                              std::vector<std::int64_t> defaultValue) const {
        auto const * attr = findAttribute(node, name, onnx::AttributeProto_AttributeType_INTS);
        if (not attr) { return defaultValue; }
        return {attr->ints().begin(), attr->ints().end()};
    }

    std::vector<std::size_t> Parser::getSizes(onnx::NodeProto const & node, std::string const & name,
                                              std::vector<std::size_t> defaultValue) const {
        auto const * attr = findAttribute(node, name, onnx::AttributeProto_AttributeType_INTS);
        if (not attr) { return defaultValue; }
        std::vector<std::size_t> sizes;
        for (std::int64_t val : attr->ints()) {
            if (val < 0) { error(node, "negative value of attribute '" + name + "'"); }
            sizes.push_back(val);
        }
        return sizes;
    }

    template<typename T, typename TConvert>
    void readRawData(std::string const & raw, std::size_t size, Vector<spexplain::Float> & values, TConvert convert) {
        static_assert(std::endian::native == std::endian::little, "ONNX raw data are little-endian");
        if (raw.size() != size * sizeof(T)) { return; }
        for (std::size_t i = 0; i < size; ++i) {
            T val;
            std::memcpy(&val, raw.data() + i * sizeof(T), sizeof(T));
            values.push_back(convert(val));
        }
    }

    Constant Parser::readTensor(onnx::TensorProto const & tensor) const {
        if (tensor.data_location() == onnx::TensorProto_DataLocation_EXTERNAL) {
            error("tensor '" + tensor.name() + "' with external data is not supported");
        }

        Shape shape;
        for (std::int64_t dim : tensor.dims()) {
            if (dim < 0) { error("tensor '" + tensor.name() + "' with a negative dimension"); }
            shape.push_back(dim);
        }
        std::size_t const size = sizeOf(shape);

        Vector<spexplain::Float> values;
        values.reserve(size);
        std::string const & raw = tensor.raw_data();
        auto const toFloat = [](auto val) { return static_cast<Float>(val); };
        switch (tensor.data_type()) {
            case onnx::TensorProto_DataType_FLOAT:
                if (raw.empty()) {
                    for (float val : tensor.float_data()) {
                        values.push_back(toNetworkFloat(val));
                    }
                } else {
                    readRawData<float>(raw, size, values, toNetworkFloat<float>);
                }
                break;
            case onnx::TensorProto_DataType_DOUBLE:
                if (raw.empty()) {
                    for (double val : tensor.double_data()) {
                        values.push_back(toNetworkFloat(val));
                    }
                } else {
                    readRawData<double>(raw, size, values, toNetworkFloat<double>);
                }
                break;
            case onnx::TensorProto_DataType_INT64:
                if (raw.empty()) {
                    for (std::int64_t val : tensor.int64_data()) {
                        values.push_back(val);
                    }
                } else {
                    readRawData<std::int64_t>(raw, size, values, toFloat);
                }
                break;
            case onnx::TensorProto_DataType_INT32:
                if (raw.empty()) {
                    for (std::int32_t val : tensor.int32_data()) {
                        values.push_back(val);
                    }
                } else {
                    readRawData<std::int32_t>(raw, size, values, toFloat);
                }
                break;
            default:
                error("tensor '" + tensor.name() + "' of unsupported data type " + std::to_string(tensor.data_type()));
        }
        if (values.size() != size) {
            error("tensor '" + tensor.name() + "' has " + std::to_string(values.size()) + " values instead of " +
                  std::to_string(size));
        }

        return {.shape = std::move(shape), .values = std::move(values)};
    }

    Shape Parser::readInputShape(onnx::ValueInfoProto const & input) const {
        auto const & type = input.type();
        if (not type.has_tensor_type() or not type.tensor_type().has_shape()) {
            error("input '" + input.name() + "' is not a tensor of a known shape");
        }
        auto const & tensorType = type.tensor_type();
        auto const elemType = tensorType.elem_type();
        if (elemType != onnx::TensorProto_DataType_FLOAT and elemType != onnx::TensorProto_DataType_DOUBLE) {
            error("input '" + input.name() + "' is not of a floating-point type");
        }

        Shape shape;
        for (auto const & dim : tensorType.shape().dim()) {
            if (dim.has_dim_value()) {
                if (dim.dim_value() <= 0) { error("input '" + input.name() + "' with a non-positive dimension"); }
                shape.push_back(dim.dim_value());
                continue;
            }
            // A symbolic dimension is the batch size: one sample at a time
            if (not shape.empty()) {
                error("input '" + input.name() + "' with a symbolic dimension other than the first one");
            }
            shape.push_back(1);
        }
        return shape;
    }

    Constant const & Parser::getConstant(onnx::NodeProto const & node, int inputIdx) const {
        if (not hasInput(node, inputIdx)) { error(node, "missing input " + std::to_string(inputIdx + 1)); }
        auto const & name = node.input(inputIdx);
        auto const it = constants.find(name);
        if (it == constants.end()) { error(node, "input '" + name + "' is supported only as a constant"); }
        return it->second;
    }

    int Parser::variableInputIdx(onnx::NodeProto const & node) const {
        for (int i = 0; i < node.input_size(); ++i) {
            if (node.input(i) == current) { return i; }
        }
        assert(false);
        return -1;
    }

    std::size_t Parser::normalizeAxis(onnx::NodeProto const & node, std::int64_t axis, std::size_t rank) const {
        std::int64_t const irank = rank;
        if (axis < -irank or axis > irank) { error(node, "axis " + std::to_string(axis) + " out of range"); }
        return axis < 0 ? axis + irank : axis;
    }

    Shape Parser::reshapedShape(onnx::NodeProto const & node, Shape const & shape, Constant const & templ) const {
        bool const allowZero = getInt(node, "allowzero", 0) != 0;
        Shape newShape;
        std::optional<std::size_t> inferredIdx;
        for (std::size_t i = 0; i < templ.values.size(); ++i) {
            auto const dim = static_cast<std::int64_t>(templ.values[i]);
            if (dim == -1) {
                if (inferredIdx) { error(node, "more than one inferred dimension"); }
                inferredIdx = i;
                newShape.push_back(1);
            } else if (dim == 0 and not allowZero) {
                if (i >= shape.size()) { error(node, "copied dimension out of range"); }
                newShape.push_back(shape[i]);
            } else if (dim < 0) {
                error(node, "invalid dimension " + std::to_string(dim));
            } else {
                newShape.push_back(dim);
            }
        }
        if (inferredIdx) {
            std::size_t const rest = sizeOf(newShape);
            if (rest == 0 or sizeOf(shape) % rest != 0) { error(node, "cannot infer the dimension"); }
            newShape[*inferredIdx] = sizeOf(shape) / rest;
        }
        if (sizeOf(newShape) != sizeOf(shape)) {
            error(node, "cannot reshape " + toString(shape) + " to " + toString(newShape));
        }
        return newShape;
    }

    Shape Parser::flattenedShape(onnx::NodeProto const & node, Shape const & shape) const {
        std::size_t const axis = normalizeAxis(node, getInt(node, "axis", 1), shape.size());
        Shape const outer(shape.begin(), shape.begin() + axis);
        Shape const inner(shape.begin() + axis, shape.end());
        return {sizeOf(outer), sizeOf(inner)};
    }

    Shape Parser::squeezedShape(onnx::NodeProto const & node, Shape const & shape) const {
        // Since opset 13, the axes are an input
        std::vector<std::int64_t> axes = getInts(node, "axes", {});
        if (hasInput(node, 1)) {
            for (Float axis : getConstant(node, 1).values) {
                axes.push_back(axis);
            }
        }
        std::set<std::size_t> axesSet;
        for (std::int64_t axis : axes) {
            axesSet.insert(normalizeAxis(node, axis, shape.size()));
        }
        Shape newShape;
        for (std::size_t i = 0; i < shape.size(); ++i) {
            bool const squeezed = axesSet.empty() ? shape[i] == 1 : axesSet.contains(i);
            if (not squeezed) {
                newShape.push_back(shape[i]);
                continue;
            }
            if (shape[i] != 1) { error(node, "cannot squeeze a dimension other than 1"); }
        }
        return newShape;
    }

    Shape Parser::unsqueezedShape(onnx::NodeProto const & node, Shape const & shape) const {
        std::vector<std::int64_t> axes = getInts(node, "axes", {});
        if (hasInput(node, 1)) {
            for (Float axis : getConstant(node, 1).values) {
                axes.push_back(axis);
            }
        }
        std::size_t const newRank = shape.size() + axes.size();
        std::set<std::size_t> axesSet;
        for (std::int64_t axis : axes) {
            axesSet.insert(normalizeAxis(node, axis, newRank));
        }
        if (axesSet.size() != axes.size()) { error(node, "repeated axes"); }
        Shape newShape;
        auto it = shape.begin();
        for (std::size_t i = 0; i < newRank; ++i) {
            newShape.push_back(axesSet.contains(i) ? 1 : *it++);
        }
        return newShape;
    }

    std::pair<Shape, std::vector<std::size_t>> Parser::transposed(onnx::NodeProto const & node,
                                                                  Shape const & shape) const {
        std::size_t const rank = shape.size();
        std::vector<std::int64_t> defaultPerm(rank);
        std::iota(defaultPerm.rbegin(), defaultPerm.rend(), 0);
        auto const perm = getInts(node, "perm", defaultPerm);
        if (perm.size() != rank) { error(node, "the permutation does not match the rank"); }
        std::vector<std::size_t> axes;
        for (std::int64_t axis : perm) {
            axes.push_back(normalizeAxis(node, axis, rank));
        }
        if (std::set(axes.begin(), axes.end()).size() != rank) { error(node, "invalid permutation"); }

        Shape newShape;
        for (std::size_t axis : axes) {
            newShape.push_back(shape[axis]);
        }
        auto const strides = stridesOf(shape);
        auto const newStrides = stridesOf(newShape);
        std::vector<std::size_t> inputIndices(sizeOf(shape));
        for (std::size_t outIdx = 0; outIdx < inputIndices.size(); ++outIdx) {
            std::size_t inIdx = 0;
            for (std::size_t i = 0; i < rank; ++i) {
                inIdx += (outIdx / newStrides[i] % newShape[i]) * strides[axes[i]];
            }
            inputIndices[outIdx] = inIdx;
        }
        return {std::move(newShape), std::move(inputIndices)};
    }

    std::vector<std::size_t> Parser::broadcastIndices(onnx::NodeProto const & node, Shape const & constShape) const {
        Shape const & shape = currentShape;
        // Numpy-style, but the result must have the shape of the variable
        if (constShape.size() > shape.size()) { error(node, "the constant has a larger rank than the variable"); }
        std::size_t const offset = shape.size() - constShape.size();
        for (std::size_t i = 0; i < constShape.size(); ++i) {
            if (constShape[i] != 1 and constShape[i] != shape[offset + i]) {
                error(node, "cannot broadcast " + toString(constShape) + " to " + toString(shape));
            }
        }
        auto const strides = stridesOf(shape);
        auto const constStrides = stridesOf(constShape);
        std::vector<std::size_t> indices(sizeOf(shape));
        for (std::size_t idx = 0; idx < indices.size(); ++idx) {
            std::size_t constIdx = 0;
            for (std::size_t i = 0; i < constShape.size(); ++i) {
                if (constShape[i] == 1) { continue; }
                constIdx += (idx / strides[offset + i] % shape[offset + i]) * constStrides[i];
            }
            indices[idx] = constIdx;
        }
        return indices;
    }

    std::pair<std::vector<Window>, Shape> Parser::poolWindows(onnx::NodeProto const & node) const {
        Shape const & shape = currentShape;
        if (shape.size() != 4 or shape[0] != 1) { error(node, "supported only for inputs of shape [1,C,H,W]"); }
        std::string const autoPad = getString(node, "auto_pad", "NOTSET");
        if (autoPad != "NOTSET" and autoPad != "VALID") { error(node, "unsupported auto_pad " + autoPad); }
        if (getInt(node, "ceil_mode", 0) != 0) { error(node, "unsupported ceil_mode"); }
        if (getSizes(node, "dilations", {1, 1}) != std::vector<std::size_t>{1, 1}) {
            error(node, "unsupported dilations");
        }
        auto const kernel = getSizes(node, "kernel_shape", {});
        auto const strides = getSizes(node, "strides", {1, 1});
        auto const pads =
            autoPad == "VALID" ? std::vector<std::size_t>{0, 0, 0, 0} : getSizes(node, "pads", {0, 0, 0, 0});
        if (kernel.size() != 2 or strides.size() != 2 or pads.size() != 4) {
            error(node, "unexpected sizes of the attributes");
        }
        if (std::ranges::find(kernel, 0) != kernel.end() or std::ranges::find(strides, 0) != strides.end()) {
            error(node, "zero kernel size or stride");
        }

        std::size_t const channels = shape[1];
        std::size_t const height = shape[2];
        std::size_t const width = shape[3];
        // pads: [height begin, width begin, height end, width end]
        std::size_t const paddedHeight = height + pads[0] + pads[2];
        std::size_t const paddedWidth = width + pads[1] + pads[3];
        if (paddedHeight < kernel[0] or paddedWidth < kernel[1]) { error(node, "the kernel is larger than the input"); }
        std::size_t const outHeight = (paddedHeight - kernel[0]) / strides[0] + 1;
        std::size_t const outWidth = (paddedWidth - kernel[1]) / strides[1] + 1;

        std::vector<Window> windows;
        windows.reserve(channels * outHeight * outWidth);
        for (std::size_t c = 0; c < channels; ++c) {
            for (std::size_t oh = 0; oh < outHeight; ++oh) {
                for (std::size_t ow = 0; ow < outWidth; ++ow) {
                    Window window;
                    for (std::size_t kh = 0; kh < kernel[0]; ++kh) {
                        for (std::size_t kw = 0; kw < kernel[1]; ++kw) {
                            std::size_t const paddedH = oh * strides[0] + kh;
                            std::size_t const paddedW = ow * strides[1] + kw;
                            if (paddedH < pads[0] or paddedW < pads[1]) { continue; }
                            std::size_t const h = paddedH - pads[0];
                            std::size_t const w = paddedW - pads[1];
                            if (h >= height or w >= width) { continue; }
                            window.push_back((c * height + h) * width + w);
                        }
                    }
                    if (window.empty()) { error(node, "a window covers only the padding"); }
                    windows.push_back(std::move(window));
                }
            }
        }
        return {std::move(windows), Shape{1, channels, outHeight, outWidth}};
    }

    std::unique_ptr<Network> Parser::parse() {
        auto const & graph = model.graph();

        for (auto const & init : graph.initializer()) {
            constants.emplace(init.name(), readTensor(init));
        }

        // Older exporters list the initializers also as inputs
        std::vector<onnx::ValueInfoProto const *> inputs;
        for (auto const & input : graph.input()) {
            if (not constants.contains(input.name())) { inputs.push_back(&input); }
        }
        if (inputs.size() != 1) { error("expected one input, got " + std::to_string(inputs.size())); }
        if (graph.output_size() != 1) { error("expected one output, got " + std::to_string(graph.output_size())); }

        current = inputs.front()->name();
        currentShape = readInputShape(*inputs.front());
        variables.insert(current);
        std::size_t const nInputs = sizeOf(currentShape);

        for (auto const & node : graph.node()) {
            processNode(node);
        }

        if (graph.output(0).name() != current) {
            error("the output '" + graph.output(0).name() + "' is not the end of the chain of operators");
        }

        // ONNX models carry no input domain
        Vector<spexplain::Float> inputMinimums(nInputs, 0);
        Vector<spexplain::Float> inputMaximums(nInputs, 1);
        return std::make_unique<Network>(std::move(inputMinimums), std::move(inputMaximums), std::move(layers));
    }

    void Parser::processNode(onnx::NodeProto const & node) {
        if (not node.domain().empty() and node.domain() != "ai.onnx") {
            error(node, "unsupported domain '" + node.domain() + "'");
        }
        if (node.output_size() < 1) { error(node, "no output"); }

        std::size_t nVariableInputs = 0;
        for (auto const & input : node.input()) {
            // An omitted optional input
            if (input.empty()) { continue; }
            if (constants.contains(input)) { continue; }
            if (input == current) {
                ++nVariableInputs;
                continue;
            }
            if (variables.contains(input)) {
                error(node, "takes '" + input +
                                "', which is not the output of the previous operator: "
                                "only chains of operators are supported");
            }
            error(node, "unknown input '" + input + "'");
        }

        if (nVariableInputs == 0) {
            processConstantNode(node);
            return;
        }
        if (nVariableInputs > 1) { error(node, "takes the output of the previous operator more than once"); }

        processVariableNode(node);
        // Other outputs (e.g. the mask of Dropout) are not supported, any use of them is an unknown input
        current = node.output(0);
        variables.insert(current);
    }

    void Parser::processConstantNode(onnx::NodeProto const & node) {
        std::string const & op = node.op_type();
        auto const insert = [&](Constant constant) { constants.insert_or_assign(node.output(0), std::move(constant)); };

        if (op == "Constant") {
            if (auto const * attr = findAttribute(node, "value", onnx::AttributeProto_AttributeType_TENSOR)) {
                insert(readTensor(attr->t()));
            } else if (auto const * attrF =
                           findAttribute(node, "value_float", onnx::AttributeProto_AttributeType_FLOAT)) {
                insert({.shape = {}, .values = {toNetworkFloat(attrF->f())}});
            } else if (auto const * attrI = findAttribute(node, "value_int", onnx::AttributeProto_AttributeType_INT)) {
                insert({.shape = {}, .values = {static_cast<Float>(attrI->i())}});
            } else if (auto const * attrIs =
                           findAttribute(node, "value_ints", onnx::AttributeProto_AttributeType_INTS)) {
                Vector<spexplain::Float> values;
                for (std::int64_t val : attrIs->ints()) {
                    values.push_back(val);
                }
                insert({.shape = {values.size()}, .values = std::move(values)});
            } else {
                error(node, "unsupported kind of value");
            }
            return;
        }

        Constant const & input = getConstant(node, 0);
        if (op == "Identity") {
            insert(input);
        } else if (op == "Cast") {
            auto const to = getInt(node, "to", onnx::TensorProto_DataType_FLOAT);
            Constant result = input;
            if (to == onnx::TensorProto_DataType_INT64 or to == onnx::TensorProto_DataType_INT32) {
                for (Float & val : result.values) {
                    val = std::trunc(val);
                }
            } else if (to != onnx::TensorProto_DataType_FLOAT and to != onnx::TensorProto_DataType_DOUBLE) {
                error(node, "unsupported target type " + std::to_string(to));
            }
            insert(std::move(result));
        } else if (op == "Reshape") {
            insert({.shape = reshapedShape(node, input.shape, getConstant(node, 1)), .values = input.values});
        } else if (op == "Flatten") {
            insert({.shape = flattenedShape(node, input.shape), .values = input.values});
        } else if (op == "Squeeze") {
            insert({.shape = squeezedShape(node, input.shape), .values = input.values});
        } else if (op == "Unsqueeze") {
            insert({.shape = unsqueezedShape(node, input.shape), .values = input.values});
        } else if (op == "Transpose") {
            auto [shape, inputIndices] = transposed(node, input.shape);
            Vector<spexplain::Float> values;
            values.reserve(inputIndices.size());
            for (std::size_t idx : inputIndices) {
                values.push_back(input.values[idx]);
            }
            insert({.shape = std::move(shape), .values = std::move(values)});
        } else {
            error(node, "unsupported operator on constants");
        }
    }

    void Parser::processVariableNode(onnx::NodeProto const & node) {
        std::string const & op = node.op_type();

        // Only change the shape
        if (op == "Identity") { return; }
        if (op == "Dropout") {
            if (hasInput(node, 2) and getConstant(node, 2).values.front() != 0) {
                error(node, "unsupported training mode");
            }
            return;
        }
        if (op == "Reshape") {
            if (variableInputIdx(node) != 0) { error(node, "unsupported variable shape"); }
            currentShape = reshapedShape(node, currentShape, getConstant(node, 1));
            return;
        }
        if (op == "Flatten") {
            currentShape = flattenedShape(node, currentShape);
            return;
        }
        if (op == "Squeeze") {
            currentShape = squeezedShape(node, currentShape);
            return;
        }
        if (op == "Unsqueeze") {
            currentShape = unsqueezedShape(node, currentShape);
            return;
        }

        if (hasTrailingSigmoid) { error(node, "Sigmoid is supported only at the end of the network"); }

        if (op == "Relu") {
            layers.push_back(std::make_unique<ReLULayer>(sizeOf(currentShape)));
        } else if (op == "Sigmoid") {
            // Monotone: it does not change the classification, which is then by the sign of the output
            hasTrailingSigmoid = true;
        } else if (op == "Gemm") {
            gemm(node);
        } else if (op == "MatMul") {
            matMul(node);
        } else if (op == "Conv") {
            conv(node);
        } else if (op == "AveragePool") {
            averagePool(node);
        } else if (op == "MaxPool") {
            maxPool(node);
        } else if (op == "BatchNormalization") {
            batchNormalization(node);
        } else if (op == "Add" or op == "Sub" or op == "Mul" or op == "Div") {
            elementwise(node);
        } else if (op == "Transpose") {
            auto [shape, inputIndices] = transposed(node, currentShape);
            bool const isIdentity =
                std::ranges::equal(inputIndices, std::views::iota(std::size_t{0}, inputIndices.size()));
            if (not isIdentity) {
                std::vector<Row> rows;
                rows.reserve(inputIndices.size());
                for (std::size_t idx : inputIndices) {
                    rows.push_back({.indices = {idx}, .weights = {1}, .bias = 0});
                }
                addAffineLayer(std::move(rows), shape);
            }
            currentShape = std::move(shape);
        } else {
            error(node, "unsupported operator");
        }
    }

    void Parser::addAffineLayer(std::vector<Row> rows, Shape outputShape) {
        assert(rows.size() == sizeOf(outputShape));
        layers.push_back(std::make_unique<AffineLayer>(sizeOf(currentShape), std::move(rows)));
        currentShape = std::move(outputShape);
    }

    void Parser::gemm(onnx::NodeProto const & node) {
        if (variableInputIdx(node) != 0) { error(node, "supported only with a variable first operand"); }
        bool const transA = getInt(node, "transA", 0) != 0;
        bool const transB = getInt(node, "transB", 0) != 0;
        Float const alpha = getFloat(node, "alpha", 1);
        Float const beta = getFloat(node, "beta", 1);

        if (currentShape.size() != 2) { error(node, "the first operand is not a matrix"); }
        std::size_t const m = transA ? currentShape[1] : currentShape[0];
        std::size_t const k = transA ? currentShape[0] : currentShape[1];
        if (m != 1) { error(node, "supported only for one sample at a time"); }

        Constant const & b = getConstant(node, 1);
        if (b.shape.size() != 2) { error(node, "the second operand is not a matrix"); }
        std::size_t const n = transB ? b.shape[0] : b.shape[1];
        if ((transB ? b.shape[1] : b.shape[0]) != k) {
            error(node, "the operands " + toString(currentShape) + " and " + toString(b.shape) + " do not match");
        }

        std::vector<Float> bias(n, 0);
        if (hasInput(node, 2)) {
            Constant const & c = getConstant(node, 2);
            if (c.values.size() != 1 and c.values.size() != n) { error(node, "cannot broadcast " + toString(c.shape)); }
            for (std::size_t j = 0; j < n; ++j) {
                bias[j] = beta * c.values[c.values.size() == 1 ? 0 : j];
            }
        }

        std::vector<Row> rows(n);
        for (std::size_t j = 0; j < n; ++j) {
            auto & row = rows[j];
            row.weights.reserve(k);
            for (std::size_t i = 0; i < k; ++i) {
                row.weights.push_back(toNetworkFloat(alpha * b.values[transB ? j * k + i : i * n + j]));
            }
            row.bias = toNetworkFloat(bias[j]);
        }
        addAffineLayer(std::move(rows), {1, n});
    }

    void Parser::matMul(onnx::NodeProto const & node) {
        if (variableInputIdx(node) != 0) { error(node, "supported only with a variable first operand"); }
        Constant const & b = getConstant(node, 1);
        if (b.shape.size() != 2) { error(node, "supported only with a matrix as the second operand"); }
        if (currentShape.empty() or currentShape.back() != b.shape[0]) {
            error(node, "the operands " + toString(currentShape) + " and " + toString(b.shape) + " do not match");
        }
        std::size_t const k = b.shape[0];
        std::size_t const n = b.shape[1];
        // The product is applied to each of the vectors in the last dimension
        std::size_t const nVectors = sizeOf(currentShape) / k;

        std::vector<Row> rows(nVectors * n);
        for (std::size_t v = 0; v < nVectors; ++v) {
            for (std::size_t j = 0; j < n; ++j) {
                auto & row = rows[v * n + j];
                row.weights.reserve(k);
                if (nVectors > 1) { row.indices.reserve(k); }
                for (std::size_t i = 0; i < k; ++i) {
                    if (nVectors > 1) { row.indices.push_back(v * k + i); }
                    row.weights.push_back(toNetworkFloat(b.values[i * n + j]));
                }
                row.bias = 0;
            }
        }
        Shape shape = currentShape;
        shape.back() = n;
        addAffineLayer(std::move(rows), std::move(shape));
    }

    void Parser::conv(onnx::NodeProto const & node) {
        if (variableInputIdx(node) != 0) { error(node, "supported only with a variable input"); }
        Shape const & shape = currentShape;
        if (shape.size() != 4 or shape[0] != 1) { error(node, "supported only for inputs of shape [1,C,H,W]"); }
        Constant const & weights = getConstant(node, 1);
        if (weights.shape.size() != 4) { error(node, "supported only with weights of shape [M,C,kH,kW]"); }

        std::size_t const channels = shape[1];
        std::size_t const height = shape[2];
        std::size_t const width = shape[3];
        std::size_t const nFilters = weights.shape[0];
        std::size_t const groupChannels = weights.shape[1];
        std::size_t const kernelHeight = weights.shape[2];
        std::size_t const kernelWidth = weights.shape[3];

        std::int64_t const group = getInt(node, "group", 1);
        if (group <= 0 or channels % group != 0 or nFilters % group != 0 or channels / group != groupChannels) {
            error(node, "the groups do not match the channels");
        }
        std::size_t const groupFilters = nFilters / group;

        auto const kernel = getSizes(node, "kernel_shape", {kernelHeight, kernelWidth});
        if (kernel != std::vector<std::size_t>{kernelHeight, kernelWidth}) {
            error(node, "the kernel shape does not match the weights");
        }
        auto const strides = getSizes(node, "strides", {1, 1});
        auto const dilations = getSizes(node, "dilations", {1, 1});
        std::string const autoPad = getString(node, "auto_pad", "NOTSET");
        if (autoPad != "NOTSET" and autoPad != "VALID") { error(node, "unsupported auto_pad " + autoPad); }
        auto const pads =
            autoPad == "VALID" ? std::vector<std::size_t>{0, 0, 0, 0} : getSizes(node, "pads", {0, 0, 0, 0});
        if (strides.size() != 2 or dilations.size() != 2 or pads.size() != 4) {
            error(node, "unexpected sizes of the attributes");
        }
        if (std::ranges::find(strides, 0) != strides.end() or std::ranges::find(dilations, 0) != dilations.end()) {
            error(node, "zero stride or dilation");
        }

        Vector<spexplain::Float> bias(nFilters, 0);
        if (hasInput(node, 2)) {
            Constant const & b = getConstant(node, 2);
            if (b.values.size() != nFilters) { error(node, "the bias does not match the filters"); }
            bias = b.values;
        }

        // pads: [height begin, width begin, height end, width end]
        std::size_t const dilatedKernelHeight = (kernelHeight - 1) * dilations[0] + 1;
        std::size_t const dilatedKernelWidth = (kernelWidth - 1) * dilations[1] + 1;
        std::size_t const paddedHeight = height + pads[0] + pads[2];
        std::size_t const paddedWidth = width + pads[1] + pads[3];
        if (paddedHeight < dilatedKernelHeight or paddedWidth < dilatedKernelWidth) {
            error(node, "the kernel is larger than the input");
        }
        std::size_t const outHeight = (paddedHeight - dilatedKernelHeight) / strides[0] + 1;
        std::size_t const outWidth = (paddedWidth - dilatedKernelWidth) / strides[1] + 1;

        std::vector<Row> rows;
        rows.reserve(nFilters * outHeight * outWidth);
        for (std::size_t f = 0; f < nFilters; ++f) {
            std::size_t const firstChannel = f / groupFilters * groupChannels;
            for (std::size_t oh = 0; oh < outHeight; ++oh) {
                for (std::size_t ow = 0; ow < outWidth; ++ow) {
                    Row row{.indices = {}, .weights = {}, .bias = toNetworkFloat(bias[f])};
                    for (std::size_t gc = 0; gc < groupChannels; ++gc) {
                        for (std::size_t kh = 0; kh < kernelHeight; ++kh) {
                            for (std::size_t kw = 0; kw < kernelWidth; ++kw) {
                                std::size_t const paddedH = oh * strides[0] + kh * dilations[0];
                                std::size_t const paddedW = ow * strides[1] + kw * dilations[1];
                                if (paddedH < pads[0] or paddedW < pads[1]) { continue; }
                                std::size_t const h = paddedH - pads[0];
                                std::size_t const w = paddedW - pads[1];
                                if (h >= height or w >= width) { continue; }
                                row.indices.push_back(((firstChannel + gc) * height + h) * width + w);
                                row.weights.push_back(toNetworkFloat(
                                    weights.values[((f * groupChannels + gc) * kernelHeight + kh) * kernelWidth + kw]));
                            }
                        }
                    }
                    rows.push_back(std::move(row));
                }
            }
        }
        addAffineLayer(std::move(rows), {1, nFilters, outHeight, outWidth});
    }

    void Parser::averagePool(onnx::NodeProto const & node) {
        bool const countIncludePad = getInt(node, "count_include_pad", 0) != 0;
        auto const kernel = getSizes(node, "kernel_shape", {});
        auto [windows, shape] = poolWindows(node);

        std::vector<Row> rows;
        rows.reserve(windows.size());
        for (auto & window : windows) {
            // Without ceil_mode, the windows lie within the padded input: including the padding, the divisor is the
            // kernel size
            std::size_t const divisor = countIncludePad ? kernel[0] * kernel[1] : window.size();
            Vector<Network::Float> weights(window.size(), toNetworkFloat(Float{1} / divisor));
            rows.push_back({.indices = std::move(window), .weights = std::move(weights), .bias = 0});
        }
        addAffineLayer(std::move(rows), std::move(shape));
    }

    void Parser::maxPool(onnx::NodeProto const & node) {
        if (node.output_size() > 1 and not node.output(1).empty()) { error(node, "unsupported output of indices"); }
        auto [windows, shape] = poolWindows(node);
        layers.push_back(std::make_unique<MaxPoolLayer>(sizeOf(currentShape), std::move(windows)));
        currentShape = std::move(shape);
    }

    void Parser::batchNormalization(onnx::NodeProto const & node) {
        if (variableInputIdx(node) != 0) { error(node, "supported only with a variable input"); }
        if (getInt(node, "training_mode", 0) != 0) { error(node, "unsupported training mode"); }
        for (int i = 1; i < node.output_size(); ++i) {
            if (not node.output(i).empty()) { error(node, "unsupported running statistics outputs"); }
        }
        Shape const & shape = currentShape;
        if (shape.size() < 2) { error(node, "the input has no channels"); }
        std::size_t const channels = shape[1];
        Float const epsilon = getFloat(node, "epsilon", 1e-5);
        Constant const & scale = getConstant(node, 1);
        Constant const & bias = getConstant(node, 2);
        Constant const & mean = getConstant(node, 3);
        Constant const & var = getConstant(node, 4);
        for (Constant const * param : {&scale, &bias, &mean, &var}) {
            if (param->values.size() != channels) { error(node, "the parameters do not match the channels"); }
        }

        std::size_t const channelSize = sizeOf(Shape(shape.begin() + 2, shape.end()));
        std::vector<Row> rows;
        rows.reserve(sizeOf(shape));
        for (std::size_t idx = 0; idx < sizeOf(shape); ++idx) {
            std::size_t const c = idx / channelSize % channels;
            Float const weight = scale.values[c] / std::sqrt(var.values[c] + epsilon);
            rows.push_back({.indices = {idx},
                            .weights = {toNetworkFloat(weight)},
                            .bias = toNetworkFloat(bias.values[c] - mean.values[c] * weight)});
        }
        addAffineLayer(std::move(rows), shape);
    }

    void Parser::elementwise(onnx::NodeProto const & node) {
        std::string const & op = node.op_type();
        int const varIdx = variableInputIdx(node);
        Constant const & constant = getConstant(node, 1 - varIdx);
        auto const constIndices = broadcastIndices(node, constant.shape);

        std::vector<Row> rows;
        rows.reserve(constIndices.size());
        for (std::size_t idx = 0; idx < constIndices.size(); ++idx) {
            Float const c = constant.values[constIndices[idx]];
            Float weight = 1;
            Float bias = 0;
            if (op == "Add") {
                bias = c;
            } else if (op == "Sub") {
                // x - c or c - x
                weight = varIdx == 0 ? 1 : -1;
                bias = varIdx == 0 ? -c : c;
            } else if (op == "Mul") {
                weight = c;
            } else {
                assert(op == "Div");
                if (varIdx != 0) { error(node, "division by a variable is not linear"); }
                if (c == 0) { error(node, "division by zero"); }
                weight = 1 / c;
            }
            rows.push_back({.indices = {idx}, .weights = {toNetworkFloat(weight)}, .bias = toNetworkFloat(bias)});
        }
        addAffineLayer(std::move(rows), currentShape);
    }
} // namespace

std::unique_ptr<Network> OnnxParser::parse(std::string_view filename) {
    return Parser{filename}.parse();
}
} // namespace spexplain
