#ifndef SPEXPLAIN_ONNXPARSER_H
#define SPEXPLAIN_ONNXPARSER_H

#include "Network.h"

#include <memory>
#include <string_view>

namespace spexplain {
// Loads a network from an ONNX file into a chain of layers.
// The graph must be a chain from its single input to its single output: every operator except the constant ones takes
// the output of the previous one (and constants), and every intermediate result is used only by the next operator.
// Linear operators (Gemm, MatMul, Conv, AveragePool, BatchNormalization, Add, Sub, Mul, Div, Transpose) become affine
// layers, Relu ReLU layers and MaxPool max-pool layers; the operators that only change the shape (Reshape, Flatten,
// Squeeze, Unsqueeze, Identity, Dropout) are skipped, since the values are kept flattened (row-major). A trailing
// Sigmoid is dropped: it is monotone, so it does not change the classification. Any other operator is an error.
class OnnxParser {
public:
    static std::unique_ptr<Network> parse(std::string_view filename);
};
} // namespace spexplain

#endif // SPEXPLAIN_ONNXPARSER_H
