#ifndef SPEXPLAIN_LAYER_H
#define SPEXPLAIN_LAYER_H

#include <spexplain/common/Core.h>

#include <cassert>
#include <concepts>
#include <limits>
#include <memory>
#include <type_traits>
#include <utility>
#include <vector>

#ifndef SPEXPLAIN_NETWORK_FLOAT
#error "SPEXPLAIN_NETWORK_FLOAT is not defined"
#endif

namespace spexplain {
class AffineLayer;
class ReLULayer;
class MaxPoolLayer;

// Dispatches on the class of a layer: every visitor handles every layer class
class LayerVisitor {
public:
    virtual ~LayerVisitor() = default;

    virtual void visit(AffineLayer const &) = 0;
    virtual void visit(ReLULayer const &) = 0;
    virtual void visit(MaxPoolLayer const &) = 0;
};

// A visitor from a function object callable with every layer class, e.g. Overloaded lambdas
template<typename F>
class LayerVisitorF : public LayerVisitor {
public:
    explicit LayerVisitorF(F f_) : f{std::move(f_)} {}

    void visit(AffineLayer const & layer) override { f(layer); }
    void visit(ReLULayer const & layer) override { f(layer); }
    void visit(MaxPoolLayer const & layer) override { f(layer); }

private:
    F f;
};

// A layer of a feedforward network: it maps the values of the previous layer (flattened) to its own values
class Layer {
public:
    // The floating-point type of the network as executed (set by CMake): of the parameters of the layers and of their
    // values (cf. Network::Float). Overrides spexplain::Float within Layer
    using Float = SPEXPLAIN_NETWORK_FLOAT;
    static_assert(std::numeric_limits<Float>::radix == std::numeric_limits<spexplain::Float>::radix);
    static_assert(std::numeric_limits<Float>::digits <= std::numeric_limits<spexplain::Float>::digits);
    static_assert(std::numeric_limits<Float>::max_exponent <= std::numeric_limits<spexplain::Float>::max_exponent);
    static_assert(std::numeric_limits<Float>::min_exponent >= std::numeric_limits<spexplain::Float>::min_exponent);

    virtual ~Layer() = default;

    std::size_t inputSize() const { return inputSize_; }
    std::size_t outputSize() const { return outputSize_; }

    virtual Vector<Float> evaluate(Vector<Float> const & input) const = 0;

    virtual void accept(LayerVisitor &) const = 0;
    template<typename F>
        requires(not std::derived_from<std::remove_cvref_t<F>, LayerVisitor>)
    void accept(F && f) const {
        LayerVisitorF<std::remove_cvref_t<F>> visitor{std::forward<F>(f)};
        accept(static_cast<LayerVisitor &>(visitor));
    }

protected:
    Layer(std::size_t inputSize, std::size_t outputSize) : inputSize_{inputSize}, outputSize_{outputSize} {}

private:
    std::size_t inputSize_;
    std::size_t outputSize_;
};

// Each output node is a linear combination of (some of) the input nodes plus a bias
class AffineLayer : public Layer {
public:
    struct Row {
        // The indices of the input nodes; if empty (and there are weights), the row is dense (all the input nodes in
        // their order)
        std::vector<std::size_t> indices{};
        Vector<Float> weights;
        Float bias;

        bool isDense() const { return indices.empty() and not weights.empty(); }
        std::size_t size() const { return weights.size(); }
        std::size_t inputIndex(std::size_t i) const {
            assert(i < size());
            return isDense() ? i : indices[i];
        }
    };

    AffineLayer(std::size_t inputSize, std::vector<Row>);

    Row const & getRow(std::size_t node) const {
        assert(node < rows.size());
        return rows[node];
    }

    // All the rows are dense
    bool isDense() const;

    Vector<Float> evaluate(Vector<Float> const & input) const override;

    void accept(LayerVisitor & visitor) const override { visitor.visit(*this); }

private:
    std::vector<Row> rows;
};

class ReLULayer : public Layer {
public:
    explicit ReLULayer(std::size_t size) : Layer{size, size} {}

    Vector<Float> evaluate(Vector<Float> const & input) const override;

    void accept(LayerVisitor & visitor) const override { visitor.visit(*this); }
};

// Each output node is the maximum of a window of the input nodes
class MaxPoolLayer : public Layer {
public:
    // The indices of the input nodes
    using Window = std::vector<std::size_t>;

    MaxPoolLayer(std::size_t inputSize, std::vector<Window>);

    Window const & getWindow(std::size_t node) const {
        assert(node < windows.size());
        return windows[node];
    }

    Vector<Float> evaluate(Vector<Float> const & input) const override;

    void accept(LayerVisitor & visitor) const override { visitor.visit(*this); }

private:
    std::vector<Window> windows;
};
} // namespace spexplain

#endif // SPEXPLAIN_LAYER_H
