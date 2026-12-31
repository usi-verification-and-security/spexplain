# Estimates the peak memory of the jobs of runme.sh, from the architecture of their networks, for the packing of
# runme_distributed.sh; also of the jobs of the other tools (run-verix-plus, run-cora), see TOOL_ESTIMATES.
# USAGE: memory_estimates.py < <jobs> > <estimates>
#   <jobs>       lines <job id> <timeout per sample in seconds> <model file> (tab-separated), the job id being
#                <name>/<model id>/<variant>/<experiment> (see runme.sh)
#   <estimates>  lines <job id> <estimated peak memory in GB> (tab-separated), in the order of the jobs; none for
#                the jobs of a tool without an estimate (see TOOL_ESTIMATES)
# The models are .nnet or .onnx files. The architecture of an .onnx one is read from manifest.csv next to it (the
# row of the file in column onnx: num_classes, relu_neurons, and relu_layers and coefficients, which this script
# adds); without them, from the file, which needs the onnx package.
# USAGE: memory_estimates.py --update-manifest <manifest>...
#   adds (or updates) the columns relu_layers and coefficients of the manifests, from their .onnx files (needs the
#   onnx package)
#
# The peak memory of a job is the sum of
# - loading the network: proportional to the coefficients of its encoding (outputs x fan-in of each layer, with the
#   convolutions unrolled),
# - the growth while solving a sample: proportional to the coefficients and to the time, at most the timeout,
# - the explanation of a sample, which takes a jump of memory once it is built, proportional to the ReLUs x the
#   classes, scaled by the variant: none for naive (it hardly completes on the larger networks), the full jump for
#   fix-all, and with the depth for guide-all (its explanations grow with it) and hybrid; itp aweaker takes more
#   in guide-all and hybrid.
# The memory of the jump stays until the job ends (the later samples mostly reuse it), so a job holds the largest
# of its samples. The constants are fitted to single samples of the CNN and FC models of cifar, gtsrb and mnist, and
# pessimistic: against the CSCS long run with the former packing (one batch per node of 236 GiB), they put the batch
# that ran out of memory at 419 GB and the ones that passed at most at 263 GB (see also run1.sh, which records the
# peak memory of each job in its time.txt).
import csv
import os
import sys
import tempfile

# GB
BASE = 0.1
# GB per million coefficients
LOAD_PER_COEFFICIENT = 2.0
# GB per second and million coefficients
GROWTH_PER_COEFFICIENT = 2.5e-3/0.7
# GB per ReLU x class
JUMP_PER_RELU_CLASS = 2.6e-5
# Scales of the jump: of fix-all (and the other variants), of hybrid at least, and of guide-all and hybrid per layer
# of ReLUs
JUMP_SCALE = 1.2
JUMP_SCALE_PER_LAYER = 0.3
# Of itp aweaker in guide-all and hybrid
AWEAKER_SCALE = 1.15


class Architecture:
    def __init__(self, relus, layers, classes, coefficients, cnn=False):
        self.relus = relus
        self.layers = layers
        self.classes = classes
        self.coefficients = coefficients
        # Of a CNN model (an .onnx one), not of a fully connected one (.nnet)
        self.cnn = cnn


def nnet_architecture(path):
    with open(path) as f:
        lines = [line for line in f if not line.startswith('//')]
    # The second line: the sizes of the layers, from the inputs to the outputs
    sizes = [int(x) for x in lines[1].split(',') if x.strip()]
    hidden = sizes[1:-1]
    return Architecture(sum(hidden), len(hidden), sizes[-1], sum(a*b for a, b in zip(sizes, sizes[1:])))


def onnx_architecture(path):
    import onnx
    from onnx import numpy_helper, shape_inference

    graph = shape_inference.infer_shapes(onnx.load(path)).graph
    shapes = {v.name: [d.dim_value for d in v.type.tensor_type.shape.dim]
              for v in list(graph.value_info) + list(graph.input) + list(graph.output)}
    initializers = {i.name: i for i in graph.initializer}

    def size(name):
        n = 1
        for d in shapes[name][1:]:
            n *= d
        return n

    relus = layers = coefficients = 0
    for node in graph.node:
        if node.op_type == 'Relu':
            relus += size(node.output[0])
            layers += 1
        elif node.op_type == 'Conv':
            w = numpy_helper.to_array(initializers[node.input[1]])
            coefficients += size(node.output[0]) * w.shape[1] * w.shape[2] * w.shape[3]
        elif node.op_type == 'Gemm':
            coefficients += numpy_helper.to_array(initializers[node.input[1]]).size
        elif node.op_type in ('AveragePool', 'MaxPool'):
            kernel = next(a.ints for a in node.attribute if a.name == 'kernel_shape')
            coefficients += size(node.output[0]) * kernel[0] * kernel[1]
    return Architecture(relus, layers, size(graph.output[0].name), coefficients, cnn=True)


MANIFEST_COLUMNS = ('relu_layers', 'coefficients')


def read_manifest(path):
    with open(path, newline='') as f:
        reader = csv.DictReader(f)
        return reader.fieldnames, list(reader)


def manifest_architecture(path):
    manifest = os.path.join(os.path.dirname(path), 'manifest.csv')
    if not os.path.exists(manifest):
        return None
    _, rows = read_manifest(manifest)
    row = next((r for r in rows if r.get('onnx') == os.path.basename(path)), None)
    if row is None or any(not row.get(c) for c in MANIFEST_COLUMNS):
        return None
    return Architecture(int(row['relu_neurons']), int(row['relu_layers']), int(row['num_classes']),
                        int(row['coefficients']), cnn=True)


def architecture(path):
    if os.path.splitext(path)[1] == '.onnx':
        return manifest_architecture(path) or onnx_architecture(path)
    return nnet_architecture(path)


def update_manifest(path):
    fields, rows = read_manifest(path)
    fields += [c for c in MANIFEST_COLUMNS if c not in fields]
    for row in rows:
        arch = onnx_architecture(os.path.join(os.path.dirname(path), row['onnx']))
        if arch.relus != int(row['relu_neurons']) or arch.classes != int(row['num_classes']):
            sys.exit(f'{path}: {row["onnx"]}: the ReLUs or classes of the file differ from the manifest')
        row['relu_layers'], row['coefficients'] = arch.layers, arch.coefficients
    # Via a new file that then replaces it (see new_file of plotting_utils.py), with the line ends of the manifests
    fd, tmp = tempfile.mkstemp(prefix=os.path.basename(path) + '.', dir=os.path.dirname(os.path.abspath(path)))
    with os.fdopen(fd, 'w', newline='') as f:
        writer = csv.DictWriter(f, fields, lineterminator='\r\n')
        writer.writeheader()
        writer.writerows(rows)
    umask = os.umask(0)
    os.umask(umask)
    os.chmod(tmp, 0o666 & ~umask)
    os.replace(tmp, path)


def jump_scale(variant, experiment, layers):
    if variant == 'naive':
        return 0
    if variant == 'guide-all':
        scale = JUMP_SCALE_PER_LAYER * layers
    elif variant == 'hybrid':
        scale = max(JUMP_SCALE, JUMP_SCALE_PER_LAYER * layers)
    else:
        return JUMP_SCALE
    if 'itp_aweaker_' in experiment:
        scale *= AWEAKER_SCALE
    return scale


# VeriX-plus, fitted to single samples, with a margin. Of the fully connected networks, mostly the dense matrices of
# Marabou, the same in each query, so not growing with the time: a base and a term quadratic in the ReLUs (heart_attack
# 200x8 1.2 GB, mnist 50x1 0.35 GB, mnist and gtsrb 200x30 13.1 GB, within 7%). Of the CNNs, first the bounds of the
# traversal order, by alpha-CROWN on a batch of the sample with each pixel perturbed, a scale of the estimate of
# fix-all: at most 5.5 times it with one convolution (2 layers of ReLUs; up to 13.1 GB, gtsrb AB1); the deeper ones
# exceed 40 GB within a minute or reach 15-32 GB at the timeout of 10 min, without the order (VERIX_DEEP_CNN_ESTIMATE,
# more than the memory limit).
VERIX_FC_BASE = 0.35
# GB per (thousand ReLUs) squared
VERIX_FC_PER_RELU2 = 0.33
VERIX_FC_MARGIN = 1.25
VERIX_CNN_SCALE = 6.0
VERIX_DEEP_CNN_ESTIMATE = 64.0


def verix_estimate(arch, timeout):
    if not arch.cnn:
        return VERIX_FC_MARGIN * (VERIX_FC_BASE + VERIX_FC_PER_RELU2 * (arch.relus / 1000)**2)
    if arch.layers <= 2:
        return VERIX_CNN_SCALE * estimate(arch, 'fix-all', '', timeout)
    return VERIX_DEEP_CNN_ESTIMATE


# CORA: mostly its MATLAB Runtime (about 0.95 GB); at most 1.66 GB on single samples of the largest networks of each
# benchmark (gtsrb S6), independent of the timeout and epsilon; with a margin
CORA_ESTIMATE = 2.0


# The other tools (the variant of their jobs, see SOTA_TOOLS of runme.sh): the peak memory of a job, from the
# architecture of its network and the timeout per sample, at most their memory limit (MEMOUT_PER, see
# lib/memout.sh) with MEMOUT_MARGIN for the second in which the limit is checked; the jobs of a tool without an
# estimate get none (they count as 0 in a batch, and a batch of only such jobs is packed by time only)
TOOL_ESTIMATES = {
    'verix': verix_estimate,
    'cora': lambda arch, timeout: CORA_ESTIMATE,
}
TOOLS = ('verix', 'cora')
MEMOUT_MARGIN = 1.1


def memout_gb():
    """MEMOUT_PER (e.g. 40G or 512M, see lib/modes.sh) in GB, or None if empty."""
    limit = os.environ.get('MEMOUT_PER', '')
    if not limit:
        return None
    units = {'G': 1, 'M': 1/1024, 'K': 1/1024**2}
    if limit[-1] in units:
        return float(limit[:-1]) * units[limit[-1]]
    return float(limit) / 1024**2


def estimate(arch, variant, experiment, timeout):
    if variant in TOOLS:
        if variant not in TOOL_ESTIMATES:
            return None
        gb = TOOL_ESTIMATES[variant](arch, timeout)
        limit = memout_gb()
        return gb if limit is None else min(gb, MEMOUT_MARGIN * limit)
    coefficients = arch.coefficients / 1e6
    return (BASE + LOAD_PER_COEFFICIENT * coefficients + GROWTH_PER_COEFFICIENT * coefficients * timeout
            + jump_scale(variant, experiment, arch.layers) * JUMP_PER_RELU_CLASS * arch.relus * arch.classes)


if sys.argv[1:2] == ['--update-manifest']:
    for manifest in sys.argv[2:]:
        update_manifest(manifest)
    sys.exit(0)

architectures = {}
for line in sys.stdin:
    if not line.strip():
        continue
    job_id, timeout, model = line.rstrip('\n').split('\t')
    _, _, variant, experiment = job_id.split('/')
    if model not in architectures:
        architectures[model] = architecture(model)
    gb = estimate(architectures[model], variant, experiment, float(timeout))
    if gb is not None:
        print(f'{job_id}\t{gb:.2f}')
