
# Experiments with convolutional networks

Networks in the ONNX format are run by the common scripts of the parent directory (`../run1.sh`, `../run-experiments.sh`), with the same engine, variants and output layout as the `.nnet` ones.
A model may live in a subdirectory of its type: for example, `models/mnist/cnn/S1.onnx` pairs with `datasets/mnist/mnist_s100_scaled.csv` and writes to `explanations/mnist/cnn/S1/s100_scaled/<variant>`.

ONNX files carry no input domain, so it is `[0,1]` for every feature unless `DOMAIN_MIN`/`DOMAIN_MAX` are given (one number for every feature, or a comma-separated value per feature; passed as `--domain-min`/`--domain-max`).
A sample outside the domain is an error.

In directory `data/`:
```
M=(models/mnist/cnn/{S1,NS1}.onnx)
VARIANTS_SPEC=neuron_activations ./scripts/run-experiments.sh ${M[@]/%/ datasets/mnist/mnist_s100_scaled.csv} plain_itp 10
```

## TACAS'27

The TACAS'27 CNN runs have wrapper scripts, `tacas27/{MN,GTS,CIF,IMN}.sh`, which work like the FC ones in `../tacas27/`.
See `tacas27/common` for the model and variant selection.
Unlike `../run1.sh`, they take the first `MAX_SAMPLES` samples unless `SHUFFLE_SAMPLES=1`.

`tacas27/commands_list` and `tacas27/first_batch_commands` record the runs with the former engine for ONNX networks; they use its variant collections (e.g. `prefer_only`, now `guide_only` in `../spec/variants`) and the former model ids.
