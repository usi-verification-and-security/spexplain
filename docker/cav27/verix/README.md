# VeriX-plus for the SpExplAIn experiments

`runme.sh run-verix-plus` (`data/scripts/cav27`) runs VeriX-plus (https://github.com/minwu-cs/VeriX-plus)
by `verix/verix1.sh` and `verix/verix1.py`: binary search and confidence ranking, in the order of the bounds
(`VERIX_ORDER`), one explanation per job.

The image holds VeriX-plus (with `verix-tabular.patch` for the single-output tabular networks), its Marabou built
without Gurobi, and its Python 3.8 with auto_LiRPA (the bounds of the CNNs); the SpExplAIn checkout is mounted.
Without Gurobi, Marabou answers each query of VeriX-plus only by its preprocessing (bound tightening): 'sat'
unless the preprocessing refutes the query. The explanations are thus sound but not necessarily minimal.

## Build

```bash
docker/build.sh docker/cav27/verix      # the image spexplain-cav27-verix:latest
```

## Run

In the SpExplAIn checkout, as your user (otherwise the results are owned by root):

```bash
docker run --rm -it --user $(id -u):$(id -g) -e HOME=/tmp -v $PWD:$PWD -w $PWD/data/scripts/cav27 \
    spexplain-cav27-verix env FILTER='^mnist/50x1/' ./runme.sh run-verix-plus smoke
```

The image has VeriX-plus only, not CORA, so it runs `run-verix-plus`, not `run-sota` (all the other tools in one
queue).

## Run on CSCS Eiger

Save the image and import it on Eiger as that of CORA (`docker/cav27/cora/README.md`, with `verix` for `cora`):

```bash
docker/save.sh docker/cav27/verix        # spexplain-cav27-verix_latest.tar
scp spexplain-cav27-verix_latest.tar eiger:/ritom/scratch/cscs/<user>/
# on Eiger, on a compute node
srun -A u17 -p debug --pty bash
cd $SCRATCH
podman load -i spexplain-cav27-verix_latest.tar
mkdir -p ~/docker
enroot import -x mount -o ~/docker/spexplain-cav27-verix_latest.sqsh podman://spexplain-cav27-verix:latest
```

Then copy `cav27-verix.toml` to `~/.edf/`, and run in `data/scripts/cav27` of the SpExplAIn checkout
(under `$HOME` or `$SCRATCH`):

```bash
DEBUG=1 ENV=cav27-verix CPU_PERCENTAGE=50 WRAPPER=~/slurm/sbatch.sh FILTER='^mnist/(50x1|NS1)/' ./runme.sh run-verix-plus smoke
ENV=cav27-verix WRAPPER=~/slurm/sbatch.sh ./runme_distributed.sh run-verix-plus full -n
ENV=cav27-verix WRAPPER=~/slurm/sbatch.sh ./runme_distributed.sh run-verix-plus full
ENV=cav27-verix WRAPPER=~/slurm/sbatch.sh ./runme_distributed.sh run-verix-plus full --resume
```

Each job runs on one thread (see `verix/verix1.sh`); `WRAPPER` and the batches are as for CORA.
