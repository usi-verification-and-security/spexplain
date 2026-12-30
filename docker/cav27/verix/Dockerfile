# VeriX-plus with Marabou built without Gurobi, for the SpExplAIn experiments with VeriX-plus
# (runme.sh run-verix-plus); see README.md. Build from the root of SpExplAIn:
#   docker/build.sh docker/cav27/verix    (the image spexplain-cav27-verix:latest)

# uv installs the Python of VeriX-plus (3.8) and its pinned packages
FROM ghcr.io/astral-sh/uv:0.5.31 AS uv

FROM debian:trixie

USER root

# Marabou: cmake, build-essential, git, wget (it downloads Boost, OpenBLAS, protobuf, ONNX and pybind11),
# libgmp-dev (gmpxx.h of its proof module);
# what runme.sh and verix1.sh of SpExplAIn use: bash, GNU parallel, awk, column, timeout
RUN export DEBIAN_FRONTEND=noninteractive \
    && apt-get update \
    && apt-get install --no-install-recommends --yes \
        cmake build-essential git wget ca-certificates libgmp-dev \
        bash coreutils gawk parallel bsdextrautils procps \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/*

COPY --from=uv /uv /usr/local/bin/uv
# The Pythons of uv outside the home of root (venv/bin/python links to it), readable by any user (see the end)
ENV UV_PYTHON_INSTALL_DIR=/opt/uv-python

# VeriX-plus and the Marabou within it, at fixed commits, with the patch for binary classification
# (the single-output tabular networks).
# Each step below leaves its files owned by root and readable (the executables executable) by any user
# (docker run --user): the archives that Marabou downloads keep the owners of their authors, whose IDs
# rootless Podman cannot map; in the same step, so that no layer keeps them
ENV VERIX_DIR=/opt/VeriX-plus
COPY verix-tabular.patch /tmp/verix-tabular.patch
ARG VERIX_GIT_TAG=5efb63607da04155214c8a2e3374b954759de642
ARG VERIX_MARABOU_GIT_TAG=1c2f4788c32e2f4e407c356b763a8025c5578722
RUN git init -q $VERIX_DIR \
    && git -C $VERIX_DIR fetch -q --depth 1 https://github.com/minwu-cs/VeriX-plus.git $VERIX_GIT_TAG \
    && git -C $VERIX_DIR checkout -q FETCH_HEAD \
    && git -C $VERIX_DIR apply /tmp/verix-tabular.patch \
    && git init -q $VERIX_DIR/Marabou \
    && git -C $VERIX_DIR/Marabou fetch -q --depth 1 https://github.com/NeuralNetworkVerification/Marabou.git $VERIX_MARABOU_GIT_TAG \
    && git -C $VERIX_DIR/Marabou checkout -q FETCH_HEAD \
    && chmod -R a+rX $VERIX_DIR

# The Python of VeriX-plus; auto_LiRPA (the bounds of the CNNs, imported by VeriX.py) from Git: its only tag
# (v0.3, 2022) predates torch 2, so its last commit before June 2024 (for the torch 2.2 of VeriX-plus);
# its build by a setuptools that still works with Python 3.8 (the newest one picked otherwise does not)
ARG AUTO_LIRPA_GIT_COMMIT=bfb7997115c5e66327de81b43c42b23c8a0ffb1e
COPY requirements.txt $VERIX_DIR/venv-requirements.txt
RUN git clone -q https://github.com/Verified-Intelligence/auto_LiRPA.git /tmp/auto_LiRPA \
    && git -C /tmp/auto_LiRPA checkout -q $AUTO_LIRPA_GIT_COMMIT \
    && echo 'setuptools<70' >/tmp/build-constraints.txt \
    && uv venv -q --python 3.8 --python-preference only-managed $VERIX_DIR/venv \
    && VIRTUAL_ENV=$VERIX_DIR/venv uv pip install -q --no-cache \
        --extra-index-url https://download.pytorch.org/whl/cpu --index-strategy unsafe-best-match \
        --build-constraint /tmp/build-constraints.txt \
        -r $VERIX_DIR/venv-requirements.txt /tmp/auto_LiRPA \
    && rm -rf /tmp/auto_LiRPA \
    && $VERIX_DIR/venv/bin/python -c "import auto_LiRPA; print('auto_LiRPA', auto_LiRPA.__version__)" \
    && chown -R root:root $VERIX_DIR/venv $UV_PYTHON_INSTALL_DIR \
    && chmod -R a+rX $VERIX_DIR/venv $UV_PYTHON_INSTALL_DIR

# maraboupy (MarabouCore) for the Python of VeriX-plus, without Gurobi: the MILP queries of VeriX-plus are then
# 'sat' unless refuted by the preprocessing of Marabou
RUN cmake -S $VERIX_DIR/Marabou -B $VERIX_DIR/Marabou/build -DCMAKE_BUILD_TYPE=Release \
        -DENABLE_GUROBI=OFF -DBUILD_PYTHON=ON -DPYTHON_EXECUTABLE=$VERIX_DIR/venv/bin/python \
        -DRUN_UNIT_TEST=OFF -DRUN_REGRESS_TEST=OFF -DRUN_SYSTEM_TEST=OFF -DRUN_PYTHON_TEST=OFF \
    && cmake --build $VERIX_DIR/Marabou/build --parallel $(nproc) \
    && ! ldd $VERIX_DIR/Marabou/maraboupy/MarabouCore*.so | grep -q libgurobi \
    && $VERIX_DIR/venv/bin/python -c "import sys; sys.path.insert(0, '$VERIX_DIR/Marabou'); from maraboupy import Marabou" \
    && chown -R root:root $VERIX_DIR/Marabou \
    && chmod -R a+rX $VERIX_DIR/Marabou

# No file of the image owned by IDs beyond those of a user namespace of rootless Podman (65536)
RUN ! find / -xdev \( -uid +65535 -o -gid +65535 \) -print | grep .

ENV VERIX_PYTHON=$VERIX_DIR/venv/bin/python

ENTRYPOINT []
CMD ["/bin/bash"]
