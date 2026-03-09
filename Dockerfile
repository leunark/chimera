FROM ubuntu:24.04

ENV DEBIAN_FRONTEND=noninteractive

# System dependencies needed by install.sh and PyTorch/vision builds
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    python3 python3-venv python3-dev python3-pip \
    git ca-certificates curl pkg-config \
    cmake ninja-build gfortran \
    libssl-dev libffi-dev zlib1g-dev libjpeg-dev libpng-dev \
    libopenmpi-dev openmpi-bin \
    libprotobuf-dev protobuf-compiler \
    libgflags-dev libgoogle-glog-dev \
    && rm -rf /var/lib/apt/lists/*

ARG MAX_JOBS=8
ENV MAX_JOBS=${MAX_JOBS}

WORKDIR /app
COPY . /app

# Ensure custom OpenBLAS install is discoverable during build and runtime
ENV PKG_CONFIG_PATH="/opt/OpenBLAS/lib/pkgconfig:/usr/local/lib/pkgconfig:${PKG_CONFIG_PATH}"
ENV LD_LIBRARY_PATH="/opt/OpenBLAS/lib:/usr/local/lib:${LD_LIBRARY_PATH}"
ENV PYTHONPATH="/app"

# Match server layout:
# - project in /app
# - backend-specific Python envs in /app/openblas and /app/blis
# - backend selectors in /usr/bin (python-openblas / python-blis)
RUN mkdir -p /app/openblas /app/blis

# OpenBLAS-backed stack via provided install script
RUN cd /app/openblas && \
    OPENBLAS_HOME=/opt/OpenBLAS MAX_JOBS=${MAX_JOBS} bash /app/install.sh openblas

# BLIS-backed stack
RUN cd /app/blis && \
    BLIS_HOME=/usr/local MAX_JOBS=${MAX_JOBS} bash /app/install.sh blis

RUN ldconfig

# Backend selectors matching util.predict expectations.
# Keep these in /usr/bin, and keep envs in /app/{openblas,blis} as referenced.
RUN install -m 0755 /app/.devcontainer/python-openblas /usr/bin/python-openblas && \
    install -m 0755 /app/.devcontainer/python-blis /usr/bin/python-blis

CMD ["/bin/bash"]
