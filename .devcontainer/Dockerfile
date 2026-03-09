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
    sudo \
    && rm -rf /var/lib/apt/lists/*

# Base Python packages mirroring the runtime environment used by solution.py.
RUN python3 -m pip install --no-cache-dir --break-system-packages \
    torch==2.9.0 \
    opencv-python \
    pillow \
    numpy \
    tqdm

ARG MAX_JOBS=8
ENV MAX_JOBS=${MAX_JOBS}

# Match server layout
RUN mkdir -p /app/openblas /app/blis
COPY .devcontainer/install.sh /app/blis/install.sh
COPY .devcontainer/install.sh /app/openblas/install.sh
RUN chmod 0755 /app/blis/install.sh /app/openblas/install.sh
COPY .devcontainer/python-openblas /usr/bin/python-openblas
COPY .devcontainer/python-blis /usr/bin/python-blis

# Build the backend stacks using the provided scripts (takes a long time).
RUN cd /app/blis && MAX_JOBS=${MAX_JOBS} bash install.sh blis
RUN cd /app/openblas && MAX_JOBS=${MAX_JOBS} bash install.sh openblas
RUN ldconfig

# Set permissions
RUN chmod 0755 /usr/bin/python-blis /usr/bin/python-openblas

# ---- Non-root devcontainer user ----
# VS Code will optionally remap this user's UID/GID to match the host (updateRemoteUserUID)
RUN useradd -m -s /bin/bash vscode \
 && echo "vscode ALL=(ALL) NOPASSWD:ALL" > /etc/sudoers.d/vscode \
 && chmod 0440 /etc/sudoers.d/vscode

# Make sure typical devcontainer workspace path exists
RUN mkdir -p /workspaces \
 && chown -R vscode:vscode /workspaces

CMD ["/bin/bash"]
