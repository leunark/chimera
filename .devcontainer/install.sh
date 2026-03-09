#!/bin/bash

if [[ "$1" != "openblas" && "$1" != "blis" ]]; then
  echo "Error: First argument must be 'openblas' or 'blis'"
  exit 1
fi

python3 -m venv venv

ROOT_DIR=$(pwd)

export VIRTUAL_ENV="${ROOT_DIR}/venv"
export PATH="$VIRTUAL_ENV/bin:$PATH"
export PYTHONPATH="$VIRTUAL_ENV/lib/python3.12/site-packages:$PYTHONPATH"

echo "*****************************"
echo "Install dependencies with pip"
echo "*****************************"
pip3 install numpy pyyaml typing_extensions ninja pillow tqdm matplotlib setuptools wheel

echo "************************"
echo "Download pytorch sources"
echo "************************"
cd ${ROOT_DIR}
git clone https://github.com/pytorch/pytorch
cd ${ROOT_DIR}/pytorch
git checkout v2.5.1
git submodule update --init --recursive

echo "********************"
echo "Download torchvision"
echo "********************"
cd ${ROOT_DIR}
git clone https://github.com/pytorch/vision
cd ${ROOT_DIR}/vision
git checkout v0.20.1
git submodule update --init --recursive

JOBS="${MAX_JOBS:-256}"

if [[ "$1" == "openblas" ]]; then
    cd ${ROOT_DIR}
    git clone https://github.com/OpenMathLib/OpenBLAS
    cd ${ROOT_DIR}/OpenBLAS
    git checkout 700ea74a378cb5bf9073b4447a089a029131fb8b
    make FC=gfortran TARGET=ZEN -j ${JOBS}
    make install

    echo "***********"
    echo "Build torch"
    echo "***********"
    cd ${ROOT_DIR}/pytorch
    BUILD_TEST=0 BLAS=OpenBLAS python3 setup.py develop

    echo "*******************"
    echo "Install torchvision"
    echo "*******************"
    cd ${ROOT_DIR}/vision
    python3 setup.py develop
else
    echo "*********************"
    echo "Download BLIS sources"
    echo "*********************"
    cd ${ROOT_DIR}
    git clone https://github.com/flame/blis.git
    cd ${ROOT_DIR}/blis
    git checkout 1.0

    echo "************"
    echo "Compile BLIS"
    echo "************"
    ./configure auto
    make -j ${JOBS}
    make install

    echo "***********"
    echo "Build torch"
    echo "***********"
    cd ${ROOT_DIR}/pytorch
    BUILD_TEST=0 BLAS=BLIS python3 setup.py develop
fi

cd ${ROOT_DIR}/vision
python3 setup.py develop

#if [[ "$1" == "openblas" ]]; then
#    rm -r ${ROOT_DIR}/OpenBLAS
#else
#    rm -r ${ROOT_DIR}/blis
#fi

