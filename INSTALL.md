# Installation instructions

## Users of STIR

The easiest option is to use Conda, as STIR is on conda-forge, see
[our wiki page](https://github.com/UCL/STIR/wiki/Installing-STIR-with-conda).

You could also use the [SyneRBI VM](https://github.com/UCL/STIR/wiki/Getting-STIR-on-a-Virtual-Machine),
or its [docker image](https://github.com/SyneRBI/SIRF-SuperBuild/tree/master/docker#readme).

## Building STIR using CMake

As a STIR developer, you would need to build STIR yourself.

The main difficulty is to get dependencies installed, although most are optional (except `boost`).
If you are using conda, we provide `build_environment.yml` to
install dependencies for you. Otherwise, for debian-based systems,
you could check https://github.com/UCL/STIR/blob/master/.github/workflows/build-test.yml.

The following is an example when using conda. Adjust for your needs.

```sh
git clone --recurse-submodules https://github.com/UCL/STIR
cd STIR
# potentially edit build_environment.yml if needed
conda env create -f build_environment.yml
conda activate stir
```

If you want to build the STIR CUDA code (NVIDIA GPUs only), use `build_environment_cuda.yml` instead.
It also installs the CUDA compiler, and conda picks the CUDA version that works with your driver.

> [!TIP]
> If you have difficulties with CUDA versions, please consult
> https://docs.conda.io/projects/conda/en/stable/user-guide/tasks/manage-virtual.html#overriding-detected-packages.

Now use CMake to configure, build and install.

```sh
CMAKE_INSTALL_PREFIX=~/install
CONFIG=Release
mkdir -p build
cd build
cmake -G Ninja -S .. -B . -DCMAKE_INSTALL_PREFIX:PATH=${CMAKE_INSTALL_PREFIX} \
    -DBUILD_SWIG_PYTHON:BOOL=ON \
    -DCMAKE_BUILD_TYPE=${CONFIG} \
    -DCMAKE_INSTALL_RPATH_USE_LINK_PATH:BOOL=TRUE \
    -DCMAKE_INSTALL_RPATH:PATH=${CMAKE_INSTALL_PREFIX}/lib
cmake --build . --config ${CONFIG} --target install
```

Then proceed with testing.

```sh
PATH=${CMAKE_INSTALL_PREFIX}/bin:$PATH
ctest --output-on-failure -C ${CONFIG}
cd ../recon_test_pack
./run_tests.sh --nointbp
./run_test_simulate_and_recon.sh
./run_test_listmode_recon.sh
./run_test_simulate_and_recon_with_motion.sh
./run_scatter_tests.sh
./run_test_zoom_image.sh
./run_ML_norm_tests.sh
./run_root_GATE.sh
./run_tests_modelling.sh
cd SPECT
./run_SPECT_tests.sh
cd ../../src
python -m pytest .
```

Please consult the STIR User's Guide (available in the
documentation and on the web-site) and the STIR Wiki for
more information.
