# README ProjDataVisualisation.py

Author: Robert Twyman, 2022

## Brief Description
This python script may be used to visualize STIR projection data (ProjData) in an interactive GUI. This python script can be used to load STIR interfiles and the GUI contains sliders that allows the user to scroll through the following ProjData parameters:
- Segment number
- View number
- Axial position
- Tangential position (_not yet implemented_)

The visualization window will be automatically updated. Additionally, the ProjData may be visualized as Sinogram or Viewgram.


## Requirements
- Python 3
- STIR installed with python support (`${STIR_INSTALL_DIR}/python` in `$PYTHONPATH`)
- Matplotlib 3.5 or later
- PyQt6

## Usage
### Command Line Interface Usage:

After installation of STIR (and setting `PYTHONPATH` appropriately), the following command line should work

```
python -m stir.projdata_visualisation -f ProjData_filename
```
where the optional `-f` argument is used to specify a filename. Alternatively, this filename can be set in the GUI.

### Demonstration usage:

For usage using an existing python session, i.e. with projection data already loaded, see the example `demo_ProjDataVisualisation.py`.

## Installing the requirements with uv
The Python packages that the viewer and its tests need are listed in `pyproject.toml`. [uv](https://docs.astral.sh/uv/) can install them in a separate environment (`.venv` in this directory) and use that to run a command, all in one step.

STIR itself is not on PyPI, so it still has to come from your own build. Use the Python version that you built STIR with, for instance 3.12. From the top directory of the STIR source:

```
export PYTHONPATH=${STIR_INSTALL_DIR}/python
# run the viewer
uv run --python 3.12 --project examples/python/projdata_visualisation python -m stir.projdata_visualisation
# run its tests
uv run --python 3.12 --project examples/python/projdata_visualisation --group test python -m pytest src/swig/test/python/test_projdata_visualisation.py
```

Without uv, you can install the packages listed in `pyproject.toml` with `pip` or `conda`.
