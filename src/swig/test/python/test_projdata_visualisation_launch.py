# Tests for launching the projection data viewer (stir.projdata_visualisation)
# Use as follows:
#   python -m pytest test_projdata_visualisation_launch.py
# The tests do not need a display. They are skipped if PyQt or matplotlib is not available.

#    Copyright (C) 2026 University College London
#    This file is part of STIR.
#
#    SPDX-License-Identifier: Apache-2.0
#
#    See STIR/LICENSE.txt for details

import os
import subprocess
import sys

import pytest

try:
    import stir.projdata_visualisation  # noqa: F401
except ImportError as error:
    # Not pytest.importorskip, as PyQt can be installed without the system libraries that it needs
    pytest.skip(f"projection data viewer not available: {error}", allow_module_level=True)

# Take the Qt classes from the viewer and matplotlib, such that the tests do not depend on the PyQt version
LAUNCH_THREE_TIMES = """
from stir.projdata_visualisation import ProjDataVisualisationWidgetGallery, launch_GUI
from matplotlib.backends.qt_compat import QtCore

def show_and_close(self, event):
    QtCore.QTimer.singleShot(0, self.close)

ProjDataVisualisationWidgetGallery.showEvent = show_and_close
for i in range(3):
    launch_GUI()
    print("finished launch", i, flush=True)
"""


def run_python(code):
    """Run code in a new Python process, as a second QApplication crashes Python instead of raising an exception"""
    return subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=300,
                          env={**os.environ, "QT_QPA_PLATFORM": "offscreen"})


def test_launch_GUI_more_than_once():
    result = run_python(LAUNCH_THREE_TIMES)
    assert result.returncode == 0, result.stderr
    assert "finished launch 2" in result.stdout


def test_launch_GUI_with_existing_application():
    """For instance when matplotlib has already shown a figure in a Qt window"""
    result = run_python("from stir.projdata_visualisation import QApplication\napp = QApplication([])\n" + LAUNCH_THREE_TIMES
                        + "\nassert QApplication.instance() is app")
    assert result.returncode == 0, result.stderr
    assert "finished launch 2" in result.stdout
