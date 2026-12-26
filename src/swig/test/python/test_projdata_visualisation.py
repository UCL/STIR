# Tests for the projection data viewer (stir.projdata_visualisation)
# Use as follows:
#   python -m pytest test_projdata_visualisation.py
# The tests do not need a display. They are skipped if matplotlib or the PyQt version
# that the viewer uses is not available.

#    Copyright (C) 2026 University College London
#    This file is part of STIR.
#
#    SPDX-License-Identifier: Apache-2.0
#
#    See STIR/LICENSE.txt for details

import importlib
import os

import numpy as np
import pytest

import stir

# Do not open windows on the screen. This has to be set before creating the QApplication.
os.environ["QT_QPA_PLATFORM"] = "offscreen"

try:
    from stir.projdata_visualisation import ProjDataVisualisationWidgetGallery, QApplication, plt
    from stir.projdata_visualisation.BackendTools.STIRInterface import ProjDataDims
except ImportError as error:
    # Not pytest.importorskip, as PyQt can be installed without the system libraries that it needs.
    # Any other import problem is a failure.
    if (error.name or "").split(".")[0] not in ("PyQt5", "PyQt6", "matplotlib"):
        raise
    pytest.skip(f"PyQt or matplotlib not available: {error}", allow_module_level=True)

# Use the same PyQt version as the viewer
QtWidgets = importlib.import_module(QApplication.__module__)
QDoubleSpinBox, QSlider, QSpinBox = QtWidgets.QDoubleSpinBox, QtWidgets.QSlider, QtWidgets.QSpinBox

NUM_VIEWS = 36
NUM_TANGENTIAL_POSS = 11


def bin_value(segment, timing_pos, axial_pos, view, tangential_index):
    """A different value for every bin, small enough to be exact as a float"""
    value = (segment + 1) * 5 + timing_pos + 2
    for index, size in ((axial_pos, 50), (view, NUM_VIEWS), (tangential_index, NUM_TANGENTIAL_POSS)):
        value = value * size + index
    return value


def expected_sinogram(segment, timing_pos, axial_pos):
    view, tangential_index = np.indices((NUM_VIEWS, NUM_TANGENTIAL_POSS))
    return bin_value(segment, timing_pos, axial_pos, view, tangential_index)


def expected_viewgram(segment, timing_pos, view, num_axial_poss):
    axial_pos, tangential_index = np.indices((num_axial_poss, NUM_TANGENTIAL_POSS))
    return bin_value(segment, timing_pos, axial_pos, view, tangential_index)


@pytest.fixture(scope="module")
def proj_data_in_memory():
    """TOF projection data with 3 segments and 5 TOF bins, where every bin has a different value"""
    scanner = stir.Scanner.get_scanner_from_name("Discovery 690")
    proj_data_info = stir.ProjDataInfo.construct_proj_data_info(
        scanner, 11, 16, NUM_VIEWS, NUM_TANGENTIAL_POSS, False, 11)
    exam_info = stir.ExamInfo(stir.ImagingModality(stir.ImagingModality.PT))
    proj_data = stir.ProjDataInMemory(exam_info, proj_data_info)
    assert (proj_data.get_min_segment_num(), proj_data.get_max_segment_num()) == (-1, 1)
    assert (proj_data.get_min_tof_pos_num(), proj_data.get_max_tof_pos_num()) == (-2, 2)
    for timing_pos in range(-2, 3):
        for segment_num in range(-1, 2):
            segment = proj_data.get_empty_segment_by_view(stir.SegmentIndices(segment_num, timing_pos))
            view, axial_pos, tangential_index = np.indices(segment.as_array().shape)
            values = bin_value(segment_num, timing_pos, axial_pos, view, tangential_index)
            segment.fill(values.astype(np.float32).flat)
            proj_data.set_segment(segment)
    return proj_data


@pytest.fixture(scope="module")
def proj_data_filename(proj_data_in_memory, tmp_path_factory):
    filename = str(tmp_path_factory.mktemp("viewer") / "proj_data.hs")
    proj_data_in_memory.write_to_file(filename)
    return filename


@pytest.fixture(scope="module")
def proj_data(proj_data_filename):
    return stir.ProjData.read_from_file(proj_data_filename)


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def empty_viewer(app):
    viewer = ProjDataVisualisationWidgetGallery()
    viewer.show()
    yield viewer
    viewer.close()
    plt.close(viewer.display_image_matplotlib_figure)


@pytest.fixture
def viewer(empty_viewer, proj_data):
    empty_viewer.set_projdata(proj_data)
    return empty_viewer


def control(viewer, dimension, widget_type):
    """The slider or spin box for one dimension. Both are created in the order of ProjDataDims."""
    groupbox = viewer.UI_groupbox_projdata_dimensions.groupbox
    if widget_type is QSpinBox and dimension is ProjDataDims.VMAX:
        return groupbox.findChild(QDoubleSpinBox)
    return groupbox.findChildren(widget_type)[list(ProjDataDims).index(dimension)]


def shown_image(viewer):
    """The matplotlib image that the viewer shows"""
    return viewer.display_image_matplotlib_figure.axes[0].images[0]


def test_empty_viewer(empty_viewer):
    assert empty_viewer.isVisible()
    assert not empty_viewer.display_image_matplotlib_figure.axes


def test_load_missing_file(empty_viewer, tmp_path):
    empty_viewer.load_projdata(str(tmp_path / "missing.hs"))
    assert "Failed" in empty_viewer.load_projdata_status.text()
    assert not empty_viewer.display_image_matplotlib_figure.axes


def test_load_file(empty_viewer, proj_data_filename):
    empty_viewer.load_projdata(proj_data_filename)
    assert "successfully" in empty_viewer.load_projdata_status.text()
    np.testing.assert_array_equal(shown_image(empty_viewer).get_array(), expected_sinogram(0, 0, 0))


@pytest.mark.xfail(raises=TypeError, strict=True,
                   reason="ProjDataInMemory.get_segment_by_view does not accept SegmentIndices")
def test_ProjDataInMemory(empty_viewer, proj_data_in_memory):
    empty_viewer.set_projdata(proj_data_in_memory)
    np.testing.assert_array_equal(shown_image(empty_viewer).get_array(), expected_sinogram(0, 0, 0))


@pytest.mark.parametrize("widget_type", [QSlider, QSpinBox])
def test_sinogram(viewer, widget_type):
    for segment, timing_pos, axial_pos in ((0, 0, 3), (1, 0, 4), (-1, 2, 0), (0, -2, 46)):
        control(viewer, ProjDataDims.SEGMENT_NUM, widget_type).setValue(segment)
        control(viewer, ProjDataDims.TIMING_POS, widget_type).setValue(timing_pos)
        control(viewer, ProjDataDims.AXIAL_POS, widget_type).setValue(axial_pos)
        np.testing.assert_array_equal(shown_image(viewer).get_array(),
                                      expected_sinogram(segment, timing_pos, axial_pos))


@pytest.mark.parametrize("widget_type", [QSlider, QSpinBox])
def test_viewgram(viewer, proj_data, widget_type):
    viewer.viewgram_radio_button.click()
    for segment, timing_pos, view in ((0, 0, 3), (1, 0, 4), (-1, 2, 0), (0, -2, 35)):
        control(viewer, ProjDataDims.SEGMENT_NUM, widget_type).setValue(segment)
        control(viewer, ProjDataDims.TIMING_POS, widget_type).setValue(timing_pos)
        control(viewer, ProjDataDims.VIEW_NUMBER, widget_type).setValue(view)
        np.testing.assert_array_equal(
            shown_image(viewer).get_array(),
            expected_viewgram(segment, timing_pos, view, proj_data.get_num_axial_poss(segment)))


def test_switch_between_sinogram_and_viewgram(viewer, proj_data):
    viewer.viewgram_radio_button.click()
    np.testing.assert_array_equal(shown_image(viewer).get_array(),
                                  expected_viewgram(0, 0, 0, proj_data.get_num_axial_poss(0)))
    viewer.sinogram_radio_button.click()
    np.testing.assert_array_equal(shown_image(viewer).get_array(), expected_sinogram(0, 0, 0))


@pytest.mark.parametrize("dimension", [dimension for dimension in ProjDataDims if dimension is not ProjDataDims.VMAX])
def test_slider_and_spinbox_follow_each_other(viewer, dimension):
    slider = control(viewer, dimension, QSlider)
    spinbox = control(viewer, dimension, QSpinBox)
    slider.setValue(1)
    assert spinbox.value() == 1
    spinbox.setValue(0)
    assert slider.value() == 0


def test_axial_position_stays_in_range_when_segment_changes(viewer, proj_data):
    axial_pos = control(viewer, ProjDataDims.AXIAL_POS, QSpinBox)
    axial_pos.setValue(proj_data.get_max_axial_pos_num(0))
    control(viewer, ProjDataDims.SEGMENT_NUM, QSpinBox).setValue(1)
    last_axial_pos = proj_data.get_max_axial_pos_num(1)
    assert last_axial_pos < proj_data.get_max_axial_pos_num(0)
    assert (axial_pos.value(), axial_pos.maximum()) == (last_axial_pos, last_axial_pos)
    np.testing.assert_array_equal(shown_image(viewer).get_array(), expected_sinogram(1, 0, last_axial_pos))


@pytest.mark.parametrize("widget_type", [QSlider, QSpinBox])
def test_vmax_sets_the_colour_scale(viewer, proj_data, widget_type):
    vmax = proj_data.find_max() / 4
    control(viewer, ProjDataDims.VMAX, widget_type).setValue(vmax)
    # the slider has 500 steps
    assert shown_image(viewer).get_clim() == pytest.approx((0, vmax), abs=proj_data.find_max() / 500)


def test_enabled_controls_depend_on_the_mode(viewer):
    def enabled():
        return [dimension for dimension in ProjDataDims if control(viewer, dimension, QSlider).isEnabled()]

    assert enabled() == [ProjDataDims.SEGMENT_NUM, ProjDataDims.AXIAL_POS, ProjDataDims.TIMING_POS, ProjDataDims.VMAX]
    viewer.viewgram_radio_button.click()
    assert enabled() == [ProjDataDims.SEGMENT_NUM, ProjDataDims.VIEW_NUMBER, ProjDataDims.TIMING_POS, ProjDataDims.VMAX]
