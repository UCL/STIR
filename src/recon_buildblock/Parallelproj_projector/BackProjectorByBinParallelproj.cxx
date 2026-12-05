//
//
/*!
  \file
  \ingroup Parallelproj

  \brief non-inline implementations for stir::BackProjectorByBinParallelproj

  \author Richard Brown
  \author Kris Thielemans
  \author Nicole Jurjew
  \author Markus Jehl

    Copyright (C) 2019, 2021, 2024, 2026 University College London
    Copyright (C) 2026 Positrigo
    This file is part of STIR.

    SPDX-License-Identifier: Apache-2.0

    See STIR/LICENSE.txt for details
*/

#include "stir/recon_buildblock/Parallelproj_projector/BackProjectorByBinParallelproj.h"
#include "stir/recon_buildblock/Parallelproj_projector/ParallelprojHelper.h"
#include "stir/DiscretisedDensity.h"
#include "stir/RelatedViewgrams.h"
#include "stir/recon_buildblock/TrivialDataSymmetriesForBins.h"
#include "stir/ProjDataInfo.h"
#include "stir/TOF_conversions.h"
#include "stir/VoxelsOnCartesianGrid.h"
#include "stir/recon_array_functions.h"
#include "stir/ProjDataInMemory.h"
#include "stir/LORCoordinates.h"
#include "stir/recon_array_functions.h"

#ifdef parallelproj1
#  ifdef parallelproj_built_with_CUDA
#    include "parallelproj_cuda.h"
#    define parallelproj1_CUDA
#    define joseph3d_back joseph3d_back_cuda
#    define joseph3d_tof_sino_back joseph3d_back_tof_sino_cuda
#  else
#    include "parallelproj_c.h"
#    define joseph3d_tof_sino_back joseph3d_back_tof_sino
#  endif
#else
#  include "parallelproj.h"
#endif

#include "stir/info.h"
#include "stir/format.h"
#include "stir/error.h"
#include "stir/stream.h"
#include <iostream>

START_NAMESPACE_STIR

//////////////////////////////////////////////////////////
const char* const BackProjectorByBinParallelproj::registered_name = "Parallelproj";

BackProjectorByBinParallelproj::BackProjectorByBinParallelproj()
    : _cuda_verbosity(true),
      _num_gpu_chunks(1)
{
  this->_already_set_up = false;
  this->_do_not_setup_helper = false;
}

BackProjectorByBinParallelproj::~BackProjectorByBinParallelproj()
{}

void
BackProjectorByBinParallelproj::initialise_keymap()
{
  parser.add_start_key("Back Projector Using Parallelproj Parameters");
  parser.add_stop_key("End Back Projector Using Parallelproj Parameters");
  parser.add_key("verbosity", &_cuda_verbosity);
  parser.add_key("restrict to cylindrical FOV", &_restrict_to_cylindrical_FOV);
  parser.add_key("num_gpu_chunks", &_num_gpu_chunks);
}

void
BackProjectorByBinParallelproj::set_defaults()
{
  _cuda_verbosity = true;
  _num_gpu_chunks = 1;
  _restrict_to_cylindrical_FOV = true;
}

bool
BackProjectorByBinParallelproj::get_restrict_to_cylindrical_FOV() const
{
  return this->_restrict_to_cylindrical_FOV;
}

void
BackProjectorByBinParallelproj::set_restrict_to_cylindrical_FOV(bool val)
{
  this->_restrict_to_cylindrical_FOV = val;
}

void
BackProjectorByBinParallelproj::set_helper(shared_ptr<detail::ParallelprojHelper> helper)
{
  this->_helper = helper;
  this->_do_not_setup_helper = true;
}

void
BackProjectorByBinParallelproj::set_up(const shared_ptr<const ProjDataInfo>& proj_data_info_sptr,
                                       const shared_ptr<const DiscretisedDensity<3, float>>& density_info_sptr)
{
  BackProjectorByBin::set_up(proj_data_info_sptr, density_info_sptr);
  check(*proj_data_info_sptr, *_density_sptr);
  _symmetries_sptr.reset(new TrivialDataSymmetriesForBins(proj_data_info_sptr));

  // Create sinogram
  _proj_data_to_backproject_sptr.reset(new ProjDataInMemory(this->_density_sptr->get_exam_info_sptr(), proj_data_info_sptr));

  if (!this->_do_not_setup_helper)
    _helper = std::make_shared<detail::ParallelprojHelper>(*proj_data_info_sptr, *density_info_sptr);
}

const DataSymmetriesForViewSegmentNumbers*
BackProjectorByBinParallelproj::get_symmetries_used() const
{
  if (!this->_already_set_up)
    error("BackProjectorByBin method called without calling set_up first.");
  return _symmetries_sptr.get();
}
#if 0
void
BackProjectorByBinParallelproj::
back_project(const ProjData& proj_data, int subset_num, int num_subsets)
{
    // Check the user has tried to project all data
    if (subset_num != 0 || num_subsets != 1)
        error("BackProjectorByBinParallelproj::back_project "
              "only works with all data (no subsets).");

    _helper.convert_proj_data_stir_to_niftyPET(_np_sino_w_gaps,proj_data);
}
#endif

static void
TOF_transpose(std::vector<float>& mem_for_PP_back,
              const float* STIR_mem,
              const shared_ptr<const detail::ParallelprojHelper> _helper,
              const long long offset,
              const long long num_lors_per_chunk)
{
  const auto num_tof_bins = static_cast<unsigned>(_helper->num_tof_bins);
  for (unsigned tof_idx = 0; tof_idx < num_tof_bins; ++tof_idx)
    for (long long lor_idx = 0; lor_idx < num_lors_per_chunk; ++lor_idx)
      {
        mem_for_PP_back[lor_idx * num_tof_bins + tof_idx] = STIR_mem[offset + tof_idx * _helper->num_lors + lor_idx];
      }
}

void
BackProjectorByBinParallelproj::get_output(DiscretisedDensity<3, float>& density) const
{
  {
    std::string explanation;
    if (!_density_sptr->has_same_characteristics(density, explanation))
      {
        error("BackProjectorByBinParallelproj::get_output: output image has different charachteristics from what was used for "
              "set_up:\n"
              + explanation);
      }
  }
  if (_helper->viewgram_order)
    {
      std::copy(_image_for_PP.begin(), _image_for_PP.end(), density.begin_all());
      if (this->_restrict_to_cylindrical_FOV)
        {
          const float radius = this->_proj_data_info_sptr->get_scanner_sptr()->get_inner_ring_radius();
          const float image_radius = _helper->voxsize[2] * _helper->imgdim[2] / 2;
          truncate_rim(density, static_cast<int>(std::max((image_radius - radius) / _helper->voxsize[2], 0.F)));
        }
      return;
    }
  std::vector<float> image_vec;
  float* image_ptr;
  if (density.is_contiguous())
    {
      image_ptr = density.get_full_data_ptr();
    }
  else
    {
      image_vec.resize(density.size_all());
      std::copy(_density_sptr->begin_all(), _density_sptr->end_all(), image_vec.begin());
      image_ptr = image_vec.data();
    }

  // create an alias for the projection data
  const ProjDataInMemory& p(*_proj_data_to_backproject_sptr);

  info(format("Calling parallelproj backprojector with {} chunks", _num_gpu_chunks), 2);

  long long num_lors_per_chunk_floor = _helper->num_lors / _num_gpu_chunks;
  long long remainder = _helper->num_lors % _num_gpu_chunks;

  long long num_lors_per_chunk;
  long long offset = 0;

#ifdef parallelproj1_CUDA
  // send image to all visible CUDA devices
  float** image_on_cuda_devices = copy_float_array_to_all_devices(image_ptr, _helper->num_image_voxel);
#endif

  // do (chunck-wise) back projection
  for (int chunk_num = 0; chunk_num < _num_gpu_chunks; chunk_num++)
    {
      if (chunk_num < remainder)
        {
          num_lors_per_chunk = num_lors_per_chunk_floor + 1;
        }
      else
        {
          num_lors_per_chunk = num_lors_per_chunk_floor;
        }
      if (p.get_proj_data_info_sptr()->is_tof_data())
        {
          std::vector<float> mem_for_PP_back(num_lors_per_chunk * _helper->num_tof_bins);
          const float* STIR_mem = p.get_const_data_ptr();

          TOF_transpose(mem_for_PP_back, STIR_mem, _helper, offset, num_lors_per_chunk);

          joseph3d_tof_sino_back(_helper->xend.data() + 3 * offset,
                                 _helper->xstart.data() + 3 * offset,
#ifdef parallelproj1_CUDA
                                 image_on_cuda_devices,
#else
                                 image_ptr,
#endif
                                 _helper->origin.data(),
                                 _helper->voxsize.data(),
                                 mem_for_PP_back.data(),
                                 num_lors_per_chunk,
                                 _helper->imgdim.data(),
                                 _helper->tofbin_width,
                                 &_helper->sigma_tof,
                                 &_helper->tofcenter_offset,
                                 4, // float n_sigmas
                                 _helper->num_tof_bins,
                                 0, // unsigned char lor_dependent_sigma_tof
                                 0  // unsigned char lor_dependent_tofcenter_offset
#ifdef parallelproj1_CUDA
                                 ,
                                 /* num_threads_per_block */ 64
#endif
          );
          if (chunk_num != _num_gpu_chunks - 1)
            p.release_const_data_ptr();
        }
      else
        {
          joseph3d_back(_helper->xstart.data() + 3 * offset,
                        _helper->xend.data() + 3 * offset,
#ifdef parallelproj1_CUDA
                        image_on_cuda_devices,
#else
                        image_ptr,
#endif
                        _helper->origin.data(),
                        _helper->voxsize.data(),
                        p.get_const_data_ptr() + offset,
                        num_lors_per_chunk,
                        _helper->imgdim.data()
#ifdef parallelproj1_CUDA
                            ,
                        /* num_threads_per_block */ 64
#endif
          );
        }
      info("done", 2);
      offset += num_lors_per_chunk;
    }

#ifdef parallelproj1_CUDA
  // sum backprojected images on the first CUDA device
  sum_float_arrays_on_first_device(image_on_cuda_devices, _helper->num_image_voxel);

  // copy summed image back to host
  get_float_array_from_device(image_on_cuda_devices, _helper->num_image_voxel, 0, image_ptr);

  // free image array from CUDA devices
  free_float_array_on_all_devices(image_on_cuda_devices);
#endif

  p.release_const_data_ptr();

  // --------------------------------------------------------------- //
  //   Parallelproj -> STIR image conversion
  // --------------------------------------------------------------- //
  if (density.is_contiguous())
    {
      density.release_full_data_ptr();
    }
  else
    {
      std::copy(image_vec.begin(), image_vec.end(), density.begin_all());
    }

  if (this->_restrict_to_cylindrical_FOV)
    {
      const float radius = p.get_proj_data_info_sptr()->get_scanner_sptr()->get_inner_ring_radius();
      const float image_radius = _helper->voxsize[2] * _helper->imgdim[2] / 2;
      truncate_rim(density, static_cast<int>(std::max((image_radius - radius) / _helper->voxsize[2], 0.F)));
    }
}

void
BackProjectorByBinParallelproj::start_accumulating_in_new_target()
{
  // Call base level
  BackProjectorByBin::start_accumulating_in_new_target();
  //  reset the Parallelproj sinogram
  _proj_data_to_backproject_sptr->fill(0.F);
  if (_helper->viewgram_order)
    _image_for_PP.assign(_density_sptr->size_all(), 0.F);
}

void
BackProjectorByBinParallelproj::actual_back_project(const RelatedViewgrams<float>& related_viewgrams,
                                                    const int min_axial_pos_num,
                                                    const int max_axial_pos_num,
                                                    const int min_tangential_pos_num,
                                                    const int max_tangential_pos_num)
{
  if ((min_axial_pos_num != this->_proj_data_info_sptr->get_min_axial_pos_num(related_viewgrams.get_basic_segment_num()))
      || (max_axial_pos_num != this->_proj_data_info_sptr->get_max_axial_pos_num(related_viewgrams.get_basic_segment_num()))
      || (min_tangential_pos_num != this->_proj_data_info_sptr->get_min_tangential_pos_num())
      || (max_tangential_pos_num != this->_proj_data_info_sptr->get_max_tangential_pos_num()))
    error("STIR wrapping of Parallelproj projectors current only handles projecting all data");

  if (_helper->viewgram_order)
    {
#ifdef parallelproj1
      error("Parallelproj per viewgram needs parallelproj 2 or later");
#else
      for (const auto& viewgram : related_viewgrams)
        {
          const long long offset = _helper->viewgram_offsets[viewgram.get_segment_num()][viewgram.get_view_num()];
          joseph3d_back(_helper->xstart.data() + 3 * offset,
                        _helper->xend.data() + 3 * offset,
                        _image_for_PP.data(),
                        _helper->origin.data(),
                        _helper->voxsize.data(),
                        viewgram.get_const_full_data_ptr(),
                        viewgram.size_all(),
                        _helper->imgdim.data());
          viewgram.release_const_full_data_ptr();
        }
#endif
      return;
    }

  _proj_data_to_backproject_sptr->set_related_viewgrams(related_viewgrams);
}

END_NAMESPACE_STIR
