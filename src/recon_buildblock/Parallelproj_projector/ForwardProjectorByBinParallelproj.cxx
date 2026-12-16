//
//
/*!

  \file
  \ingroup Parallelproj

  \brief non-inline implementations for stir::ForwardProjectorByBinParallelproj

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

#include "stir/recon_buildblock/Parallelproj_projector/ForwardProjectorByBinParallelproj.h"
#include "stir/recon_buildblock/Parallelproj_projector/ParallelprojHelper.h"
#include "stir/ProjDataInMemory.h"
#include "stir/RelatedViewgrams.h"
#include "stir/ProjDataInfoCylindricalNoArcCorr.h"
#include "stir/recon_buildblock/TrivialDataSymmetriesForBins.h"
#include "stir/info.h"
#include "stir/format.h"
#include "stir/error.h"
#include "stir/recon_array_functions.h"
#include "stir/utilities.h"
#include "stir/TOF_conversions.h"
#include <algorithm>

#ifdef parallelproj1
#  ifdef parallelproj_built_with_CUDA
#    include "parallelproj_cuda.h"
#    define joseph3d_fwd joseph3d_fwd_cuda
#    define joseph3d_tof_sino_fwd joseph3d_fwd_tof_sino_cuda
#  else
#    include "parallelproj_c.h"
#    define joseph3d_tof_sino_fwd joseph3d_fwd_tof_sino
#  endif
#else
#  include "parallelproj.h"
#endif

START_NAMESPACE_STIR

//////////////////////////////////////////////////////////
const char* const ForwardProjectorByBinParallelproj::registered_name = "Parallelproj";

ForwardProjectorByBinParallelproj::ForwardProjectorByBinParallelproj()
    : _cuda_verbosity(true),
      _restrict_to_cylindrical_FOV(true),
      _num_gpu_chunks(1)
{
  this->_already_set_up = false;
  this->_do_not_setup_helper = false;
}

ForwardProjectorByBinParallelproj::~ForwardProjectorByBinParallelproj()
{}

void
ForwardProjectorByBinParallelproj::initialise_keymap()
{
  parser.add_start_key("Forward Projector Using Parallelproj Parameters");
  parser.add_stop_key("End Forward Projector Using Parallelproj Parameters");
  parser.add_key("verbosity", &_cuda_verbosity);
  parser.add_key("restrict to cylindrical FOV", &_restrict_to_cylindrical_FOV);
  parser.add_key("num_gpu_chunks", &_num_gpu_chunks);
}

void
ForwardProjectorByBinParallelproj::set_defaults()
{
  _cuda_verbosity = true;
  _restrict_to_cylindrical_FOV = true;
  _num_gpu_chunks = 1;
}

bool
ForwardProjectorByBinParallelproj::get_restrict_to_cylindrical_FOV() const
{
  return this->_restrict_to_cylindrical_FOV;
}

void
ForwardProjectorByBinParallelproj::set_restrict_to_cylindrical_FOV(bool val)
{
  this->_restrict_to_cylindrical_FOV = val;
}

void
ForwardProjectorByBinParallelproj::set_helper(shared_ptr<detail::ParallelprojHelper> helper)
{
  this->_helper = helper;
  this->_do_not_setup_helper = true;
}

void
ForwardProjectorByBinParallelproj::set_up(const shared_ptr<const ProjDataInfo>& proj_data_info_sptr,
                                          const shared_ptr<const DiscretisedDensity<3, float>>& density_info_sptr)
{
  ForwardProjectorByBin::set_up(proj_data_info_sptr, density_info_sptr);
  check(*proj_data_info_sptr, *_density_sptr);
  _symmetries_sptr.reset(new TrivialDataSymmetriesForBins(proj_data_info_sptr));

  // Initialise projected_data_sptr from this->_proj_data_info_sptr
  _projected_data_sptr.reset(new ProjDataInMemory(this->_density_sptr->get_exam_info_sptr(), proj_data_info_sptr));
  if (!this->_do_not_setup_helper)
    _helper = std::make_shared<detail::ParallelprojHelper>(*proj_data_info_sptr, *density_info_sptr);
}

const DataSymmetriesForViewSegmentNumbers*
ForwardProjectorByBinParallelproj::get_symmetries_used() const
{
  if (!this->_already_set_up)
    error("ForwardProjectorByBin method called without calling set_up first.");
  return _symmetries_sptr.get();
}

void
ForwardProjectorByBinParallelproj::actual_forward_project(RelatedViewgrams<float>& viewgrams,
                                                          const int min_axial_pos_num,
                                                          const int max_axial_pos_num,
                                                          const int min_tangential_pos_num,
                                                          const int max_tangential_pos_num)
{
  if ((min_axial_pos_num != this->_proj_data_info_sptr->get_min_axial_pos_num(viewgrams.get_basic_segment_num()))
      || (max_axial_pos_num != this->_proj_data_info_sptr->get_max_axial_pos_num(viewgrams.get_basic_segment_num()))
      || (min_tangential_pos_num != this->_proj_data_info_sptr->get_min_tangential_pos_num())
      || (max_tangential_pos_num != this->_proj_data_info_sptr->get_max_tangential_pos_num()))
    error("STIR wrapping of Parallelproj projectors current only handles projecting all data");

  if (_helper->viewgram_order)
    {
#ifdef parallelproj1
      error("Parallelproj per viewgram needs parallelproj 2 or later");
#else
      for (auto& viewgram : viewgrams)
        {
          const long long offset = _helper->viewgram_offsets[viewgram.get_segment_num()][viewgram.get_view_num()];
          joseph3d_fwd(_helper->xstart.data() + 3 * offset,
                       _helper->xend.data() + 3 * offset,
                       _image_for_PP.data(),
                       _helper->origin.data(),
                       _helper->voxsize.data(),
                       viewgram.get_full_data_ptr(),
                       viewgram.size_all(),
                       _helper->imgdim.data());
          viewgram.release_full_data_ptr();
        }
#endif
      return;
    }

  viewgrams = _projected_data_sptr->get_related_viewgrams(
      viewgrams.get_basic_view_segment_num(), _symmetries_sptr, false, viewgrams.get_basic_timing_pos_num());
}

static void
TOF_transpose(float* STIR_mem,
              const std::vector<float>& mem_for_PP,
              const shared_ptr<const detail::ParallelprojHelper> _helper,
              const long long offset,
              const long long num_lors_per_chunk)
{
  const auto num_tof_bins = static_cast<unsigned>(_helper->num_tof_bins);
  for (unsigned tof_idx = 0; tof_idx < num_tof_bins; ++tof_idx)
    for (long long lor_idx = 0; lor_idx < num_lors_per_chunk; ++lor_idx)
      {
        STIR_mem[offset + tof_idx * _helper->num_lors + lor_idx] = mem_for_PP[lor_idx * num_tof_bins + tof_idx];
      }
}

void
ForwardProjectorByBinParallelproj::set_input(const DiscretisedDensity<3, float>& density)
{
  ForwardProjectorByBin::set_input(density);

  if (this->_restrict_to_cylindrical_FOV)
    {
      const float radius = this->_proj_data_info_sptr->get_scanner_sptr()->get_inner_ring_radius();
      const float image_radius = _helper->voxsize[2] * _helper->imgdim[2] / 2;
      truncate_rim(*_density_sptr, static_cast<int>(std::max((image_radius - radius) / _helper->voxsize[2], 0.F)));
    }

  if (_helper->viewgram_order)
    {
      _image_for_PP.assign(_density_sptr->begin_all_const(), _density_sptr->end_all_const());
      return;
    }

  std::vector<float> image_vec;
  float* image_ptr;
  if (_density_sptr->is_contiguous())
    {
      image_ptr = _density_sptr->get_full_data_ptr();
    }
  else
    {
      image_vec.resize(density.size_all());
      std::copy(_density_sptr->begin_all(), _density_sptr->end_all(), image_vec.begin());
      image_ptr = image_vec.data();
    }

  info(format("Calling parallelproj forward with {} chunks", _num_gpu_chunks), 2);

  long long num_lors_per_chunk_floor
      = _helper->num_lors
        / _num_gpu_chunks; // Vision 600: num_lors=407, num_GPU_chunks = 10, --> num_lors_per_chunk_floor = 407/10 = 40
  long long remainder = _helper->num_lors % _num_gpu_chunks; // remainder = 7; so in 7 chunks I'll have 1 LOR more

  long long num_lors_per_chunk;
  long long offset = 0;

#ifdef parallelproj1_CUDA
  // send image to all visible CUDA devices
  float** image_on_cuda_devices = copy_float_array_to_all_devices(image_ptr, _helper->num_image_voxel);
#endif

  // do (chunk-wise) projection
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

      if (_proj_data_info_sptr->is_tof_data())
        {

          std::vector<float> mem_for_PP(num_lors_per_chunk * _helper->num_tof_bins);
          joseph3d_tof_sino_fwd(_helper->xend.data() + 3 * offset,
                                _helper->xstart.data() + 3 * offset,
#ifdef parallelproj1_CUDA
                                image_on_cuda_devices,
#else
                                image_ptr,
#endif
                                _helper->origin.data(),
                                _helper->voxsize.data(),
                                mem_for_PP.data(),  // this is where the data is written to
                                num_lors_per_chunk, // PP docu: "number of geometrical LORs";
                                _helper->imgdim.data(),
                                _helper->tofbin_width,
                                &_helper->sigma_tof,
                                &_helper->tofcenter_offset,
                                4,                     // float n_sigmas
                                _helper->num_tof_bins, // short n_tofbins
                                0,                     // unsigned char lor_dependent_sigma_tof
                                0                      // unsigned char lor_dependent_tofcenter_offset
#ifdef parallelproj1_CUDA
                                ,
                                64 // threadsperblock
#endif
          );

          float* STIR_mem = _projected_data_sptr->get_data_ptr();

          TOF_transpose(STIR_mem, mem_for_PP, _helper, offset, num_lors_per_chunk);

          if (chunk_num != _num_gpu_chunks - 1)
            _projected_data_sptr->release_data_ptr();
        }
      else
        {
          joseph3d_fwd(_helper->xstart.data() + 3 * offset,
                       _helper->xend.data() + 3 * offset,
#ifdef parallelproj1_CUDA
                       image_on_cuda_devices,
#else
                       image_ptr,
#endif
                       _helper->origin.data(),
                       _helper->voxsize.data(),
                       _projected_data_sptr->get_data_ptr() + offset,
                       num_lors_per_chunk,
                       _helper->imgdim.data()
#ifdef parallelproj1_CUDA
                           ,
                       64 // threadsperblock
#endif
          );
          if (chunk_num != _num_gpu_chunks - 1)
            _projected_data_sptr->release_data_ptr();
        }
      offset += num_lors_per_chunk;
    }

#ifdef parallelproj1_CUDA
  // free image array from CUDA devices
  free_float_array_on_all_devices(image_on_cuda_devices);
#endif

  if (_density_sptr->is_contiguous())
    {
      _density_sptr->release_full_data_ptr();
    }
  _projected_data_sptr->release_data_ptr();
}

END_NAMESPACE_STIR
