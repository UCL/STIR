//
//
/*
  Copyright (C) 2005 - 2009-10-27, Hammersmith Imanet Ltd
  Copyright (C) 2011-07-01 - 2011, Kris Thielemans
  Copyright 2023, Positrigo AG, Zurich
  This file is part of STIR.

  SPDX-License-Identifier: Apache-2.0

  See STIR/LICENSE.txt for details
*/
/*!
 \file
 \ingroup projdata
 \brief Perform B-Splines Interpolation of sinograms

 \author Charalampos Tsoumpas
 \author Kris Thielemans
 \author Markus Jehl
*/
#include "stir/ProjData.h"
//#include "stir/display.h"
#include "stir/ProjDataInMemory.h"
#include "stir/ProjDataInterfile.h"
#include "stir/ProjDataInfo.h"
#include "stir/ProjDataInfoCylindricalNoArcCorr.h"
#include "stir/ProjDataInfoGenericNoArcCorr.h"
#include "stir/IndexRange.h"
#include "stir/BasicCoordinate.h"
#include "stir/Sinogram.h"
#include "stir/SegmentBySinogram.h"
#include "stir/Succeeded.h"
#include "stir/numerics/BSplines.h"
#include "stir/numerics/BSplinesRegularGrid.h"
#include "stir/interpolate_projdata.h"
#include "stir/extend_projdata.h"
#include "stir/numerics/sampling_functions.h"
#include "stir/error.h"
#include "stir/Coordinate4D.h"
#include "stir/IndexRange4D.h"
#include "stir/LORCoordinates.h"

#include <typeinfo>
#include <boost/format.hpp>
START_NAMESPACE_STIR

namespace detail_interpolate_projdata
{

inline int
bspline_degree(BSpline::BSplineType type)
{
  switch (type)
    {
    case BSpline::near_n:
      return 0;
    case BSpline::linear:
      return 1;
    case BSpline::quadratic:
      return 2;
    case BSpline::cubic:
      return 3;
    case BSpline::quartic:
      return 4;
    case BSpline::quintic:
      return 5;
    case BSpline::oMoms:
      return 3;
    default:
      return 0;
    }
  return 0;
}

inline int
bspline_min_samples(BSpline::BSplineType type)
{
  return bspline_degree(type) + 1;
}

// step an interpolation type down to the next-lowest degree
inline BSpline::BSplineType
bspline_step_down(BSpline::BSplineType type)
{
  switch (type)
    {
    case BSpline::oMoms:
    case BSpline::cubic:
      return BSpline::quadratic;
    case BSpline::quartic:
      return BSpline::cubic;
    case BSpline::quintic:
      return BSpline::quartic;
    case BSpline::quadratic:
      return BSpline::linear;
    case BSpline::linear:
      return BSpline::near_n;
    default:
      return BSpline::near_n;
    }
}

/* Collection of functions to remove interleaving in non-arccorrected data.
It does this by doubling the number of views, and filling in the new
tangential positions by averaging the 4 neighbouring bins.
WARNING: most of STIR will get confused by the resulting sinograms,
so only use them here for the interpolate_projdata implementation.
*/

static shared_ptr<ProjDataInfo>
make_non_interleaved_proj_data_info(const ProjDataInfo& proj_data_info)
{

  if (dynamic_cast<ProjDataInfoCylindricalNoArcCorr const*>(&proj_data_info) == NULL)
    error("make_non_interleaved_proj_data is only appropriate for non-arccorrected data");

  shared_ptr<ProjDataInfo> new_proj_data_info_sptr(proj_data_info.clone());
  new_proj_data_info_sptr->set_num_views(proj_data_info.get_num_views() * 2);
  return new_proj_data_info_sptr;
}

// access Sinogram element with wrap-around and boundary conditions
static float
sino_element(const Sinogram<float>& sinogram,
             const Sinogram<float>& swapped_opposite,
             const int view_num,
             const int tangential_pos_num)
{
  assert(sinogram.get_min_view_num() == 0);
  const int num_views = sinogram.get_num_views();
  const int tang_pos_num = (view_num >= num_views ? -1 : 1) * tangential_pos_num;
  if (tang_pos_num < sinogram.get_min_tangential_pos_num() || tang_pos_num > sinogram.get_max_tangential_pos_num())
    return 0.F;
  else
    return (view_num >= num_views ? swapped_opposite : sinogram)[view_num % num_views][tang_pos_num];
}

static void
make_non_interleaved_sinogram(Sinogram<float>& out_sinogram,
                              const Sinogram<float>& in_sinogram,
                              const Sinogram<float>& swapped_opposite)
{
  if (is_null_ptr(dynamic_pointer_cast<const ProjDataInfoCylindricalNoArcCorr>(in_sinogram.get_proj_data_info_sptr())))
    error("make_non_interleaved_proj_data is only appropriate for non-arccorrected data");

  assert(out_sinogram.get_min_view_num() == 0);
  assert(in_sinogram.get_min_view_num() == 0);
  assert(out_sinogram.get_num_views() == in_sinogram.get_num_views() * 2);

  for (int view_num = out_sinogram.get_min_view_num(); view_num <= out_sinogram.get_max_view_num(); ++view_num)
    {
      for (int tangential_pos_num = out_sinogram.get_min_tangential_pos_num() + 1;
           tangential_pos_num <= out_sinogram.get_max_tangential_pos_num() - 1;
           ++tangential_pos_num)
        {
          if ((view_num + tangential_pos_num) % 2 == 0)
            {
              const int in_view_num = view_num % 2 == 0 ? view_num / 2 : (view_num + 1) / 2;
              out_sinogram[view_num][tangential_pos_num]
                  = sino_element(in_sinogram, swapped_opposite, in_view_num, tangential_pos_num);
            }
          else
            {
              const int next_in_view = view_num / 2 + 1;
              const int other_in_view = (view_num + 1) / 2;

              out_sinogram[view_num][tangential_pos_num]
                  = (sino_element(in_sinogram, swapped_opposite, view_num / 2, tangential_pos_num)
                     + sino_element(in_sinogram, swapped_opposite, next_in_view, tangential_pos_num)
                     + sino_element(in_sinogram, swapped_opposite, other_in_view, tangential_pos_num - 1)
                     + sino_element(in_sinogram, swapped_opposite, other_in_view, tangential_pos_num + 1))
                    / 4;
            }
        }
    }
}

#if 0
  // not needed for now
  static Sinogram<float>
  make_non_interleaved_sinogram(const ProjDataInfo& non_interleaved_proj_data_info,
                                const Sinogram<float>& in_sinogram)
  {
    Sinogram<float> out_sinogram =
      non_interleaved_proj_data_info.get_empty_sinogram(in_sinogram.get_axial_pos_num(),
                                                        in_sinogram.get_segment_num());

    make_non_interleaved_sinogram(out_sinogram, in_sinogram);
    return out_sinogram;
  }
#endif

// swapped_opposite: what the views continue with after 180 degrees (see make_swapped_segment); nullptr: the segment itself
static SegmentBySinogram<float>
make_non_interleaved_segment(const shared_ptr<const ProjDataInfo>& non_interleaved_proj_data_info_sptr,
                             const SegmentBySinogram<float>& in_segment,
                             const SegmentBySinogram<float>* swapped_opposite_ptr = nullptr)
{
  if (is_null_ptr(dynamic_pointer_cast<const ProjDataInfoCylindricalNoArcCorr>(in_segment.get_proj_data_info_sptr())))
    error("make_non_interleaved_proj_data is only appropriate for non-arccorrected data");

  const SegmentBySinogram<float>& swapped_opposite = swapped_opposite_ptr ? *swapped_opposite_ptr : in_segment;
  SegmentBySinogram<float> out_segment(non_interleaved_proj_data_info_sptr, in_segment.get_segment_indices());
  for (int axial_pos_num = out_segment.get_min_axial_pos_num(); axial_pos_num <= out_segment.get_max_axial_pos_num();
       ++axial_pos_num)
    {
      Sinogram<float> out_sinogram = out_segment.get_sinogram(axial_pos_num);
      make_non_interleaved_sinogram(
          out_sinogram, in_segment.get_sinogram(axial_pos_num), swapped_opposite.get_sinogram(axial_pos_num));
      out_segment.set_sinogram(out_sinogram);
    }
  return out_segment;
}

} // end namespace detail_interpolate_projdata

using namespace detail_interpolate_projdata;

Succeeded
interpolate_projdata(ProjData& proj_data_out,
                     const ProjData& proj_data_in,
                     const BSpline::BSplineType these_types,
                     const bool remove_interleaving)
{
  BasicCoordinate<3, BSpline::BSplineType> these_types_3;
  these_types_3[1] = these_types_3[2] = these_types_3[3] = these_types;
  interpolate_projdata(proj_data_out, proj_data_in, these_types_3, remove_interleaving);
  return Succeeded::yes;
}

Succeeded
interpolate_projdata(ProjData& proj_data_out,
                     const ProjData& proj_data_in,
                     const BasicCoordinate<3, BSpline::BSplineType>& these_types,
                     const bool remove_interleaving)
{
  const ProjDataInfo& proj_data_in_info = *proj_data_in.get_proj_data_info_sptr();
  const ProjDataInfo& proj_data_out_info = *proj_data_out.get_proj_data_info_sptr();

  if (typeid(proj_data_in_info) != typeid(proj_data_out_info))
    {
      error("interpolate_projdata needs both projection data  to be of the same type\n"
            "(e.g. both arc-corrected or both not arc-corrected)");
    }

  // check for the same ring radius
  // This is strictly speaking only necessary for non-arccorrected data, but
  // we leave it in for all cases.
  if (fabs(proj_data_in_info.get_scanner_ptr()->get_inner_ring_radius()
           - proj_data_out_info.get_scanner_ptr()->get_inner_ring_radius())
      > 1)
    {
      error("interpolate_projdata needs both projection to be of a scanner with the same ring radius");
    }

  // handle BlocksOnCylindrical interpolation manually
  if (proj_data_in_info.get_scanner_sptr()->get_scanner_geometry() != "Cylindrical")
    return interpolate_blocks_on_cylindrical_projdata(proj_data_out, proj_data_in, remove_interleaving);

  // initialise interpolator
  BSpline::BSplinesRegularGrid<3, float, float> proj_data_interpolator(these_types);
  for (int k = proj_data_out_info.get_min_tof_pos_num(); k <= proj_data_out_info.get_max_tof_pos_num(); ++k)
    {
      SegmentBySinogram<float> segment
          = remove_interleaving ? make_non_interleaved_segment(make_non_interleaved_proj_data_info(proj_data_in_info),
                                                               proj_data_in.get_segment_by_sinogram(0, k))
                                : proj_data_in.get_segment_by_sinogram(0, k);

      // for Cylindrical, spacing is regular in all directions, which makes mapping trivial
      std::function<BasicCoordinate<3, double>(const BasicCoordinate<3, int>&)> index_converter;
      // especially in view direction, extending by 5 leads to much smaller artifacts
      proj_data_interpolator.set_coef(extend_segment(segment, 5, 5, 5));

      BasicCoordinate<3, double> offset, step;
      // out_index * step + offset = in_index
      const float in_sampling_m = proj_data_in_info.get_sampling_in_m(Bin(0, 0, 0, 0));
      const float out_sampling_m = proj_data_out_info.get_sampling_in_m(Bin(0, 0, 0, 0));
      // offset in 'in' index units
      offset[1] = (proj_data_out_info.get_m(Bin(0, 0, 0, 0)) - proj_data_in_info.get_m(Bin(0, 0, 0, 0))) / in_sampling_m;
      step[1] = out_sampling_m / in_sampling_m;

      const float in_sampling_phi = (proj_data_in_info.get_phi(Bin(0, 1, 0, 0)) - proj_data_in_info.get_phi(Bin(0, 0, 0, 0)))
                                    / (remove_interleaving ? 2 : 1);
      const float out_sampling_phi = proj_data_out_info.get_phi(Bin(0, 1, 0, 0)) - proj_data_out_info.get_phi(Bin(0, 0, 0, 0));
      offset[2] = (proj_data_out_info.get_phi(Bin(0, 0, 0, 0)) - proj_data_in_info.get_phi(Bin(0, 0, 0, 0))) / in_sampling_phi;
      step[2] = out_sampling_phi / in_sampling_phi;

      const float in_sampling_s = proj_data_in_info.get_sampling_in_s(Bin(0, 0, 0, 0));
      const float out_sampling_s = proj_data_out_info.get_sampling_in_s(Bin(0, 0, 0, 0));
      offset[3] = (proj_data_out_info.get_s(Bin(0, 0, 0, 0)) - proj_data_in_info.get_s(Bin(0, 0, 0, 0))) / in_sampling_s;
      step[3] = out_sampling_s / in_sampling_s;

      // define a function to translate indices in the output proj data to indices in input proj data
      index_converter
          = [&proj_data_out_info, offset, step](const BasicCoordinate<3, int>& index_out) -> BasicCoordinate<3, double> {
        // translate to indices in input proj data
        BasicCoordinate<3, double> index_in;
        for (auto dim = 1; dim <= 3; dim++)
          index_in[dim] = index_out[dim] * step[dim] + offset[dim];

        return index_in;
      };

      SegmentBySinogram<float> sino_3D_out = proj_data_out.get_empty_segment_by_sinogram(0, false, k);
      sample_function_using_index_converter(sino_3D_out, proj_data_interpolator, index_converter);

      if (proj_data_out.set_segment(sino_3D_out) == Succeeded::no)
        return Succeeded::no;
    }
  return Succeeded::yes;
}

//! This function interpolates BlocksOnCylindrical proj data taking bucket intersections and gaps into account.
/*! The above proj data interpolation function works well for cylindrical scanners where there are no large discontinuities.
For BlocksOnCylindrical scanners, the sudden change of angle from one bucket to the next and the gaps between blocks and buckets
lead to interpolation artifacts if not taken into account. Therefore, this function does the interpolation in physical space
rather than directly on the proj data bin values. For each bin in proj_data_out (the full size proj data), we find the four
closest LORs in the downsampled proj_data_in. These are then weighted using bilinear interpolation based on the crystal positions
of the two endpoints of the LOR.
*/
Succeeded
interpolate_blocks_on_cylindrical_projdata(ProjData& proj_data_out, const ProjData& proj_data_in, bool remove_interleaving)
{
  const ProjDataInfo& proj_data_in_info = *proj_data_in.get_proj_data_info_sptr();
  const ProjDataInfo& proj_data_out_info = *proj_data_out.get_proj_data_info_sptr();

  auto m_offset = proj_data_in_info.get_m(Bin(0, 0, 0, 0));
  auto m_sampling = proj_data_in_info.get_sampling_in_m(Bin(0, 0, 0, 0));

  for (int k = proj_data_out_info.get_min_tof_pos_num(); k <= proj_data_out_info.get_max_tof_pos_num(); ++k)
    {
      SegmentBySinogram<float> segment
          = remove_interleaving ? make_non_interleaved_segment(make_non_interleaved_proj_data_info(proj_data_in_info),
                                                               proj_data_in.get_segment_by_sinogram(0, k))
                                : proj_data_in.get_segment_by_sinogram(0, k);
      SegmentBySinogram<float> sino_3D_out = proj_data_out.get_empty_segment_by_sinogram(0, false, k);

      BasicCoordinate<3, int> min_out, max_out;
      IndexRange<3> out_range = sino_3D_out.get_index_range();
      if (!out_range.get_regular_range(min_out, max_out))
        warning("Output must be regular range!");

      // confirm that proj_data_in has equidistant sampling in m
      for (auto axial_pos = proj_data_in_info.get_min_axial_pos_num(0); axial_pos <= proj_data_in_info.get_max_axial_pos_num(0);
           axial_pos++)
        {
          if (abs(m_sampling - proj_data_in_info.get_sampling_in_m(Bin(0, 0, axial_pos, 0))) > 1E-4)
            error("input projdata to interpolate_projdata are not equidistantly sampled in m.");
        }

      BasicCoordinate<3, int> index_out;
      for (index_out[1] = min_out[1]; index_out[1] <= max_out[1]; ++index_out[1])
        {
          for (index_out[2] = min_out[2]; index_out[2] <= max_out[2]; ++index_out[2])
            {
              for (index_out[3] = min_out[3]; index_out[3] <= max_out[3]; ++index_out[3])
                {
                  // translate index on output to coordinate
                  auto bin
                = Bin(0 /* segment */, index_out[2] /* view */, 
                index_out[1] /* axial pos */, index_out[3] /* tangential pos
                */);
                  auto out_m = proj_data_out_info.get_m(bin);
                  double axial_idx = (out_m - m_offset) / m_sampling;
                  int axial_floor = std::floor(axial_idx);
                  int axial_ceil = std::ceil(axial_idx);
                  if (axial_floor == axial_ceil)
                    {
                      if (axial_floor == 0)
                        axial_ceil++;
                      else
                        axial_floor--;
                    }

                  // find the two crystals for this bin and on which buckets (modules) they are
                  int det1_num_out, det2_num_out;
                  const auto proj_data_out_info_ptr = dynamic_cast<const ProjDataInfoGenericNoArcCorr*>(&proj_data_out_info);
                  proj_data_out_info_ptr->get_det_num_pair_for_view_tangential_pos_num(det1_num_out,
                                                                                       det2_num_out,
                                                                                       index_out[2], /*view*/
                                                                                       index_out[3] /* tangential pos */);
                  const int dets_per_module_out = proj_data_out_info.get_scanner_sptr()->get_num_transaxial_crystals_per_bucket();
                  const int det1_module = det1_num_out / dets_per_module_out;
                  const int det2_module = det2_num_out / dets_per_module_out;

                  // translate the crystal position on each module from the full size scanner to the downsampled scanner
                  const auto proj_data_in_info_ptr = dynamic_cast<const ProjDataInfoGenericNoArcCorr*>(&proj_data_in_info);
                  const int dets_per_module_in
                      = proj_data_in_info_ptr->get_scanner_sptr()->get_num_transaxial_crystals_per_bucket();
                  const int crystal1_out_module_idx = det1_num_out % dets_per_module_out;
                  const double crystal1_out_module_pos
                      = std::floor(static_cast<double>(crystal1_out_module_idx)
                                   / proj_data_out_info_ptr->get_scanner_sptr()->get_num_transaxial_crystals_per_block())
                            * proj_data_out_info_ptr->get_scanner_sptr()->get_transaxial_block_spacing()
                        + static_cast<double>(
                              crystal1_out_module_idx
                              % proj_data_out_info_ptr->get_scanner_sptr()->get_num_transaxial_crystals_per_block())
                              * proj_data_out_info_ptr->get_scanner_sptr()->get_transaxial_crystal_spacing();
                  const double crystal1_num_in
                      = det1_module * dets_per_module_in
                        + crystal1_out_module_pos / proj_data_in_info.get_scanner_sptr()->get_transaxial_crystal_spacing();
                  const int crystal2_out_module_idx = det2_num_out % dets_per_module_out;
                  const double crystal2_out_module_pos
                      = std::floor(static_cast<double>(crystal2_out_module_idx)
                                   / proj_data_out_info_ptr->get_scanner_sptr()->get_num_transaxial_crystals_per_block())
                            * proj_data_out_info_ptr->get_scanner_sptr()->get_transaxial_block_spacing()
                        + static_cast<double>(
                              crystal2_out_module_idx
                              % proj_data_out_info_ptr->get_scanner_sptr()->get_num_transaxial_crystals_per_block())
                              * proj_data_out_info_ptr->get_scanner_sptr()->get_transaxial_crystal_spacing();
                  const double crystal2_num_in
                      = det2_module * dets_per_module_in
                        + crystal2_out_module_pos / proj_data_in_info.get_scanner_sptr()->get_transaxial_crystal_spacing();
                  const auto crystal1_num_in_floor
                      = std::max(static_cast<int>(std::floor(crystal1_num_in)), det1_module * dets_per_module_in);
                  const auto crystal1_num_in_ceil
                      = std::min(static_cast<int>(std::ceil(crystal1_num_in)), (det1_module + 1) * dets_per_module_in - 1);
                  const auto crystal2_num_in_floor
                      = std::max(static_cast<int>(std::floor(crystal2_num_in)), det2_module * dets_per_module_in);
                  const auto crystal2_num_in_ceil
                      = std::min(static_cast<int>(std::ceil(crystal2_num_in)), (det2_module + 1) * dets_per_module_in - 1);

                  // translate to indices in input proj data
                  BasicCoordinate<3, int> index_in;

                  // in this case we can skip parts of the interpolation
                  if (crystal1_num_in_floor == crystal1_num_in_ceil)
                    {
                      if (crystal2_num_in_floor == crystal2_num_in_ceil)
                        {
                          int one_view, one_tang;
                          proj_data_in_info_ptr->get_view_tangential_pos_num_for_det_num_pair(
                              one_view, one_tang, crystal1_num_in_floor, crystal2_num_in_floor);
                          one_tang = std::min(std::max(proj_data_in_info_ptr->get_min_tangential_pos_num(), one_tang),
                                              proj_data_in_info_ptr->get_max_tangential_pos_num());

                          index_in[1] = std::max(axial_floor, proj_data_in_info_ptr->get_min_axial_pos_num(0));
                          index_in[2] = one_view;
                          index_in[3] = one_tang;
                          sino_3D_out[index_out] += segment[index_in] * (axial_ceil - axial_idx);

                          index_in[1] = std::min(axial_ceil, proj_data_in_info_ptr->get_max_axial_pos_num(0));
                          sino_3D_out[index_out] += segment[index_in] * (axial_idx - axial_floor);
                        }
                      else
                        {
                          int ff_view, fc_view;
                          int ff_tang, fc_tang;
                          proj_data_in_info_ptr->get_view_tangential_pos_num_for_det_num_pair(
                              ff_view, ff_tang, crystal1_num_in_floor, crystal2_num_in_floor);
                          proj_data_in_info_ptr->get_view_tangential_pos_num_for_det_num_pair(
                              fc_view, fc_tang, crystal1_num_in_floor, crystal2_num_in_ceil);

                          ff_tang = std::min(std::max(proj_data_in_info_ptr->get_min_tangential_pos_num(), ff_tang),
                                             proj_data_in_info_ptr->get_max_tangential_pos_num());
                          fc_tang = std::min(std::max(proj_data_in_info_ptr->get_min_tangential_pos_num(), fc_tang),
                                             proj_data_in_info_ptr->get_max_tangential_pos_num());

                          index_in[1] = std::max(axial_floor, proj_data_in_info_ptr->get_min_axial_pos_num(0));
                          index_in[2] = ff_view;
                          index_in[3] = ff_tang;
                          sino_3D_out[index_out]
                              += segment[index_in] * (axial_ceil - axial_idx) * (crystal2_num_in_ceil - crystal2_num_in);
                          index_in[2] = fc_view;
                          index_in[3] = fc_tang;
                          sino_3D_out[index_out]
                              += segment[index_in] * (axial_ceil - axial_idx) * (crystal2_num_in - crystal2_num_in_floor);
                          index_in[1] = std::min(axial_ceil, proj_data_in_info_ptr->get_max_axial_pos_num(0));
                          sino_3D_out[index_out]
                              += segment[index_in] * (axial_idx - axial_floor) * (crystal2_num_in - crystal2_num_in_floor);
                          index_in[2] = ff_view;
                          index_in[3] = ff_tang;
                          sino_3D_out[index_out]
                              += segment[index_in] * (axial_idx - axial_floor) * (crystal2_num_in_ceil - crystal2_num_in);
                        }
                    }
                  else if (crystal2_num_in_floor == crystal2_num_in_ceil)
                    {
                      int ff_view, cf_view;
                      int ff_tang, cf_tang;
                      proj_data_in_info_ptr->get_view_tangential_pos_num_for_det_num_pair(
                          ff_view, ff_tang, crystal1_num_in_floor, crystal2_num_in_floor);
                      proj_data_in_info_ptr->get_view_tangential_pos_num_for_det_num_pair(
                          cf_view, cf_tang, crystal1_num_in_ceil, crystal2_num_in_floor);

                      ff_tang = std::min(std::max(proj_data_in_info_ptr->get_min_tangential_pos_num(), ff_tang),
                                         proj_data_in_info_ptr->get_max_tangential_pos_num());
                      cf_tang = std::min(std::max(proj_data_in_info_ptr->get_min_tangential_pos_num(), cf_tang),
                                         proj_data_in_info_ptr->get_max_tangential_pos_num());

                      index_in[1] = std::max(axial_floor, proj_data_in_info_ptr->get_min_axial_pos_num(0));
                      index_in[2] = ff_view;
                      index_in[3] = ff_tang;
                      sino_3D_out[index_out]
                          += segment[index_in] * (axial_ceil - axial_idx) * (crystal1_num_in_ceil - crystal1_num_in);
                      index_in[2] = cf_view;
                      index_in[3] = cf_tang;
                      sino_3D_out[index_out]
                          += segment[index_in] * (axial_ceil - axial_idx) * (crystal1_num_in - crystal1_num_in_floor);
                      index_in[1] = std::min(axial_ceil, proj_data_in_info_ptr->get_max_axial_pos_num(0));
                      sino_3D_out[index_out]
                          += segment[index_in] * (axial_idx - axial_floor) * (crystal1_num_in - crystal1_num_in_floor);
                      index_in[2] = ff_view;
                      index_in[3] = ff_tang;
                      sino_3D_out[index_out]
                          += segment[index_in] * (axial_idx - axial_floor) * (crystal1_num_in_ceil - crystal1_num_in);
                    }
                  else // in this case we need to do a trilinear interpolation
                    {
                      int ff_view, fc_view, cf_view, cc_view;
                      int ff_tang, fc_tang, cf_tang, cc_tang;
                      proj_data_in_info_ptr->get_view_tangential_pos_num_for_det_num_pair(
                          ff_view, ff_tang, crystal1_num_in_floor, crystal2_num_in_floor);
                      proj_data_in_info_ptr->get_view_tangential_pos_num_for_det_num_pair(
                          fc_view, fc_tang, crystal1_num_in_floor, crystal2_num_in_ceil);
                      proj_data_in_info_ptr->get_view_tangential_pos_num_for_det_num_pair(
                          cf_view, cf_tang, crystal1_num_in_ceil, crystal2_num_in_floor);
                      proj_data_in_info_ptr->get_view_tangential_pos_num_for_det_num_pair(
                          cc_view, cc_tang, crystal1_num_in_ceil, crystal2_num_in_ceil);

                      // TODO: why can we get positions out that are not even in the proj data?!
                      ff_tang = std::min(std::max(proj_data_in_info_ptr->get_min_tangential_pos_num(), ff_tang),
                                         proj_data_in_info_ptr->get_max_tangential_pos_num());
                      fc_tang = std::min(std::max(proj_data_in_info_ptr->get_min_tangential_pos_num(), fc_tang),
                                         proj_data_in_info_ptr->get_max_tangential_pos_num());
                      cf_tang = std::min(std::max(proj_data_in_info_ptr->get_min_tangential_pos_num(), cf_tang),
                                         proj_data_in_info_ptr->get_max_tangential_pos_num());
                      cc_tang = std::min(std::max(proj_data_in_info_ptr->get_min_tangential_pos_num(), cc_tang),
                                         proj_data_in_info_ptr->get_max_tangential_pos_num());

                      index_in[1] = std::max(axial_floor, proj_data_in_info_ptr->get_min_axial_pos_num(0));
                      index_in[2] = ff_view;
                      index_in[3] = ff_tang;
                      sino_3D_out[index_out] += segment[index_in] * (axial_ceil - axial_idx)
                                                * (crystal1_num_in_ceil - crystal1_num_in)
                                                * (crystal2_num_in_ceil - crystal2_num_in);
                      index_in[2] = fc_view;
                      index_in[3] = fc_tang;
                      sino_3D_out[index_out] += segment[index_in] * (axial_ceil - axial_idx)
                                                * (crystal1_num_in_ceil - crystal1_num_in)
                                                * (crystal2_num_in - crystal2_num_in_floor);
                      index_in[2] = cc_view;
                      index_in[3] = cc_tang;
                      sino_3D_out[index_out] += segment[index_in] * (axial_ceil - axial_idx)
                                                * (crystal1_num_in - crystal1_num_in_floor)
                                                * (crystal2_num_in - crystal2_num_in_floor);
                      index_in[2] = cf_view;
                      index_in[3] = cf_tang;
                      sino_3D_out[index_out] += segment[index_in] * (axial_ceil - axial_idx)
                                                * (crystal1_num_in - crystal1_num_in_floor)
                                                * (crystal2_num_in_ceil - crystal2_num_in);

                      index_in[1] = std::min(axial_ceil, proj_data_in_info_ptr->get_max_axial_pos_num(0));
                      index_in[2] = ff_view;
                      index_in[3] = ff_tang;
                      sino_3D_out[index_out] += segment[index_in] * (axial_idx - axial_floor)
                                                * (crystal1_num_in_ceil - crystal1_num_in)
                                                * (crystal2_num_in_ceil - crystal2_num_in);
                      index_in[2] = fc_view;
                      index_in[3] = fc_tang;
                      sino_3D_out[index_out] += segment[index_in] * (axial_idx - axial_floor)
                                                * (crystal1_num_in_ceil - crystal1_num_in)
                                                * (crystal2_num_in - crystal2_num_in_floor);
                      index_in[2] = cc_view;
                      index_in[3] = cc_tang;
                      sino_3D_out[index_out] += segment[index_in] * (axial_idx - axial_floor)
                                                * (crystal1_num_in - crystal1_num_in_floor)
                                                * (crystal2_num_in - crystal2_num_in_floor);
                      index_in[2] = cf_view;
                      index_in[3] = cf_tang;
                      sino_3D_out[index_out] += segment[index_in] * (axial_idx - axial_floor)
                                                * (crystal1_num_in - crystal1_num_in_floor)
                                                * (crystal2_num_in_ceil - crystal2_num_in);
                    }
                }
            }
        }
      if (proj_data_out.set_segment(sino_3D_out) == Succeeded::no)
        return Succeeded::no;
    }
  return Succeeded::yes;
}

// Returns a copy of `other_segment` re-expressed in `target_segment_num`'s own
// (axial, view, tangential) coordinate convention, via a detector-position swap.
// After this transform, `result[axial][view][tang]` and a segment with
// segment_num == target_segment_num can be compared index-for-index directly --
// no further view/tang mirroring needed anywhere downstream.
SegmentBySinogram<float>
make_swapped_segment(const SegmentBySinogram<float>& other_segment,
                     const ProjDataInfoCylindricalNoArcCorr& proj_data_info,
                     const int target_segment_num,
                     const int target_timing_pos)
{
  auto result = proj_data_info.get_empty_segment_by_sinogram(target_segment_num, false, target_timing_pos);

  for (int axial_pos = result.get_min_index(); axial_pos <= result.get_max_index(); ++axial_pos)
    for (int view = result.get_min_view_num(); view <= result.get_max_view_num(); ++view)
      for (int tang = result.get_min_tangential_pos_num(); tang <= result.get_max_tangential_pos_num(); ++tang)
        {
          const Bin bin(target_segment_num, view, axial_pos, tang);
          DetectionPositionPair<> det_pos_pair;
          proj_data_info.get_det_pos_pair_for_bin(det_pos_pair, bin);
          const DetectionPositionPair<> swapped(det_pos_pair.pos2(), det_pos_pair.pos1(), det_pos_pair.timing_pos());

          Bin swapped_bin;
          if (proj_data_info.get_bin_for_det_pos_pair(swapped_bin, swapped) == Succeeded::no)
            {
              result[axial_pos][view][tang] = 0.0F;
              continue;
            }
          result[axial_pos][view][tang]
              = other_segment[swapped_bin.axial_pos_num()][swapped_bin.view_num()][swapped_bin.tangential_pos_num()];
        }
  return result;
}

Succeeded
interpolate_projdata_3d(ProjData& proj_data_out,
                        const ProjData& proj_data_in,
                        const BSpline::BSplineType& spline_type,
                        const bool remove_interleaving,
                        bool clean_up)
{
  const ProjDataInfo& proj_data_info_in = *proj_data_in.get_proj_data_info_sptr();
  const ProjDataInfo& proj_data_info_out = *proj_data_out.get_proj_data_info_sptr();

  shared_ptr<Scanner> scanner_sptr(new Scanner(*proj_data_info_in.get_scanner_sptr()));

  const auto proj_data_info_in_no_arc_corr_sptr
      = dynamic_pointer_cast<const ProjDataInfoCylindricalNoArcCorr>(proj_data_in.get_proj_data_info_sptr());
  if (!proj_data_info_in_no_arc_corr_sptr)
    error("Expected the in projection data info to be a ProjDataInfoCylindricalNoArcCorr.");

  scanner_sptr->set_num_detectors_per_ring(proj_data_info_out.get_scanner_sptr()->get_num_detectors_per_ring());
  scanner_sptr->set_max_num_non_arccorrected_bins(proj_data_info_out.get_scanner_sptr()->get_max_num_non_arccorrected_bins());
  scanner_sptr->set_default_bin_size(proj_data_info_out.get_scanner_sptr()->get_default_bin_size());
  scanner_sptr->set_default_num_arccorrected_bins(proj_data_info_out.get_scanner_sptr()->get_default_num_arccorrected_bins());
  scanner_sptr->set_up();
  auto proj_data_info_in_up_uptr = ProjDataInfo::construct_proj_data_info(scanner_sptr,
                                                                          1,
                                                                          (int)(proj_data_info_in.get_num_segments() / 2),
                                                                          proj_data_info_out.get_num_views(),
                                                                          proj_data_info_out.get_num_tangential_poss(),
                                                                          false,
                                                                          proj_data_info_in.get_tof_mash_factor());

  if (proj_data_info_in.get_scanner_sptr()->get_scanner_geometry() == "BlocksOnCylindrical")
    {
      // interpolate_axial_position(*projdata_out, *projdata_in_sptr);
      return Succeeded::no;
    }

  // check for the same ring radius
  // This is strictly speaking only necessary for non-arccorrected data, but
  // we leave it in for all cases.
  if (fabs(proj_data_info_in.get_scanner_sptr()->get_inner_ring_radius()
           - proj_data_info_out.get_scanner_sptr()->get_inner_ring_radius())
      > 1)
    {
      error("interpolate_projdata needs both projection to be of a scanner with the same ring radius");
    }

  // const std::size_t num_bins = proj_data_in_up_info_sptr->size_all();
  // const std::size_t bytes = num_bins * sizeof(float);
  // const std::size_t threshold_bytes = std::size_t(1) << 30;  // 1 GB, make this configurable

  // const bool store_in_memory = requested_store_in_memory && (bytes <= threshold_bytes);
  // if (requested_store_in_memory && bytes > threshold_bytes)
  //   warning(boost::format("Intermediate projdata would need %1% MB, exceeding the %2% MB in-memory threshold — falling back to
  //   disk.")
  //           % (bytes / (1024*1024)) % (threshold_bytes / (1024*1024)));

  {
    shared_ptr<ProjDataInfo> proj_data_info_in_up_sptr(std::move(proj_data_info_in_up_uptr));
    shared_ptr<ProjData> proj_data_in_up_sptr;

    if (clean_up)
      {
        proj_data_in_up_sptr = std::make_shared<ProjDataInterfile>(
            proj_data_in.get_exam_info_sptr(), proj_data_info_in_up_sptr, "tmp_in_up", std::ios::out);
      }
    else
      {
        proj_data_in_up_sptr = std::make_shared<ProjDataInMemory>(proj_data_in.get_exam_info_sptr(),
                                                                  proj_data_info_in_up_sptr,
                                                                  true); // I pressume 1 but we should check!
      }

    info("interpolate_projdata: Interpolating views and tangential positions ...");

    // these_types[1] = these_types[2] = these_types[3] = spline_type;
    // BSpline::BSplinesRegularGrid<3, float, float> proj_data_interpolator(these_types);

#ifdef STIR_OPENMP
#  if _OPENMP < 201107
#    pragma omp parallel for
#  else
#    pragma omp parallel for schedule(dynamic)
#  endif
#endif
    for (int i_tof_in = proj_data_in_up_sptr->get_min_tof_pos_num(); i_tof_in <= proj_data_in_up_sptr->get_max_tof_pos_num();
         ++i_tof_in)
      {
        for (int i_seg_in = proj_data_in_up_sptr->get_min_segment_num(); i_seg_in <= proj_data_in_up_sptr->get_max_segment_num();
             ++i_seg_in)
          {

            BasicCoordinate<3, BSpline::BSplineType> these_types;
            these_types[2] = these_types[3] = spline_type;

            info(boost::format("Now processing segment #: %1%, %2%") % i_seg_in % i_tof_in);
            // for Cylindrical, spacing is regular in all directions, which makes mapping trivial
            std::function<BasicCoordinate<3, double>(const BasicCoordinate<3, int>&)> index_converter;

            BasicCoordinate<3, double> offset, step;
            const float in_sampling_m = proj_data_info_in.get_sampling_in_m(Bin(0, 0, 0, 0));
            const float out_sampling_m = proj_data_info_in_up_sptr->get_sampling_in_m(Bin(0, 0, 0, 0));

            // offset in 'in' index units
            offset[1]
                = (proj_data_info_in_up_sptr->get_m(Bin(0, 0, 0, 0)) - proj_data_info_in.get_m(Bin(0, 0, 0, 0))) / in_sampling_m;
            step[1] = out_sampling_m / in_sampling_m;

            const float in_sampling_phi = (proj_data_info_in.get_phi(Bin(i_seg_in, 1, 0, 0 /*, i_tof_in*/))
                                           - proj_data_info_in.get_phi(Bin(i_seg_in, 0, 0, 0 /*, i_tof_in*/)))
                                          / (remove_interleaving ? 2 : 1);
            const float in_up_sampling_phi = proj_data_info_in_up_sptr->get_phi(Bin(i_seg_in, 1, 0, 0 /*, i_tof_in*/))
                                             - proj_data_info_in_up_sptr->get_phi(Bin(i_seg_in, 0, 0, 0 /*, i_tof_in*/));

            offset[2] = (proj_data_info_in_up_sptr->get_phi(Bin(i_seg_in, 0, 0, 0 /*, i_tof_in*/))
                         - proj_data_info_in.get_phi(Bin(i_seg_in, 0, 0, 0 /*, i_tof_in*/)))
                        / in_sampling_phi;
            step[2] = in_up_sampling_phi / in_sampling_phi;

            const float in_sampling_s = proj_data_info_in.get_sampling_in_s(Bin(i_seg_in, 0, 0, 0 /*, i_tof_in*/));
            const float in_up_sampling_s = proj_data_info_in_up_sptr->get_sampling_in_s(Bin(i_seg_in, 0, 0, 0 /*, i_tof_in*/));

            offset[3] = (proj_data_info_in_up_sptr->get_s(Bin(i_seg_in, 0, 0, 0 /*, i_tof_in*/))
                         - proj_data_info_in.get_s(Bin(i_seg_in, 0, 0, 0 /*, i_tof_in*/)))
                        / in_sampling_s;
            step[3] = in_up_sampling_s / in_sampling_s;

            // define a function to translate indices in the output proj data to indices in input proj data
            index_converter = [ptr = proj_data_info_in_up_sptr.get(), offset, step](
                                  const BasicCoordinate<3, int>& index_out) -> BasicCoordinate<3, double> {
              // translate to indices in input proj data
              BasicCoordinate<3, double> index_in;
              for (auto dim = 1; dim <= 3; dim++)
                index_in[dim] = index_out[dim] * step[dim] + offset[dim];

              return index_in;
            };

            auto segment = proj_data_in.get_segment_by_sinogram(i_seg_in, i_tof_in);
            // After 180 degrees the views continue in the opposite segment and TOF bin.
            auto swapped_opposite = make_swapped_segment(proj_data_in.get_segment_by_sinogram(-i_seg_in, -i_tof_in),
                                                         *proj_data_info_in_no_arc_corr_sptr,
                                                         i_seg_in,
                                                         i_tof_in);
            if (remove_interleaving)
              {
                const auto non_interleaved_info_sptr = make_non_interleaved_proj_data_info(proj_data_info_in);
                auto new_segment = make_non_interleaved_segment(non_interleaved_info_sptr, segment, &swapped_opposite);
                auto new_opposite = make_non_interleaved_segment(non_interleaved_info_sptr, swapped_opposite, &segment);
                segment = new_segment;
                swapped_opposite = new_opposite;
              }
            // views, axial, tangential
            const Array<3, float> extended3 = extend_segment(segment, 5, 0, 5, &swapped_opposite);

            if (segment.get_num_axial_poss() < bspline_min_samples(spline_type))
              {
                BSpline::BSplineType axial_type = spline_type;
                while (segment.get_num_axial_poss() < bspline_min_samples(axial_type) && axial_type != BSpline::near_n)
                  {
                    axial_type = bspline_step_down(axial_type);
                  }
                warning(
                    (boost::format(
                         "The axial support (%1%) for interpolation degree (%2%) was not sufficient. Switching to degree (%3%).")
                     % segment.get_num_axial_poss() % spline_type % axial_type)
                        .str());
                these_types[1] = axial_type;
              }
            else
              these_types[1] = spline_type;

            BSpline::BSplinesRegularGrid<3, float, float> proj_data_interpolator(these_types);
            proj_data_interpolator.set_coef(extended3);
            auto sino_3D_out = proj_data_info_in_up_sptr->get_empty_segment_by_sinogram(i_seg_in, false, i_tof_in);
            sample_function_using_index_converter(sino_3D_out, proj_data_interpolator, index_converter);
            if (proj_data_in_up_sptr->set_segment(sino_3D_out) == Succeeded::no)
              {
                warning(boost::format("We could not set the segment (%1%) in proj_data_in_up") % i_seg_in);
              }
          }
      }
  }

  info("interpolate_projdata: Finished interpolating views and tangential positions!");

  //! I don't think we need to re-read.
  const auto proj_data_in_up = ProjData::read_from_file("tmp_in_up.hs");
  const auto proj_data_info_in_up_sptr = proj_data_in_up->get_proj_data_info_sptr();

  const auto proj_data_info_out_no_arc_corr_sptr
      = dynamic_pointer_cast<const ProjDataInfoCylindricalNoArcCorr>(proj_data_out.get_proj_data_info_sptr());
  if (!proj_data_info_out_no_arc_corr_sptr)
    error("Expected the up-sampled projection data info to be a ProjDataInfoCylindricalNoArcCorr.");

  // const auto cloned_proj_data_info_in_up_sptr = proj_data_in_up->get_proj_data_info_sptr()->create_shared_clone();
  const auto proj_data_info_in_up_no_arc_corr_sptr
      = dynamic_pointer_cast<const ProjDataInfoCylindricalNoArcCorr>(proj_data_info_in_up_sptr);
  if (!proj_data_info_in_up_no_arc_corr_sptr)
    error("Expected the up-sampled projection data info to be a ProjDataInfoCylindricalNoArcCorr.");

  // Add two more rings, to have a wider space for the interpolation, this should depend to the type of interpolation
  IndexRange4D mich_index(0,
                          proj_data_info_in_up_sptr->get_scanner_sptr()->get_num_rings() - 1,
                          0,
                          proj_data_info_in_up_sptr->get_scanner_sptr()->get_num_rings() - 1,
                          0,
                          proj_data_info_out.get_scanner_sptr()->get_num_detectors_per_ring() - 1,
                          0,
                          proj_data_info_out.get_scanner_sptr()->get_num_detectors_per_ring() - 1);

  BasicCoordinate<4, BSpline::BSplineType> these_types_4;
  // these_types_4[1] = these_types_4[2] = these_types_4[3] = these_types_4[4] = spline_type;
  these_types_4[1] = these_types_4[2] = spline_type;     // r1, r2 — interpolate
  these_types_4[3] = these_types_4[4] = BSpline::near_n; // c1, c2 — just snap

  const int num_rings_in = proj_data_info_in_up_no_arc_corr_sptr->get_scanner_sptr()->get_num_rings();
  const int num_rings_out = proj_data_info_out_no_arc_corr_sptr->get_scanner_sptr()->get_num_rings();
  const double ring_ratio = proj_data_info_out_no_arc_corr_sptr->get_ring_spacing()
                            / proj_data_info_in_up_no_arc_corr_sptr->get_ring_spacing(); // 0.4/2 = 0.2

  info("interpolate_projdata: Creating michelogram for 3D interpolation ...");
  for (int i_tof_in = proj_data_info_in_up_sptr->get_min_tof_pos_num();
       i_tof_in <= proj_data_info_in_up_sptr->get_max_tof_pos_num();
       ++i_tof_in)
    {
      const int cur_tof = i_tof_in;

      // Create the 4D Michelogram R1.R1.D1.D2
      Array<4, float> downsampled_array_4d(mich_index);
      downsampled_array_4d.fill(0.0);

#ifdef STIR_OPENMP
#  pragma omp parallel for schedule(dynamic) // collapse(3)
#endif
      for (int i_seg = proj_data_info_in_up_sptr->get_min_segment_num();
           i_seg <= proj_data_info_in_up_sptr->get_max_segment_num();
           ++i_seg)
        {
          int min_axial_pos = proj_data_info_in_up_sptr->get_min_axial_pos_num(i_seg);
          int max_axial_pos = proj_data_info_in_up_sptr->get_max_axial_pos_num(i_seg);

          //             info( std::string("interpolate_projdata: Processing segment:") << i_seg );
          info(boost::format("interpolate_projdata: Processing segment: %1%, %2%") % i_seg % cur_tof);

          SegmentBySinogram<float> sino3D = proj_data_in_up->get_segment_by_sinogram(i_seg, cur_tof);

          for (int i_axial = min_axial_pos; i_axial <= max_axial_pos; ++i_axial)
            {
              ProjDataInfoCylindrical::RingNumPairs ring_pairs
                  = proj_data_info_in_up_no_arc_corr_sptr->get_all_ring_pairs_for_segment_axial_pos_num(i_seg, i_axial);
              if (ring_pairs.size() == 0)
                {
                  warning(boost::format("zero number of ring pairs for segment %1%, axial %2%") % i_seg, i_axial);
                  continue;
                }
              // int r1, r2;
              // proj_data_info_in_up_no_arc_corr_sptr->get_ring_pair_for_segment_axial_pos_num(r1, r2, i_seg, i_axial);
              // std::cout << r1 << " " << r2 << " " <<  ring_pairs[0].first << " "<< ring_pairs[0].second << std::endl;
              // For the view and tangential position we have to use the finer template, as otherwise we might run
              // into problems with the downsampled.
              for (int i_view = proj_data_info_in_up_no_arc_corr_sptr->get_min_view_num();
                   i_view <= proj_data_info_in_up_no_arc_corr_sptr->get_max_view_num();
                   ++i_view)
                {
                  for (int i_tang = proj_data_info_in_up_no_arc_corr_sptr->get_min_tangential_pos_num();
                       i_tang <= proj_data_info_in_up_no_arc_corr_sptr->get_max_tangential_pos_num();
                       ++i_tang)
                    {
                      int c1, c2;
                      proj_data_info_in_up_no_arc_corr_sptr->get_det_num_pair_for_view_tangential_pos_num(c1, c2, i_view, i_tang);

                      for (size_t i_ring_pair = 0; i_ring_pair < ring_pairs.size(); ++i_ring_pair)
                        {
                          if (ring_pairs[i_ring_pair].first >= 0 && ring_pairs[i_ring_pair].second >= 0
                              && ring_pairs[i_ring_pair].first < proj_data_info_in_up_sptr->get_scanner_sptr()->get_num_rings()
                              && ring_pairs[i_ring_pair].second < proj_data_info_in_up_sptr->get_scanner_sptr()->get_num_rings())
                            downsampled_array_4d[ring_pairs[i_ring_pair].first][ring_pairs[i_ring_pair].second][c1][c2]
                                = sino3D[i_axial][i_view][i_tang];
                        }
                      // downsampled_array_4d[r1][r2][c1][c2] = sino3D[i_axial][i_view][i_tang];
                    }
                }
            }
        }

      BSpline::BSplinesRegularGrid<4, float, float> mich_data_interpolator(these_types_4);
      mich_data_interpolator.set_coef(downsampled_array_4d);

      info(boost::format("interpolate_projdata: Finished creating michelogram for TOF position %1%!") % cur_tof);

#ifdef STIR_OPENMP
#  pragma omp parallel for schedule(dynamic)
#endif
      for (int i_seg = proj_data_info_out_no_arc_corr_sptr->get_min_segment_num();
           i_seg <= proj_data_info_out_no_arc_corr_sptr->get_max_segment_num();
           ++i_seg)
        {
          int min_axial_pos = proj_data_info_out_no_arc_corr_sptr->get_min_axial_pos_num(i_seg);
          int max_axial_pos = proj_data_info_out_no_arc_corr_sptr->get_max_axial_pos_num(i_seg);
          auto _sino3D = proj_data_info_out_no_arc_corr_sptr->get_empty_segment_by_sinogram(i_seg, false, cur_tof);
          info(boost::format("interpolate_projdata: Interpolating michelogram, segment: %1%") % i_seg);

          for (int i_view = proj_data_info_out_no_arc_corr_sptr->get_min_view_num();
               i_view <= proj_data_info_out_no_arc_corr_sptr->get_max_view_num();
               ++i_view)
            {

              for (int i_tang = proj_data_info_out_no_arc_corr_sptr->get_min_tangential_pos_num();
                   i_tang <= proj_data_info_out_no_arc_corr_sptr->get_max_tangential_pos_num();
                   ++i_tang)
                {

                  int d1, d2;
                  proj_data_info_out_no_arc_corr_sptr->get_det_num_pair_for_view_tangential_pos_num(d1,
                                                                                                    d2,
                                                                                                    i_view, /*view*/
                                                                                                    i_tang /* tangential pos */);

                  for (int i_axial = min_axial_pos; i_axial <= max_axial_pos; ++i_axial)
                    {
                      // std::cout << i_axial << " " << i_view << " " << i_tang << std::endl;
                      float value = 0.0;
                      // int dr1, dr2;
                      // proj_data_info_out_no_arc_corr_sptr->get_ring_pair_for_segment_axial_pos_num(dr1, dr2, i_seg, i_axial);
                      ProjDataInfoCylindrical::RingNumPairs ring_pairs
                          = proj_data_info_out_no_arc_corr_sptr->get_all_ring_pairs_for_segment_axial_pos_num(i_seg, i_axial);
                      // if(dr1 != ring_pairs[0].first || dr2 != ring_pairs[0].second)
                      //   std::cout << ring_pairs.size() << ": " << dr1 << " " << dr2 << " " <<  ring_pairs[0].first << " "<<
                      //   ring_pairs[0].second << std::endl;
                      for (size_t i_ring_pair = 0; i_ring_pair < ring_pairs.size(); ++i_ring_pair)
                        {
                          // std::cout <<ring_pair.first << " " << ring_pair.second << std::endl;
                          const double r1 = (ring_pairs[i_ring_pair].first - (num_rings_out - 1) * 0.5) * ring_ratio
                                            + (num_rings_in - 1) * 0.5;
                          const double r2 = (ring_pairs[i_ring_pair].second - (num_rings_out - 1) * 0.5) * ring_ratio
                                            + (num_rings_in - 1) * 0.5;
                          BasicCoordinate<4, double> pos = make_coordinate(r1, r2, (double)(d1), (double)(d2));
                          value += mich_data_interpolator(pos); // * norm_seg[cur_slice][cur_phi * mh_normsino.numray +
                        }
                      value /= static_cast<float>(ring_pairs.size());
                      _sino3D[i_axial][i_view][i_tang] = value;
                    }
                }
            }
          if (proj_data_out.set_segment(_sino3D) == Succeeded::no)
            error("set_segment_failed");
        }
    }
  info("interpolate_projdata: Finished michelogram interpolation!");
  if (clean_up)
    {
      info("Cleaning up tmp_in_up");
      std::remove("tmp_in_up.hs");
      std::remove("tmp_in_up.s");
    }

  return Succeeded::yes;
}

END_NAMESPACE_STIR
