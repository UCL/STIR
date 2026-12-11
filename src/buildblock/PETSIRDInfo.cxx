/*
    Copyright 2025,2026, University Medical Center Groningen
    Copyright 2025, MGH / HST A. Martinos Center for Biomedical Imaging

    SPDX-License-Identifier: Apache-2.0
    See STIR/LICENSE.txt for details
*/
/*!

\file
\ingroup listmode
\brief implementation of class stir::CListModeDataPETSIRD

\author Nikos Efthimiou
*/

#include "stir/PETSIRDInfo.h"
#include "stir/detail/PETSIRDInfo_helpers.h"

#include "stir/round.h"
#include "stir/info.h"
#include "stir/warning.h"
#include "stir/format.h"

// TODO remove
#include <iostream>
#include "stir/stream.h"

#ifdef STIR_ENABLE_EXPERIMENTAL
#  include "stir_experimental/motion/RigidObject3DTransformation.h"
#endif

#include "petsird_helpers.h"
#include "petsird_helpers/create.h"
#include "petsird_helpers/geometry.h"

#include "petsird/binary/protocols.h"
#include "petsird/hdf5/protocols.h"
#include <cmath>
#include <array>

START_NAMESPACE_STIR

template <class A, class B>
static float
dot(const A& a, const B& b)
{
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

template <typename T>
static float
my_norm(const T& a)
{
  // can't use xt::linalg::norm yet because of linking error with blas/lapack
  return std::sqrt(dot(a, a)); // xt::linalg::norm(a) };
}

using xt::linalg::cross;

void
PETSIRDInfo::figure_out_scanner_blocks_and_rotation_axis(std::set<float>& unique_dim1_values,
                                                         std::set<float>& unique_dim2_values,
                                                         std::set<float>& unique_dim3_values,
                                                         float& radius,
                                                         int& radius_index,
                                                         int& rotation_axis)

{
  auto insertTranslations = [&](const petsird::RigidTransformation& trans) {
    unique_dim1_values.insert(trans.matrix.at(0, 3));
    unique_dim2_values.insert(trans.matrix.at(1, 3));
    unique_dim3_values.insert(trans.matrix.at(2, 3));
  };

  auto extractRotationMatrix = [](const petsird::RigidTransformation& trans) -> matrix::Mat3 {
    matrix::Mat3 R;
    for (int i = 0; i < 3; ++i)
      for (int j = 0; j < 3; ++j)
        R[i][j] = trans.matrix.at(i, j);
    return R;
    // skew = matrix::subtract(R, matrix::transpose(R));
    // auto rot = matrix::getAxisFromSkew(skew);
  };

  std::array<std::array<float, 3>, 3> skew;
  int detected_axis = -1;

  const auto& replicated_module_list = get_petsird_scanner_info().scanner_geometry.replicated_modules;
  for (const auto& rep_module : replicated_module_list)
    for (const auto& mod_trans : rep_module.transforms)
      {
        insertTranslations(mod_trans);
        matrix::Mat3 R = extractRotationMatrix(mod_trans);
        skew = matrix::subtract(R, matrix::transpose(R));
        auto axis_vec = matrix::getAxisFromSkew(skew);

        int current_axis = -1;
        for (int i = 0; i < 3; ++i)
          {
            if (std::abs(axis_vec[i]) > 1e-6f)
              {
                if (current_axis != -1)
                  {
                    warning("Rotation involves multiple axis components. Possibly non-pure rotation.");
                    rotation_axis = -1; // Sentinel for mixed axes
                    return;
                  }
                current_axis = i;
              }
          }

        if (current_axis >= 0)
          {
            if (detected_axis == -1)
              detected_axis = current_axis;
            else if (detected_axis != current_axis)
              warning("Inconsistent rotation axis detected between modules.");
          }
      }
  info(format("Rotation axis of blocks inferred as axis index {}", detected_axis));

  rotation_axis = detected_axis;

  for (const auto& rep_module : replicated_module_list)
    {
      std::vector<petsird::Coordinate> mod_ADPs;
      this->centre = petsird::Coordinate({ 0.F, 0.F, 0.F });
      const auto num_modules{ rep_module.transforms.size() };
      mod_ADPs.reserve(num_modules);
      axis_direction.c[rotation_axis] = 1.F;
      for (const auto& mod_trans : rep_module.transforms)
        {
          const auto ADP{ petsird_helpers::geometry::mult_transforms_coord({ mod_trans }, { { 0.F, 0.F, 0.F } }) };
          mod_ADPs.push_back(ADP);
          centre.c += ADP.c;
        }
      centre.c = centre.c / static_cast<float>(num_modules);
      info(format("Centre at ({},{},{})", centre.c[0], centre.c[1], centre.c[2]));

      axial_poss.clear();
      angles.clear();
      petsird::Coordinate first_projection;
      bool first = true;
      for (auto ADP : mod_ADPs)
        {
          ADP.c -= centre.c;
          // info(format("ADP at ({},{},{})", ADP.c[0], ADP.c[1], ADP.c[2]));
          // find distance along scanner axis (from the centre)
          const float axial_pos{ dot(ADP.c, axis_direction.c) };
          axial_poss.push_back(axial_pos);
          // project ADP onto the scanner axis
          const auto projection{ ADP.c - axial_pos * axis_direction.c };

          if (first)
            {
              first = false;
              first_projection.c = projection;
              first_direction.c = first_projection.c / my_norm(first_projection.c);
              second_direction.c = cross(first_direction.c, axis_direction.c);
            }
          float angle{ std::atan2(dot(ADP.c, second_direction.c), dot(ADP.c, first_direction.c)) };
          if (angle < 0)
            angle += static_cast<float>(2 * _PI);
          angles.push_back(stir::round(1000.F * angle) / 1000.F);

          const float current{ my_norm(projection) };
          if (radius == 0.0f)
            {
              radius_index = 0;
              radius = current;
            }
          else if (std::abs(current - radius) > 1.f)
            {
              radius_index = -1;
              warning(format("Mixed radii detected {} vs {}. Consider checking for misaligned modules.", radius, current));
            }
        }
      // std::cerr << "\nANGLES: " << angles;
      // std::cerr << "\nAxial poss: " << axial_poss;
    }
}

void
PETSIRDInfo::figure_out_block_element_transformations(std::set<float>& unique_dim1_values,
                                                      std::set<float>& unique_dim2_values,
                                                      std::set<float>& unique_dim3_values)
{
  auto insert_translation = [&](const petsird::RigidTransformation& trans) {
    unique_dim1_values.insert(trans.matrix.at(0, 3));
    unique_dim2_values.insert(trans.matrix.at(1, 3));
    unique_dim3_values.insert(trans.matrix.at(2, 3));
  };

  for (const auto& rep_module : get_petsird_scanner_info().scanner_geometry.replicated_modules)
    {
      for (const auto& el_trans : rep_module.object.detecting_elements.transforms)
        {
          insert_translation(el_trans);
        }
    }
}

void
PETSIRDInfo::figure_out_block_angles(std::set<float>& unique_angle_modules, const int rot_axis)
{

  for (const auto angle : this->angles)
    {
      unique_angle_modules.insert(angle);
    }
}

PETSIRDInfo::PETSIRDInfo(shared_ptr<const petsird::Header> header_sptr, std::string scanner_geometry)
    : petsird_header_sptr(header_sptr),
      forced_geometry(scanner_geometry)
{

  if (!petsird_header_sptr)
    error("PETSIRDInfo: Null PETSIRD Header pointer provided.");

  const auto& geom = get_petsird_scanner_info().scanner_geometry;

  if (geom.replicated_modules.empty())
    error("PETSIRDInfo: scanner_geometry.replicated_modules is empty.");

  if (geom.replicated_modules[0].transforms.empty())
    error("PETSIRDInfo: replicated_modules[0].transforms is empty.");

  if (geom.replicated_modules[0].object.detecting_elements.transforms.empty())
    error("PETSIRDInfo: detecting_elements.transforms is empty (cannot infer element spacing/radius).");

  petsird::TypeOfModule type_of_module = get_petsird_scanner_info().scanner_geometry.replicated_modules.size() - 1;
  if (type_of_module > 0)
    {
      error("Multiple types of PETSIRD modules are not supported. Abort.");
    }

  const auto& tof_bin_edges = get_petsird_scanner_info().tof_bin_edges[type_of_module][type_of_module];
  info(format("Num. of TOF bins in PETSIRD {}", tof_bin_edges.NumberOfBins()));

  std::set<float> unique_tof_values;
  vector_utils::find_unique_values_2D(unique_tof_values, get_petsird_scanner_info().tof_resolution);
  //! TODO: Supports only single type of module
  numberOfModules = get_petsird_scanner_info().scanner_geometry.replicated_modules[0].NumberOfObjects();
  //! TODO: Supports only single type of module
  numberOfElementsIndices
      = get_petsird_scanner_info().scanner_geometry.replicated_modules[0].object.detecting_elements.NumberOfObjects();
  std::array<std::set<float>, 3> unique_dim_values;
  std::set<float> unique_tof_resolutions;

  int rotation_axis = -1;
  float radius = 0.f;
  int radius_indx = -1;
  figure_out_scanner_blocks_and_rotation_axis(
      unique_dim_values[0], unique_dim_values[1], unique_dim_values[2], radius, radius_indx, rotation_axis);
#if 1 // TODO remove
  {
    std::cout << "\nmodule unique locations";
    std::cout << "\ndim1: ";
    for (auto f : unique_dim_values[0])
      std::cout << f << ", ";
    std::cout << "\ndim2: ";
    for (auto f : unique_dim_values[1])
      std::cout << f << ", ";
    std::cout << "\ndim3: ";
    for (auto f : unique_dim_values[2])
      std::cout << f << ", ";
    std::cout << "\n";
  }
#endif
  if (rotation_axis == -1)
    is_cylindrical = false;

  petsird::ExpandedDetectionBin expanded_detection_bin{ 0, 0, 0 }; // Check the first element of the first module
  auto ADP = petsird_helpers::geometry::get_ADP(get_petsird_scanner_info(), type_of_module, expanded_detection_bin);

  // find intrinsic tilt
  float intrinsic_tilt = 0.f;
  if (rotation_axis == 2)
    intrinsic_tilt = std::atan2(ADP.c[0], -ADP.c[1]); // zero at x=0, y=-1
  else
    warning("Rotation axis is not along z. Intrinsic tilt not set.");

  // find DOI
  float average_doi = 0.0;
  {
    auto box = petsird_helpers::geometry::get_detecting_box(get_petsird_scanner_info(), type_of_module, expanded_detection_bin);
    petsird::Coordinate front{ { 0.F, 0.F, 0.F } };
    petsird::Coordinate back{ { 0.F, 0.F, 0.F } };
    for (int i = 0; i < 4; ++i)
      {
        front.c += box.corners[i].c;
        back.c += box.corners[i + 4].c;
      }
    front.c /= 4.F;
    back.c /= 4.F;

    const auto axis = back.c - front.c;
    const float crystal_length = my_norm(axis);
    if (crystal_length <= 0.F)
      error("PETSIRDInfo: Crystal has zero length.");

    const auto outward = axis / crystal_length;
    average_doi = dot(ADP.c - front.c, outward);
  }

  //! Determine the DOI based on material's typical values, if ADP was not helpful.
  if (average_doi == 0) // For older PETSIRD versions
    {
      warning("PETSIRDInfo was not able to deduce the average DOI. We will try to set some values based on the material of the "
              "module, if it exists (BGO, LSO and LYSO).");
      if (get_petsird_scanner_info().bulk_materials.size() > 0)
        {
          const std::string& material = get_petsird_scanner_info().bulk_materials[0].name;
          if (material.size() > 0)
            {
              average_doi = (material == "BGO") ? 5.0f : (material == "LSO" || material == "LYSO") ? 7.0f : 0.0f;
              if (average_doi == 0)
                warning(format("The material ({}) in the PETSIRD file is not in the recognized list (BGO, LSO, LYSO)", material));
            }
          else
            warning("The module material has not been set. The average DOI is set to zero!");
        }
    }

  info(format("Average depth of interaction is : {}", average_doi));
  // Convert the detected radius to the inner radius
  radius -= average_doi;
  info(format("(Inner) radius: {}", radius));

  std::set<float> unique_angle_modules;
  figure_out_block_angles(unique_angle_modules, rotation_axis);

  int num_transaxial_blocks = unique_angle_modules.size();
  info(format("I deduce that the scanner has {} transaxial number of blocks", num_transaxial_blocks));

  std::set<float> unique_elements_dim1_values, unique_elements_dim2_values, unique_elements_dim3_values;
  figure_out_block_element_transformations(unique_elements_dim1_values, unique_elements_dim2_values, unique_elements_dim3_values);

#if 1 // TODO remove
  {
    std::cout << "\nelement within module unique locations";
    std::cout << "\ndim1: ";
    for (auto f : unique_elements_dim1_values)
      std::cout << f << ", ";
    std::cout << "\ndim2: ";
    for (auto f : unique_elements_dim2_values)
      std::cout << f << ", ";
    std::cout << "\ndim3: ";
    for (auto f : unique_elements_dim3_values)
      std::cout << f << ", ";
    std::cout << "\n";
  }
#endif
  std::vector<float> block_angular_spacing;
  if (!vector_utils::get_spacing_uniform(block_angular_spacing, unique_angle_modules, 1e-2))
    {
      is_generic_geometry = true;
    }

  std::size_t group2 = 0, group3 = 0;
  {
    std::vector<CartesianCoordinate3D<float>> pet_sird_positions;

    for (uint32_t module = 0; module < 1; module++)
      {
        for (uint32_t elem = 0; elem < numberOfElementsIndices; elem++)
          {
            petsird::ExpandedDetectionBin expanded_detection_bin{ module, elem, 0 };
            auto ADP = petsird_helpers::geometry::get_ADP(get_petsird_scanner_info(), type_of_module, expanded_detection_bin);
            CartesianCoordinate3D<float> mean_coord;
            { // if STIR (z,y,x) -> PETSIRD (-y, -x, z) pheraps  the order below needs to be changed
              mean_coord.x() = +ADP.c[0];
              mean_coord.y() = +ADP.c[1];
              mean_coord.z() = +ADP.c[2];
            }
            // mean_coord.z() += this_scanner_sptr->get_axial_crystal_spacing() /
            //       save  mean pos into map
            pet_sird_positions.push_back(mean_coord);
          }
      }

    inferGroupSizes_dim2_dim3(pet_sird_positions, group2, group3);
  }

  std::vector<float> element_horizontal_spacing, element_vertical_spacing;
  std::set<float> unique_elements_horizontal_values, unique_elements_vertical_values;
  if (radius_indx == 0)
    {
      if (!vector_utils::get_spacing_uniform(element_horizontal_spacing, unique_elements_dim3_values))
        {
          is_generic_geometry = true;
        }
      if (!vector_utils::get_spacing_uniform(element_vertical_spacing, unique_elements_dim2_values))
        {
          is_generic_geometry = true;
        }
      unique_elements_horizontal_values = unique_elements_dim3_values;
      unique_elements_vertical_values = unique_elements_dim2_values;
    }
  else
    {
      //! TODO: Multiple radii handling
      error("Multiple radii handling not implemented yet.");
    }

#if 0
  {
    info("Printing TOF bin edges for validation (please make sure that the STIR TOF bin edges match the PETSIRD TOF bin edges):");
    for (size_t i = 0; i < tof_bin_edges.NumberOfBins(); ++i)
      {
        info(format("PETSIRD TOF bin edge {}: {}", i, tof_bin_edges.edges[i]), 2);
      }
  }
#endif

  bool has_tile_structure = group2 > 1 && group3 > 1 && (numberOfElementsIndices % (group2 * group3) == 0);
  info(format("Has tile structure: {}", has_tile_structure ? "yes" : "no"));

  if (has_tile_structure)
    {
      // GATE-style tiled PETSIRD
      blocks_per_bucket_transaxial = group2 > 1 ? unique_elements_vertical_values.size() / group2 : group2;
      info(format("blocks per bucket in transaxial direction = {}", blocks_per_bucket_transaxial));
      blocks_per_bucket_axial
          = group3 > 1 ? unique_elements_horizontal_values.size() / (numberOfElementsIndices / group3) : group3;
      info(format("blocks per bucket in axial direction =  {}", blocks_per_bucket_axial));
      num_axial_crystals_per_block = unique_elements_horizontal_values.size() / blocks_per_bucket_axial;
      num_trans_crystals_per_block = unique_elements_vertical_values.size() / blocks_per_bucket_transaxial;
    }
  else
    {
      // STIR-style flattened PETSIRD
      blocks_per_bucket_transaxial = 1;
      blocks_per_bucket_axial = 1;

      num_trans_crystals_per_block = unique_elements_vertical_values.size();
      num_axial_crystals_per_block = unique_elements_horizontal_values.size();

      warning("No within-block structure detected: falling back to 1 block per bucket.");
    }

  std::vector<float> block_axial_spacing;
  const bool uniform_block_axial_spacing
      = vector_utils::get_spacing_uniform(block_axial_spacing, unique_dim_values[rotation_axis]);
  if (block_axial_spacing.size() < 1)
    {
      // find block spacing by looking at first and last element.
      // However, this gives the centre, while we actually need the edge-to-edge size.
      // We will assume (roughly) equidistance spacing and use centre-to-centre / (N-1) * N
      // TODO use actual detector-element shape.
      // Note that the actual size might not matter if there's only 1 anyway.
      const auto num_elems = unique_elements_horizontal_values.size();
      if (num_elems <= 1)
        error("only 1 block with 1 elem in axial direction. Cannot cope with this yet");
      float begin = *std::next(unique_elements_horizontal_values.begin(), 0);
      float end = *std::next(unique_elements_horizontal_values.begin(), num_elems - 1);
      block_axial_spacing.push_back(std::abs(end - begin) * num_elems / (num_elems - 1));
    }

  info(format("I counted {} axial blocks with {} spacing {}",
              unique_dim_values[rotation_axis].size(),
              uniform_block_axial_spacing ? "uniform" : "non-uniform",
              block_axial_spacing[0]));
  // Check if the circle area is less than 5% different from the polygon
  float expected_circle_area = float(M_PI * radius * radius);
  float polygon_area
      = float(0.5f * unique_angle_modules.size() * radius * radius * std::sin(2.f * float(M_PI) / unique_angle_modules.size()));
  info(format("Circle area: {}, Polygon area: {}, percent {}",
              expected_circle_area,
              polygon_area,
              std::abs(expected_circle_area - polygon_area) / expected_circle_area));

  if (!uniform_block_axial_spacing || is_generic_geometry)
    error("PETSIRD code limitation: only 1 block per bucket etc right now");

  forced_geometry = "BlocksOnCylindrical";
  // TODO need to check on blocks spacing, so for now, never use cylindrical

  const auto num_rings{ unique_dim_values[rotation_axis].size() * unique_elements_horizontal_values.size() };
  // const float ring_distance { element_horizontal_spacing[0] };
  // compute an average ring-distance. This will (only) be used by STIR to set z-voxel-size.
  auto min_ = [](const auto& c) -> float { return *std::min_element(c.begin(), c.end()); };
  auto max_ = [](const auto& c) -> float { return *std::max_element(c.begin(), c.end()); };

  const float min_z{ min_(unique_dim_values[rotation_axis]) + min_(unique_elements_horizontal_values) };
  const float max_z{ max_(unique_dim_values[rotation_axis]) + max_(unique_elements_horizontal_values) };
  // TODO cope with 1 ring
  assert(num_rings > 1);
  const float ring_distance{ (max_z - min_z) / (num_rings - 1) };
  if (false) // std::abs(expected_circle_area - polygon_area) / expected_circle_area < 0.02f || forced_geometry == "cylindrical")
             // // This is the NeuroLF ratio.
    {
      info(format("PETSIRDInfo: The cylindrical area {} is more than 95% matching the polygon area {}. We will presume a "
                  "cylindrical configuration.",
                  expected_circle_area,
                  polygon_area));
      stir_scanner_sptr.reset(
          new Scanner(Scanner::User_defined_scanner,
                      std::string("PETSIRD_defined_scanner"),
                      /* num dets per ring */
                      (num_transaxial_blocks * unique_elements_vertical_values.size()),
                      num_rings,
                      /* number of non arccor bins */
                      (num_transaxial_blocks * unique_elements_vertical_values.size()) - 1,
                      /* number of maximum arccor bins */
                      (num_transaxial_blocks * unique_elements_vertical_values.size()) - 1,
                      /* inner ring radius */
                      radius,
                      average_doi,
                      ring_distance,
                      // bin_size_v
                      radius < 140 ? element_vertical_spacing[0] / 2 : element_vertical_spacing[0], // * 10.f,, // * 10.f,
                      intrinsic_tilt,
                      /*num_axial_blocks_per_bucket_v */
                      blocks_per_bucket_axial,
                      /*num_transaxial_blocks_per_bucket_v*/
                      blocks_per_bucket_transaxial,
                      /*num_axial_crystals_per_block_v*/
                      num_axial_crystals_per_block,
                      /*num_transaxial_crystals_per_block_v*/
                      num_trans_crystals_per_block,
                      /*num_axial_crystals_per_singles_unit_v*/
                      unique_elements_horizontal_values.size() / blocks_per_bucket_axial,
                      /*num_transaxial_crystals_per_singles_unit_v*/
                      unique_elements_vertical_values.size() / blocks_per_bucket_transaxial,
                      /*num_detector_layers_v*/
                      1,                                                           // num_detector_layers_v
                      get_petsird_scanner_info().energy_resolution_at_511.front(), // energy_resolution_v
                      511,                                                         // reference_energy_v
                      tof_bin_edges.NumberOfBins(),
                      (tof_bin_edges.edges[1] - tof_bin_edges.edges[0]) / speed_of_light_in_mm_per_ps_div2,
                      *unique_tof_values.begin() / speed_of_light_in_mm_per_ps_div2));
      is_cylindrical = true;
      is_generic_geometry = false;
      is_block_configuration = false;
    }
  else
    {
      const uint32_t forced_axial_buckets = unique_dim_values[rotation_axis].size();
      info("PETSIRDInfo: The cylindrical area is less than 95% matching the polygon area. We will predsume a non-cylindrical "
           "configuration.");
      stir_scanner_sptr.reset(
          new Scanner(Scanner::User_defined_scanner,
                      std::string("PETSIRD_defined_scanner"),
                      /* num dets per ring */
                      (num_transaxial_blocks * unique_elements_vertical_values.size()),
                      num_rings,
                      /* number of non arccor bins */
                      (num_transaxial_blocks * unique_elements_vertical_values.size()) - 1,
                      /* number of maximum arccor bins */
                      (num_transaxial_blocks * unique_elements_vertical_values.size()) - 1,
                      /* inner ring radius */
                      radius,
                      average_doi,
                      ring_distance,
                      // bin_size_v
                      radius < 140 ? element_vertical_spacing[0] / 2 : element_vertical_spacing[0], // * 10.f,
                      intrinsic_tilt,
                      /*num_axial_blocks_per_bucket_v */
                      forced_axial_buckets,
                      /*num_transaxial_blocks_per_bucket_v*/
                      1,
                      /*num_axial_crystals_per_block_v*/
                      blocks_per_bucket_axial * num_axial_crystals_per_block,
                      /*num_transaxial_crystals_per_block_v*/
                      blocks_per_bucket_transaxial * num_trans_crystals_per_block,
                      /*num_axial_crystals_per_singles_unit_v*/
                      unique_elements_horizontal_values.size() / blocks_per_bucket_axial,
                      /*num_transaxial_crystals_per_singles_unit_v*/
                      unique_elements_vertical_values.size() / blocks_per_bucket_transaxial,
                      /*num_detector_layers_v*/
                      1,                                                           // num_detector_layers_v
                      get_petsird_scanner_info().energy_resolution_at_511.front(), // energy_resolution_v
                      511,                                                         // reference_energy_v
                      tof_bin_edges.NumberOfBins(),
                      (tof_bin_edges.edges[1] - tof_bin_edges.edges[0]) / speed_of_light_in_mm_per_ps_div2,
                      *unique_tof_values.begin() / speed_of_light_in_mm_per_ps_div2,
                      "BlocksOnCylindrical", // scanner_geometry_v
                      (*std::next(unique_elements_horizontal_values.begin())
                       - *unique_elements_horizontal_values.begin()), // axial_crystal_spacing_v
                      (*std::next(unique_elements_vertical_values.begin())
                       - *unique_elements_vertical_values.begin()), // transaxial_crystal_spacing_v
                      block_axial_spacing[0], // axial_block_spacing_v TODO only correct if the spacing is uniform, and the
                                              // spacing within the block is uniform
                      (*std::next(unique_elements_vertical_values.begin()) - *unique_elements_vertical_values.begin())
                          * num_trans_crystals_per_block
                          * blocks_per_bucket_transaxial, // transaxial_block_spacing_v TODO only correct in same ccase as above
                      ""                                  // crystal_map_file_name_v
                      ));
      is_cylindrical = false;
      is_generic_geometry = false;
      is_block_configuration = true;
    }
  try
    {
      stir_scanner_sptr->set_up();
    }
  catch (const std::exception& e)
    {
      error(format("PETSIRD geometry inference ended up with the following incomplete/inconsistent scanner:\n{}\nBailing out.",
                   stir_scanner_sptr->parameter_info()));
    }

  /// Now let's create the PETSIRD - STIR geometry mapping
  petsird_to_stir = std::make_shared<PETSIRDToSTIRDetectorIndexMap>();
  stir_to_petsird = std::make_shared<STIRToPETSIRDDetectorIndexMap>();
#if 0 // unused
  petsird_map_sptr = std::make_shared<DetectorCoordinateMap::det_pos_to_coord_type>();
#endif

  // enum class InnerLoopDim
  //{
  //   Axial,
  //   Tangential,
  //   Radial
  // };
  //  InnerLoopDim inner_dim = InnerLoopDim::Tangential; // determined from your groupSize analysis

  // PRECOMPUTED from previous step:
  std::size_t groupSize
      = blocks_per_bucket_transaxial == 1 ? 1 : num_trans_crystals_per_block; // e.g. 5, or 1 if purely monotonic
  // extern InnerLoopDim inner_dim;         // Axial / Tangential / Radial

  // Don't need these anymore. Keeping for future reference.
  // const int num_ax = blocks_per_bucket_axial * num_axial_crystals_per_block;
  // const int num_tang = blocks_per_bucket_transaxial * num_trans_crystals_per_block;

  info(format("Tile size (groupSize) = {}", groupSize));

  // const uint32_t num_rings = static_cast<uint32_t>(stir_scanner_sptr->get_num_rings());
  // const uint32_t num_det = static_cast<uint32_t>(stir_scanner_sptr->get_num_detectors_per_ring());
  const uint32_t axial_blocks = static_cast<uint32_t>(stir_scanner_sptr->get_num_axial_blocks());
  const uint32_t trans_crys = static_cast<uint32_t>(stir_scanner_sptr->get_num_transaxial_crystals_per_block());
  const uint32_t axial_crys = static_cast<uint32_t>(stir_scanner_sptr->get_num_axial_crystals_per_block());
  // const uint32_t layers = static_cast<uint32_t>(stir_scanner_sptr->get_num_detector_layers());

  for (uint32_t module = 0; module < numberOfModules; ++module)
    for (uint32_t elem = 0; elem < numberOfElementsIndices; ++elem)
      {
        petsird::ExpandedDetectionBin bin{ module, elem, 0 };

        int tang_pos = 0, ax_pos = 0, rad_pos = 0;

        if (!has_tile_structure)
          {
            // -------- STIR-origin PETSIRD (flat) --------
            const uint32_t ax_mod = module % axial_blocks;
            const uint32_t tang_mod = module / axial_blocks;

            const uint32_t axial_in_block = elem % axial_crys;
            const uint32_t tmp = elem / axial_crys;
            uint32_t trans_in_block = (tmp % trans_crys);
#if 0
            // this version is necessary for the output of petsird_generator
            trans_in_block = trans_crys - 1 - trans_in_block;
#endif
            const uint32_t radial = tmp / trans_crys;

            tang_pos = tang_mod * trans_crys + trans_in_block;
            ax_pos = ax_mod * axial_crys + axial_in_block;
            rad_pos = radial;
          }
        else
          {
            // -------- GATE-origin PETSIRD (tiled) --------
            const uint32_t groupSize = num_trans_crystals_per_block;
            const uint32_t tileSize = groupSize * groupSize;

            const uint32_t tile = elem / tileSize;
            const uint32_t inTile = elem % tileSize;

            const uint32_t i0 = inTile % groupSize;
            const uint32_t i1 = inTile / groupSize;

            const uint32_t tang_block = tile % blocks_per_bucket_transaxial;
            const uint32_t axial_block = tile / blocks_per_bucket_transaxial;

            tang_pos = tang_block * groupSize + i0 + module * (num_trans_crystals_per_block * blocks_per_bucket_transaxial);
            ax_pos = axial_block * groupSize + i1;
          }

        (*petsird_to_stir)[bin] = DetectionPosition<>(tang_pos, ax_pos, rad_pos);
      }

  // Reverse the mapping: from STIR detpos to PETSIRD mean coord
  for (const auto& [petsird_bin, stir_pos] : (*petsird_to_stir))
    {
      auto [it, inserted] = this->stir_to_petsird->emplace(stir_pos, petsird_bin);
      if (!inserted)
        error("Non-unique STIR DetectionPosition while building reverse map");
    }

  if (petsird_to_stir->size() != stir_to_petsird->size())
    {
      info(format("PETSIRDInfo: Map size mismatch! Forward size: {0}\n Reverse size: {1}",
                  petsird_to_stir->size(),
                  stir_to_petsird->size()));

      error("Forward and reverse maps differ in size");
    }

  // check (TODO make optional)
  if (true)
    {
      std::vector<CartesianCoordinate3D<float>> stir_ADPs, stir_coords;
      stir_ADPs.reserve(numberOfModules * numberOfElementsIndices);
      stir_coords.reserve(numberOfModules * numberOfElementsIndices);
      for (uint32_t module = 0; module < numberOfModules; module++)
        {
          for (uint32_t elem = 0; elem < numberOfElementsIndices; elem++)
            {
              petsird::ExpandedDetectionBin expanded_detection_bin{ module, elem, 0 };
              auto ADP = petsird_helpers::geometry::get_ADP(get_petsird_scanner_info(), type_of_module, expanded_detection_bin);
              CartesianCoordinate3D<float> stir_ADP;
              { // TODO not sure about signs
                stir_ADP.x() = +ADP.c[0];
                stir_ADP.y() = -ADP.c[1];
                stir_ADP.z() = +ADP.c[2];
              }
              const DetectionPosition<> det_pos = (*petsird_to_stir)[expanded_detection_bin];
              // Warning: will crash for cylindrical
              const auto stir_coord = stir_scanner_sptr->get_coordinate_for_det_pos(det_pos);
#ifndef STIR_ENABLE_EXPERIMENTAL
              if (norm(stir_coord - stir_ADP) > 1.)
                {
                  std::cerr << "mod=" << module << " el=" << elem << stir_ADP << " vs " << stir_coord << '\n';
                }
#endif
              stir_ADPs.push_back(stir_ADP);
              stir_coords.push_back(stir_coord);
            }
        }
#ifdef STIR_ENABLE_EXPERIMENTAL
      RigidObject3DTransformation transformation;
      if (RigidObject3DTransformation::find_closest_transformation(
              transformation, stir_ADPs.begin(), stir_ADPs.end(), stir_coords.begin(), Quaternion<float>(1, 0, 0, 0))
          == Succeeded::no)
        {
          warning("Could not find match"); // note: find_closest_transformation writes some more info
          // return Succeeded::no;
        }
      {
        auto stir_ADP_iter = stir_ADPs.begin();
        auto stir_coord_iter = stir_coords.begin();
        // while (stir_ADP_iter != stir_ADPs.end())
        for (uint32_t module = 0; module < numberOfModules; module++)
          {
            for (uint32_t elem = 0; elem < numberOfElementsIndices; elem++)
              {

                const auto transformed_ADP = transformation.transform_point(*stir_ADP_iter);
                if (norm(*stir_coord_iter - transformed_ADP) > 1.)
                  {
                    std::cerr << "mod=" << module << " el=" << elem << " org_ADP: " << *stir_ADP_iter
                              << " trans: " << transformed_ADP << "stir: " << *stir_coord_iter << '\n';
                  }
                ++stir_coord_iter;
                ++stir_ADP_iter;
              }
          }
        const double RMSE
            = RigidObject3DTransformation::RMSE(transformation, stir_ADPs.begin(), stir_ADPs.end(), stir_coords.begin());

        std::cout << "\n\nResult for transformation from ADP to STIR:\n\t" << transformation;
        std::cout << "\nRMSE (in mm) = " << RMSE << '\n';
      }
#endif
    }
}

float
PETSIRDInfo::get_detection_efficiency_for_bin(const stir::DetectionPositionPair<>& dp) const
{
  const auto& detection_efficiencies = get_petsird_scanner_info().detection_efficiencies;

  if (detection_efficiencies.detection_bin_efficiencies.empty()
      && detection_efficiencies.module_pair_efficiencies_vectors.empty())
    {
      return 1.f; // no efficiencies available
    }

  DetectionPosition<> temp_dp1;
  DetectionPosition<> temp_dp2;

  if (dp.timing_pos() < 0)
    {
      temp_dp1 = dp.pos2();
      temp_dp2 = dp.pos1();
    }
  else
    {
      temp_dp1 = dp.pos1();
      temp_dp2 = dp.pos2();
    }

  auto it0 = stir_to_petsird->find(temp_dp1);
  if (it0 == stir_to_petsird->end())
    {
      info(format("DetectionPosition pos1(): tangential {}, axial {},radial {}",
                  dp.pos1().tangential_coord(),
                  dp.pos1().axial_coord(),
                  dp.pos1().radial_coord()));
      error("BinNormalisationFromPETSIRD: DetectionPosition not found in STIR→PETSIRD map");
    }

  auto it1 = stir_to_petsird->find(temp_dp2);

  if (it1 == stir_to_petsird->end())
    {
      info(format("DetectionPosition pos2(): tangential {}, axial {}, radial {}",
                  dp.pos2().tangential_coord(),
                  dp.pos2().axial_coord(),
                  dp.pos2().radial_coord()));
      error("BinNormalisationFromPETSIRD: DetectionPosition not found in STIR→PETSIRD map");
    }

  // Currently only 1 type of module
  constexpr petsird::TypeOfModule type_of_module0{ 0 };
  constexpr petsird::TypeOfModule type_of_module1{ 0 };
  const auto det0 = petsird_helpers::make_detection_bin(
      get_petsird_scanner_info(), type_of_module0, it0->second); // it0->second is ExpandedDetectionBin

  const auto det1 = petsird_helpers::make_detection_bin(get_petsird_scanner_info(), type_of_module1, it1->second);

  // the module-pair efficiencies are only stored for ordered detection bins (first >= second), see petsird_helpers
  if (det0 >= det1 && type_of_module0 == type_of_module1)
    return petsird_helpers::get_detection_efficiency(
        get_petsird_scanner_info(), { type_of_module0, type_of_module1 }, det0, det1);
  return petsird_helpers::get_detection_efficiency(get_petsird_scanner_info(), { type_of_module1, type_of_module0 }, det1, det0);
}

float
PETSIRDInfo::get_lower_energy_threshold() const
{
  if (get_petsird_scanner_info().event_energy_bin_edges.size() == 0)
    return 0.0f;
  float min_energy = std::numeric_limits<float>::max();
  for (const auto& bin_edges : get_petsird_scanner_info().event_energy_bin_edges)
    {
      if (bin_edges.edges.front() < min_energy)
        min_energy = bin_edges.edges.front();
    }
  return min_energy;
}

float
PETSIRDInfo::get_upper_energy_threshold() const
{
  if (get_petsird_scanner_info().event_energy_bin_edges.size() == 0)
    return 0.0f;
  float max_energy = std::numeric_limits<float>::lowest();
  for (const auto& bin_edges : get_petsird_scanner_info().event_energy_bin_edges)
    {
      if (bin_edges.edges.back() > max_energy)
        max_energy = bin_edges.edges.back();
    }
  return max_energy;
}

END_NAMESPACE_STIR
