/*!

  \file
  \ingroup test

  \brief Test program for stir::BinNormalisationPETFromComponents

  Compares the result of undo(), apply() and get_bin_efficiency() with a direct computation from
  the crystal efficiencies, for non-TOF and TOF data, and for scanners with and without gaps.

  \author Tejaswi Naidu

*/
/*  Copyright (C) 2027, Tejaswi Naidu
    This file is part of STIR.

    SPDX-License-Identifier: Apache-2.0

    See STIR/LICENSE.txt for details
*/

#include "stir/recon_buildblock/BinNormalisationPETFromComponents.h"
#include "stir/recon_buildblock/DataSymmetriesForBins_PET_CartesianGrid.h"
#include "stir/recon_buildblock/TrivialDataSymmetriesForBins.h"
#include "stir/ProjDataInfoPETScannerWithDiscreteDetectors.h"
#include "stir/ProjDataInMemory.h"
#include "stir/VoxelsOnCartesianGrid.h"
#include "stir/ExamInfo.h"
#include "stir/Bin.h"
#include "stir/Scanner.h"
#include "stir/Succeeded.h"
#include "stir/RunTests.h"
#include "stir/num_threads.h"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <string>

START_NAMESPACE_STIR

/*!
  \ingroup test
  \brief Test class for BinNormalisationPETFromComponents
*/
class BinNormalisationPETFromComponentsTests : public RunTests
{
public:
  void run_tests() override;

private:
  void run_tests_for_scanner(Scanner::Type scanner_type, int tof_mash_factor);
  void run_tests_for_symmetries(const BinNormalisationPETFromComponents& norm,
                                const ProjDataInMemory& org_proj_data,
                                const ProjDataInMemory& efficiencies,
                                const shared_ptr<DataSymmetriesForViewSegmentNumbers>& symmetries_sptr,
                                const std::string& name);
};

//! a different value for every crystal
static float
crystal_efficiency(const int ring, const int det)
{
  return 1.F + .01F * (ring % 7) + .003F * (det % 31);
}

//! find index when skipping virtual crystals, or -1 if it is a virtual crystal
static int
find_physical_index(const int index, const int num_crystals_per_block, const int num_virtual_crystals_per_block)
{
  if (index % num_crystals_per_block >= num_crystals_per_block - num_virtual_crystals_per_block)
    return -1;
  return index - (index / num_crystals_per_block) * num_virtual_crystals_per_block;
}

void
BinNormalisationPETFromComponentsTests::run_tests_for_scanner(const Scanner::Type scanner_type, const int tof_mash_factor)
{
  auto scanner_sptr = std::make_shared<Scanner>(scanner_type);
  // use only 2 axial blocks, and a few segments and tangential positions, to save time and memory
  scanner_sptr->set_num_axial_blocks_per_bucket(2);
  scanner_sptr->set_num_rings(2 * scanner_sptr->get_num_axial_crystals_per_block()
                              - scanner_sptr->get_num_virtual_axial_crystals_per_block());
  scanner_sptr->set_up();
  check_if_equal(scanner_sptr->get_num_axial_blocks(), 2, "test set-up: number of axial blocks");
  shared_ptr<ProjDataInfo> proj_data_info_sptr(
      ProjDataInfo::construct_proj_data_info(scanner_sptr,
                                             /*span*/ 1,
                                             /*max_delta*/ 1,
                                             /*views*/ scanner_sptr->get_num_detectors_per_ring() / 2,
                                             /*tang_pos*/ 33,
                                             /*arc_corrected*/ false,
                                             tof_mash_factor));
  std::cerr << "\n-------- Testing " << scanner_sptr->get_name() << " with " << proj_data_info_sptr->get_num_tof_poss()
            << " TOF bin(s) --------\n";
  check_if_equal(proj_data_info_sptr->is_tof_data(), tof_mash_factor > 0, "test set-up: is_tof_data");

  const auto& det_proj_data_info = dynamic_cast<const ProjDataInfoPETScannerWithDiscreteDetectors&>(*proj_data_info_sptr);
  auto exam_info_sptr = std::make_shared<ExamInfo>(ImagingModality::PT);

  const float geo_factor = 2.F;
  BinNormalisationPETFromComponents norm;
  norm.allocate(proj_data_info_sptr, /*do_eff*/ true, /*do_geo*/ true);
  {
    auto& efficiencies = norm.crystal_efficiencies();
    for (int ring = efficiencies.get_min_index(); ring <= efficiencies.get_max_index(); ++ring)
      for (int det = efficiencies[ring].get_min_index(); det <= efficiencies[ring].get_max_index(); ++det)
        efficiencies[ring][det] = crystal_efficiency(ring, det);
    norm.geometric_factors().fill(geo_factor);
  }
  if (!check(norm.set_up(exam_info_sptr, proj_data_info_sptr) == Succeeded::yes, "set_up"))
    return;

  // create data that depends on the TOF bin, and compute what the efficiencies should be
  ProjDataInMemory org_proj_data(exam_info_sptr, proj_data_info_sptr);
  ProjDataInMemory efficiencies(exam_info_sptr, proj_data_info_sptr);
  const int axial_block_size = scanner_sptr->get_num_axial_crystals_per_block();
  const int axial_gap = scanner_sptr->get_num_virtual_axial_crystals_per_block();
  const int transaxial_block_size = scanner_sptr->get_num_transaxial_crystals_per_block();
  const int transaxial_gap = scanner_sptr->get_num_virtual_transaxial_crystals_per_block();
  int num_wrong_bin_efficiencies = 0;
  Bin bin;
  for (bin.segment_num() = org_proj_data.get_min_segment_num(); bin.segment_num() <= org_proj_data.get_max_segment_num();
       ++bin.segment_num())
    for (bin.axial_pos_num() = org_proj_data.get_min_axial_pos_num(bin.segment_num());
         bin.axial_pos_num() <= org_proj_data.get_max_axial_pos_num(bin.segment_num());
         ++bin.axial_pos_num())
      for (bin.view_num() = org_proj_data.get_min_view_num(); bin.view_num() <= org_proj_data.get_max_view_num();
           ++bin.view_num())
        for (bin.tangential_pos_num() = org_proj_data.get_min_tangential_pos_num();
             bin.tangential_pos_num() <= org_proj_data.get_max_tangential_pos_num();
             ++bin.tangential_pos_num())
          {
            bin.timing_pos_num() = 0;
            int det1, ring1, det2, ring2;
            det_proj_data_info.get_det_pair_for_bin(det1, ring1, det2, ring2, bin);
            det1 = find_physical_index(det1, transaxial_block_size, transaxial_gap);
            det2 = find_physical_index(det2, transaxial_block_size, transaxial_gap);
            ring1 = find_physical_index(ring1, axial_block_size, axial_gap);
            ring2 = find_physical_index(ring2, axial_block_size, axial_gap);
            const bool in_gap = det1 < 0 || det2 < 0 || ring1 < 0 || ring2 < 0;
            const float efficiency
                = in_gap ? 0.F : geo_factor * crystal_efficiency(ring1, det1) * crystal_efficiency(ring2, det2);

            for (bin.timing_pos_num() = org_proj_data.get_min_tof_pos_num();
                 bin.timing_pos_num() <= org_proj_data.get_max_tof_pos_num();
                 ++bin.timing_pos_num())
              {
                bin.set_bin_value(efficiency);
                efficiencies.set_bin_value(bin);
                bin.set_bin_value(10.F + bin.timing_pos_num() + .1F * (bin.view_num() % 5));
                org_proj_data.set_bin_value(bin);
                if (std::fabs(norm.get_bin_efficiency(bin) - efficiency) > 1.E-4F * geo_factor)
                  ++num_wrong_bin_efficiencies;
              }
          }
  check_if_equal(num_wrong_bin_efficiencies, 0, "number of bins with wrong get_bin_efficiency()");

  run_tests_for_symmetries(
      norm, org_proj_data, efficiencies, std::make_shared<TrivialDataSymmetriesForBins>(proj_data_info_sptr), "no symmetries");
  {
    auto image_sptr = std::make_shared<VoxelsOnCartesianGrid<float>>(exam_info_sptr, *proj_data_info_sptr);
    run_tests_for_symmetries(norm,
                             org_proj_data,
                             efficiencies,
                             std::make_shared<DataSymmetriesForBins_PET_CartesianGrid>(proj_data_info_sptr, image_sptr),
                             "PET symmetries");
  }
}

void
BinNormalisationPETFromComponentsTests::run_tests_for_symmetries(
    const BinNormalisationPETFromComponents& norm,
    const ProjDataInMemory& org_proj_data,
    const ProjDataInMemory& efficiencies,
    const shared_ptr<DataSymmetriesForViewSegmentNumbers>& symmetries_sptr,
    const std::string& name)
{
  ProjDataInMemory proj_data(org_proj_data);

  const auto count_differences = [&](const bool multiply_with_efficiency) {
    std::size_t num_different = 0;
    auto eff_iter = efficiencies.begin();
    auto org_iter = org_proj_data.begin();
    for (auto iter = proj_data.begin(); iter != proj_data.end(); ++iter, ++eff_iter, ++org_iter)
      {
        // note: apply() sets data in the gaps to 0
        const float expected = multiply_with_efficiency ? *org_iter * *eff_iter : (*eff_iter > 0 ? *org_iter : 0.F);
        if (std::fabs(*iter - expected) > 1.E-4F * *org_iter)
          ++num_different;
      }
    return num_different;
  };

  norm.undo(proj_data, symmetries_sptr);
  check_if_equal(count_differences(true), std::size_t(0), "number of wrong bins after undo(), " + name);
  norm.apply(proj_data, symmetries_sptr);
  check_if_equal(count_differences(false), std::size_t(0), "number of wrong bins after undo() and apply(), " + name);
}

void
BinNormalisationPETFromComponentsTests::run_tests()
{
  // without gaps, 351 unmashed TOF bins
  run_tests_for_scanner(Scanner::PETMR_Signa, 0);
  run_tests_for_scanner(Scanner::PETMR_Signa, 117);
  // with gaps (axially and transaxially), 13 TOF bins
  run_tests_for_scanner(Scanner::Siemens_mCT, 0);
  run_tests_for_scanner(Scanner::Siemens_mCT, 1);
}

END_NAMESPACE_STIR

USING_NAMESPACE_STIR

int
main()
{
  set_default_num_threads();
  // data is small, so with many threads most time would be spent waiting for locks
  set_num_threads(std::min(get_max_num_threads(), 2));

  BinNormalisationPETFromComponentsTests tests;
  tests.run_tests();
  return tests.main_return_value();
}
