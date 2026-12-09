//
//
/*!

  \file
  \ingroup test

  \brief Test program for stir::LOR hierarchy

  \author Kris Thielemans
*/
/*
    Copyright (C) 2026, University College London
    This file is part of STIR.

    SPDX-License-Identifier: Apache-2.0

    See STIR/LICENSE.txt for details
*/

#include "stir/LORCoordinates.h"
#include "stir/RunTests.h"
#include <iostream>
#include <cmath>

START_NAMESPACE_STIR

/*!
  \ingroup test
  \brief Test class for LOR
*/
class LORTests : public RunTests
{
public:
  void run_tests() override;
};

void
LORTests::run_tests()
{

  std::cerr << "-------- Testing LOR classes --------\n";
  set_tolerance(1e-3);

  for (float psi1 = 0.F; psi1 < float(2 * _PI); psi1 += float(_PI / 40))
    {
      std::cerr << "\n\tpsi1=" << psi1 << "\n\t\tpsi2=";

      for (float psi2 = 0.F; psi2 < float(2 * _PI); psi2 += .2F)
        {
          std::cerr << psi2 << ' ';
          PointOnCylinder<float> p1{ 1.F, to_0_2pi(psi1) };
          PointOnCylinder<float> p2{ 2.F, to_0_2pi(psi2) };
          constexpr float radius{ 1.F };
          // construct an LORInCylinderCoordinates and its swapped version
          LORInCylinderCoordinates<float> cyl_coords1{ p1, p2, radius };
          LORInCylinderCoordinates<float> cyl_coords2{ p2, p1, radius };
          // convert to LORInAxialAndSinogramCoordinates
          LORInAxialAndSinogramCoordinates<float> LOR_axial_sino1{ cyl_coords1 };
          LORInAxialAndSinogramCoordinates<float> LOR_axial_sino2{ cyl_coords2 };
          // check same LOR except for swapping
          {
            LORInAxialAndSinogramCoordinates<float> LOR_axial_sino1_swapped{ LOR_axial_sino1 };
            LOR_axial_sino1_swapped.is_swapped() = !LOR_axial_sino1.is_swapped();
            check_if_equal(LOR_axial_sino1_swapped, LOR_axial_sino2, "test LORInAxialAndSinogramCoordinates swapped");
          }
          {
            // convert to LORInAxialAndNoArcCorrSinogramCoordinates
            LORInAxialAndNoArcCorrSinogramCoordinates<float> LOR_axial_sino1{ cyl_coords1 };
            LORInAxialAndNoArcCorrSinogramCoordinates<float> LOR_axial_sino2{ cyl_coords2 };
            // check same LOR except for swapping
            {
              LORInAxialAndNoArcCorrSinogramCoordinates<float> LOR_axial_sino1_swapped{ LOR_axial_sino1 };
              LOR_axial_sino1_swapped.is_swapped() = !LOR_axial_sino1.is_swapped();
              check_if_equal(LOR_axial_sino1_swapped, LOR_axial_sino2, "test LORInAxialAndNoArcCorrSinogramCoordinates swapped");
            }
          }
          // tests using LORAs2Points and LORInCylinderCoordinates
          {
            LORAs2Points<float> pts1(cyl_coords1);
            LORAs2Points<float> pts2(cyl_coords2);
            // check swapping
            {
              LORAs2Points<float> pts2_swapped(pts2.p2(), pts2.p1());
              check_if_equal(pts1, pts2_swapped, "test as 2 points");
            }
            // test round-trip to LORInCylinderCoordinates
            if (std::fabs(psi1 - psi2) > .01) // don't test round-trip for lines that are too parallel to the z-axis
              {
                LORInCylinderCoordinates<float> round_trip1, round_trip2;
                pts1.change_representation(round_trip1, radius);
                pts2.change_representation(round_trip2, radius);
                check_if_equal(cyl_coords1, round_trip1, "test LORAs2Points and LORInCylinderCoordinates round trip 1");
                check_if_equal(cyl_coords2, round_trip2, "test LORAs2Points and LORInCylinderCoordinates round trip 2");
              }
          }
          // tests using LORAs2Points and LORInAxialAndSinogramCoordinates
          {
            LORAs2Points<float> pts1(LOR_axial_sino1);
            LORAs2Points<float> pts2(LOR_axial_sino2);
            // check swapping
            {
              LORAs2Points<float> pts2_swapped(pts2.p2(), pts2.p1());
              check_if_equal(pts1, pts2_swapped, "test as 2 points");
            }
            // test round-trip to LORInAxialAndSinogramCoordinates
            if (std::fabs(psi1 - psi2) > .01) // don't test round-trip for lines that are too parallel to the z-axis
              {
                LORInAxialAndSinogramCoordinates<float> round_trip1, round_trip2;
                pts1.change_representation(round_trip1, radius);
                pts2.change_representation(round_trip2, radius);
                check_if_equal(
                    LOR_axial_sino1, round_trip1, "test LORAs2Points and LORInAxialAndSinogramCoordinates round trip 1");
                check_if_equal(
                    LOR_axial_sino2, round_trip2, "test LORAs2Points and LORInAxialAndSinogramCoordinates round trip 2");
              }
          }
        }
    }
}

END_NAMESPACE_STIR

USING_NAMESPACE_STIR

int
main()
{
  {
    LORTests tests;
    tests.run_tests();
    return tests.main_return_value();
  }
}
