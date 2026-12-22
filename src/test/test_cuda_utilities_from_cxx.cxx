/*
    Copyright (C) 2026 University College London
    Copyright (C) 2026, STFC

    This file is part of STIR.

    SPDX-License-Identifier: Apache-2.0

    See STIR/LICENSE.txt for details
*/
/*!
  \file
  \ingroup test
  \ingroup CUDA

  \brief tests for the cuda_utilities in .cxx

  \author Kris Thielemans
  \author Casper da Costa-Luis
*/

#include "stir/cuda_utilities.h"
#include "stir/Array.h"
#include "stir/RunTests.h"

#include <iostream>

START_NAMESPACE_STIR

/*!
  \brief Tests cuda_utilities functionality without CUDA
  \ingroup test
*/
class CUDACXXTests : public RunTests
{
public:
  void run_tests() override;
};

void
CUDACXXTests::run_tests()
{

  std::cerr << "Testing CUDA utilities in .cxx\n";

  CuVec<int> v(4, 5);
  check_if_equal(v.size(), std::size_t(4), "cuvec size");
  check_if_equal(v[1], 5, "cuvec element");

  // `std::allocate_shared<int[]>` requires C++20, so wrap `CuAlloc` storage as `allocate_buffer` does.
  const std::shared_ptr<int[]> sp(CuAlloc<int>{}.allocate(2), [](int* p) { CuAlloc<int>{}.deallocate(p, 2); });
  Array<1, int> a(2, sp);
  a.fill(5);
  check_if_equal(a.size(), std::size_t(2), "CuAlloc-backed Array size");
  check_if_equal(a[1], 5, "CuAlloc-backed Array element");

#if defined(STIR_WITH_CUDA)
  // allocate_buffer must return zero-filled storage on both allocation paths
  auto buf = allocate_buffer<float>(4);
  for (std::size_t i = 0; i < 4; i++)
    check_if_equal(buf[i], 0.F, "allocate_buffer zero-fill");

  // in-place element-wise CPU fallback (GPU would race)
  auto buf_inplace = allocate_buffer<float>(3);
  Array<1, float> inplace(3, buf_inplace);
  for (std::size_t i = 0; i < 3; i++)
    inplace[i] = static_cast<float>(i + 1);
  inplace += inplace;
  for (std::size_t i = 0; i < 3; i++)
    check_if_equal(inplace[i], 2.F * (i + 1), "in-place += should fallback to CPU");

  // initialise_with_0=false
  auto buf_uninit = allocate_buffer<float>(3, false);
  for (std::size_t i = 0; i < 3; i++)
    buf_uninit[i] = static_cast<float>(i + 1);
  for (std::size_t i = 0; i < 3; i++)
    check_if_equal(buf_uninit[i], static_cast<float>(i + 1), "allocate_buffer(initialise_with_0=false)");
#endif
}

END_NAMESPACE_STIR

USING_NAMESPACE_STIR

int
main()
{
  CUDACXXTests tests;
  tests.run_tests();
  return tests.main_return_value();
}
