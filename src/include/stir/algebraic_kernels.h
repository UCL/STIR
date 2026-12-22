/*
    Copyright (C) 2026, University College London
    Copyright (C) 2026, UMCG
    Copyright (C) 2026, STFC
    This file is part of STIR.

    SPDX-License-Identifier: Apache-2.0

    See STIR/LICENSE.txt for details
*/
/*!
  \file
  \ingroup CUDA
  \brief CUDA kernels for element-wise operations on arrays

  \author Valerio Cosmi
  \author Matteo Neel Colombo
  \author Casper da Costa-Luis
  \author Kris Thielemans
*/

#ifndef __stir_CUDA_ALGEBRAIC_KERNELS_H__
#define __stir_CUDA_ALGEBRAIC_KERNELS_H__

#include "stir/ArrayFwd.h"
#include <cuda_runtime.h>
#include <type_traits>
#include <cstddef>

START_NAMESPACE_STIR

/*!
  \name Templated functors for algebraic operations
  \ingroup CUDA
  Developer note: in the future, these could be made \c __host__ as well, and could be useful in non-CUDA situations.
*/
//@{
struct AddOp
{
  template <class T>
  __device__ T operator()(T lhs, T rhs) const
  {
    return (lhs + rhs);
  }
};

struct SubOp
{
  template <class T>
  __device__ T operator()(T lhs, T rhs) const
  {
    return (lhs - rhs);
  }
};

struct MultOp
{
  template <class T>
  __device__ T operator()(T lhs, T rhs) const
  {
    return (lhs * rhs);
  }
};

struct DivOp
{
  template <class T>
  __device__ T operator()(T lhs, T rhs) const
  {
    return (lhs / rhs);
  }
};
//@}

#
/*!
  \name CUDA vector operations
  \ingroup CUDA
   Functions that run operations for vectors on GPU. Return \c false (and do nothing) if \a N ==0 or
   if pointers are not GPU-accessible (device or managed memory).
*/
//@{
//! Try to do dst (op)= src on the GPU.
template <class Op, class elemT>
bool cuda_try_binary_assign(elemT* dst, const elemT* src, std::size_t N);
//! Same for dst (op)= a
template <class Op, class elemT>
bool cuda_try_scalar_assign(elemT* dst, elemT a, std::size_t N);
//! Same for dst = x*a + y*b
template <class elemT>
bool cuda_try_xapyb(elemT* dst, const elemT* x, const elemT* y, elemT a, elemT b, std::size_t N);
//@}

namespace detail
{
// Ensuring that only the outermost operation on an Array tries the GPU check
class ArrayOpGuard
{
public:
  ArrayOpGuard()
      : outermost(!active())
  {
    active() = true;
  }
  ~ArrayOpGuard()
  {
    if (outermost)
      active() = false;
  }
  bool is_outermost() const { return outermost; }

private:
  static bool& active()
  {
    static thread_local bool a = false;
    return a;
  }
  bool outermost;
};

//! Runs `func` on deletion & when an exception unwinds.
// replaces `std::scope_exit` (missing in C++17).
template <class F>
struct ScopeGuard
{
  explicit ScopeGuard(F f)
      : func(f)
  {}
  ~ScopeGuard() { func(); }
  ScopeGuard(const ScopeGuard&) = delete;
  ScopeGuard& operator=(const ScopeGuard&) = delete;

  F func;
};

//! GPU version of *this (op)= x. If it returns false, fallback to the CPU code.
template <typename CudaOperation, int num_dimensions, typename elemT>
bool
try_cuda_assign(Array<num_dimensions, elemT>& d, const Array<num_dimensions, elemT>& s)
{
  if constexpr (std::is_same<elemT, float>::value)
    {
      // comparing underlying (possibly shared) buffers
      if (&*d.begin_all() == &*s.begin_all())
        return false;
      if (d.size_all() == 0 || !(d.get_index_range() == s.get_index_range()) || !d.is_contiguous() || !s.is_contiguous())
        return false;
      elemT* dst = d.get_full_data_ptr();
      const elemT* src = s.get_const_full_data_ptr();
      const ScopeGuard guard{ [&] {
        d.release_full_data_ptr();
        s.release_const_full_data_ptr();
      } };
      return cuda_try_binary_assign<CudaOperation>(dst, src, d.size_all());
    }
  else
    return false;
}

//! GPU version of *this (op)= a
template <typename CudaOperation, int num_dimensions, typename elemT>
bool
try_cuda_assign(Array<num_dimensions, elemT>& d, const elemT a)
{
  if constexpr (std::is_same<elemT, float>::value)
    {
      if (d.size_all() == 0 || !d.is_contiguous())
        return false;
      elemT* dst = d.get_full_data_ptr();
      const ScopeGuard guard{ [&] { d.release_full_data_ptr(); } };
      return cuda_try_scalar_assign<CudaOperation>(dst, a, d.size_all());
    }
  else
    return false;
}

//! GPU version of d = a*x + b*y (must already have checked that the index ranges are equal)
template <int num_dimensions, typename elemT>
bool
try_cuda_xapyb(Array<num_dimensions, elemT>& d,
               const Array<num_dimensions, elemT>& x,
               const elemT a,
               const Array<num_dimensions, elemT>& y,
               const elemT b)
{
  if constexpr (std::is_same<elemT, float>::value)
    {
      // comparing underlying (possibly shared) buffers
      if (&*x.begin_all() == &*d.begin_all() || &*y.begin_all() == &*d.begin_all() || &*x.begin_all() == &*y.begin_all())
        return false;
      if (d.size_all() == 0 || !d.is_contiguous() || !x.is_contiguous() || !y.is_contiguous())
        return false;
      elemT* dst = d.get_full_data_ptr();
      const elemT* x_ptr = x.get_const_full_data_ptr();
      const elemT* y_ptr = y.get_const_full_data_ptr();
      const ScopeGuard guard{ [&] {
        d.release_full_data_ptr();
        x.release_const_full_data_ptr();
        y.release_const_full_data_ptr();
      } };
      return cuda_try_xapyb(dst, x_ptr, y_ptr, a, b, d.size_all());
    }
  else
    return false;
}
} // namespace detail

END_NAMESPACE_STIR

#endif // __stir_CUDA_ALGEBRAIC_KERNELS_H__