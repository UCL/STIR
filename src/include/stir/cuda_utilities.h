/*
    Copyright (C) 2024, 2026, University College London
    Copyright (C) 2025, University of Milano-Bicocca
    Copyright (C) 2026, UMCG
    Copyright (C) 2026, STFC
    This file is part of STIR.

    SPDX-License-Identifier: Apache-2.0

    See STIR/LICENSE.txt for details
*/

#ifndef __stir_cuda_utilities_H__
#define __stir_cuda_utilities_H__

/*!
  \file
  \ingroup CUDA
  \brief some utilities for STIR and CUDA

  \author Kris Thielemans
  \author Matteo Neel Colombo
  \author Valerio Cosmi
  \author Casper da Costa-Luis
*/
#include "stir/Array.h"
#include "stir/info.h"
#include "stir/error.h"
#include <stdexcept>
#ifdef STIR_WITH_CUDA
#  include <cuda_runtime.h>
#else
#  ifndef CUVEC_DISABLE_CUDA
#    define CUVEC_DISABLE_CUDA
#  endif
#endif
#include "cuvec.cuh"
#include <memory>
#include <vector>

START_NAMESPACE_STIR

#ifdef STIR_WITH_CUDA

template <typename T>
inline bool
onGPU(const T* data)
{
  cudaPointerAttributes attr;
  cudaError_t err = cudaPointerGetAttributes(&attr, data);

  if (err != cudaSuccess)
    {
      cudaGetLastError();
      return false;
    }

  switch (attr.type)
    {
    case cudaMemoryTypeDevice:
    case cudaMemoryTypeManaged:
      return true;

    case cudaMemoryTypeHost:
    case cudaMemoryTypeUnregistered:
      return false;

    default:
      throw std::invalid_argument("Unknown CUDA memory type");
    }
}

template <int num_dimensions, typename elemT>
inline bool
onGPU(const Array<num_dimensions, elemT>& arr)
{
  const elemT* ptr = arr.get_const_full_data_ptr();
  bool result = onGPU(ptr);
  arr.release_const_full_data_ptr();
  return result;
}

template <typename T>
inline bool
onGPU(const CuVec<T>& vec)
{
  return onGPU(vec.data());
}
#endif

template <int num_dimensions, typename elemT>
void
copy(Array<num_dimensions, elemT>& out, const Array<num_dimensions, elemT>& in, bool cuda_sync = true)
{
#ifdef STIR_WITH_CUDA
  if (out.size_all() > 0 && out.size_all() == in.size_all() && out.is_contiguous() && in.is_contiguous())
    {
      const elemT* in_ptr = &*in.begin_all();
      elemT* out_ptr = &*out.begin_all();
      const bool out_on_gpu = onGPU(out_ptr);
      const bool in_on_gpu = onGPU(in_ptr);

      if (out_on_gpu || in_on_gpu)
        {
          cudaMemcpyKind kind;
          if (out_on_gpu && in_on_gpu)
            kind = cudaMemcpyDeviceToDevice;
          else if (out_on_gpu)
            kind = cudaMemcpyHostToDevice;
          else
            kind = cudaMemcpyDeviceToHost;

          const cudaError_t err = cudaMemcpy(out_ptr, in_ptr, out.size_all() * sizeof(elemT), kind);
          if (err != cudaSuccess)
            throw std::runtime_error(cudaGetErrorString(err));
          if (cuda_sync)
            cudaDeviceSynchronize();
          return;
        }
    }
#endif
  // Fallback to CPU copy
  std::copy(in.begin_all(), in.end_all(), out.begin_all());
}

template <int num_dimensions, typename elemT>
void
fill_with_zero(Array<num_dimensions, elemT>& out, bool cuda_sync = true)
{
#ifdef STIR_WITH_CUDA
  if (out.size_all() > 0 && out.is_contiguous())
    {
      elemT* out_ptr = &*out.begin_all();
      if (onGPU(out_ptr))
        {
          const cudaError_t err = cudaMemset(out_ptr, 0, out.size_all() * sizeof(elemT));
          if (err != cudaSuccess)
            throw std::runtime_error(cudaGetErrorString(err));

          if (cuda_sync)
            cudaDeviceSynchronize();

          return;
        }
    }
#endif

  // Fallback to CPU fill
  std::fill(out.begin_all(), out.end_all(), elemT(0));
}
////////////////////////////////////////////////////////

#ifndef __CUDACC__
#  ifndef __host__
#    define __host__
#  endif
#  ifndef __device__
#    define __device__
#  endif
#endif

#ifndef __CUDACC__
struct cuda_dim3
{
  unsigned int x = 1, y = 1, z = 1;
};
struct cuda_int3
{
  int x = 0, y = 0, z = 0;
};
#else
typedef dim3 cuda_dim3;
typedef int3 cuda_int3;
#endif

//! copy an `Array` to pre-allocated device memory
/*!
  \ingroup CUDA
*/
template <int num_dimensions, typename elemT>
void array_to_device(elemT* dev_data, const Array<num_dimensions, elemT>& stir_array);

//! copy an `Array` to pre-allocated CuVec
/*!
  \ingroup CUDA
*/
template <int num_dimensions, typename elemT>
void array_to_device(CuVec<elemT>& dev_data, const Array<num_dimensions, elemT>& stir_array);

//! copy CUDA pointer to `Array`
/*!
  \ingroup CUDA
  The third argument is ignored, as `cudaMemcpy` always syncs device and host.
*/
template <int num_dimensions, typename elemT>
void array_to_host(Array<num_dimensions, elemT>& stir_array, const elemT* dev_data, bool /* sync */ = true);
//! copy CuVec to `Array`
/*!
  \ingroup CUDA
  If \a sync = \c true, the function will call `cudaDeviceSynchronize()` before copying.
*/
template <int num_dimensions, typename elemT>
void array_to_host(Array<num_dimensions, elemT>& stir_array, const CuVec<elemT>& dev_data, bool sync = true);

#ifdef STIR_WITH_CUDA
// Whether the current device supports full unified memory
inline bool
concurrent_managed_access()
{
  static const bool supported = [] {
    int device = 0, val = 0;
    if (cudaGetDevice(&device) != cudaSuccess
        || cudaDeviceGetAttribute(&val, cudaDevAttrConcurrentManagedAccess, device) != cudaSuccess)
      {
        cudaGetLastError();
        return false;
      }
    return val != 0;
  }();
  return supported;
}

// Buffer in managed memory when full unified memory is supported,
// otherwise in plain host memory (kernels then use explicit-copy device_readable_ptr etc)
template <class elemT>
std::shared_ptr<elemT[]>
allocate_buffer(const std::size_t size, bool initialise_with_0 = true)
{
  if (concurrent_managed_access())
    {
      // `std::allocate_shared<elemT[]>` would need C++20
      CuAlloc<elemT> alloc;
      elemT* const ptr = alloc.allocate(size);
      if (initialise_with_0)
        {
          // zero-fill like `Array(range)` & `make_shared<elemT[]>`
          const cudaError_t err = cudaMemset(ptr, 0, size * sizeof(elemT));
          if (err != cudaSuccess)
            {
              alloc.deallocate(ptr, size);
              throw std::runtime_error(cudaGetErrorString(err));
            }
        }
      return std::shared_ptr<elemT[]>(ptr, [size](elemT* p) { CuAlloc<elemT>{}.deallocate(p, size); });
    }
  if (initialise_with_0)
    {
      // `std::make_shared<elemT[]>` would need C++20; the () value-initialises, zeroing floats like `Array(range)`
      return std::shared_ptr<elemT[]>(new elemT[size](), std::default_delete<elemT[]>());
    }
  // default-init leaves scalars indeterminate
  return std::shared_ptr<elemT[]>(new elemT[size], std::default_delete<elemT[]>());
}

// Does nothing for Windows/WSL2 (lack full unified memory) or non-managed pointers
inline void
prefetch_to_device(const void* ptr, const std::size_t num_bytes)
{
  if (!concurrent_managed_access())
    return;
  cudaPointerAttributes attr;
  if (ptr == nullptr || num_bytes == 0 || cudaPointerGetAttributes(&attr, ptr) != cudaSuccess
      || attr.type != cudaMemoryTypeManaged)
    return;
  int device = 0;
  cudaGetDevice(&device);
  cudaMemLocation loc;
  loc.type = cudaMemLocationTypeDevice;
  loc.id = device;
  cudaMemPrefetchAsync(ptr, num_bytes, loc, 0, 0);
  cudaGetLastError();
}

template <int num_dimensions, typename elemT>
inline void
prefetch_to_device(const Array<num_dimensions, elemT>& arr)
{
  prefetch_to_device(&*arr.begin_all(), arr.size_all() * sizeof(elemT));
}

template <typename elemT>
inline void
prefetch_to_device(const CuVec<elemT>& vec)
{
  prefetch_to_device(vec.data(), vec.size() * sizeof(elemT));
}

inline void
prefetch_to_host(const void* ptr, const std::size_t num_bytes)
{
  if (!concurrent_managed_access())
    return;
  cudaPointerAttributes attr;
  if (ptr == nullptr || num_bytes == 0 || cudaPointerGetAttributes(&attr, ptr) != cudaSuccess
      || attr.type != cudaMemoryTypeManaged)
    return;
  cudaMemLocation loc;
  loc.type = cudaMemLocationTypeHost;
  cudaMemPrefetchAsync(ptr, num_bytes, loc, 0, 0);
  cudaGetLastError();
}

// Pointer a kernel can read: the array's own pointer if on the GPU, otherwise a device copy in tmp.
template <int num_dimensions, typename elemT>
const elemT*
device_readable_ptr(const Array<num_dimensions, elemT>& arr, CuVec<elemT>& tmp)
{
  if (onGPU(arr))
    {
      prefetch_to_device(arr);
      return &*arr.begin_all();
    }
  tmp.resize(arr.size_all());
  array_to_device(tmp, arr);
  return tmp.data();
}

// Pointer a kernel can write to: the array's own pointer if on the GPU, otherwise tmp.
// If copy_in is true, tmp is first filled with the array contents.
// If the array is not on the GPU, the caller must copy the result back afterwards.
template <int num_dimensions, typename elemT>
elemT*
device_writable_ptr(Array<num_dimensions, elemT>& arr, CuVec<elemT>& tmp, const bool copy_in)
{
  if (onGPU(arr))
    {
      prefetch_to_device(arr);
      return &*arr.begin_all();
    }
  tmp.resize(arr.size_all());
  if (copy_in)
    array_to_device(tmp, arr);
  prefetch_to_device(tmp);
  return tmp.data();
}
#endif

void cu_allocate(float*& array, size_t size);
void cu_free(float*& array);

#ifdef __CUDACC__

//! \brief Performs a parallel reduction sum on shared memory within a CUDA thread block, final value stored in shared_mem[0].
template <typename elemT>
__device__ inline void
blockReduction(elemT* shared_mem, int thread_in_block, int block_threads)
{
  for (int stride = block_threads / 2; stride > 0; stride /= 2)
    {
      if (thread_in_block < stride)
        shared_mem[thread_in_block] += shared_mem[thread_in_block + stride];
      __syncthreads();
    }
}

//! \brief Provides atomic addition for double values with fallback for pre-Pascal GPU architectures.
template <typename elemT>
__device__ inline double
atomicAddGeneric(double* address, elemT val)
{
#  if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 600
  return atomicAdd(address, static_cast<double>(val));
#  else
  if (threadIdx.x == 0 && threadIdx.y == 0 && threadIdx.z == 0 && blockIdx.x == 0 && blockIdx.y == 0 && blockIdx.z == 0)
    {
      printf("CudaGibbsPenalty: atomicAdd(double) unsupported on this GPU. "
             "Upgrade to compute capability >= 6.0 or check code at "
             "sources/STIR/src/include/stir/cuda_utilities.h:108.\n");
      asm volatile("trap;");
    }
  return 0.0; // never reached
              // Emulate atomicAdd for double precision on pre-Pascal architectures
              // unsigned long long int* address_as_ull = reinterpret_cast<unsigned long long int*>(address);
              // unsigned long long int old = *address_as_ull, assumed;

  // do
  //   {
  //     assumed = old;
  //     double updated = __longlong_as_double(assumed) + dval;
  //     old = atomicCAS(address_as_ull, assumed, __double_as_longlong(updated));
  // } while (assumed != old);

  // return __longlong_as_double(old);
#  endif
}

//! \brief Utility function to check for CUDA errors and report them with context information.
inline void
checkCudaError(const std::string& operation)
{
  cudaError_t cuda_error = cudaGetLastError();
  if (cuda_error != cudaSuccess)
    {
      const char* err = cudaGetErrorString(cuda_error);
      error(std::string("CudaGibbsPrior: CUDA error in ") + operation + ": " + err);
    }
}
#endif

END_NAMESPACE_STIR
#endif
