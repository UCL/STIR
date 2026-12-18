// CUDA kernels for element-wise operations on arrays

#include "stir/algebraic_kernels.h"
#include "cuvec.cuh"
#include <cuda_runtime.h>
#include <stdexcept>
#include <string>
#include "stir/cuda_utilities.h"
#include <type_traits>

// Not the cleanest way, useful for testing
#ifndef NUMCU_THREADS
#  define NUMCU_THREADS 512
#endif
//

START_NAMESPACE_STIR

namespace
{

// Templated functors
struct AddFunc
{
  template <class T>
  __device__ T operator()(T lhs, T rhs) const
  {
    return (lhs + rhs);
  }
};

struct SubFunc
{
  template <class T>
  __device__ T operator()(T lhs, T rhs) const
  {
    return (lhs - rhs);
  }
};

struct MultFunc
{
  template <class T>
  __device__ T operator()(T lhs, T rhs) const
  {
    return (lhs * rhs);
  }
};

struct DivFunc
{
  template <class T>
  __device__ T operator()(T lhs, T rhs) const
  {
    return (lhs / rhs);
  }
};

// Kernels elem-wise
template <class Op, class T>
__global__ void
knlBinaryAssign(T* dst, const T* src, size_t N)
{
  const size_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < N)
    dst[i] = Op()(dst[i], src[i]);
}

template <class Op, class T>
__global__ void
knlScalarAssign(T* dst, const T a, size_t N)
{
  const size_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < N)
    dst[i] = Op()(dst[i], a);
}

template <class T>
__global__ void
knlxapyb(T* dst, const T* x, const T* y, T a, T b, const size_t N)
{
  const size_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < N)
    dst[i] = static_cast<T>(x[i] * a + y[i] * b);
}

template <class Op, class T>
static void
BinaryAssign(T* dst, const T* src, size_t N)
{
  if (N == 0)
    return; // a 0-block launch is an error
  dim3 threads(NUMCU_THREADS, 1, 1);
  dim3 blocks((N + NUMCU_THREADS - 1) / NUMCU_THREADS, 1, 1);
  knlBinaryAssign<Op><<<blocks, threads>>>(dst, src, N);

  cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess)
    throw std::runtime_error(cudaGetErrorString(err));
}

template <class Op, class T>
static void
ScalarAssign(T* dst, T a, size_t N)
{
  if (N == 0)
    return;
  dim3 threads(NUMCU_THREADS, 1, 1);
  dim3 blocks((N + NUMCU_THREADS - 1) / NUMCU_THREADS, 1, 1);
  knlScalarAssign<Op><<<blocks, threads>>>(dst, a, N);

  cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess)
    throw std::runtime_error(cudaGetErrorString(err));
}

template <class T>
void
add_assign(T* d, const T* s, size_t N)
{
  BinaryAssign<AddFunc>(d, s, N);
}

template <class T>
void
sub_assign(T* d, const T* s, size_t N)
{
  BinaryAssign<SubFunc>(d, s, N);
}

template <class T>
void
mult_assign(T* d, const T* s, size_t N)
{
  BinaryAssign<MultFunc>(d, s, N);
}

template <class T>
void
div_assign(T* d, const T* s, size_t N)
{
  BinaryAssign<DivFunc>(d, s, N);
}

template <class T>
void
add_assign_scalar(T* d, T a, size_t N)
{
  ScalarAssign<AddFunc>(d, a, N);
}

template <class T>
void
sub_assign_scalar(T* d, T a, size_t N)
{
  ScalarAssign<SubFunc>(d, a, N);
}

template <class T>
void
mult_assign_scalar(T* d, T a, size_t N)
{
  ScalarAssign<MultFunc>(d, a, N);
}

template <class T>
void
div_assign_scalar(T* d, T a, size_t N)
{
  ScalarAssign<DivFunc>(d, a, N);
}

template <class T>
void
CUDAxapyb(T* dst, const T* x, const T* y, T a, T b, const size_t N)
{
  if (N == 0)
    return;
  dim3 threads(NUMCU_THREADS, 1, 1);
  dim3 blocks((N + NUMCU_THREADS - 1) / NUMCU_THREADS, 1, 1);
  knlxapyb<<<blocks, threads>>>(dst, x, y, a, b, N);

  cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess)
    throw std::runtime_error(cudaGetErrorString(err));
}

// Function used that takes care of the GPU synchronization. If the sync fails, it throws an error.
void
sync_or_throw()
{
  const cudaError_t e = cudaDeviceSynchronize();
  if (e != cudaSuccess)
    throw std::runtime_error(std::string("CUDA kernel failed: ") + cudaGetErrorString(e));
}
} // namespace

template <class Op, class elemT>
bool
cuda_try_binary_assign(elemT* dst, const elemT* src, std::size_t N)
{
  if (N == 0 || dst == nullptr || src == nullptr || !onGPU(dst) || !onGPU(src))
    return false;
  if constexpr (std::is_same<Op, AddOp>::value)
    add_assign<elemT>(dst, src, N);
  else if constexpr (std::is_same<Op, SubOp>::value)
    sub_assign<elemT>(dst, src, N);
  else if constexpr (std::is_same<Op, MultOp>::value)
    mult_assign<elemT>(dst, src, N);
  else if constexpr (std::is_same<Op, DivOp>::value)
    div_assign<elemT>(dst, src, N);
  else
    return false;
  sync_or_throw();
  return true;
}

// explicit instantiations of operations
template bool cuda_try_binary_assign<AddOp>(float*, const float*, std::size_t);
template bool cuda_try_binary_assign<SubOp>(float*, const float*, std::size_t);
template bool cuda_try_binary_assign<MultOp>(float*, const float*, std::size_t);
template bool cuda_try_binary_assign<DivOp>(float*, const float*, std::size_t);

template <class Op, class elemT>
bool
cuda_try_scalar_assign(elemT* dst, elemT a, std::size_t N)
{
  if (N == 0 || dst == nullptr || !onGPU(dst))
    return false;
  if constexpr (std::is_same<Op, AddOp>::value)
    add_assign_scalar<elemT>(dst, a, N);
  else if constexpr (std::is_same<Op, SubOp>::value)
    sub_assign_scalar<elemT>(dst, a, N);
  else if constexpr (std::is_same<Op, MultOp>::value)
    mult_assign_scalar<elemT>(dst, a, N);
  else if constexpr (std::is_same<Op, DivOp>::value)
    div_assign_scalar<elemT>(dst, a, N);
  else
    return false;
  sync_or_throw();
  return true;
}

// explicit instantiations of scalar operations
template bool cuda_try_scalar_assign<AddOp>(float*, float, std::size_t);
template bool cuda_try_scalar_assign<SubOp>(float*, float, std::size_t);
template bool cuda_try_scalar_assign<MultOp>(float*, float, std::size_t);
template bool cuda_try_scalar_assign<DivOp>(float*, float, std::size_t);

template <class elemT>
bool
cuda_try_xapyb(elemT* dst, const elemT* x, const elemT* y, elemT a, elemT b, std::size_t N)
{
  if (N == 0 || !dst || !x || !y || !onGPU(dst) || !onGPU(x) || !onGPU(y))
    return false;
  CUDAxapyb<elemT>(dst, x, y, a, b, N);
  sync_or_throw();
  return true;
}
template bool cuda_try_xapyb<float>(float*, const float*, const float*, float, float, std::size_t);

END_NAMESPACE_STIR