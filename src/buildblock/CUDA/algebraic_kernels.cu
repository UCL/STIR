// CUDA kernels for element-wise operations on arrays

#include "stir/algebraic_kernels.h"
#include "cuvec.cuh"
#include <cuda_runtime.h>
#include <stdexcept>
#include <string>
#include "stir/cuda_utilities.h"

// Not the cleanest way, useful for testing
#ifndef NUMCU_THREADS
#  define NUMCU_THREADS 512
#endif
//

START_NAMESPACE_STIR

namespace
{

// Templated functors
struct AddAssignOp
{
  template <class T>
  __device__ T operator()(T lhs, T rhs) const
  {
    return (lhs + rhs);
  }
};

struct SubAssignOp
{
  template <class T>
  __device__ T operator()(T lhs, T rhs) const
  {
    return (lhs - rhs);
  }
};

struct MultAssignOp
{
  template <class T>
  __device__ T operator()(T lhs, T rhs) const
  {
    return (lhs * rhs);
  }
};

struct DivAssignOp
{
  template <class T>
  __device__ T operator()(T lhs, T rhs) const
  {
    return (lhs / rhs);
  }
};

// Classes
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
  BinaryAssign<AddAssignOp>(d, s, N);
}

template <class T>
void
sub_assign(T* d, const T* s, size_t N)
{
  BinaryAssign<SubAssignOp>(d, s, N);
}

template <class T>
void
mult_assign(T* d, const T* s, size_t N)
{
  BinaryAssign<MultAssignOp>(d, s, N);
}

template <class T>
void
div_assign(T* d, const T* s, size_t N)
{
  BinaryAssign<DivAssignOp>(d, s, N);
}

template <class T>
void
add_assign_scalar(T* d, T a, size_t N)
{
  ScalarAssign<AddAssignOp>(d, a, N);
}

template <class T>
void
sub_assign_scalar(T* d, T a, size_t N)
{
  ScalarAssign<SubAssignOp>(d, a, N);
}

template <class T>
void
mult_assign_scalar(T* d, T a, size_t N)
{
  ScalarAssign<MultAssignOp>(d, a, N);
}

template <class T>
void
div_assign_scalar(T* d, T a, size_t N)
{
  ScalarAssign<DivAssignOp>(d, a, N);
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

bool
cuda_try_binary_assign(CudaOp op, float* dst, const float* src, std::size_t N)
{
  if (N == 0 || dst == nullptr || src == nullptr || !onGPU(dst) || !onGPU(src))
    return false;
  switch (op)
    {
    case CudaOp::Add:
      add_assign<float>(dst, src, N);
      break;
    case CudaOp::Sub:
      sub_assign<float>(dst, src, N);
      break;
    case CudaOp::Mult:
      mult_assign<float>(dst, src, N);
      break;
    case CudaOp::Div:
      div_assign<float>(dst, src, N);
      break;
    }
  sync_or_throw();
  return true;
}

bool
cuda_try_scalar_assign(CudaOp op, float* dst, float a, std::size_t N)
{
  if (N == 0 || dst == nullptr || !onGPU(dst))
    return false;
  switch (op)
    {
    case CudaOp::Add:
      add_assign_scalar<float>(dst, a, N);
      break;
    case CudaOp::Sub:
      sub_assign_scalar<float>(dst, a, N);
      break;
    case CudaOp::Mult:
      mult_assign_scalar<float>(dst, a, N);
      break;
    case CudaOp::Div:
      div_assign_scalar<float>(dst, a, N);
      break;
    }
  sync_or_throw();
  return true;
}

bool
cuda_try_xapyb(float* dst, const float* x, const float* y, float a, float b, std::size_t N)
{
  if (N == 0 || !dst || !x || !y || !onGPU(dst) || !onGPU(x) || !onGPU(y))
    return false;
  CUDAxapyb<float>(dst, x, y, a, b, N);
  sync_or_throw();
  return true;
}

END_NAMESPACE_STIR