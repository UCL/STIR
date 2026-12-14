#ifndef __stir_CUDA_ALGEBRAIC_KERNELS_H__
#define __stir_CUDA_ALGEBRAIC_KERNELS_H__

#include "stir/common.h"
#include <cstddef>

START_NAMESPACE_STIR

// Operation selector, used by Array to tell which operation to use.
// Selects the op in the cuda_try_ functions below.
enum class CudaOp
{
  Add,
  Sub,
  Mult,
  Div
};

// Functions that let Array run operations on GPU. Try to do dst (op)= src on the GPU. Returns false (and does nothing) if N==0 or
// if either pointer is not GPU-accessible (device or managed memory).
bool cuda_try_binary_assign(CudaOp op, float* dst, const float* src, std::size_t N);
//! Same for dst (op)= a
bool cuda_try_scalar_assign(CudaOp op, float* dst, float a, std::size_t N);
//! Same for dst = x*a + y*b
bool cuda_try_xapyb(float* dst, const float* x, const float* y, float a, float b, std::size_t N);

END_NAMESPACE_STIR

#endif // __stir_CUDA_ALGEBRAIC_KERNELS_H__