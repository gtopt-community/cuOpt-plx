/* clang-format off */
/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 Marcelo Matus.
 * SPDX-License-Identifier: Apache-2.0
 */
/* clang-format on */
#pragma once

#include <cuopt/error.hpp>

#include <raft/util/cudart_utils.hpp>

#include <cuda_runtime.h>

#include <exception>
#include <new>
#include <optional>
#include <string>

namespace cuopt {

// After some errors (an illegal memory access, a hardware or driver fault) CUDA destroys its
// context, and every later call of the process returns the same error. Only a new process gets the
// GPU back. A host without a usable GPU has no context to begin with. A solve asks for it first:
// one query, which waits for nothing.

inline bool gpu_is_unusable(cudaError_t query_result)
{
  return query_result != cudaSuccess && query_result != cudaErrorNotReady;
}

// The errors of a context that could not be created: nothing was lost
inline bool gpu_never_started(cudaError_t query_result)
{
  switch (query_result) {
    case cudaErrorMemoryAllocation:
    case cudaErrorInitializationError:
    case cudaErrorStubLibrary:
    case cudaErrorInsufficientDriver:
    case cudaErrorCallRequiresNewerDriver:
    case cudaErrorDevicesUnavailable:
    case cudaErrorIncompatibleDriverContext:
    case cudaErrorNoDevice:
    case cudaErrorInvalidDevice:
    case cudaErrorDeviceNotLicensed:
    case cudaErrorSoftwareValidityNotEstablished:
    case cudaErrorStartupFailure:
    case cudaErrorOperatingSystem:
    case cudaErrorSystemNotReady:
    case cudaErrorSystemDriverMismatch:
    case cudaErrorCompatNotSupportedOnDevice:
    case cudaErrorMpsConnectionFailed:
    case cudaErrorMpsServerNotReady:
    case cudaErrorMpsMaxClientsReached:
    case cudaErrorMpsMaxConnectionsReached: return true;
    default: return false;
  }
}

inline std::string unusable_gpu_message(cudaError_t query_result)
{
  if (gpu_never_started(query_result)) {
    return "No GPU can be used (CUDA error " + std::to_string(static_cast<int>(query_result)) +
           ", " + cudaGetErrorString(query_result) +
           "). Check the GPU, its free memory and its driver, or use a CPU solver.";
  }
  return "The GPU context of this process is lost since an earlier error (CUDA error " +
         std::to_string(static_cast<int>(query_result)) + ", " + cudaGetErrorString(query_result) +
         "). No further GPU solve is possible in this process: start a new one or use a CPU "
         "solver.";
}

inline void expect_gpu_context(cudaStream_t stream)
{
  if (const cudaError_t result = cudaStreamQuery(stream); gpu_is_unusable(result)) {
    throw logic_error(unusable_gpu_message(result), error_type_t::RuntimeError);
  }
}

// The error that a solve returns for an exception of the GPU libraries; none for another exception.
// After a lost context each library reports the next failed call with a type of its own, Thrust and
// RMM too (even as a failed allocation), so the context is looked at first.
inline std::optional<logic_error> gpu_failure(const std::exception& e, cudaStream_t stream)
{
  if (const cudaError_t result = cudaStreamQuery(stream); gpu_is_unusable(result)) {
    return logic_error(unusable_gpu_message(result), error_type_t::RuntimeError);
  }
  if (dynamic_cast<const raft::cuda_error*>(&e) != nullptr) {
    return logic_error(std::string("GPU error: ") + e.what(), error_type_t::RuntimeError);
  }
  if (dynamic_cast<const std::bad_alloc*>(&e) != nullptr) {
    return logic_error("Memory allocation failed", error_type_t::RuntimeError);
  }
  return std::nullopt;
}

}  // namespace cuopt
