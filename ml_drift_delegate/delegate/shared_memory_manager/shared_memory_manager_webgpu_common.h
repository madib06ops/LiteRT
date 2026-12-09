// Copyright 2026 Google LLC.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//      http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#ifndef THIRD_PARTY_ODML_LITERT_ML_DRIFT_DELEGATE_SHARED_MEMORY_MANAGER_SHARED_MEMORY_MANAGER_WEBGPU_COMMON_H_
#define THIRD_PARTY_ODML_LITERT_ML_DRIFT_DELEGATE_SHARED_MEMORY_MANAGER_SHARED_MEMORY_MANAGER_WEBGPU_COMMON_H_

#include <atomic>
#include <cstddef>
#include <functional>
#include <memory>
#include <utility>

#include "absl/base/thread_annotations.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/synchronization/mutex.h"  // from @com_google_absl
#include "absl/synchronization/notification.h"  // from @com_google_absl
#include "ml_drift/common/executor.h"  // from @ml_drift
#include "ml_drift/common/task/gpu_tensor.h"  // from @ml_drift
#include "ml_drift/common/task/tensor_desc.h"  // from @ml_drift
#include "ml_drift/webgpu/execution_environment.h"  // from @ml_drift
#include "ml_drift/webgpu/spatial_tensor.h"  // from @ml_drift
#include "ml_drift_delegate/delegate/shared_memory_manager/shared_memory_manager.h"

namespace ml_drift {
namespace webgpu {
class NotifiedTensor : public SpatialTensor {
 public:
#ifndef __EMSCRIPTEN__
  void set_upload_notification(
      std::shared_ptr<absl::Notification> upload_notification) {
    upload_notification_ = std::move(upload_notification);
  }

  std::shared_ptr<absl::Notification> upload_notification() const {
    return upload_notification_;
  }

  void set_upload_status(std::shared_ptr<absl::Status> upload_status) {
    upload_status_ = std::move(upload_status);
  }

  std::shared_ptr<absl::Status> upload_status() const { return upload_status_; }
#endif  // !__EMSCRIPTEN__

 private:
#ifndef __EMSCRIPTEN__
  std::shared_ptr<absl::Notification> upload_notification_;
  std::shared_ptr<absl::Status> upload_status_;
#endif  // !__EMSCRIPTEN__
};
}  // namespace webgpu

namespace webgpu_internal {

#ifndef __EMSCRIPTEN__
// Ref-counted owner for BufferHostMappedPointer backing memory or release
// callbacks. Dawn's Metal backend schedules disposeCallback asynchronously via
// CallbackTaskManager on allocation failure, whereas Vulkan/D3D12/Null do not
// invoke it on CreateBuffer failure. Holding one ref across CreateBuffer() and
// one ref for Dawn's disposeCallback guarantees cleanup runs exactly once.
class HostMappedDisposer {
 public:
  explicit HostMappedDisposer(std::function<void()> cleanup)
      : cleanup_(std::move(cleanup)) {}

  static void OnDawnDispose(void* userdata) {
    auto* self = static_cast<HostMappedDisposer*>(userdata);
    if (self == nullptr) {
      return;
    }
    self->RunCleanupOnce();
    self->ReleaseRef();
  }

  void OnCreateSucceeded() { ReleaseRef(); }

  // Runs cleanup once (if Dawn has not already run it) and releases the
  // caller's ref. When `dawn_may_invoke_dispose` is true (e.g., Metal, where
  // another thread's device.Tick() can dequeue the failure CallbackTask before
  // our Tick() and invoke OnDawnDispose after OnCreateFailed() returns), Dawn's
  // ref is retained so a racing OnDawnDispose() cannot use-after-free.
  void OnCreateFailed(bool dawn_may_invoke_dispose) {
    const bool ran_here = RunCleanupOnce();
    if (!dawn_may_invoke_dispose && ran_here) {
      // Dawn will never invoke OnDawnDispose, so release Dawn's unused ref.
      ReleaseRef();
    }
    ReleaseRef();
  }

 private:
  bool RunCleanupOnce() {
    if (!disposed_.exchange(true, std::memory_order_acq_rel)) {
      std::function<void()> cleanup = std::move(cleanup_);
      if (cleanup) {
        cleanup();
      }
      return true;
    }
    return false;
  }

  void ReleaseRef() {
    if (ref_count_.fetch_sub(1, std::memory_order_acq_rel) == 1) {
      delete this;
    }
  }

  std::function<void()> cleanup_;
  std::atomic<bool> disposed_{false};
  std::atomic<int> ref_count_{2};
};

// Bounds total in-flight host-mapped staging bytes across concurrent weight
// uploads so staging copies do not double peak RAM / Vulkan GTT memory usage.
class StagingUploadBudget {
 public:
  static constexpr size_t kDefaultMaxInFlightBytes = 64ULL * 1024 * 1024;

  class Lease {
   public:
    Lease() = default;
    Lease(StagingUploadBudget* budget, size_t bytes)
        : budget_(budget), bytes_(bytes) {}
    Lease(const Lease&) = delete;
    Lease& operator=(const Lease&) = delete;
    Lease(Lease&& other) noexcept
        : budget_(std::exchange(other.budget_, nullptr)),
          bytes_(std::exchange(other.bytes_, 0)) {}
    Lease& operator=(Lease&& other) noexcept {
      if (this != &other) {
        Release();
        budget_ = std::exchange(other.budget_, nullptr);
        bytes_ = std::exchange(other.bytes_, 0);
      }
      return *this;
    }
    ~Lease() { Release(); }

    void Release() {
      if (budget_ != nullptr) {
        budget_->Release(bytes_);
        budget_ = nullptr;
        bytes_ = 0;
      }
    }

   private:
    StagingUploadBudget* budget_ = nullptr;
    size_t bytes_ = 0;
  };

  explicit StagingUploadBudget(size_t max_in_flight_bytes)
      : max_in_flight_bytes_(max_in_flight_bytes) {}

  // Blocks until `bytes` fits within the cap or no other staging buffer is in
  // flight (so a single tensor larger than the cap never deadlocks).
  // Callers must not invoke Acquire() on an upload executor thread that is
  // responsible for releasing other in-flight leases (e.g., on a single-thread
  // executor), or it can self-deadlock.
  Lease Acquire(size_t bytes);

  size_t in_flight_bytes() const;
  size_t max_in_flight_bytes() const;

 private:
  void Release(size_t bytes);

  mutable absl::Mutex mutex_;
  const size_t max_in_flight_bytes_;
  size_t in_flight_bytes_ ABSL_GUARDED_BY(mutex_) = 0;
};
#endif  // !__EMSCRIPTEN__

enum class UploadScheduling {
  kAllowInline,
  kRequireExecutor,
};

absl::Status CopyBufferToBuffer(
    const webgpu::ExecutionEnvironment* env, const TensorDescriptor& desc,
    size_t page_adjusted_offset,
    ::litert::ml_drift::ReleaseDataCallback release_data_callback,
    webgpu::SpatialTensor* tensor);

absl::Status CreateSharedWebGpuTensor(
    const webgpu::ExecutionEnvironment& env, TensorDescriptor& tensor_desc,
    size_t page_adjusted_offset,
    ::litert::ml_drift::ReleaseDataCallback release_data_callback,
    bool has_prepacked_tflite_tensors, Executor* upload_executor,
    UploadScheduling upload_scheduling,
    std::unique_ptr<GpuSpatialTensor>& tensor);

}  // namespace webgpu_internal
}  // namespace ml_drift

#endif  // THIRD_PARTY_ODML_LITERT_ML_DRIFT_DELEGATE_SHARED_MEMORY_MANAGER_SHARED_MEMORY_MANAGER_WEBGPU_COMMON_H_
