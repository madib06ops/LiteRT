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

#include "ml_drift_delegate/delegate/shared_memory_manager/shared_memory_manager_webgpu_common.h"

#include <memory>

#include "absl/synchronization/notification.h"  // from @com_google_absl
#include "ml_drift/common/executor.h"  // from @ml_drift
#include "ml_drift/common/task/gpu_tensor.h"  // from @ml_drift
#include "ml_drift/common/task/tensor_desc.h"  // from @ml_drift
#include "ml_drift/webgpu/execution_environment.h"  // from @ml_drift
#include "ml_drift/webgpu/spatial_tensor.h"  // from @ml_drift

#ifdef _WIN32
#include <windows.h>
#endif

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <utility>

#include "absl/base/no_destructor.h"  // from @com_google_absl
#include "absl/cleanup/cleanup.h"  // from @com_google_absl
#include "absl/log/absl_check.h"  // from @com_google_absl
#include "absl/log/absl_log.h"  // from @com_google_absl
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_macros.h"  // from @com_google_absl
#include "absl/status/statusor.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "absl/synchronization/mutex.h"  // from @com_google_absl
#include "absl/time/time.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "ml_drift/common/data_type.h"  // from @ml_drift
#include "ml_drift/common/types.h"  // from @ml_drift
#include "ml_drift/common/util.h"  // from @ml_drift
#include "ml_drift/webgpu/instance.h"  // from @ml_drift
#include "ml_drift/webgpu/webgpu_headers.h"  // from @ml_drift
#include "ml_drift_delegate/delegate/shared_memory_manager/shared_memory_manager.h"
#include "ml_drift_delegate/delegate/unowned_tensor_desc.h"
#include "ml_drift_delegate/delegate/webgpu_oom_check.h"

namespace ml_drift {
namespace webgpu_internal {
namespace {

#ifndef __EMSCRIPTEN__
#ifdef _WIN32
// Dawn requires larger alignment on Windows than other platforms.
constexpr size_t kAlignment = 65536;
#else
constexpr size_t kAlignment = 4096;
#endif

void FreeHostMappedMemory(void* ptr) {
  if (ptr == nullptr) {
    return;
  }
#if defined(_WIN32)
  VirtualFree(ptr, 0, MEM_RELEASE);
#else
  free(ptr);
#endif
}

// Returns whether Dawn may still invoke
// BufferHostMappedPointer::disposeCallback after a failed CreateBuffer() +
// Check() sequence. Frontend validation failures (InvalidArgument) fail before
// backend buffer initialization on all platforms. On Apple, Metal schedules
// disposeCallback asynchronously via CallbackTaskManager if
// newBufferWithBytesNoCopy fails; non-Apple backends never register it when
// CreateBuffer fails, so keep Dawn's ref only if PopErrorScope itself failed
// (meaning CreateBuffer may have succeeded before timeout or device loss).
bool DawnMayDisposeAfterCreateFailure(const absl::Status& check_status) {
  if (absl::IsInvalidArgument(check_status)) {
    return false;
  }
#if defined(__APPLE__)
  return true;
#else
  return absl::IsUnavailable(check_status) ||
         absl::IsDeadlineExceeded(check_status);
#endif
}

// Waits for submitted work on `queue` to complete, keeping the callback state
// on the heap so a timed-out WaitAnyOnly callback invoked later at instance
// shutdown cannot write to a destroyed stack frame.
absl::Status WaitForQueueWorkDone(const wgpu::Queue& queue,
                                  const wgpu::Device& device,
                                  absl::Duration timeout) {
  auto status = std::make_shared<wgpu::QueueWorkDoneStatus>(
      wgpu::QueueWorkDoneStatus::Success);
  wgpu::Future future = queue.OnSubmittedWorkDone(
      wgpu::CallbackMode::WaitAnyOnly,
      [status](wgpu::QueueWorkDoneStatus s, wgpu::StringView) { *status = s; });
  ABSL_RETURN_IF_ERROR(webgpu::Instance::Wait(device, future, timeout));
  switch (*status) {
    case wgpu::QueueWorkDoneStatus::Success:
      return absl::OkStatus();
    case wgpu::QueueWorkDoneStatus::CallbackCancelled:
      return absl::UnavailableError(
          "WebGPU queue work callback was cancelled (device may be lost).");
    default:
      return absl::InternalError(
          absl::StrCat("WebGPU queue work failed with status ",
                       static_cast<int>(*status), "."));
  }
}

StagingUploadBudget& DefaultStagingUploadBudget() {
  static absl::NoDestructor<StagingUploadBudget> budget(
      StagingUploadBudget::kDefaultMaxInFlightBytes);
  return *budget;
}

// Copies `data` into a wgpu::Buffer using the BufferHostMappedPointer extension
// which can create a buffer directly from a memory region. This allows for fast
// uploading of data on a thread because it does not require acquiring the
// internal WebGPU lock.
absl::StatusOr<wgpu::Buffer> CreateOwnedDataBuffer(
    const wgpu::Device& device, absl::Span<const uint8_t> data,
    size_t min_size) {
  size_t size = std::max(data.size(), min_size);
  // BufferHostMappedPointer requires aligned non-zero buffers.
  size_t aligned_size = AlignByN(std::max<size_t>(size, 1), kAlignment);
#if defined(_WIN32)
  uint8_t* data_copy = static_cast<uint8_t*>(VirtualAlloc(
      nullptr, aligned_size, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE));
  if (data_copy == nullptr) {
    return absl::ResourceExhaustedError(absl::StrCat(
        "Failed to allocate ", aligned_size, " bytes for WebGPU staging."));
  }
#else
  void* data_copy_void_ptr = nullptr;
  if (int rc = posix_memalign(  // NOLINT: posix_memalign is in stdlib
          &data_copy_void_ptr, kAlignment, aligned_size);
      rc != 0 || data_copy_void_ptr == nullptr) {
    return absl::ResourceExhaustedError(
        absl::StrCat("posix_memalign failed for ", aligned_size,
                     " bytes (rc=", rc, ") for WebGPU staging."));
  }
  uint8_t* data_copy = static_cast<uint8_t*>(data_copy_void_ptr);
#endif
  if (!data.empty()) {
    memcpy(data_copy, data.data(), data.size());
  }
  auto* disposer = new HostMappedDisposer(
      [data_copy]() { FreeHostMappedMemory(data_copy); });
  wgpu::BufferHostMappedPointer host_mapped_desc;
  host_mapped_desc.pointer = data_copy;
  host_mapped_desc.disposeCallback = &HostMappedDisposer::OnDawnDispose;
  host_mapped_desc.userdata = disposer;
  wgpu::BufferDescriptor buffer_desc = {
      .nextInChain = &host_mapped_desc,
      .usage = wgpu::BufferUsage::MapWrite | wgpu::BufferUsage::CopySrc,
      .size = aligned_size,
  };
  wgpu::Buffer buffer;
  absl::Status oom_status;
  {
    ::litert::ml_drift::ScopedWebGpuOomCheck oom_check(device);
    buffer = device.CreateBuffer(&buffer_desc);
    oom_status = oom_check.Check("CreateOwnedDataBuffer");
  }
  if (!oom_status.ok() || !buffer) {
    if (buffer) {
      buffer.Destroy();
      buffer = nullptr;
    }
    device.Tick();
    disposer->OnCreateFailed(DawnMayDisposeAfterCreateFailure(oom_status));
    return !oom_status.ok() ? oom_status
                            : absl::ResourceExhaustedError(absl::StrCat(
                                  "Failed to create ", aligned_size,
                                  "-byte host-mapped WebGPU staging buffer."));
  }
  disposer->OnCreateSucceeded();
  return buffer;
}

absl::Status CreateTensorFromDescriptorChecked(const wgpu::Device& device,
                                               const TensorDescriptor& desc,
                                               webgpu::SpatialTensor* tensor,
                                               absl::string_view context) {
  ::litert::ml_drift::ScopedWebGpuOomCheck oom_check(device);
  absl::Status status = tensor->CreateFromDescriptor(device, desc);
  if (!status.ok()) {
    return status;
  }
  if (absl::Status oom_status = oom_check.Check(context); !oom_status.ok()) {
    tensor->Release();
    device.Tick();
    return oom_status;
  }
  return absl::OkStatus();
}

// This is a simplified version of the logic from
// LlmWebGpu::CreateModelTensor().
absl::Status UploadPrepackedTensor(const webgpu::ExecutionEnvironment& env,
                                   TensorDescriptor& desc, Executor* executor,
                                   bool has_prepacked_tflite_tensors,
                                   size_t page_adjusted_offset,
                                   webgpu::NotifiedTensor* tensor) {
  (void)page_adjusted_offset;
  wgpu::Device device = env.device();
  // Tick the device to allow freeing any staging buffers.
  device.Tick();
  TensorDescriptor desc_no_data;
  desc.CopyWithoutData(&desc_no_data);
  ABSL_RETURN_IF_ERROR(CreateTensorFromDescriptorChecked(
      device, desc_no_data, tensor, "UploadPrepackedTensor"));

  absl::Span<const uint8_t> weights_data = desc.GetData();
  wgpu::Texture dst_texture = tensor->GetTextureHandle();
  wgpu::Buffer dst_buffer = tensor->GetBufferHandle();
  wgpu::Queue queue = env.queue();
  uint32_t offset = 0;

  // Calculate the bytes per aligned row for the buffer we are using to
  // copy the data to the texture. The row size is the size of the pixel
  // times the number of pixels in the row. This will allow WebGPU to know what
  // it should be copying.
  int pixel_size = SizeOf(desc.GetDataType()) * 4;
  int3 region = desc.GetFullTensorRegion();
  const uint32_t bytes_per_row = pixel_size * region.x;
  // from spec: "texelCopyBufferInfo.bytesPerRow must be a multiple of 256."
  const uint32_t bytes_per_row_aligned = AlignByN(bytes_per_row, 256);
  const uint32_t rows_per_image = region.y;
  size_t min_owned_buffer_size = 0;
  if (dst_texture) {
    // For all rows except the last one, we need to add enough bytes to store
    // the padding and alignment that bytesPerRow requires.
    if (rows_per_image > 1) {
      min_owned_buffer_size += bytes_per_row_aligned * (rows_per_image - 1);
    }
    // Add only the required bytes for the last row.
    min_owned_buffer_size += bytes_per_row;
  }
  const size_t staging_bytes = AlignByN(
      std::max<size_t>(std::max(weights_data.size(), min_owned_buffer_size), 1),
      kAlignment);

  wgpu::Buffer buffer;
  // Shared pointer so the move-only budget lease can be captured by
  // std::function<void()> scheduled onto `executor`.
  std::shared_ptr<StagingUploadBudget::Lease> staging_lease;
  // If the buffer is prepacked, it is likely mmapped and it will still be
  // available for reading when the thread is run. If the buffer was serialized,
  // it is not mmapped and will not survive until the upload thread is run so we
  // need to copy it to a buffer on the main thread.
  bool copy_buffer_on_main_thread = !has_prepacked_tflite_tensors;
  if (copy_buffer_on_main_thread) {
    staging_lease = std::make_shared<StagingUploadBudget::Lease>(
        DefaultStagingUploadBudget().Acquire(staging_bytes));
    auto buffer_or =
        CreateOwnedDataBuffer(device, weights_data, min_owned_buffer_size);
    if (!buffer_or.ok()) {
      staging_lease->Release();
      tensor->Release();
      device.Tick();
      return buffer_or.status();
    }
    buffer = std::move(*buffer_or);
  }

  auto upload_notification = std::make_shared<absl::Notification>();
  auto upload_status = std::make_shared<absl::Status>(absl::OkStatus());
  tensor->set_upload_notification(upload_notification);
  tensor->set_upload_status(upload_status);

  auto fn = [device, queue, dst_texture, dst_buffer, weights_data, region,
             offset, bytes_per_row_aligned, rows_per_image,
             min_owned_buffer_size, staging_bytes, copy_buffer_on_main_thread,
             buffer, staging_lease, upload_notification,
             upload_status]() mutable {
    absl::Cleanup finish = [&]() {
      // Drop the staging lease before waking waiters so freed budget is
      // immediately visible, and always notify so Dispatch() cannot hang.
      if (staging_lease) {
        staging_lease->Release();
      }
      upload_notification->Notify();
    };

    wgpu::Buffer owned_buffer;
    if (copy_buffer_on_main_thread) {
      owned_buffer = std::move(buffer);
    } else {
      staging_lease = std::make_shared<StagingUploadBudget::Lease>(
          DefaultStagingUploadBudget().Acquire(staging_bytes));
      auto buffer_or =
          CreateOwnedDataBuffer(device, weights_data, min_owned_buffer_size);
      if (!buffer_or.ok()) {
        ABSL_LOG(ERROR) << "Failed to allocate WebGPU staging buffer: "
                        << buffer_or.status();
        *upload_status = buffer_or.status();
        return;
      }
      owned_buffer = std::move(*buffer_or);
      ::ml_drift::MadviseData(const_cast<uint8_t*>(weights_data.data()),
                              weights_data.size());
    }

    wgpu::CommandEncoder encoder = device.CreateCommandEncoder();
    if (dst_texture) {
      wgpu::Extent3D copy_size = {
          .width = static_cast<uint32_t>(region.x),
          .height = static_cast<uint32_t>(region.y),
          .depthOrArrayLayers = static_cast<uint32_t>(region.z),
      };
      wgpu::TexelCopyTextureInfo copy_texture = {
          .texture = dst_texture,
      };
      wgpu::TexelCopyBufferInfo copy_buffer = {
          .layout =
              {
                  .offset = offset,
                  .bytesPerRow = bytes_per_row_aligned,
                  .rowsPerImage = rows_per_image,
              },
          .buffer = owned_buffer,
      };

      encoder.CopyBufferToTexture(&copy_buffer, &copy_texture, &copy_size);
    } else {
      encoder.CopyBufferToBuffer(owned_buffer, 0, dst_buffer, 0,
                                 weights_data.size());
    }

    auto cb = encoder.Finish();
    queue.Submit(1, &cb);
    // Best-effort wait for the copy to complete, then explicitly destroy the
    // host-mapped staging buffer and tick Dawn so its VkDeviceMemory and host
    // copy are reclaimed promptly rather than accumulating across all model
    // weights. On timeout, the copy was already submitted (the shared queue may
    // be busy with other work) and Dawn defers freeing destroyed buffers until
    // in-flight GPU work completes, so only propagate non-timeout errors.
    if (absl::Status wait_status =
            WaitForQueueWorkDone(queue, device, absl::Seconds(10));
        !wait_status.ok()) {
      if (absl::IsDeadlineExceeded(wait_status)) {
        ABSL_LOG(WARNING) << "Timed out waiting for WebGPU weight upload "
                             "reclamation; deferring cleanup to Dawn: "
                          << wait_status;
      } else {
        ABSL_LOG(ERROR) << "Failed waiting for WebGPU weight upload: "
                        << wait_status;
        *upload_status = wait_status;
      }
    }
    owned_buffer.Destroy();
    owned_buffer = nullptr;
    device.Tick();
  };
  if (executor) {
    executor->Schedule(std::move(fn));
    device.Tick();
    return absl::OkStatus();
  }
  fn();
  device.Tick();
  if (!upload_status->ok()) {
    tensor->Release();
    device.Tick();
  }
  return *upload_status;
}
#endif  // !__EMSCRIPTEN__

}  // namespace

#if !defined(__EMSCRIPTEN__)
StagingUploadBudget::Lease StagingUploadBudget::Acquire(size_t bytes) {
  if (bytes == 0) {
    return Lease();
  }
  absl::MutexLock lock(mutex_);
  struct WaitState {
    const StagingUploadBudget* budget;
    size_t bytes;
  } state{this, bytes};
  mutex_.Await(absl::Condition(
      +[](WaitState* s) {
        s->budget->mutex_.AssertHeld();
        return s->budget->in_flight_bytes_ == 0 ||
               (s->bytes <= s->budget->max_in_flight_bytes_ &&
                s->budget->in_flight_bytes_ <=
                    s->budget->max_in_flight_bytes_ - s->bytes);
      },
      &state));
  in_flight_bytes_ += bytes;
  return Lease(this, bytes);
}

void StagingUploadBudget::Release(size_t bytes) {
  absl::MutexLock lock(mutex_);
  ABSL_DCHECK_GE(in_flight_bytes_, bytes);
  if (bytes >= in_flight_bytes_) {
    in_flight_bytes_ = 0;
  } else {
    in_flight_bytes_ -= bytes;
  }
}

size_t StagingUploadBudget::in_flight_bytes() const {
  absl::MutexLock lock(mutex_);
  return in_flight_bytes_;
}

size_t StagingUploadBudget::max_in_flight_bytes() const {
  return max_in_flight_bytes_;
}

// Copies `desc` into a wgpu::Buffer using the BufferHostMappedPointer extension
// which can create a buffer directly from a memory region. This allows for fast
// uploading of data because it does not require creating extra copies of the
// data.
absl::Status CopyBufferToBuffer(
    const webgpu::ExecutionEnvironment* env, const TensorDescriptor& desc,
    size_t page_adjusted_offset,
    ::litert::ml_drift::ReleaseDataCallback release_data_callback,
    webgpu::SpatialTensor* tensor) {
  // data points to the start of the buffer data.
  const uint8_t* data = desc.GetData().data();
  // size is the size of the buffer data.
  size_t size = desc.GetData().size();
  // offset is the offset of the buffer data within the mmap region.
  const size_t offset = page_adjusted_offset;
  // raw_data points to the start of the mmap region.
  const uint8_t* raw_data = data - offset;
  // raw_size is the size of the entire mmap region not just the buffer data.
  // BufferHostMappedPointer requires the wrapped size to be aligned, so round
  // up. This is safe because the data is mmap'd, and mmap maps whole pages.
  size_t raw_size = AlignByN(size + offset, kAlignment);

  // If an integrated GPU is being used, the host mapped buffer can be
  // directly used instead of copying to individual GPU buffers.
  const bool is_integrated_gpu = env->GetInfo().webgpu_info.is_integrated_gpu;
  wgpu::BufferHostMappedPointer host_mapped_desc;
  host_mapped_desc.pointer = const_cast<uint8_t*>(raw_data);

  // The disposeCallback is called after the buffer is no longer in use. Pass it
  // the release_data_callback which will release the mmap'd memory.
  HostMappedDisposer* disposer = nullptr;
  if (release_data_callback) {
    auto* raw_callback = release_data_callback.release();
    disposer = new HostMappedDisposer([raw_callback]() {
      (*raw_callback)();
      delete raw_callback;
    });
    host_mapped_desc.disposeCallback = &HostMappedDisposer::OnDawnDispose;
    host_mapped_desc.userdata = disposer;
  }

  wgpu::BufferDescriptor buffer_desc = {
      .nextInChain = &host_mapped_desc,
      .usage = wgpu::BufferUsage::MapWrite | wgpu::BufferUsage::CopySrc,
      .size = raw_size,
  };
  if (is_integrated_gpu) {
    buffer_desc.usage = wgpu::BufferUsage::CopyDst |
                        wgpu::BufferUsage::CopySrc | wgpu::BufferUsage::Storage;
  }

  wgpu::Buffer owned_data_buffer;
  absl::Status oom_status;
  {
    ::litert::ml_drift::ScopedWebGpuOomCheck oom_check(env->device());
    owned_data_buffer = env->device().CreateBuffer(&buffer_desc);
    oom_status = oom_check.Check("CopyBufferToBuffer");
  }
  if (!oom_status.ok() || !owned_data_buffer) {
    if (owned_data_buffer) {
      owned_data_buffer.Destroy();
      owned_data_buffer = nullptr;
    }
    env->device().Tick();
    if (disposer != nullptr) {
      disposer->OnCreateFailed(DawnMayDisposeAfterCreateFailure(oom_status));
    }
    return !oom_status.ok() ? oom_status
                            : absl::ResourceExhaustedError(absl::StrCat(
                                  "Failed to create ", raw_size,
                                  "-byte host-mapped WebGPU buffer."));
  }
  if (disposer != nullptr) {
    disposer->OnCreateSucceeded();
  }

  TensorDescriptor desc_no_data;
  desc.CopyWithoutData(&desc_no_data);
  if (owned_data_buffer.GetUsage() & wgpu::BufferUsage::Storage) {
    absl::Status status =
        tensor->CreateFromBuffer(owned_data_buffer, offset, desc_no_data);
    if (!status.ok()) {
      owned_data_buffer.Destroy();
      env->device().Tick();
    }
    return status;
  } else {
    if (absl::Status status = CreateTensorFromDescriptorChecked(
            env->device(), desc_no_data, tensor, "CopyBufferToBuffer");
        !status.ok()) {
      owned_data_buffer.Destroy();
      env->device().Tick();
      return status;
    }
    wgpu::CommandEncoder encoder = env->device().CreateCommandEncoder();
    encoder.CopyBufferToBuffer(owned_data_buffer, offset,
                               tensor->GetBufferHandle(), 0,
                               desc.GetData().size());
    wgpu::CommandBuffer cb = encoder.Finish();
    env->queue().Submit(1, &cb);
    absl::Status wait_status =
        WaitForQueueWorkDone(env->queue(), env->device(), absl::Seconds(10));
    if (absl::IsDeadlineExceeded(wait_status)) {
      ABSL_LOG(WARNING) << "Timed out waiting for CopyBufferToBuffer "
                           "reclamation; deferring cleanup to Dawn: "
                        << wait_status;
      wait_status = absl::OkStatus();
    }
    owned_data_buffer.Destroy();
    owned_data_buffer = nullptr;
    if (!wait_status.ok()) {
      tensor->Release();
    }
    env->device().Tick();
    return wait_status;
  }
}
#endif  // !__EMSCRIPTEN__

absl::Status CreateSharedWebGpuTensor(
    const webgpu::ExecutionEnvironment& env, TensorDescriptor& tensor_desc,
    size_t page_adjusted_offset,
    ::litert::ml_drift::ReleaseDataCallback release_data_callback,
    bool has_prepacked_tflite_tensors, Executor* upload_executor,
    UploadScheduling upload_scheduling,
    std::unique_ptr<GpuSpatialTensor>& tensor) {
  if (tensor) {
    return absl::InternalError("Tensor is already initialized.");
  }
#if defined(__EMSCRIPTEN__)
  tensor = std::make_unique<webgpu::SpatialTensor>();
#else  // defined(__EMSCRIPTEN__)
  tensor = std::make_unique<webgpu::NotifiedTensor>();

  // TODO: b/423950292 - Support other data types.
  bool is_supported_texture =
      tensor_desc.GetStorageType() == TensorStorageType::kTexture2D &&
      tensor_desc.GetDataType() == DataType::kUint16;
  if (is_supported_texture) {
    // UploadPrepackedTensor() copies via CopyBufferToTexture(), which requires
    // bytesPerRow to be a multiple of 256. Fall back to CreateFromDescriptor()
    // (queue.WriteTexture) when tightly packed rows are not 256-byte aligned.
    const int width = tensor_desc.GetFullTensorRegion().x;
    is_supported_texture =
        width > 0 &&
        (static_cast<size_t>(SizeOf(tensor_desc.GetDataType())) * 4 * width) %
                256 ==
            0;
  }
  bool is_quantized_buffer =
      tensor_desc.GetStorageType() == TensorStorageType::kBuffer &&
      (tensor_desc.GetDataType() == DataType::kUint2 ||
       tensor_desc.GetDataType() == DataType::kUint4 ||
       tensor_desc.GetDataType() == DataType::kUint8);
  const bool has_host_mapped_pointer =
      env.device().HasFeature(wgpu::FeatureName::HostMappedPointer);

#if defined(__APPLE__)
  // The Metal API imports host pointers from mmap'd data quickly, so no
  // need to copy the data. Vulkan and D3D12 both import memory much
  // more quickly from non-mmap'd memory, so in those APIs it's faster
  // to copy all data before importing.
  //
  // Avoid the copy on Apple if the buffer type is BUFFER and there is a
  // valid release_data_callback that can be used to release the mmap'd
  // memory. Besides the quantized weights, this covers float buffers such as
  // the moe_experts block scales restored from the weight cache. In the
  // future, we should add support for no-copy textures as well.
  const bool is_float_buffer =
      tensor_desc.GetStorageType() == TensorStorageType::kBuffer &&
      (tensor_desc.GetDataType() == DataType::kFloat16 ||
       tensor_desc.GetDataType() == DataType::kFloat32);
  if ((is_quantized_buffer || is_float_buffer) && has_host_mapped_pointer &&
      release_data_callback) {
    return ::ml_drift::webgpu_internal::CopyBufferToBuffer(
        &env, tensor_desc, page_adjusted_offset,
        std::move(release_data_callback),
        static_cast<webgpu::SpatialTensor*>(tensor.get()));
  }
#endif  // defined(__APPLE__)

  if ((is_quantized_buffer || is_supported_texture) &&
      has_host_mapped_pointer) {
    if (release_data_callback) {
      return absl::InvalidArgumentError(absl::StrCat(
          "Release data callback is not currently supported on "
          "non-Apple devices or on Apple devices with storage type: ",
          ToString(tensor_desc.GetStorageType())));
    }
    const bool allow_inline =
        upload_scheduling == UploadScheduling::kAllowInline;
    if (upload_executor || allow_inline) {
      return UploadPrepackedTensor(
          env, tensor_desc, upload_executor, has_prepacked_tflite_tensors,
          page_adjusted_offset,
          static_cast<webgpu::NotifiedTensor*>(tensor.get()));
    }
  }
#endif  // defined(__EMSCRIPTEN__)
#if defined(__EMSCRIPTEN__)
  return static_cast<webgpu::SpatialTensor*>(tensor.get())
      ->CreateFromDescriptor(env.device(), tensor_desc);
#else
  auto* spatial_tensor = static_cast<webgpu::SpatialTensor*>(tensor.get());
  absl::Status status = CreateTensorFromDescriptorChecked(
      env.device(), tensor_desc, spatial_tensor, "CreateSharedWebGpuTensor");
  env.device().Tick();
  return status;
#endif  // defined(__EMSCRIPTEN__)
}

}  // namespace webgpu_internal
}  // namespace ml_drift
