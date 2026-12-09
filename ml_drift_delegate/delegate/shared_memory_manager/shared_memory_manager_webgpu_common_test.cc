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

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <memory>
#include <thread>  // NOLINT(build/c++11)
#include <utility>
#include <vector>

#include "testing/base/public/gmock.h"
#include "testing/base/public/gunit.h"
#include "absl/status/status.h"  // from @com_google_absl
#include "absl/status/status_matchers.h"  // from @com_google_absl
#include "absl/synchronization/notification.h"  // from @com_google_absl
#include "absl/time/clock.h"  // from @com_google_absl
#include "absl/time/time.h"  // from @com_google_absl
#include "absl/types/span.h"  // from @com_google_absl
#include "ml_drift/common/data_type.h"  // from @ml_drift
#include "ml_drift/common/shape.h"  // from @ml_drift
#include "ml_drift/common/task/gpu_tensor.h"  // from @ml_drift
#include "ml_drift/common/task/tensor_desc.h"  // from @ml_drift
#include "ml_drift/webgpu/execution_environment.h"  // from @ml_drift
#include "ml_drift/webgpu/spatial_tensor.h"  // from @ml_drift
#include "ml_drift/webgpu/webgpu_headers.h"  // from @ml_drift
#include "ml_drift_delegate/delegate/unowned_tensor_desc.h"

namespace ml_drift::webgpu_internal {
namespace {

using ::absl_testing::StatusIs;

// Dawn's Null backend enforces a 512 MiB cap. Four 120 MiB buffers consume
// 480 MiB so a fifth 120 MiB allocation triggers OutOfMemory.
constexpr size_t kNullBackendBufferBytes = 120ULL * 1024 * 1024;
constexpr int kNullBackendFillCount = 4;

TEST(StagingUploadBudgetTest, BoundsConcurrentInFlightBytes) {
  constexpr size_t kCap = 64 * 1024;
  StagingUploadBudget budget(kCap);
  EXPECT_EQ(budget.max_in_flight_bytes(), kCap);
  EXPECT_EQ(budget.in_flight_bytes(), 0);

  auto lease1 = budget.Acquire(48 * 1024);
  EXPECT_EQ(budget.in_flight_bytes(), 48 * 1024);

  absl::Notification thread_started;
  absl::Notification lease2_acquired;
  std::atomic<bool> acquired{false};

  std::thread waiter([&] {
    thread_started.Notify();
    auto lease2 = budget.Acquire(32 * 1024);
    acquired.store(true, std::memory_order_release);
    lease2_acquired.Notify();
    EXPECT_EQ(budget.in_flight_bytes(), 32 * 1024);
  });

  thread_started.WaitForNotification();
  // Best-effort pause to let the waiter reach Acquire() and verify it remains
  // blocked because 48 KiB + 32 KiB > 64 KiB.
  absl::SleepFor(absl::Milliseconds(20));
  EXPECT_FALSE(acquired.load(std::memory_order_acquire));

  lease1.Release();
  lease2_acquired.WaitForNotification();
  waiter.join();
  EXPECT_EQ(budget.in_flight_bytes(), 0);
}

TEST(StagingUploadBudgetTest, AllowsSingleOversizedTensorWithoutDeadlock) {
  constexpr size_t kCap = 64 * 1024;
  StagingUploadBudget budget(kCap);

  // A single allocation larger than the cap must proceed when nothing else is
  // in flight.
  auto oversized_lease = budget.Acquire(128 * 1024);
  EXPECT_EQ(budget.in_flight_bytes(), 128 * 1024);

  absl::Notification thread_started;
  absl::Notification small_acquired;
  std::atomic<bool> acquired{false};
  std::thread waiter([&] {
    thread_started.Notify();
    auto small_lease = budget.Acquire(16 * 1024);
    acquired.store(true, std::memory_order_release);
    small_acquired.Notify();
  });

  thread_started.WaitForNotification();
  // Best-effort pause to let the waiter block behind the oversized lease.
  absl::SleepFor(absl::Milliseconds(20));
  EXPECT_FALSE(acquired.load(std::memory_order_acquire));

  oversized_lease.Release();
  small_acquired.WaitForNotification();
  waiter.join();
  EXPECT_EQ(budget.in_flight_bytes(), 0);
}

TEST(SharedMemoryManagerWebGpuCommonTest,
     CreateSharedWebGpuTensorReturnsResourceExhaustedOnOom) {
  webgpu::ExecutionEnvironment env(wgpu::BackendType::Null);
  ASSERT_OK(env.Initialize({}));

  // Fill 480 MiB of Dawn Null's 512 MiB cap.
  std::vector<wgpu::Buffer> fillers;
  wgpu::BufferDescriptor filler_desc = {
      .usage = wgpu::BufferUsage::Storage | wgpu::BufferUsage::CopyDst,
      .size = kNullBackendBufferBytes,
  };
  for (int i = 0; i < kNullBackendFillCount; ++i) {
    fillers.push_back(env.device().CreateBuffer(&filler_desc));
  }

  TensorDescriptor desc(DataType::kFloat32, TensorStorageType::kBuffer,
                        Layout::kHWC);
  desc.SetBHWCShape(BHWC(1, 1, 1024, 30 * 1024));

  std::unique_ptr<GpuSpatialTensor> tensor;
  EXPECT_THAT(CreateSharedWebGpuTensor(env, desc, /*page_adjusted_offset=*/0,
                                       /*release_data_callback=*/nullptr,
                                       /*has_prepacked_tflite_tensors=*/false,
                                       /*upload_executor=*/nullptr,
                                       UploadScheduling::kAllowInline, tensor),
              StatusIs(absl::StatusCode::kResourceExhausted));
  ASSERT_NE(tensor, nullptr);
  EXPECT_FALSE(
      static_cast<webgpu::SpatialTensor*>(tensor.get())->IsValidMemory());
}

TEST(SharedMemoryManagerWebGpuCommonTest,
     CreateSharedWebGpuTensorRecoversAfterMemoryRelease) {
  webgpu::ExecutionEnvironment env(wgpu::BackendType::Null);
  ASSERT_OK(env.Initialize({}));

  std::vector<wgpu::Buffer> fillers;
  wgpu::BufferDescriptor filler_desc = {
      .usage = wgpu::BufferUsage::Storage | wgpu::BufferUsage::CopyDst,
      .size = kNullBackendBufferBytes,
  };
  for (int i = 0; i < kNullBackendFillCount; ++i) {
    fillers.push_back(env.device().CreateBuffer(&filler_desc));
  }

  TensorDescriptor desc(DataType::kFloat32, TensorStorageType::kBuffer,
                        Layout::kHWC);
  desc.SetBHWCShape(BHWC(1, 1, 1024, 30 * 1024));

  std::unique_ptr<GpuSpatialTensor> failed_tensor;
  EXPECT_THAT(
      CreateSharedWebGpuTensor(env, desc, /*page_adjusted_offset=*/0,
                               /*release_data_callback=*/nullptr,
                               /*has_prepacked_tflite_tensors=*/false,
                               /*upload_executor=*/nullptr,
                               UploadScheduling::kAllowInline, failed_tensor),
      StatusIs(absl::StatusCode::kResourceExhausted));

  // Destroying a filler buffer frees device memory so a subsequent tensor
  // allocation succeeds.
  fillers.back().Destroy();
  fillers.pop_back();
  env.device().Tick();

  std::unique_ptr<GpuSpatialTensor> recovered_tensor;
  EXPECT_OK(CreateSharedWebGpuTensor(env, desc, /*page_adjusted_offset=*/0,
                                     /*release_data_callback=*/nullptr,
                                     /*has_prepacked_tflite_tensors=*/false,
                                     /*upload_executor=*/nullptr,
                                     UploadScheduling::kAllowInline,
                                     recovered_tensor));
  ASSERT_NE(recovered_tensor, nullptr);
  EXPECT_TRUE(static_cast<webgpu::SpatialTensor*>(recovered_tensor.get())
                  ->IsValidMemory());
}

TEST(SharedMemoryManagerWebGpuCommonTest,
     CopyBufferToBufferReleasesCallbackOnCreateBufferError) {
  webgpu::ExecutionEnvironment env(wgpu::BackendType::Null);
  // Dawn's Null backend leaves minHostMappedPointerAlignment unset when
  // HostMappedPointer is enabled, so trigger CreateBuffer failure via a
  // validation error with HostMappedPointer disabled and verify that
  // release_data_callback is still invoked once without leaking.
  ASSERT_OK(env.Initialize({.enable_host_mapped_pointer = false}));

  void* aligned_ptr = nullptr;
  ASSERT_EQ(posix_memalign(&aligned_ptr, 4096, 4096), 0);
  ASSERT_NE(aligned_ptr, nullptr);

  TensorDescriptor base_desc(DataType::kUint8, TensorStorageType::kBuffer,
                             Layout::kHWC);
  base_desc.SetBHWCShape(BHWC(1, 1, 1, 4096));
  ::litert::ml_drift::UnownedDataTensorDescriptor desc(
      base_desc, absl::Span<const uint8_t>(
                     static_cast<const uint8_t*>(aligned_ptr), 4096));

  bool callback_invoked = false;
  auto release_cb = std::make_unique<std::function<void()>>(
      [&callback_invoked, aligned_ptr]() {
        callback_invoked = true;
        free(aligned_ptr);
      });

  webgpu::SpatialTensor tensor;
  EXPECT_THAT(CopyBufferToBuffer(&env, desc, /*page_adjusted_offset=*/0,
                                 std::move(release_cb), &tensor),
              StatusIs(absl::StatusCode::kInvalidArgument));
  EXPECT_TRUE(callback_invoked);
  EXPECT_FALSE(tensor.IsValidMemory());
}

TEST(HostMappedDisposerTest, RunsCleanupOnceOnSuccessThenDawnDispose) {
  int cleanup_count = 0;
  auto* disposer =
      new HostMappedDisposer([&cleanup_count]() { ++cleanup_count; });
  disposer->OnCreateSucceeded();
  EXPECT_EQ(cleanup_count, 0);
  HostMappedDisposer::OnDawnDispose(disposer);
  EXPECT_EQ(cleanup_count, 1);
}

TEST(HostMappedDisposerTest, RunsCleanupOnceOnFailureWithoutDawnDispose) {
  int cleanup_count = 0;
  auto* disposer =
      new HostMappedDisposer([&cleanup_count]() { ++cleanup_count; });
  disposer->OnCreateFailed(/*dawn_may_invoke_dispose=*/false);
  EXPECT_EQ(cleanup_count, 1);
}

TEST(HostMappedDisposerTest, IsSafeUnderConcurrentDawnDisposeAndCreateFailure) {
  // Simulates Metal scheduling OnDawnDispose asynchronously on another thread's
  // Tick() while the creator thread calls OnCreateFailed(true).
  for (int i = 0; i < 100; ++i) {
    std::atomic<int> cleanup_count{0};
    auto* disposer = new HostMappedDisposer([&cleanup_count]() {
      cleanup_count.fetch_add(1, std::memory_order_relaxed);
    });
    absl::Notification go;
    std::thread dawn_thread([&] {
      go.WaitForNotification();
      HostMappedDisposer::OnDawnDispose(disposer);
    });
    go.Notify();
    disposer->OnCreateFailed(/*dawn_may_invoke_dispose=*/true);
    dawn_thread.join();
    EXPECT_EQ(cleanup_count.load(std::memory_order_acquire), 1);
  }
}

}  // namespace
}  // namespace ml_drift::webgpu_internal
