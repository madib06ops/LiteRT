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

#ifndef THIRD_PARTY_ODML_LITERT_ML_DRIFT_DELEGATE_WEBGPU_OOM_CHECK_H_
#define THIRD_PARTY_ODML_LITERT_ML_DRIFT_DELEGATE_WEBGPU_OOM_CHECK_H_

#include <string>

#include "absl/status/status.h"  // from @com_google_absl
#include "absl/strings/str_cat.h"  // from @com_google_absl
#include "absl/strings/string_view.h"  // from @com_google_absl
#include "ml_drift/webgpu/webgpu_headers.h"  // from @ml_drift

#if !defined(__EMSCRIPTEN__)
#include <algorithm>
#include <memory>

#include "absl/time/clock.h"  // from @com_google_absl
#include "absl/time/time.h"  // from @com_google_absl
#include "ml_drift/webgpu/instance.h"  // from @ml_drift
#endif

namespace litert::ml_drift {

// RAII WebGPU OutOfMemory + Validation error scope around synchronous
// allocation calls.
//
// Dawn reports allocation and descriptor validation failures (such as
// VK_ERROR_OUT_OF_DEVICE_MEMORY or size > maxBufferSize) via the per-thread
// error scope while still returning a non-null ErrorBuffer/ErrorTexture. Call
// Check() after the allocation; if an early return skips Check(), the
// destructor pops both scopes without blocking so the stack stays balanced.
// Note: Dawn converts unallowed Internal errors (including Vulkan host-mapped
// allocation failures) into device loss rather than routing them to an error
// scope, so only OutOfMemory and Validation filters are pushed here.
class ScopedWebGpuOomCheck {
 public:
  explicit ScopedWebGpuOomCheck(const wgpu::Device& device) : device_(device) {
#if !defined(__EMSCRIPTEN__)
    if (device_) {
      device_.PushErrorScope(wgpu::ErrorFilter::Validation);
      device_.PushErrorScope(wgpu::ErrorFilter::OutOfMemory);
      pushed_ = true;
    }
#endif
  }

  ScopedWebGpuOomCheck(const ScopedWebGpuOomCheck&) = delete;
  ScopedWebGpuOomCheck& operator=(const ScopedWebGpuOomCheck&) = delete;

  ~ScopedWebGpuOomCheck() {
#if !defined(__EMSCRIPTEN__)
    if (pushed_) {
      auto noop = [](wgpu::PopErrorScopeStatus, wgpu::ErrorType,
                     wgpu::StringView) {};
      device_.PopErrorScope(wgpu::CallbackMode::AllowSpontaneous, noop);
      device_.PopErrorScope(wgpu::CallbackMode::AllowSpontaneous, noop);
    }
#endif
  }

  // Pops both error scopes and returns ResourceExhaustedError on OutOfMemory,
  // InvalidArgumentError on Validation error, or InternalError on unexpected
  // error types.
  absl::Status Check(absl::string_view context) {
#if defined(__EMSCRIPTEN__)
    (void)context;
    return absl::OkStatus();
#else
    if (!pushed_) {
      return absl::OkStatus();
    }
    pushed_ = false;

    // Issue both PopErrorScope calls up front in LIFO order (OutOfMemory then
    // Validation) so native Dawn resolves both in a single WaitAny and Dawn
    // Wire flushes both commands in a single IPC round trip under one deadline.
    std::shared_ptr<PopState> states[2];
    wgpu::FutureWaitInfo wait_infos[2];
    for (int i = 0; i < 2; ++i) {
      // Heap-allocate callback state so a timed-out WaitAnyOnly callback
      // invoked later at instance shutdown cannot write to destroyed stack
      // locals.
      auto state = std::make_shared<PopState>();
      states[i] = state;
      wait_infos[i] = {
          .future = device_.PopErrorScope(
              wgpu::CallbackMode::WaitAnyOnly,
              [state](wgpu::PopErrorScopeStatus status, wgpu::ErrorType type,
                      wgpu::StringView message) {
                state->pop_status = status;
                state->error_type = type;
                if (message.data != nullptr && message.length > 0) {
                  state->error_message.assign(message.data, message.length);
                }
              }),
      };
    }

    wgpu::Instance instance = ::ml_drift::webgpu::Instance::Get(device_);
    wgpu::WaitStatus wait_status = instance.WaitAny(2u, wait_infos, 0);
    if (wait_status != wgpu::WaitStatus::Success &&
        wait_status != wgpu::WaitStatus::TimedOut) {
      return absl::UnavailableError(absl::StrCat(
          context, ": WaitAny failed while popping WebGPU error scope."));
    }

    if (!wait_infos[0].completed || !wait_infos[1].completed) {
      const absl::Time deadline = absl::Now() + absl::Seconds(10);
      for (int i = 0; i < 2; ++i) {
        if (wait_infos[i].completed) {
          continue;
        }
        // On Dawn Wire, waiting on the first future flushes both PopErrorScope
        // commands, so re-check non-blocking before waiting on the second.
        if (i > 0) {
          wgpu::FutureWaitInfo recheck = {.future = wait_infos[i].future};
          wgpu::WaitStatus recheck_status = instance.WaitAny(1u, &recheck, 0);
          if (recheck_status == wgpu::WaitStatus::Success) {
            continue;
          }
          if (recheck_status != wgpu::WaitStatus::TimedOut) {
            return absl::UnavailableError(absl::StrCat(
                context, ": WaitAny failed while popping WebGPU error scope."));
          }
        }
        const absl::Duration remaining =
            std::max(absl::ZeroDuration(), deadline - absl::Now());
        if (absl::Status s = ::ml_drift::webgpu::Instance::Wait(
                device_, wait_infos[i].future, remaining);
            !s.ok()) {
          return absl::IsDeadlineExceeded(s)
                     ? absl::DeadlineExceededError(absl::StrCat(
                           context, ": timed out popping WebGPU error scope: ",
                           s.message()))
                     : absl::UnavailableError(absl::StrCat(
                           context, ": failed to pop WebGPU error scope: ",
                           s.message()));
        }
      }
    }

    absl::Status oom_status = StatusFromPopState(*states[0], context);
    absl::Status validation_status = StatusFromPopState(*states[1], context);
    if (!oom_status.ok()) {
      return oom_status;
    }
    return validation_status;
#endif
  }

 private:
#if !defined(__EMSCRIPTEN__)
  struct PopState {
    wgpu::PopErrorScopeStatus pop_status = wgpu::PopErrorScopeStatus::Success;
    wgpu::ErrorType error_type = wgpu::ErrorType::NoError;
    std::string error_message;
  };

  static absl::Status StatusFromPopState(const PopState& state,
                                         absl::string_view context) {
    if (state.pop_status != wgpu::PopErrorScopeStatus::Success) {
      return absl::UnavailableError(absl::StrCat(
          context, ": PopErrorScope failed (device may be lost)."));
    }
    if (state.error_type == wgpu::ErrorType::OutOfMemory) {
      return absl::ResourceExhaustedError(
          absl::StrCat(context, ": WebGPU out of memory",
                       state.error_message.empty()
                           ? ""
                           : absl::StrCat(": ", state.error_message)));
    }
    if (state.error_type == wgpu::ErrorType::Validation) {
      return absl::InvalidArgumentError(
          absl::StrCat(context, ": WebGPU validation error",
                       state.error_message.empty()
                           ? ""
                           : absl::StrCat(": ", state.error_message)));
    }
    if (state.error_type != wgpu::ErrorType::NoError) {
      return absl::InternalError(
          absl::StrCat(context, ": WebGPU error",
                       state.error_message.empty()
                           ? ""
                           : absl::StrCat(": ", state.error_message)));
    }
    return absl::OkStatus();
  }
#endif

  wgpu::Device device_;
#if !defined(__EMSCRIPTEN__)
  bool pushed_ = false;
#endif
};

}  // namespace litert::ml_drift

#endif  // THIRD_PARTY_ODML_LITERT_ML_DRIFT_DELEGATE_WEBGPU_OOM_CHECK_H_
