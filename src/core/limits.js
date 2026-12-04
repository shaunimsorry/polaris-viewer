// Copyright 2026 Shaun Ansari
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

// Size checks against the device limits, made before a buffer is created: a buffer that is
// too big would only raise a GPU error later, and the load would look as if it had worked.
// A device that reports no limits (a stand-in in a test) is not checked. Also the two numbers that
// keep the frame loop from running ahead of the GPU.

import { isBroken } from './testhooks.js';

/**
 * Most frames the loop lets be submitted and not yet done on the GPU. Two keeps the GPU fed (one
 * drawing, one waiting) while an input waits for at most one frame; a GPU that is slower than the
 * display would otherwise queue six or more frames and every key press would show up that late.
 * Where the GPU keeps up the cap is never reached.
 */
export const MAX_FRAMES_IN_FLIGHT = 2;

/**
 * Milliseconds the loop waits at the cap, counted from the last frame that finished (or from the first
 * skipped tick when none has), before it forgets the frames it is waiting for, so that a completion that
 * never comes cannot freeze the picture for good. A forgotten frame that answers late shows the GPU is slow,
 * not stuck: the wait of that Frame then doubles each time, up to MAX_FRAME_STALL_MS, so a slow GPU is not
 * handed a new pair of frames every FRAME_STALL_MS while its queue is still full of the old ones.
 */
export const FRAME_STALL_MS = 2000;

/** The longest the wait above grows to, in milliseconds. */
export const MAX_FRAME_STALL_MS = 16000;

/** The largest storage buffer, in bytes, that `device` lets us create and bind. */
export function storageBufferLimit(device) {
  const lim = (device && device.limits) || {};
  return Math.min(lim.maxBufferSize ?? Infinity, lim.maxStorageBufferBindingSize ?? Infinity);
}

/**
 * Throw a clear error when a storage buffer of `bytes` bytes is not allowed on `device`.
 * @param {GPUDevice} device
 * @param {number} bytes
 * @param {string} what what the buffer is for, for the message
 */
export function checkStorageBuffer(device, bytes, what) {
  if (isBroken('buffer-limit-unchecked')) return;
  const limit = storageBufferLimit(device);
  if (bytes > limit) {
    throw new Error(`${what} needs a ${bytes}-byte GPU buffer, but this GPU allows at most ${limit} bytes per buffer (device limits maxBufferSize and maxStorageBufferBindingSize); the file is too big for it`);
  }
}
