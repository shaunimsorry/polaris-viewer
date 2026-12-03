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
// A device that reports no limits (a stand-in in a test) is not checked.

import { isBroken } from './testhooks.js';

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
