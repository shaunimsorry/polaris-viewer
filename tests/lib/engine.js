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

// Helpers for the GPU tests: a frame (the whole engine) drawing into a texture, reading
// pixels back, and comparing pictures.

import { createFrame, createTextureTarget } from '../../src/core/frame.js';
import { loadGlb } from '../../src/core/gltf.js';
import { createFlatRenderer } from '../../src/render/flat/index.js';
import { loadShaders } from '../../src/platform/shaders.js';
import { trackDevice } from '../../src/platform/gpu.js';

let shaderPromise = null;
export const shaders = () => (shaderPromise ||= loadShaders());

/**
 * A frame that draws into a `width` x `height` texture. Call `done()` when finished. `extra`: more options
 * for `createFrame` (a clock, a notice callback).
 * @returns {Promise<{ frame: object, target: object, device: GPUDevice, shaders: object, done: () => void }>}
 */
export async function makeFrame(ctx, { width = 160, height = 120, msaa = 4, sceneOptions = {}, device = null, occlusion = true, extra = {} } = {}) {
  const dev = device || (await ctx.gpu()).device;
  const mem = trackDevice(dev);
  const sh = await shaders();
  const frame = await createFrame({
    device: dev, shaders: sh, format: 'rgba8unorm', msaa, mem, sceneOptions, occlusion, ...extra,
    renderers: { flat: createFlatRenderer },
  });
  const target = createTextureTarget(dev, width, height);
  frame.setTarget(target);
  return {
    frame, target, device: dev, shaders: sh,
    done() { frame.dispose(); target.destroy(); },
  };
}

/** Parse a GLB (bytes) with the reader and load it into the frame. */
export async function openBytes(frame, bytes) {
  const { model, bin } = await loadGlb(bytes, { readBin: true });
  const info = await frame.load(model, bin);
  return { model, bin, info };
}

/** The pixels of an rgba8unorm texture as a tight Uint8Array (width * height * 4). */
export async function readPixels(device, texture, width, height) {
  const bytesPerRow = Math.ceil((width * 4) / 256) * 256;
  const buf = device.createBuffer({ size: bytesPerRow * height, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
  const enc = device.createCommandEncoder();
  enc.copyTextureToBuffer({ texture }, { buffer: buf, bytesPerRow }, [width, height]);
  device.queue.submit([enc.finish()]);
  await buf.mapAsync(GPUMapMode.READ);
  const padded = new Uint8Array(buf.getMappedRange().slice(0));
  buf.unmap();
  buf.destroy();
  const out = new Uint8Array(width * height * 4);
  for (let y = 0; y < height; y++) out.set(padded.subarray(y * bytesPerRow, y * bytesPerRow + width * 4), y * width * 4);
  return out;
}

/** How two pictures differ: the largest channel difference and how many pixels differ by more than `tol`. */
export function diffPictures(a, b, tol = 0) {
  if (a.length !== b.length) throw new Error('pictures differ in size');
  let max = 0;
  let pixels = 0;
  for (let p = 0; p < a.length; p += 4) {
    let m = 0;
    for (let c = 0; c < 4; c++) m = Math.max(m, Math.abs(a[p + c] - b[p + c]));
    if (m > max) max = m;
    if (m > tol) pixels++;
  }
  return { max, pixels, total: a.length / 4 };
}

/** The rgb of pixel (x, y). */
export const pixel = (pic, width, x, y) => Array.from(pic.subarray((y * width + x) * 4, (y * width + x) * 4 + 3));

/** Count of pixels that are not the background colour (the pixel at 0, 0). */
export function coverage(pic, width, height) {
  const bg = pixel(pic, width, 0, 0);
  let n = 0;
  for (let i = 0; i < width * height; i++) {
    if (pic[i * 4] !== bg[0] || pic[i * 4 + 1] !== bg[1] || pic[i * 4 + 2] !== bg[2]) n++;
  }
  return n;
}

/** The first `bytes` bytes of a GPU buffer (it must have COPY_SRC), as a copy. */
export async function readBuffer(device, buffer, bytes) {
  const stage = device.createBuffer({ size: Math.ceil(bytes / 4) * 4, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
  const enc = device.createCommandEncoder();
  enc.copyBufferToBuffer(buffer, 0, stage, 0, Math.ceil(bytes / 4) * 4);
  device.queue.submit([enc.finish()]);
  await stage.mapAsync(GPUMapMode.READ);
  const out = stage.getMappedRange().slice(0, bytes);
  stage.unmap();
  stage.destroy();
  return out;
}
