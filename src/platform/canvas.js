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

// Presentation: a canvas as the frame's render target. The canvas is sized in device pixels
// (client size times devicePixelRatio, capped by the device's texture limit), and the colour
// format is the browser's preferred one.

/**
 * @param {HTMLCanvasElement} canvas
 * @param {GPUDevice} device
 * @returns {{ format: string, target: object, resize: () => boolean }}
 *   `target` is `{ width, height, view() }` for Frame.setTarget; `resize()` returns true when the size changed.
 */
export function createCanvasTarget(canvas, device) {
  const context = canvas.getContext('webgpu');
  const format = navigator.gpu.getPreferredCanvasFormat();
  context.configure({ device, format, alphaMode: 'opaque', usage: GPUTextureUsage.RENDER_ATTACHMENT });
  const maxDim = (device.limits && device.limits.maxTextureDimension2D) || 8192;
  const target = {
    width: 1,
    height: 1,
    format,
    view: () => context.getCurrentTexture().createView(),
  };
  function resize() {
    const dpr = window.devicePixelRatio || 1;
    const w = Math.max(1, Math.min(maxDim, Math.round(canvas.clientWidth * dpr)));
    const h = Math.max(1, Math.min(maxDim, Math.round(canvas.clientHeight * dpr)));
    if (w === canvas.width && h === canvas.height && target.width === w) return false;
    canvas.width = w;
    canvas.height = h;
    target.width = w;
    target.height = h;
    return true;
  }
  resize();
  return { format, target, resize };
}
