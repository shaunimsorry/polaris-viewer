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

// Two tests of the test environment itself. The harness is proven by tools/selfcheck.py;
// these two cover what a probe cannot: the runner's own ctx.near, and that WebGPU works.
// Both breaks are listed in SELFTEST_BREAKS in tools/helper.py, because the code under
// test is not under src/.

import { isBroken } from '../src/core/testhooks.js';

export const tests = [
  // A small real rule. The code under test is the runner's own `ctx.near`;
  // its planted break makes it accept anything.
  {
    name: 'selftest: ctx.near accepts close values and rejects far ones',
    break: 'selftest-near-accepts-all',
    rule: async (ctx) => {
      ctx.near(0.1 + 0.2, 0.3, 1e-12, 'float sum');
      await ctx.throws(() => ctx.near(1, 1.1, 1e-9), 'near(1, 1.1) must throw');
      await ctx.throws(() => ctx.near(NaN, 0, 1), 'near(NaN, 0) must throw');
    },
  },

  // WebGPU smoke test: adapter, device, clear a small texture, read it back.
  {
    name: 'selftest: WebGPU clears a texture to a known colour and reads it back',
    break: 'selftest-wrong-clear-colour',
    rule: async (ctx) => {
      const { device } = await ctx.gpu();
      const clear = isBroken('selftest-wrong-clear-colour')
        ? { r: 0.2, g: 0.4, b: 0.7, a: 1 }   // planted break: blue is wrong
        : { r: 0.2, g: 0.4, b: 0.6, a: 1 };
      const expected = [51, 102, 153, 255];  // round(255 * clear), to within 1

      const size = 4;
      const bytesPerRow = 256; // copy rows are padded to 256 bytes
      let bytes;
      let validationError = null;
      let texture = null;
      let readback = null;
      device.pushErrorScope('validation');
      try {
        texture = device.createTexture({
          size: [size, size],
          format: 'rgba8unorm',
          usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
        });
        readback = device.createBuffer({
          size: bytesPerRow * size,
          usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
        });
        const encoder = device.createCommandEncoder();
        encoder.beginRenderPass({
          colorAttachments: [{
            view: texture.createView(),
            clearValue: clear,
            loadOp: 'clear',
            storeOp: 'store',
          }],
        }).end();
        encoder.copyTextureToBuffer({ texture }, { buffer: readback, bytesPerRow }, [size, size]);
        device.queue.submit([encoder.finish()]);
        await readback.mapAsync(GPUMapMode.READ);
        bytes = new Uint8Array(readback.getMappedRange().slice(0));
        readback.unmap();
      } finally {
        validationError = await device.popErrorScope(); // always popped, even if the body threw
        if (texture) texture.destroy();
        if (readback) readback.destroy();
      }

      ctx.assert(!validationError, `WebGPU validation error: ${validationError && validationError.message}`);
      for (let y = 0; y < size; y++) {
        for (let x = 0; x < size; x++) {
          const o = y * bytesPerRow + x * 4;
          for (let c = 0; c < 4; c++) {
            ctx.near(bytes[o + c], expected[c], 1, `pixel (${x},${y}) channel ${'rgba'[c]}`);
          }
        }
      }
    },
  },
];
