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

// Tests that prove the test harness itself.

import { isBroken } from '../src/core/testhooks.js';
import { HarnessError, runTest } from './runner.js';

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

  // Meta-test: the runner's own judging logic. A fake test whose break changes
  // nothing must be reported as a failure. The planted break here makes the
  // fake test breakable, so the runner (correctly) accepts it and this rule fails.
  {
    name: 'selftest: runner reports a test whose break changes nothing as a failure',
    break: 'selftest-meta-fake-can-fail',
    rule: async (ctx) => {
      const fakeBreak = 'fake-break-that-changes-nothing';
      const unbreakable = {
        name: 'fake unbreakable',
        break: fakeBreak,
        rule: async () => { isBroken(fakeBreak); /* asked, but nothing changes */ },
      };
      if (isBroken('selftest-meta-fake-can-fail')) {
        unbreakable.rule = async () => { if (isBroken(fakeBreak)) throw new Error('fake failure'); };
      }
      const r1 = await runTest(unbreakable, ctx);
      ctx.eq(r1.ok, false, 'unbreakable test must not be ok');
      ctx.assert(/cannot fail/.test(r1.failure || ''), `failure text should say "cannot fail", got: ${r1.failure}`);
      ctx.eq(r1.normal.ok, true, 'its normal run passed');
      ctx.eq(r1.broken.ok, true, 'its broken run (wrongly) passed');

      // The same logic must accept a healthy test...
      const healthy = {
        name: 'fake healthy',
        break: fakeBreak,
        rule: async () => { if (isBroken(fakeBreak)) throw new Error('fake failure'); },
      };
      const r2 = await runTest(healthy, ctx);
      ctx.eq(r2.ok, true, 'healthy test must be ok');

      // ...and reject a test that fails normally, or has no break at all.
      const failsNormally = { name: 'fake always fails', break: fakeBreak, rule: async () => { throw new Error('boom'); } };
      const r3 = await runTest(failsNormally, ctx);
      ctx.eq(r3.ok, false, 'a rule that fails normally must not be ok');
      ctx.assert(/normal run failed/.test(r3.failure || ''), 'failure text should say the normal run failed');
      const noBreak = { name: 'fake without break', rule: async () => {} };
      const r4 = await runTest(noBreak, ctx);
      ctx.eq(r4.ok, false, 'a test without a break must not be ok');
    },
  },

  // A rule that fails for some other reason, without ever asking for its break,
  // proves nothing about that break. The planted break makes the fake ask for it.
  {
    name: 'selftest: runner reports a break that was never checked',
    break: 'selftest-meta-checks-break',
    rule: async (ctx) => {
      const fakeBreak = 'fake-break-never-asked';
      let calls = 0;
      const fake = {
        name: 'fake fails on the second call',
        break: fakeBreak,
        rule: async () => { calls++; if (calls > 1) throw new Error('second call fails'); },
      };
      if (isBroken('selftest-meta-checks-break')) {
        fake.rule = async () => { if (isBroken(fakeBreak)) throw new Error('fake failure'); };
      }
      const r = await runTest(fake, ctx);
      ctx.eq(r.ok, false, 'a rule that never checked its break must not be ok');
      ctx.assert(/never checked/.test(r.failure || ''), `failure text should say "never checked", got: ${r.failure}`);
    },
  },

  // An error nobody awaited must fail the test that was running, even if it
  // only arrives after the rule has returned.
  {
    name: 'selftest: runner charges late unhandled rejections to the test',
    break: 'selftest-meta-no-late-error',
    rule: async (ctx) => {
      const fakeBreak = 'fake-break-late';
      const fake = {
        name: 'fake leaves a rejection floating',
        break: fakeBreak,
        rule: async () => {
          if (isBroken('selftest-meta-no-late-error')) { if (isBroken(fakeBreak)) throw new Error('x'); return; }
          if (isBroken(fakeBreak)) throw new Error('x');
          Promise.reject(new Error('floating'));
        },
      };
      const r = await runTest(fake, ctx);
      ctx.eq(r.ok, false, 'a floating rejection must fail the test');
      ctx.assert(/uncaught/.test(r.failure || ''), `failure text should mention the uncaught error, got: ${r.failure}`);
    },
  },

  // A rule that hangs is a harness error, not a pass and not a plain failure.
  {
    name: 'selftest: runner stops with a harness error when a rule hangs',
    break: 'selftest-meta-hang-ends',
    rule: async (ctx) => {
      const fakeBreak = 'fake-break-hang';
      const fake = {
        name: 'fake hangs',
        break: fakeBreak,
        rule: () => (isBroken('selftest-meta-hang-ends') ? Promise.resolve() : new Promise(() => {})),
      };
      const e = await ctx.throws(() => runTest(fake, ctx, { timeoutMs: 30 }), 'a hanging rule must make runTest throw');
      ctx.assert(e instanceof HarnessError, `expected a HarnessError, got ${e && e.name}`);
      ctx.assert(/fake hangs/.test(e.message), 'the error must name the test');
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
