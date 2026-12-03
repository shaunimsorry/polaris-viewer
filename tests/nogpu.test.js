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

// The no-WebGPU path: what the page says when there is no WebGPU, and how a software
// adapter is flagged. `requestGpu` takes the `gpu` object as an argument, so these tests
// give it stand-ins.

import { requestGpu, NoWebGpuError, SOFTWARE_WARNING } from '../src/platform/gpu.js';

/** A stand-in adapter and device with just enough of the API for requestGpu. */
function fakeGpu({ fallback = false, adapter = true } = {}) {
  const device = {
    limits: { maxBufferSize: 1 << 28 },
    features: new Set(),
    lost: new Promise(() => {}),
    addEventListener() {},
  };
  const made = {
    info: { vendor: 'test', architecture: 'none', device: '', description: 'a stand-in', isFallbackAdapter: fallback },
    isFallbackAdapter: fallback,
    features: new Set(),
    limits: { maxBufferSize: 1 << 28 },
    requestDevice: async () => device,
  };
  return { requestAdapter: async () => (adapter ? made : null) };
}

export const tests = [
  {
    name: 'no WebGPU: the message says what is missing and what to do (current Chrome or Edge, driver, chrome://gpu)',
    break: 'nogpu-message-vague',
    rule: async (ctx) => {
      for (const [label, opts, kind] of [['no navigator.gpu', { gpu: undefined }, 'no-api'], ['no adapter', { gpu: fakeGpu({ adapter: false }) }, 'no-adapter']]) {
        const e = await ctx.throws(() => requestGpu({ ...opts, track: false }), `${label}: requestGpu must throw`);
        ctx.assert(e instanceof NoWebGpuError, `${label}: a NoWebGpuError, got ${e && e.name}`);
        ctx.eq(e.kind, kind, `${label}: kind`);
        for (const need of ['Chrome or Edge', 'graphics driver', 'chrome://gpu']) {
          ctx.assert(e.message.includes(need), `${label}: the message does not mention "${need}": ${e.message}`);
        }
      }
      ctx.assert((await ctx.throws(() => requestGpu({ gpu: undefined }))).message.includes('navigator.gpu'), 'it names what is missing');
    },
  },
  {
    name: 'no WebGPU: a software adapter is used, flagged, and comes with the "software GPU, slow" warning',
    break: 'fallback-flag-dropped',
    rule: async (ctx) => {
      const soft = await requestGpu({ gpu: fakeGpu({ fallback: true }), track: false });
      ctx.eq(soft.fallback, true, 'fallback flag');
      ctx.assert(soft.warnings.includes(SOFTWARE_WARNING) && /software GPU/.test(SOFTWARE_WARNING), 'the warning is reported');
      const real = await requestGpu({ gpu: fakeGpu({ fallback: false }), track: false });
      ctx.eq(real.fallback, false, 'a real adapter is not flagged');
      ctx.eq(real.warnings.length, 0, 'no warning for a real adapter');
      ctx.eq(real.info.vendor, 'test', 'the adapter report is kept');
    },
  },
];
