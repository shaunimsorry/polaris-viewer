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

// The timestamp ring (src/platform/gpu.js) takes pass names as they come: any name, any number of them. The renderers
// of the view modes name their passes themselves (a shadow cascade, the AO chain), and one frame can run dozens.
// The test makes a device of its own that asks for `timestamp-query`.

import { requestGpu, TimestampRing, RING_START_PASSES } from '../src/platform/gpu.js';

const wait = (ms) => new Promise((r) => setTimeout(r, ms));

/** Run one frame of `names.length` empty compute passes, each timed under its name, and wait until the ring has the answer. */
async function timedFrame(device, ring, names) {
  ring.begin();
  const enc = device.createCommandEncoder();
  for (const name of names) {
    const writes = ring.writes(name, 'both');
    enc.beginComputePass({ label: name, ...(writes ? { timestampWrites: writes } : {}) }).end();
  }
  ring.resolve(enc);
  device.queue.submit([enc.finish()]);
  ring.collect();
  for (let i = 0; i < 400 && ring.busy.some(Boolean); i++) await wait(5);
  if (ring.busy.some(Boolean)) throw new Error('the ring never delivered the timestamps');
}

const names = (n, prefix = 'pass') => Array.from({ length: n }, (_, i) => `${prefix} ${i}`);

export const tests = [
  {
    name: 'timing: passes are named on first use; forty are timed in one frame, and a hundred after the ring has grown',
    break: 'timing-ring-fixed-size',
    rule: async (ctx) => {
      const gpu = await requestGpu();
      try {
        ctx.assert(gpu.timestamps, 'this adapter has no timestamp-query: the ring cannot be tested here');
        const ring = new TimestampRing(gpu.device, ['cull', 'draw']);
        try {
          ctx.assert(RING_START_PASSES >= 40, `the ring starts with room for ${RING_START_PASSES} passes`);
          // forty passes, none named in advance, one frame
          const forty = names(40);
          await timedFrame(gpu.device, ring, forty);
          const untimed = forty.filter((n) => typeof ring.latest[n] !== 'number');
          ctx.eq(untimed.length, 0, `passes without a time after the first frame: ${untimed.slice(0, 4).join(', ')}`);
          for (const n of forty) ctx.assert(ring.latest[n] >= 0 && Number.isFinite(ring.latest[n]), `${n}: a time of ${ring.latest[n]}`);
          ctx.eq(new Set(forty.map((n) => ring.index.get(n))).size, 40, 'every pass has a place of its own');
          ctx.assert(ring.index.get('cull') === 0 && ring.index.get('draw') === 1, 'names given in advance keep the first places');
          // a hundred passes: more than the ring holds, so the first frame times what fits and the next has them all
          const hundred = names(100, 'later');
          await timedFrame(gpu.device, ring, hundred);
          await timedFrame(gpu.device, ring, hundred);
          ctx.assert(ring.capacity >= 140, `the ring grew to room for ${ring.capacity} passes`);
          const lost = hundred.filter((n) => typeof ring.latest[n] !== 'number');
          ctx.eq(lost.length, 0, `passes without a time after the ring grew: ${lost.slice(0, 4).join(', ')}`);
          // a pass that does not run in a frame reads as not run, not as the last time it took
          await timedFrame(gpu.device, ring, ['cull']);
          ctx.eq(typeof ring.latest['cull'], 'number', 'a pass that ran is timed');
          ctx.eq(ring.latest['draw'], null, 'a pass that did not run has no time');
        } finally { ring.dispose(); }
      } finally { gpu.device.destroy(); }
    },
  },
];
