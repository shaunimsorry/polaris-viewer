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

// The frame timer's GPU times: a pass that did not run in a frame has no time (not 0, and not what
// the timestamp slot still holds from an earlier frame), and the overlay shows a dash for it.

import { passTimes } from '../src/platform/gpu.js';
import { timerRows } from '../src/ui/frametimer.js';

const PASSES = ['cull', 'draw', 'pyramid0', 'pyramid', 'cull2', 'draw2'];

const stats = (gpuMs, occlusion = true) => ({
  gpuMs, occlusion, cpuAvgMs: 0.5, gpuBytes: null, frames: 3,
  clusters: { total: 100, inFrustum: 80, drawn: 60, phase1: 50, phase2: 10, visible: 60 },
});

const row = (rows, label) => (rows.find((r) => r[0] === label) || [])[1];

export const tests = [
  {
    name: 'frame timer: a pass the frame did not write has no time, even when its timestamp slot holds old values',
    break: 'timestamps-unwritten-read-as-zero',
    rule: async (ctx) => {
      // timestamps of one frame: [begin, end] per pass, in nanoseconds
      const stamps = new BigUint64Array([
        1000n, 1501000n, // cull: 1.5 ms
        2000000n, 5000000n, // draw: 3 ms
        0n, 0n, // pyramid0: never written (a slot nobody has used)
        0n, 0n, // pyramid: never written
        10n, 2000010n, // cull2: not written in this frame, but the slot still holds an older frame's 2 ms
        0n, 0n, // draw2: never written
      ]);
      const t = passTimes(stamps, PASSES, new Set(['cull', 'draw']));
      ctx.eq(t.cull, 1.5, 'cull ms');
      ctx.eq(t.draw, 3, 'draw ms');
      for (const name of ['pyramid0', 'pyramid', 'cull2', 'draw2']) ctx.eq(t[name], null, `${name}: a pass that did not run`);
      // a frame that wrote every pass has a number for every pass
      const all = passTimes(stamps, PASSES, new Set(PASSES));
      ctx.eq(all.cull2, 2, 'cull2 ms when it ran');
      ctx.eq(all.pyramid0, 0, 'a pass that ran with equal timestamps took 0 ms');
    },
  },
  {
    name: 'frame timer: the pyramid time is its two passes together, and a stage that did not run shows a dash, not 0',
    break: 'frametimer-missing-pass-as-zero',
    rule: async (ctx) => {
      const ran = timerRows(stats({ cull: 0.5, draw: 2, pyramid0: 1, pyramid: 0.25, cull2: 0.25, draw2: 0.5 }));
      ctx.eq(row(ran, 'GPU cull'), '0.75 ms', 'cull adds its two phases');
      ctx.eq(row(ran, 'GPU pyramid'), '1.250 ms', 'the pyramid adds its two passes');
      ctx.eq(row(ran, 'GPU draw'), '2.50 ms', 'draw adds its two phases');
      // one phase only (nothing loaded yet, or a frame the history could not help): the others are null
      const partial = timerRows(stats({ cull: 0.5, draw: 2, pyramid0: null, pyramid: null, cull2: null, draw2: null }));
      ctx.eq(row(partial, 'GPU cull'), '0.50 ms', 'cull without its second phase');
      ctx.eq(row(partial, 'GPU pyramid'), '—', 'a pyramid that did not run');
      // nothing timed yet: no entry at all
      const fresh = timerRows(stats({}));
      ctx.eq(row(fresh, 'GPU cull'), '—', 'before the first timed frame');
      ctx.eq(row(fresh, 'GPU draw'), '—', 'before the first timed frame (draw)');
      // an adapter without timestamp queries
      const none = timerRows(stats(null));
      ctx.eq(row(none, 'GPU pyramid'), 'n/a (no timestamp-query)', 'no timestamp-query');
      // with occlusion off there is no pyramid row at all
      ctx.eq(row(timerRows(stats({ cull: 1, draw: 1 }, false)), 'GPU pyramid'), undefined, 'no pyramid row without occlusion');
    },
  },
  {
    name: 'frame timer: every other pass the view mode names has a line of its own, however many there are, and a pass that did not run has none; the mode shown has a line',
    break: 'frametimer-extra-passes-hidden',
    rule: async (ctx) => {
      const gpu = { cull: 0.5, draw: 2, pyramid0: 1, pyramid: 0.25, cull2: 0.25, draw2: 0.5 };
      for (let i = 0; i < 40; i++) gpu[`shadow ${i}`] = 0.1; // far more passes than the core's six
      gpu.composite = 0.25;
      gpu.ao = null; // a pass of a mode that was shown before: no time now
      const rows = timerRows({ ...stats(gpu), viewMode: 'lit', preparing: null });
      for (let i = 0; i < 40; i++) ctx.eq(row(rows, `GPU shadow ${i}`), '0.100 ms', `the line of pass shadow ${i}`);
      ctx.eq(row(rows, 'GPU composite'), '0.250 ms', 'a pass with a name of its own');
      ctx.eq(row(rows, 'GPU ao'), undefined, 'a pass that did not run in the last timed frame has no line');
      ctx.eq(row(rows, 'GPU draw'), '2.50 ms', 'the core stages are as before');
      ctx.eq(row(rows, 'GPU total'), '8.75 ms', 'the total is every pass that ran');
      ctx.eq(row(rows, 'View'), 'lit', 'the mode shown');
      ctx.eq(row(timerRows({ ...stats(gpu), viewMode: 'lit', preparing: 'debug' }), 'View'), 'lit (debug preparing)', 'and the one that is being prepared');
      ctx.eq(row(timerRows(stats(null)), 'GPU total'), undefined, 'no total without timestamps');
      ctx.eq(row(timerRows(stats({})), 'GPU total'), undefined, 'and none before the first timed frame');
    },
  },
  {
    name: 'frame timer: the index passes of vertex reuse add up in a row of their own that is there only when one ran, and are not an extra line; the total counts them',
    break: 'frametimer-index-row-missing',
    rule: async (ctx) => {
      const base = { cull: 0.5, draw: 2, pyramid0: 1, pyramid: 0.25, cull2: 0.25, draw2: 0.5 };
      const on = timerRows({ ...stats({ ...base, index: 0.5, index2: 0.25 }), viewMode: 'flat' });
      ctx.eq(row(on, 'GPU index'), '0.750 ms', 'the two index passes added');
      ctx.eq(row(on, 'GPU total'), '5.25 ms', 'the total has them');
      ctx.eq(on.filter((r) => /index/i.test(r[0])).length, 1, 'one row names the index passes: not one line for each pass as well');
      ctx.eq(row(timerRows(stats({ ...base, index: 0.5, index2: null })), 'GPU index'), '0.500 ms', 'phase 1 only (nothing to cull in phase 2)');
      const off = timerRows(stats(base));
      ctx.eq(row(off, 'GPU index'), undefined, 'without reuse the overlay has no index row');
      ctx.eq(row(timerRows(stats(null)), 'GPU index'), undefined, 'and none without timestamps');
      ctx.eq(row(timerRows(stats({ ...base, index: null, index2: null })), 'GPU index'), undefined, 'and none for passes that did not run');
    },
  },
];
