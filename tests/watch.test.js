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

// The watch state machine (src/core/watch.js) with a fake clock and a fake file: no real timer
// is used, so a rule that takes a minute of file time runs in a few milliseconds. Every rule has
// a planted break checked inside src/.

import { createWatcher, verifyGlb, STABLE_MS, POLL_MS } from '../src/core/watch.js';
import { GlbWriter, truncate, patchU32 } from './lib/glbwriter.js';

/** Let every promise that is ready run (the watcher chains a few awaits per step). */
async function settle() {
  for (let i = 0; i < 60; i++) await Promise.resolve();
}

/**
 * A fake world: a clock that only moves when told, timers that fire in order as it moves, one file
 * (`file`: size and time) the test changes, and a recording of what the watcher did.
 */
function world(options = {}) {
  let now = 0;
  let nextId = 0;
  const timers = [];
  const w = {
    file: { size: 1000, lastModified: 1 },
    reloads: [], // the jobs the watcher passed to reload
    errors: [],
    verifyCalls: 0,
    statCalls: 0,
    reloadMs: options.reloadMs ?? 0, // how long a reload takes
    statFails: false, // the file cannot be looked at (it is gone, or being renamed)
    verifyAnswer: () => null, // null, or the reason a file is not whole
    reloadFails: null, // an error to throw from the next reload
    now: () => now,
    pending: () => timers.length,
    setTimer(fn, ms) { const t = { id: ++nextId, at: now + ms, fn }; timers.push(t); return t.id; },
    clearTimer(id) { const i = timers.findIndex((t) => t.id === id); if (i >= 0) timers.splice(i, 1); },
    /** Move the clock by `ms`, firing the timers on the way, letting promises run between them. */
    async advance(ms) {
      const end = now + ms;
      for (;;) {
        await settle();
        let first = null;
        for (const t of timers) if (t.at <= end && (first === null || t.at < first.at)) first = t;
        if (first === null) break;
        timers.splice(timers.indexOf(first), 1);
        now = Math.max(now, first.at);
        first.fn();
      }
      await settle();
      now = end;
    },
    change(patch) { w.file = { ...w.file, ...patch }; },
  };
  w.watcher = createWatcher({
    stat: async () => { w.statCalls++; if (w.statFails) throw new Error('no such file'); return { ...w.file }; },
    verify: async (stat) => { w.verifyCalls++; return w.verifyAnswer(stat); },
    reload: async (job) => {
      w.reloads.push({ ...job, at: now });
      if (w.reloadMs > 0) await new Promise((resolve) => w.setTimer(resolve, w.reloadMs));
      if (w.reloadFails) { const e = w.reloadFails; w.reloadFails = null; throw e; }
    },
    now: w.now,
    setTimer: w.setTimer,
    clearTimer: w.clearTimer,
    pollMs: options.pollMs,
  });
  w.watcher.on('error', (e) => w.errors.push(e));
  return w;
}

export const tests = [
  {
    name: 'watch: one change is one reload, after the stability wait, and the file as it was left is what is loaded',
    break: 'watch-reloads-twice',
    rule: async (ctx) => {
      const w = world();
      await w.watcher.start();
      await w.advance(2000);
      ctx.eq(w.reloads.length, 0, 'reloads while the file never changed');
      w.change({ size: 1234, lastModified: 2 });
      await w.advance(2000);
      ctx.eq(w.reloads.length, 1, 'reloads after one change');
      ctx.eq(w.reloads[0].stat.size, 1234, 'the size the reload was told about');
      ctx.eq(w.reloads[0].stableMs, STABLE_MS, 'the time the file was made to sit still');
      ctx.assert(w.reloads[0].detectMs >= 0 && w.reloads[0].detectMs <= POLL_MS, `time to see the change: ${w.reloads[0].detectMs}`);
      await w.advance(5000);
      ctx.eq(w.reloads.length, 1, 'reloads after more quiet time');
      w.change({ size: 1300, lastModified: 3 });
      await w.advance(2000);
      ctx.eq(w.reloads.length, 2, 'a second change is a second reload');
      w.watcher.stop();
    },
  },
  {
    name: 'watch: a file whose size is still growing is not reloaded until it has stopped, and then only once',
    break: 'watch-skips-stability',
    rule: async (ctx) => {
      const w = world();
      await w.watcher.start();
      await w.advance(300);
      // a writer that adds 100 bytes every 40 ms for a second
      for (let i = 1; i <= 25; i++) {
        w.change({ size: 1000 + i * 100, lastModified: 1 + i });
        await w.advance(40);
        ctx.eq(w.reloads.length, 0, `reloads while the file was still growing (step ${i})`);
      }
      await w.advance(600);
      ctx.eq(w.reloads.length, 1, 'reloads once the writer stopped');
      ctx.eq(w.reloads[0].stat.size, 3500, 'the reload is of the finished file');
      w.watcher.stop();
    },
  },
  {
    name: 'watch: a file whose header length or JSON is not right yet is retried, never reloaded, and is reloaded once it is whole',
    break: 'watch-skips-verify',
    rule: async (ctx) => {
      const w = world();
      await w.watcher.start();
      const bad = ['the header says 5000 bytes, the file has 1234', 'the JSON chunk does not parse'];
      let calls = 0;
      w.verifyAnswer = () => (calls++ < 4 ? bad[calls % 2] : null); // four looks at a file that is not whole, then it is
      w.change({ size: 1234, lastModified: 2 }); // and its size and time do not move meanwhile
      await w.advance(250);
      ctx.eq(w.reloads.length, 0, 'reloads while the file did not verify');
      await w.advance(2000);
      ctx.eq(w.reloads.length, 1, 'reloads once it verified');
      ctx.assert(w.verifyCalls >= 5, `looks at the file: ${w.verifyCalls}`);
      w.watcher.stop();
    },
  },
  {
    name: 'watch: a file that never verifies is reported as an error, not retried for ever, and the next change is reloaded',
    break: 'watch-skips-verify',
    rule: async (ctx) => {
      const w = world();
      await w.watcher.start();
      w.verifyAnswer = () => 'the JSON chunk does not parse';
      w.change({ size: 2000, lastModified: 2 });
      await w.advance(10000);
      ctx.eq(w.reloads.length, 0, 'reloads of a file that is not a GLB');
      ctx.eq(w.errors.length, 1, 'errors reported');
      ctx.assert(/not a GLB that can be read/.test(w.errors[0].error.message), `the error: ${w.errors[0].error.message}`);
      const looks = w.verifyCalls;
      await w.advance(5000);
      ctx.eq(w.verifyCalls, looks, 'looks at the same bad file after the error');
      w.verifyAnswer = () => null;
      w.change({ size: 2100, lastModified: 3 });
      await w.advance(2000);
      ctx.eq(w.reloads.length, 1, 'the next change is reloaded');
      w.watcher.stop();
    },
  },
  {
    name: 'watch: changes during a reload make exactly one more reload, which loads the latest version',
    break: 'watch-drops-queued-change',
    rule: async (ctx) => {
      // the poll is far off: only the hints (a file observer's messages) tell the watcher, so a change owed after the reload is not found by the next poll
      const w = world({ reloadMs: 600, pollMs: 10000 });
      await w.watcher.start();
      w.change({ size: 1100, lastModified: 2 });
      w.watcher.notify();
      await w.advance(300); // seen, settled, reloading
      ctx.eq(w.reloads.length, 1, 'the first reload has begun');
      ctx.eq(w.watcher.state, 'reloading', 'state');
      w.change({ size: 1200, lastModified: 3 });
      w.watcher.notify();
      await w.advance(100);
      w.change({ size: 1300, lastModified: 4 });
      w.watcher.notify();
      await w.advance(100);
      w.change({ size: 1400, lastModified: 5 });
      w.watcher.notify();
      await w.advance(3000);
      ctx.eq(w.reloads.length, 2, 'reloads in all: one for the first change, one for the three during it');
      ctx.eq(w.reloads[1].stat.size, 1400, 'the second reload loads the latest version');
      ctx.assert(w.reloads[1].at >= w.reloads[0].at + 600, 'the second reload began only after the first one ended');
      w.watcher.stop();
    },
  },
  {
    name: 'watch: paused, a change is not reloaded; resuming reloads it once',
    break: 'watch-pause-ignored',
    rule: async (ctx) => {
      const w = world();
      await w.watcher.start();
      w.watcher.pause();
      ctx.eq(w.watcher.state, 'paused', 'state');
      w.change({ size: 1500, lastModified: 2 });
      await w.advance(5000);
      ctx.eq(w.reloads.length, 0, 'reloads while paused');
      ctx.eq(w.pending(), 0, 'timers left running while paused');
      w.watcher.resume();
      await w.advance(2000);
      ctx.eq(w.reloads.length, 1, 'reloads after resuming');
      ctx.eq(w.reloads[0].stat.size, 1500, 'the version loaded');
      w.watcher.stop();
    },
  },
  {
    name: 'watch: a change made during a reload, with watching paused until the reload is over, is reloaded once after resuming',
    break: 'watch-pause-drops-owed',
    rule: async (ctx) => {
      const w = world({ reloadMs: 600 });
      await w.watcher.start();
      w.change({ size: 1100, lastModified: 2 });
      await w.advance(400); // seen at the first poll, settled, reloading
      ctx.eq(w.watcher.state, 'reloading', 'state');
      w.change({ size: 1200, lastModified: 3 });
      await w.advance(260); // the next poll sees the saved version
      w.watcher.pause();
      await w.advance(1000); // the reload ends while watching is paused
      ctx.eq(w.reloads.length, 1, 'reloads while paused');
      ctx.eq(w.watcher.state, 'paused', 'state');
      w.watcher.resume();
      await w.advance(1500);
      ctx.eq(w.reloads.length, 2, 'reloads after resuming: the version saved during the first one');
      ctx.eq(w.reloads[1].stat.size, 1200, 'the version loaded');
      await w.advance(5000);
      ctx.eq(w.reloads.length, 2, 'reloads after more quiet time: exactly one');
      w.watcher.stop();
    },
  },
  {
    name: 'watch: a look that finds no file just after a reload does not lose a change that was made during it',
    break: 'watch-pause-drops-owed',
    rule: async (ctx) => {
      const w = world({ reloadMs: 600 });
      await w.watcher.start();
      w.change({ size: 1100, lastModified: 2 });
      await w.advance(400); // reloading
      w.change({ size: 1200, lastModified: 3 });
      await w.advance(400); // the poll noticed it
      w.statFails = true; // the file is being renamed: the look after the reload finds nothing
      await w.advance(400); // the reload ends
      ctx.eq(w.reloads.length, 1, 'reloads so far');
      ctx.eq(w.watcher.state, 'idle', 'state after the reload');
      w.statFails = false;
      await w.advance(2000);
      ctx.eq(w.reloads.length, 2, 'reloads once the file can be seen again: the version saved during the first one');
      ctx.eq(w.reloads[1].stat.size, 1200, 'the version loaded');
      w.watcher.stop();
    },
  },
  {
    name: 'watch: a file that is gone for good is called missing after 5 s, watching goes on, and a file that comes back is reloaded',
    break: 'watch-missing-not-reported',
    rule: async (ctx) => {
      const w = world();
      await w.watcher.start();
      const states = [];
      w.watcher.on('state', (e) => states.push(e.missing));
      w.change({ size: 1500, lastModified: 2 });
      await w.advance(PollEdge()); // seen: settling
      ctx.eq(w.watcher.state, 'settling', 'state');
      w.statFails = true; // deleted while it settled
      await w.advance(4000);
      ctx.eq(w.watcher.missing, false, 'missing after 4 s');
      await w.advance(1500);
      ctx.eq(w.watcher.missing, true, 'missing after 5.5 s');
      ctx.assert(states.includes(true), 'a state event tells the page');
      ctx.eq(w.reloads.length, 0, 'reloads of a file that is not there');
      ctx.assert(w.pending() > 0, 'the watcher still looks');
      w.statFails = false; // it comes back, as another version
      w.change({ size: 1600, lastModified: 3 });
      await w.advance(1500);
      ctx.eq(w.reloads.length, 1, 'reloads of the file that came back');
      ctx.eq(w.reloads[0].stat.size, 1600, 'the version loaded');
      ctx.eq(w.watcher.missing, false, 'missing after it came back');
      // gone while idle, back as the same version: called missing, then not, and nothing is reloaded
      w.statFails = true;
      await w.advance(6000);
      ctx.eq(w.watcher.missing, true, 'missing when it went while idle');
      w.statFails = false;
      await w.advance(1500);
      ctx.eq(w.watcher.missing, false, 'missing after it came back unchanged');
      ctx.eq(w.reloads.length, 1, 'reloads of a file that came back unchanged');
      w.watcher.stop();
    },
  },
  {
    name: 'watch: a change that a reader sees while the file is being written is caught mid-settle by a pause, and nothing is reloaded',
    break: 'watch-pause-ignored',
    rule: async (ctx) => {
      const w = world();
      await w.watcher.start();
      w.change({ size: 1500, lastModified: 2 });
      await w.advance(PollEdge()); // the change is seen; the stability wait has begun
      ctx.eq(w.watcher.state, 'settling', 'state');
      w.watcher.pause();
      await w.advance(3000);
      ctx.eq(w.reloads.length, 0, 'reloads of a file that was being settled when watching was paused');
      w.watcher.stop();
    },
  },
  {
    name: 'watch: a failed reload is reported, keeps the watcher running, and the next good save is reloaded',
    break: 'watch-stops-after-error',
    rule: async (ctx) => {
      const w = world();
      await w.watcher.start();
      w.reloadFails = new Error('this file is broken');
      w.change({ size: 1100, lastModified: 2 });
      await w.advance(1000);
      ctx.eq(w.reloads.length, 1, 'reload attempts');
      ctx.eq(w.errors.length, 1, 'errors reported');
      ctx.eq(w.errors[0].error.message, 'this file is broken', 'the error');
      ctx.eq(w.watcher.error.message, 'this file is broken', 'the error the watcher holds');
      await w.advance(3000);
      ctx.eq(w.reloads.length, 1, 'the same bad version is not tried again');
      w.change({ size: 1200, lastModified: 3 });
      await w.advance(1000);
      ctx.eq(w.reloads.length, 2, 'the next save is reloaded');
      ctx.eq(w.watcher.error, null, 'the error is gone after a good reload');
      w.watcher.stop();
    },
  },
  {
    name: 'watch: a reload that finds the file changed under the reader settles and tries again',
    break: 'watch-no-retry',
    rule: async (ctx) => {
      const w = world();
      await w.watcher.start();
      const e = new Error('the file changed while reading');
      e.retry = true;
      w.reloadFails = e;
      w.change({ size: 1100, lastModified: 2 });
      await w.advance(2000);
      ctx.eq(w.reloads.length, 2, 'attempts: the one that found the change, and the retry');
      ctx.eq(w.errors.length, 0, 'errors reported for a file that only changed under the reader');
      ctx.eq(w.reloads[1].attempt, 1, 'the retry says it is the second attempt');
      w.watcher.stop();
    },
  },
  {
    name: 'watch: a hint from outside starts the look at once, without waiting for the next poll',
    break: 'watch-ignores-hint',
    rule: async (ctx) => {
      const w = world({ pollMs: 10000 });
      await w.watcher.start();
      w.change({ size: 1100, lastModified: 2 });
      w.watcher.notify();
      await w.advance(STABLE_MS + 50);
      ctx.eq(w.reloads.length, 1, 'reloads within the stability wait of the hint, long before the poll');
      w.watcher.stop();
    },
  },
  {
    name: 'watch: stop ends everything: no timer is left and a later change is not reloaded',
    break: 'watch-stop-keeps-timer',
    rule: async (ctx) => {
      const w = world();
      await w.watcher.start();
      await w.advance(600);
      w.watcher.stop();
      ctx.eq(w.pending(), 0, 'timers left at once after stop');
      w.change({ size: 1100, lastModified: 2 });
      await w.advance(3000);
      ctx.eq(w.reloads.length, 0, 'reloads after stop');
      ctx.eq(w.pending(), 0, 'timers left after stop');
      ctx.eq(w.watcher.state, 'stopped', 'state');
    },
  },
  {
    name: 'watch: verifyGlb accepts a whole GLB and says what is wrong with a truncated one or one whose JSON does not parse',
    break: 'glb-skip-truncation-check',
    rule: async (ctx) => {
      const g = new GlbWriter();
      g.scene([]);
      const whole = g.build();
      const source = (bytes) => ({ size: bytes.byteLength, read: async (offset, length) => bytes.subarray(offset, offset + length) });
      const ok = await verifyGlb(source(whole));
      ctx.eq(typeof ok.json, 'object', 'a whole file gives the parsed JSON');
      const cut = await ctx.throws(() => verifyGlb(source(truncate(whole, whole.byteLength - 8))), 'a file cut short');
      ctx.assert(/truncated|still being written/.test(cut.message), `the message: ${cut.message}`);
      const longer = await ctx.throws(() => verifyGlb(source(patchU32(whole, 8, whole.byteLength + 64))), 'a header that promises more than the file has');
      ctx.assert(/truncated|still being written/.test(longer.message), `the message: ${longer.message}`);
      const text = new TextEncoder().encode('{"asset":{"version":"2.0"');
      const padded = new Uint8Array(Math.ceil(text.byteLength / 4) * 4).fill(0x20);
      padded.set(text);
      const broken = new Uint8Array(20 + padded.byteLength);
      const dv = new DataView(broken.buffer);
      dv.setUint32(0, 0x46546c67, true);
      dv.setUint32(4, 2, true);
      dv.setUint32(8, broken.byteLength, true);
      dv.setUint32(12, padded.byteLength, true);
      dv.setUint32(16, 0x4e4f534a, true);
      broken.set(padded, 20);
      const bad = await ctx.throws(() => verifyGlb(source(broken)), 'JSON that stops in the middle');
      ctx.assert(/JSON/.test(bad.message), `the message: ${bad.message}`);
    },
  },
];

/** A little over one poll: the change made at time 0 is seen, and the stability wait is under way. */
function PollEdge() { return POLL_MS + 20; }
