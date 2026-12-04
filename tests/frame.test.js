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

// Render on demand (src/core/frame.js), with a scheduler and a clock the test turns by hand: an idle frame
// draws nothing; the loop keeps running while a key is held, while the eye height eases and while a probe
// is owed, and stops afterwards; the first tick of a run starts standing still; a reload or a dispose with
// a probe in flight leaves nothing running. And the ground probe's set-up: a failure is told to the user, and
// a dispose during it leaks nothing. And the cap on frames in flight: with the GPU behind by the cap a tick
// draws nothing and reads no input but stays in the loop; a finished (or failed) frame frees its slot; a wait that
// never ends is given up after a while; a lost device ends the loop.

import { makeFrame, openBytes } from './lib/engine.js';
import { GlbWriter } from './lib/glbwriter.js';
import { addMesh } from './lib/synth.js';
import { noIntents } from '../src/core/flycam.js';
import { Probe } from '../src/core/probe.js';
import { FRAME_STALL_MS, MAX_FRAMES_IN_FLIGHT } from '../src/core/limits.js';

const TICK_MS = 1000 / 60;

/** A ground quad 40 m by 40 m at height 0. */
function groundFile() {
  const w = new GlbWriter();
  const material = w.material({ pbrMetallicRoughness: { baseColorFactor: [0.3, 0.6, 0.3, 1], metallicFactor: 0 } });
  const mesh = addMesh(w, {
    positions: new Float32Array([-20, 0, -20, 20, 0, -20, 20, 0, 20, -20, 0, 20]),
    indices: new Uint16Array([0, 3, 2, 0, 2, 1]),
    min: [-20, 0, -20],
    max: [20, 0, 20],
  }, { material });
  w.scene([w.node({ name: 'ground', mesh })]);
  return w.build();
}

/** A scheduler that holds the one tick it was asked for until the test runs it. */
function fakeScheduler() {
  const s = {
    requests: 0, cancels: 0, pending: null, next: 1,
    request(fn) { s.requests++; s.pending = { id: s.next++, fn }; return s.pending.id; },
    cancel(id) { s.cancels++; if (s.pending && s.pending.id === id) s.pending = null; },
  };
  return s;
}

/** A frame with the ground file open, a fake scheduler and a clock the test turns. */
async function setup(ctx, { probe = true, width = 64, height = 48, cap = Infinity } = {}) {
  const clock = { t: 5000 };
  const env = await makeFrame(ctx, { width, height, extra: { now: () => clock.t, ...(cap === null ? {} : { maxFramesInFlight: cap }) } }); // cap null: the default of the product
  const bytes = groundFile();
  await openBytes(env.frame, bytes);
  if (probe) await env.frame.ensureProbe();
  env.bytes = bytes;
  env.clock = clock;
  env.sched = fakeScheduler();
  /** Run the pending tick, with the clock `ms` later. @returns {boolean} whether there was one */
  env.tick = (ms = TICK_MS) => {
    const p = env.sched.pending;
    if (!p) return false;
    env.sched.pending = null;
    clock.t += ms;
    p.fn();
    return true;
  };
  /** Run ticks until there is none pending (at most `max`). @returns {number} how many ran */
  env.drain = (max = 400) => { let n = 0; while (n < max && env.tick()) n++; return n; };
  env.keys = (held) => { env.frame.intents = { read: () => ({ ...noIntents(), forward: held.on }), active: () => held.on }; };
  return env;
}

/**
 * Put a GPU that is "behind" under the frame: each `onSubmittedWorkDone` the frame asks for stays open until the test
 * finishes or fails it. `waits` are the open ones, oldest first. `restore()` gives the real queue back.
 */
function fakeGpu(env) {
  const queue = env.device.queue;
  const gpu = {
    waits: [],
    finish(n = 1) { for (let i = 0; i < n; i++) gpu.waits.shift().resolve(); return settle(); },
    fail(n = 1) { for (let i = 0; i < n; i++) gpu.waits.shift().reject(new Error('device lost')); return settle(); },
    restore() { delete queue.onSubmittedWorkDone; },
  };
  queue.onSubmittedWorkDone = () => new Promise((resolve, reject) => gpu.waits.push({ resolve, reject }));
  return gpu;
}

/** Let the promises that were settled run their callbacks. */
const settle = () => new Promise((r) => setTimeout(r, 0));

/** Wait (in real time, a few milliseconds at a time) until `test()` is true; false after about two seconds. */
async function until(test) {
  for (let i = 0; i < 400; i++) {
    if (test()) return true;
    await new Promise((r) => setTimeout(r, 5));
  }
  return test();
}

export const tests = [
  {
    name: 'frame: an idle frame draws nothing: a tick that finds nothing changed draws no picture and asks for no next tick; a change draws once',
    break: 'frame-idle-redraws',
    rule: async (ctx) => {
      const env = await setup(ctx, { probe: false });
      try {
        const f = env.frame;
        f.start(env.sched);
        ctx.assert(env.sched.pending !== null, 'starting asks for a first tick');
        const frames0 = f.frames;
        ctx.eq(env.drain(), 2, 'a tick that draws the picture that was asked for, and one that finds nothing more to do');
        ctx.eq(f.frames - frames0, 1, 'one picture');
        ctx.eq(env.sched.pending, null, 'and asks for no more: the loop sleeps');
        f.wake();
        ctx.eq(env.drain(), 1, 'a wake with nothing changed runs one tick');
        ctx.eq(f.frames - frames0, 1, 'which draws nothing');
        ctx.eq(env.sched.pending, null, 'and the loop sleeps again');
        for (let i = 0; i < 50; i++) { env.clock.t += 100; f.wake(); env.drain(); }
        ctx.eq(f.frames - frames0, 1, 'fifty more wakes with nothing changed: still no picture');
        // the camera moved: one picture (and the tick after it finds nothing more to do)
        f.camera.look(0.1, 0);
        f.wake();
        ctx.eq(env.drain(), 2, 'a moved camera: a tick that draws, then one that finds it still');
        ctx.eq(f.frames - frames0, 2, 'one more picture');
        ctx.eq(env.sched.pending, null, 'asleep again');
        f.invalidate();
        env.drain();
        ctx.eq(f.frames - frames0, 3, 'invalidate draws once');
      } finally { env.done(); }
    },
  },
  {
    name: 'frame: while a key is held every tick draws and asks for the next; after it is released the loop stops; the first tick of a run has dt 0, however long the idle time was',
    break: 'tick-first-dt-not-zero',
    rule: async (ctx) => {
      const env = await setup(ctx, { probe: false });
      try {
        const f = env.frame;
        f.camera.setPose({ eye: [0, 5, 0], yaw: 0, pitch: 0 });
        f.flycam.setMode('free');
        const held = { on: true };
        env.keys(held);
        f.start(env.sched);
        const z0 = f.camera.eye[2];
        const frames0 = f.frames;
        env.tick();
        ctx.eq(f.camera.eye[2], z0, 'the first tick of a run stands still (dt 0)');
        ctx.assert(env.sched.pending !== null, 'a key is held: the next tick is asked for');
        for (let i = 0; i < 20; i++) {
          ctx.assert(env.sched.pending !== null, `tick ${i + 2}: the loop is still running while the key is held`);
          env.tick();
        }
        ctx.near(z0 - f.camera.eye[2], 14 * (20 * TICK_MS) / 1000, 1e-6, 'twenty ticks of 1/60 s at 14 m/s');
        ctx.assert(f.frames - frames0 >= 20, `every tick drew a picture: ${f.frames - frames0}`);
        held.on = false;
        const stopped = env.drain();
        ctx.assert(stopped <= 2, `after the release the loop stopped within ${stopped} ticks`);
        ctx.eq(env.sched.pending, null, 'asleep: nothing is asked for');
        const frames1 = f.frames;
        // a long idle time, then the key goes down again: the first tick must not use the time that passed
        env.clock.t += 600000;
        held.on = true;
        f.wake();
        const z1 = f.camera.eye[2];
        env.tick();
        ctx.eq(f.camera.eye[2], z1, 'after ten idle minutes the first tick of the new run still stands still');
        env.tick();
        ctx.near(z1 - f.camera.eye[2], 14 * TICK_MS / 1000, 1e-6, 'the second tick moves by one tick of time');
        ctx.assert(f.frames > frames1, 'and it drew');
        held.on = false;
        env.drain();
        ctx.eq(env.sched.pending, null, 'asleep again');
      } finally { env.done(); }
    },
  },
  {
    name: 'frame: while the eye height eases towards the ground the loop keeps running, and it stops once the eye is there; a probe in flight lets it sleep until the answer wakes it',
    break: 'tick-stops-while-easing',
    rule: async (ctx) => {
      const env = await setup(ctx);
      try {
        const f = env.frame;
        f.camera.setPose({ eye: [0, 3, 0], yaw: 0, pitch: 0 });
        f.start(env.sched);
        env.drain();
        f.setMode('walk'); // the ground is not known yet: a probe is owed
        const frames0 = f.frames;
        ctx.eq(env.drain(), 1, 'one tick sends the probe');
        ctx.eq(f.flycam.inFlight, true, 'the probe is in flight');
        ctx.eq(env.sched.pending, null, 'with the answer on its way the loop sleeps');
        ctx.assert(await until(() => env.sched.pending !== null), 'the answer wakes the loop');
        ctx.near(f.flycam.ground, 0, 2e-3, 'the ground it found');
        const ticks = env.drain();
        ctx.assert(ticks > 20 && ticks < 200, `the eye eased over ${ticks} ticks (about 0.9 s at 60 a second)`);
        ctx.assert(f.frames - frames0 >= ticks - 2, `the ticks of the ease drew pictures: ${f.frames - frames0} for ${ticks}`);
        ctx.near(f.camera.eye[1], 1.6, 1e-3, 'the eye is 1.6 m above the ground');
        ctx.eq(f.flycam.easing, false, 'the ease is over');
        ctx.eq(env.sched.pending, null, 'and the loop sleeps');
      } finally { env.done(); }
    },
  },
  {
    name: 'frame: a probe that is owed but cannot be sent yet (100 ms since the last) keeps the loop running until it is sent, then the loop sleeps until the answer',
    break: 'tick-ignores-owed-probe',
    rule: async (ctx) => {
      const env = await setup(ctx);
      try {
        const f = env.frame;
        f.camera.setPose({ eye: [0, 1.6, 0], yaw: 0, pitch: 0 });
        f.start(env.sched);
        env.drain();
        f.setMode('walk');
        env.drain();
        ctx.assert(await until(() => f.flycam.groundFound !== null), 'the first answer arrived');
        env.drain();
        ctx.eq(f.flycam.inFlight, false, 'nothing in flight');
        env.clock.t += 1000;
        // the eye moves 2 m (as if carried): a probe is sent and answered; then it moves again at once
        f.camera.eye = [2, f.camera.eye[1], 0]; f.camera.touch();
        f.wake();
        env.drain(1);
        ctx.eq(f.flycam.inFlight, true, 'the first move: a probe was sent');
        ctx.assert(await until(() => !f.flycam.inFlight), 'its answer arrived');
        env.drain();
        f.camera.eye = [4, f.camera.eye[1], 0]; f.camera.touch();
        f.wake();
        ctx.eq(env.tick(), true, 'a tick runs for the second move');
        ctx.eq(f.flycam.inFlight, false, 'less than 100 ms since the last probe: it is not sent');
        ctx.assert(env.sched.pending !== null, 'but it is owed, so the loop goes on');
        let waited = 0;
        while (!f.flycam.inFlight && env.tick()) waited++;
        ctx.assert(waited >= 1 && waited <= 8, `the loop ran ${waited} more ticks (the rest of the 100 ms) until the probe was sent`);
        ctx.eq(f.flycam.inFlight, true, 'the probe was sent');
        ctx.assert(f.flycam.probeAt[0] === 4, `at the new place: ${f.flycam.probeAt}`);
        env.drain();
        ctx.eq(env.sched.pending, null, 'with the answer on its way the loop sleeps');
        ctx.assert(await until(() => env.sched.pending !== null), 'the answer wakes it');
        env.drain();
        ctx.eq(f.flycam.inFlight, false, 'the answer was taken');
        ctx.eq(env.sched.pending, null, 'and it sleeps again with nothing owed');
      } finally { env.done(); }
    },
  },
  {
    name: 'frame: a reload with a probe in flight leaves nothing stuck: the stale answer is dropped, the probe is free again, and walking in the new file finds its ground',
    break: 'probe-inflight-never-cleared',
    rule: async (ctx) => {
      const env = await setup(ctx);
      try {
        const f = env.frame;
        f.camera.setPose({ eye: [0, 3, 0], yaw: 0, pitch: 0 });
        f.start(env.sched);
        env.drain();
        f.setMode('walk');
        env.drain(1);
        ctx.eq(f.flycam.inFlight, true, 'a probe is in flight');
        f.home(); // the start view: the answer is now about another place
        await openBytes(f, env.bytes); // and the file is loaded again meanwhile
        ctx.assert(await until(() => !f.flycam.inFlight), 'the stale answer arrived and the probe is free again');
        ctx.eq(f.flycam.ground, null, 'it was not taken for the ground of the new view');
        ctx.eq(f.probe.busy, false, 'the probe has no request open');
        env.drain();
        ctx.eq(env.sched.pending, null, 'the loop is asleep');
        f.camera.setPose({ eye: [0, 3, 0], yaw: 0, pitch: 0 });
        f.setMode('walk');
        env.drain();
        ctx.assert(await until(() => f.flycam.groundFound !== null), 'walking in the new file: the probe answers');
        env.drain();
        ctx.near(f.camera.eye[1], 1.6, 1e-3, `and the eye is 1.6 m above the ground (found ${f.flycam.groundFound}, ground ${f.flycam.ground}, mode ${f.flycam.mode})`);
        ctx.eq(env.sched.pending, null, 'the loop sleeps');
      } finally { env.done(); }
    },
  },
  {
    name: 'frame: dispose with a probe in flight cancels the loop, and the answer that arrives afterwards asks for nothing',
    break: 'frame-dispose-keeps-running',
    rule: async (ctx) => {
      const env = await setup(ctx);
      let disposed = false;
      try {
        const f = env.frame;
        f.camera.setPose({ eye: [0, 3, 0], yaw: 0, pitch: 0 });
        f.start(env.sched);
        env.drain();
        f.setMode('walk');
        env.drain(1);
        ctx.eq(f.flycam.inFlight, true, 'a probe is in flight');
        f.wake(); // a tick is waiting as well
        ctx.assert(env.sched.pending !== null, 'a tick is waiting');
        f.dispose();
        disposed = true;
        ctx.eq(env.sched.pending, null, 'dispose cancelled the waiting tick');
        const asked = env.sched.requests;
        await until(() => !f.flycam.inFlight);
        for (let i = 0; i < 20; i++) await new Promise((r) => setTimeout(r, 5));
        ctx.eq(env.sched.requests, asked, 'nothing was asked of the scheduler after dispose');
        ctx.eq(env.sched.pending, null, 'and nothing is waiting');
        f.wake();
        f.invalidate();
        ctx.eq(env.sched.pending, null, 'a wake or an invalidate after dispose does nothing');
      } finally { if (disposed) env.target.destroy(); else env.done(); }
    },
  },
  {
    name: 'frame: when the ground probe cannot be made, walking and driving say so on the page (the eye would otherwise never follow the ground, silently)',
    break: 'probe-failure-silent',
    rule: async (ctx) => {
      const notices = [];
      const env = await makeFrame(ctx, { width: 64, height: 48, extra: { onNotice: (t) => notices.push(t) } });
      try {
        await openBytes(env.frame, groundFile());
        env.frame.shaders = { ...env.frame.shaders, probe: 'this is not a shader' }; // the probe's pipelines cannot be compiled
        env.device.pushErrorScope('validation'); // the error of the shader is the one that is wanted here
        env.frame.setMode('walk');
        let failure = null;
        await env.frame.ensureProbe().catch((e) => { failure = e; });
        const gpu = await env.device.popErrorScope();
        ctx.assert(failure !== null, 'the set-up failed');
        ctx.assert(gpu !== null, 'the GPU reported the bad shader');
        ctx.eq(notices.length, 1, `one notice: ${JSON.stringify(notices)}`);
        ctx.assert(/ground/.test(notices[0]) && /walking|driving/.test(notices[0]), `it says what is lost: ${notices[0]}`);
        ctx.eq(env.frame.probe, null, 'there is no probe');
        ctx.eq(env.frame.flycam.mode, 'walk', 'the mode itself was changed');
      } finally { env.done(); }
    },
  },
  {
    name: 'frame: dispose while the ground probe is being made leaves no probe behind: the one made afterwards is disposed at once',
    break: 'probe-init-leaks-after-dispose',
    rule: async (ctx) => {
      const env = await makeFrame(ctx, { width: 64, height: 48 });
      const made = [];
      const init = Probe.prototype.init;
      Probe.prototype.init = function patched(...args) { made.push(this); return init.apply(this, args); };
      try {
        await openBytes(env.frame, groundFile());
        env.frame.setMode('walk'); // starts making the probe
        env.frame.dispose(); // and the frame goes away before it is ready
        const probe = await env.frame.ensureProbe();
        ctx.eq(probe, null, 'no probe is handed out after dispose');
        ctx.eq(made.length, 1, 'one probe was made');
        ctx.eq(made[0].disposed, true, 'and it was disposed');
        ctx.eq(env.frame.probe, null, 'the frame does not keep it');
      } finally {
        Probe.prototype.init = init;
        env.target.destroy();
      }
    },
  },
  {
    name: 'frame: with the GPU behind by the cap a tick draws nothing and reads no input; once a frame completes the next tick draws; the distance moved over the whole time is speed times time',
    break: 'frame-cap-ignored',
    rule: async (ctx) => {
      const env = await setup(ctx, { probe: false, cap: null });
      let gpu = null;
      try {
        const f = env.frame;
        ctx.eq(MAX_FRAMES_IN_FLIGHT, 2, 'the cap is 2');
        f.camera.setPose({ eye: [0, 5, 0], yaw: 0, pitch: 0 });
        f.flycam.setMode('free');
        let reads = 0;
        const held = { on: true };
        f.intents = { read: () => { reads++; return { ...noIntents(), forward: held.on }; }, active: () => held.on };
        gpu = fakeGpu(env);
        f.start(env.sched);
        const z0 = f.camera.eye[2];
        const t0 = env.clock.t + TICK_MS; // the first tick's time: dt 0 there
        const frames0 = f.frames;
        env.tick();
        env.tick();
        ctx.eq(f.frames - frames0, 2, 'two ticks, two pictures: the GPU is now behind by 2');
        ctx.eq(gpu.waits.length, 2, 'both are waiting for the GPU');
        const framesBehind = f.frames;
        const readsBehind = reads;
        const zBehind = f.camera.eye[2];
        for (let i = 0; i < 4; i++) {
          ctx.eq(env.tick(), true, `behind, tick ${i + 1}: there is a tick to run (the loop did not stop)`);
          ctx.eq(f.frames, framesBehind, `behind, tick ${i + 1}: no picture`);
          ctx.eq(reads, readsBehind, `behind, tick ${i + 1}: the input was not read`);
          ctx.eq(f.camera.eye[2], zBehind, `behind, tick ${i + 1}: the camera did not move`);
        }
        await gpu.finish(1);
        ctx.eq(env.tick(), true, 'a frame completed: the next tick runs');
        ctx.eq(f.frames, framesBehind + 1, 'and draws');
        ctx.eq(reads, readsBehind + 1, 'and reads the input');
        // on: the GPU finishes one frame for every three ticks; time keeps adding up
        for (let i = 0; i < 60; i++) {
          env.tick();
          if (i % 3 === 2 && gpu.waits.length > 0) await gpu.finish(1);
        }
        ctx.assert(f.frames - framesBehind > 10 && f.frames - framesBehind < 40, `about one picture in three ticks: ${f.frames - framesBehind} of 61`);
        ctx.assert(gpu.waits.length <= MAX_FRAMES_IN_FLIGHT, `never more than the cap in flight: ${gpu.waits.length}`);
        // the last tick that drew is the last time that counts: finish what is waiting and run one more
        await gpu.finish(gpu.waits.length);
        env.tick();
        const seconds = (env.clock.t - t0) / 1000;
        const moved = z0 - f.camera.eye[2];
        ctx.near(moved, 14 * seconds, 1e-6, `${moved.toFixed(4)} m moved in ${seconds.toFixed(4)} s at 14 m/s`);
        held.on = false;
        await gpu.finish(gpu.waits.length);
        env.drain();
        ctx.eq(env.sched.pending, null, 'after the release the loop sleeps');
      } finally { if (gpu) gpu.restore(); env.done(); }
    },
  },
  {
    name: 'frame: a wait for the GPU that fails (a rejected promise) still frees its slot: the next tick draws',
    break: 'frame-inflight-leaks-on-reject',
    rule: async (ctx) => {
      const env = await setup(ctx, { probe: false, cap: null });
      let gpu = null;
      try {
        const f = env.frame;
        gpu = fakeGpu(env);
        f.start(env.sched);
        f.invalidate();
        env.tick();
        f.invalidate();
        env.tick();
        ctx.eq(gpu.waits.length, 2, 'two frames in flight');
        const drawn = f.frames;
        f.invalidate();
        env.tick();
        ctx.eq(f.frames, drawn, 'behind by 2: the tick draws nothing');
        await gpu.fail(1);
        ctx.eq(f.stats().inFlight, 1, 'the failed wait gave its slot back');
        env.drain(3);
        ctx.eq(f.frames, drawn + 1, 'the next tick draws');
        await gpu.fail(gpu.waits.length);
        ctx.eq(f.stats().inFlight, 0, 'every failed wait gave its slot back');
        env.drain();
        ctx.eq(env.sched.pending, null, 'and the loop sleeps');
      } finally { if (gpu) gpu.restore(); env.done(); }
    },
  },
  {
    name: 'frame: behind the GPU a skipped tick loses nothing: an owed probe is sent afterwards, the eye still eases to the ground, and a change asked for meanwhile is drawn',
    break: 'frame-skip-no-wake',
    rule: async (ctx) => {
      const env = await setup(ctx, { cap: null });
      let gpu = null;
      try {
        const f = env.frame;
        f.camera.setPose({ eye: [0, 3, 0], yaw: 0, pitch: 0 });
        f.start(env.sched);
        env.drain();
        await f.whenIdle(); // the real frames are done before the stand-in GPU takes over
        await settle();
        gpu = fakeGpu(env);
        f.invalidate(); env.tick(); // two pictures that the GPU does not finish
        f.invalidate(); env.tick();
        ctx.eq(gpu.waits.length, 2, 'two frames in flight');
        f.setMode('walk'); // a probe is owed (and the picture changes)
        const drawn = f.frames;
        for (let i = 0; i < 10; i++) {
          ctx.eq(env.tick(), true, `behind, tick ${i + 1}: the loop is still there`);
        }
        ctx.eq(f.frames, drawn, 'nothing was drawn meanwhile');
        ctx.eq(f.flycam.inFlight, false, 'and the probe has not been sent');
        await gpu.finish(gpu.waits.length);
        ctx.eq(env.tick(), true, 'the GPU caught up: a tick runs');
        ctx.eq(f.frames, drawn + 1, 'the change asked for meanwhile is drawn');
        ctx.eq(f.flycam.inFlight, true, 'and the owed probe is sent');
        ctx.assert(await until(() => env.sched.pending !== null), 'its answer wakes the loop');
        // the eye eases down: the GPU finishes every frame at once, so the cap does not get in the way
        let guard = 0;
        while (env.sched.pending !== null && guard++ < 400) {
          env.tick();
          await gpu.finish(gpu.waits.length);
        }
        ctx.near(f.camera.eye[1], 1.6, 1e-3, 'the eye is 1.6 m above the ground');
        ctx.eq(f.flycam.easing, false, 'the ease is over');
        ctx.eq(env.sched.pending, null, 'and the loop sleeps');
      } finally { if (gpu) gpu.restore(); env.done(); }
    },
  },
  {
    name: 'frame: a wait that never ends is given up after the stall time: until then nothing is drawn, then the loop draws again, and the answers of the forgotten frames free no slot of the new ones',
    break: 'frame-stall-never-recovers',
    rule: async (ctx) => {
      const env = await setup(ctx, { probe: false, cap: null });
      let gpu = null;
      try {
        const f = env.frame;
        gpu = fakeGpu(env);
        f.start(env.sched);
        f.invalidate(); env.tick();
        f.invalidate(); env.tick();
        ctx.eq(gpu.waits.length, 2, 'two frames in flight, and the GPU never answers');
        const stale = gpu.waits.splice(0);
        const drawn = f.frames;
        f.invalidate();
        for (let i = 0; i < 8; i++) env.tick(200); // 1.6 s of the display refreshing, the GPU silent
        ctx.eq(f.frames, drawn, 'before the stall time: nothing drawn');
        ctx.eq(env.sched.pending !== null, true, 'and the loop is still asking');
        for (let i = 0; i < 5; i++) env.tick(200);
        ctx.assert(f.frames > drawn, 'after the stall time the loop draws again');
        ctx.eq(f.stats().inFlight, 1, 'one new frame in flight');
        f.invalidate();
        env.tick();
        ctx.eq(f.stats().inFlight, 2, 'two new frames in flight');
        for (const w of stale) w.resolve();
        await settle();
        ctx.eq(f.stats().inFlight, 2, 'the forgotten frames answering late free nothing');
        f.invalidate();
        const drawn2 = f.frames;
        env.tick();
        ctx.eq(f.frames, drawn2, 'so the cap still holds');
      } finally { if (gpu) gpu.restore(); env.done(); }
    },
  },
  {
    name: 'frame: when the device is lost the loop draws nothing and asks for nothing, even behind the GPU (it does not spin)',
    break: 'frame-lost-spins',
    rule: async (ctx) => {
      const env = await setup(ctx, { probe: false, cap: null });
      let gpu = null;
      try {
        const f = env.frame;
        gpu = fakeGpu(env);
        f.start(env.sched);
        f.invalidate(); env.tick();
        f.invalidate(); env.tick();
        ctx.eq(gpu.waits.length, 2, 'two frames in flight that will never be reported');
        let lose = null;
        f._watchLoss(new Promise((resolve) => { lose = resolve; }));
        ctx.eq(f.deviceLost, false, 'the device is there');
        lose({ reason: 'unknown' });
        await settle();
        ctx.eq(f.deviceLost, true, 'its loss was noticed');
        const drawn = f.frames;
        f.invalidate();
        ctx.eq(env.tick(), true, 'a tick runs');
        ctx.eq(f.frames, drawn, 'it draws nothing');
        ctx.eq(env.sched.pending, null, 'and asks for no next tick');
        f.wake();
        env.tick(5000);
        ctx.eq(f.frames, drawn, 'five seconds later: still nothing');
        ctx.eq(env.sched.pending, null, 'and still asleep');
      } finally { if (gpu) gpu.restore(); env.done(); }
    },
  },
  {
    name: 'frame: a GPU that answers one frame in three seconds while a key is held is slow, not stuck: the frames really queued stay bounded over a minute, and the picture is not frozen',
    break: 'frame-stall-ignores-late-answer',
    rule: async (ctx) => {
      const env = await setup(ctx, { probe: false, cap: null });
      let gpu = null;
      try {
        const f = env.frame;
        f.camera.setPose({ eye: [0, 5, 0], yaw: 0, pitch: 0 });
        f.flycam.setMode('free');
        env.keys({ on: true });
        gpu = fakeGpu(env);
        f.start(env.sched);
        const frames0 = f.frames;
        let peak = 0;
        const ticks = Math.round(60000 / TICK_MS);
        for (let i = 0; i < ticks; i++) {
          env.tick();
          peak = Math.max(peak, gpu.waits.length); // every frame the GPU has not answered yet, forgotten ones included
          if (i % 180 === 179 && gpu.waits.length > 0) await gpu.finish(1); // 180 ticks are 3 s
        }
        ctx.assert(peak <= 8, `at most 8 frames were ever queued on the GPU in a minute: ${peak}`);
        ctx.assert(f.frames - frames0 >= 10, `the picture went on: ${f.frames - frames0} frames in a minute`);
        ctx.assert(env.sched.pending !== null, 'and the loop is still running');
      } finally { if (gpu) gpu.restore(); env.done(); }
    },
  },
  {
    name: 'frame: the frames the loop forgot answering late free no slot of the new ones: the cap still holds',
    break: 'frame-stale-answer-frees',
    rule: async (ctx) => {
      const env = await setup(ctx, { probe: false, cap: null });
      let gpu = null;
      try {
        const f = env.frame;
        gpu = fakeGpu(env);
        f.start(env.sched);
        f.invalidate(); env.tick();
        f.invalidate(); env.tick();
        const stale = gpu.waits.splice(0);
        ctx.eq(stale.length, 2, 'two frames in flight that the GPU does not answer');
        f.invalidate();
        for (let i = 0; i < 14; i++) env.tick(200); // past the stall time: the two are forgotten
        ctx.assert(f.stats().inFlight >= 1, 'new frames were drawn');
        f.invalidate();
        env.tick();
        ctx.eq(f.stats().inFlight, 2, 'two new frames in flight');
        for (const w of stale) w.resolve();
        await settle();
        ctx.eq(f.stats().inFlight, 2, 'the forgotten frames answered late and freed nothing');
        const drawn = f.frames;
        f.invalidate();
        env.tick();
        ctx.eq(f.frames, drawn, 'so the cap still holds');
      } finally { if (gpu) gpu.restore(); env.done(); }
    },
  },
  {
    name: 'frame: after the loop gave up waiting, the stall time starts again: the next frames are waited for as long as the first ones were',
    break: 'frame-stall-timer-not-reset',
    rule: async (ctx) => {
      const env = await setup(ctx, { probe: false, cap: null });
      let gpu = null;
      try {
        const f = env.frame;
        gpu = fakeGpu(env);
        f.start(env.sched);
        f.invalidate(); env.tick();
        f.invalidate(); env.tick();
        f.invalidate();
        for (let i = 0; i < 14; i++) env.tick(200); // the first two are given up on after 2 s
        f.invalidate(); env.tick(); // a second frame goes up: two new ones are in flight and the GPU is silent again
        ctx.eq(f.stats().inFlight, 2, 'two new frames in flight');
        const drawn = f.frames;
        f.invalidate();
        for (let i = 0; i < 8; i++) env.tick(200); // 1.6 s
        ctx.eq(f.frames, drawn, 'less than the stall time later: nothing is drawn and the new frames are still waited for');
        for (let i = 0; i < 8; i++) env.tick(200);
        ctx.assert(f.frames > drawn, 'after the stall time they are given up on too');
      } finally { if (gpu) gpu.restore(); env.done(); }
    },
  },
  {
    name: 'frame: a run that starts while the GPU is at the cap counts its time from the first skipped tick: the distance moved is speed times the clock time',
    break: 'frame-cap-run-loses-time',
    rule: async (ctx) => {
      const env = await setup(ctx, { probe: false, cap: null });
      let gpu = null;
      try {
        const f = env.frame;
        f.camera.setPose({ eye: [0, 5, 0], yaw: 0, pitch: 0 });
        f.flycam.setMode('free');
        const held = { on: false };
        env.keys(held);
        gpu = fakeGpu(env);
        f.start(env.sched);
        f.invalidate(); env.tick();
        f.invalidate(); env.tick();
        env.drain();
        ctx.eq(gpu.waits.length, 2, 'two frames in flight: the GPU is at the cap');
        ctx.eq(env.sched.pending, null, 'and the loop is idle');
        const z0 = f.camera.eye[2];
        held.on = true; // a key goes down
        f.wake();
        const t0 = env.clock.t + TICK_MS; // the first tick of the run: skipped
        for (let i = 0; i < 3; i++) ctx.eq(env.tick(), true, `skipped tick ${i + 1} runs`);
        ctx.eq(f.camera.eye[2], z0, 'nothing moved while the GPU was at the cap');
        await gpu.finish(1);
        env.tick(); // draws
        for (let i = 0; i < 10; i++) { env.tick(); await gpu.finish(gpu.waits.length); }
        const seconds = (env.clock.t - t0) / 1000;
        const moved = z0 - f.camera.eye[2];
        ctx.near(moved, 14 * seconds, 1e-6, `${moved.toFixed(4)} m moved in ${seconds.toFixed(4)} s at 14 m/s`);
        held.on = false;
        await gpu.finish(gpu.waits.length);
        env.drain();
        ctx.eq(env.sched.pending, null, 'after the release the loop sleeps');
      } finally { if (gpu) gpu.restore(); env.done(); }
    },
  },
];
