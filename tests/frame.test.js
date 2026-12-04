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
// a dispose during it leaks nothing.

import { makeFrame, openBytes } from './lib/engine.js';
import { GlbWriter } from './lib/glbwriter.js';
import { addMesh } from './lib/synth.js';
import { noIntents } from '../src/core/flycam.js';
import { Probe } from '../src/core/probe.js';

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
async function setup(ctx, { probe = true, width = 64, height = 48 } = {}) {
  const clock = { t: 5000 };
  const env = await makeFrame(ctx, { width, height, extra: { now: () => clock.t } });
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
];
