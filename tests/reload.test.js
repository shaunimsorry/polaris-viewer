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

// Reloading the open file on the GPU (src/core/frame.js `reload`): the new version is built beside the old
// one and swapped in, and what is not the file stays: the camera, the mode, the device and its pipelines.
// The old version's pages are freed, a file that fails to load changes nothing, the occlusion history and a
// ground probe in flight belong to the old version and are dropped, and the loop draws the new frame once and
// goes idle. Scenes are written with the test GLB writer. Every rule has a planted break checked inside src/.

import { makeFrame, openBytes, readPixels, diffPictures, coverage } from './lib/engine.js';
import { FRAME_STALL_MS } from '../src/core/limits.js';
import { GlbWriter } from './lib/glbwriter.js';
import { addMesh, boxData, gridData } from './lib/synth.js';
import { loadGlb } from '../src/core/gltf.js';
import { reloadFailureText } from '../src/ui/reloadfile.js';

const deg = Math.PI / 180;
const FRONT = { target: [0, 1, 0], distance: 14, azimuth: 0, elevation: 15 * deg };
const SMALL = { width: 120, height: 90 };

const parse = (bytes) => loadGlb(bytes, { readBin: true });
const material = (w, rgb) => w.material({ pbrMetallicRoughness: { baseColorFactor: [rgb[0], rgb[1], rgb[2], 1], metallicFactor: 0 } });

/**
 * A ground and two boxes. The left box is the one that changes between versions: version 1 has it red, near the
 * ground's middle; version 2 moves it towards the viewer and makes it green. The right box never changes.
 */
function twoBoxes(version) {
  const w = new GlbWriter();
  const box = boxData();
  const ground = addMesh(w, gridData(1, 40), { material: material(w, [0.5, 0.5, 0.5]) });
  const left = addMesh(w, box, { material: material(w, version === 1 ? [0.9, 0.1, 0.1] : [0.1, 0.8, 0.2]) });
  const right = addMesh(w, box, { material: material(w, [0.2, 0.3, 0.9]) });
  w.scene([
    w.node({ mesh: ground }),
    w.node({ mesh: left, translation: [-3, 0.5, version === 1 ? 0 : 2.5] }),
    w.node({ mesh: right, translation: [3, 0.5, 0] }),
  ]);
  return w.build();
}

/** A horizontal square of 40 m at height `h`. */
function floorAt(h) {
  const w = new GlbWriter();
  const mesh = addMesh(w, {
    positions: new Float32Array([-20, h, -20, 20, h, -20, 20, h, 20, -20, h, 20]),
    indices: new Uint16Array([0, 3, 2, 0, 2, 1]),
    min: [-20, h, -20], max: [20, h, 20],
  }, { material: material(w, [0.3, 0.6, 0.3]) });
  w.scene([w.node({ name: 'floor', mesh })]);
  return w.build();
}

/** A wall with boxes behind it and in front: much of the scene is hidden, so the occlusion test has work to do. `shift` moves what is behind. */
function wallScene(shift) {
  const w = new GlbWriter();
  const colours = [[0.9, 0.2, 0.2], [0.2, 0.8, 0.3], [0.25, 0.35, 0.9], [0.9, 0.8, 0.2]];
  const boxes = colours.map((c) => addMesh(w, boxData(), { material: material(w, c) }));
  const wall = addMesh(w, {
    positions: new Float32Array([-20, 0, 0, 20, 0, 0, 20, 16, 0, -20, 16, 0]),
    indices: new Uint16Array([0, 1, 2, 0, 2, 3]),
    min: [-20, 0, 0], max: [20, 16, 0],
  }, { material: material(w, [0.6, 0.6, 0.65]) });
  const nodes = [w.node({ mesh: wall })];
  for (let k = 0; k < 120; k++) {
    nodes.push(w.node({
      mesh: boxes[(k + shift) % 4],
      translation: [-38 + (k % 20) * 4 + shift * 0.3, 0.5 + Math.floor(k / 20) * 2.4, -3 - ((k * 7) % 11)],
      scale: [1.5, 1.5, 1.5],
    }));
  }
  for (let k = 0; k < 8; k++) nodes.push(w.node({ mesh: boxes[k % 4], translation: [-14 + k * 4, 1, 9 + (k % 3) * 2], scale: [1.4, 1.4, 1.4] }));
  w.scene(nodes);
  return w.build();
}

/** A file whose u8-indexed primitives must be converted on the CPU and do not fit the one small pool page of the test. */
function tooBig() {
  const w = new GlbWriter();
  const verts = 255;
  const pos = new Float32Array(verts * 3);
  for (let i = 0; i < verts; i++) pos.set([Math.cos(i) * 3, i * 0.02, Math.sin(i) * 3], i * 3);
  const posAcc = w.accessor(pos, 'VEC3', { min: [-3, 0, -3], max: [3, 5.1, 3], target: 34962 });
  const nodes = [];
  for (let p = 0; p < 20; p++) {
    const idx = new Uint8Array(3000);
    for (let i = 0; i < 3000; i++) idx[i] = (i * 7 + p) % verts;
    nodes.push(w.node({ mesh: w.mesh([{ attributes: { POSITION: posAcc }, indices: w.accessor(idx, 'SCALAR', { target: 34963 }) }]) }));
  }
  w.scene(nodes);
  return w.build();
}

/** Draw the frame from where its camera is, and read the picture. */
async function draw(env) {
  env.frame.renderFrame();
  return readPixels(env.device, env.target.texture, env.target.width, env.target.height);
}

/** The pixels of `a` and `b` that differ, as { left, right }: how many are in the left half of the picture and how many in the right. */
function halves(a, b, width, height) {
  let left = 0;
  let right = 0;
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const p = (y * width + x) * 4;
      if (a[p] !== b[p] || a[p + 1] !== b[p + 1] || a[p + 2] !== b[p + 2]) (x < width / 2 ? left++ : right++);
    }
  }
  return { left, right };
}

/** A scheduler that holds the one tick it was asked for until the test runs it. */
function fakeScheduler() {
  const s = {
    pending: null, next: 1,
    request(fn) { s.pending = { id: s.next++, fn }; return s.pending.id; },
    cancel(id) { if (s.pending && s.pending.id === id) s.pending = null; },
    drain(max = 50) { let n = 0; while (n < max && s.pending) { const p = s.pending; s.pending = null; p.fn(); n++; } return n; },
  };
  return s;
}

export const tests = [
  {
    name: 'reload: the camera, the mode and the view survive, and the picture changes where the file changed and nowhere else',
    break: 'reload-resets-camera',
    rule: async (ctx) => {
      const env = await makeFrame(ctx, SMALL);
      try {
        const f = env.frame;
        await openBytes(f, twoBoxes(1));
        f.camera.setView(FRONT);
        f.setMode('free');
        f.camera.look(0.05, -0.02);
        const before = f.camera.pose();
        const a = await draw(env);
        ctx.assert(coverage(a, SMALL.width, SMALL.height) > 500, 'the first picture is empty');
        const { model, bin } = await parse(twoBoxes(2));
        const r = await f.reload(model, bin);
        ctx.eq(f.flycam.mode, 'free', 'camera mode after the reload');
        ctx.eq(JSON.stringify(f.camera.pose()), JSON.stringify(before), 'the camera after the reload');
        ctx.eq(f.scene.info.nodes, 3, 'the scene holds the new version');
        ctx.assert(r.firstFrameMs >= 0, 'the reload reports its first frame');
        const b = await draw(env);
        const d = halves(a, b, SMALL.width, SMALL.height);
        ctx.assert(d.left > 30, `the picture should change where the left box moved and changed colour: ${d.left} pixels differ on the left`);
        ctx.eq(d.right, 0, 'pixels that differ on the right, where nothing changed');
        // the same version shown by a frame that never saw the old one looks the same
        const alone = await makeFrame(ctx, SMALL);
        try {
          await openBytes(alone.frame, twoBoxes(2));
          alone.frame.camera.setPose(before);
          const c = await draw(alone);
          ctx.eq(diffPictures(b, c, 0).pixels, 0, 'pixels that differ from the new version opened alone');
        } finally { alone.done(); }
      } finally { env.done(); }
    },
  },
  {
    name: 'reload: the old version\'s pages and tables are freed: GPU memory is that of one scene after every reload, and the peak of the swap is more',
    break: 'reload-leaks-old-pages',
    rule: async (ctx) => {
      const env = await makeFrame(ctx, SMALL);
      try {
        const f = env.frame;
        const mem = f.mem;
        await openBytes(f, twoBoxes(1));
        const settled = async () => { await draw(env); await f.whenIdle(); return mem.bytes; }; // a frame first: the cull makes its readback buffer on the first one
        const one = await settled();
        const versions = [twoBoxes(2), twoBoxes(1), twoBoxes(2), twoBoxes(1)];
        let last = null;
        for (const bytes of versions) {
          const { model, bin } = await parse(bytes);
          last = await f.reload(model, bin);
          ctx.eq(await settled(), one, 'GPU bytes after a reload');
          ctx.eq(f.scene.pool.pages.length, 1, 'pool pages after a reload');
        }
        ctx.assert(last.peakBytes > one, `the peak of the swap (${last.peakBytes}) should be more than one scene (${one}): both were on the GPU together`);
        ctx.eq(last.beforeBytes, one, 'bytes before the swap');
        ctx.eq(last.afterBytes, one, 'bytes after the swap');
        // the same file opened the plain way takes the same memory
        const { model, bin } = await parse(twoBoxes(1));
        await f.load(model, bin);
        ctx.eq(await settled(), one, 'GPU bytes of a plain open of the same file');
      } finally { env.done(); }
    },
  },
  {
    name: 'reload: a file that fails to load leaves the old picture, the old scene and its memory as they were, and the next good file loads',
    break: 'reload-failure-drops-old',
    rule: async (ctx) => {
      const env = await makeFrame(ctx, { ...SMALL, sceneOptions: { pageBytes: 65536, maxPages: 1 } });
      try {
        const f = env.frame;
        await openBytes(f, twoBoxes(1));
        f.camera.setView(FRONT);
        const a = await draw(env);
        await f.whenIdle();
        const info = f.scene.info;
        const bytes = env.device.__mem.bytes;
        const big = await parse(tooBig());
        const e = await ctx.throws(() => f.reload(big.model, big.bin), 'a file that does not fit the pool must fail to reload');
        ctx.assert(/page/.test(e.message), `the error should say the pool pages ran out: ${e.message}`);
        ctx.eq(f.scene.info, info, 'the scene after the failed reload');
        await f.whenIdle();
        ctx.eq(env.device.__mem.bytes, bytes, 'GPU bytes after the failed reload');
        ctx.eq(diffPictures(await draw(env), a, 0).pixels, 0, 'pixels that differ from the picture before the failed reload');
        const good = await parse(twoBoxes(2));
        await f.reload(good.model, good.bin);
        const b = await draw(env);
        ctx.assert(halves(a, b, SMALL.width, SMALL.height).left > 30, 'the next good file is shown');
      } finally { env.done(); }
    },
  },
  {
    name: 'reload: occlusion on and off draw the same picture after a reload, and the new version starts with no history',
    break: 'reload-keeps-occlusion-history',
    rule: async (ctx) => {
      const on = await makeFrame(ctx, { ...SMALL, occlusion: true });
      const off = await makeFrame(ctx, { ...SMALL, occlusion: false });
      try {
        const view = (f) => f.camera.setLookFrom([0, 6, 30], [0, 0, -1], [0, 1, 0]);
        await openBytes(on.frame, wallScene(0));
        await openBytes(off.frame, wallScene(0));
        view(on.frame);
        view(off.frame);
        for (let i = 0; i < 3; i++) { await draw(on); await on.frame.whenIdle(); }
        const seen = (await on.frame.culler.readHistory()).reduce((n, v) => n + v, 0);
        ctx.assert(seen > 20, `the history of the first version should hold visible work items: ${seen}`);
        const next = await parse(wallScene(1));
        await on.frame.reload(next.model, next.bin);
        const again = await parse(wallScene(1));
        await off.frame.reload(again.model, again.bin);
        const r = await on.frame.culler.readBack(); // what the swap's own first frame did
        ctx.eq(r.phases[0].drawn, 0, 'work items drawn in phase 1 of the first frame of the new version (no history yet)');
        ctx.assert(r.phases[1].drawn > 100, `phase 2 of that frame drew only ${r.phases[1].drawn} work items`);
        const mine = await draw(on);
        const d = diffPictures(mine, await draw(off), 0);
        ctx.eq(d.pixels, 0, `${d.pixels} pixels differ from the picture without occlusion`);
        ctx.assert(coverage(mine, SMALL.width, SMALL.height) > 500, 'the picture is empty');
      } finally { on.done(); off.done(); }
    },
  },
  {
    name: 'reload: a ground probe in flight when the new version is swapped in answers for the old one and is dropped; the ground is asked for again',
    break: 'reload-applies-stale-probe',
    rule: async (ctx) => {
      const clock = { t: 5000 };
      const env = await makeFrame(ctx, { ...SMALL, extra: { now: () => clock.t } });
      try {
        const f = env.frame;
        await openBytes(f, floorAt(0));
        f.camera.setLookFrom([0, 6, 0], [0, 0, -1], [0, 1, 0]);
        f.setMode('walk');
        await f.ensureProbe();
        clock.t += 1000;
        await f.askProbe();
        ctx.near(f.flycam.ground, 0, 0.1, 'the ground under the eye in the first version');
        const next = await parse(floorAt(2));
        const staged = await f.stageReload(next.model, next.bin);
        f.flycam.probeNeeded = true;
        clock.t += 1000;
        const asked = f.askProbe(); // goes to the old version's cull and pool, and is still in the air when the swap happens
        ctx.assert(asked !== null, 'a probe was sent');
        const swapped = staged.commit();
        await Promise.all([asked, swapped]);
        ctx.eq(f.flycam.inFlight, false, 'a probe is still marked as in flight');
        clock.t += 1000;
        const again = f.askProbe();
        ctx.assert(again !== null, 'the ground is asked for again after the swap');
        await again;
        ctx.near(f.flycam.ground, 2, 0.1, 'the ground under the eye in the new version (the answer for the old one must not be applied)');
      } finally { env.done(); }
    },
  },
  {
    name: 'reload: the loop draws the new picture once and goes idle',
    break: 'reload-draws-twice',
    rule: async (ctx) => {
      const env = await makeFrame(ctx, SMALL);
      try {
        const f = env.frame;
        await openBytes(f, twoBoxes(1));
        const sched = fakeScheduler();
        f.start(sched);
        sched.drain();
        const { model, bin } = await parse(twoBoxes(2));
        const staged = await f.stageReload(model, bin);
        f.invalidate(); // something else asked for a picture just before the swap
        const frames = f.frames;
        await staged.commit();
        ctx.eq(f.frames - frames, 1, 'pictures drawn by the swap');
        sched.drain();
        ctx.eq(f.frames - frames, 1, 'pictures drawn once the loop ran: the one of the swap already showed the new version');
        ctx.eq(sched.pending, null, 'the loop asks for no more ticks');
      } finally { env.done(); }
    },
  },
  {
    name: 'reload: every scene is made over one shared-resources object: a field added to it is still there after a reload, and nothing is copied field by field',
    break: 'sibling-copies-shared-fields',
    rule: async (ctx) => {
      const env = await makeFrame(ctx, SMALL);
      try {
        const f = env.frame;
        await openBytes(f, twoBoxes(1));
        const first = f.scene;
        const shared = first.shared;
        shared.deviceLevelField = { answer: 42 }; // something a later change adds to what scenes share
        const { model, bin } = await parse(twoBoxes(2));
        await f.reload(model, bin);
        ctx.assert(f.scene !== first, 'the reload swapped the scene');
        ctx.assert(f.scene.shared === shared, 'the scene after the reload shares the very object of the first');
        ctx.eq(f.scene.shared.deviceLevelField && f.scene.shared.deviceLevelField.answer, 42, 'a field added to the shared object, seen after the reload');
        ctx.assert(f.scene.renderLayout === shared.renderLayout && f.scene.cullLayout === shared.cullLayout && f.scene.bounds === shared.bounds && f.scene.dummy === shared.dummy, 'the layouts, the bounds pass and the dummy buffer are the shared ones');
        ctx.assert(shared.owner === f.scene, 'the scene now drawn owns the shared resources (it destroys them last)');
      } finally { env.done(); }
    },
  },
  {
    name: 'reload: swapping a scene in does what a first load does once its scene is built: cull buffers for its work, the renderer told, the load times kept; and the camera stays',
    break: 'commit-skips-adopt-step',
    rule: async (ctx) => {
      const env = await makeFrame(ctx, SMALL);
      try {
        const f = env.frame;
        const trace = [];
        const configured = [];
        const spy = (object, name, label) => {
          const real = object[name].bind(object);
          object[name] = (...args) => { trace.push(label); if (label === 'cull') configured.push(args[0]); return real(...args); };
        };
        spy(f.culler, 'configure', 'cull');
        spy(f.renderer, 'sceneChanged', 'renderer');
        spy(f.flycam, 'home', 'home');
        spy(f.flycam, '_forgetGround', 'ground');
        await openBytes(f, twoBoxes(1));
        const load = [...new Set(trace)].sort();
        ctx.eq(JSON.stringify(load), JSON.stringify(['cull', 'ground', 'home', 'renderer']), 'what a plain load does after the scene is built');
        f.camera.setView(FRONT);
        const pose = f.camera.pose();
        trace.length = 0;
        const { model, bin } = await parse(twoBoxes(2));
        const staged = await f.stageReload(model, bin);
        trace.length = 0;
        const epoch = f._sceneEpoch;
        await staged.commit();
        const swap = [...new Set(trace)].sort();
        ctx.eq(JSON.stringify(swap), JSON.stringify(['cull', 'ground', 'renderer']), 'what the swap does: the same, except the camera goes nowhere');
        ctx.eq(f._sceneEpoch, epoch + 1, 'scenes swapped in');
        ctx.assert(f.loadPhases === staged.phases, 'the load times of the swapped-in scene are kept');
        ctx.eq(JSON.stringify(f.camera.pose()), JSON.stringify(pose), 'the camera after the swap');
        ctx.eq(configured[configured.length - 1], f.scene.numWork, 'the cull was last configured for the work of the new scene');
      } finally { env.done(); }
    },
  },
  {
    name: 'reload: a swap that waits for its frame is let go when the device is lost or already lost, and by the loop recovering from a stall; it never waits on a tick that will not come',
    break: 'commit-waits-after-loss',
    rule: async (ctx) => {
      const clock = { t: 1000 };
      const env = await makeFrame(ctx, { ...SMALL, extra: { now: () => clock.t } });
      try {
        const f = env.frame;
        await openBytes(f, twoBoxes(1));
        const sched = fakeScheduler();
        f.start(sched);
        sched.drain();
        await f.whenIdle();
        const swapOf = async (n) => {
          const { model, bin } = await parse(twoBoxes(n));
          return f.stageReload(model, bin);
        };
        const settles = async (promise, what) => {
          let timer = null;
          const late = new Promise((_, reject) => { timer = setTimeout(() => reject(new Error(`${what}: the swap is still waiting for a frame after 1 s`)), 1000); });
          try { return await Promise.race([promise, late]); } finally { clearTimeout(timer); }
        };
        const behind = () => { f._inFlight = f.maxInFlight; }; // the GPU has the most frames the loop allows

        // 1. the device is lost while the swap waits for its turn
        let staged = await swapOf(2);
        behind();
        let swapped = staged.commit();
        sched.drain(3); // the tick finds the GPU behind and draws nothing
        f._onDeviceLost();
        await settles(swapped, 'device lost during the wait');
        ctx.eq(f.scene.info.nodes, 3, 'the scene after the swap');
        f.deviceLost = false;
        f._inFlight = 0;

        // 2. the device was lost before the swap began
        staged = await swapOf(1);
        behind();
        f.deviceLost = true;
        await settles(staged.commit(), 'device already lost');
        f.deviceLost = false;
        f._inFlight = 0;

        // 3. the loop gives up waiting for the frames in flight (a stall) and the swap goes on
        staged = await swapOf(2);
        behind();
        const frames = f.frames;
        swapped = staged.commit();
        sched.drain(3);
        ctx.eq(f.frames, frames, 'frames drawn while the GPU is behind');
        clock.t += FRAME_STALL_MS + 10;
        sched.drain(3);
        await settles(swapped, 'stall recovery');
        ctx.eq(f.frames, frames + 1, 'frames drawn when the loop recovered: the swap\'s own');
      } finally { env.done(); }
    },
  },
  {
    name: 'reload: when the new version does not fit in GPU memory beside the old one, the old one is dropped first and the new one loaded in its place, once, with a notice; the camera stays',
    break: 'reload-oom-no-fallback',
    rule: async (ctx) => {
      const notices = [];
      const env = await makeFrame(ctx, { ...SMALL, extra: { onNotice: (t) => notices.push(t) } });
      const device = env.device;
      const make = device.createBuffer;
      try {
        const f = env.frame;
        const mem = f.mem;
        await openBytes(f, twoBoxes(1));
        f.camera.setView(FRONT);
        f.setMode('free');
        const pose = f.camera.pose();
        const a = await draw(env);
        await f.whenIdle();
        const one = mem.bytes;
        // a GPU that has room for one more small buffer and not for a second scene's pool
        const budget = one + 65536;
        let refused = 0;
        device.createBuffer = (desc) => {
          if (mem.bytes + desc.size > budget) { refused++; throw new RangeError('out of memory (the budget of this test)'); }
          return make.call(device, desc);
        };
        const { model, bin } = await parse(twoBoxes(2));
        const staged = await f.stageReload(model, bin);
        ctx.assert(refused > 0, 'the budget refused a buffer: the new version did not fit beside the old one');
        ctx.eq(staged.fellBack, true, 'the reload fell back to loading in place');
        ctx.eq(notices.length, 1, 'notices');
        ctx.assert(/graphics memory/.test(notices[0]), `the notice should say what happened: ${notices[0]}`);
        await staged.commit();
        ctx.eq(f.scene.info.nodes, 3, 'the scene holds the new version');
        ctx.eq(f.flycam.mode, 'free', 'camera mode after the reload');
        ctx.eq(JSON.stringify(f.camera.pose()), JSON.stringify(pose), 'the camera after the reload');
        await f.whenIdle();
        ctx.eq(mem.bytes, one, 'GPU bytes after the reload: one scene');
        const b = await draw(env);
        ctx.assert(halves(a, b, SMALL.width, SMALL.height).left > 30, 'the picture shows the new version');
        // memory is back: the next reload is built beside the old one again, and needs no fallback
        device.createBuffer = make;
        const next = await parse(twoBoxes(1));
        const second = await f.stageReload(next.model, next.bin);
        ctx.eq(second.fellBack, false, 'the next reload, with room, builds beside the old scene');
        await second.commit();
        ctx.eq(notices.length, 1, 'notices after the next reload');
      } finally {
        device.createBuffer = make;
        env.done();
      }
    },
  },
  {
    name: 'reload: when the fallback load in place fails too, the error says the picture is gone, and the message does not claim that the last good version is shown',
    break: 'reload-failure-text-says-last-good',
    rule: async (ctx) => {
      const notices = [];
      const env = await makeFrame(ctx, { ...SMALL, extra: { onNotice: (t) => notices.push(t) } });
      const device = env.device;
      const make = device.createBuffer;
      try {
        const f = env.frame;
        const mem = f.mem;
        await openBytes(f, twoBoxes(1));
        await f.whenIdle();
        // a GPU that cannot give a geometry page (1 MiB or more): the new version fits neither beside the old scene nor in its place
        device.createBuffer = (desc) => {
          if (desc.size >= (1 << 20)) throw new RangeError('out of memory (the limit of this test)');
          return make.call(device, desc);
        };
        const { model, bin } = await parse(twoBoxes(2));
        const e = await ctx.throws(() => f.stageReload(model, bin), 'a reload that fits nowhere');
        ctx.eq(notices.length, 1, 'notices: the fallback was tried');
        ctx.eq(e.pictureLost, true, 'the error says the old version is gone: ');
        ctx.eq(f.scene.info, null, 'the scene is empty');
        const lost = reloadFailureText(e);
        ctx.assert(/could not be loaded/.test(lost.head), `the message says the picture could not be loaded: ${lost.head}`);
        ctx.assert(!/last good version/.test(lost.head + lost.tail), `the message must not claim a last good version: ${lost.tail}`);
        const plain = reloadFailureText(new Error('the file changed'));
        ctx.assert(/could not be reloaded/.test(plain.head) && /last good version/.test(plain.tail), `an ordinary failed reload keeps the last good version: ${plain.head}${plain.tail}`);
        // memory is back: the next reload works
        device.createBuffer = make;
        const next = await parse(twoBoxes(1));
        await (await f.stageReload(next.model, next.bin)).commit();
        ctx.eq(f.scene.info.nodes, 3, 'the scene after the next reload');
      } finally {
        device.createBuffer = make;
        env.done();
      }
    },
  },
];
