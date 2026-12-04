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

// The frame's core for the view modes (src/core/frame.js): several renderers on one frame, a switch that waits for the
// new renderer and costs one frame, the context every renderer gets, and the state that follows a reload swap. The extra
// modes are test renderers made here: Flat's own renderer under another name, with a log of what the frame did to it, so
// a picture drawn in "another mode" is Flat's picture and can be held against the stored golden ones.

import { makeFrame, openBytes, readPixels, diffPictures, showMode } from './lib/engine.js';
import { GlbWriter } from './lib/glbwriter.js';
import { addMesh, boxData, gridData } from './lib/synth.js';
import { createFlatRenderer, FLAT_WGSL } from '../src/render/flat/index.js';
import { loadShaders } from '../src/platform/shaders.js';
import { loadGlb } from '../src/core/gltf.js';
import { createTextureTarget } from '../src/core/frame.js';
import { DEFAULT_LOOK } from '../src/core/camera.js';
import {
  FRAMES, HEIGHT, MSAA, VIEWS, WIDTH, adapterInfo, adapterKey, compareBytes, loadManifest, loadPictures, loadSceneBytes,
} from './golden/record.js';

const deg = Math.PI / 180;
const SMALL = { width: 96, height: 72 };

const parse = (bytes) => loadGlb(bytes, { readBin: true });
const material = (w, rgb) => w.material({ pbrMetallicRoughness: { baseColorFactor: [...rgb, 1], metallicFactor: 0 } });

/** Let the promises that were settled, and the timers of 0 ms, run. */
const settle = () => new Promise((r) => setTimeout(r, 0));
const wait = (ms) => new Promise((r) => setTimeout(r, ms));

/**
 * A renderer for the tests: Flat's, drawing Flat's picture, under the name `name`. `log` gets one entry per thing the frame did to
 * it: `{ name, what, ... }`. It is not usable before `init` has resolved (`render` throws), as a real renderer's pipelines are not.
 * @param {{ gate?: Promise<void>, left?: number, events?: boolean, readyAfter?: number, cullOptions?: () => object }} [opts] gate: `init` waits for
 *   it; left: the passes of `progress()` before it says 1 (one per frame, counted in `finish`); events: also listen to every event of the
 *   context; readyAfter: `ready()` says false this many times, then true (`log.polls[name]` counts the calls), and `render` throws before the first true;
 *   cullOptions: the renderer's options for the view's Culler; atInitEnd: called, synchronously, as the last thing `init` does (the frame sees
 *   the init end one microtask later); failInit: `init` throws, after it has registered its listeners
 */
function testRenderer(name, log, { gate = null, left = 0, events = true, readyAfter = 0, cullOptions = null, atInitEnd = null, failInit = false } = {}) {
  const note = (what, extra = {}) => log.push({ name, what, ...extra });
  return () => {
    const inner = createFlatRenderer();
    let inited = false;
    let remaining = left;
    let polls = 0;
    let readyAnswered = readyAfter === 0;
    return {
      name,
      async init(ctx) {
        note('init');
        log.ctx ||= {};
        log.ctx[name] = ctx;
        if (gate) await gate;
        await inner.init(ctx);
        inited = true;
        if (events) for (const ev of ['load', 'swap', 'discard', 'reset', 'resize', 'look', 'sun', 'visibility', 'selection', 'mode', 'preparing']) ctx.on(ev, (payload) => note(`event ${ev}`, { payload }));
        if (failInit) throw new Error(`${name}: init failed (a test)`);
        if (atInitEnd) atInitEnd();
      },
      ready() {
        polls++;
        (log.polls ||= {})[name] = polls;
        if (polls > readyAfter) readyAnswered = true;
        return readyAnswered;
      },
      resize(w, h) { note('resize', { w, h }); },
      setToggles(t) { note('toggles', { t: { ...t } }); },
      keepDepth: () => false,
      sceneChanged(a) { note('sceneChanged', { a }); },
      prepare() { note('prepare'); },
      ...(cullOptions ? { cullOptions } : {}),
      render(f) {
        if (!inited) throw new Error(`${name}: drawn before its init was done`);
        if (!readyAnswered) throw new Error(`${name}: drawn before it said it was ready`);
        note('render', { pass: f.pass, keepDepth: f.keepDepth });
        inner.render(f);
      },
      finish() { note('finish'); remaining--; },
      progress: () => (remaining > 0 ? 0.5 : 1),
      dispose() { note('dispose'); inner.dispose(); },
    };
  };
}

const count = (log, name, what) => log.filter((e) => e.name === name && e.what === what).length;
/** Frames a renderer drew: one per `first` or `only` pass. */
const framesOf = (log, name) => log.filter((e) => e.name === name && e.what === 'render' && e.pass !== 'second').length;

/** What `p` settles to, or 'hung' when it has not within `ms` (the timer is cleared either way: a test leaves none pending). */
function within(p, ms = 300) {
  let id = null;
  const timer = new Promise((resolve) => { id = setTimeout(() => resolve('hung'), ms); });
  return Promise.race([p, timer]).finally(() => clearTimeout(id));
}

/** Make `name` the mode that draws: ask for it and draw frames until it is the one drawing. Resolves when its first frame is done on the GPU. */
async function show(ctx, env, name) {
  const p = env.frame.setViewMode(name);
  for (let i = 0; i < 600 && env.frame.viewMode !== name; i++) { await wait(5); env.frame.renderFrame(); }
  ctx.eq(env.frame.viewMode, name, `the mode shown after asking for "${name}"`);
  ctx.assert(await p === true, `the switch to "${name}" resolved true`);
}

/** Put a GPU that is "behind" under the frame: each `onSubmittedWorkDone` stays open until the test finishes it. */
function holdGpu(device) {
  const queue = device.queue;
  const gpu = { waits: [], finishAll() { for (const w of gpu.waits.splice(0)) w(); return settle(); }, restore() { delete queue.onSubmittedWorkDone; } };
  queue.onSubmittedWorkDone = () => new Promise((resolve) => gpu.waits.push(resolve));
  return gpu;
}

/** A scheduler that holds the one tick it was asked for until the test runs it. */
function fakeScheduler() {
  const s = {
    requests: 0, pending: null, next: 1,
    request(fn) { s.requests++; s.pending = { id: s.next++, fn }; return s.pending.id; },
    cancel(id) { if (s.pending && s.pending.id === id) s.pending = null; },
  };
  return s;
}

/** Run the ticks the scheduler holds (the loop asks for the next one itself), at most `max`. @returns {number} how many ran */
function drain(sched, clock, max = 60) {
  let n = 0;
  while (n < max && sched.pending) {
    const p = sched.pending;
    sched.pending = null;
    clock.t += 1000 / 60;
    p.fn();
    n++;
  }
  return n;
}

/** A card 1 m square facing +z: the smallest file with a work item. */
function groundFile() {
  const w = new GlbWriter();
  const mesh = addMesh(w, {
    positions: new Float32Array([-20, 0, -20, 20, 0, -20, 20, 0, 20, -20, 0, 20]),
    indices: new Uint16Array([0, 3, 2, 0, 2, 1]),
    min: [-20, 0, -20], max: [20, 0, 20],
  }, { material: material(w, [0.3, 0.6, 0.3]) });
  w.scene([w.node({ name: 'ground', mesh })]);
  return w.build();
}

/** A ground, two boxes: a handful of work items. */
function smallScene() {
  const w = new GlbWriter();
  const ground = addMesh(w, gridData(1, 20), { material: material(w, [0.5, 0.5, 0.5]) });
  const box = addMesh(w, boxData(), { material: material(w, [0.9, 0.2, 0.2]) });
  w.scene([w.node({ name: 'ground', mesh: ground }), w.node({ name: 'left', mesh: box, translation: [-3, 0.5, 0] }), w.node({ name: 'right', mesh: box, translation: [3, 0.5, 0] })]);
  return w.build();
}

/** A wall with many boxes behind it and a few in front: much of the scene is hidden, so the occlusion history is not trivial. */
function wallScene() {
  const w = new GlbWriter();
  const colours = [[0.9, 0.2, 0.2], [0.2, 0.8, 0.3], [0.25, 0.35, 0.9], [0.9, 0.8, 0.2]];
  const boxes = colours.map((c) => addMesh(w, boxData(), { material: material(w, c) }));
  const wall = addMesh(w, {
    positions: new Float32Array([-20, 0, 0, 20, 0, 0, 20, 16, 0, -20, 16, 0]),
    indices: new Uint16Array([0, 1, 2, 0, 2, 3]),
    min: [-20, 0, 0], max: [20, 16, 0],
  }, { material: material(w, [0.6, 0.6, 0.65]) });
  const nodes = [w.node({ mesh: wall })];
  for (let k = 0; k < 140; k++) {
    nodes.push(w.node({ mesh: boxes[k % 4], translation: [-38 + (k % 20) * 4, 0.5 + Math.floor(k / 20) * 2.4, -3 - ((k * 7) % 11)], scale: [1.5, 1.5, 1.5] }));
  }
  for (let k = 0; k < 8; k++) nodes.push(w.node({ mesh: boxes[k % 4], translation: [-14 + k * 4, 1 + (k % 3), 9 + (k % 4)], scale: [1.2, 1.2, 1.2] }));
  w.scene(nodes);
  return w.build();
}
const WALL_VIEW = { target: [0, 5, 0], distance: 40, azimuth: 0, elevation: 4 * deg };

/** The work items in the lists the cull wrote this frame, both phases and every bucket, sorted. */
const drawnSet = (rb) => rb.lists.flatMap((l) => Array.from(l)).sort((a, b) => a - b);

/** The golden set of this GPU, as the pin test finds it. */
async function goldenSet(ctx) {
  const { adapter } = await ctx.gpu();
  const info = await adapterInfo(adapter);
  const key = adapterKey(info);
  const manifest = await loadManifest();
  ctx.assert(manifest.sets && manifest.sets[key], `no golden for this GPU (key "${key}"): the pictures of the pin test are needed here too`);
  return { key, pictures: await loadPictures(key) };
}

/** A ground, a box and the same box mirrored (a negative scale): work items in two raster buckets. */
function mirroredScene() {
  const w = new GlbWriter();
  const ground = addMesh(w, gridData(1, 20), { material: material(w, [0.5, 0.5, 0.5]) });
  const box = addMesh(w, boxData(), { material: material(w, [0.9, 0.2, 0.2]) });
  w.scene([w.node({ name: 'ground', mesh: ground }), w.node({ name: 'plain', mesh: box, translation: [-3, 0.5, 0] }), w.node({ name: 'mirrored', mesh: box, translation: [3, 0.5, 0], scale: [-1, 1, 1] })]);
  return w.build();
}

/** Run the one tick the scheduler holds, a frame's time later. */
function tickOnce(sched, clock) {
  const p = sched.pending;
  sched.pending = null;
  clock.t += 1000 / 60;
  p.fn();
}

/** The 'mode' and 'preparing' events a renderer heard, as short texts. */
const heardModes = (log, name) => log
  .filter((e) => e.name === name && (e.what === 'event mode' || e.what === 'event preparing'))
  .map((e) => (e.what === 'event mode' ? `mode ${e.payload.name}<-${e.payload.old}` : `preparing ${e.payload.name}`));

export const tests = [
  {
    name: 'modes: Flat draws the golden pictures after the modes were cycled and after a file was loaded in another mode; every renderer made is told of a load and a swap, shown or not',
    break: 'mode-inactive-renderer-not-told',
    rule: async (ctx) => {
      const { pictures } = await goldenSet(ctx);
      const scenes = await loadSceneBytes();
      for (const [scene, occlusion] of [['clusters', true], ['mirrored', false]]) {
        for (const flow of ['cycled', 'loaded in another mode']) {
          const log = [];
          const env = await makeFrame(ctx, {
            width: WIDTH, height: HEIGHT, msaa: MSAA, occlusion,
            renderers: { flat: testRenderer('flat', log), a: testRenderer('a', log), b: testRenderer('b', log) },
          });
          try {
            const where = `${scene}, occlusion ${occlusion ? 'on' : 'off'}, ${flow}`;
            await env.frame.warmModes();
            ctx.eq(['flat', 'a', 'b'].map((n) => count(log, n, 'resize') > 0).join(), 'true,true,true', `${where}: every renderer was given its size by the warm-up, before any switch`);
            if (flow === 'cycled') {
              await openBytes(env.frame, scenes[scene]);
              for (const mode of ['a', 'b', 'flat']) await show(ctx, env, mode);
            } else {
              await show(ctx, env, 'a');
              await openBytes(env.frame, scenes[scene]); // the file arrives while "a" is shown
              await show(ctx, env, 'b');
              await show(ctx, env, 'flat');
            }
            for (const n of ['flat', 'a', 'b']) {
              ctx.eq(count(log, n, 'sceneChanged'), 1, `${where}: "${n}" was told of the load`);
              ctx.eq(count(log, n, 'event load'), 1, `${where}: "${n}" heard 'load'`);
              ctx.eq(count(log, n, 'event swap'), 1, `${where}: "${n}" heard 'swap'`);
            }
            for (const view of Object.keys(VIEWS[scene])) {
              env.frame.camera.setView(VIEWS[scene][view]);
              for (let i = 0; i < FRAMES; i++) env.frame.renderFrame();
              const got = await readPixels(env.device, env.target.texture, WIDTH, HEIGHT);
              const id = `${scene}.${view}.occlusion-${occlusion ? 'on' : 'off'}`;
              const d = compareBytes(got, pictures.get(id));
              ctx.eq(d.pixels, 0, `${where}, view ${view}: ${d.pixels} pixels differ from the stored picture (largest difference ${d.max})`);
            }
          } finally { env.done(); }
        }
      }
    },
  },
  {
    name: 'modes: a switch keeps the occlusion history and draws the same work items',
    break: 'mode-switch-resets-history',
    rule: async (ctx) => {
      const log = [];
      const env = await makeFrame(ctx, { ...SMALL, occlusion: true, renderers: { flat: testRenderer('flat', log), a: testRenderer('a', log), b: testRenderer('b', log) } });
      try {
        await env.frame.warmModes();
        await openBytes(env.frame, wallScene());
        env.frame.camera.setView(WALL_VIEW);
        for (let i = 0; i < 4; i++) env.frame.renderFrame();
        const settled = await env.frame.culler.readBack();
        ctx.assert(settled.phases[0].drawn > 20, `the history has settled: phase 1 draws ${settled.phases[0].drawn} work items`);
        ctx.eq(settled.phases[1].drawn, 0, 'in a still view phase 2 draws nothing');
        for (const mode of ['a', 'b', 'flat']) {
          await show(ctx, env, mode); // the frame that makes the switch is the last one drawn
          const after = await env.frame.culler.readBack();
          ctx.eq(after.phases[0].drawn, settled.phases[0].drawn, `after the switch to "${mode}": phase 1 still draws what the history says`);
          ctx.eq(after.phases[1].drawn, 0, `after the switch to "${mode}": nothing is left for phase 2`);
          ctx.eq(JSON.stringify(drawnSet(after)), JSON.stringify(drawnSet(settled)), `after the switch to "${mode}": the set of drawn work items`);
        }
      } finally { env.done(); }
    },
  },
  {
    name: 'modes: a switch asked for before the renderer is ready leaves the old mode drawing, and "preparing" lasts until the new mode\'s first frame is done on the GPU',
    break: 'mode-switch-before-ready',
    rule: async (ctx) => {
      const log = [];
      let release = null;
      const gate = new Promise((resolve) => { release = resolve; });
      const env = await makeFrame(ctx, { ...SMALL, renderers: { flat: testRenderer('flat', log), slow: testRenderer('slow', log, { gate }) } });
      let gpu = null;
      try {
        await openBytes(env.frame, groundFile());
        const names = [];
        env.frame.on('preparing', ({ name }) => names.push(name));
        let resolved = null;
        const p = env.frame.setViewMode('slow').then((r) => { resolved = r; return r; });
        ctx.eq(env.frame.preparing, 'slow', 'preparing from the call on');
        const before = framesOf(log, 'flat');
        for (let i = 0; i < 3; i++) { await settle(); env.frame.renderFrame(); }
        ctx.eq(env.frame.viewMode, 'flat', 'the old mode is still the one shown');
        ctx.eq(framesOf(log, 'flat') - before, 3, 'the old mode drew the three frames');
        ctx.eq(count(log, 'slow', 'render'), 0, 'the new renderer, not ready, drew nothing');
        ctx.eq(env.frame.preparing, 'slow', 'still preparing');
        ctx.eq(env.frame.viewModes().find((m) => m.name === 'slow').state, 'preparing', 'the mode list says so');
        ctx.assert(resolved === null, 'the switch is not resolved');
        gpu = holdGpu(env.device); // the GPU is behind: no frame is done until the test says so
        release();
        for (let i = 0; i < 600 && env.frame.viewMode !== 'slow'; i++) { await wait(5); env.frame.renderFrame(); }
        ctx.eq(env.frame.viewMode, 'slow', 'the new mode is shown once it is ready');
        ctx.assert(count(log, 'slow', 'render') >= 1, 'and it drew');
        ctx.eq(env.frame.preparing, 'slow', 'preparing while its first frame is not done on the GPU');
        ctx.assert(resolved === null, 'not resolved before the GPU has the frame');
        await gpu.finishAll();
        ctx.eq(env.frame.preparing, null, 'not preparing once the first frame is done');
        ctx.assert(await p === true, 'the switch resolved true');
        ctx.eq(names.join(), 'slow,', 'the preparing event: the name, then null');
      } finally {
        if (gpu) { gpu.restore(); await gpu.finishAll(); }
        release();
        env.done();
      }
    },
  },
  {
    name: 'modes: a switch draws one frame and the loop goes idle (render on demand)',
    break: 'mode-switch-spins',
    rule: async (ctx) => {
      const log = [];
      const clock = { t: 1000 };
      const env = await makeFrame(ctx, { ...SMALL, extra: { now: () => clock.t, maxFramesInFlight: Infinity }, renderers: { flat: testRenderer('flat', log), a: testRenderer('a', log) } });
      try {
        await env.frame.warmModes(); // the other renderer is made: the switch then takes no real time
        await openBytes(env.frame, groundFile());
        const sched = fakeScheduler();
        env.frame.start(sched);
        drain(sched, clock);
        ctx.assert(sched.pending === null, 'idle before the switch');
        const frames = env.frame.frames;
        const p = env.frame.setViewMode('a');
        for (let i = 0; i < 400 && !sched.pending; i++) await wait(5); // the renderer is made, then the loop is asked for one frame
        ctx.assert(sched.pending !== null, 'the switch asked for a frame');
        const ticks = drain(sched, clock);
        ctx.eq(env.frame.frames - frames, 1, `frames drawn for the switch (${ticks} ticks)`);
        ctx.eq(env.frame.viewMode, 'a', 'the new mode drew it');
        ctx.assert(sched.pending === null, 'the loop is idle again');
        ctx.assert(await p === true, 'resolved');
      } finally { env.done(); }
    },
  },
  {
    name: 'modes: a renderer whose progress is below 1 is drawn once more, then the loop idles',
    break: 'progress-loop-spins',
    rule: async (ctx) => {
      const log = [];
      const clock = { t: 1000 };
      // `left`: progress says 0.5 after the first frame and 1 after the second
      const env = await makeFrame(ctx, { ...SMALL, extra: { now: () => clock.t, maxFramesInFlight: Infinity }, renderers: { flat: testRenderer('flat', log), slowly: testRenderer('slowly', log, { left: 2 }) } });
      try {
        await env.frame.warmModes();
        await openBytes(env.frame, groundFile());
        const sched = fakeScheduler();
        env.frame.start(sched);
        drain(sched, clock);
        const frames = env.frame.frames;
        const p = env.frame.setViewMode('slowly');
        for (let i = 0; i < 400 && !sched.pending; i++) await wait(5);
        const ticks = drain(sched, clock);
        ctx.eq(framesOf(log, 'slowly'), 2, `frames the unfinished renderer drew (${ticks} ticks)`);
        ctx.eq(env.frame.frames - frames, 2, 'frames drawn in all');
        ctx.assert(sched.pending === null, 'the loop is idle once the renderer is complete');
        // a change that comes later still draws exactly once
        env.frame.invalidate();
        drain(sched, clock);
        ctx.eq(framesOf(log, 'slowly'), 3, 'one more frame for an invalidate');
        ctx.assert(await p === true, 'resolved');
      } finally { env.done(); }
    },
  },
  {
    name: 'modes: the revisions count what changed: a selection never bumps visibility, a look change bumps the sun only when the sun moved; the renderers hear each one',
    break: 'selection-bumps-visibility',
    rule: async (ctx) => {
      const log = [];
      const env = await makeFrame(ctx, { ...SMALL, renderers: { flat: testRenderer('flat', log), a: testRenderer('a', log) } });
      try {
        await env.frame.warmModes();
        await openBytes(env.frame, smallScene());
        const f = env.frame;
        const heard = [];
        f.on('selection', () => heard.push('selection'));
        f.on('visibility', () => heard.push('visibility'));
        const r = log.ctx.a.revisions;
        ctx.assert(r === f.revisions, 'the context shows the frame\'s own revisions');
        const base = { ...r };
        f.noteSelection();
        ctx.eq(r.selection, base.selection + 1, 'the selection revision');
        ctx.eq(r.visibility, base.visibility, 'a selection does not bump visibility');
        ctx.eq(heard.join(), 'selection', 'only the selection event');
        ctx.eq(f.setVisible(2, false), base.visibility + 1, 'setVisible returns the visibility revision');
        ctx.eq(r.visibility, base.visibility + 1, 'hiding a node bumps visibility');
        ctx.eq(r.selection, base.selection + 1, 'and not the selection');
        ctx.eq(heard.join(), 'selection,visibility', 'and tells the listeners');
        ctx.eq(count(log, 'a', 'event selection'), 1, 'the renderer heard the selection through its context');
        ctx.eq(count(log, 'a', 'event visibility'), 1, 'and the visibility change');
        // the look: the revision counts every change; the sun's only a change of the sun
        const look0 = r.look;
        f.setLook({ ev100: DEFAULT_LOOK.ev100 - 1 });
        ctx.eq(r.look, look0 + 1, 'a look change bumps the look revision');
        ctx.eq(r.sun, base.sun, 'and not the sun\'s');
        ctx.eq(count(log, 'a', 'event sun'), 0, 'no sun event');
        f.setLook({ sunLux: DEFAULT_LOOK.sunLux / 2 });
        ctx.eq(r.sun, base.sun + 1, 'a new sun illuminance bumps the sun revision');
        f.setLook({ sunDirection: [0, 1, 0] });
        ctx.eq(r.sun, base.sun + 2, 'a new sun direction too');
        f.setLook({ sunDirection: [0, 1, 0] });
        ctx.eq(r.look, look0 + 3, 'the same look again changes nothing');
        ctx.eq(count(log, 'a', 'event look'), 3, 'the renderer heard each look change');
        ctx.eq(JSON.stringify(log.ctx.a.look().sunDirection), '[0,1,0]', 'ctx.look() is the look');
        // the toggles reach every renderer that is made
        f.setToggles({ ao: false, wire: true });
        const last = log.filter((e) => e.what === 'toggles').slice(-2);
        ctx.eq(last.map((e) => e.name).sort().join(), 'a,flat', 'both renderers were told of the toggles');
        ctx.eq(JSON.stringify(log.ctx.a.toggles()), JSON.stringify({ shadows: true, ao: false, sky: true, wire: true }), 'ctx.toggles()');
      } finally { env.done(); }
    },
  },
  {
    name: 'modes: the other renderers are made after the first picture, pipelines first, then every renderer\'s targets, and never at the switch',
    break: 'mode-targets-made-at-switch',
    rule: async (ctx) => {
      const log = [];
      const env = await makeFrame(ctx, { ...SMALL, renderers: { flat: testRenderer('flat', log), a: testRenderer('a', log), b: testRenderer('b', log) } });
      try {
        const order = () => log.filter((e) => e.what === 'init' || e.what === 'resize').map((e) => `${e.what} ${e.name}`).join(', ');
        ctx.eq(order(), 'init flat, resize flat', 'before a picture only the shown renderer exists');
        await openBytes(env.frame, groundFile());
        env.frame.renderFrame(); // the first picture of the file: the warm-up starts when the GPU has it
        await env.frame.whenIdle();
        await env.frame.warmModes(); // the same run
        ctx.eq(order(), 'init flat, resize flat, init a, init b, resize a, resize b', 'every pipeline compiled first, then every renderer\'s targets');
        const states = env.frame.viewModes().map((m) => `${m.name}:${m.state}`).join();
        ctx.eq(states, 'flat:shown,a:ready,b:ready', 'the modes are ready to be switched to');
        const resizes = log.filter((e) => e.what === 'resize').length;
        await show(ctx, env, 'a');
        ctx.eq(log.filter((e) => e.what === 'resize').length, resizes, 'the switch made no targets');
        const smaller = createTextureTarget(env.device, 80, 60);
        try {
          env.frame.setTarget(smaller); // the target changes size: the renderer shown makes its targets now, the others once the size has settled
          env.frame.renderFrame();
          const resized = () => log.filter((e) => e.what === 'resize' && e.w === 80 && e.h === 60).map((e) => e.name).sort().join();
          ctx.eq(resized(), 'a', 'a resize reaches the renderer shown at once');
          await wait(env.frame.resizeSettleMs + 150);
          ctx.eq(resized(), 'a,b,flat', 'and every other renderer that has targets, once the size has stood still');
          ctx.eq(count(log, 'a', 'event resize'), 1, 'and the event');
        } finally { await env.frame.whenIdle(); smaller.destroy(); }
      } finally { env.done(); }
    },
  },
  {
    name: 'modes: the context has every member of the design (scene, makeCuller, on, revisions, textures, timing, look, toggles) and refuses an event it does not know',
    break: 'ctx-textures-missing',
    rule: async (ctx) => {
      const log = [];
      const env = await makeFrame(ctx, { ...SMALL, renderers: { flat: testRenderer('flat', log) } });
      try {
        await openBytes(env.frame, groundFile());
        const c = log.ctx.flat;
        for (const k of ['device', 'frameLayout', 'colorFormat', 'depth', 'msaa', 'pages', 'shaders', 'sceneLayout']) ctx.assert(c[k] !== undefined && c[k] !== null, `ctx.${k} exists`);
        for (const k of ['scene', 'makeCuller', 'on', 'look', 'toggles']) ctx.eq(typeof c[k], 'function', `ctx.${k} is a function`);
        ctx.assert(c.scene() === env.frame.scene, 'ctx.scene() is the scene shown');
        ctx.assert(c.textures && typeof c.textures.progress === 'function' && c.textures.progress() === 1, 'ctx.textures is a store with nothing loading');
        ctx.assert(c.textures.group() === null && c.textures.layout === null, 'a stub: no group, no layout');
        ctx.eq(c.timing.writes('any pass', 'both'), undefined, 'ctx.timing.writes with no timestamp ring times nothing and does not fail');
        for (const n of ['scene', 'bounds', 'cull', 'occlusion', 'pyramid', 'probe', 'shading', 'look', 'edges', 'mips', 'outline', 'flat']) ctx.assert(typeof c.shaders[n] === 'string' && c.shaders[n].length > 0, `ctx.shaders.${n} is loaded`);
        let threw = false;
        try { c.on('selected', () => {}); } catch { threw = true; }
        ctx.assert(threw, 'an event that does not exist is refused, not ignored');
        const off = c.on('look', () => {});
        ctx.eq(typeof off, 'function', 'on() returns the function that stops listening');
        off();
      } finally { env.done(); }
    },
  },
  {
    name: 'modes: a pass after the renderer asks for the depth to be kept: the renderer is told, a sampled depth exists without occlusion, the picture does not change; removing the pass undoes it',
    break: 'keep-depth-ignores-passes',
    rule: async (ctx) => {
      const log = [];
      const env = await makeFrame(ctx, { ...SMALL, occlusion: false, renderers: { flat: testRenderer('flat', log) } });
      try {
        await openBytes(env.frame, smallScene());
        const f = env.frame;
        f.camera.setView({ target: [0, 1, 0], distance: 14, azimuth: 0.3, elevation: 0.4 });
        f.renderFrame();
        const plain = await readPixels(env.device, env.target.texture, SMALL.width, SMALL.height);
        const last = () => log.filter((e) => e.what === 'render').slice(-1)[0];
        ctx.eq(last().keepDepth, false, 'no pass wants the depth: it is not kept');
        ctx.eq(f.textures.depth.usage & GPUTextureUsage.TEXTURE_BINDING, 0, 'without occlusion the depth cannot be sampled');
        const order = [];
        let wants = true;
        const remove = f.addPass({ name: 'test outline', needsDepth: () => wants, encode(enc, draw) { order.push({ after: log.length, size: draw.size.width, depth: Boolean(draw.depthView) }); } });
        f.renderFrame();
        ctx.eq(last().keepDepth, true, 'a pass wants the depth: the renderer is told to keep it');
        ctx.assert((f.textures.depth.usage & GPUTextureUsage.TEXTURE_BINDING) !== 0, 'the depth can now be sampled by the pass');
        ctx.eq(order.length, 1, 'the pass encoded');
        ctx.assert(log[order[0].after - 1].what === 'finish', 'after the renderer\'s finish');
        ctx.assert(order[0].size === SMALL.width && order[0].depth, 'and was given the frame\'s size and depth');
        const kept = await readPixels(env.device, env.target.texture, SMALL.width, SMALL.height);
        ctx.eq(diffPictures(plain, kept, 0).pixels, 0, 'keeping the depth does not change the picture');
        wants = false;
        f.renderFrame();
        ctx.eq(last().keepDepth, false, 'a pass that no longer wants it: not kept');
        remove();
        f.renderFrame();
        ctx.eq(order.length, 2, 'a removed pass encodes no more');
      } finally { env.done(); }
    },
  },
  {
    name: 'modes: a Culler made through makeCuller is sized for each scene when it is built, kept beside the old one, and is the one in use after the swap',
    break: 'culler-not-reconfigured-on-swap',
    rule: async (ctx) => {
      const log = [];
      const env = await makeFrame(ctx, { ...SMALL, renderers: { flat: testRenderer('flat', log) } });
      try {
        const f = env.frame;
        const made = log.ctx.flat.makeCuller({ role: 'extra' });
        await made.ready;
        await openBytes(f, smallScene());
        const first = f.scene;
        ctx.assert(first.numWork > 0, 'the file has work');
        ctx.eq(made.culler.numWork, first.numWork, 'a load into the scene shown sizes the made Culler');
        ctx.assert(made.culler.buf !== null, 'with buffers');
        const oldCuller = made.culler;
        let built = null;
        f.on('load', ({ scene }) => { built = scene; });
        const { model, bin } = await parse(wallScene());
        const staged = await f.stageReload(model, bin);
        ctx.assert(built !== null && built !== first, 'the new scene was built, and announced, before it is shown');
        ctx.assert(built.numWork > first.numWork, 'with more work than the old one');
        ctx.assert(made.culler === oldCuller, 'the old Culler is still the one in use');
        ctx.eq(oldCuller.numWork, first.numWork, 'with the old scene\'s work');
        ctx.assert(made.forScene(built) !== null && made.forScene(built) !== oldCuller, 'a Culler of its own for the new scene, beside it');
        ctx.eq(made.forScene(built).numWork, built.numWork, 'sized for the new scene when it was built');
        await staged.commit();
        ctx.assert(f.scene === built, 'the new scene is shown');
        ctx.assert(made.culler === made.forScene(built), 'its Culler is the one in use after the swap');
        ctx.eq(made.culler.numWork, f.scene.numWork, 'and it matches the scene shown');
        ctx.eq(made.culler.listCap, f.scene.numWork, 'its lists hold every work item');
      } finally { env.done(); }
    },
  },
  {
    name: 'modes: a made Culler is disposed with its scene: the old one after a reload swap, the new one when the reload is discarded or fails, all of them with the frame',
    break: 'culler-leaks-after-swap',
    rule: async (ctx) => {
      const log = [];
      const env = await makeFrame(ctx, { ...SMALL, renderers: { flat: testRenderer('flat', log) } });
      try {
        const f = env.frame;
        const made = f.makeCuller();
        await made.ready;
        await openBytes(f, smallScene());
        const first = f.scene;
        const oldCuller = made.culler;
        const events = [];
        f.on('discard', ({ scene }) => events.push(['discard', scene]));
        f.on('swap', ({ scene, old }) => events.push(['swap', scene, old]));
        // a reload that is swapped in
        const next = await parse(wallScene());
        const staged = await f.stageReload(next.model, next.bin);
        ctx.assert(oldCuller.buf !== null, 'beside the new scene the old scene\'s Culler lives');
        ctx.eq(made.entries.size, 2, 'two Cullers while the reload is staged');
        await staged.commit();
        ctx.eq(made.entries.size, 1, 'one Culler after the swap');
        ctx.assert(oldCuller.buf === null, 'the old scene\'s Culler is disposed');
        ctx.assert(made.forScene(first) === null, 'and gone from the made Culler');
        ctx.assert(made.culler.buf !== null, 'the new one lives');
        ctx.assert(events.length === 1 && events[0][0] === 'swap' && events[0][1] === f.scene && events[0][2] === first, 'one swap event: the new scene, the old one');
        // a reload that is discarded
        const current = made.culler;
        let built = null;
        f.on('load', ({ scene }) => { built = scene; });
        const again = await parse(smallScene());
        const staged2 = await f.stageReload(again.model, again.bin);
        const beside = made.forScene(built);
        ctx.assert(beside && beside !== current && beside.buf !== null, 'a Culler for the staged scene');
        staged2.discard();
        ctx.assert(beside.buf === null, 'discarded with its scene');
        ctx.eq(made.entries.size, 1, 'one Culler again');
        ctx.assert(made.culler === current && current.buf !== null, 'the one in use is untouched');
        ctx.assert(events.some((e) => e[0] === 'discard' && e[1] === built), 'a discard event named the scene');
        // a reload whose file cannot be loaded makes nothing that stays
        let failed = false;
        try { await f.stageReload({ ...again.model, nodes: null }, again.bin); } catch { failed = true; }
        ctx.assert(failed, 'a broken model fails the reload');
        ctx.eq(made.entries.size, 1, 'and leaves one Culler');
        ctx.assert(made.culler === current && current.buf !== null, 'the one in use is untouched');
        // the frame takes them all
        made.dispose();
        ctx.assert(current.buf === null, 'disposing the handle disposes its Cullers');
      } finally { env.done(); }
      // the frame takes the ones still there
      const env2 = await makeFrame(ctx, { ...SMALL, renderers: { flat: testRenderer('flat', []) } });
      const other = env2.frame.makeCuller();
      await other.ready;
      const mine = other.culler;
      ctx.assert(mine.buf !== null, 'a Culler made on the frame');
      env2.done();
      ctx.assert(mine.buf === null, 'disposing the frame disposes the Cullers made on it');
      ctx.assert(env2.frame._made.size === 0, 'and forgets them');
    },
  },
  {
    name: 'modes: a reload staged and then discarded leaves no Culler behind for the scene that was not used',
    break: 'culler-leaks-on-discard',
    rule: async (ctx) => {
      const log = [];
      const env = await makeFrame(ctx, { ...SMALL, renderers: { flat: testRenderer('flat', log) } });
      try {
        const f = env.frame;
        const made = f.makeCuller();
        await made.ready;
        await openBytes(f, smallScene());
        const keep = made.culler;
        let built = null;
        f.on('load', ({ scene }) => { built = scene; });
        const next = await parse(wallScene());
        const staged = await f.stageReload(next.model, next.bin);
        const beside = made.forScene(built);
        ctx.assert(beside !== null, 'a Culler beside the old one while staged');
        staged.discard();
        ctx.assert(beside.buf === null, 'disposed with the scene that was not used');
        ctx.eq(made.entries.size, 1, 'only the Culler of the scene shown is left');
        ctx.assert(made.culler === keep && keep.buf !== null, 'and it still works');
      } finally { env.done(); }
    },
  },
  {
    name: 'modes: every renderer is told when a mode is asked for, when it becomes the one shown and when it stops being shown (events "preparing" and "mode")',
    break: 'mode-event-missing',
    rule: async (ctx) => {
      const log = [];
      const env = await makeFrame(ctx, { ...SMALL, renderers: { flat: testRenderer('flat', log), a: testRenderer('a', log), b: testRenderer('b', log) } });
      try {
        await env.frame.warmModes();
        await openBytes(env.frame, groundFile());
        ctx.eq(heardModes(log, 'flat').join(), 'mode flat<-null', 'the first renderer was told it is shown, once it was made');
        ctx.eq(heardModes(log, 'a').join(), '', 'a renderer that was not asked for heard nothing');
        await show(ctx, env, 'a');
        const first = 'preparing a,mode a<-flat,preparing null';
        ctx.eq(heardModes(log, 'a').join(), first, '"a": asked for, shown, and the switch done');
        ctx.eq(heardModes(log, 'flat').slice(1).join(), first, '"flat" hears that it stops being shown: the new name and the old one');
        ctx.eq(heardModes(log, 'b').join(), first, 'a renderer that is neither hears it too');
        await show(ctx, env, 'b');
        ctx.eq(heardModes(log, 'a').slice(3).join(), 'preparing b,mode b<-a,preparing null', '"a" hears it stops being shown');
        ctx.eq(log.ctx.b.mode(), 'b', 'ctx.mode() names the mode shown');
      } finally { env.done(); }
    },
  },
  {
    name: 'modes: a renderer\'s cull options reach the view\'s Culler in the frame that draws them, and a switch away resets them in the frame of the switch',
    break: 'cull-options-one-frame-late',
    rule: async (ctx) => {
      const log = [];
      const env = await makeFrame(ctx, { ...SMALL, occlusion: false, renderers: { flat: testRenderer('flat', log), routed: testRenderer('routed', log, { cullOptions: () => ({ collapse: true }) }) } });
      try {
        const f = env.frame;
        // what J7b's routing bit will be: an option read when the frame uniform's flags are made (here: every work item to bucket 0)
        const real = f.culler.nextFlags.bind(f.culler);
        const seen = [];
        f.culler.nextFlags = function nextFlags() { seen.push(this.options.collapse === true); return real() | (this.options.collapse ? 1 << 26 : 0); };
        await f.warmModes();
        await openBytes(f, mirroredScene());
        f.camera.setView({ target: [0, 1, 0], distance: 14, azimuth: 0.3, elevation: 0.4 });
        f.renderFrame();
        const flatSet = await f.culler.readBack();
        const setOf = (rb) => JSON.stringify(rb.lists.map((l) => Array.from(l).sort((a, b) => a - b)));
        ctx.assert(flatSet.counts[1] > 0 && flatSet.counts[0] > 0, `the scene has work in two buckets (${flatSet.counts.join()})`);
        ctx.eq(seen[seen.length - 1], false, 'Flat sets no option');
        await show(ctx, env, 'routed'); // the frame that makes the switch is the last one drawn
        ctx.eq(seen[seen.length - 1], true, 'the option was in the Culler when the uniform of the frame that switched was made');
        const routed = await f.culler.readBack();
        ctx.eq(routed.counts.join(), `${flatSet.counts[0] + flatSet.counts[1] + flatSet.counts[2]},0,0`, 'and acted in that frame: every item went to bucket 0');
        await show(ctx, env, 'flat');
        ctx.eq(seen[seen.length - 1], false, 'a switch back leaves no option behind in the frame of the switch');
        const back = await f.culler.readBack();
        ctx.eq(back.counts.join(), flatSet.counts.join(), 'Flat draws the same items per bucket as before');
        ctx.eq(setOf(back), setOf(flatSet), 'exactly the same set');
        ctx.eq(JSON.stringify(f.culler.options), '{}', 'the view\'s Culler has no options of Flat');
      } finally { env.done(); }
    },
  },
  {
    name: 'modes: a made Culler gives every option its maker gave to the Culler of every scene, and setOptions changes the Cullers of all of them',
    break: 'made-culler-drops-options',
    rule: async (ctx) => {
      const log = [];
      const env = await makeFrame(ctx, { ...SMALL, renderers: { flat: testRenderer('flat', log) } });
      try {
        const f = env.frame;
        const made = log.ctx.flat.makeCuller({ role: 'shadow1', collapse: true, bias: 3 });
        await made.ready;
        const c0 = made.culler;
        ctx.eq(c0.options.collapse, true, 'an option of the maker is in the Culler');
        ctx.eq(c0.options.bias, 3, 'all of them');
        ctx.eq(c0.role, 'shadow1', 'the role is the Culler\'s role');
        ctx.eq(c0.timingPrefix, 'shadow1.', 'and names its passes in the timing');
        ctx.eq(c0.occ, null, 'no occlusion unless asked for');
        ctx.eq('role' in c0.options || 'occlusion' in c0.options, false, 'construction options are not options of the Culler');
        await openBytes(f, smallScene());
        const next = await parse(wallScene());
        const staged = await f.stageReload(next.model, next.bin);
        const beside = [...made.entries.values()].find((e) => e.culler !== c0).culler;
        ctx.eq(beside.options.collapse, true, 'the Culler made for a scene built beside has them');
        ctx.eq(beside.options.bias, 3, 'all of them');
        await staged.commit();
        ctx.assert(made.culler === beside, 'it is the one in use after the swap');
        made.setOptions({ collapse: false });
        ctx.eq(made.culler.options.collapse, false, 'setOptions changes the Culler in use');
        ctx.eq(made.culler.options.bias, 3, 'and keeps the others');
        const again = await parse(smallScene());
        const staged2 = await f.stageReload(again.model, again.bin);
        const third = [...made.entries.values()].find((e) => e.culler !== made.culler).culler;
        ctx.eq(third.options.collapse, false, 'a Culler made after that has the changed option');
        staged2.discard();
        ctx.eq(JSON.stringify(f.culler.options), '{}', 'the view\'s Culler has none of them');
      } finally { env.done(); }
    },
  },
  {
    name: 'modes: the texture store is given the renderer events, a way to ask for a frame and the scene shown; it hears a load and a swap at the reload',
    break: 'textures-not-told-of-swap',
    rule: async (ctx) => {
      const log = [];
      const clock = { t: 1000 };
      const env = await makeFrame(ctx, { ...SMALL, extra: { now: () => clock.t, maxFramesInFlight: Infinity }, renderers: { flat: testRenderer('flat', log) } });
      try {
        const f = env.frame;
        const store = f.textureStore;
        ctx.assert(store.ctx && typeof store.ctx.on === 'function' && typeof store.ctx.invalidate === 'function' && typeof store.ctx.scene === 'function', 'the store was given on, invalidate and scene');
        ctx.assert(store.ctx.scene() === f.scene, 'scene() is the scene shown');
        const heard = [];
        for (const ev of ['load', 'swap', 'discard']) store.ctx.on(ev, (payload) => heard.push([ev, payload]));
        await openBytes(f, smallScene());
        const first = f.scene;
        ctx.eq(heard.map((h) => h[0]).join(), 'load,swap', 'a first load: load, then swap');
        ctx.assert(heard[1][1].scene === store.ctx.scene() && store.ctx.scene() === first, 'at the swap, scene() is the scene swapped in');
        heard.length = 0;
        const next = await parse(wallScene());
        const staged = await f.stageReload(next.model, next.bin);
        ctx.eq(heard.map((h) => h[0]).join(), 'load', 'a reload that is staged: its scene was built');
        ctx.assert(heard[0][1].scene !== first && store.ctx.scene() === first, 'the store sees the new scene while it is not shown');
        await staged.commit();
        ctx.eq(heard.map((h) => h[0]).join(), 'load,swap', 'the swap');
        ctx.assert(heard[1][1].scene === f.scene && heard[1][1].old === first && store.ctx.scene() === f.scene, 'the new scene is the one shown and the old one is named');
        heard.length = 0;
        const again = await parse(smallScene());
        const staged2 = await f.stageReload(again.model, again.bin);
        staged2.discard();
        ctx.eq(heard.map((h) => h[0]).join(), 'load,discard', 'a reload that is dropped');
        // a frame on request
        const sched = fakeScheduler();
        f.start(sched);
        drain(sched, clock);
        ctx.assert(sched.pending === null, 'idle');
        const frames = f.frames;
        store.ctx.invalidate();
        ctx.assert(sched.pending !== null, 'invalidate asked for a tick');
        drain(sched, clock);
        ctx.eq(f.frames - frames, 1, 'one frame');
        ctx.assert(sched.pending === null, 'and idle again');
      } finally { env.done(); }
    },
  },
  {
    name: 'modes: a Culler made while a reload is staged has its buffers at the swap, and encodes',
    break: 'made-culler-missing-staged',
    rule: async (ctx) => {
      const log = [];
      const env = await makeFrame(ctx, { ...SMALL, occlusion: false, renderers: { flat: testRenderer('flat', log) } });
      try {
        const f = env.frame;
        await openBytes(f, smallScene());
        const next = await parse(wallScene());
        const staged = await f.stageReload(next.model, next.bin);
        const built = [...f._staged.keys()][0];
        ctx.assert(built && built !== f.scene, 'the new scene is staged');
        const made = f.makeCuller({ role: 'picker' }); // the picker made at a click while a long reload is under way
        await made.ready;
        ctx.assert(made.forScene(built) !== null && made.forScene(built).buf !== null, 'the Culler for the staged scene is made, sized, and waited for');
        ctx.eq(made.forScene(built).numWork, built.numWork, 'for its work');
        let atSwap = null;
        f.on('swap', () => { const c = made.culler; atSwap = { buf: Boolean(c && c.buf), numWork: c ? c.numWork : -1 }; });
        await staged.commit();
        ctx.assert(atSwap !== null && atSwap.buf, 'at the swap the Culler in use has its buffers');
        ctx.eq(atSwap.numWork, f.scene.numWork, 'for the work of the scene shown');
        f.camera.setView(WALL_VIEW);
        made.write(f.camera, f.look, f.size);
        const enc = env.device.createCommandEncoder();
        made.culler.encode(enc, { scene: f.scene, frameGroup: made.frameGroup });
        env.device.queue.submit([enc.finish()]);
        const rb = await made.culler.readBack();
        ctx.assert(rb.inFrustum > 0 && rb.drawn > 0, `it encoded and found work (${rb.inFrustum} in the frustum, ${rb.drawn} drawn)`);
        ctx.eq(f._staged.size, 0, 'nothing is staged after the swap');
      } finally { env.done(); }
    },
  },
  {
    name: 'modes: a renderer whose init ends while a scene is staged is sent the load of that scene, with inPlace; it hears the swap after it',
    break: 'late-renderer-misses-load',
    rule: async (ctx) => {
      const log = [];
      let release = null;
      const gate = new Promise((resolve) => { release = resolve; });
      const env = await makeFrame(ctx, { ...SMALL, renderers: { flat: testRenderer('flat', log), late: testRenderer('late', log, { gate }) } });
      try {
        const f = env.frame;
        await openBytes(f, smallScene());
        const loads = (n) => log.filter((e) => e.name === n && e.what === 'event load');
        ctx.eq(loads('flat')[0].payload.inPlace, true, 'a first load is in place');
        const warm = f.warmModes(); // "late" begins to be made and waits for the gate
        let built = null;
        f.on('load', ({ scene }) => { built = scene; });
        const next = await parse(wallScene());
        const staged = await f.stageReload(next.model, next.bin);
        ctx.eq(loads('flat')[1].payload.inPlace, false, 'a reload built beside the old scene is not in place');
        ctx.eq(loads('late').length, 0, 'the renderer that is not made yet heard nothing');
        release();
        await warm;
        ctx.eq(loads('late').length, 1, 'once its init ended it was sent the load of the staged scene');
        ctx.assert(loads('late')[0].payload.scene === built && loads('late')[0].payload.info === staged.info, 'the scene that was staged, with its info');
        ctx.eq(loads('late')[0].payload.inPlace, false, 'built beside the old one');
        await staged.commit();
        const swaps = log.filter((e) => e.name === 'late' && e.what === 'event swap');
        ctx.eq(swaps.length, 1, 'and the swap');
        ctx.assert(swaps[0].payload.scene === built && log.indexOf(swaps[0]) > log.indexOf(loads('late')[0]), 'of that scene, after the load');
        ctx.eq(loads('late').length, 1, 'the load was not sent twice');
      } finally { release(); env.done(); }
    },
  },
  {
    name: 'modes: a renderer whose init ends during the load of a new file hears the load before the swap, and a third file opened meanwhile still reaches it',
    break: 'inplace-swap-skips-late-load',
    rule: async (ctx) => {
      const log = [];
      let releaseInit = null;
      let releaseHandler = null;
      let releaseHold = null;
      const gate = new Promise((resolve) => { releaseInit = resolve; });
      const handlerGate = new Promise((resolve) => { releaseHandler = resolve; });
      const hold = new Promise((resolve) => { releaseHold = resolve; });
      const env = await makeFrame(ctx, { ...SMALL, renderers: { flat: testRenderer('flat', log), late: testRenderer('late', log, { gate }) } });
      try {
        const f = env.frame;
        await openBytes(f, smallScene());
        const warm = f.warmModes(); // "late" begins to be made and waits for the gate
        // its 'load' handler takes a while (J7a: the texture decode), as the handler of a real renderer does
        log.ctx.late.on('load', async () => { log.push({ name: 'late', what: 'slow load start' }); await handlerGate; log.push({ name: 'late', what: 'slow load done' }); });
        // another handler keeps the announcement of the second file open, so that "late" is made in the middle of it
        f.on('load', async () => { log.push({ name: 'frame', what: 'load held' }); await hold; });
        const second = await parse(wallScene());
        const p2 = f.load(second.model, second.bin);
        for (let i = 0; i < 400 && count(log, 'frame', 'load held') === 0; i++) await wait(5);
        ctx.eq(count(log, 'frame', 'load held'), 1, 'the second file is built and is being announced');
        releaseInit();
        for (let i = 0; i < 400 && count(log, 'late', 'slow load start') === 0; i++) await wait(5);
        ctx.eq(count(log, 'late', 'slow load start'), 1, 'the renderer, made in the middle of it, was sent the load');
        releaseHold();
        await wait(80);
        ctx.eq(count(log, 'late', 'event swap'), 0, 'the swap waits for the load handler of the renderer made meanwhile');
        const third = await parse(smallScene());
        const p3 = f.load(third.model, third.bin); // a third file, while that handler is still running
        await wait(30);
        releaseHandler();
        const all = await within(Promise.all([p2, p3, warm]).then((r) => r), 5000);
        ctx.assert(all !== 'hung', 'both loads and the warm-up ended');
        const loads = log.filter((e) => e.name === 'late' && e.what === 'event load');
        const swaps = log.filter((e) => e.name === 'late' && e.what === 'event swap');
        ctx.eq(loads.length, 2, 'the renderer heard the load of the second file and of the third');
        ctx.eq(loads[0].payload.inPlace, true, 'a new file is built in place');
        ctx.assert(loads[1].payload.info === all[1], 'the second load it heard is the third file\'s');
        ctx.eq(swaps.length, 2, 'and both swaps');
        const done = log.findIndex((e) => e.name === 'late' && e.what === 'slow load done');
        ctx.assert(done >= 0 && done < log.indexOf(swaps[0]), 'its handler for the second file was done before that swap');
        ctx.eq(f.viewModes().find((m) => m.name === 'late').state, 'ready', 'and the mode is usable');
      } finally { releaseInit(); releaseHold(); releaseHandler(); env.done(); }
    },
  },
  {
    name: 'modes: a load handler of a renderer made meanwhile that rejects fails that load only: the swap does not happen, the mode is not failed, and the next file opens',
    break: 'inplace-swap-skips-late-load',
    rule: async (ctx) => {
      const log = [];
      let releaseInit = null;
      let releaseHandler = null;
      let releaseHold = null;
      const gate = new Promise((resolve) => { releaseInit = resolve; });
      const handlerGate = new Promise((resolve) => { releaseHandler = resolve; });
      const hold = new Promise((resolve) => { releaseHold = resolve; });
      const env = await makeFrame(ctx, { ...SMALL, renderers: { flat: testRenderer('flat', log), late: testRenderer('late', log, { gate }) } });
      try {
        const f = env.frame;
        await openBytes(f, smallScene());
        const warm = f.warmModes();
        let first = true;
        log.ctx.late.on('load', async () => {
          log.push({ name: 'late', what: 'slow load start' });
          await handlerGate;
          if (first) { first = false; throw new Error('the late handler failed'); }
        });
        f.on('load', async () => { log.push({ name: 'frame', what: 'load held' }); await hold; });
        const second = await parse(wallScene());
        const outcome = f.load(second.model, second.bin).then(() => null, (e) => e);
        for (let i = 0; i < 400 && count(log, 'frame', 'load held') === 0; i++) await wait(5);
        releaseInit();
        for (let i = 0; i < 400 && count(log, 'late', 'slow load start') === 0; i++) await wait(5);
        releaseHold();
        releaseHandler();
        const err = await within(outcome, 5000);
        ctx.assert(err instanceof Error && /the late handler failed/.test(err.message), 'the load failed with the error of the handler');
        ctx.assert(await within(warm.then(() => 'done'), 5000) === 'done', 'the warm-up of the renderer did not fail');
        ctx.eq(count(log, 'late', 'event swap'), 0, 'the file that failed was not swapped in');
        ctx.eq(f.scene.numWork, 0, 'the picture is empty, as after any load that fails');
        ctx.assert(f.viewModes().find((m) => m.name === 'late').state !== 'failed', 'the mode is not failed');
        await openBytes(f, smallScene());
        ctx.eq(count(log, 'late', 'event swap'), 1, 'the next file opens and the renderer hears its swap');
        ctx.eq(count(log, 'late', 'event load'), 2, 'and its load');
        await show(ctx, env, 'late');
      } finally { releaseInit(); releaseHold(); releaseHandler(); env.done(); }
    },
  },
  {
    name: 'modes: a renderer whose init ends in the same microtask checkpoint as the Culler a staged reload waits for is sent the load of that scene',
    break: 'init-flag-one-microtask-late',
    rule: async (ctx) => {
      const log = [];
      let releaseInit = null;
      let releaseCuller = null;
      const gate = new Promise((resolve) => { releaseInit = resolve; });
      const cullerGate = new Promise((resolve) => { releaseCuller = resolve; });
      // The last thing "late" does in its init is let the Culler go. Both are then seen by the frame in the same checkpoint: the staged
      // reload goes on (its wait for the Culler ends) at the very moment the init ends. (`await Promise.all` of the gate takes two
      // microtasks, the end of the init one, and the frame's old `await this._lateLoad(e)` one more: so the old code announced first.)
      const env = await makeFrame(ctx, { ...SMALL, renderers: { flat: testRenderer('flat', log), late: testRenderer('late', log, { gate, atInitEnd: () => releaseCuller() }) } });
      try {
        const f = env.frame;
        await openBytes(f, smallScene());
        const made = log.ctx.flat.makeCuller({ role: 'picker' });
        await made.ready;
        const real = [];
        const add = made._add.bind(made);
        made._add = (scene, numWork) => { // the Culler made for the staged scene: set up for real, but the frame is told it is ready when the test says
          const entry = add(scene, numWork);
          real.push(entry.ready);
          entry.ready = cullerGate;
          return entry;
        };
        const warm = f.warmModes(); // "late" waits for the gate
        const next = await parse(wallScene());
        const p = f.stageReload(next.model, next.bin);
        for (let i = 0; i < 400 && real.length === 0; i++) await wait(5);
        ctx.eq(real.length, 1, 'the staged scene waits for the Culler made for it');
        await Promise.all(real);
        const loads = () => log.filter((e) => e.name === 'late' && e.what === 'event load');
        ctx.eq(loads().length, 0, 'the renderer that is not made yet has heard nothing');
        releaseInit();
        const staged = await within(p, 5000);
        ctx.assert(staged !== 'hung', 'the reload was staged');
        await within(warm, 5000);
        ctx.eq(loads().length, 1, 'the renderer was sent the load of the staged scene');
        ctx.assert(loads()[0].payload.info === staged.info && loads()[0].payload.scene !== f.scene, 'of the scene that is staged');
        await staged.commit();
        const swaps = log.filter((e) => e.name === 'late' && e.what === 'event swap');
        ctx.eq(swaps.length, 1, 'and then the swap');
        ctx.assert(log.indexOf(loads()[0]) < log.indexOf(swaps[0]) && swaps[0].payload.scene === f.scene, 'after the load, of that scene');
        ctx.eq(loads().length, 1, 'the load was not sent twice');
      } finally { releaseInit(); releaseCuller(); env.done(); }
    },
  },
  {
    name: 'modes: discarding a reload that had to load in place keeps the picture: the scene that is there is adopted, the renderers hear the swap',
    break: 'fallback-discard-blank',
    rule: async (ctx) => {
      const log = [];
      const env = await makeFrame(ctx, { ...SMALL, renderers: { flat: testRenderer('flat', log) } });
      const device = env.device;
      const make = device.createBuffer;
      const VIEW = { target: [0, 0.5, 0], distance: 12, azimuth: 0.5, elevation: 0.4 };
      const picture = async () => {
        env.frame.camera.setView(VIEW);
        for (let i = 0; i < 4; i++) env.frame.renderFrame();
        return readPixels(device, env.target.texture, SMALL.width, SMALL.height);
      };
      try {
        const f = env.frame;
        await openBytes(f, wallScene());
        await f.whenIdle();
        const mem = f.mem;
        const budget = mem.bytes + 65536;
        device.createBuffer = (desc) => { // GPU memory for one scene only: the reload falls back to loading in place
          if (mem.bytes + desc.size > budget) throw new RangeError('out of memory (the budget of this test)');
          return make.call(device, desc);
        };
        const file = await parse(smallScene());
        const staged = await f.stageReload(file.model, file.bin);
        device.createBuffer = make;
        ctx.eq(staged.fellBack, true, 'the new version did not fit beside the old one');
        const swapsBefore = count(log, 'flat', 'event swap');
        staged.discard(); // the file changed again before the swap: this version is not wanted, but it is what is loaded
        ctx.assert(f.scene.numWork > 0, 'the scene that is loaded is the one shown');
        ctx.eq(count(log, 'flat', 'event swap') - swapsBefore, 1, 'the renderers heard a swap');
        const swap = log.filter((e) => e.what === 'event swap').pop();
        ctx.assert(swap.payload.reload === true && swap.payload.scene === f.scene, 'a reload, of the scene shown');
        const after = await picture();
        let shown = 0; // pixels that are not the colour of the corner: the empty target is one colour
        for (let i = 4; i < after.length; i += 4) if (after[i] !== after[0] || after[i + 1] !== after[1] || after[i + 2] !== after[2]) shown++;
        ctx.assert(shown > 50, `the picture shows the scene, not the empty target (${shown} pixels differ from the corner)`);
        await f.load(file.model, file.bin); // the same file opened afresh
        const fresh = await picture();
        ctx.eq(diffPictures(after, fresh, 0).pixels, 0, 'and it is the picture of that file');
      } finally { device.createBuffer = make; env.done(); }
    },
  },
  {
    name: 'modes: a renderer whose init throws after it listened loses its listeners: it hears no reset, load or swap afterwards',
    break: 'failed-renderer-keeps-listeners',
    rule: async (ctx) => {
      const log = [];
      const env = await makeFrame(ctx, { ...SMALL, renderers: { flat: testRenderer('flat', log), bad: testRenderer('bad', log, { failInit: true }) } });
      try {
        const f = env.frame;
        await f.warmModes(); // "bad" listens to everything, then throws
        ctx.eq(f.viewModes().find((m) => m.name === 'bad').state, 'failed', 'the mode is failed');
        ctx.eq(f._listeners.filter((l) => l.owner === 'bad').length, 0, 'it has no listeners left');
        await openBytes(f, smallScene());
        const next = await parse(wallScene());
        await f.reload(next.model, next.bin);
        ctx.eq(await f.setViewMode('bad'), false, 'a switch to it resolves false');
        const heard = log.filter((e) => e.name === 'bad' && e.what.startsWith('event '));
        ctx.eq(heard.map((e) => e.what).join(), '', 'it heard nothing of the loads, the swaps and the switch');
        ctx.assert(count(log, 'flat', 'event swap') === 2, 'while the renderer that works heard both swaps');
      } finally { env.done(); }
    },
  },
  {
    name: 'modes: twenty resizes with Flat shown make the targets of another renderer at most once, when the size has settled, and always before it is shown',
    break: 'resize-remakes-all-targets',
    rule: async (ctx) => {
      const log = [];
      const env = await makeFrame(ctx, { ...SMALL, renderers: { flat: testRenderer('flat', log), lit: testRenderer('lit', log), b: testRenderer('b', log) } });
      const targets = [];
      try {
        const f = env.frame;
        await f.warmModes();
        await openBytes(f, groundFile());
        const sizesOf = (n) => log.filter((e) => e.name === n && e.what === 'resize');
        const litBefore = sizesOf('lit').length;
        const flatBefore = sizesOf('flat').length;
        const bBefore = sizesOf('b').length;
        for (let i = 0; i < 20; i++) {
          const t = createTextureTarget(env.device, 64 + 2 * i, 48 + i);
          targets.push(t);
          f.setTarget(t);
          f.renderFrame();
        }
        ctx.eq(sizesOf('lit').length - litBefore, 0, 'no targets made for a renderer that is not shown, at any step of the drag');
        ctx.eq(sizesOf('flat').length - flatBefore, 20, 'the renderer shown made its own at every step');
        ctx.eq(f.viewModes().find((m) => m.name === 'lit').state === 'ready', false, 'a mode that has no targets for the size is not offered as ready');
        await wait(f.resizeSettleMs + 200);
        const lit = sizesOf('lit').slice(litBefore);
        ctx.eq(lit.length, 1, 'once the size stood still, its targets were made once');
        ctx.eq(`${lit[0].w}x${lit[0].h}`, '102x67', 'for the last size');
        ctx.eq(sizesOf('b').length - bBefore, 1, 'and the same for every other renderer');
        ctx.eq(f.viewModes().find((m) => m.name === 'lit').state, 'ready', 'which is ready again');
        // a switch asked for at once after a resize: the renderer has its targets before it draws
        const t = createTextureTarget(env.device, 90, 60);
        targets.push(t);
        f.setTarget(t);
        f.renderFrame();
        await show(ctx, env, 'b');
        const last = log.map((e, i) => [e, i]).filter(([e]) => e.name === 'b' && e.what === 'resize').pop();
        const firstDraw = log.findIndex((e) => e.name === 'b' && e.what === 'render');
        ctx.assert(last[1] < firstDraw && last[0].w === 90 && last[0].h === 60, 'the renderer was given the size before its first frame');
      } finally {
        await env.frame.whenIdle();
        env.done();
        for (const t of targets) t.destroy();
      }
    },
  },
  {
    name: 'modes: a lost device ends the switch that waits (resolved false, not preparing), and a later switch resolves false at once',
    break: 'switch-hangs-on-loss',
    rule: async (ctx) => {
      const log = [];
      let release = null;
      const gate = new Promise((resolve) => { release = resolve; });
      const env = await makeFrame(ctx, { ...SMALL, renderers: { flat: testRenderer('flat', log), slow: testRenderer('slow', log, { gate }), a: testRenderer('a', log) } });
      try {
        const f = env.frame;
        await openBytes(f, groundFile());
        const p = f.setViewMode('slow');
        ctx.eq(f.preparing, 'slow', 'preparing');
        f._onDeviceLost();
        ctx.eq(await within(p), false, 'the switch that waited is resolved false');
        ctx.eq(f.preparing, null, 'and the page is no longer told "preparing"');
        ctx.assert(f.viewModes().find((m) => m.name === 'slow').state !== 'preparing', 'the mode list agrees');
        ctx.eq(await within(f.setViewMode('a')), false, 'a switch asked for after the loss resolves false');
        ctx.eq(f.preparing, null, 'without preparing anything');
        ctx.eq(f.viewMode, 'flat', 'the mode shown is as it was');
      } finally { release(); env.done(); }
    },
  },
  {
    name: 'modes: settled() waits for the mode asked for, draws while the picture is not complete and waits for the textures; progress() says where it is',
    break: 'settled-ignores-progress',
    rule: async (ctx) => {
      const log = [];
      const env = await makeFrame(ctx, { ...SMALL, renderers: { flat: testRenderer('flat', log), slowly: testRenderer('slowly', log, { left: 3 }) } });
      try {
        const f = env.frame;
        await openBytes(f, groundFile());
        ctx.eq(f.progress(), 1, 'a raster renderer is complete');
        ctx.assert(await showMode(f, 'slowly'), 'settled() made the switch with no loop running, and it resolved');
        ctx.eq(f.progress(), 1, 'the picture is complete once settled() has resolved');
        ctx.eq(framesOf(log, 'slowly'), 3, 'the frames it drew: the switch, then one for each step the renderer still wanted');
        const frames = f.frames;
        await f.settled();
        ctx.eq(f.frames, frames, 'settled() with nothing to do draws nothing');
        // textures that are still arriving
        let arrived = null;
        f.textureStore.whenLoaded = () => new Promise((resolve) => { arrived = resolve; });
        let done = false;
        const s = f.settled().then(() => { done = true; });
        await wait(30);
        ctx.eq(done, false, 'settled() waits for the textures');
        arrived();
        await within(s);
        ctx.eq(done, true, 'and goes on when they are there');
      } finally { env.done(); }
    },
  },
  {
    name: 'modes: the swap event carries the info of the scene and says whether it is a new version of the open file (reload) or a new file, also when the reload had to load in place',
    break: 'swap-hides-reload',
    rule: async (ctx) => {
      const env = await makeFrame(ctx, { ...SMALL, renderers: { flat: testRenderer('flat', []) } });
      const device = env.device;
      const make = device.createBuffer;
      try {
        const f = env.frame;
        const swaps = [];
        const loads = [];
        f.on('swap', (p) => swaps.push(p));
        f.on('load', (p) => loads.push(p));
        const first = await openBytes(f, smallScene());
        ctx.eq(swaps.length, 1, 'a first load swaps once');
        ctx.eq(swaps[0].reload, false, 'a file opened is not a reload');
        ctx.assert(swaps[0].info === first.info && swaps[0].scene === f.scene, 'with its info and its scene');
        const scene1 = f.scene;
        const next = await parse(wallScene());
        const staged = await f.stageReload(next.model, next.bin);
        await staged.commit();
        ctx.eq(swaps[1].reload, true, 'a new version of the open file is a reload');
        ctx.assert(swaps[1].info === staged.info && swaps[1].scene === f.scene && swaps[1].old === scene1, 'with the info of the new scene');
        ctx.eq(loads[1].inPlace, false, 'built beside');
        // GPU memory for one scene only: the reload loads in place, `old` is the scene itself
        await f.whenIdle();
        const mem = f.mem;
        const budget = mem.bytes + 65536;
        device.createBuffer = (desc) => {
          if (mem.bytes + desc.size > budget) throw new RangeError('out of memory (the budget of this test)');
          return make.call(device, desc);
        };
        const third = await parse(smallScene());
        const inPlace = await f.stageReload(third.model, third.bin);
        ctx.eq(inPlace.fellBack, true, 'the new version did not fit beside the old one');
        await inPlace.commit();
        device.createBuffer = make;
        const n = swaps.length - 1;
        ctx.eq(swaps[n].reload, true, 'a reload that fell back to loading in place is still a reload');
        ctx.assert(swaps[n].scene === swaps[n].old, 'although the scene is its own old one');
        ctx.eq(loads[loads.length - 1].inPlace, true, 'and its load says it is in place');
        const file = await parse(wallScene());
        await f.load(file.model, file.bin);
        ctx.eq(swaps[swaps.length - 1].reload, false, 'another file opened on top is a new file');
      } finally { device.createBuffer = make; env.done(); }
    },
  },
  {
    name: 'modes: a renderer that says it is not ready after the switch was asked for keeps the old mode drawing, the loop polls it without drawing, and the switch is made at the first yes',
    break: 'mode-switch-before-ready',
    rule: async (ctx) => {
      const log = [];
      const clock = { t: 1000 };
      const N = 6;
      const env = await makeFrame(ctx, { ...SMALL, extra: { now: () => clock.t, maxFramesInFlight: Infinity }, renderers: { flat: testRenderer('flat', log), late: testRenderer('late', log, { readyAfter: N }) } });
      try {
        const f = env.frame;
        await f.warmModes();
        await openBytes(f, groundFile());
        const sched = fakeScheduler();
        f.start(sched);
        drain(sched, clock);
        ctx.assert(sched.pending === null, 'idle before the switch');
        const frames = f.frames;
        const flat = framesOf(log, 'flat');
        const pollsBefore = log.polls ? log.polls.late || 0 : 0;
        const p = f.setViewMode('late');
        for (let i = 0; i < 400 && !sched.pending; i++) await wait(5);
        ctx.assert(sched.pending !== null, 'the loop was asked to poll the renderer');
        let ticks = 0;
        tickOnce(sched, clock); ticks++;
        ctx.eq(f.frames - frames, 0, 'a poll draws nothing');
        ctx.assert(sched.pending !== null, 'and the loop polls again');
        ctx.eq(f.viewMode, 'flat', 'the old mode is still the one shown');
        f.camera.setView({ target: [0, 0, 0], distance: 30, azimuth: 0.7, elevation: 0.5 }); // the camera moves while the new mode is not ready
        tickOnce(sched, clock); ticks++;
        ctx.eq(framesOf(log, 'flat') - flat, 1, 'the old mode keeps drawing: one frame for the move');
        ctx.eq(f.viewMode, 'flat', 'and is still the one shown');
        ctx.eq(framesOf(log, 'late'), 0, 'the renderer that is not ready drew nothing');
        for (let i = 0; i < 40 && sched.pending; i++) { tickOnce(sched, clock); ticks++; }
        ctx.eq(f.viewMode, 'late', 'the new mode is shown after the first yes');
        ctx.eq(framesOf(log, 'late'), 1, 'it drew one frame');
        ctx.assert(sched.pending === null, 'and the loop is idle');
        ctx.assert(log.polls.late - pollsBefore > N, `the renderer was asked until it said yes (${log.polls.late - pollsBefore} polls)`);
        ctx.assert(ticks <= N + 3, `without more than one poll per tick (${ticks} ticks for ${N} no's)`);
        ctx.eq(await p, true, 'resolved');
      } finally { env.done(); }
    },
  },
  {
    name: 'modes: a second switch asked for before the first is shown replaces it: the first resolves false, only the second is ever drawn, "preparing" goes from one name to the other',
    break: 'mode-replaced-switch-hangs',
    rule: async (ctx) => {
      const log = [];
      const env = await makeFrame(ctx, { ...SMALL, renderers: { flat: testRenderer('flat', log), a: testRenderer('a', log), b: testRenderer('b', log) } });
      try {
        const f = env.frame;
        await f.warmModes();
        await openBytes(f, groundFile());
        const names = [];
        f.on('preparing', ({ name }) => names.push(name));
        const pa = f.setViewMode('a');
        const pb = f.setViewMode('b');
        ctx.eq(await within(pa), false, 'the first call resolved false when it was replaced');
        for (let i = 0; i < 600 && f.viewMode !== 'b'; i++) { await wait(5); f.renderFrame(); }
        ctx.eq(f.viewMode, 'b', 'the second mode is shown');
        ctx.eq(await within(pb), true, 'and its call resolved true');
        ctx.eq(framesOf(log, 'a'), 0, 'the mode that was replaced never drew');
        ctx.eq(names.join(), 'a,b,', 'preparing: a, then b, then nothing');
        // back to the mode shown while one is asked for: the switch ends
        const pa2 = f.setViewMode('a');
        const back = f.setViewMode('b');
        ctx.eq(await within(pa2), false, 'the switch to a was replaced by the mode shown');
        ctx.eq(await within(back), true, 'and the call for the mode shown resolves true');
        ctx.eq(f.preparing, null, 'nothing is prepared');
      } finally { env.done(); }
    },
  },
  {
    name: 'modes: a switch asked for while a reload is staged is made at once with the old scene; the swap then reaches both renderers and the new scene is drawn by the new mode and by the old one alike',
    break: 'mode-inactive-renderer-not-told',
    rule: async (ctx) => {
      const log = [];
      const env = await makeFrame(ctx, { ...SMALL, renderers: { flat: testRenderer('flat', log), a: testRenderer('a', log) } });
      try {
        const f = env.frame;
        await f.warmModes();
        await openBytes(f, smallScene());
        const first = f.scene;
        const next = await parse(wallScene());
        const staged = await f.stageReload(next.model, next.bin);
        await show(ctx, env, 'a');
        ctx.assert(f.scene === first, 'the old scene is still the one shown');
        await staged.commit();
        ctx.assert(f.scene !== first && f.viewMode === 'a', 'the new scene is shown, in the mode asked for meanwhile');
        for (const n of ['flat', 'a']) {
          ctx.eq(count(log, n, 'event swap'), 2, `"${n}" heard both swaps`);
          ctx.eq(count(log, n, 'sceneChanged'), 2, `"${n}" was told twice that the scene changed`);
        }
        f.camera.setView(WALL_VIEW);
        for (let i = 0; i < 4; i++) f.renderFrame();
        const inA = await readPixels(env.device, env.target.texture, SMALL.width, SMALL.height);
        await show(ctx, env, 'flat');
        for (let i = 0; i < 4; i++) f.renderFrame();
        const inFlat = await readPixels(env.device, env.target.texture, SMALL.width, SMALL.height);
        ctx.eq(diffPictures(inA, inFlat, 0).pixels, 0, 'both modes draw the new scene the same');
      } finally { env.done(); }
    },
  },
  {
    name: 'modes: asking again for the mode whose first frame is still on its way resolves true, and so does the first call',
    break: 'mode-recall-cancels-first',
    rule: async (ctx) => {
      const log = [];
      const env = await makeFrame(ctx, { ...SMALL, renderers: { flat: testRenderer('flat', log), a: testRenderer('a', log) } });
      let gpu = null;
      try {
        const f = env.frame;
        await f.warmModes();
        await openBytes(f, groundFile());
        await f.whenIdle();
        gpu = holdGpu(env.device); // the GPU is behind: the first frame of "a" is not done until the test says so
        const p1 = f.setViewMode('a');
        for (let i = 0; i < 600 && f.viewMode !== 'a'; i++) { await wait(5); f.renderFrame(); }
        ctx.eq(f.viewMode, 'a', 'the mode is shown');
        ctx.eq(f.preparing, 'a', 'and its first frame is not done');
        const p2 = f.setViewMode('a');
        ctx.eq(f.viewMode, 'a', 'asking again changes nothing');
        await gpu.finishAll();
        ctx.eq(await within(p1), true, 'the first call resolved true');
        ctx.eq(await within(p2), true, 'and the second');
        ctx.eq(f.preparing, null, 'nothing is being prepared');
      } finally {
        if (gpu) { gpu.restore(); await gpu.finishAll(); }
        env.done();
      }
    },
  },
  {
    name: 'modes: the passes of a made Culler are timed under its role (shadow0.cull), never under the names of the view\'s passes',
    break: 'timing-names-collide',
    rule: async (ctx) => {
      const log = [];
      const names = [];
      const stub = { begin() {}, writes(name) { names.push(name); return undefined; }, resolve() {}, collect() {}, latest: {} };
      const env = await makeFrame(ctx, { ...SMALL, occlusion: true, extra: { timing: stub }, renderers: { flat: testRenderer('flat', log) } });
      try {
        const f = env.frame;
        await openBytes(f, wallScene());
        f.camera.setView(WALL_VIEW);
        f.renderFrame();
        f.renderFrame();
        const view = new Set(names);
        for (const n of ['cull', 'draw', 'pyramid0', 'cull2', 'draw2']) ctx.assert(view.has(n), `the view times "${n}"`);
        names.length = 0;
        const made = log.ctx.flat.makeCuller({ role: 'shadow0', occlusion: true });
        await made.ready;
        made.culler.resize(SMALL.width, SMALL.height, f.msaa, f.textures.depth);
        made.write(f.camera, f.look, f.size);
        const timing = log.ctx.flat.timing; // what a renderer hands the Culler it made
        const c = { scene: f.scene, frameGroup: made.frameGroup, timing };
        const enc = env.device.createCommandEncoder();
        made.culler.encodeFirst(enc, c);
        made.culler.buildPyramid(enc, timing);
        made.culler.encodeSecond(enc, c);
        env.device.queue.submit([enc.finish()]);
        await f.whenIdle();
        ctx.assert(names.length >= 4, `the Culler timed its passes (${names.join()})`);
        for (const n of names) ctx.assert(n.startsWith('shadow0.'), `"${n}" carries the role`);
        for (const n of names) ctx.assert(!view.has(n), `"${n}" is not a name the view uses`);
        ctx.assert(names.includes('shadow0.cull') && names.includes('shadow0.cull2') && names.includes('shadow0.pyramid0'), 'the cull, the pyramid and the second cull');
      } finally { env.done(); }
    },
  },
  {
    name: 'modes: a renderer\'s list of shader files that has a name of the core, or of another renderer, is refused; the same file listed twice is not',
    break: 'shader-name-shadowed',
    rule: async (ctx) => {
      const other = new URL('../src/core/wgsl/look.wgsl', import.meta.url).href;
      const e1 = await ctx.throws(() => loadShaders([FLAT_WGSL, { look: FLAT_WGSL.flat }]), 'a list that has the core\'s name "look" is refused');
      ctx.assert(/look/.test(e1.message) && /core/.test(e1.message), `the error names the shader and its owner: ${e1.message}`);
      const e2 = await ctx.throws(() => loadShaders([FLAT_WGSL, { flat: other }]), 'a second renderer with the name "flat" and another file is refused');
      ctx.assert(/flat/.test(e2.message), `the error names it: ${e2.message}`);
      const same = await loadShaders([FLAT_WGSL, FLAT_WGSL]);
      ctx.assert(typeof same.flat === 'string' && same.flat.length > 0, 'the same file listed twice is not an error');
      const bare = await loadShaders();
      ctx.assert(typeof bare.flat === 'string' && typeof bare.look === 'string' && bare.look !== bare.flat, 'a bare call still loads Flat and the whole core list');
    },
  },
];
