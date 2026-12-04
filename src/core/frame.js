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

// The frame: owns the scene, the camera, the cull, the render targets and the registered
// renderers, and draws a picture on request.
//
//   const frame = await createFrame({ device, shaders, format, renderers: { flat: createFlatRenderer, ... } });
//   frame.setTarget({ width, height, view: () => textureView });   // where the picture goes
//   await frame.load(model, bin);          // a loaded GLB (src/core/gltf.js loadGlb with readBin)
//   frame.renderFrame();                   // one picture, now
//   frame.start(scheduler);                // render on demand: `invalidate()` draws once more;
//                                          // while the camera moves it keeps drawing
//   frame.setViewMode('wire');             // another renderer; see below
//
// View modes. Every registered renderer draws through the view's one Culler, and exactly one is shown. The first in
// `renderers` is made and initialised with the frame; the others are made in the background after the first picture
// (`warmModes`: pipelines of each in turn, then each one's targets, never at a switch). `setViewMode(name)` returns a
// promise: the old mode keeps drawing until the new one is ready, `frame.preparing` is the name from the call until the
// new mode's first frame is done on the GPU, then the promise resolves true (false when another call replaced it, or the
// mode could not be made). A renderer is `{ name, init(ctx), ready(), resize(w, h), setToggles(t), keepDepth(),
// prepare(f), render(f), finish(f), progress(), dispose() }`, plus `cullOptions()` when it wants options on the view's Culler
// (applied before the frame uniform is packed, every frame, so a switch away resets them). It is told of every load and
// swap, and of every change of mode, whether or not it is shown (`ctx.on`). The context it gets in `init` is the one in
// `_contextFor`. `sceneChanged({ structure })` is DEPRECATED: it is kept for tests/reload.test.js, is not called on 'reset' or
// 'discard', and says less than `ctx.on('swap')`; a new renderer listens to the events.
// A resize makes the targets of the renderer shown at once and those of the others once the size has stood still for
// `resizeSettleMs` (200), and always before a mode is shown. `frame.progress()` is how complete the picture is, `await
// frame.settled()` resolves when the picture of a still is final (mode switched, progress 1, textures arrived, GPU done).
//
// This module touches no browser service. The scheduler is given by the page:
// { request(fn) -> id, cancel(id) }, for example requestAnimationFrame and cancelAnimationFrame.

import { Scene } from './scene.js';
import { Culler } from './cull.js';
import { warmupModel } from './warm.js';
import { Probe } from './probe.js';
import { FlyCam } from './flycam.js';
import { Camera, DEFAULT_LOOK, FRAME_UNIFORM_BYTES, backgroundColour, depthConvention, packFrame } from './camera.js';
import { createTextureStore } from './textures.js';
import { isBroken } from './testhooks.js';
import { FRAME_STALL_MS, MAX_FRAME_STALL_MS, MAX_FRAMES_IN_FLIGHT } from './limits.js';

/** The passes the timestamp ring times, in this order (`new TimestampRing(device, TIMED_PASSES)`); passes named later are timed too. */
export const TIMED_PASSES = ['cull', 'draw', 'pyramid0', 'pyramid', 'cull2', 'draw2'];

/** The events a renderer can listen to through `ctx.on`. The payload of each is named in `Frame._contextFor`. */
export const RENDERER_EVENTS = ['load', 'swap', 'discard', 'reset', 'resize', 'look', 'sun', 'visibility', 'selection', 'mode', 'preparing'];

/** The methods of the renderer interface a renderer may leave out; the frame gives it these. */
const NO_OPS = {
  ready: () => true,
  resize() {},
  setToggles() {},
  keepDepth: () => false,
  prepare() {},
  finish() {},
  progress: () => 1,
  dispose() {},
};

/** The toggles of the view modes (design note 1.2): what a renderer is told until the page says otherwise. */
export const DEFAULT_TOGGLES = Object.freeze({ shadows: true, ao: true, sky: true, wire: false });

/**
 * A Culler of its own, with its own frame uniform, for each scene (`ctx.makeCuller`, `frame.makeCuller`): shadow
 * cascades and the picker need one that is not the view's (the view's holds that view's occlusion history). It follows
 * the reload swap: the Culler of a new scene is made when the scene is built ('load'), beside the one of the scene still
 * shown, promoted when the new scene is swapped in, and the old one is disposed with the old scene (or the new one with
 * the new scene, when the reload is discarded or fails). A Culler made here has no occlusion unless asked for (`{ occlusion: true }`,
 * and then its pyramid is the caller's to size). `culler` is the one of the scene shown now; it is usable once `ready` resolves.
 * `makeCuller({ role, occlusion, ...options })`: `role` ('shadow0', 'picker') names its passes in the timing (`shadow0.cull`: the view's
 * times are never overwritten, whichever timing the caller hands its encode calls); every other key is an option of the
 * Culler (`Culler.options`), kept for the Culler of every scene and changed later with `setOptions`.
 */
class MadeCuller {
  constructor(frame, opts) {
    this.frame = frame;
    this.opts = opts || {};
    this.role = this.opts.role || 'made'; // names its passes in the timing (`shadow0.cull`), see `Culler.timingPrefix`
    this.entries = new Map(); // scene -> { culler, numWork, ready, inited, disposed }
    this.current = frame.scene;
    this.disposed = false;
    const dev = frame.device;
    this.frameBuffer = dev.createBuffer({ label: 'made culler frame uniform', size: FRAME_UNIFORM_BYTES, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.frameGroup = dev.createBindGroup({ layout: frame.frameLayout, entries: [{ binding: 0, resource: { buffer: this.frameBuffer } }] });
    this._uniform = new ArrayBuffer(FRAME_UNIFORM_BYTES);
    this._add(frame.scene, frame.scene.numWork);
    // a scene built beside the one shown and not swapped in yet (a reload is staged) needs its Culler too, or the swap finds none ready
    if (!isBroken('made-culler-missing-staged')) for (const scene of frame._staged.keys()) if (!this.entries.has(scene)) this._add(scene, scene.numWork); // planted break: only the scene shown
  }

  /** The options of the Culler that are not its construction (`role`, `occlusion`): the maker's own, given to every Culler made for a scene. */
  _cullerOptions() {
    if (isBroken('made-culler-drops-options')) return {}; // planted break: only `occlusion` and `role` reach the Culler
    const { occlusion, role, timingPrefix, ...rest } = this.opts;
    return rest;
  }

  /** Change options of every Culler of this handle, and of the ones made for scenes built later (`{ routing: true }`); a key not in `patch` stays. */
  setOptions(patch) {
    this.opts = { ...this.opts, ...patch };
    for (const e of this.entries.values()) e.culler.setOptions(this._cullerOptions());
  }

  /** The Culler of the scene shown now. */
  get culler() { const e = this.entries.get(this.current); return e ? e.culler : null; }

  /** The Culler made for `scene` (the new scene's, between its 'load' and its 'swap'), or null. */
  forScene(scene) { const e = this.entries.get(scene); return e ? e.culler : null; }

  /** Resolves when every Culler made so far has compiled and its buffers exist. */
  get ready() { return Promise.all([...this.entries.values()].map((e) => e.ready)).then(() => this); }

  _add(scene, numWork) {
    const f = this.frame;
    // every option the maker gave goes to the Culler of every scene (made again here for each), not only `occlusion` and `role`
    const culler = new Culler(f.device, f.shaders, { ...this._cullerOptions(), occlusion: !!this.opts.occlusion, role: this.role, timingPrefix: `${this.role}.` });
    const entry = { scene, culler, numWork, inited: false, disposed: false, ready: null };
    entry.ready = culler.init(scene, f.frameLayout).then(() => {
      if (entry.disposed) { culler.dispose(); return; }
      culler.configure(entry.numWork);
      entry.inited = true;
    });
    entry.ready.catch((e) => f._notice(`A culling pass could not be set up (${(e && e.message) || e}).`));
    this.entries.set(scene, entry);
    return entry;
  }

  /** The work of `scene` changed (a load into it, or it was emptied): size the buffers of its Culler. */
  configure(scene, numWork) {
    const e = this.entries.get(scene);
    if (!e) return;
    e.numWork = numWork;
    if (e.inited) e.culler.configure(numWork);
  }

  /** `scene` is the one shown now. */
  promote(scene) {
    if (!this.entries.has(scene)) this._add(scene, scene.numWork);
    this.current = scene;
  }

  /** `scene` is gone (swapped out, or a reload that was not used): its Culler goes with it. */
  drop(scene) {
    const e = this.entries.get(scene);
    if (!e || scene === this.current) return;
    this.entries.delete(scene);
    e.disposed = true;
    if (e.inited) e.culler.dispose();
  }

  /** Write the frame uniform of the current Culler for `camera` (anything `packFrame` accepts), `look` and `size`. */
  write(camera, look, size) {
    packFrame(camera, look, size, this.culler.uniformInfo(), this._uniform);
    this.frame.device.queue.writeBuffer(this.frameBuffer, 0, this._uniform);
  }

  dispose() {
    if (this.disposed) return;
    this.disposed = true;
    this.frame._made.delete(this);
    for (const e of this.entries.values()) { e.disposed = true; if (e.inited) e.culler.dispose(); }
    this.entries.clear();
    this.frameBuffer.destroy();
  }
}

/**
 * @param {object} opts
 * @param {GPUDevice} opts.device
 * @param {{ [name: string]: string }} opts.shaders WGSL texts: every core file and the files of the registered renderers (src/platform/shaders.js `loadShaders`)
 * @param {string} opts.format colour format of the target
 * @param {{ [name: string]: () => object }} opts.renderers renderer factories; the first is shown first
 * @param {boolean} [opts.warmModes] make the other renderers in the background after the first picture; true by default
 * @param {number} [opts.msaa] 4 by default
 * @param {boolean} [opts.occlusion] two-phase culling against a depth pyramid; true by default
 * @param {object} [opts.timing] timestamp ring (src/platform/gpu.js), or null; it takes pass names as they come
 * @param {object} [opts.probeTiming] timestamp ring over ['cull', 'draw'] for the ground probe, or null
 * @param {number} [opts.maxFramesInFlight] frames the loop lets queue on the GPU before a tick is skipped (limits.js by default; tests of other things pass Infinity)
 * @param {() => number} [opts.now] clock in milliseconds (performance.now by default)
 * @param {(text: string) => void} [opts.onNotice] told something the user should see (the ground probe could not be made)
 * @param {object} [opts.mem] byte accounting from src/platform/gpu.js (for stats only)
 * @param {object} [opts.sceneOptions] passed to the Scene (pageBytes, maxPages)
 */
export async function createFrame(opts) {
  const frame = new Frame(opts);
  await frame.init();
  return frame;
}

/** A render target that is a texture the caller can read back (tests, stills). */
export function createTextureTarget(device, width, height, format = 'rgba8unorm') {
  const texture = device.createTexture({
    label: 'texture target',
    size: [width, height],
    format,
    usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC | GPUTextureUsage.TEXTURE_BINDING,
  });
  return { width, height, format, texture, view: () => texture.createView(), destroy: () => texture.destroy() };
}

/** The error a failed load throws: the JavaScript error, with the GPU's text when there was one. */
function loadError(failure, gpuError) {
  if (!gpuError) return failure;
  const text = (failure && failure.message) || '';
  return new Error(failure ? `${text} (GPU error: ${gpuError})` : `The GPU reported an error while the file was loaded: ${gpuError}`);
}

/** Did this error come from a lack of memory (the browser words it in a few ways)? */
function isOutOfMemory(e) {
  return Boolean(e) && /out.of.memory|OutOfMemory|failed to allocate/i.test(`${e.name || ''} ${e.message || ''}`);
}

export class Frame {
  constructor(opts) {
    this.device = opts.device;
    this.shaders = opts.shaders;
    this.format = opts.format;
    this.msaa = opts.msaa || 4;
    this.occlusion = opts.occlusion !== false;
    this.timing = opts.timing || null;
    this.probeTiming = opts.probeTiming || null;
    this.now = opts.now || (() => performance.now());
    this.maxInFlight = opts.maxFramesInFlight ?? MAX_FRAMES_IN_FLIGHT;
    this._inFlight = 0; // frames submitted and not yet done on the GPU
    this._epoch = 0; // bumped when the loop forgets the frames in flight; their late answers then count for nothing
    this._stalledSince = null; // the clock when the loop first found the GPU at the cap, until a tick gets past it
    this._lastDoneMs = null; // the clock when a frame (a forgotten one included) last finished
    this._stallMs = FRAME_STALL_MS; // how long the loop waits at the cap before it forgets the frames; doubles when a forgotten one answers late
    this.deviceLost = false; // the GPU device is gone: the loop draws nothing more (the page tells the user)
    this._watchLoss(opts.device && opts.device.lost);
    this.onNotice = opts.onNotice || null;
    this.disposed = false;
    this.mem = opts.mem || null;
    this.factories = opts.renderers;
    this.autoWarm = opts.warmModes !== false;
    this._entries = new Map(); // renderer name -> { name, factory, renderer, ctx, initPromise, initEnded, inited, sized, failed }
    this._listeners = []; // { ev, fn, owner }: owner is a renderer's name for `ctx.on`, null for `frame.on`
    this._passes = []; // core passes after the renderer (`addPass`)
    this._made = new Set(); // the Cullers made through `makeCuller`
    this._staged = new Map(); // scene -> { payload, told, emitted, failure }: scenes built and not yet swapped in or dropped, with the 'load' they were announced by
    this._lateLoads = new Set(); // promises of the 'load' a renderer that was made while a scene was staged is given
    this.resizeSettleMs = opts.resizeSettleMs ?? 200; // how long the size must stay as it is before the renderers that are not shown make targets for it
    this._staleTimer = null;
    this._pending = null; // the mode asked for and not yet shown: { name, promise, done }
    this._preparing = null; // the name of the mode asked for from the call until its first frame is done
    this._modeFirst = null; // the switch whose first frame is being drawn
    this._warm = null; // the promise of `warmModes`
    this._warmStarted = false; // `warmModes` was started by the first picture of a file
    this._targetSize = ''; // the size the targets were last made for
    this._warming = false; // `warm()` is running: its picture is not the first one
    this._depthSampled = false; // the depth was made with TEXTURE_BINDING although occlusion is off (a pass after the renderer reads it)
    this.revisions = { scene: 0, look: 0, sun: 0, visibility: 0, selection: 0 }; // each counts the changes of one thing
    this.toggles = { ...DEFAULT_TOGGLES };
    this.textureStore = null;
    this.look = { ...DEFAULT_LOOK };
    this.camera = new Camera();
    this.flycam = new FlyCam(this.camera);
    this.intents = null; // the page's input: { read(): intents, active(): boolean }
    this.probe = null; // the ground probe, made when walking or driving first needs it
    this._probeInit = null;
    this._dirty = false; // something other than the camera changed: draw on the next tick
    this._lastTickMs = null; // the clock at the last tick of a run of ticks; null when the loop was idle
    this.depth = depthConvention();
    this.target = null;
    this.scene = null;
    this.culler = null;
    this.renderer = null;
    this.rendererName = Object.keys(opts.renderers)[0];
    this.sceneOptions = opts.sceneOptions || {};
    this.size = { width: 0, height: 0 };
    this.textures = { msaa: null, depth: null, key: '' };
    this.frames = 0;
    this.cpuMs = 0;
    this.cpuAvgMs = 0;
    this.encodeMs = 0;
    this.scheduler = null;
    this.tickId = null;
    this.lastRendered = -1;
    this.onFrame = null; // optional callback(stats) after each frame
    this.loadPhases = null;
    this.loading = false; // a load is running: the scheduler draws nothing meanwhile
    this._loadChain = Promise.resolve(); // loads run one after the other
    this._sceneEpoch = 0; // counts the scenes swapped in by a reload
    this._frameWaiters = []; // callbacks for the next frame that is drawn
  }

  /** Learn when the device is lost (its `lost` promise settles); a stand-in without one is never lost. */
  _watchLoss(lost) {
    if (lost && typeof lost.then === 'function') lost.then(() => this._onDeviceLost(), () => this._onDeviceLost());
  }

  /**
   * The device is gone: the loop draws nothing more, so whoever waits for the next drawn frame is let go (a swap must not wait
   * for a tick that never comes), and a switch that waits for its renderer ends (`setViewMode` resolved false: no tick will
   * poll the renderer, and "preparing" must not stay on screen).
   */
  _onDeviceLost() {
    this.deviceLost = true;
    if (!isBroken('commit-waits-after-loss')) this._releaseWaiters(); // planted break: the waiters stay
    if (!isBroken('switch-hangs-on-loss')) this._cancelPending(false); // planted break: the switch stays asked for
  }

  /** Let every callback that waits for the next drawn frame go on. */
  _releaseWaiters() {
    if (this._frameWaiters.length) for (const fn of this._frameWaiters.splice(0)) fn();
  }

  async init() {
    const dev = this.device;
    this.frameLayout = dev.createBindGroupLayout({
      label: 'frame',
      entries: [{ binding: 0, visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT | GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } }],
    });
    this.frameBuffer = dev.createBuffer({ label: 'frame uniform', size: FRAME_UNIFORM_BYTES, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.frameGroup = dev.createBindGroup({ layout: this.frameLayout, entries: [{ binding: 0, resource: { buffer: this.frameBuffer } }] });
    this.scene = new Scene(dev, { ...this.sceneOptions, shaders: this.shaders });
    this.culler = new Culler(dev, this.shaders, { occlusion: this.occlusion });
    // what the store needs to follow the reload swap: the renderer events (a new scene built, swapped in, dropped), a frame
    // when a texture batch is done, and the scene shown now
    this.textureStore = createTextureStore({
      device: dev,
      on: (ev, fn) => (ev === 'swap' && isBroken('textures-not-told-of-swap') ? () => {} : this._subscribe(ev, fn, null, RENDERER_EVENTS)), // planted break: the store never hears of a swap
      invalidate: () => this.invalidate(),
      scene: () => this.scene,
    });
    for (const [name, factory] of Object.entries(this.factories)) this._entries.set(name, { name, factory, renderer: null, ctx: null, initPromise: null, initEnded: false, inited: false, sized: null, failed: null });
    const first = this._entries.get(this.rendererName);
    await Promise.all([
      this.scene.init(),
      this.culler.init(this.scene, this.frameLayout),
      this._initEntry(first),
    ]);
    this.renderer = first.renderer;
    this._sizeEntry(first);
    this.culler.configure(0);
    this._uniform = new ArrayBuffer(FRAME_UNIFORM_BYTES);
    this._emit('mode', { name: this.rendererName, old: null }); // the first renderer is shown from the start: it hears so once it is made
  }

  // ----------------------------------------------------------- view modes

  /**
   * What a renderer is given in `init`. The members are the ones of the design note (8.2); `sceneLayout` (the scene's
   * render layout) is Flat's, and `invalidate()` lets a renderer ask for one more frame (a target it finished making).
   * Events (`on(ev, fn)` returns the function that stops listening; payloads):
   *   load        { scene, info, model, bin, inPlace }  a new scene is built, not shown (a load into the scene shown comes first too)
   *   swap        { scene, old, info, reload } the scene is the one shown now; `old` is the one before it (the same object for a load in place);
   *                                            `reload` is true for a new version of the file that was open (the camera stays), false for a new file
   *   discard     { scene }                    a scene that was built is not used (a reload that was discarded or failed): drop what was made for it
   *   reset       { scene }                    the scene shown was emptied in place (before a first load, after a failed one, after the warm-up picture)
   *   resize      { width, height }
   *   look, sun   { look }                     `sun` only when the sun direction or its illuminance changed
   *   visibility, selection  { revision }
   *   mode        { name, old }                the mode shown is `name` now, `old` was before it (null for the first renderer, told once it is made); a
   *                                            renderer sees whether it was just shown (`name` is its own) or just stopped being shown (`old` is)
   *   preparing   { name }                     `name` was asked for and is not drawn yet (a renderer whose own name it is starts its warm-up), or
   *                                            null: nothing is being prepared (the switch ended, was replaced or failed)
   * A handler of 'load' may return a promise: the swap waits for it, and a load whose handler rejects fails like any other.
   * A renderer is given 'load' for a scene once its own init has ended: one made while a scene is staged is sent that scene's
   * 'load' when its init ends. One that ends its init after a file is shown hears no 'load' for it: read `ctx.scene()`.
   * With `inPlace` true the scene is the one shown (a first load, or a reload that fell back to loading in place) and the Cullers made
   * through `makeCuller` are sized after this event, at the swap; false: built beside the shown one, Cullers sized already.
   */
  _contextFor(entry) {
    const frame = this;
    return {
      device: this.device,
      sceneLayout: this.scene.renderLayout,
      frameLayout: this.frameLayout,
      colorFormat: this.format,
      depth: this.depth,
      msaa: this.msaa,
      pages: this.scene.pages,
      shaders: this.shaders,
      scene: () => frame.scene,
      mode: () => frame.rendererName,
      makeCuller: (o) => frame._makeCuller(o),
      on: (ev, fn) => frame._subscribe(ev, fn, entry.name, RENDERER_EVENTS),
      invalidate: () => frame.invalidate(),
      revisions: this.revisions,
      textures: isBroken('ctx-textures-missing') ? undefined : this.textureStore, // planted break: the context has no texture store
      timing: { writes: (name, which) => (frame.timing ? frame.timing.writes(name, which) : undefined) },
      look: () => frame.look,
      toggles: () => ({ ...frame.toggles }),
    };
  }

  /** Listen to an event. @returns {() => void} stops listening */
  _subscribe(ev, fn, owner, known) {
    if (!known.includes(ev)) throw new Error(`unknown event "${ev}" (known: ${known.join(', ')})`);
    const l = { ev, fn, owner };
    this._listeners.push(l);
    return () => { const i = this._listeners.indexOf(l); if (i >= 0) this._listeners.splice(i, 1); };
  }

  /** Listen to an event (the ones a renderer hears through `ctx.on`, 'mode' and 'preparing' included). @returns {() => void} */
  on(ev, fn) { return this._subscribe(ev, fn, null, RENDERER_EVENTS); }

  /** The listeners of `ev` that are to be told. Planted break: only the renderer that is shown, as if the others were not there. */
  _heard(ev) {
    const onlyShown = isBroken('mode-inactive-renderer-not-told');
    return this._listeners.filter((l) => l.ev === ev && (l.owner === null || !onlyShown || l.owner === this.rendererName));
  }

  /** Tell the listeners of `ev`, now. A handler that throws is reported and does not stop the others or the frame. */
  _emit(ev, payload) {
    for (const l of this._heard(ev)) {
      try { l.fn(payload); } catch (e) { this._notice(`A listener of "${ev}" failed (${(e && e.message) || e}).`); }
    }
  }

  /** Tell every renderer that has been made (not only the shown one) that the scene changed. DEPRECATED with `sceneChanged`: use `ctx.on('swap')`. */
  _tellRenderers() {
    const onlyShown = isBroken('mode-inactive-renderer-not-told');
    for (const e of this._entries.values()) {
      if (!e.inited || e.failed || (onlyShown && e.name !== this.rendererName)) continue;
      if (typeof e.renderer.sceneChanged === 'function') e.renderer.sceneChanged({ structure: true });
    }
  }

  /** After the first picture of a file: make the other modes in the background (once). */
  _startWarmUp() {
    if (this._warmStarted || !this.autoWarm || this._warming || this._entries.size < 2 || this.scene.numWork === 0) return;
    this._warmStarted = true;
    // when the GPU has that picture, so that nothing the other modes compile is in its way
    this.device.queue.onSubmittedWorkDone().then(() => this.warmModes(), () => {});
  }

  /** Make the renderer and run its `init` (once). */
  _initEntry(e) {
    if (!e.initPromise) {
      e.initPromise = (async () => {
        e.renderer = e.factory();
        for (const [name, noop] of Object.entries(NO_OPS)) if (typeof e.renderer[name] !== 'function') e.renderer[name] = noop; // what a renderer has no use for
        e.ctx = this._contextFor(e);
        await e.renderer.init(e.ctx);
        if (this.disposed) { e.renderer.dispose(); e.inited = false; e.failed = new Error('the frame was disposed'); return; }
        // `initEnded` is set now, before any await: a scene announced from here on includes this renderer (`_sceneBuilt` filters on it), and one that was
        // announced earlier is sent to it below. (`inited` follows once its handlers of that 'load' are done: a switch to it waits for that.)
        const flagLate = isBroken('init-flag-one-microtask-late'); // planted break: the flag is set one microtask after the init ended, as `await this._lateLoad(e)` made it
        if (!flagLate) e.initEnded = true;
        // a scene staged while this renderer was being made was announced to the renderers that existed then: this one hears it now
        const late = this._staged.size && !isBroken('late-renderer-misses-load') ? this._lateLoad(e) : null; // planted break: it never hears of the staged scene
        if (late || flagLate) await late; // (`await null` is the microtask the planted break waits for; the fix does not)
        if (flagLate) e.initEnded = true;
        if (this.disposed) { e.renderer.dispose(); e.inited = false; e.failed = new Error('the frame was disposed'); return; }
        e.inited = true;
        e.renderer.setToggles(this.toggles);
      })().catch((err) => {
        e.failed = err;
        if (!isBroken('failed-renderer-keeps-listeners')) this._dropListeners(e.name); // planted break: what a renderer that could not be made registered stays, and is told of every swap
        throw err;
      });
    }
    return e.initPromise;
  }

  /** Stop telling the listeners that `owner` (a renderer's name) registered. */
  _dropListeners(owner) {
    for (let i = this._listeners.length - 1; i >= 0; i--) if (this._listeners[i].owner === owner) this._listeners.splice(i, 1);
  }

  /**
   * Send the 'load' of every staged scene that was announced to the renderers made so far to `e`, whose init has just ended, and wait for its handlers.
   * The promise it returns never rejects: a handler that fails is kept on the staged scene (`failure`) and fails the load or the swap of that scene
   * (`_awaitLateLoads`), not the renderer.
   * @returns {Promise<void> | null} null when there was nothing to send
   */
  _lateLoad(e) {
    const owned = this._listeners.filter((l) => l.ev === 'load' && l.owner === e.name);
    const sent = [];
    for (const staged of this._staged.values()) {
      if (!staged.emitted || staged.told.has(e.name)) continue; // not announced yet: the announcement will include this renderer
      staged.told.add(e.name);
      sent.push((async () => {
        try { await Promise.all(owned.map((l) => l.fn(staged.payload))); } catch (err) { if (!staged.failure) staged.failure = err; }
      })());
    }
    if (!sent.length) return null;
    const all = Promise.all(sent);
    this._lateLoads.add(all);
    const done = () => this._lateLoads.delete(all);
    all.then(done, done);
    return all;
  }

  /**
   * Before `scene` is swapped in: wait for the 'load' handlers of the renderers that were made while it was staged (more can start meanwhile).
   * A handler that failed fails the scene: this throws its error (or the promise it returns rejects with it).
   * @returns {Promise<void> | null} null when nothing is to be waited for: the caller then goes on in the same microtask (a swap must not wait for nothing)
   */
  _awaitLateLoads(scene) {
    const check = () => {
      const staged = this._staged.get(scene);
      if (staged && staged.failure) throw staged.failure;
    };
    if (!this._lateLoads.size) { check(); return null; }
    return (async () => {
      while (this._lateLoads.size) await Promise.allSettled([...this._lateLoads]);
      check();
    })();
  }

  /** Give the renderer the size of the target (its own targets are made now, not at a switch). */
  _sizeEntry(e) {
    const { width, height } = this.size;
    const key = `${width}x${height}`;
    if (e.sized === key || !e.inited) return;
    if (width > 0) e.renderer.resize(width, height);
    e.sized = key;
  }

  /** Is the renderer fit to be switched to: made, sized, and saying it is ready. */
  _isReady(e) {
    return Boolean(e) && e.inited && !e.failed && e.sized !== null && (typeof e.renderer.ready !== 'function' || e.renderer.ready() !== false);
  }

  /**
   * Make the other renderers, in the background and in the order they were registered: first every renderer's `init` (its
   * pipelines compile), one after the other, then each renderer's targets (`resize`), a GPU round trip apart, so
   * that a switch finds the targets made. Called by the frame after the first picture. A renderer that cannot be made is
   * left out and the page told once. Safe to call again: the one run is shared.
   * @returns {Promise<void>}
   */
  warmModes() {
    if (!this._warm) {
      this._warm = (async () => {
        const others = [...this._entries.values()].filter((e) => e.name !== this.rendererName);
        for (const e of others) {
          try { await this._initEntry(e); } catch (err) { this._modeFailed(e, err); }
          if (this.disposed) return;
        }
        for (const e of others) {
          if (!e.inited || e.failed || isBroken('mode-targets-made-at-switch')) continue; // planted break: a renderer's targets are made when it is switched to
          this._sizeEntry(e);
          try { await this.device.queue.onSubmittedWorkDone(); } catch { return; }
          if (this.disposed) return;
        }
      })();
    }
    return this._warm;
  }

  /**
   * The size of the target changed: the renderer shown (and the one about to be shown) makes its targets for it now; the others are
   * marked unsized and made again by `_sizeStale` once the size has stood still for `resizeSettleMs`. A drag of the window edge
   * gives a new size at every step, and the targets of a mode that is not shown (Lit's are 147.5 MB) are not made at each one.
   */
  _resizeEntries() {
    let stale = false;
    for (const e of this._entries.values()) {
      if (e.sized === null) continue;
      e.sized = null;
      const wanted = e.name === this.rendererName || (this._pending !== null && this._pending.name === e.name);
      if (wanted || isBroken('resize-remakes-all-targets')) this._sizeEntry(e); // planted break: every renderer makes its targets at every step
      else stale = true;
    }
    if (!stale) return;
    if (this._staleTimer !== null) clearTimeout(this._staleTimer);
    this._staleTimer = setTimeout(() => { this._staleTimer = null; this._sizeStale(); }, this.resizeSettleMs);
  }

  /** The warm queue again, for the size that stood still: each renderer that is made and has no targets for it makes them, a GPU round trip apart. */
  async _sizeStale() {
    for (const e of this._entries.values()) {
      if (this.disposed || this.deviceLost) return;
      if (!e.inited || e.failed || e.sized !== null) continue;
      this._sizeEntry(e);
      try { await this.device.queue.onSubmittedWorkDone(); } catch { return; }
    }
  }

  _modeFailed(e, err) {
    this._notice(`The "${e.name}" view could not be made (${(err && err.message) || err}).`);
    if (this._pending && this._pending.name === e.name) this._cancelPending(false);
  }

  /** The name of the mode shown now. */
  get viewMode() { return this.rendererName; }

  /** The name of the mode asked for and not yet drawn once, or null. */
  get preparing() { return this._preparing; }

  /** The registered modes: `[{ name, state }]`, state 'shown', 'ready', 'preparing' (asked for), 'warming' (being made), 'new' or 'failed'. */
  viewModes() {
    return [...this._entries.values()].map((e) => ({
      name: e.name,
      state: e.name === this.rendererName ? 'shown' : e.failed ? 'failed' : this._preparing === e.name ? 'preparing' : this._isReady(e) ? 'ready' : e.initPromise ? 'warming' : 'new',
    }));
  }

  _setPreparing(name) {
    if (this._preparing === name) return;
    this._preparing = name;
    this._emit('preparing', { name });
  }

  /** End the switch that waits for its renderer, and the one whose first frame is not done yet, with `result`; `keepPreparing`: the caller names the next one itself. */
  _cancelPending(result, { keepPreparing = false } = {}) {
    const first = this._modeFirst;
    this._modeFirst = null;
    if (first) first.done(result);
    const p = this._pending;
    this._pending = null;
    if (p && p !== first) p.done(result);
    if ((p || first) && !keepPreparing) this._setPreparing(null);
  }

  /**
   * Show another mode. The old mode keeps drawing until the new one is ready (made, sized, `ready()`), then the next
   * frame is drawn by the new one; `preparing` is its name from this call until that frame is done on the GPU. The
   * frame draws once for the switch and goes idle. Asking for the mode that is shown cancels a switch that waits.
   * @param {string} name
   * Asking again for the mode whose first frame is still on its way gives the promise of that frame (true when it is done).
   * @returns {Promise<boolean>} true when the mode has drawn its first frame; false when it is not registered, could not
   *   be made, another call replaced this one, or the device is lost
   */
  setViewMode(name) {
    const e = this._entries.get(name);
    if (!e || this.disposed) return Promise.resolve(false);
    if (this.deviceLost && !isBroken('switch-hangs-on-loss')) return Promise.resolve(false); // no tick will come to make the switch
    const first = this._modeFirst;
    if (first && first.name === name && name === this.rendererName && !isBroken('mode-recall-cancels-first')) return first.promise; // planted break: the call that is shown and not yet done is cancelled by its own repeat
    if (!isBroken('mode-replaced-switch-hangs')) this._cancelPending(false, { keepPreparing: true }); // planted break: the switch that is replaced is never settled
    if (name === this.rendererName || e.failed) { // nothing to prepare ("preparing" names the new mode at once, without a null between, when there is one)
      this._setPreparing(null);
      return Promise.resolve(name === this.rendererName);
    }
    const pending = { name, promise: null, done: null };
    pending.promise = new Promise((resolve) => { pending.done = resolve; });
    this._pending = pending;
    this._setPreparing(name);
    this._initEntry(e).then(() => {
      if (this._pending !== pending) return;
      this._sizeEntry(e);
      // a renderer that is ready is switched to by the frame that follows; one that is not is asked again by each tick, which draws nothing for it
      if (this._isReady(e)) this.invalidate(); else this.wake();
    }, (err) => { if (this._pending === pending) this._modeFailed(e, err); });
    return pending.promise;
  }

  /** At the start of a frame: switch to the mode asked for when it is ready; until then the old one draws. */
  _applyPendingMode() {
    const p = this._pending;
    if (!p) return;
    const e = this._entries.get(p.name);
    if (!this._isReady(e) && !isBroken('mode-switch-before-ready')) return; // planted break: the switch does not wait for the new renderer
    const old = this.rendererName;
    this.rendererName = p.name;
    this.renderer = e.renderer;
    e.renderer.setToggles(this.toggles);
    if (isBroken('mode-switch-resets-history')) this._configureCullers(this.scene.numWork); // planted break: a switch makes the cull's buffers again, and the occlusion history with them
    if (!isBroken('mode-switch-spins')) this._pending = null; // planted break: the switch stays asked for
    this._modeFirst = p;
    if (!isBroken('mode-event-missing')) this._emit('mode', { name: p.name, old }); // planted break: the renderers are not told which mode is shown
    if (isBroken('mode-switch-spins')) this.invalidate();
  }

  /** The switch is asked for and its renderer is made but says it is not ready: the next tick asks it again. */
  _switchNeedsPoll() {
    const p = this._pending;
    if (!p) return false;
    const e = this._entries.get(p.name);
    return Boolean(e) && e.inited && !e.failed;
  }

  /** Smallest `progress()` of the shown renderer and the texture store: below 1, the frame draws once more. */
  _progress() {
    const r = this.renderer;
    const p = typeof r.progress === 'function' ? r.progress() : 1;
    return Math.min(p, this.textureStore.progress());
  }

  /** How complete the picture is, 0 to 1: the smallest `progress()` of the renderer shown and the texture store. Below 1 the loop draws one more frame. */
  progress() { return this._progress(); }

  /** Does a renderer or a pass after it need the depth after the last pass (design note 2.3)? */
  _keepDepth() {
    const r = this.renderer;
    if (typeof r.keepDepth === 'function' && Boolean(r.keepDepth())) return true;
    return !isBroken('keep-depth-ignores-passes') && this._passes.some((p) => typeof p.needsDepth === 'function' && Boolean(p.needsDepth())); // planted break: a pass after the renderer finds the depth discarded
  }

  /** Choose the toggles (any of `shadows`, `ao`, `sky`, `wire`); every renderer that is made is told, the shown one draws again. @returns {object} the toggles */
  setToggles(patch) {
    const next = { ...this.toggles };
    let changed = false;
    for (const k of Object.keys(DEFAULT_TOGGLES)) {
      if (k in patch && Boolean(patch[k]) !== next[k]) { next[k] = Boolean(patch[k]); changed = true; }
    }
    if (!changed) return this.toggles;
    this.toggles = next;
    for (const e of this._entries.values()) if (e.inited && !e.failed) e.renderer.setToggles(next);
    this.invalidate();
    return next;
  }

  /** Change the look (sun, sky, exposure: the fields of DEFAULT_LOOK, and what J3 adds). Bumps the look revision, and the sun's when the sun changed. @returns {object} the look */
  setLook(patch) {
    const old = this.look;
    const look = { ...old, ...patch };
    const same = (a, b) => (Array.isArray(a) ? a.length === b.length && a.every((v, i) => v === b[i]) : a === b);
    if (Object.keys(look).every((k) => same(look[k], old[k]))) return old;
    this.look = look;
    this.revisions.look++;
    const sun = !same(look.sunDirection, old.sunDirection) || look.sunLux !== old.sunLux;
    if (sun) this.revisions.sun++;
    this._emit('look', { look });
    if (sun) this._emit('sun', { look });
    this.invalidate();
    return look;
  }

  /** Show or hide a node (and, by default, what is below it). Bumps the visibility revision when a node changed. @returns {number} the visibility revision */
  setVisible(node, on, opts) {
    const n = this.scene.setVisible(node, on, opts);
    if (n > 0) {
      this.revisions.visibility++;
      this._emit('visibility', { revision: this.revisions.visibility });
      this.invalidate();
    }
    return this.revisions.visibility;
  }

  /** The selection changed (core/selection.js calls this). Bumps the selection revision and never the visibility one: a selection writes no table. @returns {number} the selection revision */
  noteSelection() {
    this.revisions.selection++;
    if (isBroken('selection-bumps-visibility')) this.revisions.visibility++; // planted break: a selection counts as a visibility change
    this._emit('selection', { revision: this.revisions.selection });
    this.invalidate();
    return this.revisions.selection;
  }

  /**
   * Add a core pass that runs after the renderer's last pass, in the frame's encoder (the selection outline).
   * `needsDepth()` says whether it reads the depth the renderer drew; `encode(encoder, f)` records it.
   * @param {{ name: string, needsDepth?: () => boolean, encode: (encoder: GPUCommandEncoder, f: object) => void }} pass
   * @returns {() => void} takes the pass out again
   */
  addPass(pass) {
    this._passes.push(pass);
    this.invalidate();
    return () => { const i = this._passes.indexOf(pass); if (i >= 0) { this._passes.splice(i, 1); this.invalidate(); } };
  }

  /** A Culler of its own and a frame uniform of its own (see `MadeCuller`), for the picker; renderers get the same through `ctx.makeCuller`. */
  makeCuller(opts) { return this._makeCuller(opts); }

  _makeCuller(opts) {
    const made = new MadeCuller(this, opts);
    this._made.add(made);
    return made;
  }

  /**
   * The scene `scene` has been built: Cullers made for it, the renderers told ('load'). Handlers and Cullers are waited for.
   * The scene counts as staged from here until it is swapped in or dropped: a Culler made meanwhile gets an entry for it
   * (`MadeCuller`), and a renderer whose init ends meanwhile is sent its 'load' (`_lateLoad`).
   */
  async _sceneBuilt(scene, info, model, bin, { inPlace }) {
    const payload = { scene, info, model, bin, inPlace };
    const staged = { payload, told: new Set(), emitted: false, failure: null };
    this._staged.set(scene, staged);
    if (!inPlace) {
      // the new scene's work count (planted break: the Cullers are sized for the scene shown, as if nothing had loaded)
      const numWork = isBroken('culler-not-reconfigured-on-swap') ? this.scene.numWork : scene.numWork;
      for (const made of this._made) if (!made.entries.has(scene)) made._add(scene, numWork);
    }
    // every Culler made for the scene, those made while this waits included
    const waited = new Set();
    for (;;) {
      const todo = [...this._made].map((made) => made.entries.get(scene)).filter((entry) => entry && !waited.has(entry));
      if (!todo.length) break;
      for (const entry of todo) waited.add(entry);
      await Promise.all(todo.map((entry) => entry.ready));
    }
    // the renderers whose init has ended hear it now; the others when it ends (`_lateLoad`)
    const heard = this._heard('load').filter((l) => l.owner === null || (this._entries.get(l.owner) && this._entries.get(l.owner).initEnded));
    staged.emitted = true;
    for (const l of heard) if (l.owner !== null) staged.told.add(l.owner);
    await Promise.all(heard.map((l) => l.fn(payload)));
  }

  /** A scene that was built is not going to be shown: what was made for it goes. */
  _sceneDiscarded(scene) {
    this._staged.delete(scene);
    if (!isBroken('culler-leaks-on-discard')) for (const made of this._made) made.drop(scene); // planted break: what was made for a scene that is not used stays
    this._emit('discard', { scene });
  }

  /** The scene shown before the swap is gone: what was made for it goes. */
  _sceneRetired(scene) {
    if (isBroken('culler-leaks-after-swap')) return; // planted break: the old scene's Cullers stay
    for (const made of this._made) made.drop(scene);
  }

  /** Where pictures go: `{ width, height, view() }`. Call again after a resize. */
  setTarget(target) {
    this.target = target;
    this.size = { width: target.width, height: target.height };
    this._ensureTargets(); // made now, while the user is still choosing a file
    this.invalidate();
  }

  get aspect() { return this.size.width > 0 ? this.size.width / this.size.height : 16 / 9; }

  /** Draw a tiny built-in model once (needs a target), so the first real picture is not the first use of the GPU path. */
  async warm() {
    const { model, bin } = warmupModel();
    this._warming = true; // this picture is not the first one: the other modes are not made for it
    try {
      await this.load(model, bin);
      this.renderFrame();
      await this.whenIdle();
    } finally { this._warming = false; }
    this.scene.reset();
    this._configureCullers(0);
    this.revisions.scene++;
    this._emit('reset', { scene: this.scene });
  }

  /** The cull buffers of the view, of the ground probe when it exists, and of the Cullers made for the scene shown, for `numWork` work items. */
  _configureCullers(numWork, { made = true } = {}) {
    this.culler.configure(numWork);
    if (this.probe) this.probe.configure(numWork);
    if (made) for (const m of this._made) m.configure(this.scene, numWork); // a scene built beside the old one had them made for it
  }

  /**
   * Apply a loaded file. Replaces the previous one. Loads run one at a time, in the order they
   * were asked for: a second call waits for the first to end, then replaces it. A load that fails
   * (a JavaScript error or a GPU error: out of memory, a size over a device limit) throws and
   * leaves the scene empty, so the next file can be opened.
   * @param {object} model @param {Uint8Array | null} bin
   * @param {(phase: string, ms: number) => void} [onPhase]
   */
  load(model, bin, onPhase) {
    // planted break: the old behaviour, no queue and a reset only when a file was already shown
    if (isBroken('load-not-serialized')) return this._load(model, bin, onPhase, true);
    const run = this._loadChain.then(() => this._load(model, bin, onPhase));
    this._loadChain = run.catch(() => {});
    return run;
  }

  /**
   * Build the next version of the open file beside the one on screen. The old scene keeps drawing (and the camera
   * keeps moving) meanwhile; the new one is built into storage of its own. Resolves with
   * `{ info, phases, fellBack, commit(), discard() }` once the new scene is on the GPU; call exactly one of the two. A load
   * that fails (a JavaScript error or a GPU error) rejects and leaves the picture as it was. Loads and reloads run
   * one at a time: the next one waits until `commit` or `discard` has finished. When the GPU has no room for the two
   * scenes together, the old one is freed first and the new one loaded in its place (`fellBack` is true, the picture
   * is blank until `commit`, `onNotice` says so once, and `discard` cannot bring the old version back).
   * @param {object} model @param {Uint8Array | null} bin
   * @param {(phase: string, ms: number) => void} [onPhase]
   */
  stageReload(model, bin, onPhase) {
    let release = null;
    const held = new Promise((resolve) => { release = resolve; });
    const run = this._loadChain.then(() => this._stage(model, bin, onPhase, release));
    this._loadChain = run.then(() => held, () => {});
    return run;
  }

  /** `stageReload`, then `commit`: the new file replaces the old one, the camera and the mode stay. */
  async reload(model, bin, onPhase) {
    const staged = await this.stageReload(model, bin, onPhase);
    return staged.commit();
  }

  async _stage(model, bin, onPhase, release) {
    const old = this.scene;
    const mem = this.mem;
    const peakBefore = mem ? mem.peak : 0;
    const bytesBefore = mem ? mem.bytes : 0;
    const hadFile = old.info !== null;
    if (mem) mem.peak = mem.bytes; // the peak of this swap, counted from here
    const phases = {};
    const note = (n, ms) => { phases[n] = ms; if (onPhase) onPhase(n, ms); };
    let built;
    try {
      built = await this._buildBeside(old, model, bin, note);
    } catch (e) { // whatever goes wrong, the next load or reload must not be left waiting
      release();
      throw e;
    }
    if (built.error) {
      if (isBroken('reload-failure-drops-old')) this._clearScene(); // planted break: a failed reload empties the scene, as a failed first load does
      if (mem) mem.peak = Math.max(peakBefore, mem.peak);
      // two scenes did not fit in GPU memory: once, the old one goes first (a blank moment) and the new one is loaded in its place
      if (built.oom && !isBroken('reload-oom-no-fallback')) return this._stageInPlace(model, bin, note, phases, { release, mem, peakBefore, bytesBefore, hadFile });
      release();
      throw built.error;
    }
    const { next, info } = built;
    let finished = false;
    const once = () => { if (finished) throw new Error('this staged reload was already committed or discarded'); finished = true; };
    return {
      info,
      phases,
      fellBack: false,
      stagedBytes: mem ? mem.bytes - bytesBefore : null,
      discard: () => { once(); this._sceneDiscarded(next); next.disposeStorage(); if (mem) mem.peak = Math.max(peakBefore, mem.peak); release(); },
      commit: () => { once(); return this._commit(old, next, info, phases, { mem, peakBefore, bytesBefore, release, hadFile }); },
    };
  }

  /**
   * Make an empty scene beside `old` and load the model into it, with the GPU's errors collected.
   * @returns {Promise<{ next: object, info: object } | { error: Error, oom: boolean }>} the second when the load failed (what it made is freed)
   */
  async _buildBeside(old, model, bin, note) {
    const dev = this.device;
    dev.pushErrorScope('out-of-memory');
    dev.pushErrorScope('validation');
    let next = null;
    let info = null;
    let failure = null;
    try {
      next = old.sibling();
      info = await next.load(model, bin, { onPhase: note });
      await dev.queue.onSubmittedWorkDone();
      await this._sceneBuilt(next, info, model, bin, { inPlace: false }); // Cullers and per-scene state of the renderers, beside the old ones
    } catch (e) {
      failure = e;
    }
    const gpu = await this._popLoadScopes();
    if (!failure && !gpu.text) return { next, info };
    if (next) { this._sceneDiscarded(next); next.disposeStorage(); } // the old picture stays
    return { error: loadError(failure, gpu.text), oom: gpu.oom || isOutOfMemory(failure) };
  }

  /**
   * The fallback of a reload that ran out of GPU memory beside the old scene: free the old scene, then load the
   * model into the scene that is drawn. The picture is blank until `commit`; the camera stays. Failing now leaves
   * the scene empty, as a failed first load does, and the error has `pictureLost` set. `discard` cannot bring the old version back: it only lets the
   * next load go on, and what is loaded stays.
   */
  async _stageInPlace(model, bin, note, phases, { release, mem, peakBefore, bytesBefore, hadFile }) {
    const dev = this.device;
    this.loading = true;
    this._notice('The new version of the file did not fit in graphics memory beside the old one, so the old picture was dropped first.');
    this._clearScene();
    dev.pushErrorScope('out-of-memory');
    dev.pushErrorScope('validation');
    let info = null;
    let failure = null;
    try {
      info = await this.scene.load(model, bin, { onPhase: note });
      await dev.queue.onSubmittedWorkDone();
      await this._sceneBuilt(this.scene, info, model, bin, { inPlace: true });
    } catch (e) {
      failure = e;
    }
    const gpu = await this._popLoadScopes();
    this.loading = false;
    if (failure || gpu.text) {
      this._clearScene();
      this.invalidate();
      if (mem) mem.peak = Math.max(peakBefore, mem.peak);
      release();
      const error = loadError(failure, gpu.text);
      const out = error instanceof Error ? error : new Error(String(error));
      out.pictureLost = true; // the old version is gone and the new one is not there: the page must not say the last good version is shown
      throw out;
    }
    let finished = false;
    const once = () => { if (finished) throw new Error('this staged reload was already committed or discarded'); finished = true; };
    const scene = this.scene;
    return {
      info,
      phases,
      fellBack: true,
      stagedBytes: mem ? mem.bytes - bytesBefore : null,
      discard: () => {
        once();
        // what is loaded stays and is shown: the scene already there is adopted, so that the cull's buffers, the Cullers made and the renderers are
        // as for the work that is there (`_clearScene` made them for none). Planted break: only the staging ends, and the picture stays blank.
        if (isBroken('fallback-discard-blank')) this._staged.delete(scene); else this._adoptScene(scene, info, phases, { keepCamera: true });
        this.invalidate();
        if (mem) mem.peak = Math.max(peakBefore, mem.peak);
        release();
      },
      commit: () => { once(); return this._commit(scene, scene, info, phases, { mem, peakBefore, bytesBefore, release, hadFile }); },
    };
  }

  /**
   * Make `scene` the one that is drawn, whether it was loaded in place (a first load) or beside the old one (a
   * reload): the other scene hands the shared resources over, the cull's buffers are made for the new work, the
   * renderer is told, the load times are kept, and the camera goes to the start view (a new file) or stays and
   * forgets the ground (a new version of the same file).
   */
  _adoptScene(scene, info, phases, { keepCamera }) {
    const old = this.scene;
    const swap = old !== scene;
    this.scene = scene;
    if (swap) {
      old.handOver(scene);
      this._sceneEpoch++;
    }
    this.revisions.scene++;
    // a new file has no occlusion history: the cull's buffers are made again (planted break: kept when they would fit)
    if (!(isBroken('reload-keeps-occlusion-history') && swap && scene.numWork === old.numWork)) this._configureCullers(scene.numWork, { made: !swap });
    // the Cullers made for the new scene (beside the old ones, when it was built beside) become the ones in use
    for (const made of this._made) made.promote(scene);
    this._staged.delete(scene);
    if (!(isBroken('commit-skips-adopt-step') && swap)) this._tellRenderers(); // planted break: a swap leaves the renderers on the old scene
    this._emit('swap', { scene, old, info, reload: keepCamera && !isBroken('swap-hides-reload') }); // planted break: a new version of the file looks like a new file
    this.loadPhases = phases;
    if (!keepCamera || isBroken('reload-resets-camera')) this.flycam.home({ cameras: info.cameras, box: info.box }, this.aspect); // planted break: a reload starts from the start view
    // a ground probe asked of the old file says nothing about the new one: its answer is dropped, and the ground asked for again
    if (!isBroken('reload-applies-stale-probe')) this.flycam._forgetGround();
  }

  /** Swap the staged scene in, draw its first frame, then free the old scene. */
  async _commit(old, next, info, phases, { mem, peakBefore, bytesBefore, release, hadFile }) {
    try {
      // a renderer that was made while the scene was staged is still taking its 'load': the swap comes after it
      try { const late = this._awaitLateLoads(next); if (late) await late; } catch (err) { // one of those handlers failed: the new scene is not used
        if (old !== next) { this._sceneDiscarded(next); next.disposeStorage(); } else { this._clearScene(); this.invalidate(); err.pictureLost = true; }
        if (mem) mem.peak = Math.max(peakBefore, mem.peak);
        throw err;
      }
      this._adoptScene(next, info, phases, { keepCamera: hadFile });
      const t0 = performance.now();
      if (this.target) {
        // the GPU already has its frames: this one takes its turn (never after the device is lost: no tick will come)
        const wait = this._inFlight >= this.maxInFlight && this.scheduler && (!this.deviceLost || isBroken('commit-waits-after-loss')); // planted break: waits for a tick of a lost device
        if (wait) {
          const drawn = new Promise((resolve) => this._frameWaiters.push(resolve));
          this.invalidate();
          await drawn;
        } else if (!this.deviceLost) {
          this.renderFrame();
          if (!isBroken('reload-draws-twice')) this._dirty = false; // planted break: the picture just drawn is asked for again
        }
        await this.whenIdle();
      }
      const firstFrameMs = performance.now() - t0;
      if (old !== next && !isBroken('reload-leaks-old-pages')) old.disposeStorage(); // planted break: the old version's pages stay
      if (old !== next) this._sceneRetired(old);
      const peakBytes = mem ? mem.peak : null;
      if (mem) mem.peak = Math.max(peakBefore, mem.peak);
      return {
        info,
        phases,
        firstFrameMs,
        peakBytes,
        beforeBytes: mem ? bytesBefore : null,
        afterBytes: mem ? mem.bytes : null,
      };
    } finally {
      release();
    }
  }

  /** Throw away the loaded file: tables, pool and the cull's buffers. Safe at any time. */
  _clearScene() {
    if (isBroken('load-reset-skipped')) return;
    this._staged.clear(); // a scene announced and not used (a load that failed after its 'load') is not staged any more
    this.scene.reset();
    this._configureCullers(0);
    this.revisions.scene++;
    this._emit('reset', { scene: this.scene }); // what a renderer holds for the scene shown is stale: its tables are empty
  }

  async _load(model, bin, onPhase, resetOnlyIfShown = false) {
    const dev = this.device;
    this.loading = true;
    // always: what an earlier load left behind (a half-built one included) must not stay
    if (!resetOnlyIfShown || this.scene.info) this._clearScene();
    // GPU errors raised while the file goes up are collected here, not left to the console
    dev.pushErrorScope('out-of-memory');
    dev.pushErrorScope('validation');
    let info = null;
    let failure = null;
    const phases = {};
    try {
      info = await this.scene.load(model, bin, { onPhase: (n, ms) => { phases[n] = ms; if (onPhase) onPhase(n, ms); } });
      await this._sceneBuilt(this.scene, info, model, bin, { inPlace: true });
      // a renderer whose init ended during the load is taking its 'load' still: the swap comes after it (planted break: it does not wait)
      if (!isBroken('inplace-swap-skips-late-load')) { const late = this._awaitLateLoads(this.scene); if (late) await late; }
      this._adoptScene(this.scene, info, phases, { keepCamera: false });
      await dev.queue.onSubmittedWorkDone();
    } catch (e) {
      failure = e;
    }
    const gpuError = (await this._popLoadScopes()).text;
    this.loading = false;
    if (failure || gpuError) {
      this._clearScene();
      this.invalidate();
      throw loadError(failure, gpuError);
    }
    this.invalidate();
    return info;
  }

  /** Pop the two scopes pushed by a load: the text of the first GPU error among them, or '', and whether one of them was out of memory. */
  async _popLoadScopes() {
    let text = '';
    let oom = false;
    for (let i = 0; i < 2; i++) { // the validation scope was pushed last, so it comes off first
      try {
        const err = await this.device.popErrorScope();
        if (err) {
          if (!text) text = err.message || String(err);
          if (i === 1) oom = true;
        }
      } catch { /* the device is gone: its loss is reported on its own */ }
    }
    return isBroken('load-gpu-errors-ignored') ? { text: '', oom: false } : { text, oom };
  }

  /**
   * Make the colour and depth targets for the size of the target. `keepDepth`: a pass after the renderer reads the
   * depth; with occlusion off the depth has no TEXTURE_BINDING until then, so the first such frame makes it again
   * (one frame without history, and without occlusion there is none).
   */
  _ensureTargets(keepDepth = this._keepDepth()) {
    const { width, height } = this.size;
    if (keepDepth && !this.occlusion) this._depthSampled = true;
    const key = `${width}x${height}${this._depthSampled ? 's' : ''}`;
    if (this.textures.key === key) return;
    const resized = this._targetSize !== `${width}x${height}`;
    this._targetSize = `${width}x${height}`;
    if (this.textures.msaa) this.textures.msaa.destroy();
    if (this.textures.depth) this.textures.depth.destroy();
    const usage = GPUTextureUsage.RENDER_ATTACHMENT;
    this.textures = {
      key,
      msaa: this.msaa > 1 ? this.device.createTexture({ label: 'colour msaa', size: [width, height], format: this.format, sampleCount: this.msaa, usage }) : null,
      // the depth is read by the pyramid build (occlusion); without occlusion nothing reads it, and a
      // depth texture that cannot be sampled may keep the GPU's depth compression
      depth: this.device.createTexture({ label: 'depth', size: [width, height], format: this.depth.format, sampleCount: this.msaa, usage: this.occlusion || this._depthSampled ? usage | GPUTextureUsage.TEXTURE_BINDING : usage }),
    };
    this.textures.msaaView = this.textures.msaa ? this.textures.msaa.createView() : null;
    this.textures.depthView = this.textures.depth.createView();
    this.culler.resize(width, height, this.msaa, this.textures.depth); // a new pyramid, and no history
    if (resized) {
      this._resizeEntries(); // the renderer shown makes its own targets for the new size now, the others when it has settled
      this._emit('resize', { width, height });
    }
  }

  /** Draw one picture into the target. @returns {{ cpuMs: number }} */
  renderFrame() {
    if (!this.target) throw new Error('renderFrame: no target (call setTarget)');
    const t0 = performance.now();
    const dev = this.device;
    this._applyPendingMode(); // a mode that was asked for and is ready draws this frame
    const renderer = this.renderer;
    const keepDepth = this._keepDepth();
    this._ensureTargets(keepDepth);
    this.scene.flush();
    // the options of the view's Culler are the shown renderer's, set before the uniform (their flags) is packed, so they act in this
    // very frame; a renderer with none resets them, so a switch back to Flat draws Flat's set (planted break: set after, one frame late)
    const cullOptions = typeof renderer.cullOptions === 'function' ? renderer.cullOptions() : undefined;
    const late = isBroken('cull-options-one-frame-late');
    if (!late) this.culler.setOptions(cullOptions);
    packFrame(this.camera, this.look, this.size, this.culler.uniformInfo(), this._uniform);
    if (late) this.culler.setOptions(cullOptions);
    dev.queue.writeBuffer(this.frameBuffer, 0, this._uniform);
    const enc = dev.createCommandEncoder({ label: 'frame' });
    if (this.timing) this.timing.begin();
    const cull = { scene: this.scene, frameGroup: this.frameGroup, timing: this.timing };
    const targetView = this.target.view();
    const bg = backgroundColour(this.look);
    const draw = {
      encoder: enc,
      colorView: this.textures.msaaView || targetView,
      resolveView: this.textures.msaaView ? targetView : null,
      targetView,
      depthView: this.textures.depthView,
      depthTexture: this.textures.depth,
      depthClear: this.depth.clear,
      clearColour: { r: bg[0], g: bg[1], b: bg[2], a: 1 },
      sceneGroup: this.scene.renderBindGroup(),
      frameGroup: this.frameGroup,
      culler: this.culler,
      timing: this.timing,
      keepDepth,
      camera: this.camera,
      look: this.look,
      size: this.size,
      toggles: this.toggles,
      revisions: this.revisions,
    };
    renderer.prepare(draw); // before the view's cull: what the renderer draws first (shadow maps)
    if (this.culler.twoPhase) {
      // phase 1: what was visible last frame; the pyramid from its depth; phase 2: everything else that is visible now
      this.culler.encodeFirst(enc, cull);
      renderer.render({ ...draw, pass: 'first', draws: this.culler.draws(1) });
      this.culler.buildPyramid(enc, this.timing);
      this.culler.encodeSecond(enc, cull);
      renderer.render({ ...draw, pass: 'second', draws: this.culler.draws(2) });
    } else {
      this.culler.encode(enc, cull);
      renderer.render({ ...draw, pass: 'only', draws: this.culler.draws(1) });
    }
    renderer.finish(draw); // after the last pass: post passes, the composite
    for (const p of this._passes) p.encode(enc, draw); // the core's passes after any renderer
    if (t0 - this.culler.lastPoll > 250) { this.culler.lastPoll = t0; this.culler.pollStats(enc); }
    if (this.timing) this.timing.resolve(enc);
    dev.queue.submit([enc.finish()]);
    this.culler.afterSubmit();
    if (this.timing) this.timing.collect();
    const modeFirst = this._modeFirst;
    if (modeFirst) { // the first picture of a mode that was switched to: "preparing" ends when the GPU has it
      const done = (ok) => {
        if (this._modeFirst !== modeFirst) return; // another switch replaced it
        this._modeFirst = null;
        this._setPreparing(null);
        modeFirst.done(ok);
      };
      dev.queue.onSubmittedWorkDone().then(() => done(true), () => done(false));
    }
    this._startWarmUp();
    const release = this.scene.pool.retire();
    const epoch = this._epoch;
    this._inFlight++;
    const free = () => {
      const forgotten = epoch !== this._epoch;
      this._lastDoneMs = this.now();
      // a forgotten frame answering means the GPU was slow, not stuck: wait longer next time
      if (forgotten && !isBroken('frame-stall-ignores-late-answer')) this._stallMs = Math.min(this._stallMs * 2, MAX_FRAME_STALL_MS); // planted break: a late answer changes nothing
      if (!forgotten || isBroken('frame-stale-answer-frees')) this._inFlight--; // planted break: a forgotten frame's answer frees a slot of the new ones
    };
    // a failed wait frees the slot too: the loop must not stall behind a frame that will never be reported
    dev.queue.onSubmittedWorkDone().then(() => { free(); release(); }, () => { if (!isBroken('frame-inflight-leaks-on-reject')) free(); }); // planted break: a failed wait keeps its slot
    this.frames++;
    this.cpuMs = performance.now() - t0;
    this.cpuAvgMs = this.frames === 1 ? this.cpuMs : this.cpuAvgMs * 0.9 + this.cpuMs * 0.1;
    this.lastRendered = this.camera.revision;
    this._releaseWaiters();
    if (this.onFrame) this.onFrame(this.stats());
    return { cpuMs: this.cpuMs };
  }

  // ----------------------------------------------------------- render on demand

  /** The page's scheduler: `{ request(fn) -> id, cancel(id) }`. */
  start(scheduler) {
    this.scheduler = scheduler;
    this.invalidate();
  }

  stop() {
    if (this.scheduler && this.tickId !== null) this.scheduler.cancel(this.tickId);
    this.tickId = null;
    this.scheduler = null;
  }

  /** Something changed: draw again on the next tick. Does nothing until `start`. */
  invalidate() {
    this._dirty = true;
    this.wake();
  }

  /** Run the next tick without asking for a picture (a probe answered, a key went down): it draws if the camera moved. */
  wake() {
    if (!this.scheduler || this.tickId !== null) return;
    this.tickId = this.scheduler.request(() => this._tick());
  }

  _tick() {
    this.tickId = null;
    if (!this.target || this.loading) return; // a load ends with `invalidate`
    if (this.deviceLost && !isBroken('frame-lost-spins')) return; // the device is gone: nothing to draw, nothing to ask for (a later input wakes a tick that returns here)
    const now = this.now();
    if (this._inFlight >= this.maxInFlight && !isBroken('frame-cap-ignored') && this._gpuBehind(now)) return; // planted break: the cap is never applied
    if (!isBroken('frame-stall-timer-not-reset')) this._stalledSince = null; // planted break: the stall time keeps counting from a skipped tick of long ago
    const dt = this._lastTickMs === null ? 0 : (now - this._lastTickMs) / 1000; // a new run of ticks starts standing still
    this._lastTickMs = now;
    this.stepFly(dt, now);
    const moved = this.camera.revision !== this.lastRendered;
    // a mode asked for whose renderer was not ready draws as soon as it says it is (no frame in between)
    if (this._pending && this._isReady(this._entries.get(this._pending.name))) this._dirty = true;
    let drew = false;
    if (this._dirty || moved || isBroken('frame-idle-redraws')) { // planted break: a tick draws even when nothing changed
      this._dirty = false;
      this.renderFrame();
      drew = true;
    }
    // keep going while the camera moves, the eye height eases, a probe is owed, or a key is held
    const fc = this.flycam;
    const held = fc.mode !== 'orbit' && this.intents !== null && this.intents.active();
    // a renderer that is not complete (`progress() < 1`) is drawn once more, until it says it is (planted break: always once more)
    const unfinished = drew && (this._progress() < 1 || isBroken('progress-loop-spins'));
    if (unfinished) this._dirty = true;
    if (moved || held || unfinished || this._switchNeedsPoll() || this._flyBusy()) this.wake();
    else if (!isBroken('tick-first-dt-not-zero')) this._lastTickMs = null; // planted break: the next run of ticks starts with the time that passed while idle
  }

  /**
   * The GPU already has the most frames the loop allows: this tick draws nothing and reads no input (a key
   * press waits in the page's input, a probe answer in the fly camera, an ease in its state, none lost), and
   * the next tick is asked for, so the loop looks again at the next display refresh; a finished frame needs
   * no wake of its own. Time keeps adding up: `_lastTickMs` stays, so the next tick that draws moves the camera
   * by the whole wait (up to the fly camera's dt cap), and a run that begins here starts its clock here.
   * When no frame has finished for `_stallMs` (counted from the last completion, or from the first skipped tick
   * when none came since), the frames in flight are forgotten and the tick goes on: the picture is late, never
   * frozen. A forgotten frame that answers late shows the GPU was slow and not stuck, and doubles `_stallMs`
   * (limits.js), so a slow GPU is given ever longer to drain its queue before it gets another pair of frames.
   * @returns {boolean} true when the tick is to be skipped
   */
  _gpuBehind(now) {
    if (this._lastTickMs === null && !isBroken('frame-cap-run-loses-time')) this._lastTickMs = now; // planted break: a run that begins at the cap starts its clock at the first tick that draws
    if (this._stalledSince === null) this._stalledSince = now;
    const since = this._lastDoneMs === null ? this._stalledSince : Math.max(this._stalledSince, this._lastDoneMs);
    if (now - since < this._stallMs || isBroken('frame-stall-never-recovers')) { // planted break: the wait is never given up
      if (!isBroken('frame-skip-no-wake')) this.wake(); // planted break: a skipped tick asks for no next one
      return true;
    }
    this._epoch++;
    this._inFlight = 0;
    this._releaseWaiters(); // the tick goes on and draws; a swap that waited for its turn is let go with it
    return false;
  }

  // ----------------------------------------------------------- fly camera and ground probe

  /** The fly camera has something to do although nothing moves: its eye height eases, or a probe is owed (and can be asked). */
  _flyBusy() {
    if (this.probe === null || !this.probe.ready) return false;
    const fc = this.flycam;
    if (isBroken('tick-stops-while-easing')) return fc.busy() && !fc.easing; // planted break: the loop stops in the middle of an ease
    if (isBroken('tick-ignores-owed-probe')) return fc.easing; // planted break: a probe that is owed does not keep the loop going
    return fc.busy();
  }

  /**
   * One step of the fly camera: the page's intents (or none) for `dt` seconds, then the ground probe when
   * the camera wants one. Returns whether the camera moved. The frame loop calls this once per tick.
   */
  stepFly(dt, nowMs = this.now()) {
    const fc = this.flycam;
    const intents = this.intents ? this.intents.read() : undefined;
    const moved = fc.update(dt, intents);
    this.askProbe(nowMs);
    return moved;
  }

  /**
   * Send a ground probe if the fly camera wants one now and none is in flight. Returns the promise of the
   * answer, or null when nothing was sent. The answer goes to the fly camera and wakes the loop.
   */
  askProbe(nowMs = this.now()) {
    const fc = this.flycam;
    const probe = this.probe;
    if (!probe || !probe.ready || probe.busy || this.loading || !fc.followsGround) return null;
    const query = fc.probeQuery(nowMs);
    if (!query) return null;
    fc.probeSent(nowMs, query);
    return probe.request(this.scene, query).then(
      (r) => { fc.probeResult(r ? r.y : null); this.wake(); return r; },
      () => { fc.probeResult(null); },
    );
  }

  /**
   * Make the ground probe (once; compiles its pipelines). Resolves when it is ready to be asked, or to null
   * when the frame was disposed meanwhile; rejects when the probe could not be made.
   */
  ensureProbe() {
    if (!this._probeInit) {
      this._probeInit = (async () => {
        const probe = new Probe(this.device, this.shaders, { timing: this.probeTiming });
        try {
          await probe.init(this.scene, this.frameLayout, { mainCuller: this.culler });
        } catch (e) {
          probe.dispose(); // what init had made before it failed
          throw e;
        }
        if (this.disposed && !isBroken('probe-init-leaks-after-dispose')) { probe.dispose(); return null; } // planted break: the probe made after dispose is kept
        probe.configure(this.scene.numWork);
        this.probe = probe;
        this.wake();
        return probe;
      })();
    }
    return this._probeInit;
  }

  /** Choose the camera mode ('orbit', 'walk', 'drive', 'free'); walking and driving make the probe ready. */
  setMode(mode) {
    const changed = this.flycam.setMode(mode);
    if (this.flycam.followsGround) {
      this.ensureProbe().catch((e) => {
        // without a probe the eye never follows the ground: say so (the picture alone would not)
        if (!isBroken('probe-failure-silent')) this._notice(`The ground check could not be set up (${(e && e.message) || e}): walking and driving will not follow the ground.`);
      });
    }
    this.invalidate();
    return changed;
  }

  _notice(text) { if (this.onNotice) this.onNotice(text); }

  /** Back to the start view (orbit mode). */
  home() {
    const info = this.scene.info;
    if (!info) return false;
    this.flycam.home({ cameras: info.cameras, box: info.box }, this.aspect);
    this.invalidate();
    return true;
  }

  /** The cameras of the open file, by name (node name, or identity key when it has none). */
  cameraNames() {
    return this.scene.info ? this.scene.info.cameras.map((c) => c.name) : [];
  }

  /** Cut to the camera at `index` of the list `cameraNames()` gives (the list may repeat a name). */
  useCameraAt(index) {
    const info = this.scene.info;
    if (!info || !info.cameras[index]) return false;
    this.flycam.jump(info.cameras[index]);
    this.invalidate();
    return true;
  }

  /** Cut to a camera of the open file by name. @returns {boolean} whether there is one of that name */
  useCamera(name) {
    const info = this.scene.info;
    if (!info || !this.flycam.useCamera(info.cameras, name)) return false;
    this.invalidate();
    return true;
  }

  /** Resolves when the work submitted so far is done on the GPU. */
  whenIdle() { return this.device.queue.onSubmittedWorkDone(); }

  /**
   * Resolves when the picture is final, for a still: the mode asked for is shown and has drawn its first frame (this call draws the
   * frame that makes the switch once the renderer is ready), then frames are drawn while `progress()` is below 1, the textures
   * (`textureStore.whenLoaded()`, when it has one) have arrived, and the GPU has the last frame. Nothing draws after it unless something changes.
   * It gives up when the device is lost or the frame disposed, and throws when it takes longer than `timeoutMs` of the frame's clock.
   * @param {{ timeoutMs?: number }} [o]
   */
  async settled({ timeoutMs = 60000 } = {}) {
    const t0 = this.now();
    const over = () => {
      if (this.now() - t0 > timeoutMs) throw new Error(`settled: the picture was not final after ${timeoutMs} ms (mode ${this._pending ? `${this._pending.name} not shown` : this.rendererName}, progress ${this._progress()})`);
    };
    const gone = () => this.disposed || this.deviceLost || !this.target;
    // (`renderFrame()` here is outside the in-flight cap and leaves the dirty flag set, so a loop that runs meanwhile may draw one more frame: harmless)
    const incomplete = () => !isBroken('settled-ignores-progress') && this._progress() < 1; // planted break: the first picture is taken as final
    for (;;) {
      // the mode asked for: its renderer is made and sized, says it is ready, and a frame shows it
      while (this._pending && !gone()) {
        const p = this._pending;
        const e = this._entries.get(p.name);
        try { await this._initEntry(e); } catch { if (this._pending === p) this._cancelPending(false); break; } // a renderer that cannot be made ends the switch
        if (this._pending !== p) continue;
        this._sizeEntry(e);
        if (this._isReady(e) && !this.loading) this.renderFrame();
        else { over(); await new Promise((r) => setTimeout(r, 4)); }
      }
      if (this._modeFirst) await this._modeFirst.promise;
      // a renderer that is not complete is drawn until it is
      while (incomplete() && !gone() && !this.loading) {
        over();
        this.renderFrame();
        await this.whenIdle();
      }
      if (this.textureStore.whenLoaded) await this.textureStore.whenLoaded();
      if (gone() || (!this._pending && !incomplete())) break; // the textures may have changed what is left to do
      over();
      await new Promise((r) => setTimeout(r, 4)); // a load is running, or something changed meanwhile: look again shortly
    }
    await this.whenIdle();
  }

  stats() {
    const cs = this.culler.stats;
    return {
      frames: this.frames,
      cpuMs: this.cpuMs,
      cpuAvgMs: this.cpuAvgMs,
      inFlight: this._inFlight,
      gpuMs: this.timing ? this.timing.latest : null,
      // phase1 and phase2: drawn before and after the pyramid (phase2 is 0 without occlusion); visible: after the occlusion test
      clusters: { total: this.scene.numWork, inFrustum: cs.inFrustum, drawn: cs.drawn, phase1: cs.phase1, phase2: cs.phase2, visible: cs.visible },
      occlusion: this.culler.occ !== null,
      gpuBytes: this.mem ? this.mem.bytes : null,
      load: this.loadPhases,
      viewMode: this.rendererName,
      preparing: this._preparing,
      scene: this.scene.info,
      fly: {
        mode: this.flycam.mode,
        speed: this.flycam.baseSpeed(),
        fast: this.flycam.fast,
        eyeAboveGround: this.flycam.eyeAboveGround(),
      },
      probe: this.probe ? this.probe.stats() : null,
    };
  }

  dispose() {
    this.disposed = true;
    if (!isBroken('frame-dispose-keeps-running')) this.stop(); // planted break: the loop is left to run
    if (this.probe) this.probe.dispose();
    this._cancelPending(false);
    if (this._staleTimer !== null) { clearTimeout(this._staleTimer); this._staleTimer = null; }
    for (const made of [...this._made]) made.dispose();
    for (const e of this._entries.values()) if (e.inited && !e.failed) { e.renderer.dispose(); e.inited = false; } // one still being made is disposed when its init ends (`_initEntry`)
    this._listeners = [];
    this._passes = [];
    this.textureStore.dispose();
    this.culler.dispose();
    this.scene.dispose();
    this.frameBuffer.destroy();
    if (this.textures.msaa) this.textures.msaa.destroy();
    if (this.textures.depth) this.textures.depth.destroy();
    this.textures = { msaa: null, depth: null, key: '' };
  }
}
