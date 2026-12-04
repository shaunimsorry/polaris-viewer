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
//   const frame = await createFrame({ device, shaders, format, renderers: { flat: createFlatRenderer } });
//   frame.setTarget({ width, height, view: () => textureView });   // where the picture goes
//   await frame.load(model, bin);          // a loaded GLB (src/core/gltf.js loadGlb with readBin)
//   frame.renderFrame();                   // one picture, now
//   frame.start(scheduler);                // render on demand: `invalidate()` draws once more;
//                                          // while the camera moves it keeps drawing
//
// This module touches no browser service. The scheduler is given by the page:
// { request(fn) -> id, cancel(id) }, for example requestAnimationFrame and cancelAnimationFrame.

import { Scene } from './scene.js';
import { Culler } from './cull.js';
import { warmupModel } from './warm.js';
import { Probe } from './probe.js';
import { FlyCam } from './flycam.js';
import { Camera, DEFAULT_LOOK, FRAME_UNIFORM_BYTES, backgroundColour, depthConvention, packFrame } from './camera.js';
import { isBroken } from './testhooks.js';
import { FRAME_STALL_MS, MAX_FRAME_STALL_MS, MAX_FRAMES_IN_FLIGHT } from './limits.js';

/** The passes the timestamp ring times, in this order (`new TimestampRing(device, TIMED_PASSES)`). */
export const TIMED_PASSES = ['cull', 'draw', 'pyramid0', 'pyramid', 'cull2', 'draw2'];

/**
 * @param {object} opts
 * @param {GPUDevice} opts.device
 * @param {{ scene: string, bounds: string, cull: string, occlusion: string, pyramid: string, probe: string, flat: string }} opts.shaders WGSL texts
 * @param {string} opts.format colour format of the target
 * @param {{ [name: string]: () => object }} opts.renderers renderer factories; the first is active
 * @param {number} [opts.msaa] 4 by default
 * @param {boolean} [opts.occlusion] two-phase culling against a depth pyramid; true by default
 * @param {object} [opts.timing] timestamp ring (src/platform/gpu.js) over TIMED_PASSES, or null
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
  }

  /** Learn when the device is lost (its `lost` promise settles); a stand-in without one is never lost. */
  _watchLoss(lost) {
    if (lost && typeof lost.then === 'function') lost.then(() => { this.deviceLost = true; }, () => { this.deviceLost = true; });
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
    this.renderer = this.factories[this.rendererName]();
    await Promise.all([
      this.scene.init(),
      this.culler.init(this.scene, this.frameLayout),
      this.renderer.init({
        device: dev,
        sceneLayout: this.scene.renderLayout,
        frameLayout: this.frameLayout,
        colorFormat: this.format,
        depth: this.depth,
        msaa: this.msaa,
        shaders: this.shaders,
        pages: this.scene.pages,
      }),
    ]);
    this.culler.configure(0);
    this._uniform = new ArrayBuffer(FRAME_UNIFORM_BYTES);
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
    await this.load(model, bin);
    this.renderFrame();
    await this.whenIdle();
    this.scene.reset();
    this._configureCullers(0);
  }

  /** The cull buffers of the view and, when it exists, of the ground probe, for `numWork` work items. */
  _configureCullers(numWork) {
    this.culler.configure(numWork);
    if (this.probe) this.probe.configure(numWork);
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

  /** Throw away the loaded file: tables, pool and the cull's buffers. Safe at any time. */
  _clearScene() {
    if (isBroken('load-reset-skipped')) return;
    this.scene.reset();
    this._configureCullers(0);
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
      this._configureCullers(this.scene.numWork);
      this.renderer.sceneChanged({ structure: true });
      this.flycam.home({ cameras: info.cameras, box: info.box }, this.aspect);
      this.loadPhases = phases;
      await dev.queue.onSubmittedWorkDone();
    } catch (e) {
      failure = e;
    }
    const gpuError = await this._popLoadScopes();
    this.loading = false;
    if (failure || gpuError) {
      this._clearScene();
      this.invalidate();
      if (!gpuError) throw failure;
      const text = (failure && failure.message) || '';
      throw new Error(failure ? `${text} (GPU error: ${gpuError})` : `The GPU reported an error while the file was loaded: ${gpuError}`);
    }
    this.invalidate();
    return info;
  }

  /** Pop the two scopes pushed by `_load`; the text of the first GPU error among them, or ''. */
  async _popLoadScopes() {
    let text = '';
    for (let i = 0; i < 2; i++) {
      try {
        const err = await this.device.popErrorScope();
        if (err && !text) text = err.message || String(err);
      } catch { /* the device is gone: its loss is reported on its own */ }
    }
    return isBroken('load-gpu-errors-ignored') ? '' : text;
  }

  _ensureTargets() {
    const { width, height } = this.size;
    const key = `${width}x${height}`;
    if (this.textures.key === key) return;
    if (this.textures.msaa) this.textures.msaa.destroy();
    if (this.textures.depth) this.textures.depth.destroy();
    const usage = GPUTextureUsage.RENDER_ATTACHMENT;
    this.textures = {
      key,
      msaa: this.msaa > 1 ? this.device.createTexture({ label: 'colour msaa', size: [width, height], format: this.format, sampleCount: this.msaa, usage }) : null,
      // the depth is read by the pyramid build (occlusion); without occlusion nothing reads it, and a
      // depth texture that cannot be sampled may keep the GPU's depth compression
      depth: this.device.createTexture({ label: 'depth', size: [width, height], format: this.depth.format, sampleCount: this.msaa, usage: this.occlusion ? usage | GPUTextureUsage.TEXTURE_BINDING : usage }),
    };
    this.textures.msaaView = this.textures.msaa ? this.textures.msaa.createView() : null;
    this.textures.depthView = this.textures.depth.createView();
    this.culler.resize(width, height, this.msaa, this.textures.depth); // a new pyramid, and no history
  }

  /** Draw one picture into the target. @returns {{ cpuMs: number }} */
  renderFrame() {
    if (!this.target) throw new Error('renderFrame: no target (call setTarget)');
    const t0 = performance.now();
    const dev = this.device;
    this._ensureTargets();
    this.scene.flush();
    packFrame(this.camera, this.look, this.size, this.culler.uniformInfo(), this._uniform);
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
      depthView: this.textures.depthView,
      depthClear: this.depth.clear,
      clearColour: { r: bg[0], g: bg[1], b: bg[2], a: 1 },
      sceneGroup: this.scene.renderBindGroup(),
      frameGroup: this.frameGroup,
      culler: this.culler,
      timing: this.timing,
    };
    if (this.culler.twoPhase) {
      // phase 1: what was visible last frame; the pyramid from its depth; phase 2: everything else that is visible now
      this.culler.encodeFirst(enc, cull);
      this.renderer.render({ ...draw, pass: 'first', draws: this.culler.draws(1) });
      this.culler.buildPyramid(enc, this.timing);
      this.culler.encodeSecond(enc, cull);
      this.renderer.render({ ...draw, pass: 'second', draws: this.culler.draws(2) });
    } else {
      this.culler.encode(enc, cull);
      this.renderer.render({ ...draw, pass: 'only', draws: this.culler.draws(1) });
    }
    if (t0 - this.culler.lastPoll > 250) { this.culler.lastPoll = t0; this.culler.pollStats(enc); }
    if (this.timing) this.timing.resolve(enc);
    dev.queue.submit([enc.finish()]);
    this.culler.afterSubmit();
    if (this.timing) this.timing.collect();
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
    if (this._dirty || moved || isBroken('frame-idle-redraws')) { // planted break: a tick draws even when nothing changed
      this._dirty = false;
      this.renderFrame();
    }
    // keep going while the camera moves, the eye height eases, a probe is owed, or a key is held
    const fc = this.flycam;
    const held = fc.mode !== 'orbit' && this.intents !== null && this.intents.active();
    if (moved || held || this._flyBusy()) this.wake();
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
    this.renderer.dispose();
    this.culler.dispose();
    this.scene.dispose();
    this.frameBuffer.destroy();
    if (this.textures.msaa) this.textures.msaa.destroy();
    if (this.textures.depth) this.textures.depth.destroy();
    this.textures = { msaa: null, depth: null, key: '' };
  }
}
