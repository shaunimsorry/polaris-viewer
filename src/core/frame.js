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
import { Camera, DEFAULT_LOOK, FRAME_UNIFORM_BYTES, backgroundColour, depthConvention, packFrame } from './camera.js';
import { isBroken } from './testhooks.js';

/** The passes the timestamp ring times, in this order (`new TimestampRing(device, TIMED_PASSES)`). */
export const TIMED_PASSES = ['cull', 'draw', 'pyramid0', 'pyramid', 'cull2', 'draw2'];

/**
 * @param {object} opts
 * @param {GPUDevice} opts.device
 * @param {{ scene: string, bounds: string, cull: string, occlusion: string, pyramid: string, flat: string }} opts.shaders WGSL texts
 * @param {string} opts.format colour format of the target
 * @param {{ [name: string]: () => object }} opts.renderers renderer factories; the first is active
 * @param {number} [opts.msaa] 4 by default
 * @param {boolean} [opts.occlusion] two-phase culling against a depth pyramid; true by default
 * @param {object} [opts.timing] timestamp ring (src/platform/gpu.js) over TIMED_PASSES, or null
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
    this.mem = opts.mem || null;
    this.factories = opts.renderers;
    this.look = { ...DEFAULT_LOOK };
    this.camera = new Camera();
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
    this.culler.configure(0);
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
    this.culler.configure(0);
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
      this.culler.configure(this.scene.numWork);
      this.renderer.sceneChanged({ structure: true });
      this.camera.startView({ cameras: info.cameras, box: info.box }, this.aspect);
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
    dev.queue.onSubmittedWorkDone().then(release, () => {});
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
    if (!this.scheduler || this.tickId !== null) return;
    this.tickId = this.scheduler.request(() => this._tick());
  }

  _tick() {
    this.tickId = null;
    if (!this.target || this.loading) return; // a load ends with `invalidate`
    const before = this.lastRendered;
    this.renderFrame();
    // keep going while the camera moves: it changed since the previous picture
    if (before !== this.camera.revision) this.invalidate();
  }

  /** Resolves when the work submitted so far is done on the GPU. */
  whenIdle() { return this.device.queue.onSubmittedWorkDone(); }

  stats() {
    const cs = this.culler.stats;
    return {
      frames: this.frames,
      cpuMs: this.cpuMs,
      cpuAvgMs: this.cpuAvgMs,
      gpuMs: this.timing ? this.timing.latest : null,
      // phase1 and phase2: drawn before and after the pyramid (phase2 is 0 without occlusion); visible: after the occlusion test
      clusters: { total: this.scene.numWork, inFrustum: cs.inFrustum, drawn: cs.drawn, phase1: cs.phase1, phase2: cs.phase2, visible: cs.visible },
      occlusion: this.culler.occ !== null,
      gpuBytes: this.mem ? this.mem.bytes : null,
      load: this.loadPhases,
      scene: this.scene.info,
    };
  }

  dispose() {
    this.stop();
    this.renderer.dispose();
    this.culler.dispose();
    this.scene.dispose();
    this.frameBuffer.destroy();
    if (this.textures.msaa) this.textures.msaa.destroy();
    if (this.textures.depth) this.textures.depth.destroy();
    this.textures = { msaa: null, depth: null, key: '' };
  }
}
