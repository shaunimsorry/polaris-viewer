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

// The sun's shadows of the Lit renderer (job J5; view modes design, sections 3.4 and 8.3). The object `createShadows()` returns is what
// `render/lit/index.js` calls, in these places and no others:
//
//   init(ctx)         at the start of Lit's `init`, before its first await: the Cullers, pipeline, sampler and maps are made here and Lit waits for them
//   encode(f)         from Lit's `prepare(f)`, before the view's cull 1: the maps that need it are drawn into `f.encoder`
//   layoutEntries()   the `GPUBindGroupLayoutEntry`s of group 2 of the main pass, bindings 3 to 6 (`shadowlookup.wgsl` declares the same)
//   resources(f)      the `GPUBindGroupEntry`s for them: the uniform, the near map, the array of the others, the comparison sampler
//   progress()        below 1 while a map that is owed has not been drawn (the frame is drawn once more)
//   dispose()
//
// The maps (design 3.4): three cascades C0, C1, C2 that follow the camera (needed half sizes 5, 30 and 150 m, each rendered as a box of 1.5 times that, so the
// camera may move by half the needed size before one is drawn again), and a static map of the whole scene (its core box). C0 is a `depth32float` texture of
// its own, the others are the layers of one array; the sides are the look's `shadowSize` (C0) and `shadowSizeOthers`: 2048 x 2048 each by default, 67.1 MB
// together (the 4096 option of the nearest cascade is the design's fallback and costs 4 x 16.8 MB more).
//
// Each map has a Culler of its own from `ctx.makeCuller` (role `shadow0` to `shadow3`, no occlusion, an own frame uniform: the view's occlusion history is
// never touched), culled against the box of the map's own view (`sunview.js`), so a caster outside the camera's view casts. The Cullers follow the reload
// swap by themselves (the frame makes one for the new scene beside the old one and promotes it at the swap); what this file keeps is the maps' contents,
// and a map is used only for the scene, sun direction and map sizes it was drawn for.
//
// Caching. A map is drawn again when (1) it was never drawn, or for another scene (`revisions.scene`: a reload swap or a new file), another sun direction
// or other sizes; (2) the visibility changed (`revisions.visibility`: a node hidden or shown; a selection bumps no revision and draws nothing); (3) for a
// cascade, the camera left its margin (the sphere of the needed size round the eye is no longer inside the box). A map that is stale only by (2) or (3) is still
// used meanwhile (a hidden caster's shadow stays for the frames it takes to draw the maps again; the cascade's box still holds most of the view). One that is stale by
// (1) is not used: the lookup skips it, the sun is unshadowed there, until the new map exists (a reload never shows the old file's shadows).
// A frame has a budget of draws (`SHADOW_COST_MS`: what each map costs on the weakest GPU measured, scaled down for a scene with fewer work items than
// `SHADOW_REF_WORK`; `SHADOW_BUDGET_MS`): the maps that are owed are drawn in the order C0, C1, C2, static while they fit, at least one per frame. A small scene has
// every map in its first frame; a large scene on the weakest GPU takes three frames after a reload (C0 and C1, C2, the static map) and `progress()` stays below 1
// meanwhile, so a still waits for it.
//
// The sun drag (the lead's decision D10): while `look.sunMoving` the near cascades C0 and C1 follow the sun; C2 and the static map are drawn once it is released
// (the release is a change of the look and draws the frame that draws them; they are not owed meanwhile, so the loop idles while the slider is held still).
// Meanwhile their old picture, made for another sun, is not used.
//
// The depth passes draw through one helper, `drawDepth`, non-indexed for now: vertex reuse (VR3) will switch it to the indexed draws of `culler.draws(1).index`,
// which are stamped when `draws()` is called, so the helper calls it when it records the draw and not before.

import { composeShader } from '../../core/shadertext.js';
import { isBroken } from '../../core/testhooks.js';
import { TERMS, fullLook, termsOf } from '../../core/look.js';
import { CASCADE_NEEDED, fitCascade, fitStatic, sunBasis } from './sunview.js';

/** The format of the maps. */
export const SHADOW_FORMAT = 'depth32float';

/** The bindings of group 2 of the main pass that the lookup uses (Lit's own is 30). */
export const SHADOW_BINDINGS = Object.freeze({ uniform: 3, near: 4, far: 5, sampler: 6 });

/** The number of maps: C0, C1, C2 and the static map. */
export const SHADOW_MAPS = 4;

/** The bytes of the lookup's uniform: four maps of five vec4, the bias vec4 and the vec4 of the far maps' offset and the test switches (`ShadowUniform` in shadowlookup.wgsl). */
export const SHADOW_UNIFORM_BYTES = (SHADOW_MAPS * 20 + 8) * 4;

/**
 * What drawing each map costs (ms, cull and depth pass) on the weakest GPU measured (the built-in one of a laptop, a street view of a large real file: the worst of its views), the number of
 * work items of a scene of that size, and what a frame may spend. A scene with fewer work items costs proportionally less (the cost is scaled by work items over `SHADOW_REF_WORK`, at
 * most 1), so a small scene has all its maps in its first frame.
 */
export const SHADOW_COST_MS = Object.freeze([3, 4, 20, 58]);
export const SHADOW_REF_WORK = 50000;
export const SHADOW_BUDGET_MS = 8;

/**
 * The bias of the lookup (`ShadowUniform.bias`, shadowlookup.wgsl): the normal offset in texels (times the sine of the angle between the normal and the sun),
 * the share of the surface's tilt over half a texel that the depth bias covers (the taps compare at the tilted plane's own depth, so only the tilt inside the
 * bilinear footprint is left), a constant bias in texels, and the largest tilt taken. The 20 mm step's caster is 3.6 texels of C0 nearer the light than the
 * ground behind it at the default sun: the whole bias stays well under that (test `shadow-bias-too-big`). `normalOffsetFar` is the normal offset of C2 and of the
 * static map: their texel is 0.22 m and up to 0.9 m, so the light gap at a wall's foot (the offset times the sine of the angle) has to be smaller in texels
 * (test `shadow-far-wall-foot-gap`). The offset and the plane are those of the face (the lookup takes the face's normal from the derivatives of the position:
 * the shading normal of a smooth low-poly surface is not the plane of its face), so a smooth sphere has no bands near its terminator (test `shadow-bias-uses-shading-normal`).
 */
export const SHADOW_BIAS = Object.freeze({ normalOffset: 0.75, slope: 1.0, constant: 0.3, maxTan: 8, normalOffsetFar: 0.4 });

/**
 * The WGSL texts of the hook spy of tests/lit.test.js: `real` (what the renderer compiles) with the `stubs` of the three hook-owned files (the text each had before its job
 * replaced it) in place of the real ones, so that the spy's own bindings are the only ones in the layouts and no later change of a lookup breaks that test. Planted break
 * `lit-spy-real-wgsl`: the real texts (the spy's layout then does not fit the shader and Lit is not shown). It lives here because a break must be checked by code under src/.
 */
export function spyShaderTexts(real, stubs) {
  return isBroken('lit-spy-real-wgsl') ? { ...real } : { ...real, ...stubs };
}

const SECTIONS = ['types', 'frame', 'pool', 'pull', 'bindings', 'vertex'];
const DISTANCE_LIMIT = [...CASCADE_NEEDED, 0]; // the view distance up to which each map is used; the static map has no limit

/**
 * @param {{ budgetMs?: number, refWork?: number }} [options] `budgetMs`: what a frame may spend (`SHADOW_BUDGET_MS`); `refWork`: the work items at which a map costs `SHADOW_COST_MS` (`SHADOW_REF_WORK`;
 *   a test that wants the maps drawn over several frames gives 1, one that wants them in a frame a larger budget)
 * @returns {{ init: Function, encode: Function, layoutEntries: () => object[], resources: (f: object) => object[], progress: () => number, dispose: Function, debug: () => object }}
 */
export function createShadows(options = {}) {
  const budget = options.budgetMs ?? SHADOW_BUDGET_MS;
  const refWork = options.refWork ?? SHADOW_REF_WORK;
  let ctx = null;
  let makers = []; // [map]: the made Culler of the map
  let pipeline = null;
  let listLayout = null;
  let sampler = null;
  let uniform = null;
  let textures = null; // { near, far, nearSize, farSize, nearView, farView, layerViews: [4] }
  let lists = []; // [map]: { buffers: [3], groups, lists, cap }: the bucket uniforms and the bind groups of the lists of the map's Culler
  let readyWait = null;
  let owed = 0; // maps that need a draw and did not get one in the last frame
  let disposed = false;
  const data = new Float32Array(SHADOW_UNIFORM_BYTES / 4);
  // what each map holds: drawn for this scene, sun direction, visibility and selection revision, side (see the top of the file)
  const maps = Array.from({ length: SHADOW_MAPS }, () => ({ drawn: false, view: null, scene: -1, sun: '', vis: -1, sel: -1, side: 0, draws: 0 }));
  const stats = { frames: 0, redraws: new Array(SHADOW_MAPS).fill(0), lastDrawn: [], lastOwed: 0 };

  /** The sides (texels) of the near map and of the others, from the look, within what the device allows. */
  function sidesOf(look) {
    const max = ctx.device.limits.maxTextureDimension2D;
    const clamp = (v) => Math.max(64, Math.min(max, Math.round(v) || 2048));
    return [clamp(look.shadowSize), clamp(look.shadowSizeOthers)];
  }

  /** The maps' textures for sides [near, others]: made again (and every map forgotten) when a side changed. */
  function ensureTextures(sides) {
    if (textures && textures.nearSize === sides[0] && textures.farSize === sides[1]) return;
    const dev = ctx.device;
    const old = textures ? { nearView: textures.nearView, farView: textures.farView } : null;
    if (textures) { textures.near.destroy(); textures.far.destroy(); }
    const usage = GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING;
    const near = dev.createTexture({ label: 'shadow map C0', size: [sides[0], sides[0]], format: SHADOW_FORMAT, usage });
    const far = dev.createTexture({ label: 'shadow maps C1, C2, static', size: [sides[1], sides[1], 3], format: SHADOW_FORMAT, usage });
    textures = {
      near,
      far,
      nearSize: sides[0],
      farSize: sides[1],
      nearView: near.createView(),
      farView: far.createView({ dimension: '2d-array' }),
      layerViews: [near.createView(), ...[0, 1, 2].map((k) => far.createView({ dimension: '2d', baseArrayLayer: k, arrayLayerCount: 1 }))],
    };
    for (const m of maps) { m.drawn = false; m.view = null; }
    textures.old = isBroken('shadow-rebind-forgotten') ? old : null; // (that planted break hands these out again)
    // each map is cleared once when it is made, so that the driver commits the memory now and not in the first frame that draws it
    const enc = dev.createCommandEncoder({ label: 'shadow clear maps' });
    for (const view of textures.layerViews) {
      enc.beginRenderPass({ colorAttachments: [], depthStencilAttachment: { view, depthClearValue: 1, depthLoadOp: 'clear', depthStoreOp: 'store' } }).end();
    }
    dev.queue.submit([enc.finish()]);
  }

  async function init(c) {
    ctx = c;
    const dev = c.device;
    // before the first await: the Cullers follow the frame's loads and swaps from here on
    makers = Array.from({ length: SHADOW_MAPS }, (_, i) => c.makeCuller({ role: `shadow${i}`, occlusion: false }));
    lists = makers.map(() => ({ buffers: [0, 1, 2].map((b) => dev.createBuffer({ label: `shadow bucket ${b}`, size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST })), groups: null, lists: null, cap: 0 }));
    listLayout = dev.createBindGroupLayout({
      label: 'shadow lists',
      entries: [
        { binding: 0, visibility: GPUShaderStage.VERTEX, buffer: { type: 'read-only-storage' } },
        { binding: 1, visibility: GPUShaderStage.VERTEX, buffer: { type: 'uniform' } },
      ],
    });
    sampler = dev.createSampler({ label: 'shadow compare', compare: 'less-equal', magFilter: 'linear', minFilter: 'linear' });
    uniform = dev.createBuffer({ label: 'shadow uniform', size: SHADOW_UNIFORM_BYTES, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    ensureTextures(sidesOf(fullLook({})));
    const module = dev.createShaderModule({ label: 'shadow depth', code: composeShader(c.shaders.scene, SECTIONS, { pages: c.pages, extra: c.shaders.shadow }) });
    const made = dev.createRenderPipelineAsync({
      label: 'shadow depth',
      layout: dev.createPipelineLayout({ bindGroupLayouts: [c.sceneLayout, c.frameLayout, listLayout] }),
      vertex: { module, entryPoint: 'vs' },
      primitive: { topology: 'triangle-list', cullMode: isBroken('shadow-caster-backface-culled') ? 'back' : 'none' }, // no face culling: a single-sided wall must not let the sun through its back (planted break: a card that faces away from the sun casts nothing)
      depthStencil: { format: SHADOW_FORMAT, depthWriteEnabled: true, depthCompare: 'less' },
    });
    pipeline = await made;
    await Promise.all(makers.map((m) => m.ready));
  }

  /** The lookup's bind group entries for group 2 of the main pass. */
  function layoutEntries() {
    const F = GPUShaderStage.FRAGMENT;
    return [
      { binding: SHADOW_BINDINGS.uniform, visibility: F, buffer: { type: 'uniform' } },
      { binding: SHADOW_BINDINGS.near, visibility: F, texture: { sampleType: 'depth', viewDimension: '2d' } },
      { binding: SHADOW_BINDINGS.far, visibility: F, texture: { sampleType: 'depth', viewDimension: '2d-array' } },
      { binding: SHADOW_BINDINGS.sampler, visibility: F, sampler: { type: 'comparison' } },
    ];
  }

  function resources() {
    const views = textures.old || textures; // planted break `shadow-rebind-forgotten` (see ensureTextures): after a change of the sides Lit is handed the views of the textures that were destroyed
    return [
      { binding: SHADOW_BINDINGS.uniform, resource: { buffer: uniform } },
      { binding: SHADOW_BINDINGS.near, resource: views.nearView },
      { binding: SHADOW_BINDINGS.far, resource: views.farView },
      { binding: SHADOW_BINDINGS.sampler, resource: sampler },
    ];
  }

  /** The bind groups (one per raster bucket) of the lists the Culler of map `i` wrote; made again when the Culler replaced its buffers. */
  function listGroups(i, draws) {
    const l = lists[i];
    if (l.groups && l.lists === draws.lists && l.cap === draws.listCap) return l.groups;
    l.groups = l.buffers.map((buffer, b) => {
      ctx.device.queue.writeBuffer(buffer, 0, new Uint32Array([b * draws.listCap, 0, 0, 0]));
      return ctx.device.createBindGroup({ label: `shadow lists ${b} of map ${i}`, layout: listLayout, entries: [{ binding: 0, resource: { buffer: draws.lists } }, { binding: 1, resource: { buffer } }] });
    });
    l.lists = draws.lists;
    l.cap = draws.listCap;
    return l.groups;
  }

  /**
   * The one place where the shadow passes draw: one indirect draw of each raster bucket from the lists of the map's Culler (phase 1, the only phase of a
   * Culler without occlusion), all with the one pipeline (no face culling). Vertex reuse (VR3) will draw `draws.index` here instead; `draws()` is called now,
   * when the draw is recorded, because the stamp of the index stream is read then.
   */
  function drawDepth(pass, i, culler) {
    const draws = culler.draws(1);
    const groups = listGroups(i, draws);
    pass.setPipeline(pipeline);
    for (let b = 0; b < 3; b++) {
      pass.setBindGroup(2, groups[b]);
      pass.drawIndirect(draws.args, b * 16);
    }
  }

  /** The planes of the camera's view as the cull of `view` takes them (planted break `shadow-cull-uses-view-frustum`): the same view matrix, the camera's planes moved to the light's eye. */
  function cameraCull(view, f) {
    return {
      eye: view.eye,
      near: 0,
      projection: () => view.projection(),
      frustumPlanes: (aspect) => {
        const planes = f.camera.frustumPlanes(aspect);
        const out = new Float32Array(planes);
        for (let k = 0; k < 5; k++) {
          const n = [planes[k * 4], planes[k * 4 + 1], planes[k * 4 + 2]];
          out[k * 4 + 3] = planes[k * 4 + 3] + n[0] * (view.eye[0] - f.camera.eye[0]) + n[1] * (view.eye[1] - f.camera.eye[1]) + n[2] * (view.eye[2] - f.camera.eye[2]);
        }
        return out;
      },
    };
  }

  /** Cull for the box of `view` and draw map `i`. */
  function drawMap(f, i, view) {
    const made = makers[i];
    const enc = f.encoder;
    const scene = ctx.scene();
    const cull = { scene, frameGroup: made.frameGroup, timing: f.timing };
    made.write(isBroken('shadow-cull-uses-view-frustum') ? cameraCull(view, f) : view, f.look, { width: 1, height: 1 });
    let culler = made.culler;
    if (isBroken('shadow-shares-view-culler')) { // planted break: the view's own Culler culls the map, and its occlusion history is rewritten with the sun's view
      culler = f.culler;
      if (culler.twoPhase) { culler.encodeFirst(enc, cull); culler.encodeSecond(enc, cull); } else culler.encode(enc, cull);
    } else {
      culler.encode(enc, cull);
    }
    const timed = f.timing && f.timing.writes(`shadow${i}.draw`, 'both');
    const pass = enc.beginRenderPass({
      label: `shadow map ${i}`,
      colorAttachments: [],
      depthStencilAttachment: { view: textures.layerViews[i], depthClearValue: 1, depthLoadOp: 'clear', depthStoreOp: 'store' },
      ...(timed ? { timestampWrites: timed } : {}),
    });
    pass.setBindGroup(0, f.sceneGroup);
    pass.setBindGroup(1, made.frameGroup);
    drawDepth(pass, i, culler);
    pass.end();
  }

  /** Is the Culler of map `i` made for the scene shown, with its buffers? */
  function cullerReady(i) {
    const c = makers[i].culler;
    return Boolean(c && c.buf && c.pipelines);
  }

  function writeUniform(eye, usable) {
    data.fill(0);
    maps.forEach((m, i) => { if (m.view) data.set(m.view.uniform(eye, DISTANCE_LIMIT[i], usable[i]), i * 20); });
    const k = isBroken('shadow-bias-too-big') ? 12 : isBroken('shadow-bias-missing') ? 0 : 1; // planted breaks: the offsets are twelve times what they are (a 20 mm step's shadow is gone), or none (the lit ground shades itself)
    data.set([SHADOW_BIAS.normalOffset * k, SHADOW_BIAS.slope * k, SHADOW_BIAS.constant * k, SHADOW_BIAS.maxTan], SHADOW_MAPS * 20);
    // x: the normal offset of C2 and the static map; y: 1 takes the bias from the shading normal (planted break `shadow-bias-uses-shading-normal`); z: 1 gives the next map no share of what a fading one leaves (planted break `shadow-blend-drops-weight`)
    data.set([SHADOW_BIAS.normalOffsetFar * k, isBroken('shadow-bias-uses-shading-normal') ? 1 : 0, isBroken('shadow-blend-drops-weight') ? 1 : 0, 0], SHADOW_MAPS * 20 + 4);
    ctx.device.queue.writeBuffer(uniform, 0, data);
  }

  function encode(f) {
    if (disposed || !ctx) return;
    stats.frames++;
    stats.lastDrawn = [];
    const look = fullLook(f.look);
    const eye = f.camera.eye;
    const none = [false, false, false, false];
    const scene = ctx.scene();
    const box = scene && scene.info ? scene.info.box : null;
    const wanted = (termsOf(f.toggles, look.terms) & TERMS.shadows) !== 0 && look.sunLux > 0 && Boolean(box) && makers[0].culler !== null && makers[0].culler.numWork > 0;
    if (!wanted) { owed = 0; stats.lastOwed = 0; writeUniform(eye, none); return; }
    if (!makers.every((m, i) => cullerReady(i))) { // a Culler that is still being made: nothing to draw yet, every map is owed (a still must not be taken without shadows), and the frame is drawn again when it is there
      owed = isBroken('shadow-settled-before-ready') ? 0 : SHADOW_MAPS; // planted break: nothing is owed, progress is 1 and a still is taken
      stats.lastOwed = owed;
      writeUniform(eye, none);
      if (!readyWait) readyWait = Promise.all(makers.map((m) => m.ready)).then(() => { readyWait = null; if (!disposed) ctx.invalidate(); }, () => { readyWait = null; });
      return;
    }
    const sides = sidesOf(look);
    ensureTextures(sides);
    const basis = sunBasis(look.sunDirection);
    const whole = box.all || box; // the scene's whole box (the core box is the part where most of it is)
    const rev = f.revisions;
    const sun = look.sunDirection.join(',');
    const sideOf = (i) => sides[i === 0 ? 0 : 1];
    const usable = maps.map((m, i) => m.drawn && (isBroken('shadow-stale-after-reload') || m.scene === rev.scene) && m.sun === sun && m.side === sideOf(i));
    const needs = maps.map((m, i) => {
      if (i === 3 && isBroken('shadow-static-map-missing')) return false; // planted break: the static map is never drawn
      if (i === 1 && isBroken('shadow-c1-missing')) return false; // planted break: C1 is never drawn
      if (!usable[i]) return true;
      if (!isBroken('shadow-ignores-hidden') && m.vis !== rev.visibility) return true;
      if (isBroken('shadow-redraw-on-select') && m.sel !== rev.selection) return true; // planted break: a selection counts as a change of what the maps hold
      return i < 3 && !isBroken('shadow-cache-never-updates') && !m.view.holds(eye, CASCADE_NEEDED[i]); // planted break: a cascade is never drawn again for the camera's move
    });
    const dragging = look.sunMoving === true && !isBroken('shadow-static-on-drag'); // planted break: the far maps are drawn while the slider moves
    let spent = 0;
    let missed = 0;
    for (let i = 0; i < SHADOW_MAPS; i++) {
      if (!needs[i]) continue;
      const cost = SHADOW_COST_MS[i] * Math.min(1, makers[0].culler.numWork / refWork);
      if (dragging && i >= 2) { // held back while the slider is held: not owed (the release is a change of the look, which draws the frame that draws them; owing them would draw a full frame at every refresh while the slider is held still)
        if (isBroken('shadow-drag-spins')) missed++; // planted break: they are owed
        continue;
      }
      if (spent > 0 && spent + cost > budget) { missed++; continue; }
      const view = i < 3 ? fitCascade(basis, eye, CASCADE_NEEDED[i], sideOf(i), whole) : fitStatic(basis, box, sideOf(i), whole);
      drawMap(f, i, view);
      spent += cost;
      Object.assign(maps[i], { drawn: true, view, scene: rev.scene, sun, vis: rev.visibility, sel: rev.selection, side: sideOf(i) });
      maps[i].draws++;
      stats.redraws[i]++;
      stats.lastDrawn.push(i);
      usable[i] = true;
    }
    owed = missed;
    stats.lastOwed = missed;
    writeUniform(eye, usable);
  }

  return {
    init,
    encode,
    layoutEntries,
    resources,
    progress: () => (owed === 0 ? 1 : 1 - Math.min(owed, SHADOW_MAPS) / (SHADOW_MAPS + 1)),
    dispose() {
      disposed = true;
      if (textures) { textures.near.destroy(); textures.far.destroy(); textures = null; }
      if (uniform) uniform.destroy();
      for (const l of lists) for (const b of l.buffers) b.destroy();
      for (const m of makers) m.dispose();
      uniform = null;
      lists = [];
      makers = [];
    },
    /** What a test or a report wants to know: the draws of each map, the maps drawn in the last frame, the bytes of the maps, and the textures. */
    debug: () => ({
      frames: stats.frames,
      redraws: [...stats.redraws],
      lastDrawn: [...stats.lastDrawn],
      owed: stats.lastOwed,
      bytes: textures ? textures.nearSize ** 2 * 4 + textures.farSize ** 2 * 4 * 3 : 0,
      sides: textures ? [textures.nearSize, textures.farSize] : [0, 0],
      maps: maps.map((m) => ({ drawn: m.drawn, draws: m.draws, scene: m.scene, view: m.view ? { half: m.view.half, texel: m.view.texel, cx: m.view.cx, cy: m.view.cy, range: m.view.range } : null })),
      textures: textures ? { near: textures.near, far: textures.far } : null,
    }),
  };
}
