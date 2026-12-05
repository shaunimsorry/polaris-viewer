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

// Lit mode, part 1 (job J4; view modes design, sections 2, 3.3, 3.5, 3.6, 4, 8.3 and 13): the sun and the sky light on the material factors, the sky
// background, the height haze, an HDR main pass and a composite.
//   createLitRenderer(hooks?)   name 'lit'; `hooks` = { shadows, ao, materials }, each an object or a factory, the stubs of this folder by default
// Passes of a frame: [`prepare`: `shadows.encode`] -> the view's cull 1 -> draw 1 (HDR, multisampled, stored) -> pyramid -> cull 2 -> draw 2 (HDR;
// then the sky where nothing was drawn, then `materials.drawBlend`; resolved into the HDR target) -> [`finish`: `ao.encode`] -> composite (the HDR
// target to the picture: ambient occlusion on the sky share, the tone curve, the output transform, the wire overlay). What it draws is what Flat
// draws: the view's one Culler (no `cullOptions` of its own; the materials hook may give the routing bit), the same buckets, the same occlusion
// history, the same two-pass frame.
//
// The targets (view modes design 2.2): an rgba16float multisampled colour (118 MB at 2560 x 1440) and its resolve (29.5 MB). Both are made in `resize`,
// which the frame calls from its warm-up, one renderer per idle tick, and never at the switch: each is cleared once when it is made, so the driver
// zeroes the memory then. They are shared by every Lit-family renderer of a device (a pool, `acquireTargets`): the Material renderer that J7c adds
// as a second `createLitRenderer` adds no second set. The main pass writes `clamp(radiance * exposure, 0, 60000)` and, in alpha, the sky light's
// share (shading.wgsl `toHdr`), or in a frame with the wire overlay the coverage of its lines (lit.wgsl, composite.wgsl).
//
// The call sites of the stubs (section 8.3) are in `createLitRenderer`: `shadows.encode` in `prepare`, the group-2 entries and `shadowAt` in the
// main pass, `materials.bucketStates` (pipelines made at init), `materials.drawBlend` at the end of the last main pass, `ao.encode` in `finish`
// and `aoAt` in the composite, `ao.needsDepth` in `keepDepth`, and `progress()` = the smallest of the three hooks'. The layouts are made at init from
// what the hooks declare, so a hook that is filled in changes none of these files. Every draw of a bucket goes through `drawBucket`, the one place
// that would change if the draws became indexed: `drawBucket(bucket, phase)` draws the bucket from the lists of one phase of the cull (1: what was visible
// last frame, 2: the rest). A bucket state may name its entry point (`entryPoint`: `fs`, `fsMask`, `fsBlend`); a `blend` state is not drawn with the opaque
// buckets but by `materials.drawBlend(pass, f, drawBucket)` at the end of the last pass, where `drawBucket(b)` draws the bucket from both phases' lists
// (blend items that phase 1 found must be drawn too: the opaque draws that follow them in phase 2 would overwrite them otherwise).
//
// Per-scene state: none. The scene's tables reach the draw through `f.sceneGroup`, the lists through `f.draws`; the bind groups of the lists are made
// again whenever the cull replaced its buffers, so nothing here is rebuilt on 'reset' or 'swap' and the renderer subscribes to neither.
//
// The renderer interface: see src/render/flat/index.js, whose passes it shares. Register with `renderers: { flat, lit: createLitRenderer }` and give
// `loadShaders` the list `LIT_WGSL` (tests/lib/engine.js `makeFrame({ wgsl: [LIT_WGSL] })` does).

import { composeShader } from '../../core/shadertext.js';
import { isBroken } from '../../core/testhooks.js';
import { TERMS, fullLook, horizonOf, packLook, termsOf } from '../../core/look.js';
import { createShadows } from './shadows.js';
import { createAo } from './ao.js';
import { createMaterials } from './materials.js';

/** This renderer's own WGSL files, `{ name: absolute URL }`, for `loadShaders`. */
export const LIT_WGSL = {
  lit: new URL('./lit.wgsl', import.meta.url).href,
  sky: new URL('./sky.wgsl', import.meta.url).href,
  composite: new URL('./composite.wgsl', import.meta.url).href,
  shadow: new URL('./shadow.wgsl', import.meta.url).href,
  shadowlookup: new URL('./shadowlookup.wgsl', import.meta.url).href,
  ao: new URL('./ao.wgsl', import.meta.url).href,
  aoblur: new URL('./aoblur.wgsl', import.meta.url).href,
  aoread: new URL('./aoread.wgsl', import.meta.url).href,
  material: new URL('./material.wgsl', import.meta.url).href,
};

/** The format of the HDR targets (design 11: rgba16float; rg11b10ufloat + r8 stays a later memory option). */
export const HDR_FORMAT = 'rgba16float';

/** The width of a wire overlay line in pixels (the same as Wire mode's and Solid's: a shared edge; a silhouette edge shows half of it). */
export const LIT_WIRE_WIDTH_PX = 1.5;

/**
 * The blend state of a bucket that is blended (`blend: true` in its state; the entry point is then `fsBlend`): `fsBlend` writes premultiplied colour
 * and the surface's alpha, so the colour is added to what is behind it times one minus alpha; the target's alpha (the sky light's share) becomes what
 * is behind it times one minus alpha, the blended surface's own share is not stored.
 */
export const LIT_BLEND = Object.freeze({
  color: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add' },
  alpha: { srcFactor: 'zero', dstFactor: 'one-minus-src-alpha', operation: 'add' },
});

/** The binding in group 2 of the main pass that is Lit's own (the bits of the materials that have a metallicRoughnessTexture); the hooks' entries are below it. */
export const LIT_MR_BINDING = 30;

/** The bytes of the Lit uniform: the Look (144), the inverse view-projection (64), the eye (16), the size (16) and the sky constants (32): `LitUniform` in shading.wgsl. */
export const LIT_UNIFORM_BYTES = 272;

const MAIN_SECTIONS = ['types', 'frame', 'pool', 'pull', 'bindings', 'attrs', 'vertex'];

/** A line of lit.wgsl that belongs to one optional set: `// @wire` or `// @tex` at the end of the line, or followed by a colon (a note). */
const SET_MARK = /\/\/ @(wire|tex)(:|\s*$)/;

/** Text with `from` replaced by `to` (every occurrence); a planted break must change the text, so a `from` that is not there is an error. */
function patch(text, from, to) {
  if (!text.includes(from)) throw new Error(`planted break cannot find "${from}" in the shader text`);
  return text.split(from).join(to);
}

/**
 * The text of `look.wgsl` and `shading.wgsl` that every Lit module starts with, and that a test compiles in its own kernels: the planted breaks of the
 * shading functions are applied here, so a test that uses this text meets them.
 * @param {{ look: string, shading: string }} shaders the WGSL texts (`loadShaders`)
 */
export function shadingText(shaders) {
  let look = shaders.look;
  let shading = shaders.shading;
  if (isBroken('lit-term-mask-ignored')) look = patch(look, '(l.terms.x & bit) != 0u', 'true'); // planted break: every term is on, whatever the mask says
  if (isBroken('lit-brdf-missing-pi')) shading = patch(shading, 'const DIFFUSE_NORM: f32 = 0.3183098861837907;', 'const DIFFUSE_NORM: f32 = 1.0;'); // planted break: the Lambert term has no division by pi
  if (isBroken('lit-blender-calibration')) shading = patch(shading, 'let nl = max(dot(n, l.sun.xyz), 0.0);', 'let nl = 1.0;'); // planted break: the sun lights every surface as if it faced it
  const HDR_RETURN = 'return clamp(select(c, vec3f(0.0), isNan), vec3f(0.0), vec3f(LOOK_HDR_MAX));';
  if (isBroken('lit-clamps-before-exposure')) shading = patch(shading, HDR_RETURN, 'return clamp(select(radiance, vec3f(0.0), isNan), vec3f(0.0), vec3f(LOOK_HDR_MAX)) * exposure;'); // planted break: the clamp is on the radiance, before the exposure
  if (isBroken('lit-hdr-overflow')) shading = patch(shading, HDR_RETURN, 'return c;'); // planted break: no clamp, the sun's disc overflows the half float
  if (isBroken('hdr-nan-passes')) shading = patch(shading, HDR_RETURN, 'return min(c, vec3f(LOOK_HDR_MAX));'); // planted break: no test for NaN (a min takes it as the maximum or lets it through), and a negative stays
  if (isBroken('sky-not-normalised')) shading = patch(shading, 'let lz = l.sky.w * luminanceOf(l.sky.xyz) / (SHADING_PI * k);', 'let lz = l.sky.w / SHADING_PI;'); // planted break: the gradient is not scaled to the sky illuminance
  if (isBroken('lit-no-tone-curve')) shading = patch(shading, 'return (x * (TONE_A * x + vec3f(TONE_B))) / (x * (TONE_C * x + vec3f(TONE_D)) + vec3f(TONE_E));', 'return x;'); // planted break: the composite writes the exposed radiance as it is
  if (isBroken('lit-diffuse-loses-energy')) shading = patch(shading, 'let fr = (vec3f(1.0) - spec) * cdiff * DIFFUSE_NORM + f * (dGgx * vis);', 'let fr = (vec3f(1.0) - f) * cdiff * DIFFUSE_NORM + f * (dGgx * vis);'); // planted break: the diffuse weight is the specification's one minus Fresnel, 3 % short of Blender on a rough dielectric
  if (isBroken('lit-fresnel-on-nv')) shading = patch(shading, 'pow(1.0 - vh, 5.0)', 'pow(1.0 - nv, 5.0)'); // planted break: Schlick's term on n.v, not on v.h
  if (isBroken('haze-glow-gated-by-ray')) shading = patch(shading, 'return k.horizon.xyz + vec3f(glow);', 'return k.horizon.xyz + vec3f(glow * smoothstep(-0.02, 0.02, dir.y));'); // planted break: the haze's aureole is cut where the ray points down: a band along the horizon line
  if (isBroken('haze-height-sign')) shading = patch(shading, 'exp(clamp(-(hA - haze.z) / scale, -80.0, 80.0))', 'exp(clamp((hA - haze.z) / scale, -80.0, 80.0))'); // planted break: the fog thins toward the ground
  if (isBroken('ray-assumes-perspective')) shading = patch(shading, 'let ortho = abs(ha.w - hb.w) <= 1e-5 * max(abs(ha.w), abs(hb.w));', 'let ortho = false;'); // planted break: every ray starts at the eye
  return `${look}\n${shading}`;
}

/** The text of lit.wgsl with the lines of the sets that are not wanted taken out (the marks are described at the top of lit.wgsl). */
export function litText(text, { wire = false, tex = false } = {}) {
  if (isBroken('lit-set-lines-kept')) return text; // planted break: every pipeline gets the lines of every set
  const keep = { wire, tex };
  let out = text.split('\n').filter((line) => {
    const m = SET_MARK.exec(line);
    return !m || keep[m[1]];
  }).join('\n');
  if (isBroken('lit-sky-share-wrong')) out = patch(out, 'var a = clamp(luminanceOf(skyShare) / max(luminanceOf(radiance), 1e-12), 0.0, 1.0);', 'var a = 1.0;'); // planted break: every pixel is all sky light, the AO would darken the sun's share
  if (isBroken('lit-back-normal-not-flipped')) out = patch(out, '    if (!front) { n = -n; }\n', ''); // planted break: the normal of the back of a double-sided face points away from the viewer
  if (isBroken('bounce-ignores-up-axis')) out = patch(out, 'let below = max(0.5 - 0.5 * n.y, 0.0);', 'let below = max(0.5 - 0.5 * n.z, 0.0);'); // planted break: the ground is below along Z, as in a Z-up file, not along the scene's up
  if (isBroken('bounce-in-sun-share')) out = patch(out, 'return diffuse * DIFFUSE_NORM * (rho * below) * incident;', 'return diffuse * DIFFUSE_NORM * (rho * below) * incident * sunVisible;'); // planted break: the bounce goes with the sun's share, so a shadow takes it away
  if (isBroken('bounce-on-up-face')) out = patch(out, 'let below = max(0.5 - 0.5 * n.y, 0.0);', 'let below = max(0.5 - 0.5 * n.y, 0.25);'); // planted break: a face that looks up still gets a quarter of the ground's light
  if (isBroken('bounce-ignores-metallic')) out = patch(out, 'diffuse = (vec3f(1.0) - envBrdfApprox(f0, r, nv)) * base * (1.0 - metallic);', 'diffuse = (vec3f(1.0) - envBrdfApprox(f0, r, nv)) * base;'); // planted break: the bounce forgets the metal's missing diffuse, so metal glows in the shade
  if (isBroken('bounce-outside-ao')) { // planted break: the bounce is added to the radiance, outside the sky term, so the AO (which scales the sky share) does not darken it
    out = patch(out, 'let sky = (lit.sky + bounce) * s.occlusion;', 'let sky = lit.sky * s.occlusion;');
    out = patch(out, 'var radiance = lit.radiance - lit.sky + sky + s.emissive / ex;', 'var radiance = lit.radiance - lit.sky + sky + bounce + s.emissive / ex;');
  }
  if (isBroken('bounce-flag-ignored')) out = patch(out, 'if (!(rho > 0.0) || !lookTerm(l, TERM_SKY_AMBIENT)) { return vec3f(0.0); }', 'if (!(rho > 0.0)) { return vec3f(0.0); }'); // planted break: the sky-ambient flag does not switch the bounce off
  if (isBroken('bounce-half-energy')) out = patch(out, 'return diffuse * DIFFUSE_NORM * (rho * below) * incident;', 'return diffuse * DIFFUSE_NORM * (rho * below * 0.5) * incident;'); // planted break: half the ground's light comes back, so a wall under bounce 1 is not a uniform world's
  if (isBroken('lit-mask-ignores-alpha')) out = patch(out, 'u32(clamp(s.alpha * 4.0 + dither, 0.0, 4.0))', 'u32(clamp(4.0 + dither, 0.0, 4.0))'); // planted break: a masked surface covers every sample
  return out;
}

/** The text of composite.wgsl, with the planted break of the wire mix. */
export function compositeText(text) {
  if (isBroken('lit-wire-mixed-linear')) return patch(text, 'if (WIRE) { out = mix(out, wireInk(out), clamp(c.a, 0.0, 1.0)); }', 'if (WIRE) { out = outputTransform(mix(toneCurve(rgb), srgbToLinear(wireInk(out)), clamp(c.a, 0.0, 1.0)), 1.0); }'); // planted break: the ink is mixed in linear light, before the encoding
  return text;
}

/** The module of the main pass: the scene's sections, the shading text, the wire edge, the shadow lookup, the material, lit.wgsl. */
export function mainModuleText(shaders, pages, { wire, tex }) {
  const extra = [shadingText(shaders), shaders.edges, shaders.shadowlookup, shaders.material, litText(shaders.lit, { wire, tex })].join('\n');
  return composeShader(shaders.scene, MAIN_SECTIONS, { pages, extra });
}

/** The inverse of a column-major 4x4 matrix (taken in doubles), as a Float32Array. A singular matrix gives zeros. */
export function invertMat4(m) {
  const a = [];
  for (let r = 0; r < 4; r++) {
    const row = [];
    for (let c = 0; c < 4; c++) row.push(m[c * 4 + r]);
    for (let c = 0; c < 4; c++) row.push(r === c ? 1 : 0);
    a.push(row);
  }
  for (let col = 0; col < 4; col++) {
    let best = col;
    for (let r = col + 1; r < 4; r++) if (Math.abs(a[r][col]) > Math.abs(a[best][col])) best = r;
    if (Math.abs(a[best][col]) < 1e-300) return new Float32Array(16);
    [a[col], a[best]] = [a[best], a[col]];
    const pivot = a[col][col];
    for (let c = 0; c < 8; c++) a[col][c] /= pivot;
    for (let r = 0; r < 4; r++) {
      if (r === col) continue;
      const f = a[r][col];
      if (f !== 0) for (let c = 0; c < 8; c++) a[r][c] -= f * a[col][c];
    }
  }
  const out = new Float32Array(16);
  for (let r = 0; r < 4; r++) for (let c = 0; c < 4; c++) out[c * 4 + r] = a[r][4 + c];
  return out;
}

/**
 * The sky and haze numbers that depend on the look alone (`SkyConsts` in shading.wgsl, `skyConstsOf` is the same in WGSL and a test holds the two together):
 * the horizon radiance, the zenith radiance and the scale of the sun's aureole. The luminance of the horizon is three times the zenith's and the dome gives a
 * horizontal plane the sky light's illuminance (see `skyBudget`).
 * @returns {{ horizon: number[], zenith: number[], glow: number }}
 */
export function skyConstants(look) {
  const L = fullLook(look);
  const lum = (c) => 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];
  const tint = (c) => c.map((x) => x / Math.max(lum(c), 1e-9));
  const R = 3; // SKY_HORIZON_RATIO
  const w = 2 / (0.5 + 2); // 2 / (SKY_GRADIENT_POWER + 2)
  const k = R * (1 - w) + w;
  const lz = (L.skyLux * lum(L.skyColour)) / (Math.PI * k);
  const ct = tint(L.skyColour);
  const ht = tint(horizonOf(L.skyColour));
  const zt = tint(ct.map((c, i) => Math.max((k * c - R * (1 - w) * ht[i]) / w, 0)));
  const len = Math.hypot(...L.sunDirection);
  const sunY = len > 0 ? L.sunDirection[1] / len : 0;
  const gate = Math.min(1, Math.max(0, (sunY + 0.1) / 0.1)); // smoothstep(-0.1, 0, sunY)
  const g = 0.8; // SKY_GLOW_ANISOTROPY
  return {
    horizon: ht.map((x) => R * lz * x),
    zenith: zt.map((x) => lz * x),
    glow: L.sunLux * 0.02 * (1 - g * g) / (4 * Math.PI) * gate * gate * (3 - 2 * gate),
  };
}

/**
 * Fill the Lit uniform (`LitUniform` in shading.wgsl).
 * @param {object} look the frame's look
 * @param {object} toggles the frame's toggles
 * @param {{ projection: (aspect: number) => Float32Array, eye: number[] }} camera
 * @param {{ width: number, height: number }} size
 * @param {ArrayBuffer} [out] at least `LIT_UNIFORM_BYTES`
 */
export function packLit(look, toggles, camera, size, out = new ArrayBuffer(LIT_UNIFORM_BYTES)) {
  packLook(look, toggles, out);
  const f32 = new Float32Array(out);
  const projection = camera.projection(size.width / size.height);
  f32.set(invertMat4(projection), 36);
  f32.set([camera.eye[0], camera.eye[1], camera.eye[2], 0], 52);
  f32.set([size.width, size.height, LIT_WIRE_WIDTH_PX, projection[15] !== 0 ? 1 : 0], 56); // an orthographic projection has w = 1 in the last row, a perspective one 0
  const sky = skyConstants(look);
  f32.set([...sky.horizon, sky.glow, ...sky.zenith, 0], 60);
  return out;
}

/** Are two bind group entries the same resource (a buffer given as a fresh `{ buffer }` object counts as the same buffer)? */
function sameEntry(a, b) {
  if (a === b) return true;
  if (!a || !b || a.binding !== b.binding) return false;
  const x = a.resource;
  const y = b.resource;
  if (x === y) return true;
  const plain = (o) => o && Object.getPrototypeOf(o) === Object.prototype;
  return plain(x) && plain(y) && Object.keys(x).length === Object.keys(y).length && Object.keys(x).every((k) => x[k] === y[k]);
}
const sameEntries = (a, b) => Boolean(a) && Boolean(b) && a.length === b.length && a.every((e, i) => sameEntry(e, b[i]));

const made = (v) => (typeof v === 'function' ? v() : v);

// ------------------------------------------------------------------------ the HDR targets, shared by the Lit-family renderers of a device

/** device (or, with the planted break, renderer) -> the targets that are current for it: { width, height, samples, msaa, resolve, msaaView, resolveView, users: Set }. */
const TARGET_POOLS = new WeakMap();

/**
 * The HDR targets of `owner` (an object that stands for one renderer) for a size: those of the device when they have this size, otherwise new
 * ones (each is cleared once when it is made, so that the driver zeroes the memory now and not in the first frame). The old set of the owner is
 * `releaseTargets`'d first by the caller. A renderer of the same device that still holds an older size keeps that set alive until it releases it.
 */
function acquireTargets(device, owner, samples, width, height) {
  const key = isBroken('lit-targets-per-instance') ? owner : device; // planted break: every renderer has a set of its own
  let t = TARGET_POOLS.get(key);
  if (!t || t.width !== width || t.height !== height || t.samples !== samples) {
    const resolve = device.createTexture({ label: 'lit hdr resolve', size: [width, height], format: HDR_FORMAT, usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_SRC });
    const msaa = samples > 1 ? device.createTexture({ label: 'lit hdr msaa', size: [width, height], format: HDR_FORMAT, sampleCount: samples, usage: GPUTextureUsage.RENDER_ATTACHMENT }) : null;
    t = { width, height, samples, msaa, resolve, msaaView: msaa ? msaa.createView() : null, resolveView: resolve.createView(), users: new Set(), device };
    TARGET_POOLS.set(key, t);
    const enc = device.createCommandEncoder({ label: 'lit clear targets' });
    enc.beginRenderPass({
      colorAttachments: [{
        view: t.msaaView || t.resolveView,
        resolveTarget: t.msaaView ? t.resolveView : undefined,
        clearValue: { r: 0, g: 0, b: 0, a: 0 },
        loadOp: 'clear',
        storeOp: 'store',
      }],
    }).end();
    device.queue.submit([enc.finish()]);
  }
  t.users.add(owner);
  return t;
}

/** `owner` lets go of its targets; the last one to let go destroys them. */
function releaseTargets(t, owner) {
  if (!t) return;
  t.users.delete(owner);
  if (t.users.size > 0) return;
  if (t.msaa) t.msaa.destroy();
  t.resolve.destroy();
  const key = isBroken('lit-targets-per-instance') ? owner : t.device;
  if (TARGET_POOLS.get(key) === t) TARGET_POOLS.delete(key);
}

// ------------------------------------------------------------------------ the materials that have a metallicRoughnessTexture (a stopgap until J7c)

/** The words of `array<vec4u, 1024>` the shader reads: bit `slot` is set for the materials of `model` that have a metallicRoughnessTexture (the material slot is the glTF index: the scene's table starts empty). */
export function metallicTextureBits(model) {
  const bits = new Uint32Array(4096);
  if (isBroken('lit-metallic-texture-ignored')) return bits; // planted break: no material is taken for textured, so the factor 1 of a file whose metal is in a texture shows dark metal
  const list = model && model.materials ? model.materials : [];
  for (let i = 0; i < list.length && i < 32 * 4096; i++) {
    const m = list[i];
    if (m && m.pbrMetallicRoughness && m.pbrMetallicRoughness.metallicRoughnessTexture) bits[i >> 5] |= 1 << (i & 31);
  }
  return bits;
}

/**
 * @param {{ shadows?: object | (() => object), ao?: object | (() => object), materials?: object | (() => object) }} [options] the hooks of section 8.3
 *   (shadows.js, ao.js, materials.js); a test hands in spies
 */
export function createLitRenderer(options = {}) {
  const hooks = {
    shadows: made(options.shadows || createShadows),
    ao: made(options.ao || createAo),
    materials: made(options.materials || createMaterials),
  };
  let ctx = null;
  let states = []; // the bucket states of the materials hook
  let mainLayout = null; // the bind group layout of group 2 of the main pass
  let texLayout = null; // group 3 of the main pass, when the materials hook has textures
  let pipelines = [[], []]; // [wire overlay on][bucket]
  let sky = null; // { pipeline, group }
  let composite = null; // { pipelines: [plain, wired], layout, group, entries }
  let mrBuffer = null; // the bits of metallicTextureBits, a uniform
  let mrRevision = -1; // the scene revision they were made for
  let bucketBuffers = []; // [phase][bucket]: the first entry of the bucket's list, as a uniform
  let groups = [null, null]; // [phase][bucket]: bind groups of the lists
  let groupLists = [null, null]; // the buffer each phase's groups were made for
  let groupCaps = [0, 0]; // and the list capacity their bucket uniforms were written for
  let groupRes = [null, null]; // and the hooks' entries they were made with
  let uniform = null;
  const uniformData = new ArrayBuffer(LIT_UNIFORM_BYTES);
  let targets = null; // the pool's set (acquireTargets): { width, height, msaa, resolve, msaaView, resolveView }
  const self = {}; // this renderer's key in the pool of the targets
  let ready = false;

  async function init(c) {
    ctx = c;
    const dev = c.device;
    // before the first await: the hooks listen to the frame's events from here on
    const inits = [hooks.shadows.init(c), hooks.ao.init(c), hooks.materials.init(c)];
    await Promise.all(inits);
    states = hooks.materials.bucketStates().map((s) => ({ ...s }));
    const shadowEntries = hooks.shadows.layoutEntries();
    mainLayout = dev.createBindGroupLayout({
      label: 'lit lists',
      entries: [
        { binding: 0, visibility: GPUShaderStage.VERTEX, buffer: { type: 'read-only-storage' } },
        { binding: 1, visibility: GPUShaderStage.VERTEX, buffer: { type: 'uniform' } },
        { binding: 2, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'uniform' } },
        ...shadowEntries,
        { binding: LIT_MR_BINDING, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'uniform' } },
      ],
    });
    texLayout = hooks.materials.groupLayout();
    const layout = dev.createPipelineLayout({ bindGroupLayouts: [c.sceneLayout, c.frameLayout, mainLayout, ...(texLayout ? [texLayout] : [])] });
    const tex = Boolean(hooks.materials.wantsTextures());
    const makeSet = (wire) => {
      const module = dev.createShaderModule({ label: wire ? 'lit with wire overlay' : 'lit', code: mainModuleText(c.shaders, c.pages, { wire, tex }) });
      return Promise.all(states.map((st, b) => dev.createRenderPipelineAsync({
        label: `lit${wire ? ' wire' : ''} bucket ${b}`,
        layout,
        vertex: { module, entryPoint: 'vs', constants: { DOUBLE: st.double ? 1 : 0 } },
        fragment: { module, entryPoint: st.entryPoint || (st.blend ? 'fsBlend' : st.alphaToCoverage ? 'fsMask' : 'fs'), targets: [{ format: HDR_FORMAT, ...(st.blend ? { blend: st.blend === true ? LIT_BLEND : st.blend } : {}) }] },
        primitive: { topology: 'triangle-list', cullMode: st.cullMode, frontFace: st.frontFace },
        depthStencil: { format: c.depth.format, depthWriteEnabled: !st.blend, depthCompare: c.depth.compare },
        multisample: { count: c.msaa },
      })));
    };
    const skyLayout = dev.createBindGroupLayout({ label: 'lit sky', entries: [{ binding: 0, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'uniform' } }] });
    const skyModule = dev.createShaderModule({ label: 'lit sky', code: `${shadingText(c.shaders)}\n${c.shaders.sky}` });
    const aoEntries = hooks.ao.layoutEntries();
    const compositeLayout = dev.createBindGroupLayout({
      label: 'lit composite',
      entries: [{ binding: 0, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'unfilterable-float' } }, ...aoEntries],
    });
    const compositeModule = dev.createShaderModule({
      label: 'lit composite',
      code: composeShader(c.shaders.scene, ['types'], { extra: [shadingText(c.shaders), c.shaders.edges, compositeText(c.shaders.composite), c.shaders.aoread].join('\n') }),
    });
    const compositeFor = (wire) => dev.createRenderPipelineAsync({
      label: wire ? 'lit composite with wire overlay' : 'lit composite',
      layout: dev.createPipelineLayout({ bindGroupLayouts: [compositeLayout] }),
      vertex: { module: compositeModule, entryPoint: 'vs' },
      fragment: { module: compositeModule, entryPoint: 'fs', targets: [{ format: c.colorFormat }], constants: { WIRE: wire ? 1 : 0 } },
      primitive: { topology: 'triangle-list', cullMode: 'none' },
    });
    const [plain, wired, skyPipeline, compositePlain, compositeWired] = await Promise.all([
      makeSet(false),
      makeSet(true),
      dev.createRenderPipelineAsync({
        label: 'lit sky',
        layout: dev.createPipelineLayout({ bindGroupLayouts: [skyLayout] }),
        vertex: { module: skyModule, entryPoint: 'vs', constants: { DEPTH_CLEAR: c.depth.clear } },
        fragment: { module: skyModule, entryPoint: 'fs', targets: [{ format: HDR_FORMAT }] },
        primitive: { topology: 'triangle-list', cullMode: 'none' },
        // the sky is drawn where nothing else was: the depth is still the clear value (planted break: it is drawn everywhere)
        depthStencil: { format: c.depth.format, depthWriteEnabled: false, depthCompare: isBroken('sky-overwrites-geometry') ? 'always' : 'equal' },
        multisample: { count: c.msaa },
      }),
      compositeFor(false),
      compositeFor(true),
    ]);
    pipelines = [plain, wired];
    uniform = dev.createBuffer({ label: 'lit uniform', size: LIT_UNIFORM_BYTES, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    sky = { pipeline: skyPipeline, group: dev.createBindGroup({ layout: skyLayout, entries: [{ binding: 0, resource: { buffer: uniform } }] }) };
    composite = { pipelines: [compositePlain, compositeWired], layout: compositeLayout, group: null, entries: null };
    mrBuffer = dev.createBuffer({ label: 'lit metallic textures', size: 4096 * 4, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    bucketBuffers = [0, 1].map((phase) => states.map((s, b) => dev.createBuffer({ label: `lit bucket ${b} of phase ${phase + 1}`, size: 16, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST })));
    ready = true;
  }

  function destroyTargets() {
    releaseTargets(targets, self);
    targets = null;
    if (composite) composite.group = null;
  }

  /** Take the HDR targets for a size (the device's, when another Lit-family renderer made them already; made and cleared once otherwise). */
  function makeTargets(width, height) {
    destroyTargets();
    targets = acquireTargets(ctx.device, self, ctx.msaa, width, height);
    hooks.ao.resize(width, height);
  }

  /** The frame gives the renderer its size from its warm-up on, one renderer per idle tick: the targets are made here. */
  function resize(width, height) {
    if (isBroken('lit-targets-at-switch')) return; // planted break: the targets are made by the first frame, at the switch
    if (!ready || (targets && targets.width === width && targets.height === height)) return;
    makeTargets(width, height);
  }

  /** The bind groups of a phase's lists; made again when the cull replaced its buffers, changed its capacity, or a hook's entries changed. */
  function listGroups(phase, draws, entries) {
    if (groups[phase] && groupLists[phase] === draws.lists && groupCaps[phase] === draws.listCap && sameEntries(groupRes[phase], entries)) return groups[phase];
    groups[phase] = bucketBuffers[phase].map((buffer, b) => {
      ctx.device.queue.writeBuffer(buffer, 0, new Uint32Array([b * draws.listCap, 0, 0, 0]));
      return ctx.device.createBindGroup({
        label: `lit lists ${b} of phase ${phase + 1}`,
        layout: mainLayout,
        entries: [
          { binding: 0, resource: { buffer: draws.lists } },
          { binding: 1, resource: { buffer } },
          { binding: 2, resource: { buffer: uniform } },
          ...entries,
          { binding: LIT_MR_BINDING, resource: { buffer: mrBuffer } },
        ],
      });
    });
    groupLists[phase] = draws.lists;
    groupCaps[phase] = draws.listCap;
    groupRes[phase] = entries;
    return groups[phase];
  }

  /** Does this frame draw the wire overlay: the toggle is on and the look's term mask allows it. */
  function wireOn(f) {
    if (isBroken('lit-wire-overlay-missing')) return false; // planted break: the overlay toggle does nothing
    return (termsOf(f.toggles, fullLook(f.look).terms) & TERMS.wire) !== 0;
  }

  /** Before the view's cull: the shadow maps, and this frame's uniform. */
  function prepare(f) {
    if (!isBroken('lit-hook-not-called')) hooks.shadows.encode(f); // planted break: the shadows hook is never called
    packLit(f.look, f.toggles, f.camera, f.size, uniformData);
    ctx.device.queue.writeBuffer(uniform, 0, uniformData);
    const revision = f.revisions ? f.revisions.scene : 0;
    if (revision !== mrRevision) { // a new scene: which of its materials have a metallicRoughnessTexture (the stopgap of lit.wgsl `shade`)
      const scene = ctx.scene();
      ctx.device.queue.writeBuffer(mrBuffer, 0, metallicTextureBits(scene && scene.model));
      mrRevision = revision;
    }
  }

  /**
   * The one place where a bucket is drawn: its pipeline, the groups of the pass, one indirect draw from the lists of `phase` (1: what the cull found
   * visible last frame, 2: the rest; the second has no lists in a frame without occlusion, and nothing is drawn). Indexed draws would change this
   * function only. `entries` are the shadows hook's resources of the frame.
   */
  function drawBucket(pass, f, set, entries, b, phase) {
    if (isBroken('blend-phase1-skipped')) phase = f.pass === 'second' ? 2 : 1; // planted break: a bucket is drawn from the lists of the pass it is drawn in, so what phase 1 found of a blend bucket is never drawn
    if (phase === 2 && !f.culler.twoPhase) return;
    const draws = f.culler.draws(phase);
    const lists = listGroups(phase - 1, draws, entries);
    pass.setPipeline(pipelines[set][b]);
    pass.setBindGroup(0, f.sceneGroup);
    pass.setBindGroup(1, f.frameGroup);
    pass.setBindGroup(2, lists[b]);
    if (texLayout) pass.setBindGroup(3, ctx.textures.group());
    pass.drawIndirect(draws.args, b * 16);
  }

  function render(f) {
    if (!targets) makeTargets(f.size.width, f.size.height); // only when `resize` has not made them (never in the viewer: the warm-up does)
    const first = f.pass === 'first';
    const second = f.pass === 'second';
    const timed = f.timing && f.timing.writes(second ? 'draw2' : 'draw', 'both');
    const pass = f.encoder.beginRenderPass({
      label: `lit ${f.pass}`,
      colorAttachments: [{
        view: targets.msaaView || targets.resolveView,
        // the first pass of two does not resolve: the colour stays in the multisampled texture for the second
        resolveTarget: !first && targets.msaaView ? targets.resolveView : undefined,
        clearValue: { r: 0, g: 0, b: 0, a: 0 },
        loadOp: second ? 'load' : 'clear',
        storeOp: first || !targets.msaaView ? 'store' : 'discard',
      }],
      // the depth of the first pass is read by the pyramid build and by the second pass; the last pass keeps it only when the frame asks
      depthStencilAttachment: { view: f.depthView, depthClearValue: f.depthClear, depthLoadOp: second ? 'load' : 'clear', depthStoreOp: first || f.keepDepth ? 'store' : 'discard' },
      ...(timed ? { timestampWrites: timed } : {}),
    });
    if (f.culler.numWork > 0) {
      const set = wireOn(f) ? 1 : 0;
      const entries = hooks.shadows.resources(f);
      const own = second ? 2 : 1;
      states.forEach((st, b) => {
        if (st.blend) return; // drawn by the materials hook, after the sky
        if (b === 2 && isBroken('lit-changes-cull')) return; // planted break: the double-sided bucket is not drawn, so Lit shows other work items than Flat
        drawBucket(pass, f, set, entries, b, own);
      });
      if (!first) {
        drawSky(pass);
        // `draw(b, phase)`: bucket b from the lists of one phase; `draw(b)`: from both, phase 1 first (what phase 1 found of a blend bucket is drawn here too)
        hooks.materials.drawBlend(pass, f, (b, phase) => {
          if (phase === undefined) { drawBucket(pass, f, set, entries, b, 1); drawBucket(pass, f, set, entries, b, 2); } else drawBucket(pass, f, set, entries, b, phase);
        });
      }
    } else if (!first) {
      drawSky(pass);
    }
    pass.end();
  }

  function drawSky(pass) {
    pass.setPipeline(sky.pipeline);
    pass.setBindGroup(0, sky.group);
    pass.draw(3);
  }

  /** After the last pass: the ambient occlusion chain, then the composite into the picture. */
  function finish(f) {
    const hdr = { texture: targets.resolve, view: targets.resolveView, width: targets.width, height: targets.height };
    hooks.ao.encode(f, hdr);
    const entries = [{ binding: 0, resource: targets.resolveView }, ...hooks.ao.resources(f)];
    if (!composite.group || !sameEntries(composite.entries, entries)) {
      composite.group = ctx.device.createBindGroup({ label: 'lit composite', layout: composite.layout, entries });
      composite.entries = entries;
    }
    const timed = f.timing && f.timing.writes('composite', 'both');
    const pass = f.encoder.beginRenderPass({
      label: 'lit composite',
      colorAttachments: [{ view: f.targetView, clearValue: { r: 0, g: 0, b: 0, a: 1 }, loadOp: 'clear', storeOp: 'store' }],
      ...(timed ? { timestampWrites: timed } : {}),
    });
    pass.setPipeline(composite.pipelines[wireOn(f) ? 1 : 0]);
    pass.setBindGroup(0, composite.group);
    pass.draw(3);
    pass.end();
  }

  /** The smallest progress of the hooks (a hook that is still making something keeps the frame drawing). */
  function progress() {
    if (isBroken('lit-progress-never-done')) return 0.5; // planted break: the picture is never complete, the loop draws again and again
    return Math.min(hooks.shadows.progress(), hooks.ao.progress(), hooks.materials.progress());
  }

  return {
    name: 'lit',
    init,
    ready: () => ready, // its pipelines are compiled when `init` resolves; the targets are the warm-up's business (`resize`)
    resize,
    setToggles() {}, // the toggles are read from the frame record of every frame
    keepDepth: () => Boolean(hooks.ao.needsDepth()),
    cullOptions: () => hooks.materials.cullOptions(),
    sceneChanged() {},
    prepare,
    render,
    finish,
    progress,
    /** What a test or a report wants to know: the HDR resolve target (rgba16float, a `COPY_SRC`) and the bytes the targets hold. */
    debug: () => ({
      hdr: targets ? targets.resolve : null,
      targetBytes: targets ? targets.width * targets.height * 8 * (1 + (targets.msaa ? ctx.msaa : 0)) : 0,
      states: states.map((s) => ({ ...s })),
    }),
    dispose() {
      destroyTargets();
      for (const phase of bucketBuffers) for (const b of phase) b.destroy();
      if (uniform) uniform.destroy();
      if (mrBuffer) mrBuffer.destroy();
      bucketBuffers = [];
      uniform = null;
      mrBuffer = null;
      mrRevision = -1;
      groups = [null, null];
      groupLists = [null, null];
      groupCaps = [0, 0];
      groupRes = [null, null];
      hooks.shadows.dispose();
      hooks.ao.dispose();
      hooks.materials.dispose();
    },
  };
}
