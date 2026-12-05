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

// Lit mode, part 1 (job J4, src/render/lit/ and src/core/wgsl/shading.wgsl). The shading is held against numbers worked out here in doubles from the
// look contract and the glTF BRDF, not from the shader: a card is drawn by the whole frame and the HDR target (rgba16float, the exposed radiance) is read
// back and compared, so that the 8-bit output cannot hide a factor. The functions of shading.wgsl that no picture shows alone (the sky's normalisation, the
// haze, the view rays) are run in a compute kernel built from the same text the renderer compiles (`shadingText`, planted breaks included).

import { makeFrame, openBytes, readBuffer, readPixels, shaders as loadTestShaders, showMode } from './lib/engine.js';
import { GlbWriter } from './lib/glbwriter.js';
import { addMesh, boxData, gridData } from './lib/synth.js';
import { createSolidRenderer, SOLID_WGSL } from '../src/render/solid/index.js';
import { spyShaderTexts } from '../src/render/lit/shadows.js';
import { createLitRenderer, invertMat4, litText, LIT_WGSL, metallicTextureBits, packLit, shadingText, skyConstants } from '../src/render/lit/index.js';
import { LOOK_UNIFORM_BYTES, TERMS, horizonOf, packLook } from '../src/core/look.js';
import { Camera, DEFAULT_LOOK, exposureOf } from '../src/core/camera.js';

const SIZE = 64;
const PI = Math.PI;
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const unit = (v) => { const l = Math.hypot(...v); return v.map((x) => x / l); };
const clamp = (x, lo, hi) => Math.min(hi, Math.max(lo, x));
const wait = (ms) => new Promise((r) => setTimeout(r, ms));

/** The exposure that is 1 (EV100 = -log2(1.2)), so that the HDR target holds the radiance itself. */
const EV_UNIT = -Math.log2(1.2);

/** A look with the given fields over a lightless base: no sun, no sky, exposure 1, white sky colour, no ground bounce (the tests of the sun, the sky and the BRDF are about those lights; `tests/bounce.test.js` is about the bounce). */
const lookOf = (patch = {}) => ({ ...DEFAULT_LOOK, sunLux: 0, skyLux: 0, skyColour: [1, 1, 1], ev100: EV_UNIT, bounce: 0, ...patch });

/** A frame with the Lit renderer (and Flat, which is shown first); `hooks` are the hooks of `createLitRenderer`. `env.lit` is the renderer once it is made. */
async function makeEnv(ctx, { width = SIZE, height = SIZE, hooks, ...rest } = {}) {
  const env = await makeFrame(ctx, {
    width, height, wgsl: [LIT_WGSL], ...rest,
    renderers: { lit: () => { env.lit = createLitRenderer(hooks); return env.lit; } },
  });
  return env;
}

/** The half-float `h` (16 bits) as a number. */
function half(h) {
  const s = h & 0x8000 ? -1 : 1;
  const e = (h >> 10) & 31;
  const m = h & 1023;
  if (e === 0) return s * m * 2 ** -24;
  if (e === 31) return m ? NaN : s * Infinity;
  return s * (1 + m / 1024) * 2 ** (e - 15);
}

/** The pixels of an rgba16float texture, as Float32Array (width * height * 4). */
async function readHdr(device, texture, width, height) {
  const bytesPerRow = Math.ceil((width * 8) / 256) * 256;
  const buf = device.createBuffer({ size: bytesPerRow * height, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
  const enc = device.createCommandEncoder();
  enc.copyTextureToBuffer({ texture }, { buffer: buf, bytesPerRow }, [width, height]);
  device.queue.submit([enc.finish()]);
  await buf.mapAsync(GPUMapMode.READ);
  const u16 = new Uint16Array(buf.getMappedRange().slice(0));
  buf.unmap();
  buf.destroy();
  const out = new Float32Array(width * height * 4);
  for (let y = 0; y < height; y++) for (let x = 0; x < width * 4; x++) out[y * width * 4 + x] = half(u16[(y * bytesPerRow) / 2 + x]);
  return out;
}

const drawFrames = (frame, n = 3) => { for (let i = 0; i < n; i++) frame.renderFrame(); };
const hdrPixel = (hdr, width, x, y) => Array.from(hdr.subarray((y * width + x) * 4, (y * width + x) * 4 + 4));

/** Draw the current look with Lit (shown once); the HDR target's pixels. */
async function drawLit(ctx, env) {
  if (env.frame.viewMode !== 'lit') ctx.assert(await showMode(env.frame, 'lit'), 'the mode "lit" is the one shown');
  drawFrames(env.frame);
  await env.device.queue.onSubmittedWorkDone();
  return readHdr(env.device, env.lit.debug().hdr, env.target.width, env.target.height);
}

/** The picture (the 8-bit target) after `drawLit`. */
const readPicture = (env) => readPixels(env.device, env.target.texture, env.target.width, env.target.height);

/** The unit ray through the middle of pixel (x, y) of a picture of w x h pixels, as the camera and the projection define it. */
function rayOfPixel(camera, x, y, w, h) {
  const t = Math.tan(camera.fovY / 2);
  const nx = ((x + 0.5) / w) * 2 - 1;
  const ny = 1 - ((y + 0.5) / h) * 2;
  const [f, r, u] = [camera.forward, camera.right, camera.up];
  return unit([0, 1, 2].map((k) => f[k] + r[k] * nx * t * (w / h) + u[k] * ny * t));
}

/** The pixel of a picture w x h that the world point `p` falls in. */
function pixelOf(camera, p, w, h) {
  const d = p.map((v, k) => v - camera.eye[k]);
  const t = Math.tan(camera.fovY / 2);
  const depth = dot(d, camera.forward);
  const nx = dot(d, camera.right) / depth / (t * (w / h));
  const ny = dot(d, camera.up) / depth / t;
  return [Math.floor(((nx + 1) / 2) * w), Math.floor(((1 - ny) / 2) * h)];
}

const material = (w, rgb, { metallic = 0, roughness = 1, ...extra } = {}) => w.material({ pbrMetallicRoughness: { baseColorFactor: [...rgb, 1], metallicFactor: metallic, roughnessFactor: roughness }, ...extra });

/** A card of 20 x 20 m in the XZ plane, facing +Y, white by default; a grid of `cells` x `cells` squares. */
function cardFile({ rgb = [1, 1, 1], metallic = 0, roughness = 1, cells = 2, size = 20 } = {}) {
  const w = new GlbWriter();
  const grid = addMesh(w, gridData(cells, size), { material: material(w, rgb, { metallic, roughness }) });
  w.scene([w.node({ name: 'card', mesh: grid })]);
  return w.build();
}

// ------------------------------------------------------------------------ the look contract and the glTF BRDF, in doubles (nothing of the engine)

/** The split-sum fit for a uniform sky (Karis, "Physically based shading on mobile"), written out here from the published coefficients. */
function envApprox(f0, roughness, nv) {
  const c0 = [-1, -0.0275, -0.572, 0.022];
  const c1 = [1, 0.0425, 1.04, -0.04];
  const r = c0.map((c, i) => roughness * c + c1[i]);
  const a004 = Math.min(r[0] * r[0], 2 ** (-9.28 * nv)) * r[0] + r[1];
  const a = -1.04 * a004 + r[2];
  const b = 1.04 * a004 + r[3];
  return f0.map((f) => f * a + b);
}

/**
 * The radiance (before exposure, lux / pi units) a surface sends toward `v` under the sun and the uniform sky of `look`: the glTF specification's
 * appendix B BRDF (Lambert + GGX, height-correlated Smith, Schlick) for the sun, the same Lambert term and the split-sum specular for the sky light; the
 * diffuse term is weighted by one minus the specular lobe's directional albedo (the split-sum fit), not by one minus Fresnel (energy conserving, as Blender's).
 * `brdf` false: the plain Lambert term `base / pi`. `sky` false: no sky light. Returns `{ total, sky }` as arrays of 3.
 */
function handLit(look, n, v, base, metallic, roughness, { brdf = true, sky = true } = {}) {
  const s = unit(look.sunDirection);
  const nl = Math.max(dot(n, s), 0);
  const skyIrradiance = look.skyColour.map((c) => look.skyLux * c * (0.5 + 0.5 * n[1]));
  if (!brdf) {
    const skyPart = base.map((b, c) => (sky ? (b / PI) * skyIrradiance[c] : 0));
    return { total: base.map((b, c) => (b / PI) * look.sunLux * nl + skyPart[c]), sky: skyPart };
  }
  const r = clamp(roughness, 0.045, 1);
  const a2 = r ** 4;
  const nv = Math.max(dot(n, v), 1e-4);
  const f0 = base.map((b) => 0.04 * (1 - metallic) + b * metallic);
  const cdiff = base.map((b) => b * (1 - metallic));
  const spec = envApprox(f0, r, nv); // the specular lobe's directional albedo: the diffuse term gets what it does not take
  let sun = [0, 0, 0];
  if (nl > 0) {
    const h = unit([v[0] + s[0], v[1] + s[1], v[2] + s[2]]);
    const nh = clamp(dot(n, h), 0, 1);
    const vh = clamp(dot(v, h), 0, 1);
    const d = nh * nh * (a2 - 1) + 1;
    const D = a2 / (PI * d * d);
    const vis = 0.5 / (nl * Math.sqrt(nv * nv * (1 - a2) + a2) + nv * Math.sqrt(nl * nl * (1 - a2) + a2));
    sun = f0.map((f, c) => {
      const F = f + (1 - f) * (1 - vh) ** 5;
      return ((1 - spec[c]) * cdiff[c] / PI + F * D * vis) * look.sunLux * nl;
    });
  }
  let skyPart = [0, 0, 0];
  if (sky) {
    const refl = [0, 1, 2].map((k) => 2 * dot(n, v) * n[k] - v[k]);
    const seen = clamp(0.5 + 0.5 * (refl[1] + (n[1] - refl[1]) * r), 0, 1);
    skyPart = spec.map((sp, c) => (1 - sp) * cdiff[c] / PI * skyIrradiance[c] + sp * (look.skyLux * look.skyColour[c] / PI) * seen);
  }
  return { total: sun.map((x, c) => x + skyPart[c]), sky: skyPart };
}

const lumOf = (c) => 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];

/**
 * The sky dome's two end radiances, worked out here: a gradient mix(H, Z, mu^p) with p = 1/2, whose horizontal illuminance (pi (H (1 - w) + w Z), w = 2 / (p + 2))
 * is the look's E_sky times its colour, whose horizon is three times as bright as its zenith in luminance, and whose horizon has the look's horizon colour.
 */
function skyBudgetOf(look) {
  const p = 0.5;
  const w = 2 / (p + 2);
  const k = 3 * (1 - w) + w;
  const tint = (c) => c.map((x) => x / lumOf(c));
  const lz = (look.skyLux * lumOf(look.skyColour)) / (PI * k);
  const ct = tint(look.skyColour);
  const ht = tint(horizonOf(look.skyColour));
  const zt = tint(ct.map((c, i) => Math.max((k * c - 3 * (1 - w) * ht[i]) / w, 0)));
  return { zenith: zt.map((x) => lz * x), horizon: ht.map((x) => 3 * lz * x) };
}
const skyGradientOf = (look, dir) => {
  const { zenith, horizon } = skyBudgetOf(look);
  const t = Math.sqrt(clamp(dir[1], 0, 1));
  return horizon.map((h, k) => h + (zenith[k] - h) * t);
};

/** The optical depth of the fog along a ray, by Simpson's rule on the density (nothing of the closed form): height `hA` at the start, vertical cosine `dy`, length `s`. */
function hazeNumeric(haze, hA, dy, s) {
  const n = 20000;
  const dens = (t) => haze.sigma0 * Math.exp(-(hA + dy * t - haze.h0) / haze.scale);
  let sum = dens(0) + dens(s);
  for (let i = 1; i < n; i++) sum += dens((s * i) / n) * (i % 2 ? 4 : 2);
  return (sum * s) / (3 * n);
}

// ------------------------------------------------------------------------ a compute kernel over the shading text

let testShaders = null;
/**
 * Run a compute kernel that can call the functions of look.wgsl and shading.wgsl (the text Lit compiles, `shadingText`). The kernel sees
 * `klook: Look` (uniform), `kin: array<vec4f>` (read only), `kout: array<vec4f>` (read write) and `kmat: mat4x4f` (uniform); one thread per
 * input vec4, entry point `main(id)`. Returns the `outCount` vec4 of the output as a Float32Array.
 */
async function runKernel(ctx, kernel, { look = null, input, matrix = new Float32Array(16), outCount }) {
  const { device } = await ctx.gpu();
  testShaders ||= await loadTestShaders([LIT_WGSL]);
  const prelude = `@group(0) @binding(0) var<uniform> klook: Look;
@group(0) @binding(1) var<storage, read> kin: array<vec4f>;
@group(0) @binding(2) var<storage, read_write> kout: array<vec4f>;
@group(0) @binding(3) var<uniform> kmat: mat4x4f;`;
  const module = device.createShaderModule({ code: `${shadingText(testShaders)}\n${prelude}\n${kernel}` });
  const info = await module.getCompilationInfo();
  ctx.assert(info.messages.every((m) => m.type !== 'error'), `the kernel does not compile: ${info.messages.map((m) => `${m.lineNum}: ${m.message}`).join('; ')}`);
  const V = GPUShaderStage.COMPUTE;
  const layout = device.createBindGroupLayout({
    entries: [
      { binding: 0, visibility: V, buffer: { type: 'uniform' } },
      { binding: 1, visibility: V, buffer: { type: 'read-only-storage' } },
      { binding: 2, visibility: V, buffer: { type: 'storage' } },
      { binding: 3, visibility: V, buffer: { type: 'uniform' } },
    ],
  });
  const pipeline = device.createComputePipeline({ layout: device.createPipelineLayout({ bindGroupLayouts: [layout] }), compute: { module, entryPoint: 'main' } });
  const lookBuf = device.createBuffer({ size: LOOK_UNIFORM_BYTES, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  const inBuf = device.createBuffer({ size: Math.max(16, input.byteLength), usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
  const outBuf = device.createBuffer({ size: outCount * 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
  const matBuf = device.createBuffer({ size: 64, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
  try {
    device.queue.writeBuffer(lookBuf, 0, new Uint8Array(packLook(look || lookOf(), {})));
    device.queue.writeBuffer(inBuf, 0, input);
    device.queue.writeBuffer(matBuf, 0, matrix);
    const group = device.createBindGroup({ layout, entries: [lookBuf, inBuf, outBuf, matBuf].map((buffer, binding) => ({ binding, resource: { buffer } })) });
    const enc = device.createCommandEncoder();
    const pass = enc.beginComputePass();
    pass.setPipeline(pipeline);
    pass.setBindGroup(0, group);
    pass.dispatchWorkgroups(input.length / 4);
    pass.end();
    device.queue.submit([enc.finish()]);
    return new Float32Array(await readBuffer(device, outBuf, outCount * 16));
  } finally { lookBuf.destroy(); inBuf.destroy(); outBuf.destroy(); matBuf.destroy(); }
}

/**
 * The stub texts of the three files the hooks own, as they were at e7bcfcf (the commit that registered Lit, before J5, J6 and J7c replaced them): the hook spy brings these and
 * its own entries, so its layouts hold nothing but what the spy declares, whatever the real lookups bind. (`spyShaderTexts` puts them in place of the real texts.)
 */
const STUB_TEXTS = {
  shadowlookup: `fn shadowAt(rel: vec3f, n: vec3f, dist: f32) -> f32 {
  return 1.0;
}`,
  aoread: `fn aoAt(pixel: vec2u) -> f32 {
  return 1.0;
}`,
  material: `fn surfaceOf(si: SurfaceIn) -> Surface {
  var s: Surface;
  s.base = si.base;
  s.metallic = si.metallic;
  s.roughness = si.roughness;
  s.emissive = si.emissive;
  s.n = si.n;
  s.occlusion = 1.0;
  s.alpha = 1.0;
  return s;
}`,
};

// ------------------------------------------------------------------------ spies for the hooks of section 8.3

/** Hooks that record where they are called in `log`, and declare an extra binding each so that the layouts they make can be checked. */
function spyHooks(log, { progress = [1, 1, 1], needsDepth = false } = {}) {
  const spy = { buffers: [] };
  const hook = (name, extra) => ({
    init(c) { log.push(`${name}.init`); spy.ctx = c; spy.buffers.push(c.device.createBuffer({ size: 16, usage: GPUBufferUsage.UNIFORM })); },
    dispose() { for (const b of spy.buffers.splice(0)) b.destroy(); },
    ...extra,
  });
  const entry = (binding) => ({ binding, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'uniform' } });
  spy.shadows = hook('shadows', {
    encode(f) { log.push('shadows.encode'); spy.shadowFrame = f; },
    layoutEntries: () => [entry(3)],
    resources: () => [{ binding: 3, resource: { buffer: spy.buffers[0] } }],
    progress: () => progress[0],
  });
  spy.ao = hook('ao', {
    needsDepth: () => needsDepth,
    encode(f, hdr) { log.push('ao.encode'); spy.aoFrame = f; spy.hdr = hdr; },
    layoutEntries: () => [entry(1)],
    resources: () => [{ binding: 1, resource: { buffer: spy.buffers[1] } }],
    progress: () => progress[1],
    resize() {},
  });
  spy.materials = hook('materials', {
    bucketStates: () => {
      log.push('materials.bucketStates');
      return [
        { cullMode: 'back', frontFace: 'ccw', double: false },
        { cullMode: 'back', frontFace: 'cw', double: false },
        { cullMode: 'none', frontFace: 'ccw', double: true, alphaToCoverage: true }, // the masked entry point (`fsMask`) must make a valid pipeline and draw
        { cullMode: 'none', frontFace: 'ccw', double: true, blend: true }, // a blend bucket: `fsBlend` and the premultiplied state of index.js
      ];
    },
    wantsTextures: () => false,
    groupLayout: () => null,
    cullOptions: () => undefined,
    drawBlend(pass, f, drawBucket) { log.push('materials.drawBlend'); spy.blendPass = pass; spy.blendFrame = f; drawBucket(1); }, // a draw through the helper: it must be a valid draw in the open pass
    progress: () => progress[2],
  });
  return spy;
}

// ------------------------------------------------------------------------ the tests

/** A fake scheduler that holds the one tick it was asked for until the test runs it (as tests/modes.test.js does). */
function fakeScheduler() {
  const s = {
    pending: null, next: 1,
    request(fn) { s.pending = { id: s.next++, fn }; return s.pending.id; },
    cancel(id) { if (s.pending && s.pending.id === id) s.pending = null; },
  };
  return s;
}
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

export const tests = [
  {
    name: 'lit: a white card gives Blender\'s three numbers (sun 1 perpendicular 1/pi, at 60 degrees cos 60/pi, a uniform sky of pi 1), the same card in lux and EV100, and a rough white dielectric with the BRDF on is within 1 % of Blender\'s Principled',
    break: 'lit-blender-calibration',
    rule: async (ctx) => {
      const env = await makeEnv(ctx);
      try {
        await openBytes(env.frame, cardFile());
        env.frame.camera.setLookFrom([0, 10, 0], [0, -1, 0], [0, 0, -1]);
        const terms = TERMS.skyAmbient; // the BRDF off: the plain Lambert term, as Blender's diffuse with no specular; no haze, no background, no shadows, no wire
        const cases = [
          ['sun 1 perpendicular, black world', { sunLux: 1, sunDirection: [0, 1, 0] }, 1 / PI],
          ['sun 1 at 60 degrees from the normal', { sunLux: 1, sunDirection: [Math.sin(PI / 3), Math.cos(PI / 3), 0] }, Math.cos(PI / 3) / PI],
          ['no sun, a uniform white world of illuminance pi (Blender strength 1)', { sunLux: 0, skyLux: PI }, 1],
          ['100,000 lux perpendicular at EV100 15', { sunLux: 100000, sunDirection: [0, 1, 0], ev100: 15 }, (100000 / PI) * exposureOf(15)],
        ];
        for (const [name, patch, want] of cases) {
          env.frame.setLook(lookOf({ ...patch, terms }));
          const hdr = await drawLit(ctx, env);
          const got = hdrPixel(hdr, SIZE, SIZE / 2, SIZE / 2);
          for (let c = 0; c < 3; c++) ctx.assert(Math.abs(got[c] - want) <= 0.005 * want, `${name}: channel ${c} is ${got[c]}, Blender's number is ${want}`);
        }
        // the fourth case: a rough white dielectric with the BRDF on. Blender 5.2.2, Cycles, Principled BSDF (base colour 1, roughness 1, metallic 0, IOR 1.5,
        // specular level 0.5, the default multiscatter GGX), orthographic camera over the plane, Standard view transform, measured with the Blender connection:
        // sun 1 perpendicular 0.31738, sun 1 at 60 degrees 0.15936, a uniform white world of strength 1 0.99455 (the single-scatter GGX of the glTF
        // appendix gives 0.30834, 0.15478 and 0.95648: 3 to 4 % short, which is what the energy-conserving diffuse weight fixes)
        const dielectric = [
          ['rough white dielectric, sun 1 perpendicular', { sunLux: 1, sunDirection: [0, 1, 0] }, 0.31738],
          ['rough white dielectric, sun 1 at 60 degrees', { sunLux: 1, sunDirection: [Math.sin(PI / 3), Math.cos(PI / 3), 0] }, 0.15936],
          ['rough white dielectric, a uniform white world of strength 1', { sunLux: 0, skyLux: PI }, 0.99455],
        ];
        for (const [name, patch, want] of dielectric) {
          env.frame.setLook(lookOf({ ...patch, terms: TERMS.skyAmbient | TERMS.brdf }));
          const got = hdrPixel(await drawLit(ctx, env), SIZE, SIZE / 2, SIZE / 2);
          for (let c = 0; c < 3; c++) ctx.assert(Math.abs(got[c] - want) <= 0.01 * want, `${name}: channel ${c} is ${got[c]}, Blender's Principled gives ${want}`);
        }
      } finally { env.done(); }
    },
  },
  {
    name: 'lit: cards of dielectric, metal and glossy plastic are the glTF BRDF worked out by hand (sun, sky diffuse, sky specular), and the plain Lambert term when the BRDF is off',
    break: 'lit-brdf-missing-pi',
    rule: async (ctx) => {
      const w = new GlbWriter();
      const specs = [
        { x: -5, base: [0.8, 0.6, 0.3], metallic: 0, roughness: 1 },
        { x: 0, base: [0.95, 0.64, 0.54], metallic: 1, roughness: 0.35 },
        { x: 5, base: [0.2, 0.3, 0.8], metallic: 0, roughness: 0.15 },
      ];
      w.scene(specs.map((s) => w.node({ name: `card ${s.x}`, mesh: addMesh(w, gridData(1, 4), { material: material(w, s.base, { metallic: s.metallic, roughness: s.roughness }) }), translation: [s.x, 0, 0] })));
      const env = await makeEnv(ctx, { width: 128, height: 128 });
      try {
        await openBytes(env.frame, w.build());
        env.frame.camera.setLookFrom([0, 12, 0], [0, -1, 0], [0, 0, -1]);
        const look = lookOf({ sunLux: 5, sunDirection: unit([Math.sin(8 * PI / 180), Math.cos(8 * PI / 180), 0]), skyLux: 3, skyColour: [0.72, 0.84, 1.0] });
        for (const brdf of [true, false]) {
          env.frame.setLook({ ...look, terms: TERMS.skyAmbient | (brdf ? TERMS.brdf : 0) });
          const hdr = await drawLit(ctx, env);
          for (const s of specs) {
            const [x, y] = pixelOf(env.frame.camera, [s.x + 0.3, 0, 0.2], 128, 128);
            const v = rayOfPixel(env.frame.camera, x, y, 128, 128).map((c) => -c);
            const want = handLit(look, [0, 1, 0], v, s.base, s.metallic, s.roughness, { brdf }).total;
            const got = hdrPixel(hdr, 128, x, y);
            for (let c = 0; c < 3; c++) {
              ctx.assert(Math.abs(got[c] - want[c]) <= 0.015 * want[c] + 0.001, `${brdf ? 'BRDF' : 'Lambert'}, card at x = ${s.x}, channel ${c}: the HDR target holds ${got[c]}, worked out by hand ${want[c]}`);
            }
          }
        }
      } finally { env.done(); }
    },
  },
  {
    name: 'lit: the exposure comes before the clamp: the sun\'s disc at day exposure is the exposed radiance (37,800), not a clamped radiance times the exposure',
    break: 'lit-clamps-before-exposure',
    rule: async (ctx) => {
      const env = await makeEnv(ctx, { width: 64, height: 64 });
      try {
        await openBytes(env.frame, cardFile());
        const sun = unit([-0.45, 0.75, -0.48]);
        env.frame.camera.setLookFrom([0, 1, 0], sun, [0, 1, 0]);
        env.frame.camera.setPose({ fovY: 2 * PI / 180 });
        const look = lookOf({ sunLux: 100000, sunDirection: sun, skyLux: 15000, skyColour: [0.72, 0.84, 1.0], ev100: 15, terms: TERMS.skyBackground });
        env.frame.setLook(look);
        const hdr = await drawLit(ctx, env);
        const half = 0.5 * 0.53 * PI / 180;
        const disc = (100000 / (2 * PI * (1 - Math.cos(half)))) * exposureOf(15);
        ctx.assert(disc < 60000 && disc > 30000, `the disc at EV100 15 is ${disc.toFixed(0)}, inside the clamp and the half-float range`);
        const got = hdrPixel(hdr, 64, 32, 32);
        for (let c = 0; c < 3; c++) ctx.assert(Math.abs(got[c] - disc) <= 0.02 * disc, `the disc in channel ${c} is ${got[c]}, the sun's illuminance over its solid angle times the exposure is ${disc.toFixed(0)}`);
      } finally { env.done(); }
    },
  },
  {
    name: 'lit: the sun\'s disc at Night exposure (1.5e9 before the exposure) is finite and white, and the sky beside it is not',
    break: 'lit-hdr-overflow',
    rule: async (ctx) => {
      const env = await makeEnv(ctx, { width: 64, height: 64 });
      try {
        await openBytes(env.frame, cardFile());
        const sun = unit([-0.45, 0.75, -0.48]);
        env.frame.camera.setLookFrom([0, 1, 0], sun, [0, 1, 0]);
        env.frame.camera.setPose({ fovY: 2 * PI / 180 });
        // the Night preset's exposure and sky, with the sun of the day on: the radiance of the disc is far over the half-float range
        env.frame.setLook(lookOf({ sunLux: 100000, sunDirection: sun, skyLux: 3, skyColour: [0.5, 0.6, 1.0], ev100: 0, terms: TERMS.skyBackground }));
        const hdr = await drawLit(ctx, env);
        let max = 0;
        for (let i = 0; i < hdr.length; i++) {
          ctx.assert(Number.isFinite(hdr[i]), `texel ${i >> 2} channel ${i & 3} of the HDR target is ${hdr[i]}`);
          max = Math.max(max, hdr[i]);
        }
        ctx.assert(Math.abs(max - 60000) <= 64, `the disc is clamped to 60,000: the largest texel is ${max}`);
        const pic = await readPicture(env);
        const o = (32 * 64 + 32) * 4;
        ctx.eq(Array.from(pic.subarray(o, o + 3)).join(), '255,255,255', 'the disc is white in the picture');
        const corner = hdrPixel(hdr, 64, 2, 2);
        ctx.assert(corner[0] < 59000, `the sky at the edge of the view (${corner[0]}) is not disc-bright`);
      } finally { env.done(); }
    },
  },
  {
    name: 'lit: the sky is drawn only where nothing is: a card in front of the sky keeps its colour, and the sky is the normalised gradient',
    break: 'sky-overwrites-geometry',
    rule: async (ctx) => {
      const env = await makeEnv(ctx);
      try {
        await openBytes(env.frame, cardFile());
        env.frame.camera.setLookFrom([0, 2, 0], [0, -Math.sin(15 * PI / 180), -Math.cos(15 * PI / 180)], [0, 1, 0]);
        const look = lookOf({ sunLux: 0, skyLux: 8, skyColour: [0.72, 0.84, 1.0], terms: TERMS.skyAmbient | TERMS.skyBackground });
        env.frame.setLook(look);
        const hdr = await drawLit(ctx, env);
        const card = hdrPixel(hdr, SIZE, 32, 56);
        const cardWant = look.skyColour.map((c) => (look.skyLux * c) / PI); // a white card facing up under the sky: base / pi * E_sky * c * (1 + 1) / 2
        for (let c = 0; c < 3; c++) ctx.assert(Math.abs(card[c] - cardWant[c]) <= 0.02 * cardWant[c], `the card in channel ${c} is ${card[c]}, a white card under this sky is ${cardWant[c]}`);
        for (const [x, y] of [[32, 5], [10, 10], [50, 20], [32, 24]]) {
          const want = skyGradientOf(look, rayOfPixel(env.frame.camera, x, y, SIZE, SIZE));
          const got = hdrPixel(hdr, SIZE, x, y);
          for (let c = 0; c < 3; c++) ctx.assert(Math.abs(got[c] - want[c]) <= 0.02 * want[c], `the sky at ${x}, ${y} in channel ${c} is ${got[c]}, the gradient is ${want[c]}`);
        }
      } finally { env.done(); }
    },
  },
  {
    name: 'lit: the sky gradient gives a horizontal plane the look\'s sky illuminance (luminance within 1 %), has a horizon three times as bright as its zenith and a zenith deeper in colour than the sky colour, for the default, overcast and night skies',
    break: 'sky-not-normalised',
    rule: async (ctx) => {
      const N = 512;
      const input = new Float32Array(N * 4);
      for (let j = 0; j < N; j++) input[j * 4] = (j + 0.5) / N; // mu, the sine of the elevation, which is the cosine to a horizontal plane
      const kernel = `@compute @workgroup_size(1)
fn main(@builtin(global_invocation_id) id: vec3u) {
  let mu = kin[id.x].x;
  let dir = vec3f(sqrt(1.0 - mu * mu), mu, 0.0);
  // E = integral of L cos(theta) dOmega = L * mu * dmu * dphi, the gradient not depending on phi
  kout[id.x] = vec4f(skyGradient(klook, dir) * mu * (2.0 * 3.14159265358979 / 512.0), 0.0);
}`;
      const ends = new Float32Array([1, 0, 0, 0, 0, 1, 0, 0]); // the horizon and the zenith
      const endKernel = `@compute @workgroup_size(1)
fn main(@builtin(global_invocation_id) id: vec3u) {
  let q = kin[id.x];
  kout[id.x] = vec4f(skyGradient(klook, q.xyz), 0.0);
}`;
      for (const [name, look] of [
        ['default', lookOf({ skyLux: 15000, skyColour: [0.72, 0.84, 1.0] })],
        ['overcast', lookOf({ skyLux: 20000, skyColour: [0.86, 0.88, 0.92] })],
        ['night', lookOf({ skyLux: 3, skyColour: [0.5, 0.6, 1.0] })],
      ]) {
        const out = await runKernel(ctx, kernel, { look, input, outCount: N });
        const e = [0, 0, 0];
        for (let j = 0; j < N; j++) for (let c = 0; c < 3; c++) e[c] += out[j * 4 + c];
        const want = look.skyColour.map((c) => look.skyLux * c);
        ctx.assert(Math.abs(lumOf(e) - lumOf(want)) <= 0.01 * lumOf(want), `${name} sky: the gradient gives a horizontal plane ${lumOf(e).toFixed(3)} lux of luminance, the look says ${lumOf(want).toFixed(3)}`);
        for (let c = 0; c < 3; c++) ctx.assert(Math.abs(e[c] - want[c]) <= 0.02 * want[c], `${name} sky, channel ${c}: ${e[c].toFixed(3)} lux, the look says ${want[c]}`);
        const end = await runKernel(ctx, endKernel, { look, input: ends, outCount: 2 });
        const horizon = Array.from(end.subarray(0, 3));
        const zenith = Array.from(end.subarray(4, 7));
        ctx.assert(Math.abs(lumOf(horizon) / lumOf(zenith) - 3) <= 0.03, `${name} sky: the horizon is ${(lumOf(horizon) / lumOf(zenith)).toFixed(3)} times as bright as the zenith, 3 is asked for`);
        ctx.assert(zenith[2] / zenith[0] > look.skyColour[2] / look.skyColour[0] + 1e-3, `${name} sky: the zenith (blue over red ${(zenith[2] / zenith[0]).toFixed(3)}) is deeper in colour than the sky colour (${(look.skyColour[2] / look.skyColour[0]).toFixed(3)})`);
        // the numbers the CPU packs for the fragments are the ones the shader's own function gives (low, high and setting suns: the aureole's elevation gate)
        const constsKernel = `@compute @workgroup_size(1)
fn main(@builtin(global_invocation_id) id: vec3u) {
  let k = skyConstsOf(klook);
  kout[0] = k.horizon;
  kout[1] = k.zenith;
}`;
        for (const sunDirection of [unit([0.2, 0.8, 0.3]), unit([0.9, 0.05, 0.3]), unit([0.9, -0.04, 0.3]), unit([0.9, -0.3, 0.3])]) {
          const sunLook = { ...look, sunLux: 100000, sunDirection };
          const k = await runKernel(ctx, constsKernel, { look: sunLook, input: new Float32Array(4), outCount: 2 });
          const cpu = skyConstants(sunLook);
          const want = [...cpu.horizon, cpu.glow, ...cpu.zenith, 0];
          want.forEach((v, i) => ctx.assert(Math.abs(k[i] - v) <= 2e-4 * Math.abs(v) + 1e-9, `${name} sky, sun at height ${sunDirection[1].toFixed(2)}, constant ${i}: the shader gives ${k[i]}, the CPU packs ${v}`));
        }
        const hand = skyBudgetOf(look);
        for (let c = 0; c < 3; c++) {
          ctx.assert(Math.abs(horizon[c] - hand.horizon[c]) <= 0.01 * hand.horizon[c], `${name} sky, channel ${c}: the horizon is ${horizon[c]}, worked out ${hand.horizon[c]}`);
          ctx.assert(Math.abs(zenith[c] - hand.zenith[c]) <= 0.01 * hand.zenith[c], `${name} sky, channel ${c}: the zenith is ${zenith[c]}, worked out ${hand.zenith[c]}`);
        }
      }
    },
  },
  {
    name: 'lit: the height haze is the closed-form optical depth of an exponential fog (ground, 500 m and 3 km up; rising, falling, horizontal; to infinity), and a distant card is mixed toward the horizon by it',
    break: 'haze-height-sign',
    rule: async (ctx) => {
      const haze = { sigma0: 3.912 / 25000, scale: 1000, h0: 0 };
      const cases = [];
      for (const hA of [0, 500, 3000, -200]) for (const dy of [0.5, 0.02, 0, -0.02, -0.3]) for (const s of [100, 2000, 30000]) cases.push([hA, dy, s]);
      const input = new Float32Array(cases.length * 4);
      cases.forEach(([hA, dy, s], i) => input.set([hA, dy, s, 0], i * 4));
      const kernel = `@compute @workgroup_size(1)
fn main(@builtin(global_invocation_id) id: vec3u) {
  let q = kin[id.x];
  kout[id.x] = vec4f(hazeOpticalDepth(klook.haze, q.x, q.y, q.z), hazeOpticalDepthInfinite(klook.haze, q.x, q.y), 0.0, 0.0);
}`;
      const look = lookOf({ hazeVisibility: 25000, hazeScaleHeight: 1000, hazeBaseHeight: 0 });
      const out = await runKernel(ctx, kernel, { look, input, outCount: cases.length });
      cases.forEach(([hA, dy, s], i) => {
        const want = hazeNumeric(haze, hA, dy, s);
        ctx.assert(Math.abs(out[i * 4] - want) <= 0.003 * want + 1e-6, `height ${hA}, rising ${dy}, ${s} m: optical depth ${out[i * 4]}, by numerical integration ${want}`);
      });
      // a ray to infinity: the fog above the eye (a rising ray), all fog otherwise
      for (const hA of [0, 500, 3000]) {
        const i = cases.findIndex((c) => c[0] === hA && c[1] === 0.5 && c[2] === 100);
        const want = hazeNumeric(haze, hA, 0.5, 4e5); // far enough that the density has gone
        ctx.assert(Math.abs(out[i * 4 + 1] - want) <= 0.003 * want, `height ${hA}: the optical depth to infinity is ${out[i * 4 + 1]}, by numerical integration ${want}`);
      }
      // in the picture: a card 6 km wide seen from 300 m up, its pixels are the card's radiance seen through the fog toward the horizon's light
      const env = await makeEnv(ctx);
      try {
        const dark = [0.05, 0.05, 0.05]; // a dark card, so that the fog's light is far from its own
        await openBytes(env.frame, cardFile({ rgb: dark, size: 6000, cells: 1 }));
        env.frame.camera.setLookFrom([0, 300, 0], [0, -Math.sin(12 * PI / 180), -Math.cos(12 * PI / 180)], [0, 1, 0]);
        const view = lookOf({ sunLux: 0, skyLux: 10, skyColour: [0.72, 0.84, 1.0], hazeVisibility: 4000, hazeScaleHeight: 1000, hazeBaseHeight: 0, terms: TERMS.skyAmbient | TERMS.haze });
        const fog = { sigma0: 3.912 / 4000, scale: 1000, h0: 0 };
        env.frame.setLook(view);
        const hdr = await drawLit(ctx, env);
        const horizon = skyBudgetOf(view).horizon;
        const lambert = view.skyColour.map((c) => (dark[0] * view.skyLux * c) / PI);
        let checked = 0;
        for (const y of [34, 44, 54]) {
          const dir = rayOfPixel(env.frame.camera, 32, y, SIZE, SIZE);
          if (dir[1] >= -0.02) continue;
          const dist = (300 - 0) / -dir[1]; // to the plane y = 0 (the card is 6 km wide: the eye is over its middle)
          const t = Math.exp(-hazeNumeric(fog, 300, dir[1], dist));
          const got = hdrPixel(hdr, SIZE, 32, y);
          for (let c = 0; c < 3; c++) {
            const want = lambert[c] * t + horizon[c] * (1 - t);
            ctx.assert(Math.abs(got[c] - want) <= 0.02 * want, `row ${y} (${dist.toFixed(0)} m away, transmittance ${t.toFixed(3)}), channel ${c}: ${got[c]}, the fog's closed form ${want}`);
          }
          checked++;
        }
        ctx.assert(checked >= 2, `${checked} rows of the card were judged`);
      } finally { env.done(); }
    },
  },
  {
    name: 'lit: the view rays and the distance from the depth are right for a perspective matrix and for an orthographic one (parallel rays that start on the near plane)',
    break: 'ray-assumes-perspective',
    rule: async (ctx) => {
      const fwd = unit([0.3, -0.5, -1]);
      const side = unit([-fwd[2], 0, fwd[0]]); // horizontal and perpendicular to the view: the view direction crossed with +Y
      const upv = [side[1] * fwd[2] - side[2] * fwd[1], side[2] * fwd[0] - side[0] * fwd[2], side[0] * fwd[1] - side[1] * fwd[0]]; // side x view
      // orthographic, the depth convention of the design (1 on the near plane, 0 at the far end of the range), camera-relative like the frame's matrix
      const hw = 4; const hh = 3; const d0 = 3; const range = 50;
      const ortho = new Float32Array(16);
      const rows = [
        [side[0] / hw, side[1] / hw, side[2] / hw, 0],
        [upv[0] / hh, upv[1] / hh, upv[2] / hh, 0],
        [-fwd[0] / range, -fwd[1] / range, -fwd[2] / range, 1 + d0 / range],
        [0, 0, 0, 1],
      ];
      for (let r = 0; r < 4; r++) for (let c = 0; c < 4; c++) ortho[c * 4 + r] = rows[r][c];
      // perspective: the camera's own matrix
      const cam = new Camera();
      cam.setLookFrom([0, 0, 0], fwd, [0, 1, 0]);
      cam.setPose({ fovY: 70 * PI / 180 });
      const aspect = 1.6;
      const persp = cam.projection(aspect);
      const points = [[0, 0, 0.9], [0.7, -0.4, 0.5], [-0.9, 0.8, 0.12], [0.2, 0.95, 0.03], [-0.5, -0.6, 0.7]];
      const input = new Float32Array(points.length * 4);
      points.forEach((p, i) => input.set([p[0], p[1], p[2], 0], i * 4));
      const kernel = `@compute @workgroup_size(1)
fn main(@builtin(global_invocation_id) id: vec3u) {
  let p = kin[id.x];
  let ray = pixelRay(kmat, p.xy);
  kout[2u * id.x] = vec4f(ray.origin, distanceAt(kmat, p.xy, p.z));
  kout[2u * id.x + 1u] = vec4f(ray.dir, 0.0);
}`;
      const near = (a, b, eps) => Math.abs(a - b) <= eps;
      const o = await runKernel(ctx, kernel, { input, matrix: invertMat4(ortho), outCount: points.length * 2 });
      points.forEach(([nx, ny, z], i) => {
        const origin = [0, 1, 2].map((k) => side[k] * nx * hw + upv[k] * ny * hh + fwd[k] * d0);
        const dist = (1 - z) * range;
        const got = Array.from(o.subarray(i * 8, i * 8 + 4));
        const dir = Array.from(o.subarray(i * 8 + 4, i * 8 + 7));
        ctx.assert(origin.every((v, k) => near(got[k], v, 2e-4 * (1 + Math.abs(v)))), `orthographic ray ${i}: it starts at ${got.slice(0, 3)}, on the near plane under the pixel it is ${origin}`);
        ctx.assert(dir.every((v, k) => near(v, fwd[k], 1e-4)), `orthographic ray ${i}: its direction is ${dir}, the view direction is ${fwd}`);
        ctx.assert(near(got[3], dist, 2e-4 * dist + 1e-3), `orthographic ray ${i}: the distance at depth ${z} is ${got[3]}, the range says ${dist}`);
      });
      const p = await runKernel(ctx, kernel, { input, matrix: invertMat4(persp), outCount: points.length * 2 });
      const t = Math.tan(cam.fovY / 2);
      points.forEach(([nx, ny, z], i) => {
        const along = [0, 1, 2].map((k) => cam.forward[k] + cam.right[k] * nx * t * aspect + cam.up[k] * ny * t);
        const len = Math.hypot(...along);
        const dist = (cam.near / z) * len; // the view depth is near / depth; the distance along the slanted ray is that times the ray's length per unit of view depth
        const got = Array.from(p.subarray(i * 8, i * 8 + 4));
        const dir = Array.from(p.subarray(i * 8 + 4, i * 8 + 7));
        ctx.assert(near(Math.hypot(got[0], got[1], got[2]), 0, 1e-3), `perspective ray ${i}: it starts at ${got.slice(0, 3)}, at the eye`);
        ctx.assert(dir.every((v, k) => near(v, along[k] / len, 2e-4)), `perspective ray ${i}: its direction is ${dir}, through the pixel it is ${along.map((v) => v / len)}`);
        ctx.assert(near(got[3], dist, 3e-4 * dist), `perspective ray ${i}: the distance at depth ${z} is ${got[3]}, expected ${dist}`);
      });
      // the fragment's shortcut (`fragmentRay`, `fragmentDistance`): in a perspective view the direction and the distance come from the camera-relative position alone,
      // an orthographic one (the flag `packLit` sets from the projection matrix) takes the matrix path
      const shortcut = `@compute @workgroup_size(1)
fn main(@builtin(global_invocation_id) id: vec3u) {
  if ((id.x & 1u) == 1u) { return; }
  let q = kin[id.x];
  let rel = kin[id.x + 1u].xyz;
  let view = LitView(kmat, vec4f(0.0), vec4f(0.0, 0.0, 1.5, q.w));
  let ray = fragmentRay(view, rel, q.xy);
  kout[id.x] = vec4f(ray.dir, fragmentDistance(view, rel, q.xy, q.z, ray));
  kout[id.x + 1u] = vec4f(ray.origin, 0.0);
}`;
      const quads = new Float32Array(points.length * 8);
      points.forEach(([nx, ny, z], i) => {
        const along = [0, 1, 2].map((k) => cam.forward[k] + cam.right[k] * nx * t * aspect + cam.up[k] * ny * t);
        const len = Math.hypot(...along);
        const dist = (cam.near / z) * len;
        quads.set([nx, ny, z, 0], i * 8);
        quads.set([along[0] / len * dist, along[1] / len * dist, along[2] / len * dist, 0], i * 8 + 4);
      });
      const sp = await runKernel(ctx, shortcut, { input: quads, matrix: invertMat4(persp), outCount: points.length * 2 });
      points.forEach(([nx, ny, z], i) => {
        const along = [0, 1, 2].map((k) => cam.forward[k] + cam.right[k] * nx * t * aspect + cam.up[k] * ny * t);
        const len = Math.hypot(...along);
        const dist = (cam.near / z) * len;
        const got = Array.from(sp.subarray(i * 8, i * 8 + 4));
        ctx.assert(got.slice(0, 3).every((v, k) => near(v, along[k] / len, 2e-4)) && near(got[3], dist, 3e-4 * dist), `perspective shortcut ${i}: direction ${got.slice(0, 3)} and distance ${got[3]}, expected ${along.map((v) => v / len)} and ${dist}`);
      });
      const orthoQuads = new Float32Array(points.length * 8);
      points.forEach(([nx, ny, z], i) => orthoQuads.set([nx, ny, z, 1], i * 8));
      const so = await runKernel(ctx, shortcut, { input: orthoQuads, matrix: invertMat4(ortho), outCount: points.length * 2 });
      points.forEach(([nx, ny, z], i) => {
        const origin = [0, 1, 2].map((k) => side[k] * nx * hw + upv[k] * ny * hh + fwd[k] * d0);
        const got = Array.from(so.subarray(i * 8, i * 8 + 4));
        const start = Array.from(so.subarray(i * 8 + 4, i * 8 + 7));
        ctx.assert(got.slice(0, 3).every((v, k) => near(v, fwd[k], 1e-4)) && near(got[3], (1 - z) * range, 2e-4 * range + 1e-3) && origin.every((v, k) => near(start[k], v, 2e-4 * (1 + Math.abs(v)))), `orthographic shortcut ${i}: direction ${got.slice(0, 3)}, distance ${got[3]}, origin ${start}`);
      });
      // the flag of the Lit uniform follows the projection matrix: w of the last row is 0 for a perspective one, 1 for an orthographic one
      const flagOf = (matrix) => new Float32Array(packLit(DEFAULT_LOOK, {}, { projection: () => matrix, eye: [0, 0, 0] }, { width: 64, height: 64 }))[59];
      ctx.eq(`${flagOf(persp)},${flagOf(ortho)}`, '0,1', 'the uniform marks an orthographic projection (size.w)');
    },
  },
  {
    name: 'lit: the wire overlay draws dark ink on a light fill, leaves every pixel off the lines as it was, and is gone when the toggle is off',
    break: 'lit-wire-overlay-missing',
    rule: async (ctx) => {
      const env = await makeEnv(ctx, { width: 128, height: 128 });
      try {
        await openBytes(env.frame, cardFile({ cells: 4 }));
        env.frame.camera.setLookFrom([0, 12, 0], [0, -1, 0], [0, 0, -1]);
        env.frame.setLook({ ...DEFAULT_LOOK });
        env.frame.setToggles({ wire: false });
        await drawLit(ctx, env);
        const off = await readPicture(env);
        env.frame.setToggles({ wire: true });
        await drawLit(ctx, env);
        const on = await readPicture(env);
        let changed = 0;
        let darkest = 255;
        let fill = 0;
        for (let i = 0; i < 128 * 128; i++) {
          const a = off[i * 4 + 1];
          const b = on[i * 4 + 1];
          fill = Math.max(fill, a);
          if (a !== b) { changed++; darkest = Math.min(darkest, b); }
        }
        ctx.assert(fill > 180, `the fill is light (${fill})`);
        ctx.assert(changed > 300, `the overlay changes ${changed} pixels (its lines)`);
        ctx.assert(changed < 128 * 128 * 0.2, `the overlay changes ${changed} of ${128 * 128} pixels: lines, not a tint`);
        ctx.assert(darkest < 60, `a line is dark ink on a light fill (darkest ${darkest})`);
        env.frame.setToggles({ wire: false });
        await drawLit(ctx, env);
        const again = await readPicture(env);
        ctx.eq(again.every((v, i) => v === off[i]), true, 'with the toggle off again the picture is the first one');
      } finally { env.done(); }
    },
  },
  {
    name: 'lit: draws the work items Flat draws, in every raster bucket, with occlusion on and off',
    break: 'lit-changes-cull',
    rule: async (ctx) => {
      const w = new GlbWriter();
      const box = addMesh(w, boxData(), { material: material(w, [0.9, 0.3, 0.2]) });
      const card = addMesh(w, { positions: new Float32Array([-1, -1, 0, 1, -1, 0, 1, 1, 0, -1, 1, 0]), indices: new Uint16Array([0, 1, 2, 0, 2, 3]), min: [-1, -1, 0], max: [1, 1, 0] }, { material: material(w, [0.3, 0.4, 0.9], { doubleSided: true }) });
      w.scene([
        w.node({ name: 'plain', mesh: box, translation: [-3, 0.5, 0] }),
        w.node({ name: 'mirrored', mesh: box, translation: [3, 0.5, 0], scale: [-1, 1, 1] }),
        w.node({ name: 'two sided', mesh: card, translation: [0, 1.2, -3], rotation: [0, 1, 0, 0] }),
      ]);
      const bytes = w.build();
      for (const occlusion of [true, false]) {
        const env = await makeEnv(ctx, { occlusion });
        const where = `occlusion ${occlusion ? 'on' : 'off'}`;
        try {
          await openBytes(env.frame, bytes);
          env.frame.camera.setView({ target: [0, 1, 0], distance: 11, azimuth: 0.3, elevation: 0.4 });
          const sets = {};
          let flat = null; // Flat's pixels that are not the background (the corner pixel is background)
          let lit = null; // Lit's pixels that something was drawn on: the sky's alpha is 0, everything drawn has a sky share
          for (const mode of ['flat', 'lit', 'flat']) {
            ctx.assert(await showMode(env.frame, mode), `${mode} is shown`);
            drawFrames(env.frame);
            await env.device.queue.onSubmittedWorkDone();
            const rb = await env.frame.culler.readBack();
            sets[mode] = JSON.stringify(rb.lists.flatMap((l) => Array.from(l)).sort((a, b) => a - b));
            ctx.eq(rb.drawn, 3, `${where}, ${mode}: the cull drew ${rb.drawn} work items, the scene has 3`);
            if (mode === 'flat') {
              const pic = await readPicture(env);
              flat = Array.from({ length: SIZE * SIZE }, (_, i) => (pic[i * 4] !== pic[0] || pic[i * 4 + 1] !== pic[1] || pic[i * 4 + 2] !== pic[2] ? 1 : 0));
            } else if (mode === 'lit') {
              const hdr = await readHdr(env.device, env.lit.debug().hdr, SIZE, SIZE);
              lit = Array.from({ length: SIZE * SIZE }, (_, i) => (hdr[i * 4 + 3] > 1e-4 ? 1 : 0));
            }
          }
          ctx.eq(sets.lit, sets.flat, `${where}: the set of drawn work items in Lit is Flat's`);
          let missing = 0;
          let extra = 0;
          for (let i = 0; i < SIZE * SIZE; i++) {
            if (flat[i] === 1 && lit[i] === 0) missing++;
            if (flat[i] === 0 && lit[i] === 1) extra++;
          }
          ctx.assert(missing + extra <= 2, `${where}: ${missing} pixels are geometry in Flat and sky in Lit, ${extra} the other way round (a bucket not drawn?)`);
          ctx.assert(flat.reduce((a, b) => a + b, 0) > 60, `${where}: the picture has the three items in it`);
        } finally { env.done(); }
      }
    },
  },
  {
    name: 'lit: each hook of the call sites is called in its place, in an environment with the stub texts of the lookups (the layouts of the spy are the only ones): shadows before the view\'s cull 1, blend after the opaque buckets, AO between the resolve and the composite; the layouts follow what the hooks declare, and progress is the smallest of theirs',
    break: 'lit-hook-not-called',
    rule: async (ctx) => {
      const log = [];
      const spy = spyHooks(log, { progress: [0.7, 0.4, 0.9], needsDepth: true });
      testShaders ||= await loadTestShaders([LIT_WGSL]);
      const env = await makeEnv(ctx, { hooks: { shadows: spy.shadows, ao: spy.ao, materials: spy.materials }, extra: { shaders: spyShaderTexts(testShaders, STUB_TEXTS) } });
      try {
        await openBytes(env.frame, cardFile());
        env.frame.camera.setLookFrom([0, 10, 0], [0, -1, 0], [0, 0, -1]);
        // (not `showMode`: it waits for progress 1, and the hooks say 0.4)
        const shown = env.frame.setViewMode('lit');
        for (let i = 0; i < 400 && env.frame.viewMode !== 'lit'; i++) { await wait(5); env.frame.renderFrame(); }
        ctx.assert(await shown, 'Lit is shown');
        for (const name of ['shadows', 'ao', 'materials']) ctx.assert(log.includes(`${name}.init`), `${name}.init was called with the context`);
        ctx.assert(log.indexOf('shadows.init') < log.indexOf('materials.bucketStates'), 'the bucket states are asked for after the hooks are initialised');
        ctx.eq(env.lit.debug().states.length, 4, 'a pipeline for every bucket state the materials hook declares');
        // one frame, with the view's cull passes recorded
        const c = env.frame.culler;
        for (const [method, name] of [['encodeFirst', 'cull1'], ['buildPyramid', 'pyramid'], ['encodeSecond', 'cull2']]) {
          const orig = c[method].bind(c);
          c[method] = (...args) => { log.push(name); return orig(...args); };
        }
        log.length = 0;
        env.frame.renderFrame();
        ctx.eq(log.join(' '), 'shadows.encode cull1 pyramid cull2 materials.drawBlend ao.encode', 'the order in which the frame meets the hooks');
        ctx.assert(spy.shadowFrame.pass === undefined && spy.shadowFrame.encoder, 'shadows.encode is given the frame record, before any pass');
        ctx.assert(spy.blendFrame.pass === 'second' && spy.blendPass && typeof spy.blendPass.drawIndirect === 'function', 'drawBlend is given the open pass of the second phase');
        ctx.assert(spy.hdr && spy.hdr.texture === env.lit.debug().hdr && spy.hdr.view, 'ao.encode is given the resolved HDR target');
        ctx.eq(spy.aoFrame.keepDepth, true, 'the depth is kept for the AO that asked for it');
        ctx.eq(env.lit.keepDepth(), true, 'keepDepth follows ao.needsDepth()');
        ctx.eq(env.lit.progress(), 0.4, 'progress is the smallest of the hooks\'');
        ctx.eq(env.frame.progress(), 0.4, 'and so is the frame\'s while Lit is shown');
        await env.device.queue.onSubmittedWorkDone(); // a GPU error (a layout the hooks' entries do not fit, a draw out of range) is a failure of the run
      } finally { env.done(); }
    },
  },
  {
    name: 'lit: the environment of the hook spy brings the stub texts of the three lookups and its own entries: Lit is shown with the layouts of the spy whatever the real lookups bind (the real texts give a shader that these layouts do not fit)',
    break: 'lit-spy-real-wgsl',
    rule: async (ctx) => {
      testShaders ||= await loadTestShaders([LIT_WGSL]);
      const spy = spyHooks([], { progress: [1, 1, 1] });
      const env = await makeEnv(ctx, { hooks: { shadows: spy.shadows, ao: spy.ao, materials: spy.materials }, extra: { shaders: spyShaderTexts(testShaders, STUB_TEXTS) } });
      try {
        await openBytes(env.frame, cardFile());
        env.frame.camera.setLookFrom([0, 10, 0], [0, -1, 0], [0, 0, -1]);
        ctx.assert(await showMode(env.frame, 'lit'), 'Lit is shown with the spy hooks');
        await env.device.queue.onSubmittedWorkDone();
      } finally { env.done(); }
    },
  },
  {
    name: 'lit: a term flag that is off removes exactly that term: sky ambient, BRDF, the sky background, and the wire overlay',
    break: 'lit-term-mask-ignored',
    rule: async (ctx) => {
      const env = await makeEnv(ctx, { width: 64, height: 64 });
      try {
        const base = [0.8, 0.6, 0.3];
        await openBytes(env.frame, cardFile({ rgb: base, metallic: 0, roughness: 0.5, cells: 4 }));
        env.frame.camera.setLookFrom([0, 12, 0], [0, -1, 0], [0, 0, -1]);
        const look = lookOf({ sunLux: 5, sunDirection: unit([Math.sin(30 * PI / 180), Math.cos(30 * PI / 180), 0]), skyLux: 3, skyColour: [0.72, 0.84, 1.0] });
        const [x, y] = [30, 30];
        const v = rayOfPixel(env.frame.camera, x, y, 64, 64).map((c) => -c);
        for (const [name, mask, opts] of [
          ['BRDF and sky ambient', TERMS.brdf | TERMS.skyAmbient, { brdf: true, sky: true }],
          ['BRDF, no sky ambient', TERMS.brdf, { brdf: true, sky: false }],
          ['Lambert, with sky ambient', TERMS.skyAmbient, { brdf: false, sky: true }],
          ['Lambert, no sky ambient', 0, { brdf: false, sky: false }],
        ]) {
          env.frame.setLook({ ...look, terms: mask });
          const hdr = await drawLit(ctx, env);
          const want = handLit(look, [0, 1, 0], v, base, 0, 0.5, opts).total;
          const got = hdrPixel(hdr, 64, x, y);
          for (let c = 0; c < 3; c++) ctx.assert(Math.abs(got[c] - want[c]) <= 0.015 * want[c] + 1e-3, `${name}, channel ${c}: ${got[c]}, worked out ${want[c]}`);
        }
        // the sky background: the gradient with its flag, the flat sky colour without it
        env.frame.camera.setLookFrom([0, 1, 0], [0, 0.6, -0.8], [0, 1, 0]);
        const sky = { ...look, sunLux: 0, skyLux: 6 };
        const dir = rayOfPixel(env.frame.camera, 32, 12, 64, 64);
        for (const [name, mask, want] of [
          ['with the sky background', TERMS.skyBackground, skyGradientOf(sky, dir)],
          ['without it', 0, sky.skyColour.map((c) => (sky.skyLux * c) / PI)],
        ]) {
          env.frame.setLook({ ...sky, terms: mask });
          const got = hdrPixel(await drawLit(ctx, env), 64, 32, 12);
          for (let c = 0; c < 3; c++) ctx.assert(Math.abs(got[c] - want[c]) <= 0.015 * want[c], `the sky ${name}, channel ${c}: ${got[c]}, expected ${want[c]}`);
        }
        // the wire overlay: asked for by the toggle, drawn only when the mask allows it
        env.frame.camera.setLookFrom([0, 12, 0], [0, -1, 0], [0, 0, -1]);
        env.frame.setToggles({ wire: false });
        env.frame.setLook({ ...look, terms: TERMS.brdf | TERMS.skyAmbient });
        await drawLit(ctx, env);
        const plain = await readPicture(env);
        env.frame.setToggles({ wire: true });
        await drawLit(ctx, env);
        ctx.eq((await readPicture(env)).every((p, i) => p === plain[i]), true, 'a look whose mask has no wire flag draws no overlay, whatever the toggle says');
        env.frame.setLook({ ...look, terms: TERMS.brdf | TERMS.skyAmbient | TERMS.wire });
        await drawLit(ctx, env);
        const wired = await readPicture(env);
        ctx.assert(wired.some((p, i) => p !== plain[i]), 'with the flag in the mask the overlay is drawn');
      } finally { env.done(); }
    },
  },
  {
    name: 'lit: a switch into Lit draws one frame and the loop goes idle; a picture that is not complete is drawn once more, and the loop stays idle after it',
    break: 'lit-progress-never-done',
    rule: async (ctx) => {
      const clock = { t: 1000 };
      const env = await makeEnv(ctx, { extra: { now: () => clock.t, maxFramesInFlight: Infinity } });
      try {
        await env.frame.warmModes();
        await openBytes(env.frame, cardFile());
        const sched = fakeScheduler();
        env.frame.start(sched);
        drain(sched, clock);
        ctx.assert(sched.pending === null, 'idle before the switch');
        const frames = env.frame.frames;
        const p = env.frame.setViewMode('lit');
        for (let i = 0; i < 400 && !sched.pending; i++) await wait(5);
        ctx.assert(sched.pending !== null, 'the switch asked for a frame');
        const ticks = drain(sched, clock);
        ctx.eq(env.frame.frames - frames, 1, `frames drawn for the switch (${ticks} ticks)`);
        ctx.eq(env.frame.viewMode, 'lit', 'Lit drew it');
        ctx.assert(sched.pending === null, 'the loop is idle again');
        ctx.assert(await p === true, 'resolved');
        env.frame.setLook({ ...env.frame.look, ev100: 14 }); // a change draws once and idles
        const before = env.frame.frames;
        drain(sched, clock);
        ctx.eq(env.frame.frames - before, 1, 'a change of the look draws one frame');
        ctx.assert(sched.pending === null, 'and the loop is idle again');
      } finally { env.done(); }
    },
  },
  {
    name: 'lit: the targets are made in the warm-up after the first picture, not at the switch, and the switch makes no texture; "preparing" lasts until Lit\'s first frame is done',
    break: 'lit-targets-at-switch',
    rule: async (ctx) => {
      const env = await makeEnv(ctx, { width: 96, height: 64 });
      const made = [];
      const create = env.device.createTexture.bind(env.device);
      try {
        await openBytes(env.frame, cardFile());
        env.frame.renderFrame(); // the first picture starts the warm-up
        await env.frame.warmModes();
        ctx.assert(env.lit && env.lit.debug().hdr !== null, 'Lit has its targets before any switch');
        ctx.eq(env.lit.debug().targetBytes, 96 * 64 * 8 * 5, 'the targets are an rgba16float multisampled colour and its resolve');
        env.device.createTexture = (d) => { made.push(d.label || '?'); return create(d); };
        const p = env.frame.setViewMode('lit');
        ctx.eq(env.frame.preparing, 'lit', 'preparing from the call');
        drawFrames(env.frame, 1);
        ctx.eq(env.frame.viewMode, 'lit', 'Lit is shown by the next frame');
        await p;
        ctx.eq(env.frame.preparing, null, 'preparing ends when the first frame of Lit is done');
        ctx.eq(made.join(), '', 'no texture was made by the switch or by its first frame');
      } finally { env.device.createTexture = create; env.done(); }
    },
  },
  {
    name: 'lit: the lines of lit.wgsl that belong to the wire overlay or the textures are in the module of the pipelines that need them and in no other',
    break: 'lit-set-lines-kept',
    rule: async (ctx) => {
      testShaders ||= await loadTestShaders([LIT_WGSL]);
      const text = testShaders.lit;
      const plain = litText(text, { wire: false, tex: false });
      const wire = litText(text, { wire: true, tex: false });
      const tex = litText(text, { wire: false, tex: true });
      ctx.assert(!plain.includes('wireEdge') && !plain.includes('o.bary') && !plain.includes('fetchUv'), 'the plain module has neither the overlay nor the texture lines');
      ctx.assert(wire.includes('wireEdge') && wire.includes('o.bary') && !wire.includes('fetchUv'), 'the overlay module has the overlay lines only');
      ctx.assert(tex.includes('fetchUv') && tex.includes('o.material') && !tex.includes('wireEdge'), 'the texture module has the texture lines only');
      // all three compile (a stripped line may not be the only user of a name)
      const { device } = await ctx.gpu();
      const { composeShader } = await import('../src/core/shadertext.js');
      for (const [name, t] of [['plain', plain], ['wire', wire], ['tex', tex]]) {
        const module = device.createShaderModule({ code: composeShader(testShaders.scene, ['types', 'frame', 'pool', 'pull', 'bindings', 'attrs', 'vertex'], { pages: 1, extra: [shadingText(testShaders), testShaders.edges, testShaders.shadowlookup, testShaders.material, t].join('\n') }) });
        const info = await module.getCompilationInfo();
        ctx.assert(info.messages.every((m) => m.type !== 'error'), `the ${name} module does not compile: ${info.messages.map((m) => `${m.lineNum}: ${m.message}`).join('; ')}`);
      }
    },
  },
  {
    name: 'lit: a blended bucket is drawn by fsBlend over what is behind it (colour times alpha plus the colour behind times one minus alpha, the sky share times one minus alpha), from the lists of phase 1 and of phase 2',
    break: 'blend-phase1-skipped',
    rule: async (ctx) => {
      testShaders ||= await loadTestShaders([LIT_WGSL]);
      const shaders = { ...testShaders, material: testShaders.material.replace('s.alpha = 1.0;', 's.alpha = 0.5;') };
      ctx.assert(shaders.material !== testShaders.material, 'the stub surface has an alpha to change');
      const w = new GlbWriter();
      const ground = addMesh(w, gridData(1, 40), { material: material(w, [0.8, 0.2, 0.1]) });
      const quad = addMesh(w, gridData(1, 2), { material: material(w, [0.1, 0.7, 0.2], { doubleSided: true }) });
      w.scene([
        w.node({ name: 'ground', mesh: ground, translation: [0, -0.3, 0] }),
        w.node({ name: 'left', mesh: quad, translation: [-3, 0, 0] }),
        w.node({ name: 'right', mesh: quad, translation: [3, 0, 0] }),
      ]);
      // bucket 2 (the double-sided one) is the blend bucket: its draw is `draw(2)`, from the lists of both phases
      const states = [{ cullMode: 'back', frontFace: 'ccw', double: false }, { cullMode: 'back', frontFace: 'cw', double: false }, { cullMode: 'none', frontFace: 'ccw', double: true, blend: true }];
      const materials = { init() {}, bucketStates: () => states, wantsTextures: () => false, groupLayout: () => null, cullOptions: () => undefined, drawBlend(pass, f, draw) { draw(2); }, progress: () => 1, dispose() {} };
      const env = await makeEnv(ctx, { hooks: { materials }, extra: { shaders } });
      try {
        await openBytes(env.frame, w.build());
        const look = lookOf({ sunLux: 0, skyLux: 8, skyColour: [1, 1, 1], terms: TERMS.skyAmbient });
        env.frame.setLook(look);
        ctx.assert(await showMode(env.frame, 'lit'), 'Lit is shown');
        const cam = env.frame.camera;
        cam.setLookFrom([-6, 10, 0], [0, -1, 0], [0, 0, -1]); // only the left quad is in view, for a few frames: the next frame finds it visible in the last one
        drawFrames(env.frame, 4);
        cam.setLookFrom([0, 10, 0], [0, -1, 0], [0, 0, -1]); // both: the left quad from the lists of phase 1, the right one, new, from phase 2
        env.frame.renderFrame();
        await env.device.queue.onSubmittedWorkDone();
        const rb = await env.frame.culler.readBack();
        ctx.eq(`${rb.phases[0].counts[2]},${rb.phases[1].counts[2]}`, '1,1', 'the blend bucket has the left quad in the lists of phase 1 and the right one in those of phase 2');
        const hdr = await readHdr(env.device, env.lit.debug().hdr, SIZE, SIZE);
        const k = look.skyLux / PI; // a white card facing up under the sky
        const behind = [0.8, 0.2, 0.1].map((c) => c * k);
        const front = [0.1, 0.7, 0.2].map((c) => c * k);
        for (const [name, x] of [['the quad of phase 1', -3], ['the quad of phase 2', 3]]) {
          const [px, py] = pixelOf(cam, [x, 0, 0], SIZE, SIZE);
          const got = hdrPixel(hdr, SIZE, px, py);
          for (let c = 0; c < 3; c++) {
            const want = 0.5 * front[c] + 0.5 * behind[c];
            ctx.assert(Math.abs(got[c] - want) <= 0.02 * want + 0.002, `${name}, channel ${c}: ${got[c]}, half the quad's colour and half what is behind it is ${want}`);
          }
          ctx.assert(Math.abs(got[3] - 0.5) <= 0.01, `${name}: the sky share is ${got[3]}, half of what is behind it (all sky light) is 0.5`);
        }
        const [gx, gy] = pixelOf(cam, [0, -0.3, 4], SIZE, SIZE);
        const bare = hdrPixel(hdr, SIZE, gx, gy);
        for (let c = 0; c < 3; c++) ctx.assert(Math.abs(bare[c] - behind[c]) <= 0.02 * behind[c], `the ground beside the quads, channel ${c}: ${bare[c]}, ${behind[c]}`);
      } finally { env.done(); }
    },
  },
  {
    name: 'lit: two Lit renderers of one device share one set of HDR targets (two textures, not four), and draw the same picture from it',
    break: 'lit-targets-per-instance',
    rule: async (ctx) => {
      let a = null;
      let b = null;
      const env = await makeFrame(ctx, { width: 96, height: 64, wgsl: [LIT_WGSL], renderers: { lit: () => (a = createLitRenderer()), lit2: () => (b = createLitRenderer()) } });
      const made = [];
      const create = env.device.createTexture.bind(env.device);
      try {
        await openBytes(env.frame, cardFile());
        env.frame.renderFrame();
        env.device.createTexture = (d) => { made.push(d.label || '?'); return create(d); };
        await env.frame.warmModes();
        env.device.createTexture = create;
        ctx.eq(made.filter((l) => l.startsWith('lit hdr')).length, 2, `the warm-up of two Lit renderers made ${made.filter((l) => l.startsWith('lit hdr')).join(', ')}`);
        ctx.assert(a && b && a.debug().hdr !== null && a.debug().hdr === b.debug().hdr, 'both renderers hold the same resolve target');
        const pics = [];
        for (const mode of ['lit', 'lit2', 'lit']) {
          ctx.assert(await showMode(env.frame, mode), `${mode} is shown`);
          drawFrames(env.frame);
          pics.push(await readPixels(env.device, env.target.texture, 96, 64));
        }
        ctx.eq(pics[1].every((v, i) => v === pics[0][i]) && pics[2].every((v, i) => v === pics[0][i]), true, 'the pictures of the two renderers, and of the first one again, are the same');
      } finally { env.device.createTexture = create; env.done(); }
    },
  },
  {
    name: 'lit: the composite applies a filmic tone curve after the exposure (mid-grey 0.18 to the curve\'s value, the highlights roll off and do not clip below the HDR maximum), and the HDR target is the exposed radiance',
    break: 'lit-no-tone-curve',
    rule: async (ctx) => {
      // the published fit of an ACES-like curve (Narkowicz: a 2.51, b 0.03, c 2.43, d 0.59, e 0.14), its numerator scaled by c / a so that it approaches 1
      const curve = (x) => { const s = 2.43 / 2.51; return (x * (2.51 * s * x + 0.03 * s)) / (x * (2.43 * x + 0.59) + 0.14); };
      const encode = (v) => 255 * (v <= 0.0031308 ? 12.92 * v : 1.055 * v ** (1 / 2.4) - 0.055);
      ctx.assert(Math.abs(curve(0.18) - 0.2584) < 1e-3, 'the curve is the documented one: mid-grey 0.18 maps to 0.2584');
      const env = await makeEnv(ctx);
      try {
        await openBytes(env.frame, cardFile());
        env.frame.camera.setLookFrom([0, 10, 0], [0, -1, 0], [0, 0, -1]);
        const values = [];
        for (const x of [0.18, 1, 2, 4, 8, 16]) {
          env.frame.setLook(lookOf({ sunLux: PI * x, sunDirection: [0, 1, 0], terms: TERMS.skyAmbient })); // a white card under it: radiance x at exposure 1
          const hdr = await drawLit(ctx, env);
          const got = hdrPixel(hdr, SIZE, 32, 32);
          ctx.assert(Math.abs(got[1] - x) <= 0.005 * x, `the HDR target holds the exposed radiance ${got[1]}, ${x} was lit`);
          const pic = await readPicture(env);
          const o = (32 * SIZE + 32) * 4;
          const want = encode(curve(x));
          ctx.assert(Math.abs(pic[o + 1] - want) <= 1.01, `radiance ${x}: the picture is ${pic[o + 1]}, the curve gives ${want.toFixed(1)}`);
          values.push(pic[o + 1]);
        }
        ctx.assert(values.every((v, i) => i === 0 || v > values[i - 1]), `the highlights roll off and keep growing: ${values.join(', ')}`);
        ctx.assert(values[3] < 250, `radiance 4 is not clipped to white (${values[3]})`);
      } finally { env.done(); }
    },
  },
  {
    name: 'lit: the haze toward a low sun has no band at the horizon line: distant ground seen over the aureole is fogged toward the horizon light plus the sun\'s glow, whichever way the ray points',
    break: 'haze-glow-gated-by-ray',
    rule: async (ctx) => {
      const env = await makeEnv(ctx);
      try {
        const dark = [0.05, 0.05, 0.05];
        await openBytes(env.frame, cardFile({ rgb: dark, size: 40000, cells: 1 }));
        env.frame.camera.setLookFrom([0, 300, 0], [0, -Math.sin(4 * PI / 180), -Math.cos(4 * PI / 180)], [0, 1, 0]);
        const sun = [0, Math.sin(6 * PI / 180), -Math.cos(6 * PI / 180)]; // 6 degrees up, straight ahead: 10 degrees over the view axis
        const view = lookOf({ sunLux: 100000, sunDirection: sun, skyLux: 10000, skyColour: [0.72, 0.84, 1.0], hazeVisibility: 8000, hazeScaleHeight: 1000, hazeBaseHeight: 0, terms: TERMS.skyAmbient | TERMS.haze });
        env.frame.setLook(view);
        const hdr = await drawLit(ctx, env);
        const fog = { sigma0: 3.912 / 8000, scale: 1000, h0: 0 };
        const horizon = skyBudgetOf(view).horizon;
        const g = 0.8;
        const lambert = dark.map((b, c) => (b / PI) * (view.sunLux * sun[1] + view.skyLux * view.skyColour[c]));
        const rows = [];
        for (let y = 0; y < SIZE; y++) { const d = rayOfPixel(env.frame.camera, 32, y, SIZE, SIZE); if (d[1] < -0.03 && d[1] > -0.2) rows.push(y); }
        ctx.assert(rows.length >= 4, `${rows.length} rows of the ground are under the horizon line by more than 1.7 degrees`);
        let strongest = 0;
        for (const y of rows) {
          const dir = rayOfPixel(env.frame.camera, 32, y, SIZE, SIZE);
          const dist = 300 / -dir[1];
          const t = Math.exp(-hazeNumeric(fog, 300, dir[1], dist));
          const hg = (1 - g * g) / (4 * PI * (1 + g * g - 2 * g * dot(dir, sun)) ** 1.5);
          const glow = view.sunLux * 0.02 * hg;
          strongest = Math.max(strongest, (glow * (1 - t)) / horizon[1]);
          const got = hdrPixel(hdr, SIZE, 32, y);
          for (let c = 0; c < 3; c++) {
            const want = lambert[c] * t + (horizon[c] + glow) * (1 - t);
            ctx.assert(Math.abs(got[c] - want) <= 0.02 * want, `row ${y} (${dist.toFixed(0)} m, ${(Math.asin(-dir[1]) * 180 / PI).toFixed(1)} degrees under the horizon), channel ${c}: ${got[c]}, the fog's light with the glow ${want}`);
          }
        }
        ctx.assert(strongest > 0.15, `the glow is ${(strongest * 100).toFixed(0)} % of the horizon light at its strongest row: the test sees it`);
      } finally { env.done(); }
    },
  },
  {
    name: 'lit: the HDR clamp takes a NaN as 0, a negative as 0, and infinity and the very large as 60,000, after the exposure',
    break: 'hdr-nan-passes',
    rule: async (ctx) => {
      const input = new Float32Array([NaN, 1, 2, 0, -0.5, 70000, Infinity, 0, 0.25, 0.5, 100, 0, -Infinity, NaN, 40000, 0]);
      const kernel = `@compute @workgroup_size(1)
fn main(@builtin(global_invocation_id) id: vec3u) {
  kout[id.x] = vec4f(toHdr(kin[id.x].xyz, 2.0), 0.0);
}`;
      const out = await runKernel(ctx, kernel, { input, outCount: 4 });
      const want = [[0, 2, 4], [0, 60000, 60000], [0.5, 1, 200], [0, 0, 60000]];
      want.forEach((row, i) => row.forEach((v, c) => ctx.assert(Number.isFinite(out[i * 4 + c]) && Math.abs(out[i * 4 + c] - v) <= 1e-4 * v + 1e-6, `value ${i}, channel ${c}: ${out[i * 4 + c]}, expected ${v}`)));
    },
  },
  {
    name: 'lit: until J7c a material with a metallicRoughnessTexture is lit as a dielectric (metallic 0, its roughness factor), one without it as the metal its factor says',
    break: 'lit-metallic-texture-ignored',
    rule: async (ctx) => {
      const w = new GlbWriter();
      w.image({ uri: 'data:image/png;base64,iVBORw0KGgo=' });
      w.texture({ source: 0 });
      const base = [0.95, 0.64, 0.54];
      const specs = [{ x: -3, textured: true }, { x: 3, textured: false }];
      w.scene(specs.map((s) => w.node({
        name: `card ${s.x}`,
        mesh: addMesh(w, gridData(1, 4), { material: w.material({ pbrMetallicRoughness: { baseColorFactor: [...base, 1], metallicFactor: 1, roughnessFactor: 0.5, ...(s.textured ? { metallicRoughnessTexture: { index: 0 } } : {}) } }) }),
        translation: [s.x, 0, 0],
      })));
      const env = await makeEnv(ctx, { width: 128, height: 128 });
      try {
        await openBytes(env.frame, w.build());
        env.frame.camera.setLookFrom([0, 12, 0], [0, -1, 0], [0, 0, -1]);
        const look = lookOf({ sunLux: 5, sunDirection: unit([Math.sin(8 * PI / 180), Math.cos(8 * PI / 180), 0]), skyLux: 3, skyColour: [0.72, 0.84, 1.0], terms: TERMS.skyAmbient | TERMS.brdf });
        env.frame.setLook(look);
        const hdr = await drawLit(ctx, env);
        for (const s of specs) {
          const [x, y] = pixelOf(env.frame.camera, [s.x + 0.3, 0, 0.2], 128, 128);
          const v = rayOfPixel(env.frame.camera, x, y, 128, 128).map((c) => -c);
          const want = handLit(look, [0, 1, 0], v, base, s.textured ? 0 : 1, 0.5).total;
          const got = hdrPixel(hdr, 128, x, y);
          for (let c = 0; c < 3; c++) ctx.assert(Math.abs(got[c] - want[c]) <= 0.015 * want[c] + 0.001, `the card ${s.textured ? 'with' : 'without'} a metallicRoughnessTexture, channel ${c}: ${got[c]}, worked out ${want[c]}`);
        }
      } finally { env.done(); }
    },
  },
  {
    name: 'lit: the BRDF at a grazing view (70 degrees) and a grazing sun (60 degrees) is the glTF BRDF worked out by hand, for a rough dielectric, a metal and a glossy plastic, with the sun behind the card and beside it',
    break: 'lit-fresnel-on-nv',
    rule: async (ctx) => {
      const w = new GlbWriter();
      const specs = [
        { x: -5, base: [0.8, 0.6, 0.3], metallic: 0, roughness: 0.8 },
        { x: 0, base: [0.95, 0.64, 0.54], metallic: 1, roughness: 0.35 },
        { x: 5, base: [0.2, 0.3, 0.8], metallic: 0, roughness: 0.15 },
      ];
      w.scene(specs.map((s) => w.node({ name: `card ${s.x}`, mesh: addMesh(w, gridData(1, 4), { material: material(w, s.base, { metallic: s.metallic, roughness: s.roughness }) }), translation: [s.x, 0, 0] })));
      const env = await makeEnv(ctx, { width: 160, height: 160 });
      try {
        await openBytes(env.frame, w.build());
        const eye = [0, 4, 11]; // 70 degrees from the cards' normal
        env.frame.camera.setLookFrom(eye, unit([0, -4, -11]), [0, 1, 0]);
        const a = 60 * PI / 180;
        const suns = [['behind the card, opposite the viewer (the highlight)', [0, Math.cos(a), -Math.sin(a)]], ['beside the card', [Math.sin(a), Math.cos(a), 0]], ['on the viewer\'s side', [0, Math.cos(a), Math.sin(a)]]];
        for (const [sunName, sunDirection] of suns) {
          const look = lookOf({ sunLux: 4, sunDirection, skyLux: 2, skyColour: [0.72, 0.84, 1.0], terms: TERMS.skyAmbient | TERMS.brdf });
          env.frame.setLook(look);
          const hdr = await drawLit(ctx, env);
          for (const s of specs) {
            const [x, y] = pixelOf(env.frame.camera, [s.x + 0.3, 0, 0.2], 160, 160);
            const v = rayOfPixel(env.frame.camera, x, y, 160, 160).map((c) => -c);
            const want = handLit(look, [0, 1, 0], v, s.base, s.metallic, s.roughness).total;
            const got = hdrPixel(hdr, 160, x, y);
            for (let c = 0; c < 3; c++) ctx.assert(Math.abs(got[c] - want[c]) <= 0.015 * want[c] + 0.001, `sun ${sunName}, card at x = ${s.x} (metallic ${s.metallic}, roughness ${s.roughness}), channel ${c}: ${got[c]}, worked out ${want[c]}`);
          }
        }
      } finally { env.done(); }
    },
  },
  {
    name: 'lit: the alpha of the HDR target is the sky light\'s share of the pixel (the input of the ambient occlusion), as the hand model splits sun and sky',
    break: 'lit-sky-share-wrong',
    rule: async (ctx) => {
      const w = new GlbWriter();
      const specs = [
        { x: -5, base: [0.8, 0.6, 0.3], metallic: 0, roughness: 1 },
        { x: 0, base: [0.95, 0.64, 0.54], metallic: 1, roughness: 0.35 },
        { x: 5, base: [0.2, 0.3, 0.8], metallic: 0, roughness: 0.15 },
      ];
      w.scene(specs.map((s) => w.node({ name: `card ${s.x}`, mesh: addMesh(w, gridData(1, 4), { material: material(w, s.base, { metallic: s.metallic, roughness: s.roughness }) }), translation: [s.x, 0, 0] })));
      const env = await makeEnv(ctx, { width: 128, height: 128 });
      try {
        await openBytes(env.frame, w.build());
        env.frame.camera.setLookFrom([0, 12, 0], [0, -1, 0], [0, 0, -1]);
        const look = lookOf({ sunLux: 5, sunDirection: unit([Math.sin(35 * PI / 180), Math.cos(35 * PI / 180), 0]), skyLux: 3, skyColour: [0.72, 0.84, 1.0], terms: TERMS.skyAmbient | TERMS.brdf });
        env.frame.setLook(look);
        const hdr = await drawLit(ctx, env);
        for (const s of specs) {
          const [x, y] = pixelOf(env.frame.camera, [s.x + 0.3, 0, 0.2], 128, 128);
          const v = rayOfPixel(env.frame.camera, x, y, 128, 128).map((c) => -c);
          const { total, sky } = handLit(look, [0, 1, 0], v, s.base, s.metallic, s.roughness);
          const share = lumOf(sky) / lumOf(total);
          const got = hdrPixel(hdr, 128, x, y)[3];
          ctx.assert(share < 0.9 && share > 0.05, `the share of the sky light is ${share.toFixed(3)} on the card at x = ${s.x}: neither all nor nothing`);
          ctx.assert(Math.abs(got - share) <= 0.01 + 0.01 * share, `card at x = ${s.x}: the alpha is ${got}, the sky's share of the radiance is ${share}`);
        }
      } finally { env.done(); }
    },
  },
  {
    name: 'lit: the normals of mirrored nodes and of the back of double-sided faces are turned as Solid turns them: the picture of Lit (BRDF off) is Solid\'s, on every pixel that both draw',
    break: 'lit-back-normal-not-flipped',
    rule: async (ctx) => {
      const w = new GlbWriter();
      const octa = (() => {
        const positions = new Float32Array([1, 0, 0, -1, 0, 0, 0, 1, 0, 0, -1, 0, 0, 0, 1, 0, 0, -1]);
        const indices = [];
        for (const sx of [0, 1]) for (const sy of [2, 3]) for (const sz of [4, 5]) {
          const parity = (sx === 0 ? 1 : -1) * (sy === 2 ? 1 : -1) * (sz === 4 ? 1 : -1);
          indices.push(...(parity > 0 ? [sx, sy, sz] : [sx, sz, sy]));
        }
        return { positions, normals: Float32Array.from(positions), indices: new Uint16Array(indices), min: [-1, -1, -1], max: [1, 1, 1] };
      })();
      const withNormals = (data, mat) => w.mesh([{
        attributes: { POSITION: w.accessor(data.positions, 'VEC3', { min: data.min, max: data.max, target: 34962 }), NORMAL: w.accessor(data.normals, 'VEC3', { target: 34962 }) },
        indices: w.accessor(data.indices, 'SCALAR', { target: 34963 }),
        material: mat,
      }]);
      const card = { positions: new Float32Array([-1, -1, 0, 1, -1, 0, 1, 1, 0, -1, 1, 0]), normals: new Float32Array([0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1]), indices: new Uint16Array([0, 1, 2, 0, 2, 3]), min: [-1, -1, 0], max: [1, 1, 0] };
      const solid = material(w, [0.9, 0.5, 0.3]);
      const two = material(w, [0.3, 0.5, 0.9], { doubleSided: true });
      const ball = withNormals(octa, solid);
      const sheet = withNormals(card, two);
      w.scene([
        w.node({ name: 'plain', mesh: ball, translation: [-4.5, 1, 0], scale: [0.7, 0.7, 0.7] }),
        w.node({ name: 'mirrored', mesh: ball, translation: [-1.5, 1, 0], scale: [-0.7, 0.7, 0.7] }),
        w.node({ name: 'front', mesh: sheet, translation: [1.5, 1, 0] }),
        w.node({ name: 'back', mesh: sheet, translation: [4.5, 1, 0], rotation: [0, 1, 0, 0] }),
        w.node({ name: 'back mirrored', mesh: sheet, translation: [7.5, 1, 0], rotation: [0, 1, 0, 0], scale: [-1, 1, 1] }),
      ]);
      const N = 192;
      const env = await makeFrame(ctx, { width: N, height: N, wgsl: [LIT_WGSL, SOLID_WGSL], renderers: { lit: () => { env_.lit = createLitRenderer(); return env_.lit; }, solid: createSolidRenderer } });
      const env_ = env;
      try {
        await openBytes(env.frame, w.build());
        env.frame.camera.setLookFrom([1.5, 1.2, 11], [0, 0, -1], [0, 1, 0]);
        env.frame.camera.setPose({ fovY: 70 * PI / 180 });
        const look = lookOf({ sunLux: 1.5, sunDirection: unit([0.3, 0.5, 0.8]), skyLux: 1, skyColour: [1, 1, 1], terms: TERMS.skyAmbient }); // exposure 1, no BRDF: Solid's model
        env.frame.setLook(look);
        ctx.assert(await showMode(env.frame, 'solid'), 'Solid is shown');
        drawFrames(env.frame);
        const solidPic = await readPicture(env);
        const hdr = await drawLit(ctx, env);
        const decode = (v) => { const c = v / 255; return c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4; };
        let seen = 0;
        let bad = 0;
        for (let i = 0; i < N * N; i++) {
          const o = i * 4;
          const background = solidPic[o] === solidPic[0] && solidPic[o + 1] === solidPic[1] && solidPic[o + 2] === solidPic[2];
          if (background || hdr[o + 3] <= 1e-4) continue;
          seen++;
          for (let c = 0; c < 3; c++) {
            const want = decode(solidPic[o + c]);
            if (Math.abs(hdr[o + c] - want) > 0.03 * want + 0.006) { bad++; break; }
          }
        }
        ctx.assert(seen > 1200, `${seen} pixels are geometry in both pictures`);
        ctx.assert(bad <= 0.05 * seen, `${bad} of ${seen} pixels of Lit are not Solid's`); // the rest are silhouettes: Solid resolves its samples in encoded colour, Lit in linear
      } finally { env.done(); }
    },
  },
  {
    name: 'lit: the wire overlay is mixed in the encoded picture: a line pixel of Lit is the fill mixed with the ink by the coverage that Solid\'s line pixel shows',
    break: 'lit-wire-mixed-linear',
    rule: async (ctx) => {
      const env = await makeFrame(ctx, { width: 128, height: 128, wgsl: [LIT_WGSL, SOLID_WGSL], renderers: { lit: createLitRenderer, solid: createSolidRenderer } });
      try {
        await openBytes(env.frame, cardFile({ cells: 4 }));
        env.frame.camera.setLookFrom([0, 12, 0], [0, -1, 0], [0, 0, -1]);
        env.frame.setLook({ ...DEFAULT_LOOK });
        const draw = async (mode, wire) => {
          env.frame.setToggles({ wire });
          ctx.assert(await showMode(env.frame, mode), `${mode} is shown`);
          drawFrames(env.frame);
          return readPixels(env.device, env.target.texture, 128, 128);
        };
        const solidOff = await draw('solid', false);
        const solidOn = await draw('solid', true);
        const litOff = await draw('lit', false);
        const litOn = await draw('lit', true);
        const INK = 0.04 * 255;
        let mixed = 0;
        let bad = 0;
        let worst = 0;
        let first = null;
        for (let y = 12; y < 116; y++) {
          for (let x = 12; x < 116; x++) {
            const o = (y * 128 + x) * 4 + 1;
            const fill = solidOff[o];
            if (fill < 200) continue;
            const e = clamp((fill - solidOn[o]) / (fill - INK), 0, 1); // the coverage Solid's pixel shows
            if (e < 0.9) mixed++;
            const want = litOff[o] * (1 - e) + INK * e; // mixed in the encoded colour
            worst = Math.max(worst, Math.abs(litOn[o] - want));
            if (Math.abs(litOn[o] - want) > 4) { bad++; first ||= `${x},${y}: e ${e.toFixed(2)}, solid ${solidOff[o]} -> ${solidOn[o]}, lit ${litOff[o]} -> ${litOn[o]}, wanted ${want.toFixed(1)}`; }
          }
        }
        ctx.assert(mixed >= 40, `${mixed} line pixels are partly covered: the test sees the mix`);
        ctx.assert(bad === 0, `${bad} pixels of Lit's lines are not the encoded mix of its fill and the ink by Solid's coverage (the worst of the mixed ones is ${worst.toFixed(1)} levels off; the first: ${first})`);
      } finally { env.done(); }
    },
  },
  {
    name: 'lit: a masked bucket covers the samples of a pixel by the surface\'s alpha: half transparent, half the samples show the card and half the sky',
    break: 'lit-mask-ignores-alpha',
    rule: async (ctx) => {
      testShaders ||= await loadTestShaders([LIT_WGSL]);
      const shaders = { ...testShaders, material: testShaders.material.replace('s.alpha = 1.0;', 's.alpha = 0.5;') };
      const w = new GlbWriter();
      w.scene([w.node({ name: 'quad', mesh: addMesh(w, gridData(1, 8), { material: material(w, [0.1, 0.7, 0.2], { doubleSided: true }) }) })]);
      const states = [{ cullMode: 'back', frontFace: 'ccw', double: false }, { cullMode: 'back', frontFace: 'cw', double: false }, { cullMode: 'none', frontFace: 'ccw', double: true, alphaToCoverage: true }];
      const materials = { init() {}, bucketStates: () => states, wantsTextures: () => false, groupLayout: () => null, cullOptions: () => undefined, drawBlend() {}, progress: () => 1, dispose() {} };
      const env = await makeEnv(ctx, { hooks: { materials }, extra: { shaders } });
      try {
        await openBytes(env.frame, w.build());
        env.frame.camera.setLookFrom([0, 10, 0], [0, -1, 0], [0, 0, -1]);
        const look = lookOf({ sunLux: 0, skyLux: 8, skyColour: [1, 1, 1], terms: TERMS.skyAmbient });
        env.frame.setLook(look);
        const hdr = await drawLit(ctx, env);
        const k = look.skyLux / PI;
        const card = [0.1, 0.7, 0.2].map((c) => c * k);
        for (let c = 0; c < 3; c++) {
          let sum = 0;
          for (let y = 24; y < 40; y++) for (let x = 24; x < 40; x++) sum += hdrPixel(hdr, SIZE, x, y)[c];
          const mean = sum / 256;
          const want = 0.5 * card[c] + 0.5 * k; // the sky behind it: the flat sky colour (white)
          ctx.assert(Math.abs(mean - want) <= 0.03 * want, `channel ${c}: the mean of a 16 x 16 patch of the card is ${mean}, half the card and half the sky is ${want}`);
        }
      } finally { env.done(); }
    },
  },
];
