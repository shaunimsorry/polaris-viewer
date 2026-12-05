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

// The sun's shadows in Lit (job J5, src/render/lit/shadows.js, shadow.wgsl, shadowlookup.wgsl, sunview.js). A scene is drawn by the whole frame with Lit and
// only the sun on (no BRDF, no sky light, exposure 1), so a lit pixel of a white card is `sun lux x cos / pi x base` and the share of the sun that reaches a
// pixel is its value over the value of the same card in the sun: the HDR target (rgba16float) is read back, not the 8-bit picture. What a shadow should be is
// worked out here in doubles from the geometry (a box's height over the tangent of the sun's elevation), not from the shader.

import { makeFrame, openBytes, showMode } from './lib/engine.js';
import { GlbWriter } from './lib/glbwriter.js';
import { addMesh, boxData, gridData } from './lib/synth.js';
import { loadGlb } from '../src/core/gltf.js';
import { createLitRenderer, LIT_WGSL } from '../src/render/lit/index.js';
import { createShadows } from '../src/render/lit/shadows.js';
import { CASCADE_FIT, CASCADE_NEEDED, columnSpan, fitCascade, fitStatic, sunBasis } from '../src/render/lit/sunview.js';
import { TERMS } from '../src/core/look.js';
import { DEFAULT_LOOK } from '../src/core/camera.js';

const PI = Math.PI;
const DEG = PI / 180;
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const unit = (v) => { const l = Math.hypot(...v); return v.map((x) => x / l); };

/** The exposure that is 1 (EV100 = -log2(1.2)), so that the HDR target holds the radiance itself. */
const EV_UNIT = -Math.log2(1.2);

/** The look of these tests: the sun alone (shadows and nothing else: no BRDF, no sky light), exposure 1; `sunDirection` is toward the sun. */
const sunLook = (patch = {}) => ({ ...DEFAULT_LOOK, sunLux: 3, skyLux: 0, skyColour: [1, 1, 1], ev100: EV_UNIT, terms: TERMS.shadows, ...patch });

/** The unit vector toward a sun at `elevation` degrees whose light travels towards +x (the sun stands on the -x side); `azimuth` turns it round the vertical. */
const sunFrom = (elevation, azimuth = 0) => unit([-Math.cos(elevation * DEG) * Math.cos(azimuth * DEG), Math.sin(elevation * DEG), Math.cos(elevation * DEG) * Math.sin(azimuth * DEG)]);

/** The texel of the nearest cascade at 2048 (design 3.4: 7.3 mm). */
const TEXEL_C0 = (2 * CASCADE_FIT * CASCADE_NEEDED[0]) / 2048;

/** The most light gap at a wall's foot that the far cascade may leave (m): two of its texels (0.22 m); it leaves 0.31 m at a 30 degree sun, whatever the normal offset between 0.4 and 6 texels, because the edge in the map is on its texel grid. */
const GAP_FAR = 0.45;

/** The least share of the sun that the shadow strip of a thin pole may have at 12 m (C1's texel is 44 mm, the strip 150 mm wide). */
const POLE_DARK = 0.3;

/** The lit value (green channel of the HDR target) of the white card (base 0.8) under `sunLook`'s 3 lux at 90 degrees to the sun: 0.8 / pi x 3. Times the sine of the sun's elevation for the ground. */
const LIT = (0.8 / PI) * 3;

/** A frame with Lit (Flat is shown first). `env.shadows` is the hook, `env.lit` the renderer. */
async function makeEnv(ctx, { width = 128, height = 128, shadows = createShadows(), ...rest } = {}) {
  const env = await makeFrame(ctx, {
    width, height, wgsl: [LIT_WGSL], ...rest,
    renderers: { lit: () => { env.lit = createLitRenderer({ shadows }); return env.lit; } },
  });
  env.shadows = shadows;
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

const readTarget = (env) => readHdr(env.device, env.lit.debug().hdr, env.target.width, env.target.height);

/** Show Lit (once), draw frames until the shadows say they are complete (progress 1), at most `max`, and read the HDR target of the last. */
async function drawComplete(ctx, env, max = 8) {
  if (env.frame.viewMode !== 'lit') ctx.assert(await showMode(env.frame, 'lit'), 'the mode "lit" is the one shown');
  for (let i = 0; i < max; i++) {
    env.frame.renderFrame();
    if (env.frame.progress() >= 1) break;
  }
  ctx.assert(env.frame.progress() >= 1, 'the picture is complete (progress 1)');
  await env.device.queue.onSubmittedWorkDone();
  return readTarget(env);
}

/** Draw `n` frames (no waiting for the shadows). */
async function drawFrames(ctx, env, n) {
  if (env.frame.viewMode !== 'lit') ctx.assert(await showMode(env.frame, 'lit'), 'the mode "lit" is the one shown');
  for (let i = 0; i < n; i++) env.frame.renderFrame();
  await env.device.queue.onSubmittedWorkDone();
  return readTarget(env);
}

const material = (w, rgb) => w.material({ pbrMetallicRoughness: { baseColorFactor: [...rgb, 1], metallicFactor: 0, roughnessFactor: 1 } });

/** Where the camera's ray through the middle of pixel (x, y) of a picture w x h meets the plane y = `height` (the ray has a length too: `[x, y, z, distance]`). */
function groundAt(camera, x, y, w, h, height = 0) {
  const t = Math.tan(camera.fovY / 2);
  const nx = ((x + 0.5) / w) * 2 - 1;
  const ny = 1 - ((y + 0.5) / h) * 2;
  const [f, r, u] = [camera.forward, camera.right, camera.up];
  const d = unit([0, 1, 2].map((k) => f[k] + r[k] * nx * t * (w / h) + u[k] * ny * t));
  const s = (height - camera.eye[1]) / d[1];
  return [...[0, 1, 2].map((k) => camera.eye[k] + d[k] * s), s];
}

/** One row of an HDR picture over the ground plane y = 0: `{ x, z, v }` for each pixel, v the green channel over `lit`, sorted by x. */
function groundRow(env, hdr, row, lit) {
  const { width, height } = env.target;
  const out = [];
  for (let px = 0; px < width; px++) {
    const g = groundAt(env.frame.camera, px, row, width, height);
    out.push({ x: g[0], z: g[2], v: hdr[(row * width + px) * 4 + 1] / lit });
  }
  return out.sort((a, b) => a.x - b.x);
}

/** The share of the sun at the ground point nearest to x in a row of `groundRow`. */
const shareAt = (row, x) => row.reduce((best, p) => (Math.abs(p.x - x) < Math.abs(best.x - x) ? p : best)).v;

/** Where the share of the sun first goes up through one half, going to larger x from `from` (linear between two pixels); null when it does not. */
function edgeAfter(points, from) {
  const pts = points.filter((p) => p.x >= from);
  for (let i = 1; i < pts.length; i++) if (pts[i - 1].v < 0.5 && pts[i].v >= 0.5) return pts[i - 1].x + ((0.5 - pts[i - 1].v) / (pts[i].v - pts[i - 1].v)) * (pts[i].x - pts[i - 1].x);
  return null;
}

/** A white ground `size` m wide (one quad) and boxes `{ x, z, w, h, d }` standing on it (w, h, d the sizes along x, y, z; x, z the centre). Returns the file and the node index of each node (the ground is 0). */
function boxesFile(boxes, { size = 40 } = {}) {
  const w = new GlbWriter();
  const white = material(w, [0.8, 0.8, 0.8]);
  const ground = addMesh(w, gridData(1, size), { material: white });
  const box = addMesh(w, boxData(), { material: white });
  const nodes = [w.node({ name: 'ground', mesh: ground })];
  for (const b of boxes) nodes.push(w.node({ name: 'box', mesh: box, translation: [b.x, b.h / 2, b.z], scale: [b.w, b.h, b.d] }));
  w.scene(nodes);
  return { bytes: w.build(), nodes };
}

/** A fake scheduler that holds the one tick it was asked for until the test runs it, and `drain`: run ticks (a frame each, 1/60 s apart) until none is asked for; the number of ticks run. */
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

/** The pixel (x, y) whose ray meets the plane y = 0 nearest to (gx, gz) in a picture w x h; `{ x, y, miss }`. */
function pixelOfGround(camera, w, h, gx, gz) {
  let best = { x: 0, y: 0, miss: Infinity };
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const g = groundAt(camera, x, y, w, h);
      if (!(g[3] > 0)) continue;
      const miss = Math.hypot(g[0] - gx, g[2] - gz);
      if (miss < best.miss) best = { x, y, miss };
    }
  }
  return best;
}

/** The camera straight down from (x, y, z), `fov` degrees (the top of the picture is -z). */
const setDown = (camera, x, y, z, fov) => { camera.setPose({ fovY: fov * DEG }); camera.setLookFrom([x, y, z], [0, -1, 0], [0, 0, -1]); };

export const tests = [
  {
    name: 'shadows: a 20 mm step has a shadow at a 1.6 m eye: its far edge is where the sun at 49 degrees puts it, within one texel of the nearest cascade, and the lit ground beside it is lit',
    break: 'shadow-bias-too-big',
    rule: async (ctx) => {
      const W = 256;
      const env = await makeEnv(ctx, { width: W, height: W });
      try {
        await openBytes(env.frame, boxesFile([{ x: 0, z: 0, w: 0.6, h: 0.02, d: 3 }]).bytes);
        env.frame.camera.setPose({ fovY: 20 * DEG });
        env.frame.camera.setLookFrom([0.3, 1.6, 2.2], [0, -1.6, -2.2], [0, 1, 0]);
        env.frame.setLook(sunLook({ sunDirection: sunFrom(49) }));
        const hdr = await drawComplete(ctx, env);
        const row = groundRow(env, hdr, 150, LIT * Math.sin(49 * DEG));
        ctx.assert(Math.abs(row[0].z) < 1.4, `the row looks at the step's ground (z = ${row[0].z.toFixed(2)})`);
        const want = 0.3 + 0.02 / Math.tan(49 * DEG); // the plate's +x face is at x = 0.3
        const edge = edgeAfter(row, 0.306);
        ctx.assert(edge !== null, 'the step has a shadow: the share of the sun goes up through one half somewhere right of its wall');
        ctx.assert(Math.abs(edge - want) <= TEXEL_C0, `the shadow's far edge is at x = ${edge.toFixed(4)}, the geometry says ${want.toFixed(4)} (the tolerance is one texel, ${(TEXEL_C0 * 1000).toFixed(1)} mm)`);
        const beside = row.filter((p) => p.x > 0.4);
        const worst = Math.min(...beside.map((p) => p.v));
        ctx.assert(worst >= 0.97, `the ground beside the step is in the sun (the least share is ${worst.toFixed(3)})`);
      } finally { env.done(); }
    },
  },
  {
    name: 'shadows: a box\'s shadow at a 30 degree sun is as long as its height over the tangent, within two texels, from where the cascade was drawn and from 0.8 m away inside its margin (not drawn again)',
    break: 'shadow-eye-offset-lost',
    rule: async (ctx) => {
      const W = 384;
      const env = await makeEnv(ctx, { width: W, height: W });
      try {
        await openBytes(env.frame, boxesFile([{ x: 0, z: 0, w: 0.6, h: 0.5, d: 1.2 }]).bytes);
        env.frame.setLook(sunLook({ sunDirection: sunFrom(30) }));
        const want = 0.3 + 0.5 / Math.tan(30 * DEG); // the box's +x face is at x = 0.3
        for (const [where, eye] of [['where it was drawn', [0.8, 3, 0]], ['0.8 m away', [1.6, 3, 0]]]) {
          setDown(env.frame.camera, ...eye, 25);
          const hdr = await drawComplete(ctx, env);
          const edge = edgeAfter(groundRow(env, hdr, W / 2, LIT * 0.5), 0.45);
          ctx.assert(edge !== null, `${where}: the box has a shadow`);
          ctx.assert(Math.abs(edge - want) <= 2 * TEXEL_C0, `${where}: the shadow ends at x = ${edge.toFixed(4)}, the geometry says ${want.toFixed(4)} (two texels are ${(2000 * TEXEL_C0).toFixed(1)} mm)`);
        }
        ctx.eq(env.shadows.debug().redraws[0], 1, 'the nearest cascade was drawn once for both positions of the camera');
      } finally { env.done(); }
    },
  },
  {
    name: 'shadows: a caster outside the view casts: a tall box behind the camera shades the ground the camera looks at',
    break: 'shadow-cull-uses-view-frustum',
    rule: async (ctx) => {
      const W = 128;
      const env = await makeEnv(ctx, { width: W, height: W });
      try {
        await openBytes(env.frame, boxesFile([{ x: -4, z: 0, w: 0.6, h: 2, d: 3 }]).bytes);
        setDown(env.frame.camera, 0.8, 3, 0, 40); // sees x from -0.3 to 1.9: the box (x -4.3 to -3.7) is far outside the view
        env.frame.setLook(sunLook({ sunDirection: sunFrom(20) })); // the shadow runs from x = -3.7 to 1.8
        const hdr = await drawComplete(ctx, env);
        const row = groundRow(env, hdr, W / 2, LIT * Math.sin(20 * DEG));
        ctx.assert(row[0].x > -1 && row[W - 1].x < 2.2, 'the box is not in the picture');
        for (const x of [0.0, 0.8, 1.6]) ctx.assert(shareAt(row, x) < 0.15, `the ground at x = ${x} is in the box's shadow (the share of the sun is ${shareAt(row, x).toFixed(3)})`);
      } finally { env.done(); }
    },
  },
  {
    name: 'shadows: a cascade is kept while the camera stays inside its margin and drawn again when it leaves it; the static map is never drawn again for a move',
    break: 'shadow-cache-never-updates',
    rule: async (ctx) => {
      const env = await makeEnv(ctx, { width: 64, height: 64 });
      try {
        await openBytes(env.frame, boxesFile([{ x: 0, z: 0, w: 0.6, h: 0.5, d: 1.2 }]).bytes);
        env.frame.setLook(sunLook({ sunDirection: sunFrom(30) }));
        setDown(env.frame.camera, 0, 1.6, 0, 60);
        await drawComplete(ctx, env);
        ctx.eq(env.shadows.debug().redraws.join(','), '1,1,1,1', 'every map was drawn once');
        setDown(env.frame.camera, 0, 1.6, 1.5, 60); // 1.5 m across the light: inside the 2.5 m margin of C0
        await drawFrames(ctx, env, 3);
        ctx.eq(env.shadows.debug().redraws.join(','), '1,1,1,1', 'a move of 1.5 m draws no map again');
        ctx.eq(env.shadows.debug().lastDrawn.length, 0, 'the last frame drew no map');
        setDown(env.frame.camera, 0, 1.6, 4, 60); // 4 m: outside the margin of C0, inside those of C1 and C2
        await drawFrames(ctx, env, 3);
        ctx.eq(env.shadows.debug().redraws.join(','), '2,1,1,1', 'a move of 4 m draws the nearest cascade again, and no other map');
        setDown(env.frame.camera, 0, 1.6, 25, 60); // 25 m: outside the margin of C1 too (15 m), inside that of C2 (75 m)
        await drawFrames(ctx, env, 3);
        ctx.eq(env.shadows.debug().redraws.join(','), '3,2,1,1', 'a move to 25 m draws C0 and C1 again');
        ctx.assert(env.frame.progress() >= 1, 'the picture is complete');
      } finally { env.done(); }
    },
  },
  {
    name: 'shadows: hiding a caster removes its shadow, showing it brings the shadow back',
    break: 'shadow-ignores-hidden',
    rule: async (ctx) => {
      const W = 192;
      const env = await makeEnv(ctx, { width: W, height: W });
      try {
        const { bytes, nodes } = boxesFile([{ x: 0, z: 0, w: 0.6, h: 0.5, d: 1.2 }]);
        await openBytes(env.frame, bytes);
        env.frame.setLook(sunLook({ sunDirection: sunFrom(30) }));
        setDown(env.frame.camera, 0.8, 3, 0, 25);
        const share = async () => shareAt(groundRow(env, await drawComplete(ctx, env), W / 2, LIT * 0.5), 0.8);
        ctx.assert(await share() < 0.15, 'the box has a shadow at x = 0.8');
        env.frame.setVisible(nodes[1], false);
        const gone = await share();
        ctx.assert(gone >= 0.97, `the box is hidden and the ground at x = 0.8 is in the sun (the share is ${gone.toFixed(3)})`);
        env.frame.setVisible(nodes[1], true);
        ctx.assert(await share() < 0.15, 'the box is shown again and its shadow is back');
      } finally { env.done(); }
    },
  },
  {
    name: 'shadows: a selection changes no map: a click draws nothing',
    break: 'shadow-redraw-on-select',
    rule: async (ctx) => {
      const env = await makeEnv(ctx, { width: 64, height: 64 });
      try {
        await openBytes(env.frame, boxesFile([{ x: 0, z: 0, w: 0.6, h: 0.5, d: 1.2 }]).bytes);
        env.frame.setLook(sunLook({ sunDirection: sunFrom(30) }));
        setDown(env.frame.camera, 0, 1.6, 0, 60);
        await drawComplete(ctx, env);
        const before = env.shadows.debug().redraws.join(',');
        const rev = env.frame.revisions.selection;
        env.frame.noteSelection();
        ctx.eq(env.frame.revisions.selection, rev + 1, 'the selection revision moved');
        await drawFrames(ctx, env, 3);
        ctx.eq(env.shadows.debug().redraws.join(','), before, 'no map was drawn for a selection');
        ctx.eq(env.shadows.debug().lastDrawn.length, 0, 'the last frame drew no map');
      } finally { env.done(); }
    },
  },
  {
    name: 'shadows: after a reload no old map is shown: the first frame of the new file draws the sun unshadowed where only a map of the old file has a shadow, and the new maps follow',
    break: 'shadow-stale-after-reload',
    rule: async (ctx) => {
      const W = 128;
      const env = await makeEnv(ctx, { width: W, height: W, shadows: createShadows({ refWork: 1 }) }); // refWork 1: every map costs what it costs the weakest GPU, so the maps of the new file come over three frames
      try {
        const old = boxesFile([{ x: 10, z: 0, w: 4, h: 6, d: 4 }], { size: 200 }); // a 6 m box at x = 10: a shadow from x = 12 to 22.4 at a 30 degree sun
        await openBytes(env.frame, old.bytes);
        env.frame.setLook(sunLook({ sunDirection: sunFrom(30) }));
        setDown(env.frame.camera, 0, 45, 0, 60); // 45 m up: every point is beyond C1's 30 m, in the far cascade's range
        const lit = LIT * 0.5;
        const shade = (hdr) => shareAt(groundRow(env, hdr, W / 2, lit), 17);
        const before = shade(await drawComplete(ctx, env));
        ctx.assert(before < 0.15, `the old file's box shades x = 17 (the share of the sun is ${before.toFixed(3)})`);
        const { model, bin } = await loadGlb(boxesFile([], { size: 200 }).bytes, { readBin: true }); // the new file: the ground alone
        await env.frame.reload(model, bin);
        await env.device.queue.onSubmittedWorkDone();
        const first = shade(await readTarget(env));
        ctx.assert(first >= 0.97, `the first frame of the new file shows no shadow of the old one at x = 17 (the share is ${first.toFixed(3)})`);
        ctx.assert(env.frame.progress() < 1, 'the far maps of the new file are still owed after its first frame');
        const after = shade(await drawComplete(ctx, env));
        ctx.assert(after >= 0.97, `the new maps are drawn and the ground is in the sun at x = 17 (the share is ${after.toFixed(3)})`);
      } finally { env.done(); }
    },
  },
  {
    name: 'shadows: the maps are culled by Cullers of their own: the view\'s occlusion history is the same with the shadows on and off, in the frame that draws the maps',
    break: 'shadow-shares-view-culler',
    rule: async (ctx) => {
      const phase1 = async (shadowsOn) => {
        const env = await makeEnv(ctx, { width: 96, height: 96 });
        try {
          const w = new GlbWriter();
          const white = material(w, [0.8, 0.8, 0.8]);
          const box = addMesh(w, boxData(), { material: white });
          const ground = addMesh(w, gridData(1, 60), { material: white });
          const nodes = [w.node({ name: 'ground', mesh: ground })];
          nodes.push(w.node({ name: 'wall', mesh: box, translation: [0, 3, -8], scale: [30, 6, 0.5] }));
          for (let i = 0; i < 6; i++) nodes.push(w.node({ name: `behind ${i}`, mesh: box, translation: [-4 + i * 1.6, 1, -14], scale: [1, 2, 1] })); // behind the wall: occluded in the view
          const far = w.node({ name: 'far', mesh: box, translation: [20, 0.5, 20] }); // behind the camera
          nodes.push(far);
          w.scene(nodes);
          await openBytes(env.frame, w.build());
          env.frame.setToggles({ shadows: shadowsOn });
          env.frame.setLook(sunLook({ sunDirection: sunFrom(40, 30) }));
          env.frame.camera.setPose({ fovY: 60 * DEG });
          env.frame.camera.setLookFrom([0, 1.6, 0], [0, 0, -1], [0, 1, 0]);
          await drawFrames(ctx, env, 6); // the history settles: the wall and the ground, not what is behind the wall
          env.frame.setVisible(far, false); // a change of the visibility: with the shadows on, the maps are drawn in the next frame
          env.frame.renderFrame();
          await env.device.queue.onSubmittedWorkDone();
          const rb = await env.frame.culler.readBack();
          return { drawn: rb.phases[0].drawn, drew: env.shadows.debug().lastDrawn.length };
        } finally { env.done(); }
      };
      const on = await phase1(true);
      const off = await phase1(false);
      ctx.assert(on.drew > 0 && off.drew === 0, `the maps are drawn in that frame with the shadows on (${on.drew}) and not with them off (${off.drew})`);
      ctx.assert(off.drawn > 0, `phase 1 of the view draws what was visible (${off.drawn} work items)`);
      ctx.eq(on.drawn, off.drawn, 'the work items that phase 1 of the view draws are the same with the shadows on and off');
    },
  },
  {
    name: 'shadows: while the sun slider is held only C0 and C1 follow the sun; C2 and the static map are drawn when it is released',
    break: 'shadow-static-on-drag',
    rule: async (ctx) => {
      const env = await makeEnv(ctx, { width: 64, height: 64 });
      try {
        await openBytes(env.frame, boxesFile([{ x: 0, z: 0, w: 0.6, h: 0.5, d: 1.2 }]).bytes);
        env.frame.setLook(sunLook({ sunDirection: sunFrom(30) }));
        setDown(env.frame.camera, 0, 1.6, 0, 60);
        await drawComplete(ctx, env);
        ctx.eq(env.shadows.debug().redraws.join(','), '1,1,1,1', 'every map was drawn once');
        env.frame.setLook({ sunMoving: true, sunDirection: sunFrom(35) });
        await drawFrames(ctx, env, 3);
        ctx.eq(env.shadows.debug().redraws.join(','), '2,2,1,1', 'the sun moved: C0 and C1 follow, C2 and the static map wait');
        ctx.eq(env.frame.progress(), 1, 'the far maps held back by the drag are not owed: the picture is as complete as it will be until the release');
        env.frame.setLook({ sunDirection: sunFrom(40) });
        await drawFrames(ctx, env, 1);
        ctx.eq(env.shadows.debug().redraws.join(','), '3,3,1,1', 'the sun moved again: the near cascades follow again');
        env.frame.setLook({ sunMoving: false });
        await drawComplete(ctx, env);
        ctx.eq(env.shadows.debug().redraws.join(','), '3,3,2,2', 'the slider is released: C2 and the static map are drawn once, for the sun where it stopped');
      } finally { env.done(); }
    },
  },

  {
    name: 'shadows: the loop idles while a sun slider is held still: the far maps that the drag holds back are not owed, one frame follows each move, and the release draws C2 and the static map and idles again',
    break: 'shadow-drag-spins',
    rule: async (ctx) => {
      const clock = { t: 1000 };
      const env = await makeEnv(ctx, { width: 64, height: 64, extra: { now: () => clock.t, maxFramesInFlight: Infinity } });
      try {
        await openBytes(env.frame, boxesFile([{ x: 0, z: 0, w: 0.6, h: 0.5, d: 1.2 }]).bytes);
        env.frame.setLook(sunLook({ sunDirection: sunFrom(30) }));
        setDown(env.frame.camera, 0, 1.6, 0, 60);
        await drawComplete(ctx, env);
        const sched = fakeScheduler();
        env.frame.start(sched);
        drain(sched, clock);
        ctx.assert(sched.pending === null, 'the loop is idle before the drag');
        env.frame.setLook({ sunMoving: true, sunDirection: sunFrom(35) });
        let before = env.frame.frames;
        drain(sched, clock);
        ctx.eq(env.frame.frames - before, 1, 'a move of the slider draws one frame');
        ctx.eq(env.shadows.debug().redraws.join(','), '2,2,1,1', 'C0 and C1 followed the sun');
        ctx.assert(sched.pending === null, 'and the loop is idle while the slider is held still');
        ctx.eq(env.frame.progress(), 1, 'the picture is as complete as it will be');
        before = env.frame.frames;
        drain(sched, clock);
        ctx.eq(env.frame.frames - before, 0, 'ticks while the slider is held draw nothing');
        env.frame.setLook({ sunMoving: false });
        before = env.frame.frames;
        drain(sched, clock);
        ctx.eq(env.frame.frames - before, 1, 'the release draws one frame');
        ctx.eq(env.shadows.debug().redraws.join(','), '2,2,2,2', 'which draws C2 and the static map');
        ctx.assert(sched.pending === null, 'and the loop idles again');
        ctx.eq(env.frame.progress(), 1, 'complete');
      } finally { env.done(); }
    },
  },
  {
    name: 'shadows: while a Culler of the maps is not ready every map is owed: the picture is not complete, so a still cannot be taken without shadows',
    break: 'shadow-settled-before-ready',
    rule: async (ctx) => {
      const made = [];
      const shadows = createShadows();
      const init = shadows.init;
      shadows.init = (c) => init({ ...c, makeCuller: (o) => { const m = c.makeCuller(o); made.push(m); return m; } });
      const env = await makeEnv(ctx, { width: 64, height: 64, shadows });
      try {
        await openBytes(env.frame, boxesFile([{ x: 0, z: 0, w: 0.6, h: 0.5, d: 1.2 }]).bytes);
        env.frame.setLook(sunLook({ sunDirection: sunFrom(30) }));
        setDown(env.frame.camera, 0, 1.6, 0, 60);
        await drawComplete(ctx, env);
        ctx.eq(made.length, 4, 'one Culler for each map');
        const real = made[1].culler;
        ctx.assert(real && real.buf, 'the Cullers are ready');
        // a Culler that has no buffers yet: the one the frame makes for a scene while it compiles
        Object.defineProperty(made[1], 'culler', { configurable: true, get: () => new Proxy(real, { get: (t, k) => (k === 'buf' ? undefined : Reflect.get(t, k)) }) });
        env.frame.setLook({ sunDirection: sunFrom(31) });
        env.frame.renderFrame();
        ctx.eq(shadows.debug().owed, 4, 'every map is owed while a Culler is not ready');
        ctx.assert(env.frame.progress() < 1, `the picture is not complete (progress ${env.frame.progress()})`);
        delete made[1].culler;
        await drawComplete(ctx, env);
        ctx.eq(env.frame.progress(), 1, 'complete once the Culler is ready');
      } finally { env.done(); }
    },
  },
  {
    name: 'shadows: the bias is taken from the face, not the shading normal: a low-poly sphere with smooth normals under a sun at 12 degrees has no shadow on any pixel whose face turns to the sun',
    break: 'shadow-bias-uses-shading-normal',
    rule: async (ctx) => {
      const W = 160;
      const SEG = 9;
      const RING = 5;
      // a sphere of radius 1 with SEG x RING faces, positions and (smooth, unit) normals shared by the faces round a vertex
      const P = [];
      for (let r = 0; r <= RING; r++) for (let q = 0; q <= SEG; q++) { const t = (r / RING) * PI; const f = (q / SEG) * 2 * PI; P.push(Math.sin(t) * Math.cos(f), Math.cos(t), Math.sin(t) * Math.sin(f)); }
      const tris = [];
      const faces = []; // { v: the corners, n: the unit normal of the face, outward }
      for (let r = 0; r < RING; r++) {
        for (let q = 0; q < SEG; q++) {
          const a = r * (SEG + 1) + q;
          for (const t of [[a, a + SEG + 1, a + SEG + 2], [a, a + SEG + 2, a + 1]]) {
            const v = t.map((i) => [P[i * 3], P[i * 3 + 1], P[i * 3 + 2]]);
            const e1 = v[1].map((c, k) => c - v[0][k]);
            const e2 = v[2].map((c, k) => c - v[0][k]);
            const n = [e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0]];
            if (Math.hypot(...n) < 1e-9) continue; // a sliver at a pole
            const out = dot(n, [0, 1, 2].map((k) => v[0][k] + v[1][k] + v[2][k])) > 0; // counter-clockwise seen from outside
            tris.push(out ? t : [t[0], t[2], t[1]]);
            faces.push({ v: out ? v : [v[0], v[2], v[1]], n: unit(out ? n : n.map((c) => -c)) });
          }
        }
      }
      const w = new GlbWriter();
      const pos = w.accessor(new Float32Array(P), 'VEC3', { min: [-1, -1, -1], max: [1, 1, 1], target: 34962 });
      const nor = w.accessor(new Float32Array(P), 'VEC3', { target: 34962 }); // the normal of a point of the unit sphere is the point
      const ind = w.accessor(new Uint16Array(tris.flat()), 'SCALAR', { target: 34963 });
      const mesh = w.mesh([{ attributes: { POSITION: pos, NORMAL: nor }, indices: ind, material: material(w, [0.8, 0.8, 0.8]) }]);
      w.scene([w.node({ name: 'sphere', mesh })]);
      const env = await makeEnv(ctx, { width: W, height: W });
      try {
        await openBytes(env.frame, w.build());
        env.frame.camera.setPose({ fovY: 30 * DEG });
        env.frame.camera.setLookFrom([0, 0.4, 4], [0, -0.1, -1], [0, 1, 0]);
        const sun = sunFrom(12, 0);
        env.frame.setLook(sunLook({ sunDirection: sun }));
        env.frame.setToggles({ shadows: false });
        const off = await drawComplete(ctx, env);
        env.frame.setToggles({ shadows: true });
        const on = await drawComplete(ctx, env);
        const cam = env.frame.camera;
        const tn = Math.tan(cam.fovY / 2);
        let seen = 0;
        let bad = 0;
        let worst = 1;
        for (let y = 0; y < W; y++) {
          for (let x = 0; x < W; x++) {
            const d = unit([0, 1, 2].map((k) => cam.forward[k] + cam.right[k] * (((x + 0.5) / W) * 2 - 1) * tn + cam.up[k] * (1 - ((y + 0.5) / W) * 2) * tn));
            let hit = null;
            for (const f of faces) { // Moller-Trumbore
              const e1 = f.v[1].map((c, k) => c - f.v[0][k]);
              const e2 = f.v[2].map((c, k) => c - f.v[0][k]);
              const pv = [d[1] * e2[2] - d[2] * e2[1], d[2] * e2[0] - d[0] * e2[2], d[0] * e2[1] - d[1] * e2[0]];
              const det = dot(e1, pv);
              if (Math.abs(det) < 1e-12) continue;
              const tv = [0, 1, 2].map((k) => cam.eye[k] - f.v[0][k]);
              const u = dot(tv, pv) / det;
              const qv = [tv[1] * e1[2] - tv[2] * e1[1], tv[2] * e1[0] - tv[0] * e1[2], tv[0] * e1[1] - tv[1] * e1[0]];
              const vv = dot(d, qv) / det;
              const t = dot(e2, qv) / det;
              if (u >= 0 && vv >= 0 && u + vv <= 1 && t > 0 && (!hit || t < hit.t)) hit = { t, f };
            }
            if (!hit || dot(hit.f.n, sun) < 0.15) continue; // only the pixels of a face that turns to the sun by at least 0.15
            const o = off[(y * W + x) * 4 + 1];
            if (o < 0.03 * LIT) continue; // the smooth normal gives it almost no sun: nothing to compare
            seen++;
            const share = on[(y * W + x) * 4 + 1] / o;
            worst = Math.min(worst, share);
            if (share < 0.9) bad++;
          }
        }
        ctx.assert(seen > 400, `${seen} pixels of the faces that turn to the sun`);
        ctx.assert(bad === 0, `${bad} of ${seen} pixels of faces that turn to the sun are shadowed by the sphere's own body (the least share is ${worst.toFixed(3)})`);
      } finally { env.done(); }
    },
  },

  {
    name: 'shadows: a single-sided card that faces away from the sun still shades the ground: the depth pass draws both faces',
    break: 'shadow-caster-backface-culled',
    rule: async (ctx) => {
      const W = 128;
      const w = new GlbWriter();
      const white = material(w, [0.8, 0.8, 0.8]);
      const ground = addMesh(w, gridData(1, 40), { material: white });
      const card = addMesh(w, gridData(1, 3), { material: white }); // a single-sided quad facing +Y
      // one card faces up (to the sun), the other is turned over (faces down, away from it): whichever way the light's view is handed, one of them is a back face there
      w.scene([w.node({ name: 'ground', mesh: ground }), w.node({ name: 'up', mesh: card, translation: [0, 2, -3] }), w.node({ name: 'down', mesh: card, translation: [0, 2, 3], rotation: [1, 0, 0, 0] })]);
      const env = await makeEnv(ctx, { width: W, height: W });
      try {
        await openBytes(env.frame, w.build());
        setDown(env.frame.camera, 2.2, 12, 0, 40);
        env.frame.setLook(sunLook({ sunDirection: sunFrom(60) })); // the shadow of a card 2 m up is shifted 1.15 m along +x: it covers x from -0.35 to 2.65
        const hdr = await drawComplete(ctx, env);
        const lit = LIT * Math.sin(60 * DEG);
        for (const z of [-3, 3]) {
          const px = pixelOfGround(env.frame.camera, W, W, 2.2, z);
          ctx.assert(px.miss < 0.1, `a pixel looks at the ground at (2.2, ${z}) (${px.miss.toFixed(3)} m off)`);
          const share = hdr[(px.y * W + px.x) * 4 + 1] / lit;
          ctx.assert(share < 0.15, `the ground at (2.2, ${z}) is in the shadow of the card ${z < 0 ? 'facing the sun' : 'facing away from it'} (the share of the sun is ${share.toFixed(3)})`);
        }
        const free = pixelOfGround(env.frame.camera, W, W, 4.2, 0);
        ctx.assert(hdr[(free.y * W + free.x) * 4 + 1] / lit >= 0.97, 'the ground beside the shadows is in the sun');
      } finally { env.done(); }
    },
  },
  {
    name: 'shadows: the light gap at a wall\'s foot in the far cascade is small: a 6 m wall seen from 45 m up (C2 only) has its shadow within 0.45 m of its foot at a 30 degree sun',
    break: 'shadow-bias-too-big',
    rule: async (ctx) => {
      const W = 192;
      const env = await makeEnv(ctx, { width: W, height: W });
      try {
        await openBytes(env.frame, boxesFile([{ x: 11.975, z: 0, w: 0.05, h: 6, d: 20 }], { size: 200 }).bytes);
        setDown(env.frame.camera, 12.8, 45, 0, 6); // sees x from 10.4 to 15.2 at 25 mm a pixel; the wall's +x face stands at x = 12, the sun is on its other side
        env.frame.setLook(sunLook({ sunDirection: sunFrom(30) }));
        const hdr = await drawComplete(ctx, env);
        const row = groundRow(env, hdr, W / 2, LIT * 0.5).filter((p) => p.x >= 12.03); // (the pixels of the wall itself and of its edge are left out: the wall is 50 mm thick)
        const k = row.findIndex((p, i) => i > 0 && row[i - 1].v >= 0.5 && p.v < 0.5); // where the share of the sun goes down through one half (linear between two pixels)
        ctx.assert(k > 0, 'the wall has a shadow on the ground');
        const gap = row[k - 1].x + ((row[k - 1].v - 0.5) / (row[k - 1].v - row[k].v)) * (row[k].x - row[k - 1].x) - 12;
        ctx.assert(gap <= GAP_FAR, `the light gap at the wall's foot is ${(gap * 1000).toFixed(0)} mm (at most ${GAP_FAR * 1000} mm)`);
        ctx.assert(shareAt(row, 14.5) < 0.15, 'the ground 2.5 m from the foot is in the shadow');
      } finally { env.done(); }
    },
  },

  {
    name: 'shadows: a shadow in the band of the second cascade (12 m from the eye) is resolved by C1, not by a coarser map: a 0.15 m pole has a shadow strip as thin as itself, as dark as the pole\'s texels allow',
    break: 'shadow-c1-missing',
    rule: async (ctx) => {
      const W = 256;
      const env = await makeEnv(ctx, { width: W, height: W });
      try {
        await openBytes(env.frame, boxesFile([{ x: 0, z: 0, w: 0.15, h: 0.5, d: 0.15 }]).bytes);
        setDown(env.frame.camera, 0.5, 12, 0, 20); // 12 m: beyond C0 (5 m), inside C1 (30 m); a pixel is 16 mm
        env.frame.setLook(sunLook({ sunDirection: sunFrom(30) })); // the strip runs from the pole's far face (x = 0.075) 0.87 m on, 0.15 m wide
        const hdr = await drawComplete(ctx, env);
        const lit = LIT * 0.5;
        const px = pixelOfGround(env.frame.camera, W, W, 0.5, 0);
        let least = 1;
        for (let dy = -2; dy <= 2; dy++) for (let dx = -2; dx <= 2; dx++) least = Math.min(least, hdr[((px.y + dy) * W + px.x + dx) * 4 + 1] / lit);
        ctx.assert(least < POLE_DARK, `the strip behind the pole is dark (the least share of the sun is ${least.toFixed(3)}; C1's texel is ${(1000 * (2 * CASCADE_FIT * CASCADE_NEEDED[1]) / 2048).toFixed(0)} mm)`);
        const beside = pixelOfGround(env.frame.camera, W, W, 0.5, 0.5);
        ctx.assert(hdr[(beside.y * W + beside.x) * 4 + 1] / lit >= 0.97, 'the ground beside the strip is in the sun');
      } finally { env.done(); }
    },
  },
  {
    name: 'shadows: a long shadow has no seam where the maps give way to each other: a straight shadow edge seen from 3 m to 45 m, across the 4.5 to 5 m and 27 to 30 m bands, keeps its place within 0.3 m and moves by no more than 0.1 m from one row to the next, and the ground in the sun and in the shadow keeps its value',
    break: 'shadow-blend-drops-weight',
    rule: async (ctx) => {
      const W = 512;
      const env = await makeEnv(ctx, { width: W, height: W });
      try {
        // a 0.2 m wall, 2 m high and 100 m long, along z; the sun at 30 degrees from -x puts the far edge of its shadow at x = 0.1 + 2 / tan 30 = 3.564 all along
        await openBytes(env.frame, boxesFile([{ x: 0, z: -30, w: 0.2, h: 2, d: 100 }], { size: 200 }).bytes);
        env.frame.camera.setPose({ fovY: 60 * DEG });
        env.frame.camera.setLookFrom([1.8, 3, 12], [0, -0.36, -1], [0, 1, 0]);
        env.frame.setLook(sunLook({ sunDirection: sunFrom(30) }));
        const hdr = await drawComplete(ctx, env);
        const lit = LIT * 0.5;
        const want = 0.1 + 2 / Math.tan(30 * DEG);
        let last = null;
        let rows = 0;
        const worst = { place: 0, step: 0, sun: 1, shade: 0 };
        let bands = [0, 0];
        for (let y = 0; y < W; y++) {
          const g = groundAt(env.frame.camera, W / 2, y, W, W);
          if (!(g[3] >= 3.2 && g[3] <= 45)) { last = null; continue; }
          const row = groundRow(env, hdr, y, lit);
          const edge = edgeAfter(row, 2.0);
          ctx.assert(edge !== null, `row ${y} (${g[3].toFixed(1)} m) has the far edge of the shadow`);
          rows++;
          if (g[3] > 4.5 && g[3] < 5) bands[0]++;
          if (g[3] > 27 && g[3] < 30) bands[1]++;
          worst.place = Math.max(worst.place, Math.abs(edge - want));
          if (last !== null) worst.step = Math.max(worst.step, Math.abs(edge - last));
          last = edge;
          for (const p of row) {
            if (p.x > edge + 0.4 && p.x < edge + 3) worst.sun = Math.min(worst.sun, p.v);
            if (p.x > 0.8 && p.x < edge - 0.4) worst.shade = Math.max(worst.shade, p.v);
          }
        }
        ctx.assert(rows > 100 && bands[0] > 2 && bands[1] > 2, `${rows} rows see the ground from 3 to 45 m, ${bands[0]} in the first band and ${bands[1]} in the second`);
        ctx.assert(worst.place <= 0.3, `the edge stays within ${worst.place.toFixed(3)} m of x = ${want.toFixed(3)} (at most 0.3)`);
        ctx.assert(worst.step <= 0.1, `the edge moves by at most ${worst.step.toFixed(3)} m from one row to the next (at most 0.1)`);
        ctx.assert(worst.sun >= 0.97, `the ground in the sun keeps its value (the least share is ${worst.sun.toFixed(3)})`);
        ctx.assert(worst.shade <= 0.1, `the ground in the shadow keeps its value (the most share is ${worst.shade.toFixed(3)})`);
      } finally { env.done(); }
    },
  },
  {
    name: 'shadows: a change of the map sides remakes the textures and Lit uses the new ones: after setLook({ shadowSize: 4096 }) the next frame is valid and the shadow is where it was',
    break: 'shadow-rebind-forgotten',
    rule: async (ctx) => {
      const W = 192;
      const env = await makeEnv(ctx, { width: W, height: W });
      try {
        await openBytes(env.frame, boxesFile([{ x: 0, z: 0, w: 0.6, h: 0.5, d: 1.2 }]).bytes);
        env.frame.setLook(sunLook({ sunDirection: sunFrom(30) }));
        setDown(env.frame.camera, 0.8, 3, 0, 25);
        const share = (hdr) => shareAt(groundRow(env, hdr, W / 2, LIT * 0.5), 0.8);
        ctx.assert(share(await drawComplete(ctx, env)) < 0.15, 'the box has a shadow at x = 0.8');
        const before = env.shadows.debug();
        ctx.eq(before.sides.join(','), '2048,2048', 'the sides are 2048');
        env.frame.setLook({ shadowSize: 4096 });
        const hdr = await drawComplete(ctx, env);
        const after = env.shadows.debug();
        ctx.eq(after.sides.join(','), '4096,2048', 'the near map is 4096 now');
        ctx.assert(after.textures.near !== before.textures.near, 'its texture was made again');
        ctx.assert(after.textures.far !== before.textures.far, 'and so was the array of the others');
        ctx.assert(share(hdr) < 0.15, `the shadow is there in the frame drawn with the new texture (the share of the sun is ${share(hdr).toFixed(3)})`);
        ctx.eq(after.redraws.join(','), before.redraws.map((n) => n + 1).join(','), 'every map was drawn again (a new texture holds nothing, and the lookup uses no map that was drawn for other sides)');
        await env.device.queue.onSubmittedWorkDone(); // a GPU error (a bind group that holds a destroyed texture) is a failure of the run
      } finally { env.done(); }
    },
  },
  {
    name: 'shadows: a lit plane is not shadowed by itself: flat ground from the horizon to 120 m at suns of 8, 30, 60 and 85 degrees, and a plane tilted 35 degrees towards and away from the sun, are in the sun on every pixel',
    break: 'shadow-bias-missing',
    rule: async (ctx) => {
      const W = 160;
      const env = await makeEnv(ctx, { width: W, height: W });
      try {
        await openBytes(env.frame, boxesFile([], { size: 400 }).bytes);
        env.frame.camera.setPose({ fovY: 70 * DEG });
        env.frame.camera.setLookFrom([0, 1.6, 0], [0, -0.05, -1], [0, 1, 0]);
        for (const e of [8, 30, 60, 85]) {
          env.frame.setLook(sunLook({ sunDirection: sunFrom(e, 90) })); // the sun in front of the camera (light travelling toward it)
          const hdr = await drawComplete(ctx, env);
          let bad = 0;
          let seen = 0;
          let worst = 1;
          for (let y = 0; y < W; y++) {
            for (let x = 0; x < W; x++) {
              const g = groundAt(env.frame.camera, x, y, W, W);
              if (!(g[3] > 0.5 && g[3] < 120)) continue;
              seen++;
              const v = hdr[(y * W + x) * 4 + 1] / (LIT * Math.sin(e * DEG));
              worst = Math.min(worst, v);
              if (v < 0.97) bad++;
            }
          }
          ctx.assert(seen > 3000, `${seen} pixels see the ground out to 120 m at ${e} degrees`);
          ctx.assert(bad === 0, `at a sun of ${e} degrees ${bad} of ${seen} pixels of lit ground are in shadow (the least share is ${worst.toFixed(3)})`);
        }
        // a tilted plane: a card of 30 x 30 m turned 35 degrees about z, under a sun at 50 degrees from the -x side: tilted toward the sun it faces it, tilted away it grazes (75 degrees)
        for (const [tilt, e] of [[-35, 50], [35, 50]]) {
          const w = new GlbWriter();
          const half = Math.sin((tilt * DEG) / 2);
          w.scene([w.node({ name: 'card', mesh: addMesh(w, gridData(1, 30), { material: material(w, [0.8, 0.8, 0.8]) }), rotation: [0, 0, half, Math.cos((tilt * DEG) / 2)] })]);
          await openBytes(env.frame, w.build());
          env.frame.camera.setPose({ fovY: 40 * DEG });
          env.frame.camera.setLookFrom([0, 12, 0], [0, -1, 0], [0, 0, -1]);
          env.frame.setLook(sunLook({ sunDirection: sunFrom(e) }));
          const hdr = await drawComplete(ctx, env);
          const n = [-Math.sin(tilt * DEG), Math.cos(tilt * DEG), 0]; // the card's normal: +Y turned about z
          const nl = dot(n, sunFrom(e));
          ctx.assert(nl > 0.2, `the tilted card faces the sun (n.l = ${nl.toFixed(3)})`);
          let bad = 0;
          let seen = 0;
          let worst = 1;
          for (let y = 24; y < W - 24; y++) {
            for (let x = 24; x < W - 24; x++) {
              const v = hdr[(y * W + x) * 4 + 1] / (LIT * nl);
              seen++;
              worst = Math.min(worst, v);
              if (v < 0.97) bad++;
            }
          }
          ctx.assert(bad === 0, `the card tilted ${tilt} degrees under a sun of ${e}: ${bad} of ${seen} pixels are in shadow (the least share is ${worst.toFixed(3)})`);
        }
      } finally { env.done(); }
    },
  },
  {
    name: 'shadows: the static map shades what no cascade reaches: 200 m from the camera a tall box has its shadow, and the ground beside it is in the sun',
    break: 'shadow-static-map-missing',
    rule: async (ctx) => {
      const W = 160;
      const env = await makeEnv(ctx, { width: W, height: W });
      try {
        // the core box (5 to 95 % of the node centres) holds x from 0 to 60, and the static map holds it
        await openBytes(env.frame, boxesFile([{ x: 1, z: 0, w: 1, h: 1, d: 1 }, { x: 60, z: 0, w: 8, h: 15, d: 8 }], { size: 600 }).bytes);
        env.frame.setLook(sunLook({ sunDirection: sunFrom(30, 180) })); // the sun on the +x side: the far box's shadow runs from x = 56 back to 30, inside the core box
        setDown(env.frame.camera, 30, 200, 0, 60);
        const hdr = await drawComplete(ctx, env);
        const row = groundRow(env, hdr, W / 2, LIT * 0.5);
        const dark = shareAt(row, 45);
        const light = shareAt(row, 15);
        ctx.assert(dark < 0.15, `the far box shades x = 45 (the share of the sun is ${dark.toFixed(3)})`);
        ctx.assert(light >= 0.97, `the ground at x = 15 is in the sun (the share is ${light.toFixed(3)})`);
      } finally { env.done(); }
    },
  },
  {
    name: 'shadows: a cascade box is a square of the same side whatever the camera does, its centre is on a texel grid of the world (a move of under a texel changes nothing, a move of one texel moves the box by one), and its depth range holds the part of the scene in its box and no more than that: kilometres of ground do not give a range of kilometres',
    break: 'shadow-origin-not-snapped',
    rule: async (ctx) => {
      const basis = sunBasis(sunFrom(35, 20));
      ctx.assert(Math.abs(dot(basis.right, basis.up)) < 1e-12 && Math.abs(dot(basis.right, basis.forward)) < 1e-12 && Math.abs(dot(basis.up, basis.forward)) < 1e-12, 'the axes are at right angles');
      ctx.assert(Math.abs(dot(basis.forward, sunFrom(35, 20)) + 1) < 1e-12, 'the light travels away from the sun');
      const box = { min: [-50, 0, -50], max: [50, 10, 50] };
      const size = 2048;
      const a = fitCascade(basis, [3.1, 1.6, -2.2], 5, size, box);
      const texel = a.texel;
      ctx.assert(Math.abs(texel - (2 * 7.5) / 2048) < 1e-12, `the nearest cascade's texel is 7.3 mm (${(texel * 1000).toFixed(3)})`);
      ctx.assert(Math.abs(a.cx / texel - Math.round(a.cx / texel)) < 1e-6 && Math.abs(a.cy / texel - Math.round(a.cy / texel)) < 1e-6, 'the centre is on the texel grid');
      const nudge = (k) => [3.1 + basis.right[0] * k, 1.6 + basis.right[1] * k, -2.2 + basis.right[2] * k];
      const b = fitCascade(basis, nudge(0.3 * texel), 5, size, box);
      ctx.assert(a.cx === b.cx && a.cy === b.cy && a.eye.every((v, i) => v === b.eye[i]), 'a move of under half a texel along the light\'s x axis leaves the box where it is');
      const c = fitCascade(basis, nudge(1.2 * texel), 5, size, box);
      ctx.assert(Math.abs(c.cx - a.cx - texel) < 1e-9 && c.cy === a.cy, `a move of 1.2 texels moves the box by one texel (${((c.cx - a.cx) / texel).toFixed(6)})`);
      ctx.assert(a.half === c.half, 'the side does not change with the camera');
      // the depth range holds every point of the scene's box that stands in the box of the map: 0 at the light's eye, `range` at the far end; and it is no longer than that part needs
      let inColumn = 0;
      let deepest = 0;
      for (let i = 0; i <= 20; i++) {
        for (let j = 0; j <= 4; j++) {
          for (let k = 0; k <= 20; k++) {
            const p = [-50 + 5 * i, 2.5 * j, -50 + 5 * k];
            if (Math.abs(dot(basis.right, p) - a.cx) > a.half || Math.abs(dot(basis.up, p) - a.cy) > a.half) continue;
            inColumn++;
            const d = dot(basis.forward, p.map((v, n) => v - a.eye[n]));
            deepest = Math.max(deepest, d);
            ctx.assert(d > 0 && d < a.range, `a point of the scene in the box is at depth ${d.toFixed(2)} of ${a.range.toFixed(2)}`);
          }
        }
      }
      ctx.assert(inColumn > 50, `${inColumn} sample points stand in the box of the map`);
      const whole = columnSpan(box, basis, 1e6, 1e6, 1); // a column that holds none of the scene
      ctx.assert(whole === null, 'a column that misses the box has no range');
      const wide = fitCascade(basis, [3.1, 1.6, -2.2], 150, size, { min: [-10000, -20, -10000], max: [10000, 400, 10000] });
      ctx.assert(wide.range < 1500, `a scene 20 km wide and 420 m high gives the far cascade a depth range of ${wide.range.toFixed(0)} m, not kilometres of it`);
      const core = { min: [0, 0, 0], max: [60, 15, 5] };
      const s = fitStatic(basis, core, size, box);
      let lo = [Infinity, Infinity];
      let hi = [-Infinity, -Infinity];
      for (let k = 0; k < 8; k++) {
        const c = [k & 1 ? core.max[0] : core.min[0], k & 2 ? core.max[1] : core.min[1], k & 4 ? core.max[2] : core.min[2]];
        [basis.right, basis.up].forEach((axis, i) => { lo[i] = Math.min(lo[i], dot(axis, c)); hi[i] = Math.max(hi[i], dot(axis, c)); });
      }
      ctx.assert(Math.abs(s.half - 1.05 * Math.max(hi[0] - lo[0], hi[1] - lo[1]) / 2) < 1e-9, `the static map's square is a twentieth wider than the core box's larger side (half side ${s.half.toFixed(3)})`);
      ctx.assert(Math.abs(s.cx - (lo[0] + hi[0]) / 2) < 1e-9 && Math.abs(s.cy - (lo[1] + hi[1]) / 2) < 1e-9, 'and it is centred on the core box');
    },
  },
];
