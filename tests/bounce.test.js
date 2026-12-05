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

// The ground bounce of Lit (job J4b, `groundBounce` in src/render/lit/lit.wgsl, the look's `bounce` in src/core/look.js): the light the ground sends back up on to
// the faces that look down. A white card of the Lambert term (no BRDF, exposure 1, white sky) is drawn by the whole frame and the HDR target is read back; what
// the bounce should be is worked out here in doubles from the look: a vertical wall lit by no sun at all gets
//   (1 / pi) x (E_sky / 2 + bounce x (E_sun x sin(elevation) + E_sky) / 2)
// and a face that looks up gets nothing of the bounce.

import { makeFrame, openBytes, readPixels, showMode } from './lib/engine.js';
import { GlbWriter } from './lib/glbwriter.js';
import { addMesh, gridData } from './lib/synth.js';
import { createLitRenderer, LIT_WGSL } from '../src/render/lit/index.js';
import { createShadows } from '../src/render/lit/shadows.js';
import { LOOK_EXTRAS, LOOK_LAYOUT, TERMS, fullLook, packLook } from '../src/core/look.js';
import { DEFAULT_LOOK } from '../src/core/camera.js';

const PI = Math.PI;
const DEG = PI / 180;
const SIZE = 64;
const EV_UNIT = -Math.log2(1.2); // the exposure that is 1: the HDR target holds the radiance itself

/** The look of these tests: a white sky of 2 lux, a sun of 3 lux, exposure 1, the Lambert term and the sky ambient only. `sunDirection` is toward the sun. */
const lookOf = (patch = {}) => fullLook({ ...DEFAULT_LOOK, sunLux: 3, skyLux: 2, skyColour: [1, 1, 1], ev100: EV_UNIT, terms: TERMS.skyAmbient, ...patch });

/** The radiance of a white vertical wall that the sun does not reach, in the HDR target: the sky light's half and the bounce's half. */
const wallRadiance = (look) => (0.5 / PI) * (look.skyLux + look.bounce * (look.sunLux * Math.max(look.sunDirection[1], 0) + look.skyLux));

async function makeEnv(ctx, { shadows } = {}) {
  const env = await makeFrame(ctx, {
    width: SIZE, height: SIZE, wgsl: [LIT_WGSL],
    renderers: { lit: () => { env.lit = createLitRenderer(shadows ? { shadows } : undefined); return env.lit; } },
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

/** The pixel (x, y) of an rgba16float texture, as four numbers. */
async function readHdrPixel(device, texture, width, height, x, y) {
  const bytesPerRow = Math.ceil((width * 8) / 256) * 256;
  const buf = device.createBuffer({ size: bytesPerRow * height, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
  const enc = device.createCommandEncoder();
  enc.copyTextureToBuffer({ texture }, { buffer: buf, bytesPerRow }, [width, height]);
  device.queue.submit([enc.finish()]);
  await buf.mapAsync(GPUMapMode.READ);
  const u16 = new Uint16Array(buf.getMappedRange().slice(0));
  buf.unmap();
  buf.destroy();
  return [0, 1, 2, 3].map((c) => half(u16[(y * bytesPerRow) / 2 + x * 4 + c]));
}

/** Show Lit, draw until the picture is complete (shadows included), and read the middle pixel of the HDR target. */
async function middle(ctx, env) {
  if (env.frame.viewMode !== 'lit') ctx.assert(await showMode(env.frame, 'lit'), 'Lit is shown');
  for (let i = 0; i < 8; i++) {
    env.frame.renderFrame();
    if (env.frame.progress() >= 1 && i >= 2) break;
  }
  await env.device.queue.onSubmittedWorkDone();
  return readHdrPixel(env.device, env.lit.debug().hdr, SIZE, SIZE, SIZE / 2, SIZE / 2);
}

const material = (w) => w.material({ pbrMetallicRoughness: { baseColorFactor: [1, 1, 1, 1], metallicFactor: 0, roughnessFactor: 1 } });
const near = (got, want, tol = 0.01) => Math.abs(got - want) <= tol * want + 1e-6;

/** A card of 20 x 20 m in the XZ plane (facing +Y), turned by `rotation` and moved to `translation`. */
const card = (w, mat, rotation, translation) => w.node({ mesh: addMesh(w, gridData(2, 20), { material: mat }), rotation, translation });
const S = Math.SQRT1_2;

/** The pixel of the SIZE x SIZE picture that the world point `p` falls in (the camera's own projection). */
function pixelAt(camera, p) {
  const d = p.map((v, k) => v - camera.eye[k]);
  const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  const t = Math.tan(camera.fovY / 2);
  const depth = dot(d, camera.forward);
  return [Math.floor(((dot(d, camera.right) / depth / t + 1) / 2) * SIZE), Math.floor(((1 - dot(d, camera.up) / depth / t) / 2) * SIZE)];
}

export const tests = [
  {
    name: 'bounce: a vertical wall gets the same bounce whichever way it faces (+Z or +X: up is the scene\'s +Y), as worked out from the look',
    break: 'bounce-ignores-up-axis',
    rule: async (ctx) => {
      // a wall that faces +Z (at z = -5) and one that faces +X (at x = -5); the sun is behind both, so only the sky and the bounce light them
      // (the axis presets rename the file's axes for the viewer's labels and never reach the renderer: they are not a variable here)
      const w = new GlbWriter();
      const mat = material(w);
      w.scene([card(w, mat, [S, 0, 0, S], [0, 10, -5]), card(w, mat, [0, 0, -S, S], [-5, 10, 0])]);
      const env = await makeEnv(ctx);
      try {
        await openBytes(env.frame, w.build());
        const look = lookOf({ sunDirection: [0, Math.sin(30 * DEG), -Math.cos(30 * DEG)] });
        env.frame.setLook(look);
        const want = wallRadiance(look);
        ctx.assert(want > 0.4 && want < 0.5, `(the wall's radiance by hand: ${want})`);
        const seen = [];
        for (const [name, eye, forward] of [['+Z wall', [0, 1, 6], [0, 0, -1]], ['+X wall', [6, 1, 0], [-1, 0, 0]]]) {
          env.frame.camera.setLookFrom(eye, forward, [0, 1, 0]);
          env.frame.invalidate();
          const got = await middle(ctx, env);
          seen.push(got[1]);
          ctx.assert(near(got[1], want), `the ${name}: the HDR target holds ${got[1]}, worked out by hand ${want}`);
        }
        ctx.assert(Math.max(...seen) - Math.min(...seen) <= 1e-3 * want, `the two pictures agree: ${seen.join(', ')}`);
      } finally { env.done(); }
    },
  },
  {
    name: 'bounce: a wall in the sun\'s shadow keeps its whole bounce: the bounce is sky light, which a shadow does not touch',
    break: 'bounce-in-sun-share',
    rule: async (ctx) => {
      // a wall facing +Z, the sun 30 degrees high on the +Z side, and a canopy 3 m up that reaches 8 m out from the wall: the wall's foot is in its shadow
      const w = new GlbWriter();
      const mat = material(w);
      w.scene([card(w, mat, [S, 0, 0, S], [0, 10, -5]), card(w, mat, [0, 0, 0, 1], [0, 3, 0])]);
      const shadows = createShadows();
      const env = await makeEnv(ctx, { shadows });
      try {
        await openBytes(env.frame, w.build());
        env.frame.camera.setLookFrom([0, 1, 6], [0, 0, -1], [0, 1, 0]);
        const sunny = lookOf({ sunDirection: [0, Math.sin(30 * DEG), Math.cos(30 * DEG)], terms: TERMS.skyAmbient | TERMS.shadows });
        env.frame.setToggles({ shadows: false });
        env.frame.setLook(sunny);
        const lit = await middle(ctx, env);
        const sunTerm = (1 / PI) * sunny.sunLux * Math.cos(30 * DEG);
        ctx.assert(near(lit[1], wallRadiance(sunny) + sunTerm), `with the shadows off the wall has the sun, the sky and the bounce: ${lit[1]}, by hand ${wallRadiance(sunny) + sunTerm}`);
        env.frame.setToggles({ shadows: true });
        const got = await middle(ctx, env);
        ctx.assert(near(got[1], wallRadiance(sunny)), `in the canopy's shadow the wall has the sky and the whole bounce, no sun: ${got[1]}, by hand ${wallRadiance(sunny)}`);
      } finally { env.done(); }
    },
  },
  {
    name: 'bounce: a face that looks up gets exactly none of it (the picture with the bounce is the picture without)',
    break: 'bounce-on-up-face',
    rule: async (ctx) => {
      const w = new GlbWriter();
      const mat = material(w);
      w.scene([card(w, mat, [0, 0, 0, 1], [0, 0, 0])]);
      const env = await makeEnv(ctx);
      try {
        await openBytes(env.frame, w.build());
        env.frame.camera.setLookFrom([0, 10, 0], [0, -1, 0], [0, 0, -1]);
        const base = lookOf({ sunDirection: [0, Math.sin(30 * DEG), Math.cos(30 * DEG)] });
        env.frame.setLook({ ...base, bounce: 0 });
        const off = await middle(ctx, env);
        env.frame.setLook({ ...base, bounce: 0.2 });
        const on = await middle(ctx, env);
        ctx.assert(off[1] > 0.3, `(the up-facing card is lit: ${off[1]})`);
        ctx.eq(on.slice(0, 3).join(), off.slice(0, 3).join(), 'a face that looks up has the same radiance with the bounce on and off');
        env.frame.setLook({ ...base, bounce: 1 });
        ctx.eq((await middle(ctx, env)).slice(0, 3).join(), off.slice(0, 3).join(), 'and with a bounce of 1');
      } finally { env.done(); }
    },
  },
  {
    name: 'bounce: the look carries it in the Look uniform (horizon.w): 0.2 by default, the slider\'s value when set, never negative',
    break: 'bounce-not-packed',
    rule: async (ctx) => {
      const at = LOOK_LAYOUT.find((f) => f[0] === 'horizon')[2] / 4;
      const packed = (look) => new Float32Array(packLook(look))[at + 3];
      ctx.eq(LOOK_EXTRAS.bounce, 0.2, 'the default ground albedo is 0.2');
      ctx.assert(Math.abs(packed(DEFAULT_LOOK) - 0.2) < 1e-7, `the default look packs 0.2: ${packed(DEFAULT_LOOK)}`);
      ctx.assert(Math.abs(packed({ ...DEFAULT_LOOK, bounce: 0.6 }) - 0.6) < 1e-7, 'a bounce of 0.6 is packed');
      ctx.eq(packed({ ...DEFAULT_LOOK, bounce: 0 }), 0, 'a bounce of 0 is packed as 0');
      ctx.eq(packed({ ...DEFAULT_LOOK, bounce: -1 }), 0, 'a negative bounce is 0');
    },
  },
  {
    name: 'bounce: with bounce 1 and no sun a vertical wall is as bright as a uniform world of the same sky (E / pi, section 13 of the design notes: 0.5 from the sky, 0.5 from the ground)',
    break: 'bounce-half-energy',
    rule: async (ctx) => {
      const w = new GlbWriter();
      w.scene([card(w, material(w), [S, 0, 0, S], [0, 10, -5])]);
      const env = await makeEnv(ctx);
      try {
        await openBytes(env.frame, w.build());
        env.frame.camera.setLookFrom([0, 1, 6], [0, 0, -1], [0, 1, 0]);
        env.frame.setLook(lookOf({ sunLux: 0, skyLux: PI, bounce: 1 })); // a sky of E = pi lux is a uniform world of radiance 1
        const got = await middle(ctx, env);
        ctx.assert(near(got[1], 1, 0.005), `the wall under bounce 1 and no sun holds ${got[1]}, the uniform world's 1`);
        env.frame.setLook({ bounce: 0 });
        const half = await middle(ctx, env);
        ctx.assert(near(half[1], 0.5, 0.005), `and 0.5 without the bounce: ${half[1]}`);
      } finally { env.done(); }
    },
  },
  {
    name: 'bounce: a metal gets no diffuse bounce (its picture is the same with the bounce on and off), a dielectric gets it',
    break: 'bounce-ignores-metallic',
    rule: async (ctx) => {
      const w = new GlbWriter();
      const metal = w.material({ pbrMetallicRoughness: { baseColorFactor: [0.5, 0.5, 0.5, 1], metallicFactor: 1, roughnessFactor: 1 } });
      const plastic = w.material({ pbrMetallicRoughness: { baseColorFactor: [0.5, 0.5, 0.5, 1], metallicFactor: 0, roughnessFactor: 1 } });
      w.scene([card(w, metal, [S, 0, 0, S], [0, 10, -5]), card(w, plastic, [S, 0, 0, S], [0, 10, -20])]);
      const env = await makeEnv(ctx);
      try {
        await openBytes(env.frame, w.build());
        const base = lookOf({ sunDirection: [0, Math.sin(30 * DEG), -Math.cos(30 * DEG)], terms: TERMS.brdf | TERMS.skyAmbient });
        for (const [name, eye, wallZ, metallic] of [['the metal wall', [0, 1, 6], -5, true], ['the dielectric wall', [0, 1, -12], -20, false]]) {
          env.frame.camera.setLookFrom(eye, [0, 0, -1], [0, 1, 0]);
          env.frame.setLook({ ...base, bounce: 0 });
          const off = await middle(ctx, env);
          env.frame.setLook({ ...base, bounce: 1 });
          const on = await middle(ctx, env);
          ctx.assert(off[1] > 0.01, `(${name} is lit by the sky: ${off[1]}; wall at z ${wallZ})`);
          if (metallic) ctx.eq(on.slice(0, 3).join(), off.slice(0, 3).join(), `${name} has the same radiance with the bounce on and off`);
          else ctx.assert(on[1] > off[1] * 1.3, `${name} is lifted by the bounce: ${on[1]} against ${off[1]}`);
        }
      } finally { env.done(); }
    },
  },
  {
    name: 'bounce: the bounce is sky light that the ambient occlusion darkens: a wall lit by the bounce alone is darker at the foot of a corner with the occlusion than without it',
    break: 'bounce-outside-ao',
    rule: async (ctx) => {
      // no sky, a sun behind the wall: the wall has the ground's bounce and nothing else; the floor in front of it is the corner
      const w = new GlbWriter();
      const mat = material(w);
      w.scene([card(w, mat, [S, 0, 0, S], [0, 10, -5]), card(w, mat, [0, 0, 0, 1], [0, 0, 0])]);
      const env = await makeEnv(ctx);
      try {
        await openBytes(env.frame, w.build());
        env.frame.camera.setLookFrom([0, 1.6, 1.5], [0, -0.3, -1], [0, 1, 0]);
        env.frame.setLook(lookOf({ sunDirection: [0, Math.sin(30 * DEG), -Math.cos(30 * DEG)], sunLux: 2, skyLux: 0, bounce: 1, terms: TERMS.skyAmbient | TERMS.ao, aoPolicy: 'always', aoRadius: 3, aoStrength: 3 }));
        ctx.assert(await showMode(env.frame, 'lit'), 'Lit is shown');
        const shot = async () => {
          for (let i = 0; i < 4; i++) env.frame.renderFrame();
          await env.device.queue.onSubmittedWorkDone();
          return readPixels(env.device, env.target.texture, SIZE, SIZE);
        };
        const cam = env.frame.camera;
        const [x, y] = pixelAt(cam, [0, 0.4, -5]);
        const on = await shot();
        env.frame.setToggles({ ao: false });
        const off = await shot();
        const g = (pic) => pic[(y * SIZE + x) * 4 + 1];
        ctx.assert(g(off) > 20, `(the wall is lit by the bounce: ${g(off)} without the occlusion at ${x},${y})`);
        ctx.assert(g(on) < 0.85 * g(off), `the wall 0.4 m above the corner is darker with the occlusion: ${g(on)} against ${g(off)}`);
      } finally { env.done(); }
    },
  },
  {
    name: 'bounce: it goes with the sky-ambient term: with that flag off the bounce adds nothing, however large',
    break: 'bounce-flag-ignored',
    rule: async (ctx) => {
      const w = new GlbWriter();
      w.scene([card(w, material(w), [S, 0, 0, S], [0, 10, -5])]);
      const env = await makeEnv(ctx);
      try {
        await openBytes(env.frame, w.build());
        env.frame.camera.setLookFrom([0, 1, 6], [0, 0, -1], [0, 1, 0]);
        const base = lookOf({ sunDirection: [0, Math.sin(30 * DEG), -Math.cos(30 * DEG)], terms: TERMS.brdf });
        env.frame.setLook({ ...base, bounce: 0 });
        const off = await middle(ctx, env);
        env.frame.setLook({ ...base, bounce: 1 });
        const on = await middle(ctx, env);
        ctx.eq(on.slice(0, 3).join(), off.slice(0, 3).join(), 'with the sky ambient flag off the wall has the same radiance with the bounce on and off');
        env.frame.setLook({ ...base, terms: TERMS.brdf | TERMS.skyAmbient, bounce: 1 });
        ctx.assert((await middle(ctx, env))[1] > off[1] + 0.05, 'and with the flag on the bounce lights it (the test can tell)');
      } finally { env.done(); }
    },
  },
];
