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

// The sun and the Look panel (core/look.js, ui/lookpanel.js, core/wgsl/look.wgsl): the angles of the sun in Blender's convention on glTF
// axes (checked against the views of camera.js, not against look.js), the default vector after the panel is used, the Look uniform
// field by field (the WGSL text, and a GPU round trip), the start sun from a file's directional light (first open only), the cost of
// a slider drag (one frame per tick, then idle), and the greying of the toggles. The numbers the expectations are made of are
// written out here, from the design (view modes design, section 4), not taken from look.js.

import { makeFrame, openBytes, readPixels, readBuffer, shaders } from './lib/engine.js';
import { GlbWriter } from './lib/glbwriter.js';
import { addMesh } from './lib/synth.js';
import { loadGlb } from '../src/core/gltf.js';
import { DEFAULT_LOOK, VIEWS } from '../src/core/camera.js';
import { LOOK_LAYOUT, LOOK_RANGES, LOOK_UNIFORM_BYTES, TERMS, fullLook, packLook, startSun, sunAngles, sunVector, wireStartSun } from '../src/core/look.js';
import { mountLookPanel } from '../src/ui/lookpanel.js';
import { createHooks, createPanelContext } from '../src/ui/panelcontext.js';
import { createModeBar, createNotesBadge, wireLoadNotes } from '../src/ui/viewmodes.js';

const deg = Math.PI / 180;

/** The default sun vector, written out: the numbers of the design, normalised the plain way. */
const DEFAULT_SUN = (() => {
  const v = [-0.45, 0.75, -0.48];
  const n = Math.hypot(...v);
  return v.map((c) => c / n);
})();

const near = (a, b, eps) => Math.abs(a - b) <= eps;
const nearAll = (a, b, eps) => a.length === b.length && a.every((v, i) => near(v, b[i], eps));
const fmt = (v) => `[${Array.from(v).map((c) => (typeof c === 'number' ? c.toPrecision(9) : c)).join(', ')}]`;
const bitsOf = (v) => Array.from(v).map((c) => { const f = new Float64Array([c]); return new BigUint64Array(f.buffer)[0].toString(16); }).join(',');

const solid = (w, rgb) => w.material({ pbrMetallicRoughness: { baseColorFactor: [...rgb, 1], metallicFactor: 0 }, doubleSided: true });
const plate = () => ({
  positions: new Float32Array([-3, 0, -3, -3, 0, 3, 3, 0, 3, 3, 0, -3]), indices: new Uint16Array([0, 1, 2, 0, 2, 3]), min: [-3, 0, -3], max: [3, 0, 3],
});

// ----------------------------------------------------------------------------------------------- quaternions (own, for the light files)

const qmul = (a, b) => [
  a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1],
  a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0],
  a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3],
  a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2],
];
const qrot = (q, v) => { const r = qmul(qmul(q, [v[0], v[1], v[2], 0]), [-q[0], -q[1], -q[2], q[3]]); return [r[0], r[1], r[2]]; };
const qaxis = (axis, degrees) => {
  const n = Math.hypot(...axis);
  const s = Math.sin(degrees * deg / 2);
  return [axis[0] / n * s, axis[1] / n * s, axis[2] / n * s, Math.cos(degrees * deg / 2)];
};

const LIGHTS = 'KHR_lights_punctual';

/**
 * A file with a plate and the given lights. Each entry: `{ type?, intensity?, rotation?, translation?, scale?, matrix?, parent?, inScene?, scene?, raw?, lightIndex? }`.
 * `parent` is the index of an earlier entry whose node is this one's parent; `scene` is the scene (0 is the default one) the node is a
 * root of (`inScene: false`: of none); `raw` is the light's JSON as it stands (a light that is not well formed); `lightIndex` is the index the node names (default: its own). `opts.scenes`: how many
 * scenes the file has; `opts.defaultScene`: which one `scene` names. Returns the bytes.
 */
function lightFile(lights, opts = {}) {
  const w = new GlbWriter();
  const mesh = addMesh(w, plate(), { material: solid(w, [0.5, 0.5, 0.5]) });
  w.json.extensions = {
    [LIGHTS]: {
      lights: lights.map((l) => (l.raw !== undefined ? l.raw : { type: l.type || 'directional', color: [1, 0.9, 0.8], ...(l.intensity === undefined ? {} : { intensity: l.intensity }) })),
    },
  };
  w.extensionsUsed(LIGHTS);
  const indexOf = lights.map((l, i) => w.node({
    ...(l.rotation ? { rotation: l.rotation } : {}),
    ...(l.translation ? { translation: l.translation } : {}),
    ...(l.scale ? { scale: l.scale } : {}),
    ...(l.matrix ? { matrix: l.matrix } : {}),
    extensions: { [LIGHTS]: { light: l.lightIndex === undefined ? i : l.lightIndex } },
  }));
  lights.forEach((l, i) => {
    if (l.parent === undefined) return;
    const p = w.json.nodes[indexOf[l.parent]];
    p.children = [...(p.children || []), indexOf[i]];
  });
  const roots = Array.from({ length: opts.scenes || 1 }, () => []);
  roots[0].push(w.node({ mesh }));
  lights.forEach((l, i) => { if (l.parent === undefined && l.inScene !== false) roots[l.scene || 0].push(indexOf[i]); });
  for (const r of roots) w.scene(r);
  if (opts.defaultScene !== undefined) w.json.scene = opts.defaultScene;
  return w.build();
}

/** A column-major 4x4 matrix of rotation `q`, scale `s` and translation `t`, built here from the quaternion (the reader's own code is not used). */
function trsMatrix(q, s, t) {
  const cols = [[1, 0, 0], [0, 1, 0], [0, 0, 1]].map((e, i) => qrot(q, e).map((c) => c * s[i]));
  return [...cols[0], 0, ...cols[1], 0, ...cols[2], 0, ...t, 1];
}
const unitOf = (v) => { const n = Math.hypot(...v); return v.map((c) => c / n); };

/** The start sun of a file, read the way the viewer reads it (no frame). */
async function sunOf(bytes) {
  const { model } = await loadGlb(bytes, { readBin: false });
  return startSun(model);
}

// ----------------------------------------------------------------------------------------------- a frame stand-in for the DOM-only tests

/** The part of a frame the panel uses, with no GPU: a look, toggles, a mode and events. */
function stubFrame() {
  const listeners = [];
  const f = {
    look: { ...DEFAULT_LOOK },
    toggles: { shadows: true, ao: true, sky: true, wire: false },
    viewMode: 'flat',
    preparing: null,
    modes: [{ name: 'flat', state: 'shown' }, { name: 'lit', state: 'ready' }],
    writes: 0,
    toggleCalls: [],
    on(ev, fn) { const l = { ev, fn }; listeners.push(l); return () => { const i = listeners.indexOf(l); if (i >= 0) listeners.splice(i, 1); }; },
    emit(ev, payload = {}) { for (const l of [...listeners]) if (l.ev === ev) l.fn(payload); },
    setLook(patch) { f.writes++; f.look = { ...f.look, ...patch }; f.emit('look', { look: f.look }); return f.look; },
    setToggles(patch) { f.toggleCalls.push(patch); f.toggles = { ...f.toggles, ...patch }; return f.toggles; },
    invalidate() {},
    viewModes() { return f.modes.map((m) => ({ ...m })); },
    setViewMode() { return Promise.resolve(true); },
  };
  return f;
}

/** A host element on the page for a panel, removed by `done()`. */
function host() {
  const el = document.createElement('div');
  document.body.append(el);
  return { el, done: () => el.remove() };
}

const control = (root, name) => root.querySelector(`[data-look="${name}"]`);
/** Move a slider (or choose in a list) as a person would: set the value, then the input event. */
function drag(input, value, type = 'input') {
  input.value = String(value);
  input.dispatchEvent(new Event(type, { bubbles: true }));
}

/** A scheduler that holds one request, and the clock the frame reads (as the frame tests do). */
function fakeScheduler() {
  const s = {
    requests: 0, pending: null, next: 1,
    request(fn) { s.requests++; s.pending = { id: s.next++, fn }; return s.pending.id; },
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

/** The panel mounted on a real frame, the way the page does it: a context with the hooks of the frame. */
function mountOn(frame, el) {
  const hooks = createHooks(frame);
  const ctx = createPanelContext({ frame, keys: null, input: null, modeBar: null, panels: {}, hooks });
  const panel = mountLookPanel(el, ctx);
  return { panel, hooks, dispose() { panel.dispose(); hooks.dispose(); } };
}

// ----------------------------------------------------------------------------------------------- the Look struct, read from its text

/** The fields of `struct Look` and the `TERM_*` constants of look.wgsl text. */
function parseLook(text) {
  const clean = text.replace(/\r\n/g, '\n');
  const body = /struct Look \{([\s\S]*?)\n\}/.exec(clean);
  if (!body) throw new Error('look.wgsl has no struct Look');
  const fields = [];
  for (const line of body[1].split('\n')) {
    const m = /^\s*([A-Za-z_]\w*)\s*:\s*([A-Za-z0-9_<>]+)\s*,/.exec(line);
    if (m) fields.push({ name: m[1], type: m[2] });
  }
  const terms = {};
  for (const m of clean.matchAll(/^const (TERM_[A-Z_]+): u32 = (\d+)u;/gm)) terms[m[1]] = Number(m[2]);
  return { fields, terms };
}

/** The byte size and alignment of the types the struct may use (WGSL's rules for host-shareable types). */
const WGSL_TYPE = { vec4f: { size: 16, align: 16 }, vec4u: { size: 16, align: 16 }, vec4i: { size: 16, align: 16 }, 'vec4<f32>': { size: 16, align: 16 }, 'vec4<u32>': { size: 16, align: 16 } };

/** Bytes that differ between two pictures of the same size. */
function differing(a, b) {
  let n = 0;
  for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) n++;
  return n;
}

export const tests = [
  {
    name: 'sun: azimuth 0 is -Z, 90 is +X (Blender\'s convention on glTF axes, as the views of the camera name them), elevation is the angle above the horizon, and angles and vector derive from each other',
    break: 'look-azimuth-sign',
    rule: async (ctx) => {
      // Blender's Front view looks along +Y, which is -Z in glTF; Left looks along +X; Back +Z; Right -X. The sun at azimuth 0 is where Front looks.
      const cases = [[0, VIEWS.front.forward, 'Front, -Z'], [90, VIEWS.left.forward, 'Left, +X'], [180, VIEWS.back.forward, 'Back, +Z'], [270, VIEWS.right.forward, 'Right, -X']];
      for (const [az, want, what] of cases) {
        const v = sunVector(az, 0);
        ctx.assert(nearAll(v, want, 1e-12), `azimuth ${az} (${what}) gives ${fmt(v)}, expected ${fmt(want)}`);
        const back = sunAngles(want);
        ctx.assert(near(back.azimuth, az, 1e-9) && near(back.elevation, 0, 1e-9), `the vector ${fmt(want)} gives azimuth ${back.azimuth}, elevation ${back.elevation}, expected ${az}, 0`);
      }
      ctx.assert(nearAll(sunVector(0, 90), [0, 1, 0], 1e-12), `elevation 90 is straight up: ${fmt(sunVector(0, 90))}`);
      ctx.assert(nearAll(sunVector(123, -5), [Math.cos(-5 * deg) * Math.sin(123 * deg), Math.sin(-5 * deg), -Math.cos(-5 * deg) * Math.cos(123 * deg)], 1e-12), 'a general direction');
      ctx.assert(sunVector(30, 30)[1] > 0.499999 && sunVector(30, 30)[1] < 0.500001, 'elevation 30 is half way up');
      // the default sun: elevation of about 49 degrees, azimuth where x < 0 and z < 0, that is between 270 (-X) and 360 (-Z)
      const d = sunAngles(DEFAULT_LOOK.sunDirection);
      ctx.assert(near(d.elevation, Math.atan2(DEFAULT_SUN[1], Math.hypot(DEFAULT_SUN[0], DEFAULT_SUN[2])) / deg, 1e-9) && near(d.elevation, 48.7, 0.2), `the default elevation is ${d.elevation}`);
      ctx.assert(near(d.azimuth, 360 + Math.atan2(DEFAULT_SUN[0], -DEFAULT_SUN[2]) / deg, 1e-9) && d.azimuth > 270 && d.azimuth < 360, `the default azimuth is ${d.azimuth}`);
      // a round trip of angles
      for (const [az, el] of [[10, 20], [200, -3], [359, 80], [45.5, 60.25]]) {
        const r = sunAngles(sunVector(az, el));
        ctx.assert(near(r.azimuth, az, 1e-9) && near(r.elevation, el, 1e-9), `angles ${az}, ${el} come back as ${r.azimuth}, ${r.elevation}`);
      }
      ctx.assert(sunAngles([0, 1, 0]).azimuth === 0, 'straight up has no azimuth: 0');
    },
  },
  {
    name: 'sun: the default vector is the same bits after the panel opens, a slider moves and Reset is pressed, and the picture is today\'s',
    break: 'look-default-drift',
    rule: async (ctx) => {
      const h = host();
      const env = await makeFrame(ctx, { width: 128, height: 96 });
      try {
        const w = new GlbWriter();
        w.scene([w.node({ mesh: addMesh(w, plate(), { material: solid(w, [0.5, 0.25, 0.1]) }) })]);
        await openBytes(env.frame, w.build());
        env.frame.camera.setView({ target: [0, 0, 0], distance: 20, azimuth: 20 * deg, elevation: 60 * deg });
        const original = Array.from(DEFAULT_LOOK.sunDirection);
        ctx.eq(bitsOf(original), bitsOf(DEFAULT_SUN), 'DEFAULT_LOOK\'s vector is the numbers of the design');
        ctx.eq(bitsOf(env.frame.look.sunDirection), bitsOf(original), 'the frame\'s sun before the panel');
        env.frame.renderFrame();
        const before = await readPixels(env.device, env.target.texture, 128, 96);

        const mounted = mountOn(env.frame, h.el);
        ctx.eq(bitsOf(env.frame.look.sunDirection), bitsOf(original), 'the sun after the panel opened');
        ctx.eq(env.frame.revisions.sun, 0, 'opening the panel changed no sun');
        // the other fields are not written either
        ctx.eq(JSON.stringify(env.frame.look), JSON.stringify(DEFAULT_LOOK), 'the look after the panel opened');
        // open the tab, close it: nothing is written when the panel only follows
        env.frame.setLook({ ev100: 15.0 }); // the same value
        ctx.eq(bitsOf(env.frame.look.sunDirection), bitsOf(original), 'the sun after a write of something else');
        env.frame.renderFrame();
        const during = await readPixels(env.device, env.target.texture, 128, 96);
        ctx.eq(differing(before, during), 0, 'bytes of the picture that differ with the panel open');

        mounted.dispose();
        ctx.eq(bitsOf(env.frame.look.sunDirection), bitsOf(original), 'the sun after the panel closed');
        ctx.eq(bitsOf(DEFAULT_LOOK.sunDirection), bitsOf(DEFAULT_SUN), 'DEFAULT_LOOK itself is untouched');

        // a slider moves the sun; Reset gives the default vector back, bit for bit
        const again = mountOn(env.frame, h.el);
        drag(control(h.el, 'azimuth'), 100);
        ctx.assert(bitsOf(env.frame.look.sunDirection) !== bitsOf(original), 'the azimuth slider moved the sun');
        drag(control(h.el, 'elevation'), 10);
        ctx.assert(near(env.frame.look.sunDirection[1], Math.sin(10 * deg), 1e-9), `elevation 10: y is ${env.frame.look.sunDirection[1]}`);
        h.el.querySelector('button.lp-reset').click();
        ctx.eq(bitsOf(env.frame.look.sunDirection), bitsOf(original), 'the sun after Reset');
        ctx.assert(env.frame.look.sunDirection !== DEFAULT_LOOK.sunDirection, 'Reset hands out a copy, not the frozen default\'s own array');
        env.frame.renderFrame();
        const reset = await readPixels(env.device, env.target.texture, 128, 96);
        ctx.eq(differing(before, reset), 0, 'bytes of the picture that differ after Reset');
        again.dispose();
      } finally { h.done(); env.done(); }
    },
  },
  {
    name: 'sun: Reset gives every field of the default look back, the sun, the sky, the exposure and the parameters of the toggles',
    break: 'look-reset-incomplete',
    rule: async (ctx) => {
      const h = host();
      const f = stubFrame();
      const panel = mountLookPanel(h.el, { frame: f });
      try {
        drag(control(h.el, 'azimuth'), 200);
        drag(control(h.el, 'sunLux'), 40000);
        drag(control(h.el, 'skyLux'), 5000);
        drag(control(h.el, 'ev100'), 12 * 3);
        drag(control(h.el, 'aoRadius'), 2);
        drag(control(h.el, 'hazeVisibility'), 40);
        drag(control(h.el, 'aoPolicy'), 'still', 'change');
        f.setLook({ terms: 1 + 2 }); // a weak GPU's mask (a page sets it), and a sun slider held down
        ctx.eq(f.look.sunMoving, true, 'a sun slider is held');
        ctx.eq(f.look.ev100, 12, 'the exposure slider wrote EV 12');
        ctx.eq(f.look.sunLux, 40000, 'the sun illuminance');
        ctx.eq(f.look.aoRadius, 2, 'the AO radius');
        ctx.eq(f.look.hazeVisibility, 40000, 'the haze visibility, in metres');
        ctx.eq(f.look.aoPolicy, 'still', 'the AO policy');
        h.el.querySelector('button.lp-reset').click();
        ctx.eq(f.look.ev100, 15, 'EV100 after Reset');
        ctx.eq(f.look.sunLux, 100000, 'sun lux after Reset');
        ctx.eq(f.look.skyLux, 15000, 'sky lux after Reset');
        ctx.eq(fmt(f.look.skyColour), fmt([0.72, 0.84, 1.0]), 'sky colour after Reset');
        ctx.eq(bitsOf(f.look.sunDirection), bitsOf(DEFAULT_SUN), 'sun vector after Reset');
        ctx.eq(f.look.aoRadius, 3, 'AO radius after Reset');
        ctx.eq(f.look.aoStrength, 1, 'AO strength after Reset');
        ctx.eq(f.look.aoPolicy, 'auto', 'AO policy after Reset: the default is automatic (owner decision D3)');
        ctx.eq(f.look.terms, 127, 'the term mask after Reset: every term allowed');
        ctx.eq(f.look.sunMoving, false, 'no slider is held after Reset');
        ctx.eq(f.look.shadowSize, 2048, 'shadow map side of the nearest cascade after Reset');
        ctx.eq(f.look.shadowSizeOthers, 2048, 'shadow map side of the others after Reset');
        ctx.eq(f.look.hazeVisibility, 25000, 'haze visibility after Reset');
        ctx.eq(f.look.hazeScaleHeight, 1000, 'haze scale height after Reset');
        ctx.eq(control(h.el, 'ev100').value, '45', 'the exposure slider follows Reset (45 third stops)');
        ctx.eq(control(h.el, 'aoPolicy').value, 'auto', 'the AO list follows Reset');
      } finally { panel.dispose(); h.done(); }
    },
  },
  {
    name: 'sun: the ground bounce slider writes `bounce` (and shows it), and Reset gives the default 0.2 back, in the look and on the slider',
    break: 'bounce-reset-missing',
    rule: async (ctx) => {
      const h = host();
      const f = stubFrame();
      const panel = mountLookPanel(h.el, { frame: f });
      try {
        ctx.eq(f.look.bounce, undefined, '(the stub look is the camera default, which has no bounce: the panel and the packer fill in 0.2)');
        drag(control(h.el, 'bounce'), 0.65);
        ctx.eq(f.look.bounce, 0.65, 'the slider wrote the bounce');
        h.el.querySelector('button.lp-reset').click();
        ctx.eq(f.look.bounce, 0.2, 'bounce after Reset');
        ctx.eq(Number(control(h.el, 'bounce').value), 0.2, 'the slider follows Reset');
      } finally { panel.dispose(); h.done(); }
    },
  },
  {
    name: 'sun: the Look uniform is the WGSL struct, field by field: the text of look.wgsl, the offsets and the values a GPU reads',
    break: 'look-layout-mismatch',
    rule: async (ctx) => {
      const text = (await shaders()).look;
      const { fields, terms } = parseLook(text);
      // 1. the struct as WGSL lays it out against the list of the packer
      let offset = 0;
      const laid = fields.map((f) => {
        const t = WGSL_TYPE[f.type];
        ctx.assert(t, `the type ${f.type} of field ${f.name} is not one this test knows the layout of`);
        offset = Math.ceil(offset / t.align) * t.align;
        const at = offset;
        offset += t.size;
        return [f.name, f.type, at];
      });
      ctx.eq(JSON.stringify(laid), JSON.stringify(LOOK_LAYOUT), 'fields of struct Look (name, type, byte offset) against LOOK_LAYOUT');
      ctx.eq(Math.ceil(offset / 16) * 16, LOOK_UNIFORM_BYTES, 'the size of the struct against LOOK_UNIFORM_BYTES');
      // the flags of the shading terms
      const wanted = Object.fromEntries(Object.entries(TERMS).map(([k, v]) => [`TERM_${k.replace(/[A-Z]/g, (c) => `_${c}`).toUpperCase()}`, v]));
      ctx.eq(JSON.stringify(terms), JSON.stringify(wanted), 'the TERM_ constants of look.wgsl against TERMS');

      // 2. a GPU reads every field by its name, from the bytes the packer wrote
      const look = {
        sunDirection: [0.3, 0.8, 0.5].map((c) => c / Math.hypot(0.3, 0.8, 0.5)), sunLux: 80000, skyColour: [0.5, 0.7, 1.0], skyLux: 20000, ev100: 13,
        sunDiameter: 0.01, hazeVisibility: 10000, hazeScaleHeight: 700, hazeBaseHeight: 5, aoRadius: 2.5, aoStrength: 0.75, aoPolicy: 'still', shadowSize: 4096, shadowSizeOthers: 2048, bounce: 0.35,
      };
      const toggles = { shadows: true, ao: false, sky: true, wire: true };
      const dir = look.sunDirection;
      const half = look.sunDiameter / 2;
      const expect = {
        sun: [...dir, 80000],
        sunDisc: [0.01, Math.cos(half), 2 * Math.PI * (1 - Math.cos(half)), 0],
        sky: [0.5, 0.7, 1.0, 20000],
        horizon: [0.75, 0.85, 1.0, 0.35], // the colour halfway to white, and the ground bounce's albedo
        exposure: [1 / (1.2 * 2 ** 13), 13, 0, 0],
        haze: [3.912 / 10000, 700, 5, 10000],
        ao: [2.5, 0.75, 1, 0],
        shadow: [4096, 2048, 0, 0], // the nearest cascade's side, the others'
      };
      const flags = 1 + 2 + 8 + 4 + 16 + 64; // brdf, sky ambient, shadows, haze, sky background, wire (AO is toggled off)
      const { device } = await ctx.gpu();
      const copies = fields.map((f, i) => `  out[${i}] = ${f.type === 'vec4u' ? `bitcast<vec4f>(look.${f.name})` : `look.${f.name}`};`).join('\n');
      const code = `${text}
@group(0) @binding(0) var<uniform> look: Look;
@group(0) @binding(1) var<storage, read_write> out: array<vec4f, ${fields.length + 1}>;
@compute @workgroup_size(1) fn main() {
${copies}
  out[${fields.length}] = vec4f(
    select(0.0, 1.0, lookTerm(look, TERM_SHADOWS)), select(0.0, 1.0, lookTerm(look, TERM_AO)),
    select(0.0, 1.0, lookTerm(look, TERM_HAZE)), select(0.0, 1.0, lookTerm(look, TERM_BRDF)));
}`;
      const module = device.createShaderModule({ code });
      const info = await module.getCompilationInfo();
      ctx.assert(info.messages.every((m) => m.type !== 'error'), `look.wgsl does not compile: ${info.messages.map((m) => `${m.lineNum}: ${m.message}`).join('; ')}`);
      const pipeline = device.createComputePipeline({ layout: 'auto', compute: { module, entryPoint: 'main' } });
      const uniform = device.createBuffer({ size: LOOK_UNIFORM_BYTES, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
      const out = device.createBuffer({ size: (fields.length + 1) * 16, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC });
      try {
        device.queue.writeBuffer(uniform, 0, packLook(look, toggles));
        const group = device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: uniform } }, { binding: 1, resource: { buffer: out } }] });
        const enc = device.createCommandEncoder();
        const pass = enc.beginComputePass();
        pass.setPipeline(pipeline);
        pass.setBindGroup(0, group);
        pass.dispatchWorkgroups(1);
        pass.end();
        device.queue.submit([enc.finish()]);
        const raw = await readBuffer(device, out, (fields.length + 1) * 16);
        const f32 = new Float32Array(raw);
        const u32 = new Uint32Array(raw);
        fields.forEach((f, i) => {
          if (f.type === 'vec4u') {
            ctx.eq(u32[i * 4], flags, `field ${f.name}.x (the term flags)`);
            ctx.eq(Array.from(u32.subarray(i * 4 + 1, i * 4 + 4)).join(), '0,0,0', `field ${f.name}.yzw`);
            return;
          }
          const want = expect[f.name];
          ctx.assert(want, `field ${f.name} of struct Look is not one this test has an expectation for`);
          const got = Array.from(f32.subarray(i * 4, i * 4 + 4));
          ctx.assert(want.every((v, k) => near(got[k], v, Math.max(1e-6, Math.abs(v) * 2e-6))), `field ${f.name}: the GPU reads ${fmt(got)}, expected ${fmt(want)}`);
        });
        const tail = Array.from(f32.subarray(fields.length * 4, fields.length * 4 + 4));
        ctx.eq(tail.join(), '1,0,1,1', 'lookTerm: shadows on, AO off, haze on, BRDF on');

        // a weak GPU's mask: the toggles are all on, the look allows the BRDF, the sky ambient and the shadows only (1 + 2 + 8)
        const masked = new Uint32Array(packLook({ ...look, terms: 1 + 2 + 8 }, { shadows: true, ao: true, sky: true, wire: true }));
        const termsAt = LOOK_LAYOUT.find((f) => f[0] === 'terms')[2] / 4;
        ctx.eq(masked[termsAt], 1 + 2 + 8, 'the term flags of a masked look: what the toggles ask for and the mask allows');
        ctx.eq(new Uint32Array(packLook(look, { shadows: true, ao: true, sky: true, wire: true }))[termsAt], 127, 'a look with no mask allows every term');
      } finally { uniform.destroy(); out.destroy(); }
      // the number every lit shader clamps to is one constant, here
      ctx.assert(/^const LOOK_HDR_MAX: f32 = 60000\.0;/m.test(text), 'look.wgsl has `const LOOK_HDR_MAX: f32 = 60000.0;`');
    },
  },
  {
    name: 'sun: a file\'s brightest directional light gives the start sun when the file is first opened: its direction (toward the node\'s +Z, parents turned in) and its lux',
    break: 'start-sun-ignored',
    rule: async (ctx) => {
      const h = host();
      const env = await makeFrame(ctx, { width: 64, height: 48 });
      const unwire = wireStartSun(env.frame); // the page does this once, next to the frame; the panel only shows the result
      const mounted = mountOn(env.frame, h.el);
      try {
        // one light, turned by two rotations
        const q1 = qmul(qaxis([0, 1, 0], 130), qaxis([1, 0, 0], -40));
        const want1 = qrot(q1, [0, 0, 1]);
        ctx.assert(want1[1] > 0.3, `(the test's own light points the sun above the horizon: ${fmt(want1)})`);
        await openBytes(env.frame, lightFile([{ intensity: 64000, rotation: q1 }]));
        ctx.assert(nearAll(env.frame.look.sunDirection, want1, 1e-6), `one light: the sun is ${fmt(env.frame.look.sunDirection)}, expected ${fmt(want1)}`);
        ctx.eq(env.frame.look.sunLux, 64000, 'one light: the sun\'s lux');
        ctx.assert(env.frame.revisions.sun >= 1, 'the sun revision moved');
        // the panel's sliders show it
        const a = sunAngles(want1);
        ctx.eq(Number(control(h.el, 'azimuth').value), Math.round(a.azimuth), 'the azimuth slider shows the start sun');
        ctx.eq(Number(control(h.el, 'sunLux').value), 64000, 'the illuminance slider shows the start sun');

        // a light under a rotated, moved parent; a brighter light wins; a point light, a light outside the scene and a light with no intensity are not suns
        const qp = qaxis([0, 1, 0], 90);
        const qc = qaxis([1, 0, 0], -50);
        const want2 = qrot(qp, qrot(qc, [0, 0, 1]));
        ctx.assert(want2[1] > 0.3 && !nearAll(want2, qrot(qc, [0, 0, 1]), 0.1), `(the parent turns the light: ${fmt(want2)})`);
        await openBytes(env.frame, lightFile([
          { intensity: 3000, rotation: qaxis([1, 0, 0], -80) }, // dimmer
          { type: 'point', intensity: 150000, rotation: qaxis([0, 1, 0], 10) },
          { intensity: 140000, rotation: qaxis([0, 1, 0], 20), inScene: false },
          { intensity: 90000, rotation: qc, parent: 4, translation: [5, 6, 7] },
          { rotation: qp, translation: [1, 2, 3] }, // the parent: a light of its own with no intensity (1 lux), not the brightest
        ]));
        ctx.assert(nearAll(env.frame.look.sunDirection, want2, 1e-6), `nested lights: the sun is ${fmt(env.frame.look.sunDirection)}, expected ${fmt(want2)}`);
        ctx.eq(env.frame.look.sunLux, 90000, 'nested lights: the brightest directional light of the scene shown');
      } finally { unwire(); mounted.dispose(); h.done(); env.done(); }
    },
  },
  {
    name: 'sun: a new version of the open file does not take its sun again, a new file does, and a new file without a light brings back the default sun unless the person set one',
    break: 'start-sun-reset-on-reload',
    rule: async (ctx) => {
      const h = host();
      const env = await makeFrame(ctx, { width: 64, height: 48 });
      const unwire = wireStartSun(env.frame);
      const mounted = mountOn(env.frame, h.el);
      try {
        const a = qaxis([1, 0, 0], -60);
        const fileA = lightFile([{ intensity: 70000, rotation: a }]);
        await openBytes(env.frame, fileA);
        const startA = Array.from(env.frame.look.sunDirection);
        ctx.assert(nearAll(startA, qrot(a, [0, 0, 1]), 1e-6) && env.frame.look.sunLux === 70000, 'the first open took the file\'s sun');
        // the person moves the sun, then the file is saved again (a new version, the light unchanged)
        drag(control(h.el, 'azimuth'), 15);
        const mine = Array.from(env.frame.look.sunDirection);
        ctx.assert(!nearAll(mine, startA, 1e-3), 'the person moved the sun');
        const { model, bin } = await loadGlb(fileA, { readBin: true });
        await env.frame.reload(model, bin);
        ctx.eq(bitsOf(env.frame.look.sunDirection), bitsOf(mine), 'the sun after a reload of the file: the person\'s');
        ctx.eq(env.frame.look.sunLux, 70000, 'the lux after the reload');
        // another file with a light: its sun
        const b = qaxis([0, 0, 1], 35);
        await openBytes(env.frame, lightFile([{ intensity: 30000, rotation: qmul(qaxis([1, 0, 0], -70), b) }]));
        ctx.eq(env.frame.look.sunLux, 30000, 'a new file with a light takes it');
        // a file with no light, the sun still the one the last file gave: the default sun
        const plain = new GlbWriter();
        plain.scene([plain.node({ mesh: addMesh(plain, plate(), { material: solid(plain, [0.5, 0.5, 0.5]) }) })]);
        await openBytes(env.frame, plain.build());
        ctx.eq(bitsOf(env.frame.look.sunDirection), bitsOf(DEFAULT_SUN), 'a file without a light: the default sun');
        ctx.eq(env.frame.look.sunLux, 100000, 'and the default lux');
        // the person's own sun is left alone by the next file without a light
        drag(control(h.el, 'elevation'), 25);
        const own = Array.from(env.frame.look.sunDirection);
        await openBytes(env.frame, plain.build());
        ctx.eq(bitsOf(env.frame.look.sunDirection), bitsOf(own), 'a sun the person set stays when a file without a light is opened');
      } finally { unwire(); mounted.dispose(); h.done(); env.done(); }
    },
  },
  {
    name: 'sun: a drag of a slider draws one frame for the ticks it takes, however many input events come, and the loop is idle when it stops',
    break: 'lookpanel-spins',
    rule: async (ctx) => {
      const h = host();
      const clock = { t: 1000 };
      const env = await makeFrame(ctx, { width: 96, height: 72, extra: { now: () => clock.t, maxFramesInFlight: Infinity } });
      const mounted = mountOn(env.frame, h.el);
      try {
        const w = new GlbWriter();
        w.scene([w.node({ mesh: addMesh(w, plate(), { material: solid(w, [0.5, 0.5, 0.5]) }) })]);
        await openBytes(env.frame, w.build());
        const sched = fakeScheduler();
        env.frame.start(sched);
        drain(sched, clock);
        ctx.assert(sched.pending === null, 'idle before the drag');
        const frames = env.frame.frames;
        // five input events before the next tick: one frame
        for (const v of [200, 205, 210, 215, 220]) drag(control(h.el, 'azimuth'), v);
        ctx.assert(sched.pending !== null, 'the drag asked for a frame');
        const ticks = drain(sched, clock);
        ctx.eq(env.frame.frames - frames, 1, `frames drawn for five input events within one tick (${ticks} ticks)`);
        ctx.assert(sched.pending === null, 'idle once the drag stopped');
        // an input event in each of three ticks: three frames
        const before = env.frame.frames;
        for (const v of [230, 240, 250]) { drag(control(h.el, 'elevation'), v / 10); drain(sched, clock); }
        ctx.eq(env.frame.frames - before, 3, 'frames drawn for an input event in each of three ticks');
        ctx.assert(sched.pending === null, 'idle again');
        // the other sliders and the presets are the same: one frame
        const b2 = env.frame.frames;
        drag(control(h.el, 'ev100'), 36);
        drain(sched, clock);
        h.el.querySelector('button[data-preset="night"]').click();
        drain(sched, clock);
        ctx.eq(env.frame.frames - b2, 2, 'frames drawn for a slider and a preset');
        ctx.eq(env.frame.look.ev100, 0, 'the Night preset is EV 0');
        ctx.eq(env.frame.look.sunLux, 0, 'the Night preset has no sun');
        ctx.assert(sched.pending === null, 'idle at the end');
        // the drag wrote the vector of the angles the sliders had
        const dragged = [Math.cos(25 * deg) * Math.sin(220 * deg), Math.sin(25 * deg), -Math.cos(25 * deg) * Math.cos(220 * deg)];
        ctx.assert(nearAll(env.frame.look.sunDirection, dragged, 1e-9), `the sun after the drag is ${fmt(env.frame.look.sunDirection)}, expected ${fmt(dragged)}`);
      } finally { mounted.dispose(); h.done(); env.done(); }
    },
  },
  {
    name: 'sun: every control has a name and a value text, follows the look, writes what it shows, and a toggle the mode shown ignores is greyed with its reason and does nothing',
    break: 'lookpanel-toggles-not-greyed',
    rule: async (ctx) => {
      const h = host();
      const f = stubFrame();
      const panel = mountLookPanel(h.el, { frame: f });
      try {
        const sliders = [...h.el.querySelectorAll('input[type="range"]')];
        ctx.assert(sliders.length >= 9, `${sliders.length} sliders`);
        for (const s of sliders) {
          ctx.eq(s.labels.length, 1, `slider ${s.dataset.look} has one label`);
          ctx.assert(s.labels[0].textContent.trim().length > 2, `slider ${s.dataset.look} has a name`);
          ctx.assert((s.getAttribute('aria-valuetext') || '').length > 0, `slider ${s.dataset.look} has a value text`);
        }
        ctx.assert([...h.el.querySelectorAll('select')].every((s) => s.labels.length === 1), 'every list has a label');
        // what the sliders show at the start: the default sun, as whole degrees
        ctx.eq(control(h.el, 'azimuth').getAttribute('aria-valuetext'), '317°', 'the default azimuth');
        ctx.eq(control(h.el, 'elevation').getAttribute('aria-valuetext'), '49°', 'the default elevation');
        ctx.eq(control(h.el, 'sunLux').getAttribute('aria-valuetext'), '100,000 lx', 'the default sun illuminance');
        ctx.eq(control(h.el, 'ev100').getAttribute('aria-valuetext'), '15', 'the default EV100');
        ctx.eq(control(h.el, 'ev100').step, '1', 'the exposure slider moves in third stops: one third is one step');
        ctx.eq(control(h.el, 'ev100').max, '54', 'EV 18 is 54 third stops');
        const pressed = () => [...h.el.querySelectorAll('button[data-preset]')].filter((b) => b.getAttribute('aria-pressed') === 'true').map((b) => b.dataset.preset).join();
        ctx.eq(pressed(), 'sun', 'the default look is the Sun preset');
        // the look changes elsewhere (a start sun, a script): the controls follow, and write nothing
        const writes = f.writes;
        f.setLook({ ev100: 8, sunLux: 50000, sunDirection: [1, 0, 0] });
        const seen = f.writes - writes;
        ctx.eq(control(h.el, 'ev100').value, '24', 'EV 8 is 24 third stops');
        ctx.eq(pressed(), '', 'EV 8 with the sun and sky of Sun is no preset');
        ctx.eq(control(h.el, 'azimuth').getAttribute('aria-valuetext'), '90°', 'the sun at +X is azimuth 90');
        ctx.eq(control(h.el, 'elevation').getAttribute('aria-valuetext'), '0°', 'elevation 0');
        ctx.eq(f.writes - writes, seen, 'following the look writes nothing');
        f.setLook({ ev100: 8, sunLux: 0, skyLux: 500, skyColour: [0.95, 0.9, 0.8] });
        ctx.eq(pressed(), 'indoor', 'the Indoor values together are the Indoor preset');
        // straight up keeps the azimuth that was shown
        f.setLook({ sunDirection: [0, 1, 0] });
        ctx.eq(control(h.el, 'elevation').getAttribute('aria-valuetext'), '90°', 'straight up is elevation 90');
        ctx.eq(control(h.el, 'azimuth').getAttribute('aria-valuetext'), '90°', 'the azimuth stays where it was');
        // an elevation slider moved off the pole keeps that azimuth
        drag(control(h.el, 'elevation'), 45);
        ctx.assert(near(f.look.sunDirection[0] / Math.cos(45 * deg), 1, 1e-9), `the sun comes down along +X: ${fmt(f.look.sunDirection)}`);

        // the ranges are those of LOOK_RANGES (one home), the elevation slider reaches every sun a file can give, and its number is its text
        const range = (name) => [Number(control(h.el, name).min), Number(control(h.el, name).max)];
        for (const key of ['azimuth', 'elevation', 'sunLux', 'skyLux', 'hazeScaleHeight', 'aoRadius', 'aoStrength']) {
          ctx.eq(range(key).join(), LOOK_RANGES[key].join(), `the ${key} slider's range is LOOK_RANGES'`);
        }
        ctx.eq(range('ev100').join(), LOOK_RANGES.ev100.map((v) => v * 3).join(), 'the EV100 slider counts third stops over the range of LOOK_RANGES');
        ctx.eq(range('hazeVisibility').join(), LOOK_RANGES.hazeVisibility.map((v) => v / 1000).join(), 'the haze visibility slider is in kilometres over the range of LOOK_RANGES');
        for (const el of [-30, -90, 90]) {
          f.setLook({ sunDirection: sunVector(200, el) });
          const input = control(h.el, 'elevation');
          ctx.eq(Number(input.value), el, `a sun at ${el} degrees: the slider is there (it is not pinned at ${input.min})`);
          ctx.eq(Number.parseInt(input.getAttribute('aria-valuetext'), 10), Number(input.value), `a sun at ${el} degrees: the value text and the slider's number agree`);
        }

        // the toggles: Flat uses none of them
        const button = (key) => h.el.querySelector(`button[data-toggle="${key}"]`);
        for (const key of ['shadows', 'ao', 'sky', 'wire']) {
          ctx.eq(button(key).getAttribute('aria-disabled'), 'true', `${key} is greyed in Flat`);
          ctx.assert(/Flat does not use this/.test(h.el.querySelector(`#${button(key).getAttribute('aria-describedby')}`)?.textContent || ''), `${key} says why`);
        }
        button('ao').click();
        ctx.eq(f.toggleCalls.length, 0, 'a greyed toggle does nothing when pressed');
        f.viewMode = 'lit';
        f.emit('mode', { name: 'lit', old: 'flat' });
        for (const key of ['shadows', 'ao', 'sky', 'wire']) {
          ctx.eq(button(key).getAttribute('aria-disabled'), null, `${key} is usable in Lit`);
          ctx.eq(button(key).getAttribute('aria-describedby'), null, `${key} has no reason in Lit`);
        }
        ctx.eq(button('ao').getAttribute('aria-pressed'), 'true', 'AO is on at the start');
        button('ao').click();
        ctx.eq(JSON.stringify(f.toggleCalls), '[{"ao":false}]', 'pressing AO asks for it off');
        ctx.eq(button('ao').getAttribute('aria-pressed'), 'false', 'and the button shows it');
        f.setToggles({ ao: true, wire: true }); // the mode bar's buttons do this
        ctx.eq(button('ao').getAttribute('aria-pressed'), 'true', 'a change made elsewhere shows on the button');
        ctx.eq(button('wire').getAttribute('aria-pressed'), 'true', 'both of them');
        f.viewMode = 'wire';
        f.emit('mode', { name: 'wire', old: 'lit' });
        ctx.eq(button('shadows').getAttribute('aria-disabled'), 'true', 'Wire uses none of the toggles');
        // parameters are kept in the look
        drag(control(h.el, 'hazeScaleHeight'), 2500);
        ctx.eq(f.look.hazeScaleHeight, 2500, 'the haze scale height');
      } finally { panel.dispose(); h.done(); }
      ctx.eq(h.el.children.length, 0, 'the panel leaves nothing behind');
    },
  },
  {
    name: 'sun: a start sun always takes the light\'s direction, and its intensity as lux only from 1,000 lx up; below that the sun keeps its lux and the load notes say so',
    break: 'start-sun-dim-lux',
    rule: async (ctx) => {
      const env = await makeFrame(ctx, { width: 64, height: 48 });
      const button = document.createElement('button');
      const panel = document.createElement('div');
      const offNotes = wireLoadNotes(env.frame, createNotesBadge({ button, panel })); // heard first: the line must get to the list whichever hears 'load' first
      const unwire = wireStartSun(env.frame);
      try {
        const q = qmul(qaxis([0, 1, 0], 70), qaxis([1, 0, 0], -45));
        const want = qrot(q, [0, 0, 1]);
        ctx.assert(want[1] > 0.3, `(the test's own light points the sun above the horizon: ${fmt(want)})`);
        // a file written in W/m2 (Blender's sun strength): its direction, not its 3
        let opened = await openBytes(env.frame, lightFile([{ intensity: 3, rotation: q }]));
        ctx.assert(nearAll(env.frame.look.sunDirection, want, 1e-6), `a sun of 3 lux: the direction is ${fmt(env.frame.look.sunDirection)}, expected ${fmt(want)}`);
        ctx.eq(env.frame.look.sunLux, 100000, 'a sun of 3 lux is not the sun\'s lux: the lux stays');
        const note = 'The file\'s sun is 3 lux; kept 100,000 lux.';
        ctx.assert(opened.model.warnings.includes(note), `the load notes of the file: ${JSON.stringify(opened.model.warnings)}`);
        ctx.assert(!button.hidden && panel.textContent.includes(note), `the notes badge lists it: "${button.textContent}" / "${panel.textContent}"`);
        // the floor: 999 is below it, 1,000 is on it
        opened = await openBytes(env.frame, lightFile([{ intensity: 999, rotation: qaxis([1, 0, 0], -30) }]));
        ctx.eq(env.frame.look.sunLux, 100000, '999 lux is below the floor');
        ctx.assert(opened.model.warnings.some((t) => t === 'The file\'s sun is 999 lux; kept 100,000 lux.'), 'and says so');
        opened = await openBytes(env.frame, lightFile([{ intensity: 1000, rotation: qaxis([1, 0, 0], -30) }]));
        ctx.eq(env.frame.look.sunLux, 1000, '1,000 lux is taken');
        ctx.assert(!opened.model.warnings.some((t) => /sun is/.test(t)), 'with no note');
        // the lux the person has is the one that is kept; the number in the note is as the file has it
        env.frame.setLook({ sunLux: 50000 });
        opened = await openBytes(env.frame, lightFile([{ intensity: 2.5, rotation: q }]));
        ctx.eq(env.frame.look.sunLux, 50000, 'the person\'s lux stays');
        ctx.assert(opened.model.warnings.includes('The file\'s sun is 2.5 lux; kept 50,000 lux.'), `the note: ${JSON.stringify(opened.model.warnings)}`);
        // a file without a light after it: the direction goes back, the person's lux is not touched
        const plain = new GlbWriter();
        plain.scene([plain.node({ mesh: addMesh(plain, plate(), { material: solid(plain, [0.5, 0.5, 0.5]) }) })]);
        await openBytes(env.frame, plain.build());
        ctx.eq(bitsOf(env.frame.look.sunDirection), bitsOf(DEFAULT_SUN), 'a file without a light: the default direction');
        ctx.eq(env.frame.look.sunLux, 50000, 'and the person\'s lux, which the dim light never replaced');
      } finally { unwire(); offNotes(); env.done(); }
    },
  },
  {
    name: 'sun: a held sun slider sets look.sunMoving (not in the uniform) and lets go on change, pointer up, pointer cancel and blur, on Reset and when the panel goes; the release draws one frame',
    break: 'sun-moving-never-cleared',
    rule: async (ctx) => {
      const h = host();
      const clock = { t: 1000 };
      const env = await makeFrame(ctx, { width: 96, height: 72, extra: { now: () => clock.t, maxFramesInFlight: Infinity } });
      let mounted = mountOn(env.frame, h.el);
      try {
        const w = new GlbWriter();
        w.scene([w.node({ mesh: addMesh(w, plate(), { material: solid(w, [0.5, 0.5, 0.5]) }) })]);
        await openBytes(env.frame, w.build());
        const sched = fakeScheduler();
        env.frame.start(sched);
        drain(sched, clock);
        ctx.assert(!env.frame.look.sunMoving, 'no slider is held at the start');
        const moving = () => Boolean(env.frame.look.sunMoving);
        // a drag: the first input sets it, and it stays for the ticks of the drag
        for (const v of [200, 205, 210]) drag(control(h.el, 'azimuth'), v);
        ctx.eq(moving(), true, 'azimuth held');
        const sunRev = env.frame.revisions.sun;
        drain(sched, clock);
        ctx.eq(moving(), true, 'still held after the frame');
        // let go by change: one frame, no new sun
        const before = env.frame.frames;
        drag(control(h.el, 'azimuth'), 210, 'change');
        ctx.eq(moving(), false, 'azimuth let go on change');
        ctx.eq(env.frame.revisions.sun, sunRev, 'letting go is not a new sun');
        drain(sched, clock);
        ctx.eq(env.frame.frames - before, 1, 'the release draws one frame');
        ctx.assert(sched.pending === null, 'and then the loop is idle');
        // each way of letting go, on each sun slider
        for (const [name, value, release] of [['elevation', 30, 'pointerup'], ['sunLux', 50000, 'blur'], ['azimuth', 120, 'pointercancel']]) {
          drag(control(h.el, name), value);
          ctx.eq(moving(), true, `${name} held`);
          control(h.el, name).dispatchEvent(new Event(release));
          ctx.eq(moving(), false, `${name} let go on ${release}`);
        }
        // the sliders that are not the sun's do not hold it
        drag(control(h.el, 'ev100'), 36);
        drag(control(h.el, 'skyLux'), 5000);
        ctx.eq(moving(), false, 'exposure and sky are not the sun');
        // the uniform does not have it
        const bytes = (look) => Array.from(new Uint8Array(packLook(look))).join();
        ctx.eq(bytes({ ...env.frame.look, sunMoving: true }), bytes({ ...env.frame.look, sunMoving: false }), 'sunMoving is not in the Look uniform');
        // Reset lets go, and so does a panel that goes while a slider is held
        drag(control(h.el, 'elevation'), 40);
        h.el.querySelector('button.lp-reset').click();
        ctx.eq(moving(), false, 'Reset lets go');
        drag(control(h.el, 'elevation'), 41);
        ctx.eq(moving(), true, 'held again');
        mounted.dispose();
        mounted = null;
        ctx.eq(moving(), false, 'a panel that goes lets go');
      } finally { if (mounted) mounted.dispose(); h.done(); env.done(); }
    },
  },
  {
    name: 'sun: the AO policy is automatic by default (ao.z is 2), always is 0, only when still is 1, and the panel offers the three',
    break: 'ao-policy-auto-lost',
    rule: async (ctx) => {
      const z = (look) => new Float32Array(packLook(look))[26]; // the ao field is at byte 96, its z is the third float
      ctx.eq(fullLook({}).aoPolicy, 'auto', 'a look with no policy has the automatic one');
      ctx.eq(fullLook(DEFAULT_LOOK).aoPolicy, 'auto', 'and so has the frame\'s own look');
      ctx.eq(z(DEFAULT_LOOK), 2, 'the frame\'s own look packs automatic');
      ctx.eq(z({ ...DEFAULT_LOOK, aoPolicy: 'always' }), 0, 'always is 0');
      ctx.eq(z({ ...DEFAULT_LOOK, aoPolicy: 'still' }), 1, 'when still is 1');
      ctx.eq(z({ ...DEFAULT_LOOK, aoPolicy: 'auto' }), 2, 'automatic is 2');
      ctx.eq(z({ ...DEFAULT_LOOK, aoPolicy: 'sometimes' }), 2, 'a policy that is not known is the default');
      ctx.eq(z({ ...DEFAULT_LOOK, aoPolicy: 'toString' }), 2, 'a name of Object is not a policy');
      const h = host();
      const f = stubFrame();
      const panel = mountLookPanel(h.el, { frame: f });
      try {
        const list = control(h.el, 'aoPolicy');
        ctx.eq([...list.options].map((o) => o.value).join(), 'auto,always,still', 'the list offers the three');
        ctx.eq(list.value, 'auto', 'automatic is chosen at the start');
        drag(list, 'still', 'change');
        ctx.eq(f.look.aoPolicy, 'still', 'the list writes its choice');
        drag(list, 'auto', 'change');
        ctx.eq(f.look.aoPolicy, 'auto', 'and automatic again');
      } finally { panel.dispose(); h.done(); }
    },
  },
  {
    name: 'sun: the start sun of a parent with a non-uniform scale and a tilted light is the third column of the world matrix, not the normal matrix\'s and not the rotation alone',
    break: 'start-sun-ignores-scale',
    rule: async (ctx) => {
      const qp = qmul(qaxis([0, 1, 0], 40), qaxis([0, 0, 1], 15));
      const qc = qmul(qaxis([1, 0, 0], -35), qaxis([0, 0, 1], 20));
      const c = qrot(qc, [0, 0, 1]);
      const scale = [1, 4, 1];
      const want = unitOf(qrot(qp, c.map((v, i) => v * scale[i]))); // the light's -Z axis in the world: the parent's scale acts on the child's direction
      const inverseTranspose = unitOf(qrot(qp, c.map((v, i) => v / scale[i])));
      const rotationOnly = unitOf(qrot(qp, c));
      ctx.assert(!nearAll(want, inverseTranspose, 0.05) && !nearAll(want, rotationOnly, 0.05), `(the test's own scale matters: ${fmt(want)} against ${fmt(inverseTranspose)} and ${fmt(rotationOnly)})`);
      const sun = await sunOf(lightFile([
        { intensity: 80000, rotation: qc, parent: 1 },
        { rotation: qp, scale, translation: [3, 0, 0] }, // the parent: a light of its own with 1 lux, not the brightest
      ]));
      ctx.assert(sun !== null, 'the file has a sun');
      ctx.assert(nearAll(sun.direction, want, 1e-9), `the sun is ${fmt(sun.direction)}, expected ${fmt(want)}`);
      ctx.eq(sun.lux, 80000, 'the light below the scaled parent is the brightest');
      // a scale that mirrors (a negative axis) turns the direction round with it
      const mirrored = await sunOf(lightFile([{ intensity: 80000, rotation: qc, parent: 1 }, { scale: [1, 1, -1] }]));
      ctx.assert(nearAll(mirrored.direction, unitOf([c[0], c[1], -c[2]]), 1e-9), `mirrored in z: ${fmt(mirrored.direction)}`);
    },
  },
  {
    name: 'sun: a light on a node with a matrix is turned by the matrix, alone and below a parent with a matrix that scales non-uniformly',
    break: 'start-sun-ignores-matrix',
    rule: async (ctx) => {
      const q1 = qmul(qaxis([0, 1, 0], 130), qaxis([1, 0, 0], -40));
      const want1 = unitOf(qrot(q1, [0, 0, 1]));
      ctx.assert(want1[1] > 0.3 && !nearAll(want1, [0, 0, 1], 0.1), `(the test's own matrix turns the sun: ${fmt(want1)})`);
      const alone = await sunOf(lightFile([{ intensity: 70000, matrix: trsMatrix(q1, [2, 1, 3], [1, 2, 3]) }]));
      ctx.assert(alone !== null && nearAll(alone.direction, want1, 1e-9), `a node with a matrix: ${alone && fmt(alone.direction)}, expected ${fmt(want1)}`);
      // the same parent as for the scale test, written as a matrix
      const qp = qmul(qaxis([0, 1, 0], 40), qaxis([0, 0, 1], 15));
      const qc = qmul(qaxis([1, 0, 0], -35), qaxis([0, 0, 1], 20));
      const scale = [1, 4, 1];
      const want2 = unitOf(qrot(qp, qrot(qc, [0, 0, 1]).map((v, i) => v * scale[i])));
      const below = await sunOf(lightFile([
        { intensity: 80000, rotation: qc, parent: 1 },
        { matrix: trsMatrix(qp, scale, [3, 0, 0]) },
      ]));
      ctx.assert(below !== null && nearAll(below.direction, want2, 1e-9), `below a parent with a matrix: ${below && fmt(below.direction)}, expected ${fmt(want2)}`);
    },
  },
  {
    name: 'sun: a spot light, a point light and a light of zero or negative intensity are not suns',
    break: 'start-sun-takes-any-light',
    rule: async (ctx) => {
      const up = qaxis([1, 0, 0], -80);
      const q5 = qmul(qaxis([0, 1, 0], 25), qaxis([1, 0, 0], -50));
      const notSuns = [
        { type: 'spot', intensity: 150000, rotation: up },
        { type: 'point', intensity: 140000, rotation: up },
        { intensity: 0, rotation: up },
        { intensity: -3000, rotation: up },
      ];
      ctx.eq(await sunOf(lightFile(notSuns)), null, 'a file with only lights that are not suns has no start sun');
      const sun = await sunOf(lightFile([...notSuns, { intensity: 5000, rotation: q5 }]));
      ctx.assert(sun !== null && sun.lux === 5000 && nearAll(sun.direction, unitOf(qrot(q5, [0, 0, 1])), 1e-9), `the one directional light is the sun: ${sun && fmt(sun.direction)} at ${sun && sun.lux} lux`);
    },
  },
  {
    name: 'sun: the start sun comes from the default scene only: a brighter light in another scene is not the sun, and the default scene can be the second',
    break: 'start-sun-reads-all-scenes',
    rule: async (ctx) => {
      const qa = qaxis([1, 0, 0], -60);
      const qb = qaxis([1, 0, 0], -30);
      const lights = [{ intensity: 20000, rotation: qa, scene: 0 }, { intensity: 90000, rotation: qb, scene: 1 }];
      const first = await sunOf(lightFile(lights, { scenes: 2 }));
      ctx.assert(first !== null && first.lux === 20000 && nearAll(first.direction, unitOf(qrot(qa, [0, 0, 1])), 1e-9), `scene 0 is the default: ${first && first.lux} lux`);
      const second = await sunOf(lightFile(lights, { scenes: 2, defaultScene: 1 }));
      ctx.assert(second !== null && second.lux === 90000 && nearAll(second.direction, unitOf(qrot(qb, [0, 0, 1])), 1e-9), `scene 1 is the default: ${second && second.lux} lux`);
    },
  },
  {
    name: 'sun: the page wires the start sun, not the panel: a frame with no panel gets it, a panel on a frame that is not wired does not',
    break: 'lookpanel-wires-start-sun',
    rule: async (ctx) => {
      const h = host();
      const env = await makeFrame(ctx, { width: 64, height: 48 });
      const mounted = mountOn(env.frame, h.el);
      let unwire = null;
      try {
        const qa = qaxis([1, 0, 0], -60);
        // the panel is mounted and nothing is wired: the file's light is not read
        await openBytes(env.frame, lightFile([{ intensity: 70000, rotation: qa }]));
        ctx.eq(bitsOf(env.frame.look.sunDirection), bitsOf(DEFAULT_SUN), 'a panel alone does not give the start sun');
        ctx.eq(env.frame.look.sunLux, 100000, 'nor its lux');
        // wired by the page: the next file's light is the start sun, with the panel showing it
        unwire = wireStartSun(env.frame);
        const qb = qaxis([0, 1, 0], 100);
        await openBytes(env.frame, lightFile([{ intensity: 60000, rotation: qb }]));
        ctx.assert(nearAll(env.frame.look.sunDirection, qrot(qb, [0, 0, 1]), 1e-6), `wired: the sun is ${fmt(env.frame.look.sunDirection)}`);
        ctx.eq(env.frame.look.sunLux, 60000, 'wired: its lux');
        ctx.eq(Number(control(h.el, 'sunLux').value), 60000, 'the panel shows it');
      } finally { if (unwire) unwire(); mounted.dispose(); h.done(); env.done(); }
      // and a frame with no panel at all
      const bare = await makeFrame(ctx, { width: 64, height: 48 });
      const offBare = wireStartSun(bare.frame);
      try {
        const q = qaxis([0, 1, 0], 100);
        await openBytes(bare.frame, lightFile([{ intensity: 60000, rotation: q }]));
        ctx.eq(bare.frame.look.sunLux, 60000, 'a frame with no panel has the start sun');
      } finally { offBare(); bare.done(); }
    },
  },
  {
    name: 'sun: the toggles of the panel are greyed by the rule of the mode bar, while a mode is prepared too, and no two buttons of the page have the same name',
    break: 'lookpanel-greys-by-asked',
    rule: async (ctx) => {
      const h = host();
      const barHost = document.createElement('span');
      document.body.append(barHost);
      const f = stubFrame();
      const bar = createModeBar({ root: barHost, frame: f, storage: { getItem: () => null, setItem() {} } });
      const panel = mountLookPanel(h.el, { frame: f, modeBar: bar });
      try {
        const keys = ['shadows', 'ao', 'sky', 'wire'];
        const greyed = (root, key) => root.querySelector(`button[data-toggle="${key}"]`).getAttribute('aria-disabled') === 'true';
        const agree = (when) => {
          for (const key of keys) ctx.eq(greyed(h.el, key), greyed(barHost, key), `${when}: the panel's ${key} is greyed as the bar's is`);
        };
        agree('Flat shown');
        ctx.assert(keys.every((k) => greyed(h.el, k)), 'Flat uses none of the toggles');
        // Lit is asked for and is not shown yet: the bar says what the mode shown says, and so does the panel
        f.preparing = 'lit';
        f.emit('preparing', { name: 'lit' });
        agree('Lit prepared');
        ctx.assert(keys.every((k) => greyed(h.el, k)), 'still greyed while Lit is prepared');
        // Lit is shown
        f.viewMode = 'lit';
        f.preparing = null;
        f.emit('mode', { name: 'lit', old: 'flat' });
        f.emit('preparing', { name: null });
        agree('Lit shown');
        ctx.assert(!greyed(h.el, 'shadows') && !greyed(h.el, 'ao') && !greyed(h.el, 'sky'), 'Lit uses the toggles');
        // Flat is asked for from Lit: Lit is shown until Flat is
        f.preparing = 'flat';
        f.emit('preparing', { name: 'flat' });
        agree('Flat prepared');
        ctx.assert(!greyed(h.el, 'shadows'), 'still live while Flat is prepared');
        // names: the panel's buttons say they are the panel's
        const name = (b) => b.getAttribute('aria-label') || b.textContent.trim();
        const buttons = [...barHost.querySelectorAll('button'), ...h.el.querySelectorAll('button')];
        const names = buttons.map(name);
        ctx.eq(new Set(names).size, names.length, `no two buttons have the same name: ${names.join(' | ')}`);
        for (const key of keys) {
          const b = h.el.querySelector(`button[data-toggle="${key}"]`);
          ctx.assert(/\(Look panel\)$/.test(name(b)) && name(b).startsWith(b.textContent.trim()), `the name of the panel's ${key} button: "${name(b)}" (it starts with the visible text)`);
        }
      } finally { panel.dispose(); bar.dispose(); barHost.remove(); h.done(); }
    },
  },
  {
    name: 'sun: Reset leaves the toggles as they are, on or off, and gives everything else back',
    break: 'lookpanel-reset-toggles',
    rule: async (ctx) => {
      const h = host();
      const f = stubFrame();
      f.viewMode = 'lit';
      const panel = mountLookPanel(h.el, { frame: f });
      try {
        const button = (key) => h.el.querySelector(`button[data-toggle="${key}"]`);
        button('ao').click(); // on at the start: off
        button('wire').click(); // off at the start: on
        drag(control(h.el, 'azimuth'), 200);
        const calls = f.toggleCalls.length;
        const toggles = JSON.stringify(f.toggles);
        ctx.eq(toggles, '{"shadows":true,"ao":false,"sky":true,"wire":true}', 'the toggles before Reset');
        h.el.querySelector('button.lp-reset').click();
        ctx.eq(JSON.stringify(f.toggles), toggles, 'the toggles after Reset');
        ctx.eq(f.toggleCalls.length, calls, 'Reset asked for no toggle');
        ctx.eq(button('ao').getAttribute('aria-pressed'), 'false', 'AO is still off on its button');
        ctx.eq(button('wire').getAttribute('aria-pressed'), 'true', 'Wire is still on on its button');
        ctx.eq(bitsOf(f.look.sunDirection), bitsOf(DEFAULT_SUN), 'and the sun is the default');
      } finally { panel.dispose(); h.done(); }
    },
  },
  {
    name: 'sun: a light that cannot be read is skipped and never fails the load of the file',
    break: 'start-sun-unreadable-fails-load',
    rule: async (ctx) => {
      // a model whose light data throws when it is read: the listener of the frame must not
      const f = stubFrame();
      const unwire = wireStartSun(f);
      try {
        const scene = {};
        const bad = { get extensions() { throw new Error('the light cannot be read'); }, nodes: [], warnings: [] };
        f.emit('load', { scene, model: bad });
        f.emit('swap', { scene, reload: false });
        ctx.eq(f.writes, 0, 'an unreadable light writes nothing');
        ctx.eq(bitsOf(f.look.sunDirection), bitsOf(DEFAULT_SUN), 'the sun is the default');
      } finally { unwire(); }
      // lights that are not well formed in a real file: skipped one by one, a good one in the same file is the sun
      const env = await makeFrame(ctx, { width: 64, height: 48 });
      const wired = wireStartSun(env.frame);
      try {
        const q = qaxis([1, 0, 0], -55);
        const junk = [{ raw: null }, { raw: 7 }, { raw: 'sun' }, { raw: { type: 'directional', intensity: 'bright' } }, { raw: { type: 'directional', intensity: 4000 }, lightIndex: 99 }];
        await openBytes(env.frame, lightFile(junk));
        ctx.eq(bitsOf(env.frame.look.sunDirection), bitsOf(DEFAULT_SUN), 'a file of lights that are not well formed opens and keeps the default sun');
        await openBytes(env.frame, lightFile([...junk, { intensity: 50000, rotation: q }]));
        ctx.assert(nearAll(env.frame.look.sunDirection, qrot(q, [0, 0, 1]), 1e-6) && env.frame.look.sunLux === 50000, `the good light of the same file is the sun: ${fmt(env.frame.look.sunDirection)} at ${env.frame.look.sunLux} lux`);
      } finally { wired(); env.done(); }
    },
  },
  {
    name: 'gltf: a file that requires KHR_lights_punctual opens (a light adds no geometry); a file that requires another extension is still refused',
    break: 'gltf-lights-extension-unknown',
    rule: async (ctx) => {
      const make = (...required) => {
        const w = new GlbWriter();
        w.scene([w.node({ mesh: addMesh(w, plate(), { material: solid(w, [0.5, 0.5, 0.5]) }) })]);
        w.extensionsUsed(LIGHTS, ...required);
        w.extensionsRequired(...required);
        return w.build();
      };
      const { model } = await loadGlb(make(LIGHTS), { readBin: true });
      ctx.eq(model.extensionsRequired.join(), LIGHTS, 'the file\'s required extensions are kept as they are');
      const e = await ctx.throws(() => loadGlb(make(LIGHTS, 'KHR_draco_mesh_compression'), { readBin: true }), 'another required extension must be refused');
      ctx.assert(/KHR_draco_mesh_compression/.test(e.message) && !/KHR_lights_punctual/.test(e.message), `the refusal names only the extension that is not understood: ${e.message}`);
    },
  },
];
