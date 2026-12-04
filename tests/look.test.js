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

// The picture the viewer makes, checked against numbers worked out in this file from the
// specification of the look (architecture note section 6) and from plain pinhole geometry. Nothing
// here uses the viewer's projection, packing or shading code, so a wrong aspect ratio, field of
// view, exposure, sun or sky term, or sRGB encoding cannot hide behind a reference that shares it.

import { makeFrame, openBytes, readPixels, pixel } from './lib/engine.js';
import { GlbWriter } from './lib/glbwriter.js';
import { addMesh } from './lib/synth.js';
import { DEFAULT_LOOK } from '../src/core/camera.js';
import { LIGHTING_PRESETS, packLook } from '../src/core/look.js';
import { mountLookPanel } from '../src/ui/lookpanel.js';
import { createHooks, createPanelContext } from '../src/ui/panelcontext.js';

const deg = Math.PI / 180;

const solid = (w, rgb) => w.material({ pbrMetallicRoughness: { baseColorFactor: [...rgb, 1], metallicFactor: 0 }, doubleSided: true });

/** A square of side 1 in the XY plane facing +z, centred on the origin. */
const card = () => ({
  positions: new Float32Array([-0.5, -0.5, 0, 0.5, -0.5, 0, 0.5, 0.5, 0, -0.5, 0.5, 0]),
  indices: new Uint16Array([0, 1, 2, 0, 2, 3]),
  min: [-0.5, -0.5, 0], max: [0.5, 0.5, 0],
});

/** Where the middle of the pixels that `test` accepts is, in pixel units from the top left (pixel i covers i to i + 1). */
function centroid(pic, width, height, test) {
  let n = 0;
  let sx = 0;
  let sy = 0;
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const [r, g, b] = pixel(pic, width, x, y);
      if (test(r, g, b)) { n++; sx += x + 0.5; sy += y + 0.5; }
    }
  }
  return n === 0 ? null : { x: sx / n, y: sy / n, n };
}

/** The 8-bit sRGB value of a linear colour component (clamped, no tone mapping), as a number from 0 to 255. */
function srgb8(c) {
  const v = Math.max(0, Math.min(1, c));
  return 255 * (v <= 0.0031308 ? 12.92 * v : 1.055 * v ** (1 / 2.4) - 0.055);
}

/** The pixel of a plate facing up under the sun and sky of `look`, worked out from section 6 of the architecture note. */
function plateColour(base, look) {
  const len = Math.hypot(...look.sunDirection);
  const sunY = look.sunDirection[1] / len; // n = (0, 1, 0) turned to the viewer, so n . s = s_y
  const exposure = 1 / (1.2 * 2 ** look.ev100);
  const sun = look.sunLux * Math.max(sunY, 0);
  return base.map((b, i) => srgb8((b / Math.PI) * (sun + look.skyLux * look.skyColour[i] * (0.5 + 0.5 * 1)) * exposure));
}

/** The pixel of the background: the sky colour through the same exposure. */
function skyColourPixel(look) {
  const exposure = 1 / (1.2 * 2 ** look.ev100);
  return look.skyColour.map((c) => srgb8((c * look.skyLux / Math.PI) * exposure));
}

// ----------------------------------------------------------------------------------------------- helpers of the lighting preset tests

/** The linear value (0 to 1) of an 8-bit sRGB level. */
const linear8 = (c8) => { const c = c8 / 255; return c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4; };
/** The luminance of an 8-bit sRGB pixel (Rec. 709 weights on the linear values). */
const luminance8 = ([r, g, b]) => 0.2126 * linear8(r) + 0.7152 * linear8(g) + 0.0722 * linear8(b);

/**
 * A scene of two white cards (albedo 1) 4 m on a side: one lying flat and facing up, one facing the default sun, and a way to draw
 * each from its lit side. Returns the frame environment and `draw(card)`, the centre pixel of the picture of 'up' or 'toSun'.
 */
async function whiteCards(ctx) {
  const W = 64;
  const H = 48;
  const w = new GlbWriter();
  const up = addMesh(w, {
    positions: new Float32Array([-2, 0, -2, -2, 0, 2, 2, 0, 2, 2, 0, -2]), indices: new Uint16Array([0, 1, 2, 0, 2, 3]), min: [-2, 0, -2], max: [2, 0, 2],
  }, { material: solid(w, [1, 1, 1]) });
  // the card that faces the sun: spanned by two unit vectors square to the sun's direction
  const len = Math.hypot(...DEFAULT_LOOK.sunDirection);
  const n = DEFAULT_LOOK.sunDirection.map((c) => c / len);
  const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
  const norm = (a) => { const l = Math.hypot(...a); return a.map((c) => c / l); };
  const u = norm(cross(n, [0, 1, 0]));
  const v = cross(n, u);
  const corner = (a, b) => [0, 1, 2].map((i) => 2 * a * u[i] + 2 * b * v[i]);
  const toSun = addMesh(w, {
    positions: new Float32Array([...corner(-1, -1), ...corner(1, -1), ...corner(1, 1), ...corner(-1, 1)]), indices: new Uint16Array([0, 1, 2, 0, 2, 3]), min: [-2, -2, -2], max: [2, 2, 2],
  }, { material: solid(w, [1, 1, 1]) });
  w.scene([w.node({ mesh: up }), w.node({ mesh: toSun, translation: [20, 0, 0] })]);
  const env = await makeFrame(ctx, { width: W, height: H });
  await openBytes(env.frame, w.build());
  const views = {
    up: { target: [0, 0, 0], distance: 12, azimuth: 0.3, elevation: 1.2 },
    toSun: { target: [20, 0, 0], distance: 12, azimuth: Math.atan2(n[0], n[2]), elevation: Math.asin(n[1]) }, // the eye is on the sun's side
  };
  const draw = async (card) => {
    env.frame.camera.setView(views[card]);
    env.frame.renderFrame();
    const pic = await readPixels(env.device, env.target.texture, W, H);
    return pixel(pic, W, W / 2, H / 2);
  };
  return { env, draw };
}

/** A frame with a look and nothing else (the panel needs no more). */
function lookFrame() {
  const listeners = [];
  const f = {
    look: { ...DEFAULT_LOOK },
    toggles: {},
    viewMode: 'flat',
    on(ev, fn) { const e = { ev, fn }; listeners.push(e); return () => { listeners.splice(listeners.indexOf(e), 1); }; },
    setLook(patch) { f.look = { ...f.look, ...patch }; for (const e of [...listeners]) if (e.ev === 'look') e.fn({ look: f.look }); return f.look; },
    setToggles() { return f.toggles; },
    invalidate() {},
  };
  return f;
}

/** The Look panel mounted on a frame: `click(id)` presses a lighting preset, `slider(name, value)` moves a slider, `pressed()` lists the pressed presets. */
function mountPresets(frame) {
  const host = document.createElement('div');
  document.body.append(host);
  const hooks = createHooks(frame);
  const panel = mountLookPanel(host, createPanelContext({ frame, keys: null, input: null, modeBar: null, panels: {}, hooks }));
  return {
    click: (id) => host.querySelector(`button[data-preset="${id}"]`).click(),
    pressed: () => [...host.querySelectorAll('button[data-preset]')].filter((b) => b.getAttribute('aria-pressed') === 'true').map((b) => b.dataset.preset),
    slider: (name, value) => { const input = host.querySelector(`input[data-look="${name}"]`); input.value = String(value); input.dispatchEvent(new Event('input', { bubbles: true })); },
    dispose() { panel.dispose(); hooks.dispose(); host.remove(); },
  };
}

export const tests = [
  {
    name: 'look: a point at a known world position lands on the pixel pinhole geometry gives (aspect ratio and field of view)',
    break: 'projection-aspect-swapped',
    rule: async (ctx) => {
      const W = 256;
      const H = 144;
      const w = new GlbWriter();
      const mesh = addMesh(w, card(), { material: solid(w, [0.9, 0.1, 0.1]) });
      const meshGreen = addMesh(w, card(), { material: solid(w, [0.1, 0.8, 0.1]) });
      const red = [3, 2, 0];
      const green = [-4, -1.5, 2];
      w.scene([w.node({ mesh, translation: red }), w.node({ mesh: meshGreen, translation: green })]);
      const env = await makeFrame(ctx, { width: W, height: H });
      try {
        await openBytes(env.frame, w.build());
        // eye at (0, 0, 10) looking along -z: x is to the right, y is up, the distance of a point is 10 - z
        const fovY = 50 * deg;
        env.frame.camera.setView({ target: [0, 0, 0], distance: 10, azimuth: 0, elevation: 0, fovY });
        env.frame.renderFrame();
        const pic = await readPixels(env.device, env.target.texture, W, H);
        const where = (p) => {
          const d = 10 - p[2];
          const tanY = Math.tan(fovY / 2);
          const tanX = tanY * (W / H);
          return { x: (p[0] / (d * tanX) + 1) / 2 * W, y: (1 - p[1] / (d * tanY)) / 2 * H };
        };
        const found = {
          red: centroid(pic, W, H, (r, g, b) => r - g > 20 && r - b > 20),
          green: centroid(pic, W, H, (r, g, b) => g - r > 20 && g - b > 20),
        };
        for (const [name, p] of [['red', red], ['green', green]]) {
          const at = where(p);
          ctx.assert(found[name] !== null, `the ${name} card is not in the picture`);
          ctx.assert(found[name].n > 30, `the ${name} card covers only ${found[name].n} pixels`);
          ctx.assert(Math.abs(found[name].x - at.x) <= 1 && Math.abs(found[name].y - at.y) <= 1,
            `the ${name} card is centred at (${found[name].x.toFixed(1)}, ${found[name].y.toFixed(1)}), expected (${at.x.toFixed(1)}, ${at.y.toFixed(1)})`);
        }
      } finally { env.done(); }
    },
  },
  {
    name: 'look: a plate facing the sun and sky has the pixel value that sun + sky, exposure and sRGB give (own look and the default look)',
    break: 'look-exposure-wrong',
    rule: async (ctx) => {
      const W = 128;
      const H = 96;
      const base = [0.5, 0.25, 0.1];
      const w = new GlbWriter();
      const mesh = addMesh(w, {
        positions: new Float32Array([-3, 0, -3, -3, 0, 3, 3, 0, 3, 3, 0, -3]), indices: new Uint16Array([0, 1, 2, 0, 2, 3]), min: [-3, 0, -3], max: [3, 0, 3],
      }, { material: solid(w, base) });
      w.scene([w.node({ mesh })]);
      const env = await makeFrame(ctx, { width: W, height: H });
      try {
        await openBytes(env.frame, w.build());
        env.frame.camera.setView({ target: [0, 0, 0], distance: 20, azimuth: 20 * deg, elevation: 60 * deg });
        const looks = {
          'own look': { sunDirection: [0.3, 0.8, 0.5], sunLux: 80000, skyColour: [0.5, 0.7, 1.0], skyLux: 20000, ev100: 14.5 },
          // the defaults of the look contract, written out: they are part of what the viewer promises
          'default look': { sunDirection: [-0.45, 0.75, -0.48], sunLux: 100000, skyColour: [0.72, 0.84, 1.0], skyLux: 15000, ev100: 15 },
        };
        // our own look first: the viewer takes a unit sun direction
        const own = looks['own look'];
        const len = Math.hypot(...own.sunDirection);
        env.frame.look = { ...own, sunDirection: own.sunDirection.map((c) => c / len) };
        env.frame.renderFrame();
        let pic = await readPixels(env.device, env.target.texture, W, H);
        const check = (label, look) => {
          const want = plateColour(base, look);
          const got = pixel(pic, W, W / 2, H / 2);
          want.forEach((v, i) => ctx.assert(Math.abs(got[i] - v) <= 2, `${label}: plate channel ${i} is ${got[i]}, expected ${v.toFixed(1)}`));
          const sky = skyColourPixel(look);
          const bg = pixel(pic, W, 0, 0);
          sky.forEach((v, i) => ctx.assert(Math.abs(bg[i] - v) <= 2, `${label}: background channel ${i} is ${bg[i]}, expected ${v.toFixed(1)}`));
        };
        check('own look', own);
        // the default look: the frame as it was made, untouched
        const fresh = await makeFrame(ctx, { width: W, height: H });
        try {
          await openBytes(fresh.frame, w.build());
          fresh.frame.camera.setView({ target: [0, 0, 0], distance: 20, azimuth: 20 * deg, elevation: 60 * deg });
          fresh.frame.renderFrame();
          pic = await readPixels(fresh.device, fresh.target.texture, W, H);
          check('default look', looks['default look']);
        } finally { fresh.done(); }
      } finally { env.done(); }
    },
  },
  {
    name: 'look: one stop more EV100 on the slider of the Look panel halves the linear value of a plate, and the stops are the ones of the contract',
    break: 'look-exposure-wrong',
    rule: async (ctx) => {
      const W = 128;
      const H = 96;
      const base = [0.5, 0.25, 0.1];
      const w = new GlbWriter();
      const mesh = addMesh(w, {
        positions: new Float32Array([-3, 0, -3, -3, 0, 3, 3, 0, 3, 3, 0, -3]), indices: new Uint16Array([0, 1, 2, 0, 2, 3]), min: [-3, 0, -3], max: [3, 0, 3],
      }, { material: solid(w, base) });
      w.scene([w.node({ mesh })]);
      const env = await makeFrame(ctx, { width: W, height: H });
      const host = document.createElement('div');
      document.body.append(host);
      const hooks = createHooks(env.frame);
      const panel = mountLookPanel(host, createPanelContext({ frame: env.frame, keys: null, input: null, modeBar: null, panels: {}, hooks }));
      try {
        await openBytes(env.frame, w.build());
        env.frame.camera.setView({ target: [0, 0, 0], distance: 20, azimuth: 20 * deg, elevation: 60 * deg });
        const slider = host.querySelector('input[data-look="ev100"]');
        const linear = (c8) => { const c = c8 / 255; return c <= 0.04045 ? c / 12.92 : ((c + 0.055) / 1.055) ** 2.4; };
        const plate = async (ev) => {
          slider.value = String(Math.round(ev * 3)); // third stops
          slider.dispatchEvent(new Event('input', { bubbles: true }));
          ctx.eq(env.frame.look.ev100, ev, `the slider wrote EV ${ev}`);
          env.frame.renderFrame();
          const pic = await readPixels(env.device, env.target.texture, W, H);
          return { got: pixel(pic, W, W / 2, H / 2), want: plateColour(base, { ...DEFAULT_LOOK, ev100: ev }) };
        };
        const at = {};
        for (const ev of [14, 15, 16]) {
          at[ev] = await plate(ev);
          at[ev].want.forEach((v, i) => ctx.assert(Math.abs(at[ev].got[i] - v) <= 2, `EV ${ev}: channel ${i} is ${at[ev].got[i]}, expected ${v.toFixed(1)}`));
        }
        for (const [more, less] of [[14, 15], [15, 16]]) {
          for (const i of [0, 1, 2]) {
            const ratio = linear(at[less].got[i]) / linear(at[more].got[i]);
            ctx.assert(Math.abs(ratio - 0.5) < 0.03, `EV ${less} against EV ${more}: channel ${i} has ${ratio.toFixed(3)} of the linear value, expected 0.5`);
          }
        }
        // a third of a stop is 2^(1/3) less: the slider moves in thirds
        slider.value = String(46);
        slider.dispatchEvent(new Event('input', { bubbles: true }));
        ctx.assert(Math.abs(env.frame.look.ev100 - 46 / 3) < 1e-12, `one third stop up from EV 15 is ${env.frame.look.ev100}`);
      } finally { panel.dispose(); hooks.dispose(); host.remove(); env.done(); }
    },
  },
  {
    name: 'look: under every lighting preset a white card never clips and is within one stop of its brightness under Sun, whichever way it faces',
    break: 'preset-changes-only-ev',
    rule: async (ctx) => {
      const { env, draw } = await whiteCards(ctx);
      const ui = mountPresets(env.frame);
      try {
        ctx.eq(LIGHTING_PRESETS.map((p) => p.id).join(), 'sun,overcast,indoor,night', 'the presets are Sun, Overcast, Indoor and Night');
        ui.click('sun');
        const sun = luminance8(await draw('up'));
        ctx.assert(sun > 0.4 && sun < 1, `a white card facing up under Sun has luminance ${sun.toFixed(3)}`);
        for (const p of LIGHTING_PRESETS) {
          ui.click(p.id);
          for (const card of ['up', 'toSun']) {
            const rgb = await draw(card);
            ctx.assert(Math.max(...rgb) < 255, `${p.label}: the card facing ${card === 'up' ? 'up' : 'the sun'} clips (${rgb.join(', ')})`);
            if (card === 'up') {
              const stops = Math.log2(luminance8(rgb) / sun);
              ctx.assert(Math.abs(stops) <= 1, `${p.label}: the card facing up is ${stops.toFixed(2)} stops from its brightness under Sun (pixel ${rgb.join(', ')}); the bound is 1`);
            }
          }
        }
      } finally { ui.dispose(); env.done(); }
    },
  },
  {
    name: 'look: the Sun preset is today\'s defaults bit for bit (the values, the packed Look uniform, and the picture of the cards after another preset)',
    break: 'preset-sun-not-default',
    rule: async (ctx) => {
      const { env, draw } = await whiteCards(ctx);
      const ui = mountPresets(env.frame);
      try {
        const today = [await draw('up'), await draw('toSun')];
        ui.click('night');
        ctx.eq(env.frame.look.skyLux, 3, 'Night is on');
        ui.click('sun');
        const look = env.frame.look;
        for (const key of ['sunLux', 'skyLux', 'ev100']) ctx.assert(Object.is(look[key], DEFAULT_LOOK[key]), `after Sun, ${key} is ${look[key]}, today's is ${DEFAULT_LOOK[key]}`);
        ctx.assert(look.skyColour.every((c, i) => Object.is(c, DEFAULT_LOOK.skyColour[i])), `after Sun, the sky colour is ${look.skyColour}`);
        ctx.assert(look.sunDirection.every((c, i) => Object.is(c, DEFAULT_LOOK.sunDirection[i])), 'the sun direction was never touched');
        const a = new Uint8Array(packLook(look));
        const b = new Uint8Array(packLook(DEFAULT_LOOK));
        ctx.assert(a.every((v, i) => v === b[i]), 'the packed Look uniform after Sun is the default one, every byte');
        const after = [await draw('up'), await draw('toSun')];
        ctx.eq(after.join('|'), today.join('|'), 'the cards are the same bytes after Night and back to Sun as they were at the start');
        // the numbers of the design, written out
        const sun = LIGHTING_PRESETS.find((p) => p.id === 'sun');
        ctx.eq([sun.sunLux, sun.skyLux, sun.ev100, ...sun.skyColour].join(), '100000,15000,15,0.72,0.84,1', 'the Sun preset: 100,000 lx, 15,000 lx, EV 15, the default sky colour');
      } finally { ui.dispose(); env.done(); }
    },
  },
  {
    name: 'look: the exposure slider changes the EV100 and nothing else, and no preset moves the sun\'s direction',
    break: 'ev-slider-writes-lighting',
    rule: async (ctx) => {
      const f = lookFrame();
      f.setLook({ sunDirection: [0.6, 0.64, -0.48] }); // a start sun's direction
      const ui = mountPresets(f);
      try {
        for (const p of LIGHTING_PRESETS) {
          ui.click(p.id);
          ctx.eq(f.look.sunDirection.join(), '0.6,0.64,-0.48', `${p.label} keeps the sun's direction`);
          const before = { ...f.look };
          ui.slider('ev100', 30); // EV 10
          ctx.eq(f.look.ev100, 10, `${p.label}: the slider wrote EV 10`);
          for (const key of Object.keys(before)) {
            if (key !== 'ev100') ctx.eq(String(f.look[key]), String(before[key]), `${p.label}: moving the exposure slider changed ${key}`);
          }
        }
      } finally { ui.dispose(); }
    },
  },
  {
    name: 'look: a lighting preset button shows pressed only while all of the preset\'s values are in the look',
    break: 'preset-pressed-by-ev',
    rule: async (ctx) => {
      const f = lookFrame();
      const ui = mountPresets(f);
      try {
        ctx.eq(ui.pressed().join(), 'sun', 'the defaults are the Sun preset');
        for (const p of LIGHTING_PRESETS) {
          ui.click(p.id);
          ctx.eq(ui.pressed().join(), p.id, `after ${p.label} that preset alone is pressed`);
          ui.slider('ev100', Math.round(p.ev100 * 3) + 1); // a third of a stop away
          ctx.eq(ui.pressed().join(), '', `${p.label}: one third of a stop off, nothing is pressed`);
          ui.click(p.id);
          ui.slider('skyLux', p.skyLux === 25000 ? 30000 : 25000);
          ctx.eq(ui.pressed().join(), '', `${p.label}: the sky slider moved, nothing is pressed`);
          ui.click(p.id);
          f.setLook({ sunLux: p.sunLux + 1000 }); // another part of the program writes the sun
          ctx.eq(ui.pressed().join(), '', `${p.label}: the sun's lux changed, nothing is pressed`);
          ui.click(p.id);
          f.setLook({ skyColour: [0.3, 0.3, 0.3] });
          ctx.eq(ui.pressed().join(), '', `${p.label}: the sky colour changed, nothing is pressed`);
          ui.click(p.id);
          ctx.eq(ui.pressed().join(), p.id, `${p.label}: pressed again when the preset is written again`);
        }
        ui.click('overcast');
        f.setLook({ ev100: 15 });
        ctx.eq(ui.pressed().join(), '', 'the exposure of Sun on the lighting of Overcast is no preset');
      } finally { ui.dispose(); }
    },
  },
];
