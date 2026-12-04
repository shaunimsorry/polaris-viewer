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

// Wire mode (job J1c, src/render/wire/, wireEdge() in src/core/wgsl/edges.wgsl). Pictures are drawn by the whole frame at a few
// hundred pixels and measured on the pixels: where the lines are, how wide they are, what the fill is, which work items are drawn.
// Hidden-line wire ('wire') fills with the background colour, so a pixel's "ink" is how far it is from the background towards the
// ink colour; wire over flat ('wireflat') is held against Flat's own picture of the same view.

import { makeFrame, openBytes, readPixels, showMode } from './lib/engine.js';
import { GlbWriter } from './lib/glbwriter.js';
import { addMesh, boxData, gridData } from './lib/synth.js';
import { createWireRenderer, createWireFlatRenderer, WIRE_WGSL } from '../src/render/wire/index.js';

const SIZE = 256;
const RENDERERS = { wire: createWireRenderer, wireflat: createWireFlatRenderer };
/** The width of a line in pixels (WIRE_WIDTH_PX), and what a shared edge that runs at 45 degrees measures along a row. */
const LINE_PX = 1.5;
const ROW_WIDTH_PX = LINE_PX * Math.SQRT2;

const material = (w, rgb, extra = {}) => w.material({ pbrMetallicRoughness: { baseColorFactor: [...rgb, 1], metallicFactor: 0 }, ...extra });
const makeEnv = (ctx, opts = {}) => makeFrame(ctx, { width: SIZE, height: SIZE, renderers: RENDERERS, wgsl: [WIRE_WGSL], ...opts });
const drawFrames = (frame, n = 3) => { for (let i = 0; i < n; i++) frame.renderFrame(); };
/** Show `mode` and draw its final picture; the pixels. */
async function picture(ctx, env, mode) {
  ctx.assert(await showMode(env.frame, mode), `the mode "${mode}" is the one shown`);
  drawFrames(env.frame);
  return readPixels(env.device, env.target.texture, SIZE, SIZE);
}
const green = (pic, x, y) => pic[(y * SIZE + x) * 4 + 1];

/** A square card of side 2 in the plane z = 0 facing +z; the diagonal runs from the lower left to the upper right corner. */
function cardFile() {
  const w = new GlbWriter();
  const mesh = addMesh(w, {
    positions: new Float32Array([-1, -1, 0, 1, -1, 0, 1, 1, 0, -1, 1, 0]),
    indices: new Uint16Array([0, 1, 2, 0, 2, 3]),
    min: [-1, -1, 0], max: [1, 1, 0],
  }, { material: material(w, [0.85, 0.6, 0.3]) });
  w.scene([w.node({ name: 'card', mesh })]);
  return w.build();
}

/** Look at the card head-on from `distance` so that its half side is `half` pixels. */
function lookAtCard(frame, half) {
  const k = Math.tan(frame.camera.fovY / 2);
  const distance = (1 / (half / (SIZE / 2))) / k; // half-height of the view at that distance is distance * k; 1 m is `half` pixels
  frame.camera.setView({ target: [0, 0, 0], distance, azimuth: 0, elevation: 0 });
  // the screen position (continuous pixels, y down) of a point of the card plane
  return (x, y) => [SIZE / 2 + (x * half), SIZE / 2 - (y * half)];
}

/** The maximal runs of pixels along a line whose ink is above `level`: `[{ from, to, centre }]` (centre weighted by ink). */
function runs(amounts, level = 0.12) {
  const out = [];
  let run = null;
  for (let i = 0; i < amounts.length; i++) {
    if (amounts[i] > level) {
      run ||= { from: i, to: i, sum: 0, moment: 0 };
      run.to = i;
      run.sum += amounts[i];
      run.moment += amounts[i] * (i + 0.5);
    } else if (run) { out.push(run); run = null; }
  }
  if (run) out.push(run);
  return out.map((r) => ({ from: r.from, to: r.to, sum: r.sum, centre: r.moment / r.sum }));
}

/**
 * The ink the rule of `wireInk` (edges.wgsl) gives over a fill of output-encoded bytes `[r, g, b]`, as a byte level: dark (0.04) over a light fill,
 * light (0.95) over a dark one (luma of the encoded fill at or below 0.4). Written here from that sentence, not taken from the shader.
 */
const inkLevel = ([r, g, b]) => (0.2126 * r + 0.7152 * g + 0.0722 * b <= 0.4 * 255 ? 0.95 : 0.04) * 255;

/**
 * How far a pixel is from the colour it would have without edges, towards the ink, 0 to 1. `ref` is that colour: `[r, g, b]` (bytes) for one
 * colour everywhere (the background, for hidden-line wire) or a picture (Flat's, for wire over flat). The ink is the one the renderer
 * picks for that colour. Measured on the green channel; the shader and the MSAA resolve both blend the encoded values linearly.
 */
const inkAt = (pic, ref, x, y) => {
  const o = (y * SIZE + x) * 4;
  const base = ArrayBuffer.isView(ref) ? [ref[o], ref[o + 1], ref[o + 2]] : ref;
  const ink = inkLevel(base);
  if (Math.abs(base[1] - ink) < 20) return 0; // no contrast to measure
  return Math.max(0, Math.min(1, (base[1] - pic[o + 1]) / (base[1] - ink)));
};
const rowInk = (pic, ref, y) => Array.from({ length: SIZE }, (_, x) => inkAt(pic, ref, x, y));
const columnInk = (pic, ref, x) => Array.from({ length: SIZE }, (_, y) => inkAt(pic, ref, x, y));

/** A ground, a box, the same box mirrored, and a double-sided card seen from behind: work items in all three raster buckets. */
function bucketScene({ ground: withGround = true } = {}) {
  const w = new GlbWriter();
  const ground = addMesh(w, gridData(4, 24), { material: material(w, [0.5, 0.6, 0.5]) });
  const box = addMesh(w, boxData(), { material: material(w, [0.9, 0.3, 0.2]) });
  const card = addMesh(w, {
    positions: new Float32Array([-1, -1, 0, 1, -1, 0, 1, 1, 0, -1, 1, 0]),
    indices: new Uint16Array([0, 1, 2, 0, 2, 3]),
    min: [-1, -1, 0], max: [1, 1, 0],
  }, { material: material(w, [0.3, 0.4, 0.9], { doubleSided: true }) });
  w.scene([
    ...(withGround ? [w.node({ name: 'ground', mesh: ground })] : []),
    w.node({ name: 'plain', mesh: box, translation: [-3, 0.5, 0] }),
    w.node({ name: 'mirrored', mesh: box, translation: [3, 0.5, 0], scale: [-1, 1, 1] }),
    w.node({ name: 'two sided', mesh: card, translation: [0, 1.2, -3], rotation: [0, 1, 0, 0] }),
  ]);
  return w.build();
}
const BUCKET_VIEW = { target: [0, 1, 0], distance: 11, azimuth: 0.3, elevation: 0.4 };

/** The work items in the lists the cull wrote this frame, both phases and every bucket, sorted. */
const drawnSet = (rb) => JSON.stringify(rb.lists.flatMap((l) => Array.from(l)).sort((a, b) => a - b));
/** The pixels that are not the background colour (the pixel at 0, 0), as a Uint8Array mask. */
function coverageMask(pic) {
  const mask = new Uint8Array(SIZE * SIZE);
  for (let i = 0; i < SIZE * SIZE; i++) mask[i] = pic[i * 4] !== pic[0] || pic[i * 4 + 1] !== pic[1] || pic[i * 4 + 2] !== pic[2] ? 1 : 0;
  return mask;
}
/** `mask` grown by `r` pixels in every direction. */
function dilate(mask, r) {
  const out = new Uint8Array(mask.length);
  for (let y = 0; y < SIZE; y++) {
    for (let x = 0; x < SIZE; x++) {
      if (!mask[y * SIZE + x]) continue;
      for (let dy = -r; dy <= r; dy++) for (let dx = -r; dx <= r; dx++) {
        const xx = x + dx;
        const yy = y + dy;
        if (xx >= 0 && yy >= 0 && xx < SIZE && yy < SIZE) out[yy * SIZE + xx] = 1;
      }
    }
  }
  return out;
}
const count = (mask) => mask.reduce((a, b) => a + b, 0);

export const tests = [
  {
    name: 'wire: a quad shows its four sides and its diagonal and nothing inside, in both variants; the wire overlay toggle changes nothing',
    break: 'wire-bary-corner-swapped',
    rule: async (ctx) => {
      const env = await makeEnv(ctx);
      try {
        await openBytes(env.frame, cardFile());
        const half = 80;
        const at = lookAtCard(env.frame, half);
        const flat = await picture(ctx, env, 'flat');
        const bg = [flat[0], flat[1], flat[2]];
        const wire = await picture(ctx, env, 'wire');
        const wireFlat = await picture(ctx, env, 'wireflat');
        ctx.eq([wire[0], wire[1], wire[2]].join(), bg.join(), 'the background of hidden-line wire is the background of Flat');
        for (const [name, pic, ref] of [['wire', wire, bg], ['wireflat', wireFlat, flat]]) {
          // along four rows and four columns across the card: three lines each, at the side, the diagonal and the other side
          const [lx, ty] = at(-1, 1);
          const [rx, by] = at(1, -1);
          for (const t of [-0.8, -0.5, 0.5, 0.8]) {
            const [dx, dy] = at(t, t); // the diagonal passes through (t, t)
            const rowRuns = runs(rowInk(pic, ref, Math.floor(dy)));
            const colRuns = runs(columnInk(pic, ref, Math.floor(dx)));
            // the sides show only their inner half (0.75 px), so the centre of such a line lies a little inside the edge
            const wantRow = [lx + 0.4, dx, rx - 0.4];
            const wantCol = [ty + 0.4, dy, by - 0.4];
            ctx.eq(rowRuns.length, 3, `${name}: the row at y = ${t} crosses ${rowRuns.length} lines (${rowRuns.map((r) => r.centre.toFixed(1)).join(', ')}), not 3 (left side, diagonal, right side)`);
            rowRuns.forEach((r, i) => ctx.assert(Math.abs(r.centre - wantRow[i]) < 2, `${name}: the row at y = ${t}: line ${i} is at ${r.centre.toFixed(1)}, expected ${wantRow[i].toFixed(1)}`));
            ctx.eq(colRuns.length, 3, `${name}: the column at x = ${t} crosses ${colRuns.length} lines (${colRuns.map((r) => r.centre.toFixed(1)).join(', ')}), not 3 (top side, diagonal, bottom side)`);
            colRuns.forEach((r, i) => ctx.assert(Math.abs(r.centre - wantCol[i]) < 2, `${name}: the column at x = ${t}: line ${i} is at ${r.centre.toFixed(1)}, expected ${wantCol[i].toFixed(1)}`));
          }
          // the middle of each triangle is the fill: the background for hidden-line, Flat's colour over flat
          for (const [x, y] of [[0.5, -0.5], [-0.5, 0.5], [0.8, -0.2], [-0.2, 0.8]]) {
            const [px, py] = at(x, y).map(Math.floor);
            const want = name === 'wire' ? bg[1] : green(flat, px, py);
            ctx.eq(green(pic, px, py), want, `${name}: the fill at (${x}, ${y}) of the card`);
          }
        }
        // Wire is already wire: the overlay toggle changes nothing, in either variant
        for (const mode of ['wire', 'wireflat']) {
          const before = mode === 'wire' ? wire : wireFlat;
          env.frame.setToggles({ wire: true });
          const on = await picture(ctx, env, mode);
          env.frame.setToggles({ wire: false });
          ctx.eq(on.every((v, i) => v === before[i]), true, `${mode}: the picture with the wire overlay toggle on is the one with it off`);
        }
      } finally { env.done(); }
    },
  },
  {
    name: 'wire: a line is as wide in pixels at two distances (a shared edge, along a row, about 1.5 px across)',
    break: 'wire-width-not-fwidth',
    rule: async (ctx) => {
      const env = await makeEnv(ctx);
      try {
        await openBytes(env.frame, cardFile());
        const widths = [];
        for (const half of [96, 24]) { // the card is four times as big in one picture as in the other
          const at = lookAtCard(env.frame, half);
          const pic = await picture(ctx, env, 'wire');
          const bg = [pic[0], pic[1], pic[2]];
          const sums = [];
          for (const t of [-0.6, -0.45, -0.3, 0.3, 0.45, 0.6]) { // rows across the diagonal, well away from the sides
            const [dx, dy] = at(t, t);
            const y = Math.floor(dy);
            const lo = Math.max(0, Math.floor(dx) - 7);
            const amounts = rowInk(pic, bg, y).slice(lo, Math.floor(dx) + 8);
            sums.push(amounts.reduce((a, b) => a + b, 0));
          }
          widths.push(sums.reduce((a, b) => a + b, 0) / sums.length);
        }
        const [wide, narrow] = widths; // measured: 2.09 px at both sizes (a little under 2.12: the ramp is sampled at pixel centres)
        ctx.assert(Math.abs(wide - ROW_WIDTH_PX) < 0.25, `the diagonal of the large card is ${wide.toFixed(2)} px wide along a row, expected ${ROW_WIDTH_PX.toFixed(2)} (1.5 px across)`);
        ctx.assert(Math.abs(narrow - ROW_WIDTH_PX) < 0.25, `the diagonal of the small card is ${narrow.toFixed(2)} px wide along a row, expected ${ROW_WIDTH_PX.toFixed(2)}`);
        ctx.assert(Math.abs(wide - narrow) < 0.15, `the line is ${wide.toFixed(2)} px at 4x the size and ${narrow.toFixed(2)} px at 1x: it must not change with the distance`);
      } finally { env.done(); }
    },
  },
  {
    name: 'wire: wire over flat has Flat\'s picture away from the edges, and ink on them',
    break: 'wire-fill-not-flat',
    rule: async (ctx) => {
      const env = await makeEnv(ctx);
      try {
        await openBytes(env.frame, bucketScene());
        env.frame.camera.setView(BUCKET_VIEW);
        const flat = await picture(ctx, env, 'flat');
        const wire = await picture(ctx, env, 'wire');
        const over = await picture(ctx, env, 'wireflat');
        const bg = [wire[0], wire[1], wire[2]];
        // where the hidden-line picture has any ink, grown by two pixels: the edges
        const inked = coverageMask(wire);
        const near = dilate(inked, 2);
        ctx.assert(count(inked) > 400, `the hidden-line picture has edges (${count(inked)} pixels)`);
        let away = 0;
        let differ = 0;
        let first = null;
        for (let i = 0; i < SIZE * SIZE; i++) {
          if (near[i] || (flat[i * 4] === flat[0] && flat[i * 4 + 1] === flat[1] && flat[i * 4 + 2] === flat[2])) continue; // not away from the edges, or background
          away++;
          if (over[i * 4] !== flat[i * 4] || over[i * 4 + 1] !== flat[i * 4 + 1] || over[i * 4 + 2] !== flat[i * 4 + 2]) { differ++; first ||= { x: i % SIZE, y: Math.floor(i / SIZE), got: [...over.subarray(i * 4, i * 4 + 3)], want: [...flat.subarray(i * 4, i * 4 + 3)] }; }
        }
        ctx.assert(away > 3000, `most of the picture is fill away from the edges (${away} pixels)`);
        ctx.eq(differ, 0, `${differ} of ${away} pixels away from the edges differ from Flat's picture${first ? `; first at ${first.x}, ${first.y}: ${first.got} against ${first.want}` : ''}`);
        // on the strongest ink of the hidden-line picture the wire-over-flat picture has ink too, which Flat's does not
        let strong = 0;
        let changed = 0;
        for (let i = 0; i < SIZE * SIZE; i++) {
          if (inkAt(wire, bg, i % SIZE, Math.floor(i / SIZE)) < 0.95) continue;
          strong++;
          if (Math.abs(over[i * 4 + 1] - flat[i * 4 + 1]) > 20) changed++;
        }
        ctx.assert(strong > 200 && changed > 0.9 * strong, `on ${strong} fully inked pixels of hidden-line wire, ${changed} differ from Flat's picture over flat`);
      } finally { env.done(); }
    },
  },
  {
    name: 'wire: the ink contrasts with its fill: lighter than a near-black face, darker than a light one, and the other way round on a dark background (hidden-line)',
    break: 'wire-ink-not-contrast',
    rule: async (ctx) => {
      const w = new GlbWriter();
      const dark = addMesh(w, boxData(), { material: material(w, [0.015, 0.015, 0.015]) });
      const light = addMesh(w, boxData(), { material: material(w, [0.92, 0.9, 0.85]) });
      w.scene([w.node({ name: 'dark', mesh: dark, translation: [-1.4, 0, 0], scale: [2, 2, 2] }), w.node({ name: 'light', mesh: light, translation: [1.4, 0, 0], scale: [2, 2, 2] })]);
      const env = await makeEnv(ctx);
      try {
        await openBytes(env.frame, w.build());
        env.frame.camera.setView({ target: [0, 0, 0], distance: 7, azimuth: 0.5, elevation: 0.35 });
        const flat = await picture(ctx, env, 'flat');
        const over = await picture(ctx, env, 'wireflat');
        // the pixels whose fill is near-black (green under 40) and light (over 140) in Flat's picture: what the ink did to them
        const tally = { dark: { lighter: 0, darker: 0, total: 0 }, light: { lighter: 0, darker: 0, total: 0 } };
        for (let i = 0; i < SIZE * SIZE; i++) {
          const f = flat[i * 4 + 1];
          const t = f < 40 ? tally.dark : f > 140 && !(flat[i * 4] === flat[0] && f === flat[1]) ? tally.light : null;
          if (!t) continue;
          t.total++;
          if (over[i * 4 + 1] > f + 8) t.lighter++;
          if (over[i * 4 + 1] < f - 8) t.darker++;
        }
        ctx.assert(tally.dark.total > 1500 && tally.light.total > 1000, `the picture has near-black and light faces (${tally.dark.total} and ${tally.light.total} pixels)`);
        ctx.assert(tally.dark.lighter > 100, `edges on the near-black box are lighter than its fill: ${tally.dark.lighter} of ${tally.dark.total} pixels are`);
        ctx.eq(tally.dark.darker, 0, `${tally.dark.darker} pixels of the near-black box got ink darker than the fill`);
        ctx.assert(tally.light.darker > 100, `edges on the light box are darker than its fill: ${tally.light.darker} of ${tally.light.total} pixels are`);
        ctx.eq(tally.light.lighter, 0, `${tally.light.lighter} pixels of the light box got ink lighter than the fill`);
        // hidden-line: the ink against the background, on the default sky (a dark grey) and on a bright one
        for (const [name, look] of [['dark', {}], ['light', { ev100: 13 }]]) {
          env.frame.setLook(look);
          const wire = await picture(ctx, env, 'wire');
          const bg = [wire[0], wire[1], wire[2]];
          let lo = 255;
          let hi = 0;
          for (let i = 0; i < SIZE * SIZE; i++) { lo = Math.min(lo, wire[i * 4 + 1]); hi = Math.max(hi, wire[i * 4 + 1]); }
          const lightInk = inkLevel(bg) > 128; // the rule: a dark background gets light ink
          ctx.eq(lightInk, name === 'dark', `the ${name} sky (${bg}) is judged ${lightInk ? 'dark' : 'light'}`);
          if (lightInk) ctx.assert(hi > bg[1] + 100, `on the dark sky (${bg[1]}) the edges are lighter: the lightest pixel is ${hi}`);
          else ctx.assert(lo < bg[1] - 100, `on the light sky (${bg[1]}) the edges are darker: the darkest pixel is ${lo}`);
          ctx.assert(lightInk ? lo >= bg[1] - 2 : hi <= bg[1] + 2, `the ink never goes the wrong way from the ${name} sky (${lo} .. ${hi} against ${bg[1]})`);
        }
      } finally { env.done(); }
    },
  },
  {
    name: 'wire: at MSAA 1 a shared edge is 1.5 px wide and a silhouette edge half of it',
    break: 'wire-width-twice',
    rule: async (ctx) => {
      const env = await makeEnv(ctx, { msaa: 1 });
      try {
        await openBytes(env.frame, cardFile());
        const shared = [];
        const silhouette = [];
        for (const half of [80, 63.4, 40.7]) { // the sides fall at different distances from a pixel centre
          const at = lookAtCard(env.frame, half);
          const pic = await picture(ctx, env, 'wire');
          const bg = [pic[0], pic[1], pic[2]];
          for (const t of [-0.5, -0.25, 0.25, 0.5]) {
            const [dx, dy] = at(t, t);
            const y = Math.floor(dy);
            const x = Math.floor(dx);
            const row = rowInk(pic, bg, y);
            // across the diagonal (a shared edge, 45 degrees to the row: the run along the row is root 2 times the width across it)
            shared.push(row.slice(Math.max(0, x - 7), x + 8).reduce((a, b) => a + b, 0) / Math.SQRT2);
            // across the left and the right side of the card (silhouettes, square to the row)
            const [lx] = at(-1, 0);
            const [rx] = at(1, 0);
            silhouette.push(row.slice(Math.floor(lx) - 4, Math.floor(lx) + 5).reduce((a, b) => a + b, 0));
            silhouette.push(row.slice(Math.floor(rx) - 4, Math.floor(rx) + 5).reduce((a, b) => a + b, 0));
          }
        }
        const mean = (v) => v.reduce((a, b) => a + b, 0) / v.length;
        const [wide, edge] = [mean(shared), mean(silhouette)]; // measured: 1.48 px and 0.72 px (the ramp is sampled at pixel centres)
        ctx.assert(Math.abs(wide - LINE_PX) < 0.2, `a shared edge is ${wide.toFixed(2)} px wide at MSAA 1, expected ${LINE_PX}`);
        ctx.assert(Math.abs(edge - LINE_PX / 2) < 0.15, `a silhouette edge is ${edge.toFixed(2)} px wide at MSAA 1, expected ${LINE_PX / 2}`);
        ctx.assert(Math.abs(edge / wide - 0.5) < 0.1, `a silhouette edge is ${(edge / wide).toFixed(2)} times a shared edge, expected 0.5`);
      } finally { env.done(); }
    },
  },
  {
    name: 'wire: Wire draws the work items Flat draws, in every raster bucket, with occlusion on and off',
    break: 'wire-skips-bucket',
    rule: async (ctx) => {
      for (const occlusion of [true, false]) {
        const env = await makeEnv(ctx, { occlusion });
        const where = `occlusion ${occlusion ? 'on' : 'off'}`;
        try {
          // no ground: the three items stand against the background, so a picture shows which of them were drawn
          await openBytes(env.frame, bucketScene({ ground: false }));
          env.frame.camera.setView(BUCKET_VIEW);
          const sets = {};
          const masks = {};
          const pics = {};
          for (const mode of ['flat', 'wire', 'wireflat', 'flat']) {
            pics[mode] = await picture(ctx, env, mode);
            const rb = await env.frame.culler.readBack();
            sets[mode] = drawnSet(rb);
            masks[mode] = coverageMask(pics[mode]);
            ctx.eq(rb.drawn, 3, `${where}, ${mode}: the cull drew ${rb.drawn} work items, the scene has 3`);
          }
          ctx.eq(sets.wire, sets.flat, `${where}: the set of drawn work items in Wire is Flat's`);
          ctx.eq(sets.wireflat, sets.flat, `${where}: the set of drawn work items in wire over flat is Flat's`);
          // and every one of them reached the picture: wire over flat covers the pixels Flat covers, hidden-line none that Flat does not
          let missing = 0;
          let extra = 0;
          for (let i = 0; i < SIZE * SIZE; i++) {
            if (masks.flat[i] !== masks.wireflat[i]) missing++;
            if (masks.wire[i] && !masks.flat[i]) extra++;
          }
          ctx.eq(missing, 0, `${where}: ${missing} pixels are covered in Flat and not in wire over flat, or the other way round (a bucket not drawn?)`);
          ctx.eq(extra, 0, `${where}: ${extra} pixels of Wire are covered where Flat has the background`);
          // the double-sided card (blue: the only covered pixels with more blue than red), the boxes (red) each have edges of their own
          const covered = (pic, test) => { const m = new Uint8Array(SIZE * SIZE); for (let i = 0; i < SIZE * SIZE; i++) if (masks.flat[i] && test(pic[i * 4], pic[i * 4 + 1], pic[i * 4 + 2])) m[i] = 1; return m; };
          for (const [name, test] of [['double-sided card', (r, g, b) => b > r + 15], ['boxes', (r, g, b) => r > b + 10]]) {
            const own = dilate(covered(pics.flat, test), 1);
            let flatPixels = 0;
            let inkPixels = 0;
            for (let i = 0; i < SIZE * SIZE; i++) if (own[i]) { flatPixels++; if (masks.wire[i]) inkPixels++; }
            ctx.assert(flatPixels > 150, `${where}: Flat's picture shows the ${name} (${flatPixels} pixels)`);
            ctx.assert(inkPixels > 40, `${where}: Wire draws edges on the ${name} (${inkPixels} pixels)`);
          }
        } finally { env.done(); }
      }
    },
  },
  {
    name: 'wire: hidden-line wire shows no edge behind a face',
    break: 'wire-no-depth-test',
    rule: async (ctx) => {
      const w = new GlbWriter();
      const wall = addMesh(w, {
        positions: new Float32Array([-3, -3, 0, 3, -3, 0, 3, 3, 0, -3, 3, 0]),
        indices: new Uint16Array([0, 1, 2, 0, 2, 3]),
        min: [-3, -3, 0], max: [3, 3, 0],
      }, { material: material(w, [0.6, 0.6, 0.65]) });
      const box = addMesh(w, boxData(), { material: material(w, [0.9, 0.3, 0.2]) });
      // the box is listed after the wall and lies behind it: a renderer without the depth test would draw its edges last, over the wall
      w.scene([w.node({ name: 'wall', mesh: wall }), w.node({ name: 'box behind', mesh: box, translation: [1.5, -1.5, -2], scale: [1.2, 1.2, 1.2] })]);
      const bytes = w.build();
      for (const mode of ['wire', 'wireflat']) {
        const env = await makeEnv(ctx, { occlusion: false }); // the cull must keep the hidden box, so that the depth test is what hides it
        try {
          await openBytes(env.frame, bytes);
          env.frame.camera.setView({ target: [0, 0, 0], distance: 9, azimuth: 0, elevation: 0 });
          const pic = await picture(ctx, env, mode);
          const rb = await env.frame.culler.readBack();
          ctx.eq(rb.drawn, 2, `${mode}: the cull draws the wall and the box behind it`);
          // the wall's own lines are its sides and the diagonal; the box stands in x 0.7..1.8 m, y -1.8..-0.7 m, well away from them
          const scale = (SIZE / 2) / (9 * Math.tan(env.frame.camera.fovY / 2)); // pixels per metre at the wall
          const px = (m) => Math.round(SIZE / 2 + m * scale);
          const py = (m) => Math.round(SIZE / 2 - m * scale);
          const wallFill = green(pic, px(-1.5), py(1.5));
          let seen = 0;
          let total = 0;
          for (let y = py(-0.6); y <= py(-2.0); y++) {
            for (let x = px(0.6); x <= px(2.0); x++) {
              total++;
              if (green(pic, x, y) !== wallFill) seen++;
            }
          }
          ctx.eq(seen, 0, `${mode}: ${seen} of ${total} pixels where the box stands behind the wall are not the wall's fill`);
        } finally { env.done(); }
      }
    },
  },
  {
    name: 'wire: a field of triangles a third of a pixel across draws mostly the fill, not solid ink (a far road), in both variants',
    break: 'wire-no-fade',
    rule: async (ctx) => {
      const w = new GlbWriter();
      // 300 x 300 cells over 4 m, seen at 25 px per metre from above: a cell is a third of a pixel, so every triangle is far smaller than the 1.5 px line
      const field = addMesh(w, gridData(300, 4), { material: material(w, [0.5, 0.6, 0.5]) });
      w.scene([w.node({ name: 'far road', mesh: field })]);
      const env = await makeEnv(ctx);
      try {
        await openBytes(env.frame, w.build());
        const pixelsPerMetre = 25;
        env.frame.camera.setView({ target: [0, 0, 0], distance: (SIZE / 2 / pixelsPerMetre) / Math.tan(env.frame.camera.fovY / 2), azimuth: 0, elevation: 1.4 });
        const flat = await picture(ctx, env, 'flat');
        const [x0, x1] = [SIZE / 2 - 20, SIZE / 2 + 20]; // the middle of the field: 40 x 40 pixels, well inside its 100 x 98
        const region = [];
        for (let y = x0; y < x1; y++) for (let x = x0; x < x1; x++) region.push([x, y]);
        const bg = [flat[0], flat[1], flat[2]];
        ctx.eq(region.filter(([x, y]) => green(flat, x, y) === bg[1]).length, 0, 'the field covers the whole of the region measured (Flat)');
        // measured: without the fade every pixel of the region is inked (fraction 1.00, mean ink 1.00); with it the mean ink is about 0.1 and none is above 0.5
        for (const [mode, ref] of [['wire', bg], ['wireflat', flat]]) {
          const pic = await picture(ctx, env, mode);
          const inks = region.map(([x, y]) => inkAt(pic, ref, x, y));
          const solid = inks.filter((v) => v > 0.5).length / inks.length;
          const mean = inks.reduce((a, b) => a + b, 0) / inks.length;
          ctx.assert(solid < 0.02, `${mode}: ${(100 * solid).toFixed(1)} % of the pixels of a field of sub-pixel triangles are more than half ink; the bound is 2 % (mean ink ${mean.toFixed(2)})`);
          ctx.assert(mean < 0.2, `${mode}: the mean ink of a field of sub-pixel triangles is ${mean.toFixed(2)}; the bound is 0.2 (it is the fill that shows)`);
        }
      } finally { env.done(); }
    },
  },
];
