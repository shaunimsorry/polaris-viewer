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

// The Debug renderer (src/render/debug): each view colours the surfaces by what they are. The pictures are read back and compared
// with the colours the same functions give on the CPU: the hash of the node's slot, the world normal, the occlusion phase, the
// distance band. A box is a box, so a picture means something.

import { makeFrame, openBytes, readPixels, showMode, coverage } from './lib/engine.js';
import { GlbWriter } from './lib/glbwriter.js';
import { addMesh, boxData, gridData, wedgeData } from './lib/synth.js';
import { createDebugRenderer, DEBUG_WGSL, DEBUG_VIEWS, PHASE_COLOURS, depthBandColour, hashColour } from '../src/render/debug/index.js';

const deg = Math.PI / 180;
const W = 320;
const H = 240;
const mat = (w, rgb) => w.material({ pbrMetallicRoughness: { baseColorFactor: [...rgb, 1], metallicFactor: 0 } });
const rgbOf = (pic, i) => [pic[i * 4], pic[i * 4 + 1], pic[i * 4 + 2]];
const same = (a, b, tol = 0) => a.every((v, i) => Math.abs(v - b[i]) <= tol);

/** A frame with the Debug renderer shown, drawing the view `current.view`; `draw()` renders one picture and returns its pixels. */
async function debugFrame(ctx, bytes, { occlusion = true } = {}) {
  const current = { view: 'objects' };
  const env = await makeFrame(ctx, { width: W, height: H, occlusion, renderers: { debug: () => createDebugRenderer({ view: () => current.view }) }, wgsl: [DEBUG_WGSL] });
  const opened = bytes ? await openBytes(env.frame, bytes) : null;
  ctx.assert(await showMode(env.frame, 'debug'), 'the Debug view is shown');
  return {
    env, current, opened,
    async draw(view = current.view) {
      current.view = view;
      env.frame.renderFrame();
      return readPixels(env.device, env.target.texture, W, H);
    },
  };
}

/** The colours that cover at least `min` pixels: `[{ rgb, count }]`, most pixels first. */
function majorColours(pic, min) {
  const counts = new Map();
  for (let i = 0; i < W * H; i++) {
    const k = (pic[i * 4] << 16) | (pic[i * 4 + 1] << 8) | pic[i * 4 + 2];
    counts.set(k, (counts.get(k) || 0) + 1);
  }
  return [...counts].filter(([, c]) => c >= min).map(([k, count]) => ({ rgb: [k >> 16, (k >> 8) & 255, k & 255], count })).sort((a, b) => b.count - a.count);
}

/**
 * Four boxes in a row. Two share a mesh (instances), the third has a mesh of its own with the same material, the fourth
 * has another mesh and another material; two nodes without a mesh come first, so no node's slot is its work item's number.
 */
function rowFile() {
  const w = new GlbWriter();
  const red = mat(w, [0.9, 0.2, 0.2]);
  const green = mat(w, [0.2, 0.8, 0.3]);
  const x = addMesh(w, boxData(), { material: red });
  const y = addMesh(w, boxData(), { material: red });
  const z = addMesh(w, boxData(), { material: green });
  const empty = [w.node({ name: 'group' }), w.node({ name: 'spacer', translation: [0, 0, 300] })];
  const boxes = [x, x, y, z].map((mesh, i) => w.node({ name: `box ${i}`, mesh, translation: [(i - 1.5) * 3, 0.5, 0] }));
  w.scene([...empty, ...boxes]);
  return { bytes: w.build(), boxes };
}

const rowView = (frame) => frame.camera.setView({ target: [0, 0.5, 0], distance: 11, azimuth: 0, elevation: 15 * deg });

export const tests = [
  {
    name: 'debug: the objects view colours each object with the hash of its node slot, and nothing else is drawn in other colours',
    break: 'debug-object-hash',
    rule: async (ctx) => {
      const { bytes, boxes } = rowFile();
      const d = await debugFrame(ctx, bytes);
      try {
        rowView(d.env.frame);
        const pic = await d.draw('objects');
        const slots = boxes.map((n) => d.env.frame.scene.nodeSlot[n]);
        ctx.assert(slots.every((s) => s >= 2), `the boxes come after the two nodes without a mesh (slots ${slots})`);
        ctx.eq(new Set(slots).size, 4, 'four nodes, four slots');
        const expected = slots.map((s) => hashColour(s));
        ctx.eq(new Set(expected.map(String)).size, 4, 'the four hashes are four colours');
        const found = majorColours(pic, 100);
        const bg = rgbOf(pic, 0);
        for (const [i, colour] of expected.entries()) {
          const hit = found.find((f) => same(f.rgb, colour));
          ctx.assert(hit && hit.count > 200, `box ${i} (slot ${slots[i]}) is drawn in its hash ${colour}; the colours with more than 100 pixels are ${found.map((f) => `${f.rgb} x${f.count}`).join('; ')}`);
        }
        for (const f of found) ctx.assert(same(f.rgb, bg) || expected.some((c) => same(f.rgb, c)), `a colour that is no object's: ${f.rgb} x${f.count}`);
      } finally { d.env.done(); }
    },
  },
  {
    name: 'debug: the clusters view colours by cluster (instances share one), the materials view by material, the objects view by object',
    break: 'debug-view-ignored',
    rule: async (ctx) => {
      const { bytes } = rowFile();
      const d = await debugFrame(ctx, bytes);
      try {
        rowView(d.env.frame);
        const counts = {};
        for (const view of ['clusters', 'materials', 'objects']) {
          const pic = await d.draw(view);
          const bg = rgbOf(pic, 0);
          counts[view] = majorColours(pic, 100).filter((f) => !same(f.rgb, bg));
        }
        ctx.eq(counts.objects.length, 4, 'objects: four boxes, four colours');
        ctx.eq(counts.clusters.length, 3, 'clusters: the two instances of one mesh share a cluster, so three colours');
        ctx.eq(counts.materials.length, 2, 'materials: red and green');
        // the two instances are the two largest areas of the clusters view
        ctx.assert(counts.clusters[0].count > 1.5 * counts.clusters[1].count, `the shared cluster covers about twice the area of another: ${counts.clusters.map((c) => c.count)}`);
        ctx.assert(counts.materials[0].count > 2 * counts.materials[1].count, `red covers three boxes, green one: ${counts.materials.map((c) => c.count)}`);
        ctx.eq(DEBUG_VIEWS.map((v) => v.name).join(), 'clusters,objects,materials,normals,phase,depth', 'the views of the list');
      } finally { d.env.done(); }
    },
  },
  {
    name: 'debug: the normals view colours a face by its world normal, turned to the viewer',
    break: 'debug-normal-not-facing',
    rule: async (ctx) => {
      const w = new GlbWriter();
      w.scene([w.node({ name: 'box', mesh: addMesh(w, boxData(), { material: mat(w, [0.7, 0.7, 0.7]) }) })]);
      const d = await debugFrame(ctx, w.build());
      try {
        const frame = d.env.frame;
        // from the south-west and above: the +y face, one face turned to -x or +x, one to -z or +z
        frame.camera.setView({ target: [0, 0, 0], distance: 4, azimuth: 35 * deg, elevation: 35 * deg });
        const pic = await d.draw('normals');
        const eye = frame.camera.eye;
        const faces = [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]];
        const visible = faces.filter((n) => n[0] * (eye[0] - n[0] * 0.5) + n[1] * (eye[1] - n[1] * 0.5) + n[2] * (eye[2] - n[2] * 0.5) > 0);
        ctx.eq(visible.length, 3, 'three faces face the eye');
        const colours = visible.map((n) => n.map((c) => Math.round(255 * (c * 0.5 + 0.5))));
        const found = majorColours(pic, 150);
        const bg = rgbOf(pic, 0);
        const objects = found.filter((f) => !same(f.rgb, bg));
        ctx.eq(objects.length, 3, `three faces, three colours: ${objects.map((f) => `${f.rgb} x${f.count}`).join('; ')}`);
        for (const [i, c] of colours.entries()) {
          ctx.assert(objects.some((f) => same(f.rgb, c, 2)), `the face with normal ${visible[i]} should be ${c}: ${objects.map((f) => `${f.rgb} x${f.count}`).join('; ')}`);
        }
      } finally { d.env.done(); }
    },
  },
  {
    name: 'debug: the depth view colours by the distance from the eye in bands of 1 m, 10 m and 100 m',
    break: 'debug-depth-bands',
    rule: async (ctx) => {
      // a wall 2 km wide facing +z: the pixel in the middle of the picture is exactly the distance of the wall from the eye
      const w = new GlbWriter();
      const wall = addMesh(w, {
        positions: new Float32Array([-1000, -1000, 0, 1000, -1000, 0, 1000, 1000, 0, -1000, 1000, 0]),
        indices: new Uint16Array([0, 1, 2, 0, 2, 3]), min: [-1000, -1000, 0], max: [1000, 1000, 0],
      }, { material: mat(w, [0.5, 0.5, 0.5]) });
      w.scene([w.node({ name: 'wall', mesh: wall })]);
      const d = await debugFrame(ctx, w.build());
      try {
        // metres: a light and a dark band of each decade
        for (const metres of [2.5, 3.5, 25, 35, 250, 350]) {
          d.env.frame.camera.setView({ target: [0, 0, 0], distance: metres, azimuth: 0, elevation: 0 });
          const pic = await d.draw('depth');
          const got = rgbOf(pic, (H / 2) * W + W / 2);
          const want = depthBandColour(metres);
          ctx.assert(same(got, want, 2), `${metres} m: the colour is ${got}, the band's is ${want}`);
        }
      } finally { d.env.done(); }
    },
  },
  {
    name: 'debug: the phase view is orange for what the second occlusion phase found, blue for what the first drew from last frame, grey with no occlusion',
    break: 'debug-phase-swapped',
    rule: async (ctx) => {
      const w = new GlbWriter();
      w.scene([w.node({ name: 'box', mesh: addMesh(w, boxData(), { material: mat(w, [0.7, 0.7, 0.7]) }) })]);
      const bytes = w.build();
      const d = await debugFrame(ctx, bytes);
      try {
        const frame = d.env.frame;
        const away = () => frame.camera.setView({ target: [0, 0.5, -60], distance: 8, azimuth: 0, elevation: 0 });
        const onBox = () => frame.camera.setView({ target: [0, 0, 0], distance: 5, azimuth: 0, elevation: 0 });
        const centre = (pic) => rgbOf(pic, (H / 2) * W + W / 2);
        away();
        await d.draw('phase'); // the box is behind the eye: it was not visible
        onBox();
        const found = centre(await d.draw('phase'));
        ctx.assert(same(found, PHASE_COLOURS.second, 1), `a box that was not visible last frame is found in phase 2 (orange ${PHASE_COLOURS.second}): ${found}`);
        const kept = centre(await d.draw('phase'));
        ctx.assert(same(kept, PHASE_COLOURS.first, 1), `a box visible last frame is drawn in phase 1 (blue ${PHASE_COLOURS.first}): ${kept}`);
      } finally { d.env.done(); }
      // without occlusion the frame draws once, and the view says so
      const single = await debugFrame(ctx, bytes, { occlusion: false });
      try {
        single.env.frame.camera.setView({ target: [0, 0, 0], distance: 5, azimuth: 0, elevation: 0 });
        const got = rgbOf(await single.draw('phase'), (H / 2) * W + W / 2);
        ctx.assert(same(got, PHASE_COLOURS.only, 1), `one phase: grey ${PHASE_COLOURS.only}: ${got}`);
        ctx.assert(coverage(await single.draw('phase'), W, H) > 500, 'and the box is there');
      } finally { single.env.done(); }
    },
  },
  {
    name: 'debug: every view draws the same set as Flat: the same pixels are covered, with occlusion on and off, for the plain, mirrored and double-sided buckets',
    break: 'debug-skips-bucket',
    rule: async (ctx) => {
      // side by side with no ground, so that what a bucket draws is not hidden under a floor: a box, a wedge, the same wedge mirrored, a double-sided
      // triangle, and an upright grid of several clusters
      const w = new GlbWriter();
      const grey = mat(w, [0.6, 0.6, 0.6]);
      const two = w.material({ doubleSided: true, pbrMetallicRoughness: { baseColorFactor: [0.8, 0.3, 0.8, 1], metallicFactor: 0 } });
      const wedge = addMesh(w, wedgeData(), { material: grey });
      const tri = addMesh(w, { positions: new Float32Array([0, 0, 0, 3, 0, 0, 0, 3, 0]), indices: new Uint16Array([0, 1, 2]), min: [0, 0, 0], max: [3, 3, 0] }, { material: two });
      w.scene([
        w.node({ name: 'box', mesh: addMesh(w, boxData(), { material: grey }), translation: [-9, 0.5, 0] }),
        w.node({ name: 'wedge', mesh: wedge, translation: [-6, 0, 0] }),
        w.node({ name: 'mirrored', mesh: wedge, translation: [-1, 0, 0], scale: [-1, 1, 1] }),
        w.node({ name: 'double sided', mesh: tri, translation: [2, 0, 0] }),
        w.node({ name: 'grid', mesh: addMesh(w, gridData(20, 6), { material: grey }), translation: [9, 3, 0], rotation: [0.7071068, 0, 0, 0.7071068] }),
      ]);
      const bytes = w.build();
      for (const occlusion of [true, false]) {
        const current = { view: 'objects' };
        const env = await makeFrame(ctx, { width: W, height: H, occlusion, renderers: { debug: () => createDebugRenderer({ view: () => current.view }) }, wgsl: [DEBUG_WGSL] });
        try {
          await openBytes(env.frame, bytes);
          const draw = async () => {
            env.frame.renderFrame();
            await env.frame.settled();
            env.frame.renderFrame(); // a second frame: the occlusion history is the one of a view that stayed
            await env.frame.settled();
            return readPixels(env.device, env.target.texture, W, H);
          };
          const mask = (pic) => {
            const bg = rgbOf(pic, 0);
            return Uint8Array.from({ length: W * H }, (_, i) => (same(rgbOf(pic, i), bg) ? 0 : 1));
          };
          // from the front, and from behind, where the double-sided triangle shows its back and a plain one would not show at all
          const views = {
            front: { target: [0, 1.5, 0], distance: 28, azimuth: 0, elevation: 8 * deg },
            back: { target: [0, 1.5, 0], distance: 28, azimuth: 180 * deg, elevation: 8 * deg },
          };
          const flat = {};
          for (const [name, view] of Object.entries(views)) {
            env.frame.camera.setView(view);
            flat[name] = mask(await draw());
            ctx.assert(flat[name].reduce((a, c) => a + c, 0) > 300, `${name}: Flat covers enough of the picture for a comparison to mean something`);
          }
          ctx.assert(await showMode(env.frame, 'debug'), 'the Debug view is shown');
          for (const [name, view] of Object.entries(views)) {
            env.frame.camera.setView(view);
            for (const v of ['objects', 'phase']) {
              current.view = v;
              env.frame.invalidate();
              const got = mask(await draw());
              let differ = 0;
              for (let i = 0; i < W * H; i++) if (got[i] !== flat[name][i]) differ++;
              ctx.assert(differ <= 3, `${name}, ${v} view, occlusion ${occlusion ? 'on' : 'off'}: the pixels Debug covers are those Flat covers (${differ} differ)`);
            }
          }
        } finally { env.done(); }
      }
    },
  },
];
