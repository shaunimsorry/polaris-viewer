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

// Solid mode (job J2b, src/render/solid/). Pictures are drawn by the whole frame at a few hundred pixels and measured on the pixels.
// The shading is held against numbers worked out here from the file's own data and the look: a ray from the camera through the middle
// of a pixel is cast at the shapes (an octahedron whose vertex normals are its corner directions, a UV sphere), the normal that
// the file's normals give at the hit is worked out, and the colour that the sun and sky terms of the look contract give for it is
// compared with the pixel. Without NORMAL the picture is compared with Flat's, byte for byte.

import { makeFrame, openBytes, readPixels, showMode } from './lib/engine.js';
import { GlbWriter } from './lib/glbwriter.js';
import { addMesh, boxData, gridData, mixedScene } from './lib/synth.js';
import { loadGlb } from '../src/core/gltf.js';
import { createSolidRenderer, SOLID_WGSL } from '../src/render/solid/index.js';

const SIZE = 256;
const RENDERERS = { solid: createSolidRenderer };
/** The width of a wire overlay line in pixels, and what a shared edge that runs at 45 degrees measures along a row. */
const LINE_PX = 1.5;
const ROW_WIDTH_PX = LINE_PX * Math.SQRT2;

const makeEnv = (ctx, opts = {}) => makeFrame(ctx, { width: SIZE, height: SIZE, renderers: RENDERERS, wgsl: [SOLID_WGSL], ...opts });
const material = (w, rgb, extra = {}) => w.material({ pbrMetallicRoughness: { baseColorFactor: [...rgb, 1], metallicFactor: 0 }, ...extra });
const drawFrames = (frame, n = 3) => { for (let i = 0; i < n; i++) frame.renderFrame(); };
/** Show `mode` and draw its final picture; the pixels. */
async function picture(ctx, env, mode) {
  ctx.assert(await showMode(env.frame, mode), `the mode "${mode}" is the one shown`);
  drawFrames(env.frame);
  return readPixels(env.device, env.target.texture, SIZE, SIZE);
}
const same = (a, b) => a.length === b.length && a.every((v, i) => v === b[i]);
/** How many pixels of two pictures differ, and the first one, over the rectangle `[x0, y0, x1, y1)` (all of it by default). */
function differ(a, b, [x0, y0, x1, y1] = [0, 0, SIZE, SIZE]) {
  let n = 0;
  let first = null;
  for (let y = y0; y < y1; y++) {
    for (let x = x0; x < x1; x++) {
      const o = (y * SIZE + x) * 4;
      if (a[o] !== b[o] || a[o + 1] !== b[o + 1] || a[o + 2] !== b[o + 2]) { n++; first ||= { x, y, a: [...a.subarray(o, o + 3)], b: [...b.subarray(o, o + 3)] }; }
    }
  }
  return { n, first };
}

// ------------------------------------------------------------------------ the shapes (doubles; nothing of the engine)

const normalise = (v) => { const l = Math.hypot(...v); return l > 0 ? v.map((x) => x / l) : v; };
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];

/** The octahedron |x| + |y| + |z| = 1: 6 vertices, 8 faces counter-clockwise from outside, the normal of a vertex its own direction. */
function octaData() {
  const positions = new Float32Array([1, 0, 0, -1, 0, 0, 0, 1, 0, 0, -1, 0, 0, 0, 1, 0, 0, -1]); // +x -x +y -y +z -z
  const indices = [];
  for (const sx of [0, 1]) {
    for (const sy of [2, 3]) {
      for (const sz of [4, 5]) {
        const parity = (sx === 0 ? 1 : -1) * (sy === 2 ? 1 : -1) * (sz === 4 ? 1 : -1);
        indices.push(...(parity > 0 ? [sx, sy, sz] : [sx, sz, sy]));
      }
    }
  }
  return { positions, normals: Float32Array.from(positions), indices: new Uint16Array(indices), min: [-1, -1, -1], max: [1, 1, 1] };
}

/** A UV sphere of radius 1 (`seg` x `rings` quads), normals = positions, counter-clockwise from outside. */
function uvSphereData(seg, rings) {
  const p = [];
  for (let j = 0; j <= rings; j++) {
    for (let i = 0; i <= seg; i++) {
      const th = (j / rings) * Math.PI;
      const ph = (i / seg) * 2 * Math.PI;
      p.push(Math.sin(th) * Math.cos(ph), Math.cos(th), Math.sin(th) * Math.sin(ph));
    }
  }
  const idx = [];
  const at = (k) => [p[k * 3], p[k * 3 + 1], p[k * 3 + 2]];
  const outward = (a, b, c) => {
    const [pa, pb, pc] = [at(a), at(b), at(c)];
    const u = pb.map((v, k) => v - pa[k]);
    const v = pc.map((x, k) => x - pa[k]);
    const n = [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]];
    return dot(n, [pa[0] + pb[0] + pc[0], pa[1] + pb[1] + pc[1], pa[2] + pb[2] + pc[2]]) > 0;
  };
  for (let j = 0; j < rings; j++) {
    for (let i = 0; i < seg; i++) {
      const a = j * (seg + 1) + i;
      const b = a + 1;
      const c = a + seg + 1;
      const d = c + 1;
      for (const t of [[a, c, d], [a, d, b]]) {
        const [x, y, z] = t;
        if (new Set([x, y, z].map((k) => at(k).map((v) => v.toFixed(6)).join())).size < 3) continue; // a sliver at a pole
        idx.push(...(outward(x, y, z) ? t : [x, z, y]));
      }
    }
  }
  return { positions: Float32Array.from(p), normals: Float32Array.from(p), indices: new Uint16Array(idx), min: [-1, -1, -1], max: [1, 1, 1] };
}

/** Add a mesh with NORMAL (and TEXCOORD_0 when `uv` is given). */
function addNormalMesh(w, data, { material: mat, uv } = {}) {
  const attributes = {
    POSITION: w.accessor(data.positions, 'VEC3', { min: data.min, max: data.max, target: 34962 }),
    NORMAL: w.accessor(data.normals, 'VEC3', { target: 34962 }),
  };
  if (uv) attributes.TEXCOORD_0 = w.accessor(uv, 'VEC2', { target: 34962 });
  const prim = { attributes, indices: w.accessor(data.indices, 'SCALAR', { target: 34963 }) };
  if (mat !== undefined) prim.material = mat;
  return w.mesh([prim]);
}

// ------------------------------------------------------------------------ the expected picture

/** What the sun and sky terms of the look give for `base` (linear) under the unit normal `n`, as the bytes of the output (written from the look contract, not from the shader). */
function expectedBytes(look, base, n) {
  const exposure = 1 / (1.2 * 2 ** look.ev100);
  const sun = look.sunLux * Math.max(dot(n, look.sunDirection), 0);
  const skyK = look.skyLux * (0.5 + 0.5 * n[1]);
  return base.map((b, c) => {
    const v = Math.min(1, Math.max(0, (b / Math.PI) * (sun + skyK * look.skyColour[c]) * exposure));
    return Math.round(255 * (v <= 0.0031308 ? 12.92 * v : 1.055 * v ** (1 / 2.4) - 0.055));
  });
}

/** The ray through the point (x, y) of the picture, in pixels (the middle of pixel (i, j) is (i + 0.5, j + 0.5)): the eye and the direction. */
function rayOf(camera, x, y) {
  const t = Math.tan(camera.fovY / 2);
  const nx = (x / SIZE) * 2 - 1;
  const ny = 1 - (y / SIZE) * 2;
  const [f, r, u] = [camera.forward, camera.right, camera.up];
  return { o: camera.eye, d: [0, 1, 2].map((k) => f[k] + r[k] * nx * t + u[k] * ny * t) };
}

/** The first hit of a ray on a unit sphere at `centre`: `{ t, n }` (the normal of the sphere) or null. */
function hitSphere({ o, d }, centre) {
  const oc = o.map((v, k) => v - centre[k]);
  const a = dot(d, d);
  const b = dot(oc, d);
  const disc = b * b - a * (dot(oc, oc) - 1);
  if (disc < 0) return null;
  const t = (-b - Math.sqrt(disc)) / a;
  return t > 0 ? { t, n: normalise(oc.map((v, k) => v + t * d[k])) } : null;
}

/**
 * The first hit of a ray on the octahedron of `octaData` under the node `translation` and `scale` (a diagonal matrix, any signs):
 * `{ t, n }` where n is what the file's normals give at the hit: the corner normals carried to the world (each `normalise(n / scale)`, the
 * inverse transpose of a diagonal matrix), blended by the barycentric coordinates of the hit, made a unit vector.
 */
function hitOcta({ o, d }, translation, scale) {
  const lo = o.map((v, k) => (v - translation[k]) / scale[k]);
  const ld = d.map((v, k) => v / scale[k]);
  let best = null;
  for (const s of [[1, 1, 1], [1, 1, -1], [1, -1, 1], [1, -1, -1], [-1, 1, 1], [-1, 1, -1], [-1, -1, 1], [-1, -1, -1]]) {
    const den = dot(s, ld);
    if (Math.abs(den) < 1e-12) continue;
    const t = (1 - dot(s, lo)) / den;
    if (t <= 0 || (best && t >= best.t)) continue;
    const p = lo.map((v, k) => v + t * ld[k]);
    if (p.some((v, k) => v * s[k] < -1e-9)) continue; // outside this octant
    const blend = [0, 0, 0];
    for (let k = 0; k < 3; k++) {
      const corner = [0, 0, 0];
      corner[k] = s[k];
      const w = Math.abs(p[k]); // the barycentric coordinate of that corner
      const nw = normalise(corner.map((v, c) => v / scale[c]));
      for (let c = 0; c < 3; c++) blend[c] += w * nw[c];
    }
    best = { t, n: normalise(blend), edge: Math.min(...p.map(Math.abs)), face: s.join(), bary: p.map(Math.abs) }; // edge: how close the hit is to the side of its face (0 on it); bary: the barycentric coordinates in that face
  }
  return best;
}

/** How many pixels the middle of pixel (x, y) is from the nearest side of its octahedron face: each barycentric coordinate over its screen gradient, from the hits half a pixel to each side. 0 where those are not the same face. */
function sideDistancePx(env, hit, x, y) {
  const at = (dx, dy) => hit(rayOf(env.frame.camera, x + 0.5 + dx, y + 0.5 + dy));
  const c = at(0, 0);
  const [l, r, u, d] = [at(-0.5, 0), at(0.5, 0), at(0, -0.5), at(0, 0.5)];
  if (!c || ![l, r, u, d].every((h) => h && h.id === c.id && h.face === c.face)) return 0;
  return Math.min(...c.bary.map((b, k) => b / Math.max(Math.hypot(r.bary[k] - l.bary[k], d.bary[k] - u.bary[k]), 1e-9)));
}

const hitCache = new WeakMap(); // the hits of a `hit` function for the camera it was first used with (a function is made for one view)
/** The hit of every pixel's middle for `hit` (a function made for one view): an array of SIZE * SIZE, cached. */
function hitsOf(env, hit) {
  let hits = hitCache.get(hit);
  if (!hits) {
    hits = new Array(SIZE * SIZE);
    for (let y = 0; y < SIZE; y++) for (let x = 0; x < SIZE; x++) hits[y * SIZE + x] = hit(rayOf(env.frame.camera, x + 0.5, y + 0.5));
    hitCache.set(hit, hits);
  }
  return hits;
}
/** True when the pixels 2 px away to each side hit the same thing as pixel (x, y): not a silhouette, and not a pixel that two shapes share. */
const isolated = (hits, x, y) => [[-2, 0], [2, 0], [0, -2], [0, 2]].every(([dx, dy]) => hits[(y + dy) * SIZE + x + dx] && hits[(y + dy) * SIZE + x + dx].id === hits[y * SIZE + x].id);
/**
 * Compare a picture with the shading the shapes give. `hit(ray)` returns `{ t, n, id }` or null for the nearest thing. Pixels are judged
 * when they and the pixels 2 px away to each side hit the same thing (so no silhouette, and no pixel that two shapes share).
 * @returns {{ judged: number, worst: number, bad: number, first: object|null }}
 */
function checkShading(ctx, env, pic, hit, base, tol, only = null) {
  const look = env.frame.look;
  const hits = hitsOf(env, hit);
  let judged = 0;
  let worst = 0;
  let bad = 0;
  let first = null;
  for (let y = 2; y < SIZE - 2; y++) {
    for (let x = 2; x < SIZE - 2; x++) {
      const h = hits[y * SIZE + x];
      if (!h || (only !== null && h.id !== only) || (h.edge !== undefined && h.edge < 0.05)) continue; // a pixel on the side of a face is two triangles, resolved by coverage
      if (!isolated(hits, x, y)) continue;
      judged++;
      const want = expectedBytes(look, base(h), h.n);
      const o = (y * SIZE + x) * 4;
      // the colour changes fast across a foreshortened face, so a pixel is also allowed anything the shading gives within 0.25 px of its middle
      const lo = [...want];
      const hi = [...want];
      for (const [dx, dy] of [[-0.25, 0], [0.25, 0], [0, -0.25], [0, 0.25]]) {
        const near = hit(rayOf(env.frame.camera, x + 0.5 + dx, y + 0.5 + dy));
        if (!near) continue;
        expectedBytes(look, base(near), near.n).forEach((v, c) => { lo[c] = Math.min(lo[c], v); hi[c] = Math.max(hi[c], v); });
      }
      const err = Math.max(...want.map((v, c) => Math.max(0, lo[c] - pic[o + c], pic[o + c] - hi[c])));
      worst = Math.max(worst, err);
      if (err > tol) { bad++; first ||= { x, y, got: [...pic.subarray(o, o + 3)], want, n: h.n.map((v) => +v.toFixed(3)) }; }
    }
  }
  return { judged, worst, bad, first };
}
const describe = (r) => `${r.bad} of ${r.judged} pixels are more than the tolerance off (worst ${r.worst} levels)${r.first ? `; first at ${r.first.x}, ${r.first.y}: ${r.first.got} against ${r.first.want} for the normal ${r.first.n}` : ''}`;

const VIEW = { target: [0, 0, 0], distance: 4.2, azimuth: 0.6, elevation: 0.3 };

// ------------------------------------------------------------------------ files

const SHAPE_COLOUR = [0.7, 0.6, 0.5];

/** An octahedron and a UV sphere side by side, both with NORMAL, in one material. */
function sphereFile() {
  const w = new GlbWriter();
  const mat = material(w, SHAPE_COLOUR);
  const octa = addNormalMesh(w, octaData(), { material: mat });
  const sphere = addNormalMesh(w, uvSphereData(48, 24), { material: mat });
  w.scene([w.node({ name: 'octa', mesh: octa, translation: [-1.3, 0, 0] }), w.node({ name: 'sphere', mesh: sphere, translation: [1.3, 0, 0] })]);
  return w.build();
}

/** A square card of side 2 in the plane z = 0, the front facing +z, one normal (0, 0, 1) per vertex. */
function cardData() {
  return {
    positions: new Float32Array([-1, -1, 0, 1, -1, 0, 1, 1, 0, -1, 1, 0]),
    normals: new Float32Array([0, 0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1]),
    indices: new Uint16Array([0, 1, 2, 0, 2, 3]),
    min: [-1, -1, 0], max: [1, 1, 0],
  };
}

/** The card of `cardData` with the stored normal (0, 0.8, -0.6) at every vertex: it leans away from a viewer in front of the card, and towards the sun. */
const LEAN = [0, 0.8, -0.6];
const leanCardData = () => ({ ...cardData(), normals: Float32Array.from([...LEAN, ...LEAN, ...LEAN, ...LEAN]) });

/** The first hit of a ray on the card of `cardData` at (cx, 0, 0), facing +z: `{ t, n: normalFront or normalBack, edge }` (edge: the distance to the side of the card, 0 on it) or null; `normalBack` null: the back is not drawn. */
function hitCard({ o, d }, cx, normalFront, normalBack) {
  if (d[2] === 0) return null;
  const t = -o[2] / d[2];
  if (!(t > 0)) return null;
  const front = o[2] > 0;
  const n = front ? normalFront : normalBack;
  const px = o[0] + t * d[0] - cx;
  const py = o[1] + t * d[1];
  if (!n || Math.abs(px) >= 1 || Math.abs(py) >= 1) return null;
  return { t, n, edge: Math.min(1 - Math.abs(px), 1 - Math.abs(py)) };
}

/** The sphere's camera, then the octahedron's and the sphere's shading are tested on the same picture. */
const sphereHit = (ray) => {
  const a = hitOcta(ray, [-1.3, 0, 0], [1, 1, 1]);
  const b = hitSphere(ray, [1.3, 0, 0]);
  if (a && (!b || a.t < b.t)) return { ...a, id: 'octa' };
  return b ? { ...b, id: 'sphere' } : null;
};

export const tests = [
  {
    name: 'solid: a sphere is lit from the stored normals, interpolated and made unit length again, as the analytic normal says',
    break: 'normal-not-normalised',
    rule: async (ctx) => {
      const env = await makeEnv(ctx);
      try {
        await openBytes(env.frame, sphereFile());
        env.frame.camera.setView(VIEW);
        const pic = await picture(ctx, env, 'solid');
        // the octahedron has 8 faces, so the interpolated normal is short in the middle of a face (0.58 long): only a renormalised one is the sphere's
        const octa = checkShading(ctx, env, pic, (ray) => { const h = hitOcta(ray, [-1.3, 0, 0], [1, 1, 1]); return h && { ...h, id: 'octa' }; }, () => SHAPE_COLOUR, 2);
        ctx.assert(octa.judged > 1500, `the octahedron covers ${octa.judged} judged pixels`);
        ctx.eq(octa.bad, 0, `octahedron: ${describe(octa)}`);
        // the UV sphere: a smooth ball, shaded within a few levels of the true sphere (its facets are 7.5 degrees)
        const ball = checkShading(ctx, env, pic, (ray) => { const h = hitSphere(ray, [1.3, 0, 0]); return h && { ...h, id: 'sphere' }; }, () => SHAPE_COLOUR, 3);
        ctx.assert(ball.judged > 1500, `the sphere covers ${ball.judged} judged pixels`);
        ctx.eq(ball.bad, 0, `sphere: ${describe(ball)}`);
        // and it is not Flat: Flat shows the facets, Solid does not (the octahedron's faces are flat in Flat, shaded across in Solid)
        const flat = await picture(ctx, env, 'flat');
        const d = differ(pic, flat);
        ctx.assert(d.n > 6000, `Solid differs from Flat on ${d.n} pixels of a smooth sphere and octahedron`);
      } finally { env.done(); }
    },
  },
  {
    name: 'solid: without NORMAL (or with normals of no length) a picture is Flat\'s, byte for byte; a file with both has Flat\'s pixels where there are none',
    break: 'solid-missing-normal-not-flat',
    rule: async (ctx) => {
      // 1. the mixed scene of the synthetic tests (every bucket, instancing, strips; one primitive has a NORMAL that is all zeros), and a
      //    file with only positions
      const mixed = mixedScene();
      const bucketBytes = (() => {
        const w = new GlbWriter();
        const ground = addMesh(w, gridData(4, 24), { material: material(w, [0.5, 0.6, 0.5]) });
        const box = addMesh(w, boxData(), { material: material(w, [0.9, 0.3, 0.2]) });
        const card = addMesh(w, { positions: new Float32Array([-1, -1, 0, 1, -1, 0, 1, 1, 0, -1, 1, 0]), indices: new Uint16Array([0, 1, 2, 0, 2, 3]), min: [-1, -1, 0], max: [1, 1, 0] }, { material: material(w, [0.3, 0.4, 0.9], { doubleSided: true }) });
        w.scene([
          w.node({ name: 'ground', mesh: ground }),
          w.node({ name: 'plain', mesh: box, translation: [-3, 0.5, 0] }),
          w.node({ name: 'mirrored', mesh: box, translation: [3, 0.5, 0], scale: [-1, 1, 1] }),
          w.node({ name: 'two sided', mesh: card, translation: [0, 1.2, -3], rotation: [0, 1, 0, 0] }),
        ]);
        return w.build();
      })();
      const views = [{ target: [0, 1, 0], distance: 11, azimuth: 0.3, elevation: 0.4 }, { target: [0, 1, 0], distance: 11, azimuth: 3.6, elevation: 0.2 }];
      for (const [name, bytes, view] of [['positions only', bucketBytes, views[0]], ['positions only, from behind', bucketBytes, views[1]], ['mixed scene', mixed.bytes, { target: [0, 1, 0], distance: 44, azimuth: 0.5, elevation: 0.5 }]]) {
        const env = await makeEnv(ctx);
        try {
          await openBytes(env.frame, bytes);
          env.frame.camera.setView(view);
          const flat = await picture(ctx, env, 'flat');
          const solid = await picture(ctx, env, 'solid');
          const d = differ(solid, flat);
          ctx.assert(flat.some((v, i) => v !== flat[i % 4]), `${name}: the picture has something in it`);
          ctx.eq(d.n, 0, `${name}: ${d.n} pixels of Solid differ from Flat's picture${d.first ? `; first at ${d.first.x}, ${d.first.y}: ${d.first.a} against ${d.first.b}` : ''}`);
        } finally { env.done(); }
      }
      // 2. one file with both: a smooth sphere on the left, a box without normals on the right. The box's pixels are Flat's.
      const w = new GlbWriter();
      const mat = material(w, SHAPE_COLOUR);
      const sphere = addNormalMesh(w, uvSphereData(32, 16), { material: mat });
      const box = addMesh(w, boxData(), { material: material(w, [0.9, 0.3, 0.2]) });
      w.scene([w.node({ name: 'sphere', mesh: sphere, translation: [-1.4, 0, 0] }), w.node({ name: 'box', mesh: box, translation: [1.4, 0, 0], rotation: [0.2, 0.3, 0.1, 0.92736] })]);
      const env = await makeEnv(ctx);
      try {
        await openBytes(env.frame, w.build());
        env.frame.camera.setView({ target: [0, 0, 0], distance: 6, azimuth: 0.6, elevation: 0.3 });
        const flat = await picture(ctx, env, 'flat');
        const solid = await picture(ctx, env, 'solid');
        const right = [SIZE / 2 + 8, 0, SIZE, SIZE]; // the half of the picture with the box (the sphere lies left of the middle)
        const left = [0, 0, SIZE / 2 - 8, SIZE];
        const dr = differ(solid, flat, right);
        const dl = differ(solid, flat, left);
        ctx.eq(dr.n, 0, `the box without normals: ${dr.n} pixels differ from Flat's${dr.first ? `; first at ${dr.first.x}, ${dr.first.y}` : ''}`);
        ctx.assert(dl.n > 2500, `the sphere with normals differs from Flat's on ${dl.n} pixels`);
      } finally { env.done(); }
    },
  },
  {
    name: 'solid: the back of a double-sided card is lit with the normal turned to the viewer; the front keeps the stored one',
    break: 'solid-backface-normal',
    rule: async (ctx) => {
      const w = new GlbWriter();
      const card = addNormalMesh(w, cardData(), { material: material(w, [0.8, 0.5, 0.3], { doubleSided: true }) });
      w.scene([w.node({ name: 'card', mesh: card })]);
      const env = await makeEnv(ctx);
      try {
        await openBytes(env.frame, w.build());
        const base = [0.8, 0.5, 0.3];
        // the default sun is at (-0.45, 0.75, -0.48) normalised: it lights a normal of -z and not one of +z, so the two sides differ clearly
        for (const [side, azimuth, want] of [['front', 0, [0, 0, 1]], ['back', Math.PI, [0, 0, -1]]]) {
          env.frame.camera.setView({ target: [0, 0, 0], distance: 5, azimuth, elevation: 0 });
          const pic = await picture(ctx, env, 'solid');
          const expected = expectedBytes(env.frame.look, base, want);
          let worst = 0;
          for (const [x, y] of [[SIZE / 2, SIZE / 2], [SIZE / 2 - 20, SIZE / 2 + 15], [SIZE / 2 + 25, SIZE / 2 - 30], [SIZE / 2 + 10, SIZE / 2 + 30]]) {
            const o = (y * SIZE + x) * 4;
            worst = Math.max(worst, ...expected.map((v, c) => Math.abs(v - pic[o + c])));
          }
          ctx.assert(worst <= 2, `the ${side} of the card is ${worst} levels from the colour for the normal ${want} (${expected})`);
        }
        const lit = expectedBytes(env.frame.look, base, [0, 0, -1]);
        const dark = expectedBytes(env.frame.look, base, [0, 0, 1]);
        ctx.assert(lit[1] - dark[1] > 20, `the sun makes the two sides differ (${lit} and ${dark})`);
      } finally { env.done(); }
    },
  },
  {
    name: 'solid: the stored normal is turned by the side of the face that is seen and not towards the viewer: a single-sided card whose normals lean away, and a mirrored double-sided card, from both sides',
    break: 'solid-flip-by-view',
    rule: async (ctx) => {
      const base = [0.8, 0.5, 0.3];
      const w = new GlbWriter();
      const single = addNormalMesh(w, leanCardData(), { material: material(w, base) });
      const double = addNormalMesh(w, leanCardData(), { material: material(w, base, { doubleSided: true }) });
      w.scene([w.node({ name: 'single', mesh: single, translation: [-1.6, 0, 0] }), w.node({ name: 'mirrored', mesh: double, translation: [1.6, 0, 0], scale: [-1, 1, 1] })]);
      const away = LEAN.map((v) => -v);
      // the front of the single-sided card keeps its stored normal, which leans away from the viewer; the mirrored double-sided card's front is the +z side
      // too (a mirror turns the winding, and with it which side is the front: glTF 3.7.3), so it has the stored normal there and the turned one behind
      const hit = (ray) => {
        const a = hitCard(ray, -1.6, LEAN, null);
        if (a) return { ...a, id: 'single' };
        const b = hitCard(ray, 1.6, LEAN, away);
        return b ? { ...b, id: 'mirrored' } : null;
      };
      const env = await makeEnv(ctx);
      try {
        await openBytes(env.frame, w.build());
        const lit = expectedBytes(env.frame.look, base, LEAN);
        const dark = expectedBytes(env.frame.look, base, away);
        ctx.assert(Math.abs(lit[1] - dark[1]) > 40, `the two normals are lit differently (${lit} and ${dark})`);
        for (const [side, azimuth, least] of [['+z', 0, 5000], ['-z', Math.PI, 2000]]) {
          env.frame.camera.setView({ target: [0, 0, 0], distance: 8, azimuth, elevation: 0 });
          const r = checkShading(ctx, env, await picture(ctx, env, 'solid'), (ray) => hit(ray), () => base, 2);
          ctx.assert(r.judged > least, `seen from ${side} the cards cover ${r.judged} judged pixels`);
          ctx.eq(r.bad, 0, `seen from ${side}: ${describe(r)}`);
        }
      } finally { env.done(); }
    },
  },
  {
    name: 'solid: mirrored and stretched nodes are lit with the right normals, single-sided and double-sided',
    break: 'solid-mirror-facing',
    rule: async (ctx) => {
      const w = new GlbWriter();
      const single = material(w, SHAPE_COLOUR);
      const double = material(w, SHAPE_COLOUR, { doubleSided: true });
      const octaSingle = addNormalMesh(w, octaData(), { material: single });
      const octaDouble = addNormalMesh(w, octaData(), { material: double });
      const items = [
        { name: 'plain', mesh: octaSingle, translation: [-2.6, 0, 0], scale: [1, 1, 1] },
        { name: 'mirrored', mesh: octaSingle, translation: [0, 0, 0], scale: [-1, 1, 1] },
        { name: 'mirrored double-sided', mesh: octaDouble, translation: [2.6, 0, 0], scale: [-1, 1, 1] },
        { name: 'mirrored and stretched', mesh: octaSingle, translation: [-1.3, 2.4, 0], scale: [-1.4, 0.7, 0.9] },
        { name: 'double-sided and stretched', mesh: octaDouble, translation: [1.3, 2.4, 0], scale: [1.2, 0.8, -1.0] },
        { name: 'stretched', mesh: octaSingle, translation: [0, -2.4, 0], scale: [0.6, 1.3, 1.1] },
      ];
      w.scene(items.map(({ name, mesh, translation, scale }) => w.node({ name, mesh, translation, scale })));
      const env = await makeEnv(ctx);
      try {
        await openBytes(env.frame, w.build());
        env.frame.camera.setView({ target: [0, 0, 0], distance: 9, azimuth: 0.35, elevation: 0.25 });
        const pic = await picture(ctx, env, 'solid');
        const hit = (ray) => {
          let best = null;
          for (const it of items) {
            const h = hitOcta(ray, it.translation, it.scale);
            if (h && (!best || h.t < best.t)) best = { ...h, id: it.name };
          }
          return best;
        };
        const r = checkShading(ctx, env, pic, hit, () => SHAPE_COLOUR, 2);
        ctx.assert(r.judged > 2500, `the six nodes cover ${r.judged} judged pixels`);
        ctx.eq(r.bad, 0, describe(r));
        // each node on its own is judged too: a node that was lit wrongly must be named
        for (const it of items) {
          const own = checkShading(ctx, env, pic, hit, () => SHAPE_COLOUR, 2, it.name);
          ctx.assert(own.judged > 250, `"${it.name}" covers ${own.judged} judged pixels`);
          ctx.eq(own.bad, 0, `"${it.name}": ${describe(own)}`);
        }
        // the same picture with the overlay on: away from the lines (2 px or more from the side of a face; a line and its ramp reach 1.25 px) every pixel is the one without the overlay, whole: the overlay's pipelines are a second module of the same text and shade the same
        env.frame.setToggles({ wire: true });
        const on = await picture(ctx, env, 'solid');
        const hits = hitsOf(env, hit);
        let inside = 0;
        let moved = 0;
        let firstMoved = null;
        for (let y = 2; y < SIZE - 2; y++) {
          for (let x = 2; x < SIZE - 2; x++) {
            const h = hits[y * SIZE + x];
            if (!h || !isolated(hits, x, y) || sideDistancePx(env, hit, x, y) < 2) continue;
            inside++;
            const o = (y * SIZE + x) * 4;
            if (on[o] !== pic[o] || on[o + 1] !== pic[o + 1] || on[o + 2] !== pic[o + 2]) { moved++; firstMoved ||= { x, y, id: h.id, on: [...on.subarray(o, o + 3)], off: [...pic.subarray(o, o + 3)] }; }
          }
        }
        ctx.assert(inside > 2000, `${inside} pixels away from the lines are compared with and without the overlay`);
        ctx.eq(moved, 0, `${moved} of ${inside} pixels away from the lines differ with the overlay on${firstMoved ? `; first at ${firstMoved.x}, ${firstMoved.y} ("${firstMoved.id}"): ${firstMoved.on} against ${firstMoved.off}` : ''}`);
        ctx.assert(differ(on, pic).n > 400, `the overlay draws its lines (${differ(on, pic).n} pixels differ)`);
      } finally { env.done(); }
    },
  },
  {
    name: 'solid: the wire overlay toggle draws the edges over the shaded picture, in the ink that contrasts with it, and nothing else changes',
    break: 'solid-wire-overlay-missing',
    rule: async (ctx) => {
      // a card seen head-on: three lines on every row and column across it, 1.5 px wide, as in Wire mode
      const w = new GlbWriter();
      const card = addNormalMesh(w, cardData(), { material: material(w, [0.85, 0.6, 0.3]) });
      w.scene([w.node({ name: 'card', mesh: card })]);
      const env = await makeEnv(ctx);
      try {
        await openBytes(env.frame, w.build());
        const half = 80;
        const k = Math.tan(env.frame.camera.fovY / 2);
        env.frame.camera.setView({ target: [0, 0, 0], distance: 1 / (half / (SIZE / 2)) / k, azimuth: 0, elevation: 0 });
        const at = (x, y) => [SIZE / 2 + x * half, SIZE / 2 - y * half];
        const off = await picture(ctx, env, 'solid');
        const green = (pic, x, y) => pic[(y * SIZE + x) * 4 + 1];
        env.frame.setToggles({ wire: true });
        const on = await picture(ctx, env, 'solid');
        // the ink at a pixel: how far it is from the picture without the overlay towards the ink colour that picture's fill gets (dark over a light fill)
        const inkAt = (x, y) => {
          const o = (y * SIZE + x) * 4;
          const base = [off[o], off[o + 1], off[o + 2]];
          const ink = (0.2126 * base[0] + 0.7152 * base[1] + 0.0722 * base[2] <= 0.4 * 255 ? 0.95 : 0.04) * 255;
          return Math.abs(base[1] - ink) < 20 ? 0 : Math.max(0, Math.min(1, (base[1] - on[o + 1]) / (base[1] - ink)));
        };
        const runs = (amounts) => {
          const out = [];
          let run = null;
          amounts.forEach((a, i) => {
            if (a > 0.12) { run ||= { sum: 0, moment: 0 }; run.sum += a; run.moment += a * (i + 0.5); } else if (run) { out.push(run); run = null; }
          });
          if (run) out.push(run);
          return out.map((r) => ({ centre: r.moment / r.sum, sum: r.sum }));
        };
        const [lx] = at(-1, 0);
        const [rx] = at(1, 0);
        const widths = [];
        for (const t of [-0.8, -0.5, 0.5, 0.8]) {
          const [dx, dy] = at(t, t); // the diagonal passes through (t, t)
          const row = runs(Array.from({ length: SIZE }, (_, x) => inkAt(x, Math.floor(dy))));
          ctx.eq(row.length, 3, `the row at y = ${t} crosses ${row.length} lines, not 3 (left side, diagonal, right side)`);
          if (row.length === 3) {
            [lx + 0.4, dx, rx - 0.4].forEach((want, i) => ctx.assert(Math.abs(row[i].centre - want) < 2, `row ${t}: line ${i} is at ${row[i].centre.toFixed(1)}, expected ${want.toFixed(1)}`));
            widths.push(row[1].sum);
          }
        }
        const mean = widths.reduce((a, b) => a + b, 0) / Math.max(1, widths.length);
        ctx.assert(Math.abs(mean - ROW_WIDTH_PX) < 0.3, `the diagonal is ${mean.toFixed(2)} px wide along a row, expected ${ROW_WIDTH_PX.toFixed(2)} (1.5 px across)`);
        // the middle of each triangle is the shaded picture, to the bit
        for (const [x, y] of [[0.5, -0.5], [-0.5, 0.5], [0.8, -0.2], [-0.2, 0.8]]) {
          const [px, py] = at(x, y).map(Math.floor);
          ctx.eq(green(on, px, py), green(off, px, py), `the fill at (${x}, ${y}) of the card is the shaded picture's`);
        }
        // the toggle off again: the picture without the overlay, exactly
        env.frame.setToggles({ wire: false });
        ctx.eq(same(await picture(ctx, env, 'solid'), off), true, 'with the toggle off again the picture is the first one');
      } finally { env.done(); }

      // the ink contrasts with the shaded fill (rule of wireInk, edges.wgsl): lighter on a near-black ball, darker on a light one
      const w2 = new GlbWriter();
      const dark = addNormalMesh(w2, octaData(), { material: material(w2, [0.004, 0.004, 0.004]) });
      const light = addNormalMesh(w2, octaData(), { material: material(w2, [0.92, 0.9, 0.85]) });
      w2.scene([w2.node({ name: 'dark', mesh: dark, translation: [-1.3, 0, 0] }), w2.node({ name: 'light', mesh: light, translation: [1.3, 0, 0] })]);
      const env2 = await makeEnv(ctx);
      try {
        await openBytes(env2.frame, w2.build());
        env2.frame.camera.setView({ target: [0, 0, 0], distance: 5, azimuth: 0.4, elevation: 0.3 });
        const off = await picture(ctx, env2, 'solid');
        env2.frame.setToggles({ wire: true });
        const on = await picture(ctx, env2, 'solid');
        const tally = { dark: { lighter: 0, darker: 0, total: 0 }, light: { lighter: 0, darker: 0, total: 0 } };
        for (let i = 0; i < SIZE * SIZE; i++) {
          const f = off[i * 4 + 1];
          const t = f < 40 && !(off[i * 4] === off[0] && f === off[1]) ? tally.dark : f > 140 && !(off[i * 4] === off[0] && f === off[1]) ? tally.light : null;
          if (!t) continue;
          t.total++;
          if (on[i * 4 + 1] > f + 8) t.lighter++;
          if (on[i * 4 + 1] < f - 8) t.darker++;
        }
        ctx.assert(tally.dark.total > 1000 && tally.light.total > 1000, `the picture has dark and light faces (${tally.dark.total} and ${tally.light.total} pixels)`);
        ctx.assert(tally.dark.lighter > 60, `edges on the dark ball are lighter than its fill: ${tally.dark.lighter} of ${tally.dark.total} pixels`);
        ctx.eq(tally.dark.darker, 0, `${tally.dark.darker} pixels of the dark ball got ink darker than the fill`);
        ctx.assert(tally.light.darker > 60, `edges on the light ball are darker than its fill: ${tally.light.darker} of ${tally.light.total} pixels`);
        ctx.eq(tally.light.lighter, 0, `${tally.light.lighter} pixels of the light ball got ink lighter than the fill`);
      } finally { env2.done(); }
    },
  },
  {
    name: 'solid: Solid draws the work items Flat draws, in every raster bucket, with occlusion on and off',
    break: 'solid-skips-bucket',
    rule: async (ctx) => {
      const coverageMask = (pic) => {
        const mask = new Uint8Array(SIZE * SIZE);
        for (let i = 0; i < SIZE * SIZE; i++) mask[i] = pic[i * 4] !== pic[0] || pic[i * 4 + 1] !== pic[1] || pic[i * 4 + 2] !== pic[2] ? 1 : 0;
        return mask;
      };
      const w = new GlbWriter();
      const box = addNormalMesh(w, octaData(), { material: material(w, [0.9, 0.3, 0.2]) });
      const card = addNormalMesh(w, cardData(), { material: material(w, [0.3, 0.4, 0.9], { doubleSided: true }) });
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
          const masks = {};
          for (const mode of ['flat', 'solid', 'flat']) {
            const pic = await picture(ctx, env, mode);
            const rb = await env.frame.culler.readBack();
            sets[mode] = JSON.stringify(rb.lists.flatMap((l) => Array.from(l)).sort((a, b) => a - b));
            masks[mode] = coverageMask(pic);
            ctx.eq(rb.drawn, 3, `${where}, ${mode}: the cull drew ${rb.drawn} work items, the scene has 3`);
          }
          ctx.eq(sets.solid, sets.flat, `${where}: the set of drawn work items in Solid is Flat's`);
          let missing = 0;
          for (let i = 0; i < SIZE * SIZE; i++) if (masks.flat[i] !== masks.solid[i]) missing++;
          ctx.eq(missing, 0, `${where}: ${missing} pixels are covered in Flat and not in Solid, or the other way round (a bucket not drawn?)`);
          const covered = masks.flat.reduce((a, b) => a + b, 0);
          ctx.assert(covered > 1500, `${where}: the picture has the three items in it (${covered} pixels)`);
        } finally { env.done(); }
      }
    },
  },
  {
    name: 'solid: a file opened while Solid is shown, and a reload of the open file, are drawn as a fresh frame draws them (the lists and their bind groups follow the cull)',
    break: 'solid-keeps-list-groups',
    rule: async (ctx) => {
      // two files with different numbers of work items, so the cull's buffers change size each time
      const second = (() => {
        const w = new GlbWriter();
        const single = addNormalMesh(w, octaData(), { material: material(w, [0.9, 0.3, 0.2]) });
        const double = addNormalMesh(w, octaData(), { material: material(w, [0.3, 0.4, 0.9], { doubleSided: true }) });
        const card = addNormalMesh(w, leanCardData(), { material: material(w, [0.3, 0.8, 0.4], { doubleSided: true }) });
        w.scene([
          w.node({ name: 'plain', mesh: single, translation: [-2.2, 0, 0] }),
          w.node({ name: 'mirrored', mesh: single, translation: [0, 0, 0], scale: [-1, 1, 1] }),
          w.node({ name: 'mirrored two-sided', mesh: double, translation: [2.2, 0, 0], scale: [-1, 1, 1] }),
          w.node({ name: 'card', mesh: card, translation: [0, 2, 0] }),
        ]);
        return w.build();
      })();
      const files = { first: sphereFile(), second };
      const view = { target: [0, 0, 0], distance: 7, azimuth: 0.5, elevation: 0.3 };
      /** The picture a frame that opens `name` draws in Solid, with the overlay on or off. */
      const fresh = async (name, wire) => {
        const e = await makeEnv(ctx);
        try {
          await openBytes(e.frame, files[name]);
          e.frame.camera.setView(view);
          e.frame.setToggles({ wire });
          return await picture(ctx, e, 'solid');
        } finally { e.done(); }
      };
      const shown = {};
      const env = await makeEnv(ctx);
      try {
        await openBytes(env.frame, files.first);
        env.frame.camera.setView(view);
        shown.first = await picture(ctx, env, 'solid');
        // another file is opened in place of it
        await openBytes(env.frame, files.second);
        env.frame.camera.setView(view);
        shown.opened = await picture(ctx, env, 'solid');
        // a new version of the open file is swapped in, with the overlay on, then again with it off
        const reload = async (name) => { const { model, bin } = await loadGlb(files[name], { readBin: true }); await env.frame.reload(model, bin); return picture(ctx, env, 'solid'); };
        env.frame.setToggles({ wire: true });
        shown.reloadedWire = await reload('first');
        env.frame.setToggles({ wire: false });
        shown.reloaded = await reload('second');
      } finally { env.done(); }
      const want = { opened: await fresh('second', false), reloadedWire: await fresh('first', true), reloaded: await fresh('second', false) };
      ctx.assert(differ(shown.first, want.opened).n > 3000, 'the two files are different pictures');
      for (const [what, name] of [['opened', 'the file opened while Solid is shown'], ['reloadedWire', 'the reload with the overlay on'], ['reloaded', 'the reload with the overlay off']]) {
        const d = differ(shown[what], want[what]);
        ctx.eq(d.n, 0, `${name}: ${d.n} pixels differ from the picture of a fresh frame${d.first ? `; first at ${d.first.x}, ${d.first.y}: ${d.first.a} against ${d.first.b}` : ''}`);
      }
    },
  },
];
