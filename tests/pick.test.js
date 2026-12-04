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

// Picking (src/core/pick.js) and the selection set (src/core/selection.js), with scenes written by our own GLB writer.
// The geometry of the precision tests sits 18 to 20 km from the origin on every axis, where an f32 holds a position to
// 2 mm (its spacing is 2^-9 m there), and every vertex is on that grid, so the GPU's own f32 world positions are exact
// and what the test measures is the pick: the pick matrix, the depth and the f64 eye. The expected points are worked
// out here, in f64, from the camera's yaw, pitch and field of view and the plane of the ground.

import { makeFrame, openBytes, readPixels, diffPictures, coverage, pixel } from './lib/engine.js';
import { GlbWriter } from './lib/glbwriter.js';
import { addMesh, boxData, gridData, mixedScene } from './lib/synth.js';
import { loadGlb } from '../src/core/gltf.js';
import { Camera } from '../src/core/camera.js';
import { createPicker, Picker, PickView, MAX_WAITING, refineHit } from '../src/core/pick.js';
import { createSelection, keyIndex } from '../src/core/selection.js';
import { nodeKey, meshNodeBox } from '../src/core/scenegraph.js';
import { isBroken } from '../src/core/testhooks.js';
import { streetScene } from './probe.test.js';

const FAR = [20000, 18000, -20000]; // the geometry's origin
const SIZE = { width: 1281, height: 721 }; // odd, so that the middle pixel's centre is the middle of the picture
const MM = 1e-3;

const parse = (bytes) => loadGlb(bytes, { readBin: true });
const material = (w, rgb, name) => w.material({ ...(name ? { name } : {}), pbrMetallicRoughness: { baseColorFactor: [...rgb, 1], metallicFactor: 0 } });

/** A horizontal rectangle at height y, counter-clockwise seen from above. */
function quad(x0, x1, z0, z1, y) {
  return {
    positions: new Float32Array([x0, y, z0, x1, y, z0, x1, y, z1, x0, y, z1]),
    indices: new Uint16Array([0, 3, 2, 0, 2, 1]),
    min: [x0, y, z0],
    max: [x1, y, z1],
  };
}

/** A frame with `bytes` open and its picker made; `done()` frees both. `nodes` is `file.nodes` when the caller has it. */
async function open(ctx, file, options = {}) {
  const { width = 64, height = 48, ...rest } = options;
  const env = await makeFrame(ctx, { width, height, ...rest });
  const bytes = file.bytes || file;
  await openBytes(env.frame, bytes);
  env.nodes = file.nodes || {};
  env.picker = await createPicker(env.frame);
  const done = env.done;
  env.done = () => { env.picker.dispose(); done(); };
  return env;
}

// ------------------------------------------------------------------ the view, worked out in f64

/** The camera's axes from its yaw and pitch (yaw 0 looks along -Z, a positive yaw turns left, up is +Y). */
function axes(cam) {
  const c = Math.cos(cam.pitch);
  const f = [-Math.sin(cam.yaw) * c, Math.sin(cam.pitch), -Math.cos(cam.yaw) * c];
  const r = [Math.cos(cam.yaw), 0, -Math.sin(cam.yaw)];
  const u = [r[1] * f[2] - r[2] * f[1], r[2] * f[0] - r[0] * f[2], r[0] * f[1] - r[1] * f[0]];
  return { f, r, u };
}

/** The direction through the point (fx, fy) of the picture, in pixels from its top left corner (the middle of pixel (px, py) is (px + 0.5, py + 0.5)). */
function through(cam, size, fx, fy) {
  const { f, r, u } = axes(cam);
  const ty = Math.tan(cam.fovY / 2);
  const tx = ty * (size.width / size.height);
  const nx = (fx / size.width) * 2 - 1;
  const ny = (isBroken('pick-y-flipped') ? -1 : 1) * (1 - (fy / size.height) * 2); // the break of the pick view is repeated here: the tests that use this helper cannot see it
  return [0, 1, 2].map((k) => f[k] + nx * tx * r[k] + ny * ty * u[k]);
}

/** The point (px, py) of the picture, in pixels from its top left corner, where world point `p` is seen (the inverse of `through`, without the break). */
function pixelOf(cam, size, p) {
  const { f, r, u } = axes(cam);
  const rel = [0, 1, 2].map((k) => p[k] - cam.eye[k]);
  const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  const along = dot(rel, f);
  const ty = Math.tan(cam.fovY / 2);
  const tx = ty * (size.width / size.height);
  return [((dot(rel, r) / (along * tx) + 1) / 2) * size.width, ((1 - dot(rel, u) / (along * ty)) / 2) * size.height];
}

/** Where the ray from the eye along `dir` meets the horizontal plane at height `y`. */
function onPlane(eye, dir, y) {
  const t = (y - eye[1]) / dir[1];
  return [0, 1, 2].map((k) => eye[k] + dir[k] * t);
}

const dist = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);

/** A camera with this pose (a Camera of its own, not the frame's). */
function cameraAt(eye, yaw, pitch) {
  const c = new Camera();
  c.setPose({ eye, yaw, pitch });
  return c;
}

/** An eye coordinate that f32 rounds 0.97 mm away (half the spacing of f32 numbers between 16384 and 32768 is 0.977 mm). */
const badEye = (v, sign = 1) => Math.fround(v) + sign * 0.00097;

/** A promise whose resolve is handed out. */
function deferred() {
  let resolve;
  const promise = new Promise((r) => { resolve = r; });
  return { promise, resolve };
}

/** Two flat rectangles side by side at FAR, the left one ending at x = `bx` (a multiple of 1/512) where the right one starts. */
function farScene(bx) {
  const w = new GlbWriter();
  const left = addMesh(w, quad(-30, bx, -30, 30, 0), { material: material(w, [0.8, 0.2, 0.2]) });
  const right = addMesh(w, quad(bx, 30, -30, 30, 0), { material: material(w, [0.2, 0.2, 0.8]) });
  const nodes = {
    left: w.node({ name: 'left', mesh: left, translation: FAR }),
    right: w.node({ name: 'right', mesh: right, translation: FAR }),
  };
  w.scene([nodes.left, nodes.right]);
  return { bytes: w.build(), nodes };
}

const GRID_SIZE = { width: 160, height: 90 };
const GRID_TURN = 0.5; // radians about the vertical: the node's rotation
/** Where in the picture of `rotatedGridCamera` the grid is checked. */
const SPOTS = [[80, 45], [20, 60], [100, 70], [140, 80], [60, 85], [120, 30], [30, 20], [90, 62], [50, 75], [75, 55], [30, 15], [135, 20], [40, 40], [110, 50], [130, 65], [25, 80]];

/** A grid of 338 triangles (three clusters) 26 m across, its node 20 km from the origin and turned about the vertical, with the given index type. */
function rotatedGrid(indexArray) {
  const w = new GlbWriter();
  const mesh = addMesh(w, gridData(13, 26), { material: material(w, [0.5, 0.6, 0.4]), indexArray });
  const node = w.node({ name: 'grid', mesh, translation: FAR, rotation: [0, Math.sin(GRID_TURN / 2), 0, Math.cos(GRID_TURN / 2)] });
  w.scene([node]);
  return { bytes: w.build(), nodes: { grid: node } };
}

/** 14 m above the grid, looking straight down, with an eye an f32 would round by 1.7 mm. */
function rotatedGridCamera() {
  return cameraAt([badEye(FAR[0] + 0.3), badEye(FAR[1] + 14), badEye(FAR[2] + 0.2)], 0, -Math.PI / 2);
}

/** Two quads side by side at the origin, listed in the order given: the same picture, different work item numbers. */
function pair(order) {
  const w = new GlbWriter();
  const meshes = {
    left: addMesh(w, quad(-5, 0, -5, 5, 0), { material: material(w, [0.8, 0.2, 0.2]) }),
    right: addMesh(w, quad(0, 5, -5, 5, 0), { material: material(w, [0.2, 0.2, 0.8]) }),
  };
  const nodes = order.map((name) => w.node({ name, mesh: meshes[name] }));
  w.scene(nodes);
  return { bytes: w.build(), nodes: Object.fromEntries(order.map((name, i) => [name, nodes[i]])) };
}

/** Four coloured rectangles that meet at the origin of the ground: red at the top left of a picture taken from above, green top right, blue bottom left, yellow bottom right. */
const QUADRANTS = {
  red: { rect: [-12, 0, -8, 0], rgb: [0.9, 0.1, 0.1] },
  green: { rect: [0, 12, -8, 0], rgb: [0.1, 0.9, 0.1] },
  blue: { rect: [-12, 0, 0, 8], rgb: [0.1, 0.1, 0.9] },
  yellow: { rect: [0, 12, 0, 8], rgb: [0.9, 0.9, 0.1] },
};

function quadrants() {
  const w = new GlbWriter();
  const nodes = {};
  for (const [name, { rect, rgb }] of Object.entries(QUADRANTS)) nodes[name] = w.node({ name, mesh: addMesh(w, quad(...rect, 0), { material: material(w, rgb) }) });
  w.scene(Object.values(nodes));
  return { bytes: w.build(), nodes };
}

/** Which of the four colours a drawn pixel is (lighting scales a colour and may tint it a little: the strong channels tell them apart), or '' for none. */
function colourOf([r, g, b]) {
  const top = Math.max(r, g, b);
  if (top < 20) return '';
  const on = [r, g, b].map((c) => c > 0.5 * top);
  const code = on.map((v) => (v ? 1 : 0)).join('');
  return { 100: 'red', 10: 'green', 1: 'blue', 110: 'yellow' }[Number(code)] || '';
}

// ------------------------------------------------------------------ selection scenes

/** Boxes with the names given, in this order, at the top of the scene. */
function named(names) {
  const w = new GlbWriter();
  const mesh = addMesh(w, boxData(), { material: material(w, [0.6, 0.6, 0.6]) });
  const nodes = names.map((name, i) => w.node({ name, mesh, translation: [i * 3, 0, 0] }));
  w.scene(nodes);
  return { bytes: w.build(), nodes: Object.fromEntries(names.map((n, i) => [n, nodes[i]])) };
}

/** Duplicate names and unnamed nodes, at the top and below a node. */
function awkwardNames() {
  const w = new GlbWriter();
  const mesh = addMesh(w, boxData(), { material: material(w, [0.6, 0.6, 0.6]) });
  const below = [w.node({ name: 'x', mesh }), w.node({ name: 'x', mesh }), w.node({ mesh }), w.node({ mesh, children: [w.node({ name: 'leaf', mesh })] })];
  const top = [w.node({ name: 'x', mesh }), w.node({ name: 'x', mesh }), w.node({ mesh }), w.node({ name: 'g', mesh, children: below })];
  w.scene(top);
  return w.build();
}

/** Names that used to give one key to two nodes: siblings "x", "x" and "x[0]"; a root "a/b" and the child "b" of the root "a"; characters of the escape itself. */
function trickyNames() {
  const w = new GlbWriter();
  const mesh = addMesh(w, boxData(), { material: material(w, [0.6, 0.6, 0.6]) });
  const top = [
    w.node({ name: 'x', mesh }), w.node({ name: 'x', mesh }), w.node({ name: 'x[0]', mesh }),
    w.node({ name: 'a/b', mesh }), w.node({ name: 'a', children: [w.node({ name: 'b', mesh })] }),
    w.node({ name: 'p\\q', mesh }), w.node({ name: 'x]', mesh }), w.node({ name: 'x\\[0\\]', mesh }),
  ];
  w.scene(top);
  return w.build();
}

export const tests = [
  {
    name: 'pick: the pick matrix puts the middle of the clicked pixel at the middle of the 1 x 1 target and its edges at -1 and 1, and the four planes through the pixel pass through its edges',
    break: 'pick-matrix-half-pixel',
    rule: async (ctx) => {
      const size = { width: 200, height: 100 };
      const cam = cameraAt([1, 2, 3], 0.4, -0.3);
      const view = new PickView(cam, size, 37.6, 61.2); // the pixel (37, 61)
      const m = view.projection();
      const at = (fx, fy, d = 5) => { // the point d metres along the ray through (fx, fy), relative to the eye, and where the pick matrix sends it
        const ray = through(cam, size, fx, fy);
        const rel = ray.map((c) => c * d);
        const clip = [0, 1, 2, 3].map((row) => m[row] * rel[0] + m[4 + row] * rel[1] + m[8 + row] * rel[2] + m[12 + row]);
        return { rel, ndc: [clip[0] / clip[3], clip[1] / clip[3]] };
      };
      const expect = (what, got, want) => ctx.assert(Math.abs(got[0] - want[0]) < 1e-3 && Math.abs(got[1] - want[1]) < 1e-3, `${what}: (${got[0].toFixed(4)}, ${got[1].toFixed(4)}) instead of (${want})`);
      expect('the middle of the pixel', at(37.5, 61.5).ndc, [0, 0]);
      expect('the top left corner', at(37, 61).ndc, [-1, 1]);
      expect('the bottom right corner', at(38, 62).ndc, [1, -1]);
      expect('the middle, twice as far', at(37.5, 61.5, 10).ndc, [0, 0]);
      // the planes: the middle of the pixel is inside every one; a point a tenth of a pixel beyond an edge is outside that plane and inside the others
      const planes = view.frustumPlanes();
      const side = (i, rel) => planes[i * 4] * rel[0] + planes[i * 4 + 1] * rel[1] + planes[i * 4 + 2] * rel[2] + planes[i * 4 + 3];
      const mid = at(37.5, 61.5).rel;
      for (let i = 0; i < 5; i++) ctx.assert(side(i, mid) > 0, `plane ${i}: the middle of the pixel is outside (${side(i, mid)})`);
      const beyond = [[37 - 0.1, 61.5], [38 + 0.1, 61.5], [37.5, 62 + 0.1], [37.5, 61 - 0.1]]; // left, right, bottom, top
      beyond.forEach(([fx, fy], i) => {
        const rel = at(fx, fy).rel;
        ctx.assert(side(i, rel) < 0, `plane ${i}: a point a tenth of a pixel beyond the edge is inside (${side(i, rel)})`);
        for (let j = 0; j < 4; j++) if (j !== i) ctx.assert(side(j, rel) > 0, `plane ${j}: a point beyond another edge is outside this one (${side(j, rel)})`);
      });
      for (let i = 0; i < 4; i++) ctx.near(side(i, [0, 0, 0]), 0, 1e-6, `plane ${i} passes through the eye`);
      ctx.near(planes[19], -cam.near, 1e-6, 'the near plane is the camera\'s');
    },
  },
  {
    name: 'pick: 10 m away, with the geometry 20 km from the origin, the node and the point are right to 1 mm (an f32 eye would be out by more), also for a pixel whose centre and corner are on different nodes',
    break: 'pick-matrix-half-pixel',
    rule: async (ctx) => {
      ctx.assert(Math.min(...FAR.map(Math.abs)) >= 18000, 'the test geometry is not far enough out');
      const eye = [badEye(FAR[0] + 0.3), badEye(FAR[1] + 8), badEye(FAR[2] + 6)]; // 10 m from the ground below (0.3, 0, 0), looking down at it
      const pitch = -Math.atan2(8, 6);
      const cam = cameraAt(eye, 0, pitch);
      // first: what an f32 eye would do. The eye an f32 frame uniform holds is 1.7 mm from the real one
      const eye32 = eye.map(Math.fround);
      const miss = dist(eye32, eye);
      ctx.assert(miss > MM, `an f32 eye is out by only ${(miss / MM).toFixed(2)} mm here: the test could not tell`);
      const centre = through(cam, SIZE, 640.5, 360.5);
      const along = (FAR[1] - eye[1]) / centre[1]; // the distance the depth buffer gives, along the ray
      const from32 = eye32.map((v, k) => v + centre[k] * along);
      const from64 = eye.map((v, k) => v + centre[k] * along);
      ctx.assert(dist(from32, from64) > MM, `the point from an f32 eye is out by only ${(dist(from32, from64) / MM).toFixed(2)} mm`);
      // a boundary between the two rectangles that lies between the middle of the pixel (640, 360) and its top left corner
      const hc = onPlane(eye, through(cam, SIZE, 640.5, 360.5), FAR[1]);
      const hk = onPlane(eye, through(cam, SIZE, 640, 360), FAR[1]);
      const boundary = Math.floor((hc[0] - 1.5 * MM) * 512) / 512; // a multiple of 1/512 m, so that the GPU holds it exactly
      ctx.assert(boundary > hk[0] + 1.5 * MM && boundary < hc[0] - 1.4 * MM, `the boundary at ${boundary - FAR[0]} is not between the corner (${hk[0] - FAR[0]}) and the middle (${hc[0] - FAR[0]})`);
      const file = farScene(boundary - FAR[0]);
      const env = await open(ctx, file);
      try {
        env.frame.camera.setPose(cam.pose());
        const pixels = [[640, 360], [500, 300], [800, 420], [700, 250], [560, 470], [640, 330], [641, 360], [639, 360]];
        let right = 0;
        let left = 0;
        for (const [px, py] of pixels) {
          const want = onPlane(eye, through(cam, SIZE, px + 0.5, py + 0.5), FAR[1]);
          const r = await env.picker.request({ x: px + 0.3, y: py + 0.7, ...SIZE });
          ctx.assert(r.hit, `pixel (${px}, ${py}): nothing was picked`);
          const err = dist(r.position, want);
          ctx.assert(err < MM, `pixel (${px}, ${py}): the point is ${(err / MM).toFixed(2)} mm from where the ray meets the ground`);
          ctx.near(r.distance, dist(want, eye), MM, `pixel (${px}, ${py}): the distance from the eye`);
          const margin = Math.abs(want[0] - boundary);
          if (margin >= MM) {
            const name = want[0] > boundary ? 'right' : 'left';
            ctx.eq(r.name, name, `pixel (${px}, ${py}): the node under the middle of the pixel (${(margin / MM).toFixed(1)} mm from the boundary)`);
            if (name === 'right') right++; else left++;
          }
          ctx.eq(r.pixel.x, px, 'the pixel that held the click');
        }
        ctx.assert(right >= 3 && left >= 1, `the pixels hit ${right} times the right rectangle and ${left} times the left one`);
        ctx.eq(env.picker.stats().maxInFlight, 1, 'picks in flight at once');
      } finally { env.done(); }
    },
  },
  {
    name: 'pick: two picks of a 10 m edge from two eyes, the camera moved between them, measure 10 m to 1 mm at 20 km from the origin, where the f32 eyes would measure 1.9 mm too little',
    break: 'pick-eye-f32',
    rule: async (ctx) => {
      // the eyes are 10.000 m apart along x (to 0.02 mm) and f32 rounds them towards each other, by 0.97 mm each: 9.998 m
      const near = FAR[0] + 5 - 1 / 512; // on f32's grid
      const eyes = [
        [FAR[0] - 5 - 0.00097, badEye(FAR[1] + 8, 1), badEye(FAR[2] + 6, 1)],
        [near + 0.00097, badEye(FAR[1] + 8, 1), badEye(FAR[2] + 6, 1)],
      ];
      const pitch = -Math.atan2(8, 6);
      const cams = eyes.map((e) => cameraAt(e, 0, pitch));
      const want = cams.map((c, i) => onPlane(eyes[i], through(c, SIZE, 640.5, 360.5), FAR[1]));
      const truth = dist(want[0], want[1]);
      const wrong = dist(...eyes.map((e, i) => {
        const dir = through(cams[i], SIZE, 640.5, 360.5);
        const along = (FAR[1] - e[1]) / dir[1];
        return e.map(Math.fround).map((v, k) => v + dir[k] * along);
      }));
      ctx.assert(Math.abs(truth - 10) < 1e-4, `the edge is ${truth} m`);
      ctx.assert(Math.abs(wrong - truth) > MM, `f32 eyes would be out by only ${((wrong - truth) / MM).toFixed(2)} mm: the test could not tell`);
      const env = await open(ctx, farScene(0));
      try {
        const got = [];
        for (const cam of cams) {
          env.frame.camera.setPose(cam.pose()); // the camera moves between the two picks
          const r = await env.picker.request({ x: 640, y: 360, ...SIZE });
          ctx.assert(r.hit, 'nothing was picked');
          got.push(r.position);
        }
        ctx.assert(dist(got[0], want[0]) < MM && dist(got[1], want[1]) < MM, `the points are ${(dist(got[0], want[0]) / MM).toFixed(2)} and ${(dist(got[1], want[1]) / MM).toFixed(2)} mm from where the rays meet the ground`);
        const measured = dist(got[0], got[1]);
        ctx.assert(Math.abs(measured - truth) < MM, `the edge measures ${measured} m, ${((measured - truth) / MM).toFixed(2)} mm from ${truth} m`);
      } finally { env.done(); }
    },
  },
  {
    name: 'pick: on an odd, non-square target the node picked at an off-centre pixel is the one whose colour the drawn picture has at that pixel (read back from the picture, not worked out)',
    break: 'pick-y-flipped',
    rule: async (ctx) => {
      const size = { width: 97, height: 53 };
      const env = await open(ctx, quadrants(), { ...size });
      try {
        const f = env.frame;
        const cam = cameraAt([0, 10, 0], 0, -Math.PI / 2); // straight down at the meeting point of the four rectangles
        f.camera.setPose(cam.pose());
        f.renderFrame();
        const picture = await readPixels(env.device, env.target.texture, size.width, size.height);
        const seen = new Set();
        const spots = [[10, 5], [30, 9], [70, 6], [90, 12], [15, 22], [60, 20], [12, 40], [35, 47], [70, 36], [88, 50], [20, 31], [80, 30], [5, 51], [91, 3]];
        for (const [px, py] of spots) {
          const drawn = colourOf(pixel(picture, size.width, px, py));
          ctx.assert(drawn !== '', `pixel (${px}, ${py}): the picture has no colour there (${pixel(picture, size.width, px, py)})`);
          const r = await env.picker.request({ x: px + 0.3, y: py + 0.6 });
          ctx.assert(r.hit, `pixel (${px}, ${py}): nothing was picked`);
          // the point is where the ray through the pixel meets the ground (the helper repeats the break of the pick view, so this alone does not see it)
          const want = onPlane(cam.eye, through(cam, size, px + 0.5, py + 0.5), 0);
          ctx.assert(dist(r.position, want) < MM, `pixel (${px}, ${py}): the point is ${(dist(r.position, want) / MM).toFixed(2)} mm from where the ray meets the ground`);
          ctx.eq(r.name, drawn, `pixel (${px}, ${py}): the node picked, against the colour the picture shows at (${px}, ${py})`);
          ctx.eq(r.pixel.y, py, 'the pixel row that held the click');
          seen.add(drawn);
        }
        ctx.eq([...seen].sort().join(' '), 'blue green red yellow', 'the pixels checked cover all four colours');
      } finally { env.done(); }
    },
  },
  {
    name: 'pick: with a camera whose near plane is 0.03 and whose field of view is 40 degrees (not the defaults), the point and the distance are right to 1 mm at an off-centre pixel, 20 km from the origin',
    break: 'pick-default-near',
    rule: async (ctx) => {
      const eye = [badEye(FAR[0] + 0.3), badEye(FAR[1] + 8), badEye(FAR[2] + 6)];
      const cam = cameraAt(eye, 0, -Math.atan2(8, 6));
      cam.setPose({ ...cam.pose(), near: 0.03, fovY: (40 * Math.PI) / 180 });
      ctx.eq(cam.near, 0.03, 'the camera\'s near plane');
      ctx.near(cam.fovY, (40 * Math.PI) / 180, 1e-12, 'the camera\'s field of view');
      const env = await open(ctx, farScene(0));
      try {
        env.frame.camera.setPose(cam.pose());
        for (const [px, py] of [[200, 150], [1000, 600], [640, 360], [300, 650], [1100, 100]]) {
          const want = onPlane(eye, through(cam, SIZE, px + 0.5, py + 0.5), FAR[1]);
          const r = await env.picker.request({ x: px, y: py, ...SIZE });
          ctx.assert(r.hit, `pixel (${px}, ${py}): nothing was picked`);
          ctx.assert(dist(r.position, want) < MM, `pixel (${px}, ${py}): the point is ${(dist(r.position, want) / MM).toFixed(2)} mm from where the ray meets the ground`);
          ctx.near(r.distance, dist(want, eye), MM, `pixel (${px}, ${py}): the distance from the eye`);
        }
      } finally { env.done(); }
    },
  },
  {
    name: 'pick: a hidden node is not picked (the one behind it is, and nothing is when that is hidden too), shown again it is; a pixel outside the picture or on the sky picks nothing',
    break: 'pick-sees-hidden',
    rule: async (ctx) => {
      const w = new GlbWriter();
      const ground = addMesh(w, quad(-20, 20, -20, 20, 0), { material: material(w, [0.4, 0.5, 0.4]) });
      const box = addMesh(w, boxData(), { material: material(w, [0.8, 0.2, 0.2]) });
      const nodes = { ground: w.node({ name: 'ground', mesh: ground }), box: w.node({ name: 'box', mesh: box, translation: [0, 0.5, 0] }) };
      w.scene([nodes.ground, nodes.box]);
      const env = await open(ctx, { bytes: w.build(), nodes });
      try {
        const f = env.frame;
        f.camera.setPose({ eye: [0, 6, 0], yaw: 0, pitch: -Math.PI / 2 }); // straight down at the box
        const at = (x = 32, y = 24) => env.picker.request({ x, y });
        const a = await at();
        ctx.eq(a.name, 'box', 'the box under the middle of the picture');
        ctx.near(a.position[1], 1, 1e-3, 'its top');
        f.setVisible(nodes.box, false);
        const b = await at();
        ctx.eq(b.name, 'ground', 'with the box hidden, the ground behind it');
        ctx.near(b.position[1], 0, 1e-3, 'the ground');
        f.setVisible(nodes.ground, false);
        const c = await at();
        ctx.eq(c.hit, false, 'with both hidden, nothing');
        f.setVisible(nodes.ground, true);
        f.setVisible(nodes.box, true);
        const d = await at();
        ctx.eq(d.name, 'box', 'shown again, the box is picked');
        f.camera.setPose({ eye: [0, 6, 0], yaw: 0, pitch: 0.3 }); // the sky
        ctx.eq((await at()).hit, false, 'nothing on the sky');
        f.camera.setPose({ eye: [0, 6, 0], yaw: 0, pitch: -Math.PI / 2 });
        ctx.eq((await at(-3, 24)).hit, false, 'a pixel left of the picture');
        ctx.eq((await at(32, 48)).hit, false, 'a pixel below the picture');
      } finally { env.done(); }
    },
  },
  {
    name: 'pick: pictures with occlusion on are pixel-identical with and without a pick on every frame of a walk through a closed street, and the occlusion history is the same',
    break: 'pick-shares-view-culler',
    rule: async (ctx) => {
      const street = streetScene();
      const a = await open(ctx, street, { width: 160, height: 90, occlusion: true });
      const b = await makeFrame(ctx, { width: 160, height: 90, occlusion: true });
      try {
        await openBytes(b.frame, street);
        let hidden = 0;
        let phase2 = 0;
        let hits = 0;
        for (let k = 0; k < 36; k++) {
          const eye = [0.4 * Math.sin(k * 0.3), 1.6, 80 - k * 4.4];
          for (const e of [a, b]) e.frame.camera.setPose({ eye, yaw: 0.12 * Math.sin(k * 0.45), pitch: -0.04 });
          a.frame.renderFrame();
          b.frame.renderFrame();
          const pa = await readPixels(a.device, a.target.texture, 160, 90);
          const pb = await readPixels(b.device, b.target.texture, 160, 90);
          ctx.assert(coverage(pb, 160, 90) > 500, `step ${k}: the picture is empty`);
          const d = diffPictures(pa, pb, 0);
          ctx.eq(d.pixels, 0, `step ${k}: ${d.pixels} pixels differ with picks running (largest difference ${d.max})`);
          const ra = await a.frame.culler.readBack();
          const rb = await b.frame.culler.readBack();
          ctx.eq(`${ra.phases[0].drawn} ${ra.phases[1].drawn} ${ra.visible} ${ra.inFrustum}`, `${rb.phases[0].drawn} ${rb.phases[1].drawn} ${rb.visible} ${rb.inFrustum}`,
            `step ${k}: work items drawn in phase 1 and 2, visible, in frustum (the history the picks must not touch)`);
          hidden += rb.inFrustum - rb.visible;
          phase2 += rb.phases[1].drawn;
          const r = await a.picker.request({ x: 80, y: 45 });
          if (r.hit) hits++;
          ctx.assert(r.hit && r.drawn >= 1 && r.drawn < 12, `step ${k}: the pick drew ${r.drawn} clusters (hit ${r.hit})`);
        }
        ctx.assert(hidden > 200, `the walls hid only ${hidden} work items over the walk: the test would prove little`);
        ctx.assert(phase2 > 20, `phase 2 drew only ${phase2} work items over the walk (things came into view)`);
        ctx.eq(hits, 36, 'every pick hit the street');
        ctx.eq(a.picker.stats().requests, 36, 'every step ran a pick');
      } finally { a.done(); b.done(); }
    },
  },
  {
    name: 'pick: a pick asked for while a ground probe is in flight is sent at once, and both answers are right',
    break: 'pick-waits-for-probe',
    rule: async (ctx) => {
      const w = new GlbWriter();
      const ground = addMesh(w, quad(-20, 20, -20, 20, 0), { material: material(w, [0.4, 0.5, 0.4]) });
      w.scene([w.node({ name: 'ground', mesh: ground })]);
      const env = await open(ctx, w.build());
      try {
        const f = env.frame;
        await f.ensureProbe();
        f.camera.setPose({ eye: [0, 5, 0], yaw: 0, pitch: -Math.PI / 2 });
        const probe = f.probe.request(f.scene, { x: 0, z: 0, top: 3, range: 1000 });
        const pick = env.picker.request({ x: 32, y: 24 });
        const both = f.probe.busy && env.picker.busy; // checked before either answer: both are on the GPU at once
        const [p, k] = await Promise.all([probe, pick]);
        ctx.assert(both, 'the probe and the pick were not on the GPU at the same time: one waited for the other');
        ctx.near(p.y, 0, 2e-3, 'the probe found the ground');
        ctx.eq(k.name, 'ground', 'the pick found the ground');
        ctx.near(k.position[1], 0, 1e-3, 'at height 0');
        // and the other way round: a probe asked for while a pick is in flight
        const pick2 = env.picker.request({ x: 32, y: 24 });
        const probe2 = f.probe.request(f.scene, { x: 0, z: 0, top: 3, range: 1000 });
        const [k2, p2] = await Promise.all([pick2, probe2]);
        ctx.eq(k2.name, 'ground', 'the pick that was first');
        ctx.near(p2.y, 0, 2e-3, 'the probe asked for during it');
      } finally { env.done(); }
    },
  },
  {
    name: 'pick: a pick in flight when the scene is replaced is dropped, never mapped onto the new scene\'s ids: a reload swap, then a file opened in place; the picks after them are right',
    break: 'pick-stale-ids',
    rule: async (ctx) => {
      // the same two rectangles in the other order: work item 0 is 'left' in the first file and 'right' in the second
      const one = pair(['left', 'right']);
      const two = pair(['right', 'left']);
      const env = await open(ctx, one);
      const gate = { current: null };
      const mapAsync = GPUBuffer.prototype.mapAsync;
      GPUBuffer.prototype.mapAsync = function held(...args) { // the answer of a pick is held back until the test lets it go
        if (this.label === 'pick readback' && gate.current) return gate.current.promise.then(() => mapAsync.apply(this, args));
        return mapAsync.apply(this, args);
      };
      try {
        const f = env.frame;
        f.camera.setPose({ eye: [-2.5, 8, 0], yaw: 0, pitch: -Math.PI / 2 }); // straight down over the left rectangle
        const asked = () => env.picker.request({ x: 32, y: 24 });
        const first = await asked();
        ctx.eq(first.name, 'left', 'the left rectangle before the reload');
        ctx.eq(first.work, 0, 'its work item');
        // a reload swap while the pick is on the GPU
        gate.current = deferred();
        const inFlight = asked();
        ctx.assert(env.picker.busy, 'the pick is on the GPU');
        const parsed = await parse(two.bytes);
        const staged = await f.stageReload(parsed.model, parsed.bin);
        await staged.commit();
        gate.current.resolve();
        const dropped = await inFlight;
        ctx.eq(dropped.stale, true, `the pick made for the old scene is answered as stale, not as ${dropped.name} (work item ${dropped.work})`);
        ctx.eq(dropped.hit, false, 'it names nothing');
        gate.current = null;
        const after = await asked();
        ctx.eq(after.name, 'left', 'the left rectangle after the swap, through the new scene\'s tables');
        ctx.eq(after.work, 1, 'its work item in the new file');
        ctx.eq(after.node, two.nodes.left, 'its node in the new file');
        // a file opened in place: the same scene object, new tables
        gate.current = deferred();
        const inFlight2 = asked();
        const again = await parse(one.bytes);
        await f.load(again.model, again.bin);
        gate.current.resolve();
        const dropped2 = await inFlight2;
        ctx.eq(dropped2.stale, true, `the pick made before a load in place is answered as stale, not as ${dropped2.name}`);
        gate.current = null;
        f.camera.setPose({ eye: [-2.5, 8, 0], yaw: 0, pitch: -Math.PI / 2 }); // a new file starts from its own start view
        const last = await asked();
        ctx.eq(last.work, 0, 'the work item after the load in place');
        ctx.eq(last.name, 'left', 'and its name');
        ctx.assert(env.picker.stats().stale >= 2, `the stale picks were counted: ${JSON.stringify(env.picker.stats())}`);
      } finally {
        GPUBuffer.prototype.mapAsync = mapAsync;
        env.done();
      }
    },
  },
  {
    name: 'pick: the answer names the node (key, name, path, extras), the primitive and its material, and the triangle in the primitive, also in the second and third cluster of a primitive',
    break: 'pick-triangle-ignores-cluster',
    rule: async (ctx) => {
      const w = new GlbWriter();
      const asphalt = material(w, [0.3, 0.3, 0.3], 'asphalt');
      const paint = material(w, [0.9, 0.9, 0.2], 'paint');
      const grid = gridData(13, 26); // 338 triangles: three clusters of at most 128
      const plate = quad(3, 5, -1, 1, 0.2);
      const acc = (d) => ({ POSITION: w.accessor(d.positions, 'VEC3', { min: d.min, max: d.max, target: 34962 }), indices: w.accessor(d.indices, 'SCALAR', { target: 34963 }) });
      const g = acc(grid);
      const p = acc(plate);
      const mesh = w.mesh([
        { attributes: { POSITION: g.POSITION }, indices: g.indices, material: asphalt },
        { attributes: { POSITION: p.POSITION }, indices: p.indices, material: paint },
      ]);
      const block = w.node({ name: 'block', mesh, extras: { id: 7, tags: ['a', 'b'] } });
      const site = w.node({ name: 'site', children: [block] });
      const box = w.node({ mesh: addMesh(w, boxData(), { material: material(w, [0.8, 0.2, 0.2], 'brick') }), translation: [-9, 1, 6], scale: [2, 2, 2] }); // no name
      w.scene([site, box]);
      const env = await open(ctx, { bytes: w.build(), nodes: { site, block, box } }, { width: 160, height: 90 });
      try {
        const f = env.frame;
        const eye = [0, 14, 0];
        const cam = cameraAt(eye, 0, -Math.PI / 2);
        f.camera.setPose(cam.pose());
        const size = { width: 160, height: 90 };
        const scene = f.scene;
        const keys = keyIndex(scene);
        let late = 0;
        let seen = 0;
        for (const [px, py] of [[80, 45], [20, 60], [100, 70], [140, 80], [60, 85], [120, 30], [30, 20], [90, 62], [50, 75], [75, 55]]) {
          const hit = onPlane(eye, through(cam, size, px + 0.5, py + 0.5), 0);
          const u = (hit[0] + 13) / 2;
          const v = (hit[2] + 13) / 2;
          const i = Math.floor(u);
          const j = Math.floor(v);
          const onPlate = hit[0] > 2.5 && hit[0] < 5.5 && Math.abs(hit[2]) < 1.5;
          const onBox = hit[0] > -10.5 && hit[0] < -7.5 && hit[2] > 4.5 && hit[2] < 7.5;
          if (Math.abs((u - i) - (v - j)) < 0.05 || onPlate || onBox) continue; // too near a diagonal, or under the plate or the box
          const want = 2 * (j * 13 + i) + ((v - j) >= (u - i) ? 0 : 1);
          const r = await env.picker.request({ x: px, y: py });
          ctx.assert(r.hit, `pixel (${px}, ${py}): nothing was picked`);
          ctx.eq(r.triangle, want, `pixel (${px}, ${py}): the triangle in the primitive (cell ${i}, ${j})`);
          ctx.eq(r.triangleInCluster, want % 128, `pixel (${px}, ${py}): the triangle in its cluster`);
          ctx.eq(r.name, 'block', 'the node');
          ctx.eq(r.material.name, 'asphalt', 'the material of the first primitive');
          ctx.eq(JSON.stringify(r.primitive), JSON.stringify({ mesh: 0, index: 0 }), 'the first primitive');
          ctx.near(r.position[1], 0, 1e-3, 'on the grid');
          if (want >= 128) late++;
          seen++;
        }
        ctx.assert(seen >= 5 && late >= 3, `${seen} pixels hit the grid, ${late} of them in the second or third cluster: the test would prove little`);
        // the plate: the second primitive of the same node, with its own material
        const plateHit = await env.picker.request({ x: 80 + 4 / (2 * 14 * Math.tan(Math.PI / 6) * 160 / 90) * 160, y: 45 });
        ctx.eq(plateHit.name, 'block', 'the node of the plate');
        ctx.eq(plateHit.material.name, 'paint', 'the material of the second primitive');
        ctx.eq(JSON.stringify(plateHit.primitive), JSON.stringify({ mesh: 0, index: 1 }), 'the second primitive');
        ctx.near(plateHit.position[1], 0.2, 1e-3, 'on the plate');
        ctx.assert(plateHit.triangle === 0 || plateHit.triangle === 1, `a triangle of the plate: ${plateHit.triangle}`);
        // the node: key, name, path, extras, slot, and the same key the selection uses
        const r = await env.picker.request({ x: 80, y: 62 });
        ctx.eq(r.node, block, 'the glTF node index');
        ctx.eq(r.slot, scene.nodeSlot[block], 'the slot in the nodes table');
        ctx.eq(r.key, 'site/block', 'the key');
        ctx.eq(r.key, nodeKey(scene.model, scene.graph, block), 'the key is the one nodeKey makes');
        ctx.eq(keys.get(r.key), block, 'the selection finds the node by the key the pick gave');
        ctx.eq(JSON.stringify(r.path), JSON.stringify(['site', 'block']), 'the path');
        ctx.eq(JSON.stringify(r.extras), JSON.stringify({ id: 7, tags: ['a', 'b'] }), 'the extras of the node');
        // the node without a name: the key counts its place among its siblings
        const boxCam = cameraAt([-9, 14, 6], 0, -Math.PI / 2);
        f.camera.setPose(boxCam.pose());
        const b = await env.picker.request({ x: 80, y: 45 });
        ctx.eq(b.node, box, 'the unnamed box');
        ctx.eq(b.key, '#1', 'the key of a node without a name');
        ctx.eq(b.name, '', 'its name');
        ctx.eq(b.material.name, 'brick', 'its material');
        ctx.eq(keys.get('#1'), box, 'the selection finds it');
        ctx.near(b.position[1], 2, 1e-3, 'the top of the box');
        ctx.assert(b.distance > 11.9 && b.distance < 12.1, `the distance to the top of the box (${b.distance})`);
      } finally { env.done(); }
    },
  },
  {
    name: 'pick: the exact point of a hit (the picked triangle read back, the f64 ray met with its plane, the node\'s f64 matrix) is right to 0.1 mm on a rotated node 20 km from the origin, with an f32 eye that is 1.7 mm out',
    break: 'pick-refine-ignores-matrix',
    rule: async (ctx) => {
      const env = await open(ctx, rotatedGrid(Uint16Array), { ...GRID_SIZE });
      try {
        const cam = rotatedGridCamera();
        env.frame.camera.setPose(cam.pose());
        let seen = 0;
        let worst = 0; // the largest miss of an f32 eye
        for (const [px, py] of SPOTS) {
          const want = onPlane(cam.eye, through(cam, GRID_SIZE, px + 0.5, py + 0.5), FAR[1]);
          const r = await env.picker.request({ x: px + 0.3, y: py + 0.6, ...GRID_SIZE });
          ctx.assert(r.hit, `pixel (${px}, ${py}): nothing was picked`);
          const tri = await env.picker.triangleOf(r);
          ctx.assert(tri !== null, `pixel (${px}, ${py}): the triangle could not be read back`);
          const exact = refineHit(tri, r.eye, r.direction);
          ctx.assert(exact !== null, `pixel (${px}, ${py}): the ray does not meet the plane of the triangle`);
          ctx.assert(dist(exact, want) < 1e-4, `pixel (${px}, ${py}): the exact point is ${(dist(exact, want) / MM).toFixed(3)} mm from where the ray meets the ground`);
          const f32 = refineHit(tri, r.eye.map(Math.fround), r.direction);
          worst = Math.max(worst, dist(f32, want));
          seen++;
        }
        ctx.assert(seen >= 8, `${seen} pixels were checked`);
        ctx.assert(worst > MM, `an f32 eye is out by only ${(worst / MM).toFixed(2)} mm at worst: the test could not tell`);
        ctx.eq((await env.picker.triangleOf({ hit: true })), null, 'an answer the picker did not make has no triangle');
        ctx.eq((await env.picker.triangleOf(await env.picker.request({ x: -5, y: 5, ...GRID_SIZE }))), null, 'nor has an answer that hit nothing');
      } finally { env.done(); }
    },
  },
  {
    name: 'pick: the picked triangle read back is the one that was hit, for 16-bit and 32-bit indices, in the second and third cluster, and an answer for a scene that was replaced has none',
    break: 'pick-refine-wrong-triangle',
    rule: async (ctx) => {
      for (const indexArray of [Uint16Array, Uint32Array]) {
        const env = await open(ctx, rotatedGrid(indexArray), { ...GRID_SIZE });
        try {
          const cam = rotatedGridCamera();
          env.frame.camera.setPose(cam.pose());
          const n = 13;
          const corner = (i, j) => [Math.fround((i / n - 0.5) * 26), 0, Math.fround((j / n - 0.5) * 26)];
          let late = 0;
          let seen = 0;
          let odd = 0;
          let last = null;
          for (const [px, py] of SPOTS) {
            const hit = onPlane(cam.eye, through(cam, GRID_SIZE, px + 0.5, py + 0.5), FAR[1]);
            const rx = hit[0] - FAR[0];
            const rz = hit[2] - FAR[2];
            const local = [Math.cos(GRID_TURN) * rx - Math.sin(GRID_TURN) * rz, 0, Math.sin(GRID_TURN) * rx + Math.cos(GRID_TURN) * rz]; // the point in the grid's own axes
            const u = (local[0] + 13) / 2;
            const v = (local[2] + 13) / 2;
            const i = Math.floor(u);
            const j = Math.floor(v);
            if (Math.abs((u - i) - (v - j)) < 0.05) continue; // too near a diagonal
            const second = (v - j) < (u - i); // triangles of a cell: (a, c, d) and (a, d, b)
            const want = (second ? [corner(i, j), corner(i + 1, j + 1), corner(i + 1, j)] : [corner(i, j), corner(i, j + 1), corner(i + 1, j + 1)]);
            const r = await env.picker.request({ x: px + 0.3, y: py + 0.6, ...GRID_SIZE });
            ctx.assert(r.hit, `${indexArray.name}, pixel (${px}, ${py}): nothing was picked`);
            const tri = await env.picker.triangleOf(r);
            ctx.assert(tri !== null, `${indexArray.name}, pixel (${px}, ${py}): the triangle could not be read back`);
            ctx.eq(JSON.stringify(tri.local), JSON.stringify(want), `${indexArray.name}, pixel (${px}, ${py}): the corners of the triangle (cell ${i}, ${j}, number ${r.triangle})`);
            ctx.near(tri.world[12], FAR[0], 1e-9, 'the matrix places the node at its translation');
            if (r.triangle >= 128) late++;
            if (r.triangle % 2 === 1) odd++;
            seen++;
            last = r;
          }
          ctx.assert(seen >= 8 && late >= 4 && odd >= 2, `${seen} pixels hit the grid, ${late} of them in the second or third cluster, ${odd} an odd triangle: the test would prove little`);
          // the scene is replaced: an answer made for the old one has no triangle
          const again = await parse(rotatedGrid(indexArray).bytes);
          await env.frame.load(again.model, again.bin);
          ctx.eq(await env.picker.triangleOf(last), null, 'the answer for the scene that was replaced');
        } finally { env.done(); }
      }
    },
  },
  {
    name: 'pick: the picked triangle read back lies under the point that was picked, for a strip, a fan, a list, 8-bit indices, interleaved positions, a mirrored node and a turned one',
    break: 'pick-refine-wrong-triangle',
    rule: async (ctx) => {
      const file = mixedScene();
      const env = await open(ctx, file);
      try {
        const f = env.frame;
        const { model, graph } = f.scene;
        for (const name of ['strip', 'fan', 'list', 'u8 quad', 'interleaved', 'wedge mirrored', 'box c']) {
          const box = meshNodeBox(model, graph, file.nodes[name]);
          const mid = [0, 1, 2].map((k) => (box.min[k] + box.max[k]) / 2);
          mid[0] += 0.16 * (box.max[0] - box.min[0]); // off the middle: the middle of a fan, a strip or a quad is on an edge or a missing wedge
          mid[1] += 0.12 * (box.max[1] - box.min[1]);
          const eye = [mid[0] + 2, mid[1] + 6, mid[2] + 8];
          const dir = mid.map((v, k) => v - eye[k]);
          const len = Math.hypot(...dir);
          f.camera.setPose({ eye, yaw: Math.atan2(-dir[0], -dir[2]), pitch: Math.asin(dir[1] / len) });
          const r = await env.picker.request({ x: 32, y: 24 });
          ctx.eq(r.name, name, `the node under the middle of the picture, looking at the middle of ${name}`);
          const tri = await env.picker.triangleOf(r);
          ctx.assert(tri !== null, `${name}: the triangle could not be read back`);
          const p = refineHit(tri, r.eye, r.direction);
          ctx.assert(p !== null && dist(p, r.position) < MM, `${name}: the exact point is ${p ? (dist(p, r.position) / MM).toFixed(3) : 'missing'} mm from the picked one`);
          // the point is inside the triangle (up to a millimetre): the same side of each edge, in world space
          const w = tri.local.map(([x, y, z]) => [0, 1, 2].map((k) => tri.world[k] * x + tri.world[4 + k] * y + tri.world[8 + k] * z + tri.world[12 + k]));
          const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
          const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
          const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
          const normal = cross(sub(w[1], w[0]), sub(w[2], w[0]));
          const nlen = Math.hypot(...normal);
          for (let e = 0; e < 3; e++) {
            const a = w[e];
            const b = w[(e + 1) % 3];
            const inside = dot(cross(sub(b, a), sub(p, a)), normal) / nlen / Math.hypot(...sub(b, a)); // the distance of the point from the edge's line, counted inside
            ctx.assert(inside > -MM, `${name}: the point is ${(-inside / MM).toFixed(2)} mm outside edge ${e} of the triangle read back (triangle ${r.triangle})`);
          }
        }
      } finally { env.done(); }
    },
  },
  {
    name: 'pick: the exact point is kept only inside the picked triangle (to 2 mm) or within 3 mm of the pick\'s own point: a ray that meets a face\'s plane far from the face, at a grazing angle, gives no point',
    break: 'refine-accepts-outside',
    rule: async (ctx) => {
      // the face is the square x 0 to 1, y -1 to 0 in the plane z = 0 (two triangles), 20 km out; the ray is 1 degree off vertical, so 1 mm along the plane is 57 mm along the ray
      const world = Float64Array.from([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, ...FAR, 1]);
      const tris = [{ local: [[0, 0, 0], [1, 0, 0], [0, -1, 0]], world }, { local: [[1, 0, 0], [1, -1, 0], [0, -1, 0]], world }];
      const dir = [0, -1, -Math.tan(Math.PI / 180)];
      const at = (x, y) => [FAR[0] + x, FAR[1] + y, FAR[2]]; // a point of the plane z = 0
      const from = (target) => target.map((v, k) => v - dir[k] * 10); // an eye 10 m away along the ray
      const hit = (target, pick = null) => refineHit(tris[0], from(target), dir, pick);
      const same = (a, b) => a !== null && dist(a, b) < 1e-6;
      ctx.assert(same(hit(at(0.3, -0.3)), at(0.3, -0.3)), 'a ray that meets the triangle gives that point');
      ctx.assert(same(hit(at(0.3, 0.0015)), at(0.3, 0.0015)), 'a ray that meets the plane 1.5 mm outside the triangle (past the edge y = 0) gives that point');
      ctx.assert(same(hit(at(0.3, -0.0015)), at(0.3, -0.0015)), 'a ray 1.5 mm inside gives that point');
      ctx.eq(hit(at(0.3, 0.005)), null, 'a ray that meets the plane 5 mm outside the triangle, and no pick point to compare with, gives none');
      ctx.eq(hit(at(0.3, 0.0286)), null, 'a ray that meets it 28.6 mm outside (the GPU\'s pixel was 0.5 mm from the edge, given to this face) gives none');
      ctx.eq(hit(at(0.3, 0.0286), at(0.3, 0.0286 - 0.0291)), null, 'the pick\'s own point 29 mm from it is no help');
      ctx.assert(same(hit(at(0.3, 0.005), at(0.3, 0.003)), at(0.3, 0.005)), 'but with the pick\'s own point 2 mm from it, outside by 5 mm, the point is kept');
      ctx.eq(hit(at(0.3, 0.005), at(0.3, 0.0005)), null, 'the pick\'s own point 4.5 mm from it: not kept');
      ctx.assert(same(refineHit(tris[1], from(at(0.9, -0.5)), dir), at(0.9, -0.5)), 'the other triangle of the face: a point inside it');
      ctx.eq(refineHit(tris[1], from(at(0.3, -0.2)), dir), null, 'a point of the plane that is inside the first triangle is outside the other one');
    },
  },
  {
    name: 'pick: refineHit gives no point when the ray is parallel to the plane of the triangle, or meets it behind the eye',
    break: 'pick-refine-skips-null-checks',
    rule: async (ctx) => {
      const world = Float64Array.from([1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, ...FAR, 1]);
      const tri = { local: [[0, 0, 0], [1, 0, 0], [0, 0, 1]], world }; // lies in the plane y = 0 (20 km up), x and z from 0 to 1
      const on = [FAR[0] + 0.25, FAR[1], FAR[2] + 0.25]; // a point of the triangle
      const above = [on[0], on[1] + 3, on[2]];
      const below = [on[0], on[1] - 3, on[2]];
      const got = refineHit(tri, above, [0, -1, 0]);
      ctx.assert(got !== null && dist(got, on) < 1e-9, `a ray down from above meets the triangle (${got})`);
      ctx.eq(refineHit(tri, above, [1, 0, 0]), null, 'a ray parallel to the plane');
      ctx.eq(refineHit(tri, above, [0.3, 0, -0.7]), null, 'a ray parallel to the plane, along another way');
      ctx.eq(refineHit(tri, above, [0, 1, 0]), null, 'a ray up, away from the plane: it meets it behind the eye');
      ctx.eq(refineHit(tri, below, [0, -1, 0]), null, 'a ray down from below the plane: behind the eye too');
      const up = refineHit(tri, below, [0, 1, 0]);
      ctx.assert(up !== null && dist(up, on) < 1e-9, 'and a ray up from below meets it');
    },
  },
  {
    name: 'pick: the picked triangle read back from positions that were converted (a sparse accessor, copied to the pool as plain floats) is the one that was hit, with its displaced corner',
    break: 'pick-refine-wrong-stride',
    rule: async (ctx) => {
      const w = new GlbWriter();
      const b = boxData();
      const moved = Float32Array.from([0.75, 0.5, 0.5]); // corner 7 (+x +y +z) is moved by a sparse accessor: the file's positions are not read in place
      const pos = w.sparseAccessor({ base: b.positions, type: 'VEC3', indices: [7], values: moved });
      const ind = w.accessor(b.indices, 'SCALAR', { target: 34963 });
      const mesh = w.mesh([{ attributes: { POSITION: pos }, indices: ind, material: material(w, [0.6, 0.5, 0.4]) }]);
      const node = w.node({ name: 'moved', mesh, translation: FAR, scale: [4, 4, 4] });
      w.scene([node]);
      const env = await open(ctx, { bytes: w.build(), nodes: { moved: node } }, { width: 64, height: 48 });
      try {
        const corner = (i) => (i === 7 ? Array.from(moved) : Array.from(b.positions.subarray(3 * i, 3 * i + 3)));
        let seen = 0;
        // looking down at the top of the box (y +0.5 of 4 m: 2 m above the middle), at several places of it
        for (const [fx, fy] of [[20, 14], [44, 14], [20, 34], [44, 34], [32, 24], [28, 18], [38, 30]]) {
          const cam = cameraAt([FAR[0], FAR[1] + 7, FAR[2]], 0, -Math.PI / 2);
          env.frame.camera.setPose(cam.pose());
          const r = await env.picker.request({ x: fx, y: fy, width: 64, height: 48 });
          if (!r.hit) continue;
          const tri = await env.picker.triangleOf(r);
          ctx.assert(tri !== null, `pixel (${fx}, ${fy}): the triangle could not be read back`);
          const want = [0, 1, 2].map((k) => corner(b.indices[3 * r.triangle + k]));
          ctx.eq(JSON.stringify(tri.local), JSON.stringify(want), `pixel (${fx}, ${fy}): the corners of triangle ${r.triangle}`);
          const point = refineHit(tri, r.eye, r.direction, r.position);
          ctx.assert(point !== null && dist(point, r.position) < 3 * MM, `pixel (${fx}, ${fy}): the exact point is ${point ? (dist(point, r.position) / MM).toFixed(2) : 'missing'} mm from the picked one`);
          seen++;
        }
        ctx.assert(seen >= 5, `${seen} pixels hit the box`);
      } finally { env.done(); }
    },
  },
  {
    name: 'pick: a file dropped while the picked triangle is being read back is not read from (no buffer is made after the scene was replaced; the read gives nothing), and the new file loads and picks',
    break: 'pick-readback-alive-late',
    rule: async (ctx) => {
      const boxFile = (name, size) => {
        const w = new GlbWriter();
        const mesh = addMesh(w, boxData(), { material: material(w, [0.6, 0.5, 0.4]) });
        const node = w.node({ name, mesh, scale: [size, size, size] });
        w.scene([node]);
        return { bytes: w.build(), nodes: { [name]: node } };
      };
      const env = await open(ctx, boxFile('first', 4), { width: 64, height: 48 });
      try {
        const above = { eye: [0, 10, 0], yaw: 0, pitch: -Math.PI / 2 };
        env.frame.camera.setPose(above);
        const r = await env.picker.request({ x: 32, y: 24, width: 64, height: 48 });
        ctx.assert(r.hit && r.name === 'first', 'the first file is picked');
        const second = await parse(boxFile('second', 6).bytes);
        const dev = env.picker.device;
        let made = 0;
        const create = dev.createBuffer;
        dev.createBuffer = function (desc) { if (desc && desc.label === 'pick triangle') made++; return create.call(this, desc); };
        let loading;
        let tri;
        try {
          const reading = env.picker.triangleOf(r); // the indices are being read back
          loading = env.frame.load(second.model, second.bin); // the file is dropped meanwhile: the scene is cleared before that read comes back
          tri = await reading;
        } finally { dev.createBuffer = create; } // the device's own (the frame counts the buffers it makes by wrapping it)
        await loading;
        ctx.eq(tri, null, 'the triangle of the old file, read while it was replaced');
        ctx.eq(made, 1, 'buffers made to read the triangle (the one for the indices; none for the corners after the scene was replaced)');
        env.frame.camera.setPose(above);
        const again = await env.picker.request({ x: 32, y: 24, width: 64, height: 48 });
        ctx.assert(again.hit && again.name === 'second', `the new file is picked (${again.name})`);
        ctx.assert((await env.picker.triangleOf(again)) !== null, 'and its triangle is read back');
      } finally { env.done(); }
    },
  },
  {
    name: 'pick: three picks asked for one after the other are answered in order, one at a time, each for the camera it was asked from',
    break: 'pick-uses-latest-camera',
    rule: async (ctx) => {
      const env = await open(ctx, farScene(0));
      try {
        const f = env.frame;
        const pitch = -Math.atan2(8, 6);
        const poses = [-6, 0, 7].map((dx) => cameraAt([FAR[0] + dx, FAR[1] + 8, FAR[2] + 6], 0, pitch));
        const want = poses.map((c) => onPlane(c.eye, through(c, SIZE, 640.5, 360.5), FAR[1]));
        const asked = poses.map((c) => { f.camera.setPose(c.pose()); return env.picker.request({ x: 640, y: 360, ...SIZE }); });
        ctx.eq(env.picker.waiting, 2, 'two of them wait their turn');
        f.camera.setPose(cameraAt([FAR[0] + 20, FAR[1] + 8, FAR[2] + 6], 0, pitch).pose()); // the camera moves on
        const results = await Promise.all(asked);
        results.forEach((r, i) => {
          ctx.assert(r.hit, `pick ${i}: nothing was picked`);
          ctx.assert(dist(r.position, want[i]) < MM, `pick ${i}: the point is ${(dist(r.position, want[i]) / MM).toFixed(1)} mm from where its own camera's ray meets the ground`);
        });
        ctx.assert(results[0].roundTripMs <= results[1].roundTripMs && results[1].roundTripMs <= results[2].roundTripMs, 'the answers came in the order the picks were asked for');
        ctx.eq(env.picker.stats().maxInFlight, 1, 'picks on the GPU at once');
        ctx.eq(env.picker.stats().dropped, 0, 'picks dropped: the queue had room');
      } finally { env.done(); }
    },
  },
  {
    name: 'pick: when the queue is full the oldest waiting picks are answered as dropped and the new ones wait (the latest wins, as hover wants); the picks that stay are answered in order, each for its own camera',
    break: 'pick-drops-newest',
    rule: async (ctx) => {
      const env = await open(ctx, farScene(0));
      try {
        const f = env.frame;
        const pitch = -Math.atan2(8, 6);
        const total = 1 + MAX_WAITING + 2; // one in flight, a full queue, and two more
        const poses = Array.from({ length: total }, (_, i) => cameraAt([FAR[0] - 8 + 2 * i, FAR[1] + 8, FAR[2] + 6], 0, pitch));
        const want = poses.map((c) => onPlane(c.eye, through(c, SIZE, 640.5, 360.5), FAR[1]));
        const asked = poses.map((c) => { f.camera.setPose(c.pose()); return env.picker.request({ x: 640, y: 360, ...SIZE }); });
        ctx.eq(env.picker.waiting, MAX_WAITING, 'the queue is full, not longer');
        const results = await Promise.all(asked);
        const dropped = results.map((r, i) => (r.dropped === true ? i : -1)).filter((i) => i >= 0);
        ctx.eq(JSON.stringify(dropped), JSON.stringify([1, 2]), 'the picks dropped: the two oldest of those that waited (the first was already on the GPU)');
        results.forEach((r, i) => {
          if (dropped.includes(i)) {
            ctx.eq(r.hit, false, `pick ${i}: a dropped pick names nothing`);
            ctx.eq(r.stale, true, `pick ${i}: and is marked stale`);
            return;
          }
          ctx.assert(r.hit, `pick ${i}: nothing was picked`);
          ctx.assert(dist(r.position, want[i]) < MM, `pick ${i}: the point is ${(dist(r.position, want[i]) / MM).toFixed(1)} mm from where its own camera's ray meets the ground`);
        });
        const times = results.filter((r) => !r.dropped).map((r) => r.roundTripMs);
        ctx.assert(times.every((t, i) => i === 0 || times[i - 1] <= t), 'the answers that stayed came in the order they were asked for');
        ctx.eq(env.picker.stats().dropped, 2, 'picks dropped, counted');
        ctx.eq(env.picker.stats().maxInFlight, 1, 'picks on the GPU at once');
      } finally { env.done(); }
    },
  },
  {
    name: 'pick: a picker disposed while its pipelines still compile frees everything it made, when they have compiled (no texture or buffer stays), and answers stale',
    break: 'pick-dispose-during-init-leaks',
    rule: async (ctx) => {
      const env = await makeFrame(ctx, { width: 64, height: 48 });
      try {
        await openBytes(env.frame, pair(['left', 'right']).bytes);
        const mem = env.frame.mem;
        const before = { buffers: mem.buffers, textures: mem.textures };
        const picker = new Picker(env.frame);
        const init = picker.init();
        ctx.assert(mem.buffers > before.buffers, 'the picker made buffers at once, before its pipelines compiled');
        picker.dispose(); // a page closed while the pipelines compile
        await init;
        // the Culler made for the picker frees itself when its own init ends: wait for that, at most a second
        const end = performance.now() + 1000;
        while ((mem.buffers !== before.buffers || mem.textures !== before.textures) && performance.now() < end) await new Promise((r) => setTimeout(r, 5));
        ctx.eq(mem.textures - before.textures, 0, 'textures left behind by the disposed picker');
        ctx.eq(mem.buffers - before.buffers, 0, 'buffers left behind by the disposed picker');
        ctx.eq(picker.ready, false, 'a picker disposed during its init never becomes ready');
        ctx.eq((await picker.request({ x: 32, y: 24 })).stale, true, 'it answers stale');
      } finally { env.done(); }
    },
  },
  {
    name: 'pick: after the device is lost or the frame is disposed a pick is answered stale at once and nothing is encoded, and a pick in flight when the device is lost is answered stale, not described',
    break: 'pick-encodes-after-loss',
    rule: async (ctx) => {
      const env = await open(ctx, pair(['left', 'right']));
      const dev = env.device;
      let encoders = 0;
      dev.createCommandEncoder = function counted(desc) { // the picks of this test are the encoders labelled 'pick'
        if (desc && desc.label === 'pick') encoders++;
        return GPUDevice.prototype.createCommandEncoder.call(this, desc);
      };
      const gate = { current: null };
      const mapAsync = GPUBuffer.prototype.mapAsync;
      GPUBuffer.prototype.mapAsync = function held(...args) {
        if (this.label === 'pick readback' && gate.current) return gate.current.promise.then(() => mapAsync.apply(this, args));
        return mapAsync.apply(this, args);
      };
      let frameDisposed = false;
      try {
        const f = env.frame;
        f.camera.setPose({ eye: [-2.5, 8, 0], yaw: 0, pitch: -Math.PI / 2 });
        const ask = () => env.picker.request({ x: 32, y: 24 });
        ctx.eq((await ask()).name, 'left', 'a pick while all is well');
        ctx.eq(encoders, 1, 'picks encoded so far');
        // a pick on the GPU when the device is lost
        gate.current = deferred();
        const inFlight = ask();
        ctx.assert(env.picker.busy, 'the pick is on the GPU');
        f.deviceLost = true;
        gate.current.resolve();
        gate.current = null;
        const a = await inFlight;
        ctx.eq(a.stale, true, `the pick in flight when the device was lost is answered as stale, not as ${a.name}`);
        ctx.eq(a.hit, false, 'it names nothing');
        // picks asked for after the loss
        const before = encoders;
        const b = await ask();
        ctx.eq(b.stale, true, 'a pick asked for after the loss is answered stale');
        ctx.eq(b.hit, false, 'it names nothing');
        ctx.eq(encoders, before, 'picks encoded for a lost device');
        f.deviceLost = false;
        ctx.eq((await ask()).name, 'left', 'the picker works again once the frame says the device is there');
        // the frame is disposed: the picker may still be asked
        const sent = encoders;
        f.dispose();
        frameDisposed = true;
        const c = await ask();
        ctx.eq(c.stale, true, 'a pick asked for after the frame was disposed is answered stale');
        ctx.eq(encoders, sent, 'picks encoded after the frame was disposed');
      } finally {
        delete dev.createCommandEncoder;
        GPUBuffer.prototype.mapAsync = mapAsync;
        if (frameDisposed) { env.picker.dispose(); env.target.destroy(); } else env.done();
      }
    },
  },
  {
    name: 'pick: a mirrored box is picked on its outer top, the back face of a double-sided quad is picked, and the back face of a single-sided quad is not (the picture\'s cull modes)',
    break: 'pick-culls-backfaces',
    rule: async (ctx) => {
      const w = new GlbWriter();
      const flat = (x0, x1, z0, z1, y) => ({ ...quad(x0, x1, z0, z1, y), indices: new Uint16Array([0, 1, 2, 0, 2, 3]) }); // counter-clockwise seen from below: faces down
      const ground = addMesh(w, quad(-30, 30, -30, 30, 0), { material: material(w, [0.4, 0.5, 0.4]) });
      const box = addMesh(w, boxData(), { material: material(w, [0.8, 0.2, 0.2]) });
      const both = addMesh(w, flat(-1.5, 1.5, -1.5, 1.5, 3), { material: w.material({ doubleSided: true, pbrMetallicRoughness: { baseColorFactor: [0.2, 0.2, 0.8, 1], metallicFactor: 0 } }) });
      const one = addMesh(w, flat(4.5, 7.5, -1.5, 1.5, 3), { material: material(w, [0.8, 0.8, 0.2]) });
      const nodes = {
        ground: w.node({ name: 'ground', mesh: ground }),
        mirrored: w.node({ name: 'mirrored', mesh: box, translation: [-6, 0.5, 0], scale: [-1, 1, 1] }),
        both: w.node({ name: 'both', mesh: both }),
        one: w.node({ name: 'one', mesh: one }),
      };
      w.scene(Object.values(nodes));
      const size = { width: 256, height: 192 };
      const env = await open(ctx, { bytes: w.build(), nodes }, { ...size });
      try {
        const f = env.frame;
        ctx.eq(f.scene.graph.mirrored[nodes.mirrored], 1, 'the box is mirrored');
        const cam = cameraAt([0, 20, 0], 0, -Math.PI / 2);
        f.camera.setPose(cam.pose());
        const at = async (p) => { const [x, y] = pixelOf(cam, size, p); return env.picker.request({ x, y }); };
        const top = await at([-6, 1, 0]);
        ctx.eq(top.name, 'mirrored', 'the mirrored box under the middle of its top');
        ctx.near(top.position[1], 1, 1e-3, 'its outer top, not a face seen from inside');
        const back = await at([0, 3, 0]);
        ctx.eq(back.name, 'both', 'the double-sided quad seen from its back');
        ctx.near(back.position[1], 3, 1e-3, 'at its height');
        const culled = await at([6, 3, 0]);
        ctx.eq(culled.name, 'ground', 'the single-sided quad seen from its back is not there: the ground below it is');
        ctx.near(culled.position[1], 0, 1e-3, 'at the ground');
      } finally { env.done(); }
    },
  },
  {
    name: 'pick: a pick is encoded outside the frame, so it never writes into the frame\'s timing ring; it times itself with a ring of its own',
    break: 'pick-uses-frame-timing',
    rule: async (ctx) => {
      const ring = () => ({ begins: 0, resolves: 0, begin() { this.begins++; }, writes: () => undefined, resolve() { this.resolves++; }, collect() {}, latest: {} });
      const frameRing = ring();
      const own = ring();
      const env = await makeFrame(ctx, { width: 64, height: 48, extra: { timing: frameRing } });
      try {
        await openBytes(env.frame, pair(['left', 'right']).bytes);
        const picker = await createPicker(env.frame, { timing: own });
        try {
          env.frame.camera.setPose({ eye: [-2.5, 8, 0], yaw: 0, pitch: -Math.PI / 2 });
          env.frame.renderFrame();
          const begins = frameRing.begins;
          ctx.assert(begins >= 1, 'the frame timed its frame');
          for (let i = 0; i < 2; i++) ctx.eq((await picker.request({ x: 32, y: 24 })).name, 'left', 'the pick');
          ctx.eq(frameRing.begins, begins, 'frames the picks began in the frame\'s timing ring');
          ctx.eq(frameRing.resolves, begins, 'frames the picks resolved in the frame\'s timing ring');
          ctx.eq(own.begins, 2, 'the picks began in the picker\'s own ring');
          own.latest = { 'picker.cull': 0.25, 'picker.draw': 0.5 };
          ctx.near(picker.stats().gpuMs, 0.75, 1e-9, 'the GPU time the picker reports');
        } finally { picker.dispose(); }
      } finally { env.done(); }
    },
  },
  {
    name: 'selection: adding, removing, toggling, setting and clearing keys count one selection revision each time the set changes, never a visibility one; keys that are not in the file are ignored',
    break: 'selection-no-revision',
    rule: async (ctx) => {
      const env = await makeFrame(ctx, { width: 64, height: 48 });
      try {
        const f = env.frame;
        await openBytes(f, mixedScene().bytes);
        const sel = createSelection(f);
        const told = [];
        f.on('selection', (e) => told.push(e.revision));
        const rev = () => f.revisions.selection;
        const visibility = f.revisions.visibility;
        let r = rev();
        const bumps = (n, what) => { ctx.eq(rev() - r, n, `${what}: selection revisions`); ctx.eq(f.revisions.visibility, visibility, `${what}: visibility revisions`); r = rev(); };
        ctx.eq(sel.add('box a'), 1, 'one key added');
        bumps(1, 'add');
        ctx.eq(sel.add('box a'), 0, 'the same key again');
        bumps(0, 'add again');
        ctx.eq(sel.add('no such node'), 0, 'a key the file does not have');
        bumps(0, 'add an unknown key');
        ctx.eq(sel.add(['box b', 'wedge', 'nope']), 2, 'two of three keys added');
        bumps(1, 'add a list');
        ctx.eq(JSON.stringify(sel.keys()), JSON.stringify(['box a', 'box b', 'wedge']), 'the keys, in the order added');
        ctx.eq(sel.active, 'wedge', 'the active one is the last added');
        ctx.eq(sel.toggle('box b'), false, 'toggled off');
        bumps(1, 'toggle off');
        ctx.eq(sel.toggle('box b'), true, 'toggled on');
        bumps(1, 'toggle on');
        ctx.eq(sel.active, 'box b', 'toggled on makes it the active one');
        ctx.eq(sel.remove(['wedge', 'wedge']), 1, 'one key removed');
        bumps(1, 'remove');
        ctx.eq(sel.remove('wedge'), 0, 'a key that is not in the set');
        bumps(0, 'remove what is not there');
        ctx.eq(sel.set(['ground', 'no such node']), true, 'set');
        bumps(1, 'set');
        ctx.eq(JSON.stringify(sel.keys()), JSON.stringify(['ground']), 'only the keys the file has');
        ctx.eq(sel.set(['ground']), false, 'set to the same');
        bumps(0, 'set to the same');
        ctx.eq(sel.clear(), true, 'clear');
        bumps(1, 'clear');
        ctx.eq(sel.clear(), false, 'clear when empty');
        bumps(0, 'clear when empty');
        ctx.eq(sel.size, 0, 'nothing is selected');
        ctx.eq(told.length, f.revisions.selection, 'the frame told its listeners of every change');
        sel.dispose();
      } finally { env.done(); }
    },
  },
  {
    name: 'selection: kept by key over a reload (the nodes behind the keys are found in the new version), and empty after a different file is opened',
    break: 'selection-lost-on-reload',
    rule: async (ctx) => {
      const env = await makeFrame(ctx, { width: 64, height: 48 });
      try {
        const f = env.frame;
        const one = named(['a', 'b', 'c']);
        const two = named(['c', 'a', 'd']);
        await openBytes(f, one.bytes);
        const sel = createSelection(f);
        sel.add(['a', 'b', 'c']);
        const reloaded = async (file) => { const p = await parse(file.bytes); await f.reload(p.model, p.bin); };
        const rev = f.revisions.selection;
        await reloaded(two);
        ctx.eq(JSON.stringify(sel.keys()), JSON.stringify(['a', 'c']), 'the keys the new version has, in their order');
        ctx.assert(f.revisions.selection > rev, 'the selection revision went up: a key dropped out');
        const resolved = sel.resolve();
        ctx.eq(JSON.stringify(resolved.nodes), JSON.stringify([two.nodes.a, two.nodes.c]), 'the nodes behind the keys, in the new version');
        ctx.eq(JSON.stringify(resolved.slots), JSON.stringify([f.scene.nodeSlot[two.nodes.a], f.scene.nodeSlot[two.nodes.c]]), 'and their slots');
        // a reload that changes nothing for the selection: the set is the same and no revision is counted
        const quiet = f.revisions.selection;
        await reloaded(two);
        ctx.eq(JSON.stringify(sel.keys()), JSON.stringify(['a', 'c']), 'the keys after a second reload');
        ctx.eq(f.revisions.selection, quiet, 'the selection revision after a reload that keeps every key');
        // a different file opened in place: no selection
        const p = await parse(one.bytes);
        await f.load(p.model, p.bin);
        ctx.eq(sel.size, 0, 'the selection after another file was opened');
        ctx.eq(JSON.stringify(sel.resolve().nodes), '[]', 'and nothing resolves');
        sel.add('b');
        ctx.eq(JSON.stringify(sel.keys()), JSON.stringify(['b']), 'the new file can be selected from');
        sel.dispose();
      } finally { env.done(); }
    },
  },
  {
    name: 'selection: a key the new version of the file no longer has drops out of the set, and cannot be added again',
    break: 'selection-keeps-gone-key',
    rule: async (ctx) => {
      const env = await makeFrame(ctx, { width: 64, height: 48 });
      try {
        const f = env.frame;
        await openBytes(f, named(['a', 'b']).bytes);
        const sel = createSelection(f);
        sel.add(['b']);
        const p = await parse(named(['a', 'c']).bytes);
        await f.reload(p.model, p.bin);
        ctx.eq(sel.has('b'), false, 'the key that is gone');
        ctx.eq(sel.size, 0, 'the set');
        ctx.eq(JSON.stringify(sel.resolve().keys), '[]', 'what resolves');
        ctx.eq(sel.add('b'), 0, 'a key that is gone is not added');
        ctx.eq(sel.add('c'), 1, 'a key of the new version is');
        sel.dispose();
      } finally { env.done(); }
    },
  },
  {
    name: 'selection: the keys made in one pass are the keys nodeKey makes, for every node of a file with duplicate names and nodes without names, and no two nodes share one',
    break: 'selection-key-ignores-duplicates',
    rule: async (ctx) => {
      const env = await makeFrame(ctx, { width: 64, height: 48 });
      try {
        const f = env.frame;
        await openBytes(f, awkwardNames());
        const scene = f.scene;
        const index = keyIndex(scene);
        ctx.eq(index.size, scene.graph.order.length, 'keys for nodes');
        for (const i of scene.graph.order) {
          const key = nodeKey(scene.model, scene.graph, i);
          ctx.eq(index.get(key), i, `the node of the key ${key}`);
        }
        ctx.eq(JSON.stringify([...index.keys()].sort()), JSON.stringify(['#2', 'g', 'g/#2', 'g/#3', 'g/#3/leaf', 'g/x[0]', 'g/x[1]', 'x[0]', 'x[1]'].sort()), 'the keys');
      } finally { env.done(); }
    },
  },
  {
    name: 'selection: names with a slash, brackets or a backslash give every node its own key, in the one-pass index as in nodeKey, so a click never selects the other node',
    break: 'nodekey-unescaped',
    rule: async (ctx) => {
      const env = await makeFrame(ctx, { width: 64, height: 48 });
      try {
        const f = env.frame;
        await openBytes(f, trickyNames());
        const scene = f.scene;
        const index = keyIndex(scene);
        ctx.eq(index.size, scene.graph.order.length, 'keys for nodes: no two nodes share one');
        for (const i of scene.graph.order) {
          const key = nodeKey(scene.model, scene.graph, i);
          ctx.eq(index.get(key), i, `the node of the key ${key}`);
        }
        const sel = createSelection(f);
        ctx.eq(sel.add('x[0]'), 1, 'the first of the two siblings called x');
        ctx.eq(sel.add('x\\[0\\]'), 1, 'the sibling called x[0] is another key');
        ctx.eq(JSON.stringify(sel.resolve().nodes.map((n) => scene.model.nodes[n].name)), JSON.stringify(['x', 'x[0]']), 'the two keys resolve to two different nodes');
        sel.dispose();
      } finally { env.done(); }
    },
  },
  {
    name: 'selection: a reload that falls back to loading in place (the old scene is emptied first) holds the keys at the reset and gives them back at the swap, the keys the new version lacks dropping out',
    break: 'selection-drops-held',
    rule: async (ctx) => {
      const env = await makeFrame(ctx, { width: 64, height: 48 });
      const device = env.device;
      const make = device.createBuffer;
      let sel = null;
      try {
        const f = env.frame;
        const mem = f.mem;
        const one = named(['a', 'b', 'c']);
        const two = named(['c', 'a', 'd']);
        await openBytes(f, one.bytes);
        f.renderFrame();
        await f.whenIdle();
        sel = createSelection(f);
        sel.add(['a', 'b', 'c']);
        // a GPU that has room for one more small buffer and not for a second scene's pool: the reload falls back to loading in place
        const budget = mem.bytes + 65536;
        let refused = 0;
        device.createBuffer = (desc) => {
          if (mem.bytes + desc.size > budget) { refused++; throw new RangeError('out of memory (the budget of this test)'); }
          return make.call(device, desc);
        };
        const rev = f.revisions.selection;
        const p = await parse(two.bytes);
        const staged = await f.stageReload(p.model, p.bin);
        ctx.assert(refused > 0, 'the budget refused a buffer: the new version did not fit beside the old one');
        ctx.eq(staged.fellBack, true, 'the reload fell back to loading in place');
        ctx.eq(sel.size, 0, 'the scene was emptied: nothing is selected until the swap');
        ctx.assert(f.revisions.selection > rev, 'the selection revision went up at the reset');
        ctx.eq(JSON.stringify(sel.resolve().nodes), '[]', 'and nothing resolves');
        await staged.commit();
        ctx.eq(JSON.stringify(sel.keys()), JSON.stringify(['a', 'c']), 'at the swap the keys come back, without the one the new version lacks');
        ctx.eq(JSON.stringify(sel.resolve().nodes), JSON.stringify([two.nodes.a, two.nodes.c]), 'the nodes behind the keys, in the new version');
        ctx.eq(sel.has('b'), false, 'the key that is gone stays gone');
      } finally {
        device.createBuffer = make;
        if (sel) sel.dispose();
        env.done();
      }
    },
  },
];
