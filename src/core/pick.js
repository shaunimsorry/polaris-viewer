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

// Picking: what is under a pixel, and where (architecture note section 9, view-modes design note section 6.1).
//
// A pick is the core's id and depth pass (`IdPass`, src/core/probe.js) looking through one pixel of the view: a pick
// matrix scales and shifts clip space so that the pixel fills a 1 x 1 target, and the four planes through the pixel's edges
// (plus the near plane) make the cull keep a handful of clusters whatever the size of the scene. The pass has a Culler
// of its own (`frame.makeCuller({ role: 'picker', occlusion: false })`, which follows the reload swap) and a frame
// uniform of its own, so a pick never touches the view's occlusion history or a ground probe in flight, and nothing in a
// view mode changes what is picked (the pass knows no mode). The answer is read back with `mapAsync`: the frame loop never
// waits, and at most one pick is in flight (the next waits its turn, at most `MAX_WAITING` of them; when the queue is full the
// oldest waiting pick is answered `{ hit: false, stale: true, dropped: true }` and the new one waits: the latest wins, as hover wants).
//
// The answer maps the ids through the tables of the scene the pick was made for: work item -> item -> node slot -> node
// (key, name, path, extras), item -> primitive -> material, cluster -> triangle. A pick that is still in flight when the
// scene is replaced (a reload swap, a load into the scene shown, a reset) is dropped (`stale: true`), never mapped onto the
// new scene's ids.
//
// The hit position is eye + ray * distance in f64: the ray goes through the centre of the pixel, the distance along the
// view is near / depth (reversed Z). The eye is the camera's f64 eye, so the point is exact for geometry far from the origin
// (the GPU works camera-relative, with the eye split in two floats; an f32 eye alone would be up to 1 mm out on each axis at 20 km).
//
//   const picker = await createPicker(frame, { timing });   // timing: a ring over ['picker.cull', 'picker.draw'], or none
//   const r = await picker.request({ x, y });                // pixel of the picture; { hit, key, name, position, ... }
//
// A point that is measured is refined in f64 (`picker.triangleOf(answer)` and `refineHit`): the depth buffer is f32 and the GPU's world
// positions are f32 too (up to 2 mm out at 20 km), so a caller that wants the exact point reads back the three local positions of the picked
// triangle (the numbers the file holds, from the pool) and meets the f64 ray through the pixel with the plane of that triangle, placed by the
// node's f64 world matrix.
//
// x and y are pixels of the TARGET (`frame.size`: device pixels, not CSS pixels), counted from its top left corner; the pixel that
// holds (x, y) is picked (floor), at its centre. From a mouse event the caller scales by the size of the canvas on the page:
// `x = offsetX * canvas.width / rect.width`, `y = offsetY * canvas.height / rect.height` (rect = canvas.getBoundingClientRect()).
// Never pass CSS pixels as they are, and never scale by `devicePixelRatio` (the canvas size is rounded, so that is off by up to a
// pixel). `camera` and `width`, `height` default to the frame's.

import { Camera, DEFAULT_NEAR, FRAME_UNIFORM_BYTES, packFrame } from './camera.js';
import { IdPass, REVERSED_DEPTH } from './probe.js';
import { nodeKey } from './scenegraph.js';
import { isBroken } from './testhooks.js';

/** Picks that may wait behind the one in flight; one more is dropped. */
export const MAX_WAITING = 4;

const STAGE_IDS = 0; // the id texel: work item + 1, triangle + 1
const STAGE_DEPTH = 256; // the depth texel (copies of texels land on multiples of 256 apart, to be safe)
const STAGE_STATS = 512; // the cull's counters: in frustum, drawn in phase 1
const STAGE_BYTES = STAGE_STATS + 16;

const STALE = Object.freeze({ hit: false, stale: true });

/**
 * The view through one pixel, with the members `packFrame` asks of a camera (`eye`, `near`, `projection`,
 * `frustumPlanes`). The projection is the camera's, followed by the pick matrix: x' = W * (x - cx * w) and
 * y' = H * (y - cy * w) for the pixel's centre (cx, cy) in normalised device coordinates, so the pixel's edges land on
 * -1 and 1 and the pixel's centre on 0; z and w are the camera's (the depth is near / distance along the view, as in the picture).
 */
export class PickView {
  /**
   * @param {object} camera a Camera (its eye, yaw, pitch, fov and near; the caller keeps the pose it wants picked)
   * @param {{ width: number, height: number }} size the size of the picture, in pixels
   * @param {number} x @param {number} y pixel position in the picture; the pixel that holds it is the one picked
   */
  constructor(camera, size, x, y) {
    this.camera = camera;
    this.width = size.width;
    this.height = size.height;
    this.aspect = size.width / size.height;
    this.pixelX = Math.floor(x);
    this.pixelY = Math.floor(y);
    // the centre of the pixel in normalised device coordinates (x to the right, y up)
    // planted break: y counts from the bottom of the picture instead of the top (the test's own helper has to agree, so only a look at the picture sees it)
    const up = isBroken('pick-y-flipped') ? -1 : 1;
    this.ndcX = (2 * (this.pixelX + 0.5)) / this.width - 1;
    this.ndcY = up * (1 - (2 * (this.pixelY + 0.5)) / this.height);
    // planted break: the pick matrix is built for the pixel's top left corner instead of its centre, half a pixel out each way
    const half = isBroken('pick-matrix-half-pixel') ? 0 : 0.5;
    this.matrixX = (2 * (this.pixelX + half)) / this.width - 1;
    this.matrixY = up * (1 - (2 * (this.pixelY + half)) / this.height);
    this.eye = camera.eye.slice();
    this.near = camera.near;
    this._made = null;
  }

  /** The rows of the pick projection (f64), the planes through the pixel's edges, and the camera's near plane. */
  _build() {
    if (this._made) return this._made;
    const p = this.camera.projection(this.aspect); // column-major, rows x, y, z, w
    const row = (i) => [p[i], p[4 + i], p[8 + i], p[12 + i]];
    const [r0, r1, r2, r3] = [row(0), row(1), row(2), row(3)];
    const q0 = r0.map((v, k) => this.width * (v - this.matrixX * r3[k]));
    const q1 = r1.map((v, k) => this.height * (v - this.matrixY * r3[k]));
    const matrix = new Float32Array(16);
    [q0, q1, r2, r3].forEach((r, i) => { for (let col = 0; col < 4; col++) matrix[col * 4 + i] = r[col]; });
    // the sides of the 1 x 1 target are the planes w + x = 0, w - x = 0, w + y = 0, w - y = 0 of the new matrix; inside is dot(n, p) + d >= 0
    const planes = new Float32Array(20);
    const side = (a, b, sign, at) => {
      const v = [0, 1, 2, 3].map((k) => a[k] + sign * b[k]);
      const len = Math.hypot(v[0], v[1], v[2]) || 1;
      planes.set(v.map((c) => c / len), at);
    };
    side(r3, q0, 1, 0);
    side(r3, q0, -1, 4);
    side(r3, q1, 1, 8);
    side(r3, q1, -1, 12);
    planes.set(this.camera.frustumPlanes(this.aspect).subarray(16, 20), 16); // near
    this._made = { matrix, planes };
    return this._made;
  }

  projection() { return this._build().matrix; }

  frustumPlanes() { return this._build().planes; }

  /** The direction (not normalised: its part along the view direction is 1) of the ray through the centre of the pixel, camera-relative, f64. */
  ray() {
    const c = this.camera;
    const f = c.forward;
    const r = c.right;
    const u = c.up;
    const ty = Math.tan(c.fovY / 2);
    const tx = ty * this.aspect;
    return [0, 1, 2].map((k) => f[k] + this.ndcX * tx * r[k] + this.ndcY * ty * u[k]);
  }

  /** The distance along the view direction where the depth buffer says `depth` (reversed Z: near / depth), with the camera's own near plane. */
  along(depth) {
    const near = isBroken('pick-default-near') ? DEFAULT_NEAR : this.near; // planted break: the default near plane, not the camera's
    return near / depth;
  }

  /** The point the ray meets where the depth buffer says `depth`, f64. */
  pointAt(depth) {
    const along = this.along(depth);
    const d = this.ray();
    // planted break: the eye is rounded to f32 first (up to 1 mm out on each axis at 20 km)
    const eye = isBroken('pick-eye-f32') ? this.eye.map(Math.fround) : this.eye;
    return [0, 1, 2].map((k) => eye[k] + d[k] * along);
  }
}

/** A copy of the camera's pose, so that a pick that waits its turn is for the view it was asked for. */
function snapshotCamera(camera) {
  const c = new Camera();
  c.setPose(camera.pose());
  return c;
}

// ------------------------------------------------------------ the exact point of a hit

const ANSWERED = new WeakMap(); // an answer that hit -> { scene, revision }: the scene it was made for

/** How far outside the picked triangle (past each edge's line) a refined point may lie, in metres: the GPU's own surfaces are up to about 2 mm out at 20 km. */
export const REFINE_OUTSIDE = 0.002;
/** How far from the pick's own point (the GPU's) a refined point outside the triangle may still lie, in metres. */
export const REFINE_NEAR = 0.003;

/**
 * Where the ray from `eye` along `dir` meets the plane of a triangle, in f64. `tri` is what `Picker.triangleOf` gives: the three local
 * positions and the node's world matrix (column-major, f64). The corners are placed by the matrix and taken relative to the eye before
 * anything else is done with them, so nothing is lost to the size of the numbers.
 *
 * The point is kept only when it can be the one that was picked: inside the triangle (to `REFINE_OUTSIDE`, 2 mm, past each edge) or within
 * `REFINE_NEAR` (3 mm) of `pickPoint`. The GPU's surfaces are f32, so at 20 km a pixel a millimetre from an edge can be given to the face on the
 * other side of it; a face that the ray meets at a grazing angle would then put the point far away on its plane. Without `pickPoint` only the
 * first test is made.
 * @param {{ local: number[][], world: ArrayLike<number> }} tri
 * @param {number[]} eye @param {number[]} dir the direction of the ray (any length, not zero)
 * @param {number[] | null} [pickPoint] the point the pick itself gave (world, from the GPU)
 * @returns {number[] | null} the point, or null when the ray is parallel to the plane, meets it behind the eye or far from the triangle
 */
export function refineHit(tri, eye, dir, pickPoint = null) {
  const m = isBroken('pick-refine-ignores-matrix') ? [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1] : tri.world; // planted break: the corners are taken for world positions
  const rel = tri.local.map(([x, y, z]) => [0, 1, 2].map((k) => m[k] * x + m[4 + k] * y + m[8 + k] * z + m[12 + k] - eye[k]));
  const e1 = [0, 1, 2].map((k) => rel[1][k] - rel[0][k]);
  const e2 = [0, 1, 2].map((k) => rel[2][k] - rel[0][k]);
  const n = [e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0]];
  const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
  const nlen = Math.hypot(...n);
  const denom = dot(n, dir);
  const checks = !isBroken('pick-refine-skips-null-checks'); // planted break: a parallel ray, or a plane behind the eye, still gives a point
  if (checks && !(Math.abs(denom) > 1e-12 * nlen * Math.hypot(...dir))) return null;
  const t = dot(n, rel[0]) / denom;
  if (checks && !(t > 0)) return null;
  const q = dir.map((v) => v * t); // the point, from the eye
  if (!isBroken('refine-accepts-outside')) { // planted break: any meeting with the plane is taken
    let inside = Infinity; // the distance of the point from the nearest edge's line, counted positive inside the triangle
    for (let e = 0; e < 3; e++) {
      const a = rel[e];
      const ab = rel[(e + 1) % 3].map((v, k) => v - a[k]);
      inside = Math.min(inside, dot(cross(ab, q.map((v, k) => v - a[k])), n) / nlen / Math.hypot(...ab));
    }
    if (!(inside >= -REFINE_OUTSIDE)) {
      const off = pickPoint ? Math.hypot(eye[0] + q[0] - pickPoint[0], eye[1] + q[1] - pickPoint[1], eye[2] + q[2] - pickPoint[2]) : Infinity;
      if (!(off <= REFINE_NEAR)) return null;
    }
  }
  return [0, 1, 2].map((k) => eye[k] + q[k]);
}

// ---------------------------------------------------------------- ids to names

const LOOKUPS = new WeakMap(); // the node slot array of a loaded scene -> its lookups

/** What the answer needs of a scene, made once per load: node slot -> node, the first item of each node, the drawable primitives of each mesh. */
function lookupOf(scene) {
  let l = LOOKUPS.get(scene.nodeSlot);
  if (l) return l;
  const T = scene.tables;
  const slots = T.nodes.capacity;
  const slotNode = new Int32Array(slots).fill(-1);
  scene.nodeSlot.forEach((slot, node) => { if (slot >= 0) slotNode[slot] = node; });
  const firstItem = new Int32Array(slots).fill(-1);
  const itemCount = new Int32Array(slots);
  const info = scene.info;
  for (let i = info.firstItem; i < info.firstItem + info.items; i++) {
    const s = T.items.u32[i * 4];
    if (firstItem[s] < 0) firstItem[s] = i;
    itemCount[s]++;
  }
  l = { slotNode, firstItem, itemCount, drawable: new Map() };
  LOOKUPS.set(scene.nodeSlot, l);
  return l;
}

/** The names of the nodes from the scene root down to node `i` (what `nodeKey` joins). */
function pathOf(model, graph, i) {
  const out = [];
  for (let at = i; at >= 0; at = model.nodes[at].parent) {
    out.push(model.nodes[at].name);
    const parent = model.nodes[at].parent;
    if (parent < 0 || !graph.live[parent]) break;
  }
  return out.reverse();
}

/** The glTF primitive an item draws: a node's items are its mesh's drawable primitives in order. null when the count disagrees. */
function primitiveOf(scene, lookup, node, slot, item) {
  const mesh = scene.model.nodes[node].mesh;
  if (mesh < 0) return null;
  let list = lookup.drawable.get(mesh);
  if (!list) {
    list = [];
    scene.model.meshes[mesh].primitives.forEach((p, k) => { if (p.mode >= 4 && p.attributes.POSITION !== undefined && p.usableCount !== 0) list.push(k); });
    lookup.drawable.set(mesh, list);
  }
  const j = item - lookup.firstItem[slot];
  if (list.length !== lookup.itemCount[slot] || j < 0 || j >= list.length) return null;
  return { mesh, index: list[j] };
}

/**
 * Name what the id target held. `workPlus` and `trianglePlus` are the two words of the texel (both plus one); the depth is the
 * depth texel (reversed Z). `scene` is the scene the pick was made for.
 */
function describe(scene, view, workPlus, trianglePlus, depth) {
  const T = scene.tables;
  const model = scene.model;
  const work = workPlus - 1;
  const triangleInCluster = trianglePlus - 1;
  if (work < 0 || work >= scene.numWork) return { hit: false };
  const cluster = T.work.u32[work * 2];
  const item = T.work.u32[work * 2 + 1];
  const slot = T.items.u32[item * 4];
  const primSlot = T.items.u32[item * 4 + 1];
  const materialSlot = T.items.u32[item * 4 + 2];
  const lookup = lookupOf(scene);
  const node = lookup.slotNode[slot];
  if (node < 0) return { hit: false };
  // a cluster's first index says where in the primitive its triangles start
  const first = T.clusters.u32[cluster * 12 + 3];
  const triangle = (isBroken('pick-triangle-ignores-cluster') ? 0 : first / 3) + triangleInCluster; // planted break: the triangle is counted inside its cluster only
  const n = model.nodes[node];
  const primitive = primitiveOf(scene, lookup, node, slot, item);
  const materialIndex = primitive ? model.meshes[primitive.mesh].primitives[primitive.index].material : -2;
  const material = materialIndex >= 0 ? model.materials[materialIndex] : null;
  const position = view.pointAt(depth);
  const ray = view.ray();
  const along = view.along(depth);
  const length = Math.hypot(ray[0], ray[1], ray[2]);
  return {
    hit: true,
    stale: false,
    node, // the glTF node index
    slot, // its slot in the nodes table
    key: nodeKey(model, scene.graph, node),
    name: n.name,
    path: pathOf(model, scene.graph, node),
    extras: n.extras,
    item,
    work,
    cluster,
    primitive, // { mesh, index } in the glTF file, or null
    material: { index: materialIndex >= 0 ? materialIndex : -1, name: material ? material.name : '', slot: materialSlot },
    primSlot,
    triangle, // the triangle's number in its primitive
    triangleInCluster,
    depth,
    position, // f64 world position of the hit
    eye: view.eye.slice(),
    direction: ray.map((c) => c / length), // unit vector from the eye through the pixel
    distance: along * length, // from the eye to the hit
  };
}

// --------------------------------------------------------------------- picker

/**
 * The picker of a frame. Make it with `createPicker(frame)`.
 */
export class Picker {
  /**
   * @param {object} frame the Frame (src/core/frame.js)
   * @param {{ timing?: object | null }} [options] timing: a timestamp ring of its own over ['picker.cull', 'picker.draw'] (never `frame.timing`:
   *   a pick is encoded outside `renderFrame`, where that ring's slot is already resolved), or null
   */
  constructor(frame, { timing = null } = {}) {
    this.frame = frame;
    this.device = frame.device;
    // planted break: a pick writes into the frame's timing ring
    this.timing = isBroken('pick-uses-frame-timing') ? frame.timing : timing;
    this.ready = false;
    this.disposed = false;
    this.made = null;
    this.pass = null;
    this._waiting = [];
    this._running = false;
    this._submitted = false; // a pick is on the GPU and not answered
    this._flying = 0;
    this._counts = { requests: 0, answered: 0, stale: 0, dropped: 0, errors: 0, maxInFlight: 0 };
    this._last = null;
  }

  async init() {
    const frame = this.frame;
    const dev = this.device;
    // its own Culler, no occlusion: it follows the reload swap with the other Cullers made through the frame
    this.made = frame.makeCuller({ role: 'picker', occlusion: false });
    this.pass = new IdPass(dev, frame.shaders, { width: 1, height: 1, role: 'picker', depth: REVERSED_DEPTH, label: 'pick' });
    this.frameBuffer = dev.createBuffer({ label: 'pick frame uniform', size: FRAME_UNIFORM_BYTES, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.frameGroup = dev.createBindGroup({ layout: frame.frameLayout, entries: [{ binding: 0, resource: { buffer: this.frameBuffer } }] });
    this._uniform = new ArrayBuffer(FRAME_UNIFORM_BYTES);
    this.staging = dev.createBuffer({ label: 'pick readback', size: STAGE_BYTES, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
    await Promise.all([this.made.ready, this.pass.init(frame.scene, frame.frameLayout)]);
    if (this.disposed) {
      // `dispose()` ran while the pipelines compiled: the pass made its textures and buffers after that, and nothing else frees them
      if (!isBroken('pick-dispose-during-init-leaks')) this.pass.dispose(); // planted break: they stay
      return;
    }
    this.ready = true;
  }

  /** A pick is on the GPU and has not been answered. */
  get busy() { return this._submitted; }

  /** Picks waiting for the one in flight. */
  get waiting() { return this._waiting.length; }

  /** The numbers for the frame timer: GPU ms (cull plus draw) when the adapter times it, the last round trip, the clusters, the counts. */
  stats() {
    const t = this.timing ? this.timing.latest : null;
    const gpuMs = t && typeof t['picker.cull'] === 'number' && typeof t['picker.draw'] === 'number' ? t['picker.cull'] + t['picker.draw'] : null;
    return {
      ...this._counts,
      gpuMs,
      roundTripMs: this._last ? this._last.roundTripMs : null,
      clusters: this._last ? { inFrustum: this._last.inFrustum, drawn: this._last.drawn } : null,
    };
  }

  /**
   * Ask what is under pixel (x, y) of the picture. The pose of the camera is taken now: a pick that waits behind another is for
   * the view it was asked for. Never throws: the answer says what happened.
   * @param {{ x: number, y: number, camera?: object, width?: number, height?: number }} q
   * @returns {Promise<object>} `{ hit: true, node, slot, key, name, path, extras, item, work, primitive, material, triangle, depth,
   *   position, eye, direction, distance, roundTripMs, ... }`, `{ hit: false }` when nothing is drawn there (or the pixel is outside
   *   the picture, or no file is shown), `{ hit: false, stale: true }` when the scene was replaced meanwhile or the picker is gone
   */
  request({ x, y, camera, width, height } = {}) {
    const frame = this.frame;
    if (this.disposed || !this.ready || this._gone()) { this._counts.stale++; return Promise.resolve(STALE); } // nothing is encoded for a gone device or frame
    const source = camera || frame.camera;
    const job = {
      x, y,
      size: { width: width ?? frame.size.width, height: height ?? frame.size.height },
      // planted break: a pick that waits its turn takes the camera as it is then, not as it was when asked
      camera: isBroken('pick-uses-latest-camera') ? source : snapshotCamera(source),
      scene: frame.scene,
      revision: frame.revisions.scene,
      t0: performance.now(),
      resolve: null,
    };
    const promise = new Promise((resolve) => { job.resolve = resolve; });
    this._counts.requests++;
    if (this._waiting.length >= MAX_WAITING) {
      // the queue is full: the latest pick wins (hover), the oldest waiting one is answered as dropped. Planted break: the new pick is the one dropped.
      const gone = isBroken('pick-drops-newest') ? job : this._waiting.shift();
      this._counts.dropped++;
      gone.resolve({ hit: false, stale: true, dropped: true });
      if (gone === job) return promise;
    }
    this._waiting.push(job);
    this._pump();
    return promise;
  }

  _pump() {
    if (this._running || this.disposed || this._waiting.length === 0) return;
    this._running = true;
    this._run(this._waiting.shift());
  }

  /** The device is lost or the frame is disposed: nothing is encoded and no answer is described from a scene that is gone. */
  _gone() {
    const frame = this.frame;
    if (isBroken('pick-encodes-after-loss')) return false; // planted break: a pick is encoded and submitted for a device or frame that is gone
    return !!(frame.deviceLost || frame.disposed);
  }

  /** The scene the pick was made for is not the one shown (a swap, a load in place, a reset), or the frame is gone: its ids mean nothing now. */
  _isStale(job) {
    const frame = this.frame;
    if (this._gone()) return true;
    if (isBroken('pick-stale-ids')) return false; // planted break: the ids are mapped through whatever scene is shown when the answer comes
    return frame.scene !== job.scene || frame.revisions.scene !== job.revision || frame.loading;
  }

  async _run(job) {
    const frame = this.frame;
    let result = STALE;
    try {
      // planted break: a pick waits until the ground probe has its answer (as if they shared a pass)
      if (isBroken('pick-waits-for-probe')) while (frame.probe && frame.probe.busy) await new Promise((r) => setTimeout(r, 1));
      if (this.disposed || this._isStale(job)) { this._counts.stale++; return; }
      const culler = isBroken('pick-shares-view-culler') ? frame.culler : this.made.culler; // planted break: the view's Culler, with its history
      const scene = job.scene;
      if (!culler || !culler.buf || culler.numWork === 0 || !scene.info) { result = { hit: false, stale: false }; return; }
      const view = new PickView(job.camera, job.size, job.x, job.y);
      if (!(view.pixelX >= 0 && view.pixelX < view.width && view.pixelY >= 0 && view.pixelY < view.height)) { result = { hit: false, stale: false }; return; }
      this._submit(scene, culler, view);
      let all;
      try {
        await this.staging.mapAsync(GPUMapMode.READ);
        all = this.staging.getMappedRange().slice(0);
        this.staging.unmap();
      } catch (e) {
        if (!this.disposed) { this._counts.errors++; result = { hit: false, stale: false, error: (e && e.message) || String(e) }; }
        return;
      } finally {
        this._submitted = false;
        this._flying--;
      }
      if (this.disposed || this._isStale(job)) { this._counts.stale++; return; }
      const ids = new Uint32Array(all, STAGE_IDS, 2);
      const depth = new Float32Array(all, STAGE_DEPTH, 1)[0];
      const counters = new Uint32Array(all, STAGE_STATS, 4);
      const roundTripMs = performance.now() - job.t0;
      this._last = { roundTripMs, inFrustum: counters[0], drawn: counters[1] };
      const answerScene = isBroken('pick-stale-ids') ? frame.scene : scene; // planted break (with the check above): the new scene's tables read with the old scene's ids
      result = ids[0] > 0 && depth > 0 ? describe(answerScene, view, ids[0], ids[1], depth) : { hit: false, stale: false };
      if (result.hit) ANSWERED.set(result, { scene: answerScene, revision: job.revision });
      result.roundTripMs = roundTripMs;
      result.inFrustum = counters[0];
      result.drawn = counters[1];
      result.pixel = { x: view.pixelX, y: view.pixelY };
      this._counts.answered++;
    } catch (e) { // whatever went wrong, the next pick must go on and this one must be answered
      this._counts.errors++;
      result = { hit: false, stale: false, error: (e && e.message) || String(e) };
    } finally {
      this._running = false;
      job.resolve(result);
      this._pump();
    }
  }

  /** Cull through the pixel, draw the ids, copy the texel, depth and counters to the staging buffer, submit. */
  _submit(scene, culler, view) {
    const frame = this.frame;
    const dev = this.device;
    scene.flush(); // a node hidden a moment ago counts
    const info = culler.uniformInfo();
    if (isBroken('pick-sees-hidden')) info.flags |= 1 << 29; // planted break: the hidden flags are not looked at (cull.wgsl, scene.wgsl)
    packFrame(view, frame.look, { width: 1, height: 1 }, info, this._uniform);
    dev.queue.writeBuffer(this.frameBuffer, 0, this._uniform);
    const ctx = { scene, frameGroup: this.frameGroup };
    const enc = dev.createCommandEncoder({ label: 'pick' });
    if (this.timing) this.timing.begin();
    // planted break (pick-shares-view-culler): the view's Culler runs its two phases, and rewrites its history
    if (culler.twoPhase) { culler.encodeFirst(enc, ctx); culler.encodeSecond(enc, ctx); }
    else culler.encode(enc, { ...ctx, timing: this.timing });
    const timed = this.timing ? this.timing.writes('picker.draw', 'both') : undefined;
    this.pass.encode(enc, { scene, culler, frameGroup: this.frameGroup, timed });
    this.pass.copyIds(enc, this.staging, STAGE_IDS);
    this.pass.copyDepth(enc, this.staging, STAGE_DEPTH);
    enc.copyBufferToBuffer(culler.buf.stats, 0, this.staging, STAGE_STATS, 16);
    if (this.timing) this.timing.resolve(enc);
    dev.queue.submit([enc.finish()]);
    if (this.timing) this.timing.collect();
    this._submitted = true;
    this._flying++;
    this._counts.maxInFlight = Math.max(this._counts.maxInFlight, this._flying);
  }

  /**
   * The picked triangle's corners, for the exact point of a hit (`refineHit`): the three local positions as the pool holds them (f32, read back
   * from the GPU: the indices first, then the corners) and the node's world matrix (f64). Never throws.
   * @param {object} answer an answer of `request` that hit
   * @returns {Promise<{ local: number[][], world: Float64Array } | null>} null for an answer that did not hit, one made for a scene that is not
   *   the one shown now, or when the read fails
   */
  async triangleOf(answer) {
    const made = answer && ANSWERED.get(answer);
    const frame = this.frame;
    const alive = () => made && !this.disposed && !this._gone() && frame.scene === made.scene && frame.revisions.scene === made.revision && !frame.loading;
    if (!alive()) return null;
    const dev = this.device;
    const scene = made.scene;
    // `parts`: ranges of one pool page in words, `{ word, count }`; the words of all of them come back in one list
    const read = async (page, parts) => {
      if (!isBroken('pick-readback-alive-late') && !alive()) throw new Error('the scene changed'); // before a buffer is made, at every step: a file dropped meanwhile must not be read from (planted break: only the first step checks)
      const total = parts.reduce((n, p) => n + p.count, 0);
      const buf = dev.createBuffer({ label: 'pick triangle', size: total * 4, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
      try {
        const enc = dev.createCommandEncoder({ label: 'pick triangle' });
        let at = 0;
        for (const p of parts) { enc.copyBufferToBuffer(scene.pool.pages[page].buffer, p.word * 4, buf, at * 4, p.count * 4); at += p.count; }
        dev.queue.submit([enc.finish()]);
        await buf.mapAsync(GPUMapMode.READ);
        const words = new Uint32Array(buf.getMappedRange().slice(0));
        buf.unmap();
        return words;
      } finally { buf.destroy(); }
    };
    try {
      const u = scene.tables.prims.u32; // the prim record, as the shaders read it (scene.wgsl `Prim`)
      const at = answer.primSlot * 8;
      const posPage = u[at] & 0xffff;
      const idxPage = u[at] >>> 16;
      const posBase = u[at + 1]; // in words
      const posStride = isBroken('pick-refine-wrong-stride') ? 4 : u[at + 2]; // in words (planted break: the positions are taken to be vec4)
      const idxByte = u[at + 3];
      const kind = u[at + 5] & 3; // 0 no index, 1 u16, 2 u32
      const first = 3 * (isBroken('pick-refine-wrong-triangle') ? 0 : answer.triangle); // planted break: the first triangle of the primitive, not the one picked
      let vertex;
      if (kind === 0) vertex = [first, first + 1, first + 2];
      else if (kind === 2) vertex = Array.from(await read(idxPage, [{ word: (idxByte >> 2) + first, count: 3 }]));
      else {
        const byte = idxByte + first * 2;
        const w = await read(idxPage, [{ word: byte >> 2, count: 2 }]); // three 16-bit indices are 6 bytes, which lie in two words
        vertex = [0, 1, 2].map((k) => { const b = byte + 2 * k; return (w[(b >> 2) - (byte >> 2)] >>> ((b & 2) * 8)) & 0xffff; });
      }
      const words = await read(posPage, vertex.map((v) => ({ word: posBase + v * posStride, count: 3 })));
      if (!alive()) return null;
      const local = [0, 1, 2].map((i) => Array.from(new Float32Array(words.buffer, i * 12, 3)));
      return { local, world: Float64Array.from(scene.graph.world.subarray(16 * answer.node, 16 * answer.node + 16)) };
    } catch {
      return null;
    }
  }

  dispose() {
    if (this.disposed) return;
    this.disposed = true;
    this.ready = false;
    for (const job of this._waiting.splice(0)) job.resolve(STALE);
    for (const t of [this.staging, this.frameBuffer]) if (t) t.destroy();
    if (this.pass) this.pass.dispose();
    if (this.made) this.made.dispose();
  }
}

/**
 * Make the picker of `frame`: its pipelines compile and its Culler is made (for the scene shown and the one being built beside
 * it) before this resolves. Dispose it with the frame (`frame.dispose()` disposes its Cullers; `picker.dispose()` frees the rest).
 * @param {object} frame @param {{ timing?: object | null }} [options]
 * @returns {Promise<Picker>}
 */
export async function createPicker(frame, options) {
  const picker = new Picker(frame, options);
  await picker.init();
  return picker;
}
