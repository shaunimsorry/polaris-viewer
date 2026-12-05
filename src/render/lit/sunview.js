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

// The sun's view for the shadow cascades (view modes design, section 3.4). Browser-free: plain numbers in doubles, no GPU.
//
// A shadow map is an orthographic view along the sun's rays. `sunBasis` gives its axes (right, up, forward = the way the light travels). A
// `SunView` is one map's box: a square of side 2 * half in the light's xy plane, and a depth range along the light that covers the part of the scene's
// box that stands in the column of that square (`columnSpan`), so that a caster that stands anywhere towards the sun of what the box holds still casts.
// The light's eye (`origin`, in doubles) is the centre of the box on the plane that holds the nearest point of that part to the sun, so every depth in
// the map is 0 (at the eye) to `range` metres along the rays.
//
// The fit is stable (no shimmering): a cascade's box is a square of the same side whatever way the camera turns (it holds a sphere, not a frustum),
// and its centre is snapped to a whole texel of a grid fixed in world space (`fitCascade`), so a point of the world falls in the same texel of the map
// from one redraw to the next. The camera is kept out of the matrices: the lookup adds `eye - origin`, taken in doubles here, to the camera-relative
// position of the point it shades (`SunView.uniform`), so the maps stay right while a cached cascade is used with the camera moved inside its margin.

import { isBroken } from '../../core/testhooks.js';

/** The half sizes (metres) a cascade is needed for: C0, C1 and C2 (design 3.4). A point farther from the eye than the last is in the static map only. */
export const CASCADE_NEEDED = Object.freeze([5, 30, 150]);

/** A cascade renders a box of this many times its needed half size, so the camera can move by half of that size (the margin) before it is drawn again. */
export const CASCADE_FIT = 1.5;

const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const scale = (a, k) => [a[0] * k, a[1] * k, a[2] * k];
const unit = (v) => { const l = Math.hypot(v[0], v[1], v[2]) || 1; return [v[0] / l, v[1] / l, v[2] / l]; };

/**
 * The axes of the light's view for the unit vector `sun` toward the sun: `forward` is the way the light travels (-sun), `right` and `up` span the plane
 * of the map, with right x up = -forward (a camera that looks along `forward`). `up` is the nearest to the world's up; straight down or up the
 * view has no such axis and takes -Z.
 * @param {ArrayLike<number>} sun
 * @returns {{ right: number[], up: number[], forward: number[] }}
 */
export function sunBasis(sun) {
  const s = unit([sun[0], sun[1], sun[2]]);
  const forward = scale(s, -1);
  const reference = Math.abs(forward[1]) < 0.9999 ? [0, 1, 0] : [0, 0, -1];
  const right = unit(cross(forward, reference));
  const up = cross(s, right); // (-forward) x right: right x up = -forward
  return { right, up, forward };
}

/** The range of `dot(forward, p)` over the box `{ min, max }`: `{ lo, hi }`. */
export function depthSpan(box, basis) {
  let lo = Infinity;
  let hi = -Infinity;
  for (let k = 0; k < 8; k++) {
    const d = dot(basis.forward, [k & 1 ? box.max[0] : box.min[0], k & 2 ? box.max[1] : box.min[1], k & 4 ? box.max[2] : box.min[2]]);
    if (d < lo) lo = d;
    if (d > hi) hi = d;
  }
  return { lo, hi };
}

/** The range of `dot(axis, p)` over the box. */
function extent(box, axis) {
  let lo = Infinity;
  let hi = -Infinity;
  for (let k = 0; k < 8; k++) {
    const d = dot(axis, [k & 1 ? box.max[0] : box.min[0], k & 2 ? box.max[1] : box.min[1], k & 4 ? box.max[2] : box.min[2]]);
    if (d < lo) lo = d;
    if (d > hi) hi = d;
  }
  return { lo, hi };
}

/**
 * One shadow map's view: the box of the light's plane, centred on (cx, cy) in the axes of `basis` (distances from the world's origin along `right` and
 * `up`), half a side `half`, and the depth range `[lo, lo + range]` along `forward`. `size` is the map's side in texels. It has the members that
 * `packFrame` (core/camera.js) asks of a camera, so a made Culler's frame uniform can be packed for it: `eye`, `near`, `projection()` and `frustumPlanes()`.
 */
export class SunView {
  constructor({ basis, cx, cy, half, lo, range, size }) {
    this.basis = basis;
    this.cx = cx;
    this.cy = cy;
    this.half = half;
    this.lo = lo;
    this.range = range;
    this.size = size;
    this.texel = (2 * half) / size;
    const { right, up, forward } = basis;
    /** The light's eye, in doubles. */
    this.eye = [0, 1, 2].map((k) => right[k] * cx + up[k] * cy + forward[k] * lo);
    this.near = 0;
  }

  /** The light's eye is the origin of the map's own space: depth 0 at the eye, `range` at the far end. */
  get origin() { return this.eye; }

  /** Rows (x, y, z, w) of the orthographic projection of a camera-relative point, as a column-major matrix: x and y in -1..1 over the box, z in 0..1 over the range, w 1. */
  projection() {
    const { right, up, forward } = this.basis;
    const rows = [
      [...right.map((v) => Math.fround(v / this.half)), 0],
      [...up.map((v) => Math.fround(v / this.half)), 0],
      [...forward.map((v) => Math.fround(v / this.range)), 0],
      [0, 0, 0, 1],
    ];
    const m = new Float32Array(16);
    for (let row = 0; row < 4; row++) for (let col = 0; col < 4; col++) m[col * 4 + row] = rows[row][col];
    return m;
  }

  /**
   * The five planes of the cull (nx, ny, nz, d; a point is inside when dot(n, p) + d >= 0, p relative to the eye): the four sides of the box, two texels
   * wider than the map, and the far end. There is no near plane: what stands towards the sun of the light's eye holds no part of the scene (the eye is
   * on the plane of the scene's nearest point in the column). A view of the camera in place of this one is a planted break (`shadow-cull-uses-view-frustum`, in shadows.js).
   */
  frustumPlanes() {
    const { right, up, forward } = this.basis;
    const h = this.half + 2 * this.texel;
    const out = new Float32Array(20);
    out.set([...right, h], 0);
    out.set([...scale(right, -1), h], 4);
    out.set([...up, h], 8);
    out.set([...scale(up, -1), h], 12);
    out.set([...scale(forward, -1), this.range], 16);
    return out;
  }

  /**
   * The five vec4 of a map in the lookup's uniform (`ShadowMap` in shadowlookup.wgsl) for a camera at `eye` (doubles): the texture coordinates of the
   * point `rel + off` (rel: camera-relative position) are `0.5 + ax.xyz . q` and `0.5 + ay.xyz . q`, its depth in 0..1 is `az.xyz . q`.
   * `distance` is the view distance up to which the map is used (0: no limit), `usable` whether it may be used at all.
   * @returns {number[]} 20 numbers
   */
  uniform(eye, distance, usable) {
    const o = this.eye;
    const off = isBroken('shadow-eye-offset-lost') ? [0, 0, 0] : [eye[0] - o[0], eye[1] - o[1], eye[2] - o[2]]; // planted break: the offset of the camera from the light's eye is not added
    const rows = this.projection(); // the same f32 rows as the depth pass has, so the two agree to the bit
    const row = (r, k) => rows[k * 4 + r];
    return [
      row(0, 0) * 0.5, row(0, 1) * 0.5, row(0, 2) * 0.5, 0.5,
      -row(1, 0) * 0.5, -row(1, 1) * 0.5, -row(1, 2) * 0.5, 0.5,
      row(2, 0), row(2, 1), row(2, 2), 0,
      off[0], off[1], off[2], usable ? 1 : 0,
      this.texel, this.half, this.range, distance,
    ];
  }

  /** The distance, along each axis of the map's plane, of `eye` from the centre of the box (doubles), in metres. */
  offsetOf(eye) {
    return [dot(this.basis.right, eye) - this.cx, dot(this.basis.up, eye) - this.cy];
  }

  /** Does the box hold the sphere of radius `needed` round `eye`, inside its sides? (A cascade is kept while it does, and drawn again when it does not.) */
  holds(eye, needed) {
    const [dx, dy] = this.offsetOf(eye);
    const margin = this.half - needed;
    return Math.abs(dx) <= margin && Math.abs(dy) <= margin;
  }
}

/**
 * The range of `dot(forward, p)` over the part of the box `{ min, max }` that stands in the column of the map (a prism along `forward` with the square of side
 * 2 * `half` round (cx, cy) as its section), or null when the column holds none of it. The extreme points of box and prism are the box's corners in the column,
 * its edges where they cross a side of the column, and the column's four edges (lines along `forward`) where they cross the box.
 */
export function columnSpan(box, basis, cx, cy, half) {
  const { right, up, forward } = basis;
  const inside = (p) => Math.abs(dot(right, p) - cx) <= half * (1 + 1e-9) && Math.abs(dot(up, p) - cy) <= half * (1 + 1e-9);
  let lo = Infinity;
  let hi = -Infinity;
  const take = (d) => { if (d < lo) lo = d; if (d > hi) hi = d; };
  const corner = (k) => [k & 1 ? box.max[0] : box.min[0], k & 2 ? box.max[1] : box.min[1], k & 4 ? box.max[2] : box.min[2]];
  for (let k = 0; k < 8; k++) if (inside(corner(k))) take(dot(forward, corner(k)));
  for (let k = 0; k < 8; k++) {
    for (let axis = 0; axis < 3; axis++) {
      if (k & (1 << axis)) continue; // each edge once: from the corner with this axis low to the one with it high
      const a = corner(k);
      const b = corner(k | (1 << axis));
      for (const [dir, centre] of [[right, cx], [up, cy]]) {
        for (const side of [-half, half]) {
          const da = dot(dir, a) - (centre + side);
          const db = dot(dir, b) - (centre + side);
          if (da * db >= 0) continue;
          const t = da / (da - db);
          const p = [a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1]), a[2] + t * (b[2] - a[2])];
          if (inside(p)) take(dot(forward, p));
        }
      }
    }
  }
  for (const sx of [-1, 1]) {
    for (const sy of [-1, 1]) {
      const p0 = [0, 1, 2].map((k) => right[k] * (cx + sx * half) + up[k] * (cy + sy * half)); // dot(forward, p0) = 0: the parameter t of the line is the depth
      let t0 = -Infinity;
      let t1 = Infinity;
      for (let k = 0; k < 3; k++) {
        if (Math.abs(forward[k]) < 1e-12) { if (p0[k] < box.min[k] || p0[k] > box.max[k]) t1 = -Infinity; continue; }
        const a = (box.min[k] - p0[k]) / forward[k];
        const b = (box.max[k] - p0[k]) / forward[k];
        t0 = Math.max(t0, Math.min(a, b));
        t1 = Math.min(t1, Math.max(a, b));
      }
      if (t0 <= t1) { take(t0); take(t1); }
    }
  }
  return lo <= hi ? { lo, hi } : null;
}

/** The depth range of a map whose square is (cx, cy, half) for the scene's box: the part of the box in its column (two texels wider than the square), or all of it when the column holds none. */
function spanFor(box, basis, cx, cy, half, texel) {
  const column = columnSpan(box, basis, cx, cy, half + 2 * texel) || depthSpan(box, basis);
  const pad = 1 + 1e-3 * (column.hi - column.lo);
  return { lo: column.lo - pad, range: column.hi - column.lo + 2 * pad };
}

/**
 * The view of a cascade needed for the sphere of radius `needed` round `eye`: a box of `fit * needed` half side, its centre snapped to the texel grid
 * (a grid of the world, fixed for a given sun) nearest to the eye, and the depth range of the part of the scene's `box` that stands in its column (a scene
 * that is kilometres wide and a few hundred metres high would else give a range of kilometres, and a depth precision of millimetres).
 * @param {{ right: number[], up: number[], forward: number[] }} basis
 * @param {number[]} eye camera position, doubles
 * @param {number} needed
 * @param {number} size texels of the map's side
 * @param {{ min: number[], max: number[] }} box the scene's whole box
 */
export function fitCascade(basis, eye, needed, size, box, fit = CASCADE_FIT) {
  const half = fit * needed;
  const texel = (2 * half) / size;
  const snap = (v) => (isBroken('shadow-origin-not-snapped') ? v : Math.round(v / texel) * texel); // planted break: the box follows the camera by any amount, and the shadow edges shimmer
  const cx = snap(dot(basis.right, eye));
  const cy = snap(dot(basis.up, eye));
  const { lo, range } = spanFor(box, basis, cx, cy, half, texel);
  return new SunView({ basis, cx, cy, half, lo, range, size });
}

/**
 * The view of the static map: a square that holds the projection of `core` (the scene's core box) on the light's plane, a twentieth wider on every side, and the depth
 * range of the part of the scene's `box` in its column. It stays where it is until the sun, the scene or the visibility changes.
 */
export function fitStatic(basis, core, size, box) {
  const ex = extent(core, basis.right);
  const ey = extent(core, basis.up);
  const half = Math.max(ex.hi - ex.lo, ey.hi - ey.lo, 2) * 0.5 * 1.05;
  const cx = (ex.lo + ex.hi) / 2;
  const cy = (ey.lo + ey.hi) / 2;
  const { lo, range } = spanFor(box, basis, cx, cy, half, (2 * half) / size);
  return new SunView({ basis, cx, cy, half, lo, range, size });
}
