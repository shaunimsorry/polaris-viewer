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

// The camera. Its position is f64 on the CPU; the GPU sees only a rotation-only
// view-projection (no translation) and the eye split into a float and a remainder, so
// shaders work with camera-relative positions (architecture note, section 7).
//
// Depth: reversed Z, depth32float, infinite far plane. clip.z = near, clip.w = distance along
// the view direction, so depth = near / distance: 1 at the near plane, towards 0 far away.
// Clear depth 0, compare "greater". `depthConvention()` is the one place that says so.
//
// Orbit camera (stage 1): a target point, a distance and two angles. The eye is
// target + distance * direction(azimuth, elevation). Up is +Y (glTF).

import { isBroken } from './testhooks.js';

export const DEFAULT_FOV_Y = 60 * Math.PI / 180;
export const DEFAULT_NEAR = 0.1;
const MAX_ELEVATION = 89 * Math.PI / 180;

const norm = (v) => { const l = Math.hypot(v[0], v[1], v[2]) || 1; return [v[0] / l, v[1] / l, v[2] / l]; };
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];

/** The depth buffer's convention: format, compare function and clear value. */
export function depthConvention() {
  if (isBroken('depth-not-reversed')) return { format: 'depth32float', compare: 'less', clear: 1, reversed: false };
  return { format: 'depth32float', compare: 'greater', clear: 0, reversed: true };
}

export class Camera {
  constructor() {
    this.target = [0, 0, 0];
    this.distance = 10;
    this.azimuth = Math.PI / 4;
    this.elevation = 35 * Math.PI / 180;
    this.fovY = DEFAULT_FOV_Y;
    this.near = DEFAULT_NEAR;
    this.revision = 0; // changes with every move; the frame loop uses it to see "the camera moved"
  }

  /** Unit vector from the target to the eye. */
  get eyeDirection() {
    const c = Math.cos(this.elevation);
    return [Math.sin(this.azimuth) * c, Math.sin(this.elevation), Math.cos(this.azimuth) * c];
  }

  /** The eye position (f64). */
  get eye() {
    const d = this.eyeDirection;
    return [this.target[0] + d[0] * this.distance, this.target[1] + d[1] * this.distance, this.target[2] + d[2] * this.distance];
  }

  get forward() { const d = this.eyeDirection; return [-d[0], -d[1], -d[2]]; }
  get right() { return norm(cross(this.forward, [0, 1, 0])); }
  get up() { return cross(this.right, this.forward); }

  touch() { this.revision++; }

  /** Turn around the target. Angles in radians. */
  orbit(dAzimuth, dElevation) {
    this.azimuth += dAzimuth;
    this.elevation = Math.max(-MAX_ELEVATION, Math.min(MAX_ELEVATION, this.elevation + dElevation));
    this.touch();
  }

  /** Move towards (factor < 1) or away from (factor > 1) the target. */
  zoom(factor) {
    this.distance = Math.max(this.near * 2, this.distance * factor);
    this.touch();
  }

  setView({ target, distance, azimuth, elevation, fovY, near }) {
    if (target) this.target = target.slice();
    if (distance !== undefined) this.distance = distance;
    if (azimuth !== undefined) this.azimuth = azimuth;
    if (elevation !== undefined) this.elevation = Math.max(-MAX_ELEVATION, Math.min(MAX_ELEVATION, elevation));
    if (fovY !== undefined) this.fovY = fovY;
    if (near !== undefined) this.near = near;
    this.touch();
  }

  /** Look from `eye` along `forward` (glTF camera: eye from the node, forward = -Z of its matrix); orbit target `distance` ahead. */
  setLookFrom(eye, forward, distance = 10) {
    const f = norm(forward);
    this.elevation = Math.asin(Math.max(-1, Math.min(1, -f[1])));
    this.azimuth = Math.atan2(-f[0], -f[2]);
    this.distance = distance;
    this.target = [eye[0] + f[0] * distance, eye[1] + f[1] * distance, eye[2] + f[2] * distance];
    this.touch();
  }

  /**
   * The start view of a file (architecture note, section 10). A camera of the file wins and is
   * the first in scene order; otherwise the core box is framed from azimuth 45 and elevation 35.
   * @param {{ cameras: object[], box: { min: number[], max: number[] } | null }} view
   * @param {number} aspect width / height
   */
  startView({ cameras, box }, aspect) {
    if (cameras && cameras.length > 0 && !isBroken('startview-ignores-camera')) {
      const c = cameras[0];
      this.setLookFrom(c.eye, c.forward, c.distance || 10);
      this.fovY = c.yfov;
      this.near = Math.max(c.znear, 0.01);
      return 'camera';
    }
    this.fovY = DEFAULT_FOV_Y;
    this.near = DEFAULT_NEAR;
    this.azimuth = Math.PI / 4;
    this.elevation = 35 * Math.PI / 180;
    if (!box) {
      this.target = [0, 0, 0];
      this.distance = 10;
      this.touch();
      return 'empty';
    }
    const centre = [0, 1, 2].map((c) => (box.min[c] + box.max[c]) / 2);
    const radius = Math.max(0.5 * Math.hypot(box.max[0] - box.min[0], box.max[1] - box.min[1], box.max[2] - box.min[2]), 0.1);
    const smallerFov = Math.min(this.fovY, 2 * Math.atan(Math.tan(this.fovY / 2) * aspect));
    this.target = centre;
    this.distance = radius / Math.sin(smallerFov / 2);
    this.touch();
    return 'box';
  }

  /** Column-major 4x4 rotation-only view-projection, reversed-Z with infinite far (or standard under the planted break). */
  projection(aspect) {
    const f = this.forward;
    const r = this.right;
    const u = this.up;
    const k = 1 / Math.tan(this.fovY / 2);
    const n = this.near;
    const reversed = depthConvention().reversed;
    const kx = isBroken('projection-aspect-swapped') ? k * aspect : k / aspect;
    // rows: x, y, z, w
    const rows = [
      [r[0] * kx, r[1] * kx, r[2] * kx, 0],
      [u[0] * k, u[1] * k, u[2] * k, 0],
      reversed ? [0, 0, 0, n] : [f[0], f[1], f[2], -n],
      [f[0], f[1], f[2], 0],
    ];
    const m = new Float32Array(16);
    for (let row = 0; row < 4; row++) for (let col = 0; col < 4; col++) m[col * 4 + row] = rows[row][col];
    return m;
  }

  /**
   * Five frustum planes (left, right, bottom, top, near) in camera-relative space, as
   * (nx, ny, nz, d): a point p is inside when dot(n, p) + d >= 0.
   */
  frustumPlanes(aspect) {
    const f = this.forward;
    const r = this.right;
    const u = this.up;
    const ty = Math.tan(this.fovY / 2);
    const tx = ty * aspect;
    const mix = (a, sa, b, sb) => norm([a[0] * sa + b[0] * sb, a[1] * sa + b[1] * sb, a[2] * sa + b[2] * sb]);
    const left = mix(f, tx, r, 1);
    const right = mix(f, tx, r, -1);
    const bottom = mix(f, ty, u, 1);
    const top = mix(f, ty, u, -1);
    if (isBroken('cull-plane-flipped')) for (let c = 0; c < 3; c++) left[c] = -left[c];
    const out = new Float32Array(20);
    [left, right, bottom, top].forEach((p, i) => out.set([p[0], p[1], p[2], 0], i * 4));
    out.set([f[0], f[1], f[2], -this.near], 16);
    return out;
  }
}

/** glTF cameras of a model as start-view records (position and forward from the node's world matrix), in scene order. */
export function fileCameras(model, graph) {
  const out = [];
  for (const i of graph.order) {
    const node = model.nodes[i];
    if (node.camera < 0) continue;
    const cam = model.cameras[node.camera];
    if (cam.type !== 'perspective') continue;
    const m = graph.world.subarray(16 * i, 16 * i + 16);
    out.push({
      name: cam.name,
      eye: [m[12], m[13], m[14]],
      forward: [-m[8], -m[9], -m[10]],
      yfov: cam.perspective.yfov,
      znear: cam.perspective.znear,
    });
  }
  return out;
}

export const DEFAULT_LOOK = Object.freeze({
  sunDirection: norm([-0.45, 0.75, -0.48]), // toward the sun, glTF axes
  sunLux: 100000,
  skyColour: [0.72, 0.84, 1.0],
  skyLux: 15000,
  ev100: 15,
});

/** exposure = 1 / (1.2 * 2^EV100) (architecture note, section 6) */
export const exposureOf = (ev100) => 1 / (1.2 * 2 ** (isBroken('look-exposure-wrong') ? ev100 + 1 : ev100));

/** The colour the sky shows behind the scene, as the output transform makes it (sRGB 0..1). */
export function backgroundColour(look) {
  const e = exposureOf(look.ev100);
  const enc = (c) => {
    const v = Math.max(0, Math.min(1, c));
    return v <= 0.0031308 ? 12.92 * v : 1.055 * v ** (1 / 2.4) - 0.055;
  };
  return look.skyColour.map((c) => enc(c * look.skyLux / Math.PI * e));
}

export const FRAME_UNIFORM_BYTES = 256;

/**
 * Fill the "frame" uniform (layout of `Frame` in scene.wgsl).
 * @param {{ numWork: number, numWorkgroups: number, listCap: number, flags: number }} cull
 */
export function packFrame(camera, look, size, cull, out = new ArrayBuffer(FRAME_UNIFORM_BYTES)) {
  const f32 = new Float32Array(out);
  const u32 = new Uint32Array(out);
  const aspect = size.width / size.height;
  f32.set(camera.projection(aspect), 0);
  const eye = camera.eye;
  const hi = eye.map(Math.fround);
  f32.set([hi[0], hi[1], hi[2], camera.near], 16);
  f32.set([eye[0] - hi[0], eye[1] - hi[1], eye[2] - hi[2], 0], 20);
  f32.set(camera.frustumPlanes(aspect), 24);
  f32.set([look.sunDirection[0], look.sunDirection[1], look.sunDirection[2], look.sunLux], 44);
  f32.set([look.skyColour[0], look.skyColour[1], look.skyColour[2], look.skyLux], 48);
  f32.set([exposureOf(look.ev100), 0, 0, 0], 52);
  f32.set([size.width, size.height, 0, 0], 56);
  u32.set([cull.numWork, cull.numWorkgroups, cull.listCap, cull.flags], 60);
  return out;
}
