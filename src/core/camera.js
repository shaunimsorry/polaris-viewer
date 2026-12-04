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
// The camera's truth is one state: the eye (f64), yaw, pitch, the vertical field of view and the
// near distance. There is no roll. Yaw 0 looks along -Z (the glTF camera's direction) and a
// positive yaw turns to the left; pitch is the angle above the horizon. Up is +Y (glTF).
// Orbiting and zooming are operations on that state (`orbitAround`, `dolly`: turn or move the
// eye around a pivot point), not a second kind of camera; the fly camera (src/core/flycam.js)
// changes the same state. `snapshot()` is the shape the public interface (architecture note,
// section 12) calls a Camera.
//
// Pitch. The user's own turning (mouse look, orbit drag) stops at MAX_PITCH, 89 degrees, so the
// view never lands on the pole by accident. The views of an axis (`VIEWS`, used by the fly camera's
// `viewFrom`) may set exactly +-90 degrees (`POLE_PITCH`): straight down for Top, straight up for
// Bottom. There the horizontal part of the view direction is zero, so the right axis comes from the
// yaw alone (right = (cos yaw, 0, -sin yaw)), and "up" on the screen is the way the yaw looks, flat.

import { isBroken } from './testhooks.js';
import { nodeKey } from './scenegraph.js';

export const DEFAULT_FOV_Y = 60 * Math.PI / 180;
export const DEFAULT_NEAR = 0.1;
/** The most the view may look up or down: 89 degrees (looking straight up or down has no yaw). */
export const MAX_PITCH = 89 * Math.PI / 180;
/** Straight up or down: only the views of an axis set it (`Camera.placeAround`). */
export const POLE_PITCH = Math.PI / 2;

/**
 * The views of an axis, in one table: the id, the name shown to people (a change of name is one edit
 * here; the ids are what the code and the keys use), the direction the camera looks along and the way
 * the top of the picture points, both in glTF axes (Y up, the camera of a file looks along -Z).
 *
 * The convention is Blender's, mapped into glTF space the way Blender's glTF exporter does with "+Y up":
 * x_gltf = x_blender, y_gltf = z_blender, z_gltf = -y_blender. Blender's Front looks along +Y (X to the
 * right, Z up), which is -Z in glTF; Right looks along -X; Top looks down with Y up on the screen, which is
 * -Z in glTF (X to the right in both); Bottom looks up with Y down on the screen (+Z in glTF); Back and Left
 * are the opposite sides of Front and Right.
 *
 *   id      forward (glTF)   up on screen (glTF)   yaw      pitch
 *   front   ( 0,  0, -1)     (0, 1,  0)            0        0
 *   back    ( 0,  0,  1)     (0, 1,  0)            pi       0
 *   right   (-1,  0,  0)     (0, 1,  0)            pi/2     0
 *   left    ( 1,  0,  0)     (0, 1,  0)            -pi/2    0
 *   top     ( 0, -1,  0)     (0, 0, -1)            0        -pi/2
 *   bottom  ( 0,  1,  0)     (0, 0,  1)            0        +pi/2
 */
export const VIEWS = Object.freeze({
  front: Object.freeze({ label: 'Front', forward: Object.freeze([0, 0, -1]), up: Object.freeze([0, 1, 0]) }),
  back: Object.freeze({ label: 'Back', forward: Object.freeze([0, 0, 1]), up: Object.freeze([0, 1, 0]) }),
  right: Object.freeze({ label: 'Right', forward: Object.freeze([-1, 0, 0]), up: Object.freeze([0, 1, 0]) }),
  left: Object.freeze({ label: 'Left', forward: Object.freeze([1, 0, 0]), up: Object.freeze([0, 1, 0]) }),
  top: Object.freeze({ label: 'Top', forward: Object.freeze([0, -1, 0]), up: Object.freeze([0, 0, -1]) }),
  bottom: Object.freeze({ label: 'Bottom', forward: Object.freeze([0, 1, 0]), up: Object.freeze([0, 0, 1]) }),
});

const norm = (v) => { const l = Math.hypot(v[0], v[1], v[2]) || 1; return [v[0] / l, v[1] / l, v[2] / l]; };
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];

/** The depth buffer's convention: format, compare function and clear value. */
export function depthConvention() {
  if (isBroken('depth-not-reversed')) return { format: 'depth32float', compare: 'less', clear: 1, reversed: false };
  return { format: 'depth32float', compare: 'greater', clear: 0, reversed: true };
}

/**
 * The yaw of a view along `f` (a unit vector). Looking straight up or down the horizontal part of `f` is
 * rounding noise and says nothing, so there the yaw comes from `up`, the camera's own up axis (the node's
 * Y column): the way the top of the picture points, taken flat, is the way the yaw looks.
 * Without `up` (or when `up` is straight up as well) the yaw comes from `f` alone.
 */
export function yawOf(f, up) {
  const flat = Math.hypot(f[0], f[2]);
  if (up && flat < Math.cos(MAX_PITCH) && !isBroken('camera-straight-down-yaw-from-noise')) { // planted break: the noise is used
    const s = f[1] < 0 ? 1 : -1; // looking down, the top of the picture is ahead on the ground; looking up, it is behind
    if (Math.hypot(up[0], up[2]) > 1e-6) return wrapYaw(Math.atan2(-s * up[0], -s * up[2]));
  }
  return wrapYaw(Math.atan2(-f[0], -f[2]));
}

/**
 * Pitch kept inside +-MAX_PITCH. `from`, the pitch before the turn, lets the user leave a pole view
 * (exactly +-90 degrees, set by a view of an axis) by turning back towards the horizon without a snap:
 * on its own side of the limit the pitch may not grow past `from`.
 */
export function clampPitch(pitch, from = 0) {
  if (isBroken('flycam-pitch-unclamped')) return pitch;
  const lo = from < -MAX_PITCH ? Math.max(from, -POLE_PITCH) : -MAX_PITCH; // a pole view's own side may be left, not gone deeper into
  const hi = from > MAX_PITCH ? Math.min(from, POLE_PITCH) : MAX_PITCH;
  return Math.max(lo, Math.min(hi, pitch));
}

/**
 * `clampPitch`, except that exactly straight up or down is kept: a pose read back (`pose()`) at Top or Bottom
 * is set back there by `setPose` and `setView`. Anything else past 89 degrees is still clamped.
 */
function keepPole(pitch) {
  if (Math.abs(pitch) === POLE_PITCH && !isBroken('setpose-drops-pole')) return pitch; // planted break: the pole is clamped to 89 degrees
  return clampPitch(pitch);
}

/** An angle brought into (-pi, pi]. */
export function wrapYaw(yaw) {
  const turn = 2 * Math.PI;
  let y = yaw % turn;
  if (y > Math.PI) y -= turn;
  else if (y <= -Math.PI) y += turn;
  return y;
}

/**
 * The camera angles of the view `id` of `VIEWS`: `{ yaw, pitch, label }`, pitch exactly +-pi/2 for Top and
 * Bottom. Throws for an id that is not in the table.
 */
export function viewAngles(id) {
  if (!Object.hasOwn(VIEWS, id)) throw new Error(`unknown view: ${id}`);
  // planted break: the front looks the wrong way along the axis, towards the viewer
  const v = id === 'front' && isBroken('view-front-axis-sign') ? VIEWS.back : VIEWS[id];
  const f = v.forward;
  const pitch = Math.asin(Math.max(-1, Math.min(1, f[1])));
  return { yaw: yawOf(f, v.up) + 0, pitch, label: VIEWS[id].label }; // + 0: no minus zero
}

export class Camera {
  constructor() {
    this.eye = [0, 0, 0]; // f64
    this.yaw = 0;
    this.pitch = 0;
    this.fovY = DEFAULT_FOV_Y;
    this.near = DEFAULT_NEAR;
    this.revision = 0; // changes with every move; the frame loop uses it to see "the camera moved"
    this.setView({ target: [0, 0, 0], distance: 10, azimuth: Math.PI / 4, elevation: 35 * Math.PI / 180 });
    this.revision = 0;
  }

  /** Whether the view is straight up or down (a view of an axis): the horizontal part of `forward` is exactly zero. */
  get atPole() { return Math.abs(this.pitch) >= POLE_PITCH; }

  /** The unit view direction. */
  get forward() {
    if (this.atPole) return [0, Math.sign(this.pitch), 0];
    const c = Math.cos(this.pitch);
    return [-Math.sin(this.yaw) * c, Math.sin(this.pitch), -Math.cos(this.yaw) * c];
  }

  /** The unit axis to the right of the picture, horizontal; from the yaw alone at a pole, where the cross product has nothing to go on. */
  get right() {
    if (this.atPole && !isBroken('camera-pole-basis-degenerate')) return [Math.cos(this.yaw), 0, -Math.sin(this.yaw)]; // planted break: the cross product of a vertical forward is zero
    return norm(cross(this.forward, [0, 1, 0]));
  }

  get up() { return cross(this.right, this.forward); }

  touch() { this.revision++; }

  /** The camera as the public interface shapes it (architecture note, section 12). */
  snapshot() {
    return { position: this.eye.slice(), forward: this.forward, up: this.up, fovY: this.fovY, near: this.near };
  }

  /** The state as a plain object (what `setPose` takes). */
  pose() {
    return { eye: this.eye.slice(), yaw: this.yaw, pitch: this.pitch, fovY: this.fovY, near: this.near };
  }

  /** Set any of eye, yaw, pitch, fovY and near. Pitch is clamped, yaw wrapped. */
  setPose({ eye, yaw, pitch, fovY, near }) {
    if (eye) this.eye = eye.slice();
    if (yaw !== undefined) this.yaw = wrapYaw(yaw);
    if (pitch !== undefined) this.pitch = keepPole(pitch);
    if (fovY !== undefined) this.fovY = fovY;
    if (near !== undefined) this.near = near;
    this.touch();
  }

  /** Turn the view by `dYaw` and `dPitch` radians, the eye staying where it is. */
  look(dYaw, dPitch) {
    this.yaw = wrapYaw(this.yaw + dYaw);
    this.pitch = clampPitch(this.pitch + dPitch, this.pitch);
    this.touch();
  }

  /** Turn around `pivot`: the eye keeps its distance, the view keeps looking at the pivot. Radians; a positive elevation change raises the eye. */
  orbitAround(pivot, dAzimuth, dElevation) {
    const d = Math.hypot(this.eye[0] - pivot[0], this.eye[1] - pivot[1], this.eye[2] - pivot[2]) * (isBroken('orbit-distance-drifts') ? 1.01 : 1);
    this.yaw = wrapYaw(this.yaw + dAzimuth);
    this.pitch = clampPitch(this.pitch - dElevation, this.pitch);
    const f = this.forward;
    this.eye = [pivot[0] - f[0] * d, pivot[1] - f[1] * d, pivot[2] - f[2] * d];
    this.touch();
  }

  /**
   * Put the eye `distance` from `pivot`, looking at it with this yaw and pitch. Unlike every other way of
   * setting the pitch this one allows exactly +-90 degrees (the views of an axis).
   */
  placeAround(pivot, distance, yaw, pitch) {
    this.yaw = wrapYaw(yaw);
    // planted break: the pole is clamped like the user's own turning, so Top looks 1 degree short of straight down
    this.pitch = isBroken('view-top-pitch-clamped') ? clampPitch(pitch) : Math.max(-POLE_PITCH, Math.min(POLE_PITCH, pitch));
    const f = this.forward;
    this.eye = [pivot[0] - f[0] * distance, pivot[1] - f[1] * distance, pivot[2] - f[2] * distance];
    this.touch();
  }

  /** Move along the line to `pivot`: factor < 1 comes closer, factor > 1 goes away (never closer than twice the near distance). */
  dolly(pivot, factor) {
    const d = Math.hypot(this.eye[0] - pivot[0], this.eye[1] - pivot[1], this.eye[2] - pivot[2]);
    const f = this.forward;
    const nd = Math.max(this.near * 2, d * factor);
    this.eye = [pivot[0] - f[0] * nd, pivot[1] - f[1] * nd, pivot[2] - f[2] * nd];
    this.touch();
  }

  /**
   * Look at `target` from `distance` away, from the side `azimuth` (radians round +Y) and `elevation`
   * (radians above the horizon). Missing fields keep what they are now (the target defaults to the
   * point `distance` ahead). Also sets `fovY` and `near` when given.
   */
  setView({ target, distance, azimuth, elevation, fovY, near }) {
    const d = distance !== undefined ? distance : 10;
    let t = target;
    if (!t) { const f0 = this.forward; t = [this.eye[0] + f0[0] * d, this.eye[1] + f0[1] * d, this.eye[2] + f0[2] * d]; }
    this.yaw = wrapYaw(azimuth !== undefined ? azimuth : this.yaw);
    this.pitch = elevation !== undefined ? keepPole(-elevation) : clampPitch(this.pitch, this.pitch);
    const f = this.forward;
    this.eye = [t[0] - f[0] * d, t[1] - f[1] * d, t[2] - f[2] * d];
    if (fovY !== undefined) this.fovY = fovY;
    if (near !== undefined) this.near = near;
    this.touch();
  }

  /**
   * Look from `eye` along `forward` (glTF camera: eye from the node, forward = -Z of its matrix). `up` (the
   * node's Y column) says which way is up in the picture when the view is straight up or down; there is no roll.
   */
  setLookFrom(eye, forward, up) {
    const f = norm(forward);
    this.eye = eye.slice();
    this.pitch = clampPitch(Math.asin(Math.max(-1, Math.min(1, f[1]))));
    this.yaw = yawOf(f, up);
    this.touch();
  }

  /**
   * Apply the start view of a file (see `startViewOf`) and say which rule gave it: 'camera', 'box' or 'empty'.
   * @param {{ cameras: object[], box: { min: number[], max: number[] } | null }} view
   * @param {number} aspect width / height
   */
  startView(view, aspect) {
    const s = startViewOf(view, aspect);
    this.setPose({ eye: s.eye, yaw: s.yaw, pitch: s.pitch, fovY: s.fovY, near: s.near });
    return s.kind;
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

/**
 * The start view of a file (architecture note, section 10). A camera of the file wins and is the first in
 * scene order; otherwise the core box is framed from azimuth 45 and elevation 35. `pivot` is the point an
 * orbit turns around and `distance` its distance from the eye.
 * @param {{ cameras: object[], box: { min: number[], max: number[] } | null }} view
 * @param {number} aspect width / height
 * @returns {{ kind: 'camera' | 'box' | 'empty', eye: number[], yaw: number, pitch: number, fovY: number, near: number, pivot: number[], distance: number }}
 */
export function startViewOf({ cameras, box }, aspect) {
  if (cameras && cameras.length > 0 && !isBroken('startview-ignores-camera')) {
    const c = cameras[0];
    const f = norm(c.forward);
    const distance = c.distance || 10;
    return {
      kind: 'camera',
      eye: c.eye.slice(),
      yaw: yawOf(f, c.up),
      pitch: clampPitch(Math.asin(Math.max(-1, Math.min(1, f[1])))),
      fovY: c.yfov,
      near: Math.max(c.znear, 0.01),
      pivot: [c.eye[0] + f[0] * distance, c.eye[1] + f[1] * distance, c.eye[2] + f[2] * distance],
      distance,
    };
  }
  const azimuth = Math.PI / 4;
  const elevation = 35 * Math.PI / 180;
  let pivot = [0, 0, 0];
  let distance = 10;
  let kind = 'empty';
  if (box) {
    const centre = [0, 1, 2].map((c) => (box.min[c] + box.max[c]) / 2);
    const radius = Math.max(0.5 * Math.hypot(box.max[0] - box.min[0], box.max[1] - box.min[1], box.max[2] - box.min[2]), 0.1);
    const smallerFov = Math.min(DEFAULT_FOV_Y, 2 * Math.atan(Math.tan(DEFAULT_FOV_Y / 2) * aspect));
    pivot = centre;
    distance = radius / Math.sin(smallerFov / 2);
    kind = 'box';
  }
  const c = Math.cos(elevation);
  const toEye = [Math.sin(azimuth) * c, Math.sin(elevation), Math.cos(azimuth) * c];
  return {
    kind,
    eye: [pivot[0] + toEye[0] * distance, pivot[1] + toEye[1] * distance, pivot[2] + toEye[2] * distance],
    yaw: azimuth,
    pitch: -elevation,
    fovY: DEFAULT_FOV_Y,
    near: DEFAULT_NEAR,
    pivot,
    distance,
  };
}

/**
 * glTF cameras of a model as start-view records (position and forward from the node's world matrix), in scene
 * order. `name` is the name of the camera's node, or the node's identity key when it has none (the list the
 * viewer offers is by this name); `key` is always the identity key.
 */
export function fileCameras(model, graph) {
  const out = [];
  for (const i of graph.order) {
    const node = model.nodes[i];
    if (node.camera < 0) continue;
    const cam = model.cameras[node.camera];
    if (cam.type !== 'perspective') continue;
    const m = graph.world.subarray(16 * i, 16 * i + 16);
    const key = nodeKey(model, graph, i);
    out.push({
      name: node.name !== '' ? node.name : key,
      key,
      node: i,
      eye: [m[12], m[13], m[14]],
      forward: [-m[8], -m[9], -m[10]],
      up: [m[4], m[5], m[6]],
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
