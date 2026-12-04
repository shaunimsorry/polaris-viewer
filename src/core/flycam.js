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

// The fly camera: the rules that turn input intents into moves of the one camera state
// (src/core/camera.js). It touches no browser service and no GPU: time comes in as `dt`
// (seconds) and, for the ground probe, as a clock value in milliseconds.
//
// Modes
//   orbit  drag turns the eye round a pivot, the wheel moves towards or away from it
//   walk   1.4 m/s over the ground, eye 1.6 m above it
//   drive  14 m/s over the ground, eye 1.2 m above it
//   free   flies along the view direction, no ground; starts at 14 m/s, the wheel scales it
// The modifier multiplies the speed by 10. Walk and drive move in the horizontal plane whatever
// the pitch, and sideways moves are along the horizontal right. There is no wall collision.
// The speed does not depend on the frame rate (it is distance = speed * dt), and `dt` is capped
// at MAX_DT so a stalled tab does not jump hundreds of metres.
//
// Ground following (walk, drive). The ground probe (src/core/probe.js) tells the height of the
// ground under the eye; the eye height above it is eased towards 1.6 m or 1.2 m with a time
// constant of HEIGHT_TIME_CONSTANT seconds, so a step of 0.15 m is a quick glide, not a jolt.
// The probe is asked about every PROBE_INTERVAL_MS, only while the eye moves, and once after a
// mode switch or a jump; at most one probe is in flight. The probe starts MAX_STEP_UP above the
// ground it last found (the largest step up you can take), plus STEP_UP_PER_METRE of the horizontal
// distance moved since the probe that found that ground (a ramp climbed at speed rises that much
// between two probes), at most MAX_PROBE_ALLOWANCE in all, so a deck or bridge above the eye is
// not taken for the ground. Where the ground is not known (just after a switch from orbit or free,
// or a jump) the probe starts at the eye. If it finds nothing within PROBE_RANGE below its start,
// the eye height is kept.
//
// The ground in orbit. The eye of an orbit stops MIN_EYE_ABOVE_GROUND (0.5 m) above the ground under it, so a
// drag, the wheel, a pan, a step, a view key or a frame can never take it under the ground (a free flight can, and
// walk and drive follow the ground already). It uses the same probe, at the same rate, one in flight, only while
// the eye moves. The ground found last counts wherever the eye is, until a newer answer replaces it; where no
// ground is known the move is allowed, and the answer to the next probe lifts an eye that went under (so does an
// answer that shows the ground rose). Until a ground is found the probe starts at the higher of the eye and the
// place the orbit began (an eye that went under the ground before the first answer would otherwise probe from
// underneath it). The probe is not asked for while the eye is more than ORBIT_PROBE_HEIGHT above the top of the file's
// box (`home`, `setBox`) or above the highest ground found, whichever is higher: up there no surface is within reach
// below the eye, so an overview costs nothing. Below that line it is asked for however far the eye is above the ground
// found last (a hilltop orbit above a valley still keeps off the hill), and without a box (a reload says nothing about
// the new file's) it is always asked for. While no ground has been found, only once for every ORBIT_REPROBE_DISTANCE
// moved. The pivot is never moved to make room: a drag or a step keeps the pivot, the distance
// and the yaw and tilts the view (the eye slides round the sphere), the wheel stops on the line to the pivot, a pan
// keeps the eye from sinking while it slides on (the pivot goes with the eye, as in any pan). A move never lowers
// an eye that is under the limit already. A pivot below the ground is allowed. Bottom (exactly straight up) is a view
// the user asked for: it puts the eye under the ground on purpose and neither the clamp nor a later probe answer
// lifts it; the eye may rise from there, and while it is there the wheel goes both ways.
//
// Views and framing (orbit mode). `viewFrom(id)` looks at the pivot from one of the six sides of
// `VIEWS` in camera.js (front, back, right, left, top, bottom), keeping the pivot and the distance;
// `frameBox(min, max, aspect)` puts the pivot at the centre of a box and backs the eye off until the
// box fills FRAME_FILL of the picture, keeping the view direction; `pan` moves the eye and the pivot
// together in the view plane; `orbitStep` turns round the pivot by whole steps of ORBIT_STEP. All
// four are cuts (no animation) and all four end in orbit mode, the way `home` does: from a fly mode
// the pivot is first taken ahead of the eye, as `setMode('orbit')` does.

import { isBroken } from './testhooks.js';
import { MAX_PITCH, POLE_PITCH, startViewOf, viewAngles } from './camera.js';

export const MODES = Object.freeze(['orbit', 'walk', 'drive', 'free']);
export const WALK_SPEED = 1.4; // m/s
export const DRIVE_SPEED = 14; // m/s
export const FREE_SPEED_START = 14; // m/s
export const FAST_FACTOR = 10;
export const MAX_DT = 0.1; // seconds
export const EYE_HEIGHT = Object.freeze({ walk: 1.6, drive: 1.2 }); // metres above the ground
export const MAX_STEP_UP = 0.5; // metres: where the probe starts above the ground it last found, at least
export const STEP_UP_PER_METRE = 0.3; // metres added to that per metre moved since the probe that found the ground
export const MAX_PROBE_ALLOWANCE = 3; // metres: the most the probe starts above the ground it last found
export const MIN_EYE_ABOVE_GROUND = 0.5; // metres: the least height of the eye above the ground under it in orbit
export const ORBIT_PROBE_HEIGHT = 50; // metres: an orbit eye this far above the top of the file (and of the highest ground found) asks no probe
export const ORBIT_REPROBE_DISTANCE = 10; // metres: with no ground found yet, an orbit eye asks again after moving this far
export const ORBIT_PIVOT_DISTANCE = 10; // metres ahead of the eye: the pivot of an orbit entered from a fly mode, or after a jump
export const PROBE_RANGE = 1000; // metres below the probe's start that it can find ground
export const PROBE_INTERVAL_MS = 100;
export const HEIGHT_TIME_CONSTANT = 0.12; // seconds
export const LOOK_RADIANS_PER_PIXEL = 0.0022;
export const MIN_FREE_SPEED = 0.1;
export const MAX_FREE_SPEED = 10000;
export const FRAME_FILL = 0.9; // the share of the half-width or half-height of the picture the farthest corner of a framed box reaches
export const ORBIT_STEP = 15 * Math.PI / 180; // radians: one step of `orbitStep`
export const MIN_NEAR = 0.001; // metres: the least `frameBox` lowers the near distance to
export const NEAR_SHARE = 0.25; // `frameBox` keeps the near distance at most this share of the nearest corner's depth
const SETTLED = 0.0005; // metres: closer than this to the wanted height, the eye is there

/** The intents of a moment with nothing pressed. */
export function noIntents() {
  return { forward: false, back: false, left: false, right: false, up: false, down: false, lookDx: 0, lookDy: 0, fast: false };
}

/**
 * The index in `cameras` (records of `fileCameras`) that a request by name means: the first camera
 * whose node name, or else whose identity key, is `name`. -1 when there is none.
 */
export function cameraIndex(cameras, name) {
  let i = cameras.findIndex((c) => c.name === name);
  if (i < 0) i = cameras.findIndex((c) => c.key === name);
  if (i >= 0 && isBroken('named-camera-wrong-index')) i = (i + 1) % cameras.length;
  return i;
}

export class FlyCam {
  /** @param {import('./camera.js').Camera} camera */
  constructor(camera) {
    this.camera = camera;
    this.mode = 'orbit';
    this.freeSpeed = FREE_SPEED_START;
    this.pivot = [0, 0, 0]; // what an orbit turns around
    this.orbitDistance = 10;
    this.fast = false; // the modifier was held at the last update
    this.ground = null; // height of the ground the probe found last (walk, drive), or null
    this.groundFound = null; // whether the last probe found ground (null: none ran)
    this.probeNeeded = false; // ask once, whether or not the eye moved (after a switch or a jump)
    this.probeAt = null; // [x, z] where the last probe was asked
    this.groundAt = null; // [x, z] where the probe was asked that found `ground`
    this.lastProbeMs = -Infinity;
    this.inFlight = false;
    this.epoch = 0; // counts mode switches and jumps: a probe answer from before one of them is stale
    this.sentEpoch = 0;
    this.easing = false; // the eye height is moving towards its wanted value
    this.nearBase = null; // the near distance before `frameBox` lowered it for a small box, or null
    this.orbitRef = null; // the eye where an orbit began (from `home`, a mode switch, a jump or a reload): where the first probe may start from until a probe has found ground
    this.orbitSeen = null; // the eye at the first look of the loop after such a start: what "the eye moved" is measured from until the first probe is asked
    this.underOk = false; // the eye is under the ground because the user asked for the Bottom view: no probe answer lifts it
    this.boxMinY = null; // the lowest point of the file's box (from `home` or `setBox`), or null
    this.boxMaxY = null; // the highest point of it: the line above which an orbit eye is "high above the scene"
    this.boxFresh = false; // `home` just set the box: the `_forgetGround` that follows it (the frame's) must not take it away
    this.groundTop = null; // the highest ground a probe found since the ground was last forgotten
  }

  /** Walk and drive ease the eye to a height above the ground. */
  get easesToGround() { return this.mode === 'walk' || this.mode === 'drive'; }

  /**
   * The frame asks this camera for ground probes (and makes the probe): walk and drive to follow the ground, orbit to
   * keep the eye above it. Free flight has no ground.
   */
  get followsGround() { return this.mode !== 'free'; }

  /** The speed of the mode without the modifier, in m/s; 0 in orbit mode. */
  baseSpeed() {
    if (this.mode === 'walk') return WALK_SPEED;
    if (this.mode === 'drive') return DRIVE_SPEED;
    if (this.mode === 'free') return this.freeSpeed;
    return 0;
  }

  /** Height of the eye above the ground the probe found, or null (not walking or driving, or no ground known). */
  eyeAboveGround() {
    return this.easesToGround && this.ground !== null ? this.camera.eye[1] - this.ground : null;
  }

  /**
   * Change the mode. The eye and the view direction stay as they are; walk and drive then ease the
   * eye onto the ground. Orbit takes its pivot ahead of the eye.
   * @returns {boolean} whether the mode changed
   */
  setMode(mode) {
    if (!MODES.includes(mode)) throw new Error(`unknown camera mode: ${mode}`);
    if (mode === this.mode) return false;
    const was = this.mode;
    this.mode = mode;
    this.epoch++;
    if (mode !== 'orbit') this._restoreNear();
    if (mode === 'orbit') {
      // the old distance is the one of the start view or of the last zoom (kilometres for a big file): from a
      // fly mode the pivot is a short way ahead, until picking can take the depth under the screen centre
      if (!isBroken('orbit-pivot-stale-distance')) this.orbitDistance = ORBIT_PIVOT_DISTANCE;
      const f = this.camera.forward;
      const e = this.camera.eye;
      this.pivot = [e[0] + f[0] * this.orbitDistance, e[1] + f[1] * this.orbitDistance, e[2] + f[2] * this.orbitDistance];
    }
    if (isBroken('flycam-mode-switch-jumps') && mode !== 'orbit') this.camera.setPose({ pitch: 0 }); // planted break: the view direction is reset
    this.underOk = false;
    this.orbitRef = mode === 'orbit' ? this.camera.eye.slice() : null; // an orbit begins here
    this.orbitSeen = null;
    if (this.followsGround) {
      if (was !== 'walk' && was !== 'drive') { this.ground = null; this.groundAt = null; this.groundTop = null; } // from orbit or free: nothing is known about the ground under the eye
      this.probeNeeded = mode !== 'orbit'; // an orbit asks when the eye moves
      if (mode === 'orbit') { this.easing = false; this.probeAt = null; } // the eye of an orbit is not eased; the probes of another mode say nothing about where it moves from
    } else if (!isBroken('free-mode-clamped')) { // planted break: free flight keeps the ground it came with and stays above it
      this.ground = null;
      this.groundAt = null;
      this.groundTop = null;
      this.probeNeeded = false;
      this.easing = false;
    } else {
      this.probeNeeded = false;
      this.easing = false;
    }
    return true;
  }

  /** The start view of a file: the camera goes there and the mode is orbit. @returns {string} 'camera', 'box' or 'empty' */
  home(view, aspect) {
    const s = startViewOf(view, aspect);
    this.camera.setPose({ eye: s.eye, yaw: s.yaw, pitch: s.pitch, fovY: s.fovY, near: s.near });
    this.pivot = s.pivot;
    this.orbitDistance = s.distance;
    this.mode = 'orbit';
    this.nearBase = null; // the start view set its own near distance
    this._resetGround();
    this.setBox(view.box);
    return s.kind;
  }

  /**
   * The box of the open file ({ min, max }, [x, y, z]), or null: its top is the line above which an orbit eye asks for no
   * probe. `home` sets it. A file that is opened again in place (a reload) does not: the next `_forgetGround` that no `home`
   * went before takes the old box away, and without a box the orbit probe is always asked for.
   */
  setBox(box) {
    const ok = box && box.min && box.max && Number.isFinite(box.min[1]) && Number.isFinite(box.max[1]);
    this.boxMinY = ok ? box.min[1] : null;
    this.boxMaxY = ok ? box.max[1] : null;
    this.boxFresh = !!ok;
  }

  /** A cut to a camera record of the file (`fileCameras`), keeping the mode. */
  jump(record) {
    const f = record.forward;
    this.camera.setLookFrom(record.eye, f, record.up);
    this.camera.setPose({ fovY: record.yfov, near: Math.max(record.znear, 0.01) });
    this.nearBase = null; // the camera of the file has its own near distance
    this.orbitDistance = ORBIT_PIVOT_DISTANCE;
    const l = Math.hypot(f[0], f[1], f[2]) || 1;
    const e = record.eye;
    const d = ORBIT_PIVOT_DISTANCE;
    this.pivot = [e[0] + (f[0] / l) * d, e[1] + (f[1] / l) * d, e[2] + (f[2] / l) * d];
    this._resetGround();
  }

  /**
   * The ground below the old place says nothing about the new one: probe again. The frame calls this when a file was opened
   * (after `home` for a new file, alone for a reload): a box that was not just given by `home` belongs to the old file.
   */
  _forgetGround() {
    this._resetGround();
    if (this.boxFresh) this.boxFresh = false;
    else if (!isBroken('orbit-box-kept-on-reload')) { this.boxMinY = null; this.boxMaxY = null; } // planted break: a reload keeps the box of the old file
  }

  _resetGround() {
    this.epoch++;
    this.ground = null;
    this.groundAt = null;
    this.groundTop = null;
    this.groundFound = null;
    this.easing = false;
    this.probeAt = null;
    this.underOk = false;
    this.orbitRef = this.camera.eye.slice(); // where an orbit begins
    this.orbitSeen = null;
    this.probeNeeded = this.easesToGround;
  }

  /**
   * Choose a camera of the file by name (node name, else identity key) and cut to it.
   * @returns {boolean} whether there is such a camera
   */
  useCamera(cameras, name) {
    const i = cameraIndex(cameras, name);
    if (i < 0) return false;
    this.jump(cameras[i]);
    return true;
  }

  /** Orbit mode: turn the eye round the pivot. Radians. */
  orbit(dAzimuth, dElevation) {
    if (this.mode !== 'orbit') return;
    const prevY = this.camera.eye[1];
    this.camera.orbitAround(this.pivot, dAzimuth, dElevation);
    this._keepAboveOnSphere(prevY);
  }

  // ---------------------------------------------------------------- the eye above the ground (orbit)

  /**
   * The lowest height the eye may have at `eye` in orbit: the ground found last plus MIN_EYE_ABOVE_GROUND, wherever the eye is
   * (a newer answer replaces it); null while no ground is known (and in the other modes).
   */
  _floorAt(eye) {
    if (this.mode !== 'orbit' || this.ground === null || this.groundAt === null || isBroken('orbit-ignores-ground')) return null; // planted break: the ground is not looked at
    // planted break: the ground found last counts only within 5 m (horizontally) of where it was found
    if (isBroken('orbit-ground-radius') && Math.hypot(eye[0] - this.groundAt[0], eye[2] - this.groundAt[1]) > 5) return null;
    return this.ground + MIN_EYE_ABOVE_GROUND;
  }

  /**
   * The height an eye at `eye` may not go below after a move from the height `prevY`, or null when there is no limit: the floor,
   * but an eye that was under it already is not made to go lower (it may rise).
   */
  _limitAt(eye, prevY) {
    const floor = this._floorAt(eye);
    if (floor === null) return null;
    if (eye[1] >= floor) this.underOk = false; // out of the hole the Bottom view put it in
    return Math.min(floor, prevY);
  }

  /**
   * After a move of the eye round the pivot: when the eye is under its limit, tilt the view about the pivot (the pivot, the
   * distance and the yaw stay) until the eye is at the limit. Out of reach for a pivot so far under the ground that the
   * whole sphere is under the limit: then the move stands.
   */
  _keepAboveOnSphere(prevY = Infinity) {
    const cam = this.camera;
    const e = cam.eye;
    const limit = this._limitAt(e, prevY);
    if (limit === null || e[1] >= limit) return;
    const p = this.pivot;
    const d = Math.hypot(e[0] - p[0], e[1] - p[1], e[2] - p[2]);
    const s = (p[1] - limit) / d; // the sine of the pitch that puts the eye at the limit: the eye is at p.y - sin(pitch) * d
    if (!(d > 0) || !(s > -1) || s >= 1) return;
    cam.placeAround(p, d, cam.yaw, Math.asin(s));
  }

  /**
   * `_keepAboveOnSphere` for a cut (a view, a step, a frame) that lands on a view: exactly straight up (Bottom) is a view the user
   * asked for and may put the eye under the ground; nothing lifts it afterwards either.
   */
  _keepAboveAfterCut(prevY = Infinity) {
    if (isBroken('orbit-cuts-ignore-ground')) return; // planted break: views, steps and frames ignore the ground
    if (this.camera.pitch >= POLE_PITCH && !isBroken('orbit-bottom-view-clamped')) { this.underOk = true; return; } // planted break: Bottom is clamped like the rest
    this.underOk = false;
    this._keepAboveOnSphere(prevY);
  }

  /** After the wheel: when the eye is under its limit, stop on the line to the pivot where it reaches the limit. */
  _keepAboveOnLine(prevY) {
    const cam = this.camera;
    const e = cam.eye;
    if (this.underOk && !isBroken('orbit-bottom-wheel-blocked')) { // the Bottom view put the eye under the ground: the wheel goes both ways (planted break: it never goes lower than it was)
      const floor = this._floorAt(e);
      if (floor === null || e[1] >= floor) this.underOk = false; // back above the ground (or none known): the clamp holds again
      return;
    }
    const limit = this._limitAt(e, prevY);
    if (limit === null || e[1] >= limit) return;
    const p = this.pivot;
    if (isBroken('orbit-clamp-moves-pivot')) { // planted break: the pivot is lifted along with the eye
      this.pivot = [p[0], p[1] + (limit - e[1]), p[2]];
      cam.eye = [e[0], limit, e[2]];
      cam.touch();
      return;
    }
    const f = cam.forward;
    if (Math.abs(f[1]) < 1e-9) return;
    const nd = (p[1] - limit) / f[1]; // the eye is at p.y - f.y * nd
    if (!(nd > 0)) return;
    const d = Math.max(cam.near * 2, nd);
    cam.eye = [p[0] - f[0] * d, p[1] - f[1] * d, p[2] - f[2] * d];
    cam.touch();
  }

  /**
   * A probe answer gave the ground under an orbit eye: an eye under it (it moved before the ground was known there, or the
   * ground rose) is lifted by the same tilt about the pivot, unless the user asked for the Bottom view.
   */
  _liftAfterAnswer() {
    if (this.underOk || isBroken('orbit-late-answer-ignored')) return; // planted break: a late answer changes nothing
    this._keepAboveOnSphere();
  }

  // ---------------------------------------------------------------- views, framing, pan, steps

  /** Orbit mode for the operations below; from another mode the pivot is taken ahead of the eye. */
  _enterOrbit() {
    if (this.mode !== 'orbit') this.setMode('orbit');
  }

  /** Give the camera back the near distance it had before `frameBox` lowered it, if it did. */
  _restoreNear() {
    if (this.nearBase === null) return;
    this.camera.near = this.nearBase;
    this.nearBase = null;
    this.camera.touch();
  }

  /** The distance from the eye to the pivot (never closer than twice the near distance, as `dolly` keeps it). */
  _pivotDistance() {
    const e = this.camera.eye;
    const p = this.pivot;
    return Math.max(this.camera.near * 2, Math.hypot(e[0] - p[0], e[1] - p[1], e[2] - p[2]));
  }

  /**
   * Look at the pivot from one side: `id` is a key of `VIEWS` (front, back, right, left, top, bottom).
   * The pivot and the distance stay; the eye goes to the other side of the pivot. Top and Bottom are
   * exactly straight down and up with a defined yaw, so the top of the picture is the same every time.
   * Throws for an id that is not in the table.
   */
  viewFrom(id) {
    const { yaw, pitch } = viewAngles(id);
    this._enterOrbit();
    const d = this._pivotDistance();
    this.camera.placeAround(this.pivot, d, yaw, pitch);
    this._keepAboveAfterCut();
    this.orbitDistance = d;
  }

  /**
   * Frame a world box (`min`, `max`: [x, y, z] in f64): the pivot goes to its centre and the eye backs off
   * along the current view direction until the farthest corner reaches FRAME_FILL of the half-width or
   * half-height of the picture, whichever it reaches first, so the box fills between 80 and 100 % of the
   * smaller field of view whatever its shape (a box that is long one way fills the picture that way). A small
   * box lowers the camera's near distance to NEAR_SHARE of the nearest corner's depth (never below MIN_NEAR, never
   * above what it was), so the box is not clipped and the eye need not stay back; going home, to a camera of the
   * file or to a fly mode gives the old near distance back. Works anywhere in f64 space.
   * @param {number} aspect width / height of the picture
   * @returns {boolean} false (nothing changed) when the box has a missing or reversed corner
   */
  frameBox(min, max, aspect = 1) {
    for (let c = 0; c < 3; c++) if (!(Number.isFinite(min[c]) && Number.isFinite(max[c]) && min[c] <= max[c])) return false;
    this._enterOrbit();
    const cam = this.camera;
    const centre = [0, 1, 2].map((c) => (min[c] + max[c]) / 2);
    const half = [0, 1, 2].map((c) => (max[c] - min[c]) / 2);
    const f = cam.forward;
    const r = cam.right;
    const u = cam.up;
    const a = Number.isFinite(aspect) && aspect > 0 ? aspect : 1;
    const tanY = Math.tan(cam.fovY / (isBroken('frame-box-half-fov') ? 1 : 2)); // planted break: the whole angle for the half angle
    const tanX = tanY * a;
    // planted break: the near distance stays and the eye is kept two near distances from the box, so a small box comes out small
    const keepNear = isBroken('frame-small-box-near-floor');
    const nearBase = this.nearBase !== null ? this.nearBase : cam.near;
    const minDepth = keepNear ? 2 * cam.near : 4 * MIN_NEAR; // the nearest corner's depth at least
    let d = 0;
    let zMin = Infinity;
    for (let k = 0; k < 8; k++) {
      const p = [(k & 1 ? 1 : -1) * half[0], (k & 2 ? 1 : -1) * half[1], (k & 4 ? 1 : -1) * half[2]];
      const x = Math.abs(p[0] * r[0] + p[1] * r[1] + p[2] * r[2]);
      const y = Math.abs(p[0] * u[0] + p[1] * u[1] + p[2] * u[2]);
      const z = p[0] * f[0] + p[1] * f[1] + p[2] * f[2]; // along the view, from the centre: the corner is at depth d + z
      zMin = Math.min(zMin, z);
      d = Math.max(d, x / (FRAME_FILL * tanX) - z, y / (FRAME_FILL * tanY) - z, minDepth - z);
    }
    if (!keepNear) {
      const near = Math.min(nearBase, Math.max(MIN_NEAR, NEAR_SHARE * (d + zMin)));
      if (near !== cam.near) { if (this.nearBase === null) this.nearBase = cam.near; cam.near = near; }
      if (near === nearBase) this.nearBase = null;
    }
    this.pivot = centre;
    cam.placeAround(centre, d, cam.yaw, cam.pitch);
    this._keepAboveAfterCut();
    this.orbitDistance = d;
    return true;
  }

  /**
   * Move the eye and the pivot together in the view plane. `right` and `up` are in heights of the picture
   * at the pivot: 1 moves the camera by the height the view spans at the pivot's distance, so the scale
   * follows the distance (a pan of the same size on the screen moves the camera ten times as far at ten
   * times the distance). Positive values move the camera to the right and up, and the picture the other way.
   */
  pan(right, up) {
    this._enterOrbit();
    const cam = this.camera;
    const h = 2 * this._pivotDistance() * Math.tan(cam.fovY / 2);
    const r = cam.right;
    const u = cam.up;
    const m = [0, 1, 2].map((c) => (r[c] * right + u[c] * up) * h);
    const e = cam.eye;
    const limit = this._limitAt([e[0] + m[0], e[1] + m[1], e[2] + m[2]], e[1]);
    if (limit !== null && e[1] + m[1] < limit && !isBroken('orbit-pan-ignores-ground')) m[1] = limit - e[1]; // planted break: a pan sinks under the ground; the eye and the pivot slide on without sinking
    cam.eye = [e[0] + m[0], e[1] + m[1], e[2] + m[2]];
    if (!isBroken('pan-moves-eye-only')) this.pivot = [this.pivot[0] + m[0], this.pivot[1] + m[1], this.pivot[2] + m[2]]; // planted break: the pivot stays behind
    cam.touch();
  }

  /**
   * Turn round the pivot by whole steps of ORBIT_STEP (15 degrees), a cut. `turns` goes round the vertical
   * axis, `lifts` up and down, both in the sense of `orbit` (positive: the eye moves to the right, or up).
   * The distance to the pivot stays. A lift that reaches or passes straight up or down lands exactly on it (Top
   * and Bottom, with the yaw kept), and a step back from there lands on the 15 degree grid.
   */
  orbitStep(turns, lifts = 0) {
    this._enterOrbit();
    const cam = this.camera;
    const prevY = cam.eye[1];
    const d = this._pivotDistance() * (isBroken('orbit-step-distance-drifts') ? 1.01 : 1); // planted break: each step moves away a little
    const yaw = cam.yaw + turns * ORBIT_STEP * (isBroken('orbit-step-turn-sign') ? -1 : 1); // planted break: the turn goes the other way
    let pitch = cam.pitch - lifts * ORBIT_STEP;
    const limit = isBroken('orbit-step-stops-at-89') ? MAX_PITCH : POLE_PITCH; // planted break: the lifts stop at the user's limit
    if (Math.abs(pitch) >= limit - 1e-9) pitch = Math.sign(pitch) * limit;
    cam.placeAround(this.pivot, d, yaw, pitch);
    this._keepAboveAfterCut(prevY);
    this.orbitDistance = d;
  }

  /** The wheel: orbit mode moves towards or away from the pivot, free mode scales the speed, the others ignore it. */
  wheel(deltaY) {
    if (this.mode === 'orbit') {
      const f = Math.exp(deltaY * 0.001);
      const prevY = this.camera.eye[1];
      this.camera.dolly(this.pivot, f);
      this._keepAboveOnLine(prevY);
      const e = this.camera.eye;
      this.orbitDistance = Math.hypot(e[0] - this.pivot[0], e[1] - this.pivot[1], e[2] - this.pivot[2]);
    } else if (this.mode === 'free' && !isBroken('flycam-wheel-ignored')) {
      this.freeSpeed = Math.max(MIN_FREE_SPEED, Math.min(MAX_FREE_SPEED, this.freeSpeed * Math.exp(-deltaY * 0.002)));
    }
  }

  /**
   * One step of `dt` seconds with the intents of the moment: look, move, and ease the eye height.
   * @param {number} dt seconds (capped at MAX_DT)
   * @param {ReturnType<typeof noIntents>} intents
   * @returns {boolean} whether the camera changed
   */
  update(dt, intents = noIntents()) {
    if (this.mode === 'orbit') { this.fast = false; return false; }
    const cam = this.camera;
    if (!isBroken('flycam-dt-uncapped')) dt = Math.min(dt, MAX_DT);
    dt = Math.max(0, dt);
    let changed = false;

    if (intents.lookDx || intents.lookDy) {
      cam.look(-intents.lookDx * LOOK_RADIANS_PER_PIXEL, -intents.lookDy * LOOK_RADIANS_PER_PIXEL);
      changed = true;
    }

    this.fast = !!intents.fast;
    const free = this.mode === 'free';
    const ahead = (intents.forward ? 1 : 0) - (intents.back ? 1 : 0);
    const side = (intents.right ? 1 : 0) - (intents.left ? 1 : 0);
    const rise = free ? (intents.up ? 1 : 0) - (intents.down ? 1 : 0) : 0;
    if (ahead || side || rise) {
      const sin = Math.sin(cam.yaw);
      const cos = Math.cos(cam.yaw);
      const along = (free && !isBroken('flycam-free-horizontal')) || isBroken('flycam-walk-follows-pitch'); // free mode flies along the view; walk and drive stay horizontal
      const forward = along ? cam.forward : [-sin, 0, -cos];
      const right = [cos, 0, -sin];
      const dir = [
        forward[0] * ahead + right[0] * side,
        forward[1] * ahead + right[1] * side + rise,
        forward[2] * ahead + right[2] * side,
      ];
      const len = Math.hypot(dir[0], dir[1], dir[2]);
      if (len > 1e-9) {
        const speed = this.baseSpeed() * (this.fast && !isBroken('flycam-modifier-ignored') ? FAST_FACTOR : 1);
        const step = isBroken('flycam-speed-ignores-dt') ? speed / 60 : speed * dt;
        const e = cam.eye;
        cam.eye = [e[0] + (dir[0] / len) * step, e[1] + (dir[1] / len) * step, e[2] + (dir[2] / len) * step];
        changed = true;
      }
    }

    if (free && this.ground !== null && isBroken('free-mode-clamped') && cam.eye[1] < this.ground + MIN_EYE_ABOVE_GROUND) { // planted break: free flight stays above the ground
      cam.eye = [cam.eye[0], this.ground + MIN_EYE_ABOVE_GROUND, cam.eye[2]];
      changed = true;
    }
    if (this.easesToGround && this.ground !== null) {
      const want = this.ground + EYE_HEIGHT[this.mode];
      const dy = want - cam.eye[1];
      if (Math.abs(dy) < SETTLED) {
        if (dy !== 0) { cam.eye = [cam.eye[0], want, cam.eye[2]]; changed = true; }
        this.easing = false;
      } else {
        const k = isBroken('flycam-height-snaps') ? 1 : 1 - Math.exp(-dt / HEIGHT_TIME_CONSTANT);
        if (k > 0) { cam.eye = [cam.eye[0], cam.eye[1] + dy * k, cam.eye[2]]; changed = true; }
        this.easing = true;
      }
    } else {
      this.easing = false;
    }
    if (changed) cam.touch();
    return changed;
  }

  // ---------------------------------------------------------------- the ground probe

  /**
   * Whether a probe is wanted at all: walking, driving or orbiting, and the eye moved since the last one (or one is owed).
   * In orbit, not while the eye is more than ORBIT_PROBE_HEIGHT above the top of the file's box or of the highest ground found,
   * whichever is higher; and while no ground has been found (a file in the sky, or the eye beside it) only after the eye moved
   * ORBIT_REPROBE_DISTANCE since the last probe.
   */
  probeWanted() {
    if (!this.followsGround) return false;
    if (this.mode === 'orbit') return this._orbitProbeWanted();
    if (this.probeNeeded || this.probeAt === null) return true;
    const e = this.camera.eye;
    return Math.hypot(e[0] - this.probeAt[0], e[2] - this.probeAt[1]) > 0.01;
  }

  /** Whether the orbit eye is so high above the scene that no surface can be within a probe's reach below it. */
  _orbitEyeHigh() {
    const y = this.camera.eye[1];
    if (isBroken('orbit-skip-uses-floor')) { // planted break: "high" is measured from the lowest point of the file (or the ground found last), so a file with a deep valley or foundation is never probed
      const base = this.ground !== null ? this.ground : this.boxMinY;
      return base !== null && y >= base + ORBIT_PROBE_HEIGHT;
    }
    if (this.boxMaxY === null) return false; // the top of the file is not known: ask
    const top = this.groundTop !== null ? Math.max(this.boxMaxY, this.groundTop) : this.boxMaxY;
    return y > top + ORBIT_PROBE_HEIGHT;
  }

  _orbitProbeWanted() {
    const e = this.camera.eye;
    const known = this.ground !== null;
    if (this._orbitEyeHigh() && !isBroken('orbit-probes-when-high')) return false; // planted break: an overview asks as often as a close view
    if (isBroken('orbit-idle-probes')) return true; // planted break: probes go on with the eye standing still
    if (this.orbitSeen === null) this.orbitSeen = e.slice(); // the first look after a start, a switch or a jump: where the eye is now
    if (this.probeAt === null) { // none asked since then: any move asks, and with no ground known a move straight up or down counts too
      const r = this.orbitSeen;
      return (known ? Math.hypot(e[0] - r[0], e[2] - r[2]) : Math.hypot(e[0] - r[0], e[1] - r[1], e[2] - r[2])) > 0.01;
    }
    const moved = Math.hypot(e[0] - this.probeAt[0], e[2] - this.probeAt[1]);
    return moved > (known || isBroken('orbit-empty-probes-always') ? 0.01 : ORBIT_REPROBE_DISTANCE); // planted break: with no ground found, the same rate as with one
  }

  /** The frame loop has something to do even if the camera is not moving: a probe is owed, or the height is easing. */
  busy() {
    return this.easing || (this.probeWanted() && !this.inFlight);
  }

  /**
   * The probe to ask for now, or null: `{ x, z, top, range }`, an orthographic look straight down at
   * (x, z) whose top is at height `top`.
   * @param {number} nowMs a clock in milliseconds
   */
  probeQuery(nowMs) {
    if (this.inFlight || !this.probeWanted()) return null;
    if (nowMs - this.lastProbeMs < PROBE_INTERVAL_MS && !isBroken('probe-interval-ignored')) return null;
    const e = this.camera.eye;
    let top = this.ground !== null ? this.ground + this.stepUpAllowance(e) : e[1];
    if (this.mode === 'orbit') {
      top = Math.max(top, e[1]); // an orbit eye is often far above its ground, and the ground may have risen: look from the eye
      // no ground found yet: the eye may be under it already (a first move went down before any answer), so start from where the orbit began too
      if (this.ground === null && this.orbitRef !== null && !isBroken('orbit-probe-from-eye')) top = Math.max(top, this.orbitRef[1]); // planted break: the probe starts at the eye, from under the ground
    }
    return { x: e[0], z: e[2], top: isBroken('probe-start-too-high') ? top + 20 : top, range: PROBE_RANGE };
  }

  /**
   * How far above the ground it last found the probe may start, with the eye at `eye`: the largest step up
   * and a share of the horizontal distance moved since the probe that found that ground, capped.
   */
  stepUpAllowance(eye) {
    if (isBroken('probe-start-ignores-distance') || this.groundAt === null) return MAX_STEP_UP; // planted break: the distance is not counted
    const moved = Math.hypot(eye[0] - this.groundAt[0], eye[2] - this.groundAt[1]);
    return Math.min(MAX_PROBE_ALLOWANCE, MAX_STEP_UP + STEP_UP_PER_METRE * moved);
  }

  /** The probe asked for by `probeQuery` was sent. */
  probeSent(nowMs, query) {
    this.inFlight = true;
    this.sentEpoch = this.epoch;
    this.lastProbeMs = nowMs;
    this.probeAt = [query.x, query.z];
    this.probeNeeded = false;
  }

  /** The answer: the height of the ground, or null when it found none (the eye height is then kept). */
  probeResult(y) {
    const stale = this.sentEpoch !== this.epoch; // asked before a mode switch or a jump: says nothing about here
    if (!(stale && isBroken('probe-inflight-never-cleared'))) this.inFlight = false; // planted break: a stale answer leaves the probe marked as in flight
    if (stale) return;
    this.groundFound = y !== null;
    if (y !== null && this.followsGround) {
      this.ground = y;
      this.groundAt = this.probeAt;
      this.groundTop = this.groundTop === null ? y : Math.max(this.groundTop, y);
      if (this.mode === 'orbit') this._liftAfterAnswer();
    }
    else if (y === null && this.followsGround && isBroken('probe-none-taken-as-zero')) this.ground = 0; // planted break: no ground is taken for ground at height 0
  }
}
