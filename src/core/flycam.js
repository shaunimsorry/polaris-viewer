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

import { isBroken } from './testhooks.js';
import { startViewOf } from './camera.js';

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
export const ORBIT_PIVOT_DISTANCE = 10; // metres ahead of the eye: the pivot of an orbit entered from a fly mode, or after a jump
export const PROBE_RANGE = 1000; // metres below the probe's start that it can find ground
export const PROBE_INTERVAL_MS = 100;
export const HEIGHT_TIME_CONSTANT = 0.12; // seconds
export const LOOK_RADIANS_PER_PIXEL = 0.0022;
export const MIN_FREE_SPEED = 0.1;
export const MAX_FREE_SPEED = 10000;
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
  }

  get followsGround() { return this.mode === 'walk' || this.mode === 'drive'; }

  /** The speed of the mode without the modifier, in m/s; 0 in orbit mode. */
  baseSpeed() {
    if (this.mode === 'walk') return WALK_SPEED;
    if (this.mode === 'drive') return DRIVE_SPEED;
    if (this.mode === 'free') return this.freeSpeed;
    return 0;
  }

  /** Height of the eye above the ground the probe found, or null (not walking or driving, or no ground known). */
  eyeAboveGround() {
    return this.followsGround && this.ground !== null ? this.camera.eye[1] - this.ground : null;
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
    if (mode === 'orbit') {
      // the old distance is the one of the start view or of the last zoom (kilometres for a big file): from a
      // fly mode the pivot is a short way ahead, until picking can take the depth under the screen centre
      if (!isBroken('orbit-pivot-stale-distance')) this.orbitDistance = ORBIT_PIVOT_DISTANCE;
      const f = this.camera.forward;
      const e = this.camera.eye;
      this.pivot = [e[0] + f[0] * this.orbitDistance, e[1] + f[1] * this.orbitDistance, e[2] + f[2] * this.orbitDistance];
    }
    if (isBroken('flycam-mode-switch-jumps') && mode !== 'orbit') this.camera.setPose({ pitch: 0 }); // planted break: the view direction is reset
    if (this.followsGround) {
      if (was !== 'walk' && was !== 'drive') { this.ground = null; this.groundAt = null; } // from orbit or free: nothing is known about the ground under the eye
      this.probeNeeded = true;
    } else {
      this.ground = null;
      this.groundAt = null;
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
    this._forgetGround();
    return s.kind;
  }

  /** A cut to a camera record of the file (`fileCameras`), keeping the mode. */
  jump(record) {
    const f = record.forward;
    this.camera.setLookFrom(record.eye, f, record.up);
    this.camera.setPose({ fovY: record.yfov, near: Math.max(record.znear, 0.01) });
    this.orbitDistance = ORBIT_PIVOT_DISTANCE;
    const l = Math.hypot(f[0], f[1], f[2]) || 1;
    const e = record.eye;
    const d = ORBIT_PIVOT_DISTANCE;
    this.pivot = [e[0] + (f[0] / l) * d, e[1] + (f[1] / l) * d, e[2] + (f[2] / l) * d];
    this._forgetGround();
  }

  /** The ground below the old place says nothing about the new one: probe again. */
  _forgetGround() {
    this.epoch++;
    this.ground = null;
    this.groundAt = null;
    this.groundFound = null;
    this.easing = false;
    this.probeAt = null;
    this.probeNeeded = this.followsGround;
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
    this.camera.orbitAround(this.pivot, dAzimuth, dElevation);
  }

  /** The wheel: orbit mode moves towards or away from the pivot, free mode scales the speed, the others ignore it. */
  wheel(deltaY) {
    if (this.mode === 'orbit') {
      const f = Math.exp(deltaY * 0.001);
      this.camera.dolly(this.pivot, f);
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

    if (this.followsGround && this.ground !== null) {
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

  /** Whether a probe is wanted at all: walking or driving, and the eye moved since the last one (or one is owed). */
  probeWanted() {
    if (!this.followsGround) return false;
    if (this.probeNeeded || this.probeAt === null) return true;
    const e = this.camera.eye;
    return Math.hypot(e[0] - this.probeAt[0], e[2] - this.probeAt[1]) > 0.01;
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
    const top = this.ground !== null ? this.ground + this.stepUpAllowance(e) : e[1];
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
    if (y !== null && this.followsGround) { this.ground = y; this.groundAt = this.probeAt; }
    else if (y === null && this.followsGround && isBroken('probe-none-taken-as-zero')) this.ground = 0; // planted break: no ground is taken for ground at height 0
  }
}
