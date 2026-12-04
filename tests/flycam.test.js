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

// The fly camera's rules (no GPU): the speeds, that they do not depend on the frame rate, the
// modifier, the pitch and yaw limits, what a mode switch keeps, free flight, the wheel, the eased eye
// height, when a ground probe is asked for, orbit as an operation on the one camera state, and the eye that
// stops above the ground in orbit.

import { Camera, MAX_PITCH, viewAngles } from '../src/core/camera.js';
import {
  FlyCam, noIntents, MAX_DT, MAX_STEP_UP, STEP_UP_PER_METRE, MAX_PROBE_ALLOWANCE, ORBIT_PIVOT_DISTANCE, PROBE_INTERVAL_MS, ORBIT_STEP,
  MIN_EYE_ABOVE_GROUND, ORBIT_PROBE_HEIGHT, ORBIT_REPROBE_DISTANCE,
} from '../src/core/flycam.js';

const deg = Math.PI / 180;
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const gap = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
const horizontal = (a, b) => Math.hypot(b[0] - a[0], b[2] - a[2]);

/** A fly camera in `mode` at `eye`, looking with `yaw` and `pitch`. */
function make(mode, { eye = [10, 5, -3], yaw = 0.8, pitch = 0 } = {}) {
  const camera = new Camera();
  camera.setPose({ eye, yaw, pitch });
  const fc = new FlyCam(camera);
  fc.setMode(mode);
  return { camera, fc };
}

/** Hold `keys` for `seconds` in steps of `1 / fps`. */
function hold(fc, keys, seconds, fps = 60) {
  const intents = { ...noIntents(), ...keys };
  const steps = Math.round(seconds * fps);
  for (let i = 0; i < steps; i++) fc.update(1 / fps, intents);
}

const TICK = 1000 / 60;

/**
 * An orbit camera looking at `pivot` from `distance`, from the side `azimuth` and the height `elevation` (radians), as the frame leaves it
 * when a file was opened: the ground forgotten (the orbit begins where the eye is) and, when given, the file's box known.
 */
function orbitAt(pivot, distance, azimuth, elevation, box = null) {
  const camera = new Camera();
  const fc = new FlyCam(camera);
  camera.setView({ target: pivot, distance, azimuth, elevation });
  fc.pivot = pivot.slice();
  fc.orbitDistance = distance;
  fc._forgetGround();
  if (box) fc.setBox(box);
  return { camera, fc };
}

/**
 * The frame loop's part for a fly camera: a clock, and a probe asked for by the camera's own rules (`probeQuery`), answered `lag`
 * ms later with `groundOf(x, z)`, the height of the surface under the point or null, found only below the height the probe starts at.
 * `probes` lists every probe sent.
 */
function loopOf(fc, groundOf, lag = 20) {
  const sim = {
    clock: 1000, probes: [], pending: null,
    tick() {
      sim.clock += TICK;
      if (sim.pending && sim.clock >= sim.pending.at) { const y = sim.pending.y; sim.pending = null; fc.probeResult(y); }
      const q = fc.probeQuery(sim.clock);
      if (q) {
        fc.probeSent(sim.clock, q);
        sim.probes.push({ at: sim.clock, q });
        const y = groundOf(q.x, q.z);
        sim.pending = { at: sim.clock + lag, y: y !== null && y <= q.top ? y : null };
      }
    },
    /** `n` ticks, each after `move(i)` (the user's input of that tick). */
    run(n, move = null) { for (let i = 0; i < n; i++) { if (move) move(i); sim.tick(); } },
  };
  return sim;
}

/** The camera knows the ground `y` at `at` ([x, z], by default under its eye), as a probe would have told it. */
function learn(fc, y, at = [fc.camera.eye[0], fc.camera.eye[2]]) {
  fc.ground = y;
  fc.groundAt = at;
  fc.groundTop = y;
  fc.groundFound = true;
}

const atLeast = MIN_EYE_ABOVE_GROUND - 1e-9;

const cube = (centre, half) => ({ min: centre.map((v) => v - half), max: centre.map((v) => v + half), cube: true });

/** Frame each box from each view at each aspect and check what the picture shows (worked out here from the eye in f64). */
async function checkFraming(ctx, boxes) {
  const views = [
    ['oblique', { yaw: 0.7, pitch: -0.6 }],
    ['straight ahead', { yaw: 2.2, pitch: 0 }],
    ['top', null],
    ['right', null],
  ];
  for (const aspect of [16 / 9, 4 / 3, 1, 0.5]) {
    for (const [boxName, box] of Object.entries(boxes)) {
      for (const [viewName, pose] of views) {
        const what = `${boxName}, ${viewName}, aspect ${aspect.toFixed(2)}`;
        const camera = new Camera();
        const fc = new FlyCam(camera);
        if (pose) camera.setPose({ eye: [7, 3, 9], ...pose });
        else { fc.viewFrom(viewName); camera.eye = [7, 3, 9]; }
        const f0 = camera.forward;
        const yaw0 = camera.yaw;
        const pitch0 = camera.pitch;
        ctx.eq(fc.frameBox(box.min, box.max, aspect), true, `${what}: framed`);
        const f1 = camera.forward;
        for (let c = 0; c < 3; c++) ctx.eq(f1[c], f0[c], `${what}: the view direction is kept, component ${c}`);
        ctx.eq(camera.yaw, yaw0, `${what}: yaw kept`);
        ctx.eq(camera.pitch, pitch0, `${what}: pitch kept`);
        const centre = [0, 1, 2].map((c) => (box.min[c] + box.max[c]) / 2);
        ctx.near(gap(fc.pivot, centre), 0, 1e-9, `${what}: the pivot is the centre of the box`);
        ctx.near(gap(camera.eye, centre), fc.orbitDistance, 1e-6, `${what}: the orbit distance is the distance to the pivot`);
        ctx.eq(fc.mode, 'orbit', `${what}: orbit mode`);
        // how much of the half-width and half-height of the picture each corner takes, worked out from the eye in f64
        const r = camera.right;
        const u = camera.up;
        const tanY = Math.tan(camera.fovY / 2);
        const tanX = tanY * aspect;
        let fx = 0;
        let fy = 0;
        let minDepth = Infinity;
        for (let k = 0; k < 8; k++) {
          const rel = [0, 1, 2].map((c) => (k & (1 << c) ? box.max[c] : box.min[c]) - camera.eye[c]);
          const z = dot(rel, f1);
          minDepth = Math.min(minDepth, z);
          fx = Math.max(fx, Math.abs(dot(rel, r)) / (z * tanX));
          fy = Math.max(fy, Math.abs(dot(rel, u)) / (z * tanY));
        }
        const fill = Math.max(fx, fy);
        ctx.assert(minDepth > 0, `${what}: the whole box is in front of the eye`);
        ctx.assert(camera.near >= 0.001 && camera.near <= 0.1, `${what}: the near distance ${camera.near} is between 1 mm and the default`);
        ctx.assert(minDepth >= 3.99 * camera.near, `${what}: the nearest corner (${minDepth} m) is at least four near distances away, so nothing is clipped`);
        if (box.cube && box.max[0] - box.min[0] >= 0.5) ctx.eq(camera.near, 0.1, `${what}: a cube of half a metre or more leaves the near distance alone`);
        ctx.assert(fill >= 0.8 && fill <= 1.0001, `${what}: the box fills ${(fill * 100).toFixed(1)} % of the picture along its limiting direction (want 80 to 100)`);
      }
    }
  }
}

const bigBoxes = {
  'a 1 m cube': cube([0, 0, 0], 0.5),
  'a 1 m cube 20 km out': cube([20000, 1.5, -20000], 0.5),
  'a 5 km cube': cube([0, 0, 0], 2500),
  'a 5 km cube 20 km out': cube([-20000, 2500, 20000], 2500),
  'a 5 km by 20 m by 40 m slab 20 km out': { min: [17500, 0, 19980], max: [22500, 20, 20020], cube: false },
  'a 1 m by 1 mm by 1 m sheet': { min: [100, 5, 5], max: [101, 5.001, 6], cube: false },
};
const smallBoxes = {
  'a 10 cm cube': cube([0, 0, 0], 0.05),
  'a 5 cm cube': cube([3, 1, -2], 0.025),
  'a 1 cm cube': cube([-3, 1, 2], 0.005),
  'a 1 cm cube 20 km out': cube([20000, 1.5, -20000], 0.005),
};

export const tests = [
  {
    name: 'flycam: one second of walking forward moves 1.4 m horizontally at any pitch, driving 14 m, and a diagonal is no faster',
    break: 'flycam-walk-follows-pitch',
    rule: async (ctx) => {
      for (const pitch of [-80 * deg, -30 * deg, 0, 45 * deg, 85 * deg]) {
        for (const [mode, speed] of [['walk', 1.4], ['drive', 14]]) {
          const { camera, fc } = make(mode, { pitch });
          const from = camera.eye.slice();
          hold(fc, { forward: true }, 1);
          ctx.near(horizontal(from, camera.eye), speed, 1e-9, `${mode} at pitch ${pitch / deg} degrees: horizontal distance in 1 s`);
          ctx.near(camera.eye[1], from[1], 1e-12, `${mode}: the height does not change with the pitch`);
          // forward is the way the view points once the pitch is dropped: x = -sin(yaw), z = -cos(yaw)
          ctx.near(camera.eye[0] - from[0], -Math.sin(0.8) * speed, 1e-9, `${mode}: direction x`);
          ctx.near(camera.eye[2] - from[2], -Math.cos(0.8) * speed, 1e-9, `${mode}: direction z`);
        }
      }
      const { camera, fc } = make('walk', { pitch: 20 * deg });
      const from = camera.eye.slice();
      hold(fc, { forward: true, right: true }, 1);
      ctx.near(horizontal(from, camera.eye), 1.4, 1e-9, 'forward and right together are still 1.4 m/s');
      const back = make('walk', { pitch: 20 * deg });
      const b0 = back.camera.eye.slice();
      hold(back.fc, { back: true }, 1);
      ctx.near(back.camera.eye[0] - b0[0], Math.sin(0.8) * 1.4, 1e-9, 'backward is the opposite way');
      const left = make('walk', { yaw: 0 });
      hold(left.fc, { left: true }, 1);
      ctx.near(left.camera.eye[0] - 10, -1.4, 1e-9, 'left, looking along -z, is -x');
      const both = make('walk');
      const c0 = both.camera.eye.slice();
      hold(both.fc, { forward: true, back: true }, 1);
      ctx.near(horizontal(c0, both.camera.eye), 0, 1e-12, 'opposite keys cancel');
    },
  },
  {
    name: 'flycam: the distance covered in a second is the same at 30, 60 and 144 frames per second',
    break: 'flycam-speed-ignores-dt',
    rule: async (ctx) => {
      for (const mode of ['walk', 'drive', 'free']) {
        const base = mode === 'walk' ? 1.4 : 14;
        const dist = [];
        for (const fps of [30, 60, 144]) {
          const { camera, fc } = make(mode);
          const from = camera.eye.slice();
          hold(fc, { forward: true }, 1, fps);
          dist.push(Math.hypot(camera.eye[0] - from[0], camera.eye[1] - from[1], camera.eye[2] - from[2]));
        }
        for (const d of dist) ctx.near(d, base, 1e-9, `${mode}: distance in one second at 30, 60 and 144 frames per second: ${dist}`);
      }
    },
  },
  {
    name: 'flycam: a stalled frame (several seconds in one step) moves no more than the capped step',
    break: 'flycam-dt-uncapped',
    rule: async (ctx) => {
      for (const [mode, speed] of [['walk', 1.4], ['drive', 14], ['free', 14]]) {
        const { camera, fc } = make(mode);
        const from = camera.eye.slice();
        fc.update(5, { ...noIntents(), forward: true });
        const d = Math.hypot(camera.eye[0] - from[0], camera.eye[1] - from[1], camera.eye[2] - from[2]);
        ctx.near(d, speed * MAX_DT, 1e-9, `${mode}: a 5 s step moves ${d} m`);
      }
    },
  },
  {
    name: 'flycam: the modifier makes walking, driving and flying ten times faster, and only while it is held',
    break: 'flycam-modifier-ignored',
    rule: async (ctx) => {
      for (const [mode, speed] of [['walk', 1.4], ['drive', 14], ['free', 14]]) {
        const { camera, fc } = make(mode);
        const from = camera.eye.slice();
        hold(fc, { forward: true, fast: true }, 1);
        const d = Math.hypot(camera.eye[0] - from[0], camera.eye[1] - from[1], camera.eye[2] - from[2]);
        ctx.near(d, speed * 10, 1e-9, `${mode} with the modifier`);
        const mid = camera.eye.slice();
        hold(fc, { forward: true }, 1);
        ctx.near(Math.hypot(camera.eye[0] - mid[0], camera.eye[1] - mid[1], camera.eye[2] - mid[2]), speed, 1e-9, `${mode} after it is released`);
        ctx.eq(fc.fast, false, `${mode}: the speed reading drops the modifier`);
      }
    },
  },
  {
    name: 'flycam: pitch stops short of straight up and down, yaw wraps, and moving the mouse right turns right and down looks down',
    break: 'flycam-pitch-unclamped',
    rule: async (ctx) => {
      const { camera, fc } = make('free', { yaw: 0, pitch: 0 });
      fc.update(1 / 60, { ...noIntents(), lookDx: 100 });
      ctx.assert(camera.yaw < 0, 'the mouse moving right turns the view right (yaw goes down)');
      ctx.assert(camera.forward[0] > 0, 'turned right from -z means looking towards +x');
      fc.update(1 / 60, { ...noIntents(), lookDy: 50 });
      ctx.assert(camera.pitch < 0 && camera.forward[1] < 0, 'the mouse moving down looks down');
      for (let i = 0; i < 20; i++) fc.update(1 / 60, { ...noIntents(), lookDy: -1000 });
      ctx.assert(camera.pitch <= MAX_PITCH + 1e-12, `looking up stops at ${MAX_PITCH / deg} degrees; it reached ${camera.pitch / deg}`);
      ctx.near(camera.pitch, MAX_PITCH, 1e-12, 'looking up far enough reaches the limit');
      for (let i = 0; i < 20; i++) fc.update(1 / 60, { ...noIntents(), lookDy: 1000 });
      ctx.near(camera.pitch, -MAX_PITCH, 1e-12, 'looking down stops at the same angle');
      ctx.assert(MAX_PITCH < Math.PI / 2 - 0.01, 'the limit is short of straight up');
      for (let i = 0; i < 400; i++) {
        fc.update(1 / 60, { ...noIntents(), lookDx: 137 });
        ctx.assert(camera.yaw > -Math.PI - 1e-12 && camera.yaw <= Math.PI + 1e-12, `yaw ${camera.yaw} is outside one turn`);
      }
      // the view direction is a unit vector the whole time
      ctx.near(Math.hypot(...camera.forward), 1, 1e-12, 'forward is a unit vector');
    },
  },
  {
    name: 'flycam: switching mode keeps the eye and the view direction; walk and drive then settle onto the ground, orbit turns round a point ahead',
    break: 'flycam-mode-switch-jumps',
    rule: async (ctx) => {
      const { camera, fc } = make('orbit', { eye: [120.5, 45.25, -33.125], yaw: 2.2, pitch: -0.5 });
      const eye = camera.eye.slice();
      const forward = camera.forward;
      for (const mode of ['walk', 'drive', 'free', 'walk', 'orbit', 'free']) {
        fc.setMode(mode);
        ctx.eq(fc.mode, mode, 'the mode');
        for (let c = 0; c < 3; c++) ctx.eq(camera.eye[c], eye[c], `${mode}: eye ${c} is exactly where it was`);
        for (let c = 0; c < 3; c++) ctx.near(camera.forward[c], forward[c], 1e-12, `${mode}: view direction ${c}`);
      }
      // nothing is known about the ground yet, so walking does not move the eye: it stays until the probe answers
      fc.setMode('walk');
      hold(fc, {}, 1);
      ctx.eq(camera.eye[1], eye[1], 'no ground known: the height is kept');
      const q = fc.probeQuery(1000);
      ctx.assert(q !== null, 'a probe is owed after the switch');
      ctx.eq(q.top, eye[1], 'with no ground known the probe starts at the eye');
      fc.probeSent(1000, q);
      fc.probeResult(2);
      hold(fc, {}, 2);
      ctx.near(camera.eye[1], 2 + 1.6, 1e-3, 'walking: the eye settles 1.6 m above the ground');
      fc.setMode('drive');
      hold(fc, {}, 2);
      ctx.near(camera.eye[1], 2 + 1.2, 1e-3, 'driving: the eye settles 1.2 m above the ground');
      // back to orbit: the pivot is ahead of the eye along the view
      fc.setMode('orbit');
      const e2 = camera.eye.slice();
      fc.orbit(0.4, 0.1);
      ctx.near(Math.hypot(camera.eye[0] - fc.pivot[0], camera.eye[1] - fc.pivot[1], camera.eye[2] - fc.pivot[2]), fc.orbitDistance, 1e-9, 'orbit keeps its distance');
      ctx.assert(Math.hypot(camera.eye[0] - e2[0], camera.eye[1] - e2[1], camera.eye[2] - e2[2]) > 1, 'orbit moved the eye');
    },
  },
  {
    name: 'flycam: free flight goes along the view direction, E and Q go up and down in the world',
    break: 'flycam-free-horizontal',
    rule: async (ctx) => {
      const { camera, fc } = make('free', { yaw: 0.3, pitch: 40 * deg });
      const from = camera.eye.slice();
      const f = camera.forward;
      hold(fc, { forward: true }, 1);
      for (let c = 0; c < 3; c++) ctx.near(camera.eye[c] - from[c], f[c] * 14, 1e-9, `free flight along forward, component ${c}`);
      const mid = camera.eye.slice();
      hold(fc, { up: true }, 1);
      ctx.near(camera.eye[1] - mid[1], 14, 1e-9, 'E rises at the speed');
      ctx.near(horizontal(mid, camera.eye), 0, 1e-12, 'E does not move sideways');
      hold(fc, { down: true }, 0.5);
      ctx.near(camera.eye[1] - mid[1], 7, 1e-9, 'Q goes down');
      const walk = make('walk', { pitch: 40 * deg });
      const w0 = walk.camera.eye.slice();
      hold(walk.fc, { up: true }, 1);
      ctx.near(walk.camera.eye[1], w0[1], 1e-12, 'walking has no up key');
    },
  },
  {
    name: 'flycam: in free mode the wheel scales the speed (starting at 14 m/s); walk and drive ignore it',
    break: 'flycam-wheel-ignored',
    rule: async (ctx) => {
      const { camera, fc } = make('free');
      ctx.eq(fc.baseSpeed(), 14, 'the free speed starts at 14 m/s');
      fc.wheel(-100);
      ctx.assert(fc.baseSpeed() > 14 * 1.1, `a wheel notch forward makes it faster: ${fc.baseSpeed()}`);
      const faster = fc.baseSpeed();
      const from = camera.eye.slice();
      hold(fc, { forward: true }, 1);
      ctx.near(Math.hypot(camera.eye[0] - from[0], camera.eye[1] - from[1], camera.eye[2] - from[2]), faster, 1e-9, 'the distance in a second is the new speed');
      fc.wheel(100);
      fc.wheel(100);
      ctx.assert(fc.baseSpeed() < 14, 'two notches back make it slower than the start');
      for (let i = 0; i < 200; i++) fc.wheel(100);
      ctx.assert(fc.baseSpeed() > 0 && fc.baseSpeed() <= 14, `the speed stays positive: ${fc.baseSpeed()}`);
      for (const mode of ['walk', 'drive']) {
        const m = make(mode);
        const speed = m.fc.baseSpeed();
        m.fc.wheel(-300);
        ctx.eq(m.fc.baseSpeed(), speed, `${mode} ignores the wheel`);
      }
    },
  },
  {
    name: 'flycam: the eye height follows the ground height smoothly: a 0.15 m step is a glide over about half a second, never a jump',
    break: 'flycam-height-snaps',
    rule: async (ctx) => {
      const { camera, fc } = make('walk', { eye: [0, 1.6, 0] });
      let clock = 0;
      const answer = (y) => {
        clock += 1000;
        camera.eye = [camera.eye[0] + 0.5, camera.eye[1], camera.eye[2]]; // a probe is only asked for after the eye moved
        const q = fc.probeQuery(clock);
        ctx.assert(q !== null, 'a probe was due');
        fc.probeSent(clock, q);
        fc.probeResult(y);
      };
      answer(0);
      hold(fc, {}, 1);
      ctx.near(camera.eye[1], 1.6, 1e-9, 'standing on flat ground at 1.6 m');
      answer(0.15); // the step
      let last = camera.eye[1];
      let biggest = 0;
      let reached = -1;
      for (let i = 1; i <= 120; i++) {
        fc.update(1 / 60, noIntents());
        biggest = Math.max(biggest, Math.abs(camera.eye[1] - last));
        last = camera.eye[1];
        if (reached < 0 && Math.abs(camera.eye[1] - 1.75) < 0.005) reached = i / 60;
      }
      ctx.assert(biggest < 0.03, `the largest height change in one frame was ${biggest} m (a jolt)`);
      ctx.assert(reached > 0.2 && reached < 1, `the eye got within 5 mm of the new height after ${reached} s`);
      ctx.near(camera.eye[1], 0.15 + 1.6, 1e-3, 'it settles at the ground plus 1.6 m');
      ctx.eq(fc.easing, false, 'easing ends once the eye is there');
      ctx.eq(fc.busy(), false, 'nothing left to do: the frame loop may stop');
      // the same at 30 frames per second
      const slow = make('walk', { eye: [0, 1.75, 0] });
      slow.fc.setMode('walk');
      const q = slow.fc.probeQuery(5000);
      slow.fc.probeSent(5000, q);
      slow.fc.probeResult(0.15);
      const heights = [];
      for (let i = 0; i < 30; i++) { slow.fc.update(1 / 30, noIntents()); heights.push(slow.camera.eye[1]); }
      ctx.near(heights[29], 1.75, 1e-3, 'a 30 fps run stays at the same height on level ground');
    },
  },
  {
    name: 'flycam: a ground probe is asked for about every 100 ms, only while walking or driving and moving, once after a switch or a jump, one at a time, and from just above the last ground',
    break: 'probe-interval-ignored',
    rule: async (ctx) => {
      const { camera, fc } = make('free', { eye: [0, 30, 0], yaw: 0, pitch: 0 });
      ctx.eq(fc.probeQuery(0), null, 'no probe in free mode');
      fc.setMode('walk');
      const q = fc.probeQuery(0);
      ctx.assert(q !== null && q.top === 30 && q.x === 0 && q.z === 0, `the first probe starts at the eye: ${JSON.stringify(q)}`);
      fc.probeSent(0, q);
      ctx.eq(fc.probeQuery(500), null, 'none while one is in flight');
      fc.probeResult(0);
      ctx.eq(fc.probeQuery(1000), null, 'standing still: no probe');
      hold(fc, {}, 1);
      // moving: the next one is not before 100 ms have passed since the last
      fc.update(1 / 60, { ...noIntents(), forward: true });
      ctx.eq(fc.probeQuery(50), null, 'too soon after the last (50 ms)');
      const next = fc.probeQuery(PROBE_INTERVAL_MS + 1);
      ctx.assert(next !== null, 'after 100 ms a probe is asked for');
      ctx.near(next.top, 0 + MAX_STEP_UP + STEP_UP_PER_METRE * horizontal([0, 0, 0], camera.eye), 1e-12, 'it starts 0.5 m, plus a little for the distance moved, above the ground found last');
      ctx.assert(Math.abs(next.z - camera.eye[2]) < 1e-12 && Math.abs(next.x - camera.eye[0]) < 1e-12, 'under the eye');
      fc.probeSent(PROBE_INTERVAL_MS + 1, next);
      fc.probeResult(0);
      ctx.eq(fc.probeQuery(5000), null, 'the eye has not moved since the last probe');
      // a jump: the old ground says nothing about the new place; one probe, from the eye
      fc.jump({ eye: [500, 12, 500], forward: [0, 0, -1], yfov: 1, znear: 0.1 });
      const j = fc.probeQuery(6000);
      ctx.assert(j !== null && j.top === 12 && j.x === 500, `after a jump a probe from the eye: ${JSON.stringify(j)}`);
      // an answer to a probe that was asked before the jump is dropped
      fc.probeSent(6000, j);
      fc.jump({ eye: [900, 3, 900], forward: [0, 0, -1], yfov: 1, znear: 0.1 });
      fc.probeResult(77);
      ctx.eq(fc.ground, null, 'a stale answer is not taken for the ground of the new place');
      ctx.assert(fc.probeQuery(7000) !== null, 'and a new probe is owed');
    },
  },
  {
    name: 'flycam: the probe starts above the last ground by 0.5 m plus 0.3 m for every metre moved since the probe that found it, but by 3 m at most',
    break: 'probe-start-ignores-distance',
    rule: async (ctx) => {
      const { camera, fc } = make('walk', { eye: [0, 10, 0], yaw: 0, pitch: 0 });
      const first = fc.probeQuery(0);
      ctx.eq(first.top, 10, 'nothing is known yet: from the eye');
      fc.probeSent(0, first);
      fc.probeResult(4);
      let clock = 1000;
      const topAt = (x, z) => { camera.eye = [x, 10, z]; clock += 1000; const q = fc.probeQuery(clock); ctx.assert(q !== null, `a probe was due at (${x}, ${z})`); return q.top; };
      ctx.near(topAt(0.5, 0), 4 + 0.5 + 0.3 * 0.5, 1e-9, '0.5 m on');
      ctx.near(topAt(3, 4), 4 + 0.5 + 0.3 * 5, 1e-9, '5 m on, diagonally: the horizontal distance counts');
      ctx.near(topAt(0, -7), 4 + 0.5 + 0.3 * 7, 1e-9, '7 m on, the other way');
      ctx.near(topAt(10, 0), 4 + MAX_PROBE_ALLOWANCE, 1e-9, '10 m on: capped at 3 m above the ground');
      ctx.near(topAt(1000, 0), 4 + MAX_PROBE_ALLOWANCE, 1e-9, 'a long way on: still 3 m');
      // a probe that found nothing does not move the reference: the distance is still from the probe that found the ground
      camera.eye = [1, 10, 0];
      clock += 1000;
      fc.probeSent(clock, fc.probeQuery(clock));
      fc.probeResult(null);
      ctx.eq(fc.ground, 4, 'no ground found: the ground it knows is kept');
      ctx.near(topAt(2, 0), 4 + 0.5 + 0.3 * 2, 1e-9, 'counted from the probe that found the ground, not from the empty one');
      camera.eye = [2, 10, 0];
      clock += 1000;
      fc.probeSent(clock, fc.probeQuery(clock));
      fc.probeResult(4.2);
      ctx.near(topAt(3, 0), 4.2 + 0.5 + 0.3 * 1, 1e-9, 'the new ground is the reference from now on');
      // a jump forgets the ground: from the eye again
      fc.jump({ eye: [50, 12, 50], forward: [0, 0, -1], yfov: 1, znear: 0.1 });
      ctx.eq(topAt(50, 50), 10, 'after a jump nothing is known: from the eye');
    },
  },
  {
    name: 'flycam: entering orbit from walk, drive or free puts the pivot 10 m ahead of the eye, however far away the start view was, so dragging and the wheel work close by',
    break: 'orbit-pivot-stale-distance',
    rule: async (ctx) => {
      const camera = new Camera();
      const fc = new FlyCam(camera);
      fc.home({ cameras: [], box: { min: [-600, 0, -600], max: [600, 80, 600] } }, 16 / 9);
      ctx.assert(fc.orbitDistance > 1000, `the start view of a big file is far away: ${fc.orbitDistance} m`);
      for (const from of ['walk', 'drive', 'free']) {
        fc.setMode(from);
        camera.setPose({ eye: [100, 3, -40], yaw: 0.7, pitch: -0.1 });
        fc.setMode('orbit');
        const f = camera.forward;
        ctx.near(fc.orbitDistance, ORBIT_PIVOT_DISTANCE, 1e-9, `from ${from}: the orbit distance`);
        for (let c = 0; c < 3; c++) ctx.near(fc.pivot[c], camera.eye[c] + f[c] * ORBIT_PIVOT_DISTANCE, 1e-9, `from ${from}: the pivot is 10 m ahead, component ${c}`);
        const e0 = camera.eye.slice();
        fc.orbit(-100 * 0.005, 0); // a drag of 100 px, as the page turns it into radians
        const swing = Math.hypot(camera.eye[0] - e0[0], camera.eye[1] - e0[1], camera.eye[2] - e0[2]);
        ctx.assert(swing < ORBIT_PIVOT_DISTANCE, `from ${from}: a 100 px drag swings the eye ${swing.toFixed(1)} m (it turns round a point 10 m away)`);
        fc.wheel(-500);
        ctx.assert(fc.orbitDistance < ORBIT_PIVOT_DISTANCE, `from ${from}: the wheel moves towards the pivot, ${fc.orbitDistance.toFixed(2)} m now`);
      }
      // orbit to orbit changes nothing
      const keep = fc.orbitDistance;
      fc.setMode('orbit');
      ctx.eq(fc.orbitDistance, keep, 'choosing orbit while in orbit keeps the zoom');
    },
  },
  {
    name: 'flycam: orbit and zoom are operations on the one camera state: the eye turns round a point and keeps its distance; the wheel moves along the line to it',
    break: 'orbit-distance-drifts',
    rule: async (ctx) => {
      const camera = new Camera();
      const fc = new FlyCam(camera);
      fc.home({ cameras: [], box: { min: [-50, 0, -50], max: [50, 20, 50] } }, 16 / 9);
      const pivot = fc.pivot.slice();
      const d0 = fc.orbitDistance;
      ctx.assert(d0 > 10, `the start view is some distance away: ${d0}`);
      const away = () => Math.hypot(camera.eye[0] - pivot[0], camera.eye[1] - pivot[1], camera.eye[2] - pivot[2]);
      ctx.near(away(), d0, 1e-9, 'the eye is the start distance from the pivot');
      for (let i = 0; i < 50; i++) {
        fc.orbit(0.11, (i % 2 ? 0.07 : -0.05));
        ctx.near(away(), d0, 1e-6, `after ${i + 1} orbit steps the distance is unchanged`);
        const f = camera.forward;
        const to = [pivot[0] - camera.eye[0], pivot[1] - camera.eye[1], pivot[2] - camera.eye[2]];
        const l = Math.hypot(...to);
        for (let c = 0; c < 3; c++) ctx.near(f[c], to[c] / l, 1e-9, 'the view keeps looking at the pivot');
      }
      for (let i = 0; i < 100; i++) fc.orbit(0, 0.1);
      ctx.assert(camera.pitch >= -MAX_PITCH - 1e-12, 'raising the eye stops short of straight down');
      fc.wheel(-500);
      ctx.assert(away() < d0 * 0.7 && away() > 0, `the wheel moves in: ${away()} from ${d0}`);
      ctx.near(fc.orbitDistance, away(), 1e-9, 'the orbit distance follows the wheel');
      const moved = camera.eye.slice();
      fc.orbit(0.2, -0.8);
      ctx.assert(Math.hypot(camera.eye[0] - moved[0], camera.eye[1] - moved[1], camera.eye[2] - moved[2]) > 1, 'orbiting after zooming moves the eye');
      ctx.near(away(), fc.orbitDistance, 1e-6, 'at the new distance');
      fc.wheel(100000);
      ctx.assert(away() > d0, 'and the wheel can move away again');
      // the camera is a state of eye, yaw, pitch, fovY and near that the public camera shape follows
      const s = camera.snapshot();
      ctx.eq(s.position.join(), camera.eye.join(), 'snapshot position');
      ctx.near(Math.hypot(...s.forward), 1, 1e-12, 'snapshot forward is a unit vector');
      ctx.near(s.forward[0] * s.up[0] + s.forward[1] * s.up[1] + s.forward[2] * s.up[2], 0, 1e-12, 'up is square to forward');
      ctx.assert(s.up[1] > 0, 'up points up');
      ctx.eq(s.fovY, camera.fovY, 'snapshot fovY');
      ctx.eq(s.near, camera.near, 'snapshot near');
    },
  },
  {
    name: 'flycam: viewFrom looks at the pivot from the front, back, right, left, top and bottom as Blender does (in glTF axes), keeping the pivot and the distance',
    break: 'view-front-axis-sign',
    rule: async (ctx) => {
      // worked out here from Blender's views and its glTF export with +Y up (x = x, y = z, z = -y): the direction each looks along, and the top of the picture
      const expected = {
        front: { forward: [0, 0, -1], up: [0, 1, 0] },
        back: { forward: [0, 0, 1], up: [0, 1, 0] },
        right: { forward: [-1, 0, 0], up: [0, 1, 0] },
        left: { forward: [1, 0, 0], up: [0, 1, 0] },
        top: { forward: [0, -1, 0], up: [0, 0, -1] },
        bottom: { forward: [0, 1, 0], up: [0, 0, 1] },
      };
      const camera = new Camera();
      const fc = new FlyCam(camera);
      fc.home({ cameras: [], box: { min: [-50, 0, -50], max: [50, 20, 50] } }, 16 / 9);
      fc.pivot = [12.5, 3, -7.25];
      fc.orbitDistance = 40;
      camera.setView({ target: fc.pivot, distance: 40, azimuth: 1.3, elevation: 0.4 });
      for (const id of ['front', 'right', 'top', 'back', 'left', 'bottom', 'front', 'top', 'bottom', 'right']) {
        fc.viewFrom(id);
        const f = camera.forward;
        const u = camera.up;
        for (let c = 0; c < 3; c++) {
          ctx.near(f[c], expected[id].forward[c], 1e-12, `${id}: forward component ${c}`);
          ctx.near(u[c], expected[id].up[c], 1e-12, `${id}: up component ${c}`);
        }
        // Blender shows X to the right in Front, Back-mirrored, Top and Bottom, Y to the right in Right: right = forward x up
        const r = camera.right;
        const want = [f[1] * u[2] - f[2] * u[1], f[2] * u[0] - f[0] * u[2], f[0] * u[1] - f[1] * u[0]];
        for (let c = 0; c < 3; c++) ctx.near(r[c], want[c], 1e-12, `${id}: the picture is not mirrored, right component ${c}`);
        ctx.eq(fc.pivot.join(), '12.5,3,-7.25', `${id}: the pivot stays`);
        ctx.near(gap(camera.eye, fc.pivot), 40, 1e-9, `${id}: the distance stays`);
        ctx.near(fc.orbitDistance, 40, 1e-9, `${id}: the orbit distance stays`);
        for (let c = 0; c < 3; c++) ctx.near(camera.eye[c], fc.pivot[c] - expected[id].forward[c] * 40, 1e-9, `${id}: the eye is on the side it looks from, component ${c}`);
        ctx.eq(fc.mode, 'orbit', `${id}: orbit mode`);
      }
      // from a fly mode the pivot is taken ahead of the eye first, as entering orbit does, and the view then goes round it
      for (const mode of ['walk', 'drive', 'free']) {
        fc.setMode(mode);
        camera.setPose({ eye: [500, 30, -80], yaw: 0.9, pitch: -0.2 });
        const ahead = camera.forward.map((v, c) => camera.eye[c] + v * ORBIT_PIVOT_DISTANCE);
        fc.viewFrom('right');
        ctx.eq(fc.mode, 'orbit', `from ${mode}: the view is an orbit view`);
        ctx.near(gap(fc.pivot, ahead), 0, 1e-9, `from ${mode}: the pivot is ${ORBIT_PIVOT_DISTANCE} m ahead of where the eye was`);
        ctx.near(gap(camera.eye, fc.pivot), ORBIT_PIVOT_DISTANCE, 1e-9, `from ${mode}: at that distance`);
        ctx.near(camera.forward[0], -1, 1e-12, `from ${mode}: looking along -x`);
      }
      // an id that is not a view is refused, and nothing moves
      const before = camera.eye.slice();
      let thrown = null;
      try { fc.viewFrom('diagonal'); } catch (e) { thrown = e; }
      ctx.assert(thrown && /unknown view/.test(thrown.message), 'an unknown view throws');
      ctx.eq(camera.eye.join(), before.join(), 'and the eye stays');
      // the same view twice is the same camera, bit for bit
      fc.viewFrom('top');
      const a = camera.pose();
      fc.viewFrom('top');
      const b = camera.pose();
      ctx.eq(JSON.stringify(a), JSON.stringify(b), 'Top twice is the same pose');
      // after Top the wheel and orbit work: the mouse leaves the pole, the distance stays
      fc.wheel(-300);
      const d = gap(camera.eye, fc.pivot);
      fc.orbit(0.2, -0.3);
      ctx.near(gap(camera.eye, fc.pivot), d, 1e-9, 'orbit after Top keeps the distance');
      ctx.near(camera.pitch, -Math.PI / 2 + 0.3, 1e-12, 'orbit after Top leaves the pole by the way the mouse went');
    },
  },
  {
    name: 'flycam: frameBox fills 80 to 100 % of the picture along its limiting direction for boxes of 1 m and 5 km, at the origin and 20 km away, keeping the view direction and centring the pivot',
    break: 'frame-box-half-fov',
    rule: async (ctx) => {
      await checkFraming(ctx, bigBoxes);
      // a box with a missing or reversed corner is refused and nothing moves
      const camera = new Camera();
      const fc = new FlyCam(camera);
      fc.pivot = [1, 2, 3];
      const before = JSON.stringify([camera.pose(), fc.pivot, fc.orbitDistance, fc.mode]);
      for (const [min, max] of [[[0, 0, 0], [NaN, 1, 1]], [[0, 0, 0], [Infinity, 1, 1]], [[2, 0, 0], [1, 1, 1]], [[0, 0, 0], [1, 1]]]) {
        ctx.eq(fc.frameBox(min, max, 1.5), false, `a bad box ${min} .. ${max} is refused`);
      }
      ctx.eq(JSON.stringify([camera.pose(), fc.pivot, fc.orbitDistance, fc.mode]), before, 'and nothing changed');
    },
  },
  {
    name: 'flycam: frameBox fills 80 to 100 % for boxes of 10 cm, 5 cm and 1 cm by lowering the near distance, which a fly mode, going home or a camera of the file gives back',
    break: 'frame-small-box-near-floor',
    rule: async (ctx) => {
      await checkFraming(ctx, smallBoxes);
      // a small box lowers the near distance; a mode that walks, a camera of the file or going home gives the old one back
      const small = new Camera();
      const sf = new FlyCam(small);
      sf.home({ cameras: [], box: { min: [-5, 0, -5], max: [5, 2, 5] } }, 16 / 9);
      const home = small.near;
      ctx.eq(sf.frameBox([0, 0, 0], [0.05, 0.05, 0.05], 16 / 9), true, 'a 5 cm box is framed');
      ctx.assert(small.near < home / 2, `the near distance went down for a 5 cm box: ${small.near}`);
      ctx.eq(sf.frameBox([0, 0, 0], [0.01, 0.01, 0.01], 16 / 9), true, 'then a 1 cm box');
      ctx.assert(small.near < 0.01, `and lower for a 1 cm box: ${small.near}`);
      ctx.eq(sf.frameBox([0, 0, 0], [8, 8, 8], 16 / 9), true, 'then a big box');
      ctx.eq(small.near, home, 'a big box after a small one has the old near distance again');
      sf.frameBox([0, 0, 0], [0.01, 0.01, 0.01], 16 / 9);
      for (const mode of ['walk', 'drive', 'free']) {
        sf.setMode('orbit');
        sf.frameBox([0, 0, 0], [0.01, 0.01, 0.01], 16 / 9);
        ctx.assert(small.near < 0.01, `before ${mode}: lowered`);
        sf.setMode(mode);
        ctx.eq(small.near, home, `${mode} gets the old near distance back`);
      }
      sf.setMode('orbit');
      sf.frameBox([0, 0, 0], [0.01, 0.01, 0.01], 16 / 9);
      sf.home({ cameras: [], box: { min: [-5, 0, -5], max: [5, 2, 5] } }, 16 / 9);
      ctx.eq(small.near, home, 'going home gives the old near distance back');
      sf.frameBox([0, 0, 0], [0.01, 0.01, 0.01], 16 / 9);
      sf.jump({ eye: [0, 1, 5], forward: [0, 0, -1], yfov: 1, znear: 0.3 });
      ctx.eq(small.near, 0.3, 'a camera of the file brings its own near distance');
    },
  },
  {
    name: 'flycam: pan moves the eye and the pivot by the same vector, in the view plane, scaled by the distance; the view direction and the distance stay',
    break: 'pan-moves-eye-only',
    rule: async (ctx) => {
      for (const [where, pivot] of [['at the origin', [0, 0, 0]], ['20 km out', [20000, 40, -20000]]]) {
        for (const view of ['oblique', 'top', 'front']) {
          const camera = new Camera();
          const fc = new FlyCam(camera);
          camera.setView({ target: pivot, distance: 10, azimuth: 0.8, elevation: 0.5 });
          fc.pivot = pivot.slice();
          fc.orbitDistance = 10;
          if (view !== 'oblique') fc.viewFrom(view);
          const what = `${where}, ${view}`;
          const f = camera.forward;
          const r = camera.right;
          const u = camera.up;
          const h10 = 2 * 10 * Math.tan(camera.fovY / 2); // the height of the view at the pivot, 10 m away
          const e0 = camera.eye.slice();
          const p0 = fc.pivot.slice();
          fc.pan(0.25, -0.1);
          const de = [0, 1, 2].map((c) => camera.eye[c] - e0[c]);
          const dp = [0, 1, 2].map((c) => fc.pivot[c] - p0[c]);
          for (let c = 0; c < 3; c++) ctx.near(de[c], dp[c], 1e-9, `${what}: the eye and the pivot move by the same vector, component ${c}`);
          ctx.assert(Math.hypot(...de) > 1, `${what}: it moved (${Math.hypot(...de)} m)`);
          ctx.near(dot(de, f), 0, 1e-9, `${what}: the move is in the view plane`);
          ctx.near(dot(de, r), 0.25 * h10, 1e-9, `${what}: 0.25 of the view height to the right`);
          ctx.near(dot(de, u), -0.1 * h10, 1e-9, `${what}: 0.1 of the view height down`);
          ctx.near(gap(camera.eye, fc.pivot), 10, 1e-9, `${what}: the distance stays`);
          const f1 = camera.forward;
          for (let c = 0; c < 3; c++) ctx.eq(f1[c], f[c], `${what}: the view direction stays, component ${c}`);
          // ten times as far away, ten times the move for the same pan
          camera.placeAround(fc.pivot, 100, camera.yaw, camera.pitch);
          fc.orbitDistance = 100;
          const e1 = camera.eye.slice();
          fc.pan(0.25, 0);
          ctx.near(gap(camera.eye, e1), 0.25 * h10 * 10, 1e-8, `${what}: at 100 m the same pan moves ten times as far`);
        }
      }
      // from a fly mode the pan goes with an orbit view: pivot ahead of the eye, both move
      const camera = new Camera();
      camera.setPose({ eye: [0, 5, 0], yaw: 0.3, pitch: 0 });
      const fc = new FlyCam(camera);
      fc.setMode('walk');
      fc.pan(0.1, 0);
      ctx.eq(fc.mode, 'orbit', 'pan is an orbit-mode operation');
      ctx.near(gap(camera.eye, fc.pivot), ORBIT_PIVOT_DISTANCE, 1e-9, 'with the pivot ahead of the eye, as entering orbit does');
    },
  },
  {
    name: 'flycam: orbit steps keep the distance to the pivot, step after step, 24 turns of 15 degrees are once round, and the view keeps looking at the pivot',
    break: 'orbit-step-distance-drifts',
    rule: async (ctx) => {
      ctx.near(ORBIT_STEP, 15 * deg, 1e-15, 'a step is 15 degrees');
      for (const [where, pivot] of [['at the origin', [0, 0, 0]], ['20 km out', [20000, 40, -20000]]]) {
        const camera = new Camera();
        const fc = new FlyCam(camera);
        camera.setView({ target: pivot, distance: 25, azimuth: 0.3, elevation: 0.2 });
        fc.pivot = pivot.slice();
        fc.orbitDistance = 25;
        const yaw0 = camera.yaw;
        const e0 = camera.eye.slice();
        fc.orbitStep(1);
        ctx.near(camera.yaw - yaw0, 15 * deg, 1e-12, `${where}: one step turns the view by 15 degrees`);
        ctx.near(gap(camera.eye, pivot), 25, 1e-6, `${where}: the distance stays after one step`);
        ctx.assert(gap(camera.eye, e0) > 5, `${where}: the eye moved`);
        for (let i = 0; i < 23; i++) fc.orbitStep(1);
        ctx.near(gap(camera.eye, e0), 0, 1e-6, `${where}: 24 steps are once round`);
        fc.orbitStep(-1);
        fc.orbitStep(1);
        ctx.near(gap(camera.eye, e0), 0, 1e-6, `${where}: a step back undoes a step`);
        // steps up and down, mixed, through the poles and back: the distance never drifts and the view looks at the pivot
        for (let i = 0; i < 60; i++) {
          fc.orbitStep(i % 3 === 0 ? -1 : 1, i % 5 === 0 ? 1 : -1);
          ctx.near(gap(camera.eye, pivot), 25, 1e-6, `${where}: the distance after mixed step ${i + 1}`);
          const f = camera.forward;
          const to = [0, 1, 2].map((c) => (pivot[c] - camera.eye[c]) / 25);
          for (let c = 0; c < 3; c++) ctx.near(f[c], to[c], 1e-9, `${where}: the view looks at the pivot, component ${c}`);
          ctx.assert(Math.abs(camera.pitch) <= Math.PI / 2, `${where}: the lifts stop at straight up or down`);
        }
      }
      // from a fly mode the step goes round a pivot ahead of the eye
      const camera = new Camera();
      camera.setPose({ eye: [0, 5, 0], yaw: 0.3, pitch: 0 });
      const fc = new FlyCam(camera);
      fc.setMode('free');
      fc.orbitStep(1);
      ctx.eq(fc.mode, 'orbit', 'a step is an orbit-mode operation');
      ctx.near(gap(camera.eye, fc.pivot), ORBIT_PIVOT_DISTANCE, 1e-9, 'the distance to the pivot is the one entering orbit gives');
    },
  },
  {
    name: 'flycam: six lift steps from Front land exactly on Top (and on Bottom the other way), a step back from a pole is on the 15 degree grid',
    break: 'orbit-step-stops-at-89',
    rule: async (ctx) => {
      for (const [where, pivot] of [['at the origin', [0, 0, 0]], ['20 km out', [20000, 40, -20000]]]) {
        const camera = new Camera();
        const fc = new FlyCam(camera);
        camera.setView({ target: pivot, distance: 25, azimuth: 0.3, elevation: 0.2 });
        fc.pivot = pivot.slice();
        fc.orbitDistance = 25;
        for (const [id, sign, end] of [['top', 1, -Math.PI / 2], ['bottom', -1, Math.PI / 2]]) {
          fc.viewFrom('front');
          fc.orbitStep(0, sign);
          ctx.near(camera.pitch, -sign * 15 * deg, 1e-12, `${where}, ${id}: one lift is 15 degrees`);
          ctx.assert(sign * (camera.eye[1] - pivot[1]) > 0, `${where}, ${id}: a positive lift raises the eye, a negative one lowers it`);
          for (let i = 2; i <= 5; i++) {
            fc.orbitStep(0, sign);
            ctx.near(camera.pitch, -sign * i * 15 * deg, 1e-12, `${where}, ${id}: lift ${i}`);
          }
          fc.orbitStep(0, sign);
          ctx.eq(camera.pitch, end, `${where}, ${id}: the sixth lift lands exactly on the pole`);
          fc.orbitStep(0, sign);
          ctx.eq(camera.pitch, end, `${where}, ${id}: a seventh stays`);
          const reached = camera.pose();
          fc.viewFrom(id);
          const view = camera.pose();
          ctx.eq(reached.pitch, view.pitch, `${where}, ${id}: six lifts from Front are the ${id} view, pitch`);
          ctx.eq(reached.yaw, view.yaw, `${where}, ${id}: and yaw`);
          ctx.near(gap(reached.eye, view.eye), 0, 1e-9, `${where}, ${id}: and eye`);
          fc.orbitStep(0, -sign);
          ctx.near(camera.pitch, end + sign * 15 * deg, 1e-12, `${where}, ${id}: one step back from the pole is on the 15 degree grid`);
          ctx.near(gap(camera.eye, pivot), 25, 1e-6, `${where}, ${id}: the distance stays`);
        }
        // a lift of 15 degrees from 80 degrees passes the pole and lands on it
        fc.viewFrom('front');
        camera.placeAround(pivot, 25, 0.4, -80 * deg);
        fc.orbitStep(0, 1);
        ctx.eq(camera.pitch, -Math.PI / 2, `${where}: a step that passes the pole lands on it`);
        ctx.near(camera.yaw, 0.4, 1e-12, `${where}: with the yaw kept`);
      }
    },
  },
  {
    name: 'flycam: an orbit step with a positive turn turns the view left by 15 degrees and swings the eye to the right of the old view, a negative one the other way',
    break: 'orbit-step-turn-sign',
    rule: async (ctx) => {
      for (const sign of [1, -1]) {
        const camera = new Camera();
        const fc = new FlyCam(camera);
        const pivot = [20000, 40, -20000];
        camera.setView({ target: pivot, distance: 25, azimuth: 0.3, elevation: 0.2 });
        fc.pivot = pivot.slice();
        fc.orbitDistance = 25;
        const yaw0 = camera.yaw;
        const right0 = camera.right;
        const pitch0 = camera.pitch;
        const e0 = camera.eye.slice();
        fc.orbitStep(sign);
        // yaw grows to the left (as in orbit()), so the view turns left and the eye goes round to the right
        ctx.near(camera.yaw - yaw0, sign * 15 * deg, 1e-12, `turns ${sign}: the signed change of yaw`);
        ctx.near(camera.pitch, pitch0, 1e-12, 'the pitch stays');
        const move = [0, 1, 2].map((c) => camera.eye[c] - e0[c]);
        ctx.near(dot(move, right0), sign * 25 * Math.cos(pitch0) * Math.sin(15 * deg), 1e-6, `turns ${sign}: the eye moved along the old right vector, to the ${sign > 0 ? 'right' : 'left'}`);
        ctx.near(move[1], 0, 1e-9, 'and not up or down');
      }
    },
  },
  {
    name: 'flycam: an orbit drag towards the ground stops with the eye 0.5 m above it, keeps the pivot and the distance, and the eye can leave again',
    break: 'orbit-ignores-ground',
    rule: async (ctx) => {
      for (const ground of [0, 3.2]) {
        const pivot = [0, 2 + ground, 0];
        const { camera, fc } = orbitAt(pivot, 12, 0.5, 0.6);
        const sim = loopOf(fc, () => ground);
        sim.run(5); // standing still
        let low = Infinity;
        sim.run(400, () => { fc.orbit(0.004, -0.02); low = Math.min(low, camera.eye[1]); }); // down towards the ground, a little round it
        ctx.eq(fc.ground, ground, `${ground} m: the probe found the ground`);
        low = Math.min(low, camera.eye[1]);
        ctx.assert(low >= ground + atLeast, `${ground} m: the eye never went below 0.5 m above the ground (lowest ${low})`);
        ctx.near(camera.eye[1], ground + MIN_EYE_ABOVE_GROUND, 1e-6, `${ground} m: and it stopped there, not short of it`);
        ctx.eq(fc.pivot.join(), pivot.join(), `${ground} m: the pivot did not move`);
        ctx.near(gap(camera.eye, pivot), 12, 1e-9, `${ground} m: the distance to the pivot is the same`);
        const f = camera.forward;
        for (let c = 0; c < 3; c++) ctx.near(f[c], (pivot[c] - camera.eye[c]) / 12, 1e-9, `${ground} m: the view still looks at the pivot, component ${c}`);
        const at = camera.eye.slice();
        sim.run(60, () => fc.orbit(0, -0.02));
        ctx.near(camera.eye[1], at[1], 1e-9, `${ground} m: dragging on does not take it lower`);
        sim.run(10, () => fc.orbit(0, 0.05));
        ctx.assert(camera.eye[1] > at[1] + 1, `${ground} m: dragging the other way takes the eye up again (${camera.eye[1]})`);
      }
    },
  },
  {
    name: 'flycam: the wheel towards a pivot under the ground stops where the eye is 0.5 m above the ground, the pivot stays, and the wheel can move away again',
    break: 'orbit-clamp-moves-pivot',
    rule: async (ctx) => {
      // the pivot is 3 m under the ground (a basement), the eye looks down at it
      const pivot = [0, -3, 0];
      const down = orbitAt(pivot, 15, 0.5, 0.7);
      const simDown = loopOf(down.fc, () => 0);
      simDown.run(5);
      let low = Infinity;
      simDown.run(200, () => { down.fc.wheel(-50); low = Math.min(low, down.camera.eye[1]); });
      low = Math.min(low, down.camera.eye[1]);
      ctx.assert(low >= atLeast, `looking down: the eye never went below 0.5 m above the ground (lowest ${low})`);
      ctx.near(down.camera.eye[1], MIN_EYE_ABOVE_GROUND, 1e-6, 'looking down: it stopped at 0.5 m above the ground');
      ctx.eq(down.fc.pivot.join(), pivot.join(), 'looking down: the pivot did not move');
      ctx.near(down.fc.orbitDistance, (MIN_EYE_ABOVE_GROUND + 3) / Math.sin(0.7), 1e-6, 'looking down: the distance is where the line to the pivot meets the limit');
      ctx.near(gap(down.camera.eye, pivot), down.fc.orbitDistance, 1e-9, 'and the orbit distance is the real one');
      simDown.run(10, () => down.fc.wheel(300));
      ctx.assert(down.fc.orbitDistance > 6.5, `looking down: the wheel moves away again (${down.fc.orbitDistance} m)`);
      // the pivot high above, the eye under it looking up: moving away lowers the eye
      const up = orbitAt([0, 6, 0], 8, 0.5, -0.5);
      const simUp = loopOf(up.fc, () => 0);
      simUp.run(5);
      simUp.run(200, () => up.fc.wheel(5));
      ctx.near(up.camera.eye[1], MIN_EYE_ABOVE_GROUND, 1e-6, 'looking up: moving away stopped at 0.5 m above the ground');
      ctx.eq(up.fc.pivot.join(), [0, 6, 0].join(), 'looking up: the pivot did not move');
      ctx.near(up.fc.orbitDistance, (6 - MIN_EYE_ABOVE_GROUND) / Math.sin(0.5), 1e-6, 'looking up: the distance is the one at the limit');
    },
  },
  {
    name: 'flycam: a pan cannot sink the eye under the ground: it slides on at 0.5 m, and the pivot goes with the eye',
    break: 'orbit-pan-ignores-ground',
    rule: async (ctx) => {
      const { camera, fc } = orbitAt([0, 3, 0], 10, 0.5, 0);
      const sim = loopOf(fc, () => 0);
      sim.run(5);
      sim.run(3, () => fc.pan(0.02, 0)); // a first move: the ground under the eye is found
      ctx.eq(fc.ground, 0, 'the ground is known');
      const offset = [0, 1, 2].map((c) => fc.pivot[c] - camera.eye[c]);
      sim.run(10, () => fc.pan(0, -0.1)); // 1.15 m a time, straight down
      ctx.near(camera.eye[1], MIN_EYE_ABOVE_GROUND, 1e-9, 'a pan down stopped at 0.5 m above the ground');
      for (let c = 0; c < 3; c++) ctx.near(fc.pivot[c] - camera.eye[c], offset[c], 1e-9, `the pivot kept its place against the eye, component ${c}`);
      const x0 = camera.eye[0];
      sim.run(10, () => fc.pan(0.1, -0.1));
      ctx.near(camera.eye[1], MIN_EYE_ABOVE_GROUND, 1e-9, 'a pan sideways and down slides along at 0.5 m');
      ctx.assert(Math.abs(camera.eye[0] - x0) > 5 || Math.abs(camera.eye[2]) > 5, 'the sideways part of the pan went on');
      sim.run(5, () => fc.pan(0, 0.1));
      ctx.assert(camera.eye[1] > 3, `a pan up lifts the eye (${camera.eye[1]})`);
    },
  },
  {
    name: 'flycam: orbit steps, the views, and framing keep the eye 0.5 m above the ground when the pivot is on it, and keep the pivot and the distance',
    break: 'orbit-cuts-ignore-ground',
    rule: async (ctx) => {
      const flat = (pivot, d) => { const o = orbitAt(pivot, d, 0.5, 0); learn(o.fc, 0, [pivot[0], pivot[2]]); return o; }; // the ground is known round the pivot
      // a step down from the horizon
      const a = flat([0, 1, 0], 3);
      a.fc.orbitStep(0, -1);
      ctx.near(a.camera.eye[1], MIN_EYE_ABOVE_GROUND, 1e-9, 'an orbit step down stops at 0.5 m');
      ctx.near(gap(a.camera.eye, a.fc.pivot), 3, 1e-9, 'with the distance kept');
      a.fc.orbitStep(0, -1);
      ctx.assert(a.camera.eye[1] >= atLeast, 'and another step does not go under');
      a.fc.orbitStep(0, 3);
      ctx.assert(a.camera.eye[1] > 1, 'a step up lifts it');
      // the side views of a pivot on the ground
      for (const id of ['front', 'back', 'right', 'left', 'top']) {
        const o = flat([0, 0.2, 0], 3);
        o.fc.viewFrom(id);
        ctx.assert(o.camera.eye[1] >= atLeast, `${id}: the eye is not under the ground (${o.camera.eye[1]})`);
        ctx.near(gap(o.camera.eye, [0, 0.2, 0]), 3, 1e-9, `${id}: the distance is kept`);
        ctx.eq(o.fc.pivot.join(), [0, 0.2, 0].join(), `${id}: the pivot is kept`);
        ctx.near(o.camera.yaw, viewAngles(id).yaw, 1e-12, `${id}: the yaw is the view's`);
      }
      // framing a flat box on the ground
      const b = flat([0, 0.2, 0], 3);
      b.camera.setPose({ yaw: 0.5, pitch: 0 });
      ctx.eq(b.fc.frameBox([-0.3, 0.1, -0.3], [0.3, 0.3, 0.3], 1), true, 'framed');
      ctx.assert(b.camera.eye[1] >= atLeast, `framing: the eye is not under the ground (${b.camera.eye[1]})`);
      ctx.near(b.fc.pivot[1], 0.2, 1e-12, 'framing: the pivot is the centre of the box');
    },
  },
  {
    name: 'flycam: the Bottom view puts the eye under the ground on purpose, and neither a later probe answer nor the clamp lifts it; the eye may rise from there',
    break: 'orbit-bottom-view-clamped',
    rule: async (ctx) => {
      const { camera, fc } = orbitAt([0, 1, 0], 3, 0.5, 0.3);
      learn(fc, 0);
      fc.viewFrom('bottom');
      ctx.near(camera.eye[1], -2, 1e-12, 'the eye is 3 m under the pivot: under the ground');
      ctx.eq(camera.pitch, Math.PI / 2, 'looking exactly straight up');
      ctx.eq(fc.pivot.join(), [0, 1, 0].join(), 'the pivot stays');
      // a probe answer for the place under the pivot
      fc.probeSent(5000, { x: 0, z: 0 });
      fc.probeResult(0);
      ctx.near(camera.eye[1], -2, 1e-12, 'the answer does not lift the Bottom view');
      fc.orbit(0, -0.3);
      ctx.assert(camera.eye[1] <= -2 + 1e-9, 'a drag that would take it lower does not');
      fc.orbit(0, 0.3);
      ctx.assert(camera.eye[1] > -2 + 0.1, `a drag the other way lifts the eye (${camera.eye[1]})`);
      // the other views from here are clamped again
      fc.viewFrom('front');
      ctx.assert(camera.eye[1] >= atLeast, 'the Front view is above the ground');
    },
  },
  {
    name: 'flycam: where no ground is known under the eye a move is allowed, and the answer that finds the ground lifts an eye that went under it, with the pivot and the distance kept',
    break: 'orbit-late-answer-ignored',
    rule: async (ctx) => {
      const pivot = [0, 2, 0];
      const { camera, fc } = orbitAt(pivot, 12, 0.5, 0.6);
      const sim = loopOf(fc, () => 0);
      sim.run(3);
      ctx.eq(fc.ground, null, 'nothing is known about the ground yet');
      fc.orbit(0, -0.05); // the first move: a probe is asked for at the next tick
      sim.tick();
      ctx.eq(sim.probes.length, 1, 'the first move asked for a probe');
      fc.orbit(0, -1.4); // and the eye is under the ground before the answer comes
      ctx.assert(camera.eye[1] < -3, `the move was allowed: no ground was known (${camera.eye[1]})`);
      sim.run(10);
      ctx.eq(fc.ground, 0, 'the answer found the ground');
      ctx.near(camera.eye[1], MIN_EYE_ABOVE_GROUND, 1e-9, 'and the eye was lifted to 0.5 m above it');
      ctx.eq(fc.pivot.join(), pivot.join(), 'the pivot did not move');
      ctx.near(gap(camera.eye, pivot), 12, 1e-9, 'the distance is the same');
    },
  },
  {
    name: 'flycam: in orbit high above the scene no probe is asked for; close to the ground, one about every 100 ms while the eye moves',
    break: 'orbit-probes-when-high',
    rule: async (ctx) => {
      const { camera, fc } = orbitAt([0, 10, 0], 300, 0.5, 0.7, { min: [-100, 0, -100], max: [100, 20, 100] });
      const sim = loopOf(fc, () => 0);
      sim.run(5);
      ctx.assert(camera.eye[1] > 200, `the eye is far up (${camera.eye[1]} m)`);
      ctx.eq(fc.busy(), false, 'standing still asks for nothing');
      sim.run(120, () => fc.orbit(0.005, 0)); // two seconds of turning
      sim.run(120, () => { fc.orbit(0.005, 0); fc.wheel(0.5); });
      ctx.eq(sim.probes.length, 0, 'four seconds of turning and zooming high above the top of the file asked for none');
      ctx.eq(fc.ground, null, 'and no ground is known');
      // coming down: the first probe is asked for when the eye is within the height limit of the top of the file
      sim.run(40, () => fc.wheel(-60));
      ctx.assert(sim.probes.length > 0 && fc.ground === 0, `coming down towards the file asks, and finds the ground (${sim.probes.length} probes, eye ${camera.eye[1].toFixed(1)} m)`);
      // down to a view near the ground, then to one at the height limit
      camera.setView({ target: [0, 10, 0], distance: 12, azimuth: 0.5, elevation: 0.6 }); // the eye is 17 m up
      fc.orbitDistance = 12;
      fc.pivot = [0, 10, 0];
      const before = sim.probes.length;
      const t0 = sim.clock;
      sim.run(180, () => fc.orbit(0.004, 0)); // three seconds
      const per = (sim.probes.length - before) / ((sim.clock - t0) / 1000);
      ctx.assert(per > 8 && per < 10.5, `near the ground about ten probes a second (${per.toFixed(2)})`);
      camera.setView({ target: [0, 20 + ORBIT_PROBE_HEIGHT + 10, 0], distance: 12, azimuth: 0.5, elevation: 0.6 }); // the eye is more than 50 m above the top of the box (20 m)
      fc.pivot = [0, 20 + ORBIT_PROBE_HEIGHT + 10, 0];
      const high = sim.probes.length;
      sim.run(60, () => fc.orbit(0.004, 0));
      ctx.eq(sim.probes.length, high, 'with the eye more than the height limit above the top of the file: none');
      // the start view of a big file, where no ground has been found yet: the lowest point of the file stands for it
      const start = new FlyCam(new Camera());
      start.home({ cameras: [], box: { min: [-500, 0, -500], max: [500, 80, 500] } }, 16 / 9);
      const simStart = loopOf(start, () => 0);
      simStart.run(5);
      simStart.run(120, () => start.orbit(0.01, 0));
      ctx.assert(start.camera.eye[1] > ORBIT_PROBE_HEIGHT, `the start view is high (${start.camera.eye[1]} m)`);
      ctx.eq(simStart.probes.length, 0, 'turning the overview of a big file, with no ground found yet: no probe');
    },
  },
  {
    name: 'flycam: with no ground under an orbit (a file in the sky) a move asks once, and again only after 10 m of moving',
    break: 'orbit-empty-probes-always',
    rule: async (ctx) => {
      const { camera, fc } = orbitAt([0, 50, 0], 20, 0.5, 0.4);
      const sim = loopOf(fc, () => null);
      sim.run(5);
      const e0 = camera.eye.slice();
      sim.run(180, () => fc.orbit(0.002, 0)); // a few metres in three seconds
      const moved = gap(camera.eye, e0);
      ctx.assert(moved > 1 && moved < ORBIT_REPROBE_DISTANCE, `the eye moved ${moved.toFixed(1)} m`);
      ctx.eq(sim.probes.length, 1, 'one probe, which found nothing');
      ctx.eq(fc.ground, null, 'no ground is known');
      ctx.eq(fc.busy(), false, 'and the loop may sleep');
      fc.pan(1, 0); // 20 m or so to the side
      sim.run(10);
      ctx.eq(sim.probes.length, 2, 'moving further than ORBIT_REPROBE_DISTANCE asks again');
    },
  },
  {
    name: 'flycam: after an orbit drag stops at most one more probe is asked for, and then nothing is owed, so the frame loop sleeps',
    break: 'orbit-idle-probes',
    rule: async (ctx) => {
      const { camera, fc } = orbitAt([0, 2, 0], 12, 0.5, 0.6);
      const sim = loopOf(fc, () => 0);
      sim.run(30);
      ctx.eq(sim.probes.length, 0, 'standing still: no probe');
      ctx.eq(fc.busy(), false, 'and nothing owed');
      sim.run(60, () => fc.orbit(0.01, -0.01));
      const during = sim.probes.length;
      ctx.assert(during >= 8 && during <= 11, `a second of dragging: ${during} probes (about ten)`);
      sim.run(3); // the last answer
      const rev = camera.revision;
      const after = sim.probes.length;
      sim.run(120); // the drag has stopped
      ctx.assert(sim.probes.length - after <= 1, `after the drag stopped ${sim.probes.length - after} more probes (at most one)`);
      ctx.eq(camera.revision, rev, 'a probe answer does not move an eye that is above the ground');
      ctx.eq(fc.inFlight, false, 'no probe in flight');
      ctx.eq(fc.busy(), false, 'nothing owed: the loop may sleep');
      ctx.eq(fc.probeQuery(sim.clock + 10000), null, 'and a probe asked for much later would still be none');
    },
  },
  {
    name: 'flycam: free flight is not limited by the ground: from an orbit that knew it, the eye flies under it, and no probe is asked for',
    break: 'free-mode-clamped',
    rule: async (ctx) => {
      const { camera, fc } = orbitAt([0, 3, 0], 10, 0.5, 0.3);
      learn(fc, 0);
      fc.setMode('free');
      camera.setPose({ eye: [0, 3, 0], yaw: 0, pitch: 0 });
      hold(fc, { down: true }, 2);
      ctx.assert(camera.eye[1] < -20, `flying down for two seconds at 14 m/s: the eye is at ${camera.eye[1]} m`);
      ctx.eq(fc.probeQuery(100000), null, 'no probe in free flight');
      ctx.eq(fc.busy(), false, 'and nothing owed');
    },
  },
  {
    name: 'flycam: high above the scene is measured from the top of the file, not its lowest point: a file with a deep foundation, or a hilltop orbit over a valley, still keeps the eye off the ground',
    break: 'orbit-skip-uses-floor',
    rule: async (ctx) => {
      // a file whose lowest point is 60 m under the ground that is orbited (a foundation, a tunnel, one stray vertex)
      {
        const { camera, fc } = orbitAt([0, 2, 0], 12, 0.5, 0.6, { min: [-100, -60, -100], max: [100, 20, 100] });
        const sim = loopOf(fc, () => 0);
        sim.run(5);
        let low = Infinity;
        sim.run(300, () => { fc.orbit(0.004, -0.02); low = Math.min(low, camera.eye[1]); });
        low = Math.min(low, camera.eye[1]);
        ctx.assert(sim.probes.length > 5, `the deep file: probes were asked for (${sim.probes.length})`);
        ctx.eq(fc.ground, 0, 'the deep file: the ground was found');
        ctx.assert(low >= atLeast - 5e-3, `the deep file: the eye never went below 0.5 m above the ground (lowest ${low})`);
        ctx.near(camera.eye[1], MIN_EYE_ABOVE_GROUND, 1e-6, 'the deep file: and it stopped at 0.5 m');
      }
      // a hill 100 m above the valley floor the ground of which was found last: the box reaches the top of the hill
      {
        const hill = (x, z) => (Math.abs(x) < 60 && Math.abs(z) < 60 ? 100 : 0);
        const { camera, fc } = orbitAt([0, 101, 0], 12, 0.5, 0.6, { min: [-300, 0, -300], max: [300, 120, 300] });
        learn(fc, 0, [200, 200]); // the valley floor is the ground found last
        const sim = loopOf(fc, hill);
        sim.run(5);
        ctx.assert(camera.eye[1] > ORBIT_PROBE_HEIGHT, `the eye is ${camera.eye[1].toFixed(0)} m up, more than 50 m above the valley floor`);
        let low = Infinity;
        sim.run(300, () => { fc.orbit(0.004, -0.02); low = Math.min(low, camera.eye[1]); });
        low = Math.min(low, camera.eye[1]);
        ctx.eq(fc.ground, 100, 'the hill: the ground of the hill was found');
        ctx.assert(low >= 100 + atLeast - 5e-3, `the hill: the eye never went below 0.5 m above the hill (lowest ${low})`);
        ctx.near(camera.eye[1], 100 + MIN_EYE_ABOVE_GROUND, 1e-6, 'the hill: and it stopped at 0.5 m above it');
      }
    },
  },
  {
    name: 'flycam: the box of the file is dropped when a file is opened again in place (no `home`): then an eye high above the old box asks for a probe again',
    break: 'orbit-box-kept-on-reload',
    rule: async (ctx) => {
      const box = { min: [-50, 0, -50], max: [50, 20, 50] };
      const { camera, fc } = orbitAt([0, 10, 0], 100, 0.5, 0.7);
      fc.home({ cameras: [], box }, 1.6); // a new file, as the frame opens it
      fc._forgetGround(); // and the frame's own call that follows
      camera.setView({ target: [0, 10, 0], distance: 100, azimuth: 0.5, elevation: 0.7 }); // the eye is 74 m up: more than 50 m above the top of the box
      fc.pivot = [0, 10, 0];
      fc.orbitDistance = 100;
      const sim = loopOf(fc, () => 0);
      sim.run(5);
      sim.run(60, () => fc.orbit(0.005, 0));
      ctx.assert(camera.eye[1] > box.max[1] + 50, `the eye is high above the box (${camera.eye[1]} m)`);
      ctx.eq(sim.probes.length, 0, 'a new file: turning high above its box asks for nothing');
      fc._forgetGround(); // the same file is opened again (a reload): the frame does not say what the new box is
      sim.run(60, () => fc.orbit(0.005, 0));
      ctx.assert(sim.probes.length > 0, `after a reload, without a box, a move asks for a probe (${sim.probes.length})`);
      ctx.eq(fc.ground, 0, 'and finds the ground');
    },
  },
  {
    name: 'flycam: a fast, low sideways drag at 60 m from the pivot never takes the eye under the limit: the ground found last counts wherever the eye is, until a newer answer replaces it',
    break: 'orbit-ground-radius',
    rule: async (ctx) => {
      const { camera, fc } = orbitAt([0, 20, 0], 60, 0.5, 0.3);
      const sim = loopOf(fc, () => 0);
      sim.run(5);
      sim.run(200, () => fc.orbit(0.004, -0.02)); // down to the ground
      ctx.eq(fc.ground, 0, 'the ground was found');
      ctx.near(camera.eye[1], MIN_EYE_ABOVE_GROUND, 1e-6, 'and the eye stopped at 0.5 m above it');
      let low = Infinity;
      let far = 0;
      const e0 = camera.eye.slice();
      sim.run(150, () => { // 72 m a second sideways, and a little down all the time
        fc.orbit(0.02, -0.002);
        low = Math.min(low, camera.eye[1]);
        far = Math.max(far, Math.hypot(camera.eye[0] - e0[0], camera.eye[2] - e0[2]));
      });
      ctx.assert(far > 50, `the eye went far round (${far.toFixed(0)} m from where it was)`);
      ctx.assert(low >= MIN_EYE_ABOVE_GROUND - 0.05, `the eye was never more than 0.05 m under the limit (lowest ${low})`);
      ctx.eq(fc.pivot.join(), [0, 20, 0].join(), 'the pivot did not move');
    },
  },
  {
    name: 'flycam: a first move that goes under the ground before any probe was asked is lifted by the first answer: the probe starts from where the orbit began, not from under the ground',
    break: 'orbit-probe-from-eye',
    rule: async (ctx) => {
      const pivot = [0, 0.4, 0];
      const { camera, fc } = orbitAt(pivot, 10, 0.5, 0.1); // the eye is 1.4 m up, 10 m from the pivot
      ctx.near(camera.eye[1], 1.4, 0.01, 'the eye is about 1.4 m up');
      const sim = loopOf(fc, () => 0);
      sim.run(5);
      fc.orbit(0, -0.6); // one flick down: the eye is 4.4 m under the ground before anything is known
      ctx.assert(camera.eye[1] < -4, `the move was allowed (${camera.eye[1]})`);
      sim.run(10);
      ctx.eq(fc.ground, 0, 'the first answer found the ground');
      ctx.near(camera.eye[1], MIN_EYE_ABOVE_GROUND, 1e-9, 'and the eye was lifted to 0.5 m above it');
      ctx.eq(fc.pivot.join(), pivot.join(), 'the pivot did not move');
      ctx.near(gap(camera.eye, pivot), 10, 1e-9, 'the distance is the same');
      // the reference is set where the orbit begins in each way of beginning one: a switch from another mode, and a start view
      const w = orbitAt(pivot, 10, 0.5, 0.1);
      w.fc.setMode('walk');
      w.camera.setPose({ eye: [0, 1.6, 5] });
      w.fc.setMode('orbit');
      ctx.eq(w.fc.orbitRef.join(), [0, 1.6, 5].join(), 'a switch to orbit keeps the eye of that moment as the reference');
      const h = new FlyCam(new Camera());
      h.home({ cameras: [], box: { min: [-5, 0, -5], max: [5, 3, 5] } }, 1.6);
      ctx.eq(h.orbitRef.join(), h.camera.eye.join(), 'a start view too');
    },
  },
  {
    name: 'flycam: while the Bottom view holds the eye under the ground the wheel goes both ways; once the eye is back above the ground the clamp holds again',
    break: 'orbit-bottom-wheel-blocked',
    rule: async (ctx) => {
      const { camera, fc } = orbitAt([0, 1, 0], 3, 0.5, 0.3);
      learn(fc, 0);
      fc.viewFrom('bottom');
      ctx.near(camera.eye[1], -2, 1e-12, 'the Bottom view: the eye is 3 m under the pivot, under the ground');
      fc.wheel(300); // away from the pivot
      ctx.near(fc.orbitDistance, 3 * Math.exp(0.3), 1e-9, `zooming out works (${fc.orbitDistance} m)`);
      ctx.near(camera.eye[1], 1 - fc.orbitDistance, 1e-9, 'the eye is further down');
      fc.wheel(-300); // and back
      ctx.near(fc.orbitDistance, 3, 1e-9, 'zooming in works');
      fc.wheel(-1000);
      ctx.assert(camera.eye[1] > -2, `zooming in lifts the eye (${camera.eye[1]})`);
      fc.wheel(-1000);
      ctx.assert(camera.eye[1] >= MIN_EYE_ABOVE_GROUND, `up above the ground again (${camera.eye[1]})`);
      fc.wheel(1500); // away again: the eye may not go back under
      ctx.near(camera.eye[1], MIN_EYE_ABOVE_GROUND, 1e-9, 'out of the hole, the wheel stops at 0.5 m above the ground');
      ctx.eq(fc.pivot.join(), [0, 1, 0].join(), 'the pivot stayed where it was');
    },
  },
];
