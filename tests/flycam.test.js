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
// height, when a ground probe is asked for, and orbit as an operation on the one camera state.

import { Camera, MAX_PITCH } from '../src/core/camera.js';
import { FlyCam, noIntents, MAX_DT, MAX_STEP_UP, STEP_UP_PER_METRE, MAX_PROBE_ALLOWANCE, ORBIT_PIVOT_DISTANCE, PROBE_INTERVAL_MS } from '../src/core/flycam.js';

const deg = Math.PI / 180;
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
];
