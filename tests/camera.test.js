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

// The start view (architecture note section 10) and the camera maths that do not need a GPU.

import { loadGlb } from '../src/core/gltf.js';
import { buildGraph, coreBox } from '../src/core/scenegraph.js';
import {
  Camera, DEFAULT_LOOK, MAX_PITCH, POLE_PITCH, VIEWS, fileCameras, packFrame, startViewOf, viewAngles,
} from '../src/core/camera.js';
import { FlyCam, noIntents } from '../src/core/flycam.js';
import { makeFrame, openBytes } from './lib/engine.js';
import { GlbWriter } from './lib/glbwriter.js';
import { addMesh, boxData } from './lib/synth.js';

const deg = Math.PI / 180;
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const finite = (v) => Array.from(v).every(Number.isFinite);

function rng(seed) {
  let s = seed >>> 0;
  return () => { s = (Math.imul(s, 1664525) + 1013904223) >>> 0; return s / 4294967296; };
}

async function open(bytes) {
  const { model } = await loadGlb(bytes);
  return { model, graph: buildGraph(model) };
}

export const tests = [
  {
    name: 'start view: the 5-95 % box of mesh-node centres ignores a far outlier and frames the crowd',
    break: 'startview-uses-minmax',
    rule: async (ctx) => {
      const w = new GlbWriter();
      const mesh = addMesh(w, boxData());
      const r = rng(5);
      const nodes = [];
      for (let i = 0; i < 30; i++) nodes.push(w.node({ mesh, translation: [(r() - 0.5) * 20, 0, (r() - 0.5) * 20] }));
      nodes.push(w.node({ mesh, translation: [10000, 0, 0] })); // one node far away
      w.scene(nodes);
      const { model, graph } = await open(w.build());
      const box = coreBox(model, graph);
      ctx.eq(box.count, 31, 'mesh nodes counted');
      ctx.assert(box.max[0] < 12 && box.min[0] > -12, `the core box spans x ${box.min[0]}..${box.max[0]}; the outlier is not ignored`);
      // the camera state is eye, yaw and pitch; the point an orbit turns round comes with the start view, not with the camera
      const view = startViewOf({ cameras: [], box }, 16 / 9);
      ctx.eq(view.kind, 'box');
      const cam = new Camera();
      ctx.eq(cam.startView({ cameras: [], box }, 16 / 9), 'box');
      ctx.assert(Math.hypot(...view.pivot) < 12, `the view target ${view.pivot} is not at the crowd`);
      ctx.assert(view.distance > 5 && view.distance < 80, `distance ${view.distance} does not frame a 20 m crowd`);
      // 35 degrees up, 45 degrees round, looking at the target: pitch is minus the elevation of the eye
      ctx.near(-cam.pitch, 35 * Math.PI / 180, 1e-9, 'elevation');
      ctx.near(cam.yaw, Math.PI / 4, 1e-9, 'azimuth');
      const e = cam.eye;
      ctx.assert(e[1] > view.pivot[1], 'the eye is above the target');
      ctx.near(Math.hypot(e[0] - view.pivot[0], e[1] - view.pivot[1], e[2] - view.pivot[2]), view.distance, 1e-6, 'the eye is the distance from the target');
    },
  },
  {
    name: 'start view: a file with cameras starts at the first camera in scene order',
    break: 'startview-ignores-camera',
    rule: async (ctx) => {
      const w = new GlbWriter();
      const mesh = addMesh(w, boxData());
      const c0 = w.camera({ type: 'perspective', perspective: { yfov: 0.5, znear: 0.2 } });
      const c1 = w.camera({ type: 'perspective', perspective: { yfov: 0.9, znear: 0.05 } });
      const body = w.node({ mesh });
      // camera 1 is listed first in the scene, and looks along -x (rotated 90 degrees about y)
      const n1 = w.node({ camera: c1, translation: [3, 4, 5], rotation: [0, 0.7071068, 0, 0.7071068] });
      const n0 = w.node({ camera: c0, translation: [0, 0, 20] });
      w.scene([n1, n0, body]);
      const { model, graph } = await open(w.build());
      const cams = fileCameras(model, graph);
      ctx.eq(cams.length, 2, 'cameras found');
      const cam = new Camera();
      ctx.eq(cam.startView({ cameras: cams, box: coreBox(model, graph) }, 1.5), 'camera');
      ctx.near(cam.fovY, 0.9, 1e-9, 'yfov of the first camera');
      ctx.near(cam.near, 0.05, 1e-9, 'near of the first camera');
      const f = cam.forward;
      ctx.near(f[0], -1, 1e-6, 'it looks along -x');
      const e = cam.eye;
      ctx.near(e[0], 3, 1e-6, 'eye x');
      ctx.near(e[1], 4, 1e-6, 'eye y');
      ctx.near(e[2], 5, 1e-6, 'eye z');
    },
  },
  {
    name: 'camera: Top and Bottom are exactly straight down and up with a yaw that says where the top of the picture points; the mouse leaves them without a snap and stops at 89 degrees',
    break: 'view-top-pitch-clamped',
    rule: async (ctx) => {
      // the table of views is the one place that says which way each looks; the angles follow from it
      const top = viewAngles('top');
      const bottom = viewAngles('bottom');
      ctx.eq(top.pitch, -Math.PI / 2, 'Top looks exactly straight down');
      ctx.eq(bottom.pitch, Math.PI / 2, 'Bottom looks exactly straight up');
      ctx.eq(top.yaw, 0, 'Top has a defined yaw');
      ctx.eq(bottom.yaw, 0, 'Bottom has a defined yaw');
      ctx.eq(POLE_PITCH, Math.PI / 2, 'the pole is exactly 90 degrees');
      ctx.assert(MAX_PITCH < POLE_PITCH - 0.01, 'the mouse limit stays short of the pole');
      ctx.eq(VIEWS.top.label, 'Top', 'the display name comes from the table');
      ctx.eq(Object.keys(VIEWS).join(), 'front,back,right,left,top,bottom', 'the six views');
      for (const id of Object.keys(VIEWS)) ctx.eq(typeof viewAngles(id).label, 'string', `${id} has a display name`);

      const pivot = [3, 1, -4];
      for (const yaw of [0, 0.7, -2.5, Math.PI / 2, 3]) {
        // straight above the pivot, looking down, with the top of the picture along the yaw
        const cam = new Camera();
        cam.placeAround(pivot, 10, yaw, top.pitch);
        ctx.eq(cam.pitch, -Math.PI / 2, `yaw ${yaw}: the pitch is not clamped`);
        const f = cam.forward;
        ctx.eq(f[0], 0, 'forward x is exactly 0');
        ctx.eq(f[1], -1, 'forward y is exactly -1');
        ctx.eq(f[2], 0, 'forward z is exactly 0');
        ctx.eq(cam.eye[0], pivot[0], 'the eye is straight above the pivot, x');
        ctx.eq(cam.eye[1], pivot[1] + 10, 'the eye is straight above the pivot, y');
        ctx.eq(cam.eye[2], pivot[2], 'the eye is straight above the pivot, z');
        // up on the screen is the way the yaw looks, flat (as at any other pitch); right is horizontal
        const up = cam.up;
        const right = cam.right;
        ctx.near(up[0], -Math.sin(yaw), 1e-12, `yaw ${yaw}: up x`);
        ctx.near(up[1], 0, 1e-12, 'up is flat');
        ctx.near(up[2], -Math.cos(yaw), 1e-12, `yaw ${yaw}: up z`);
        ctx.near(right[0], Math.cos(yaw), 1e-12, `yaw ${yaw}: right x`);
        ctx.near(right[1], 0, 1e-12, 'right is horizontal');
        ctx.near(right[2], -Math.sin(yaw), 1e-12, `yaw ${yaw}: right z`);
        ctx.near(Math.hypot(...up), 1, 1e-12, 'up is a unit vector');
        ctx.near(dot(up, right) + dot(up, f) + dot(right, f), 0, 1e-12, 'right, up and forward are square to each other');
        // a degree before the pole the top of the picture points the same way: nothing flips on the way in
        const near = new Camera();
        near.placeAround(pivot, 10, yaw, -MAX_PITCH);
        const nu = near.up;
        ctx.assert(nu[0] * up[0] + nu[2] * up[2] > 0.99, `yaw ${yaw}: the top of the picture does not flip between 89 and 90 degrees`);
        // Bottom: straight up, the top of the picture points the way the yaw points backwards
        const b = new Camera();
        b.placeAround(pivot, 10, yaw, bottom.pitch);
        ctx.eq(b.forward[1], 1, 'Bottom forward y is exactly 1');
        ctx.near(b.up[0], Math.sin(yaw), 1e-12, `yaw ${yaw}: Bottom up x`);
        ctx.near(b.up[2], Math.cos(yaw), 1e-12, `yaw ${yaw}: Bottom up z`);
        ctx.near(b.right[0], Math.cos(yaw), 1e-12, `yaw ${yaw}: Bottom right x`);
      }

      // the user's own turning leaves the pole the way the mouse moves, with no jump of a degree, and never lands on it
      const cam = new Camera();
      cam.placeAround(pivot, 10, 0.4, top.pitch);
      cam.look(0, -0.5);
      ctx.eq(cam.pitch, -Math.PI / 2, 'turning further down changes nothing');
      cam.look(0, 0.001);
      ctx.assert(cam.pitch > -Math.PI / 2 && cam.pitch < -MAX_PITCH, `a small turn up from the pole moves a little: ${cam.pitch / deg} degrees`);
      cam.look(0, -0.5);
      ctx.assert(cam.pitch < -MAX_PITCH - 1e-9 && cam.pitch > -Math.PI / 2, 'turning back down does not go back onto the pole');
      cam.look(0, 5);
      ctx.near(cam.pitch, MAX_PITCH, 1e-12, 'turning up far enough reaches the mouse limit and stops');
      const orb = new Camera();
      orb.placeAround(pivot, 10, 0.4, top.pitch);
      orb.orbitAround(pivot, 0.1, -0.001);
      ctx.assert(orb.pitch > -Math.PI / 2 && orb.pitch < -MAX_PITCH, `an orbit drag leaves the pole smoothly: ${orb.pitch / deg} degrees`);
      ctx.near(Math.hypot(orb.eye[0] - pivot[0], orb.eye[1] - pivot[1], orb.eye[2] - pivot[2]), 10, 1e-9, 'the orbit keeps the distance');

      // walking, driving and flying from the Top view: finite, moves by the yaw, and the mouse leaves the pole
      for (const mode of ['walk', 'drive', 'free']) {
        const camera = new Camera();
        const fc = new FlyCam(camera);
        fc.viewFrom('top');
        fc.setMode(mode);
        ctx.eq(camera.pitch, -Math.PI / 2, `${mode}: the switch keeps the pole`);
        const e0 = camera.eye.slice();
        fc.update(1 / 60, { ...noIntents(), forward: true, right: true });
        ctx.assert(finite(camera.eye) && finite(camera.forward) && finite(camera.right) && finite(camera.up), `${mode}: everything is finite`);
        const moved = [0, 1, 2].map((c) => camera.eye[c] - e0[c]);
        const step = Math.hypot(...moved);
        ctx.assert(step > 0, `${mode}: it moved`);
        // yaw 0: forward is -z flat (free mode flies along the view, here straight down), right is +x
        if (mode !== 'free') ctx.near(moved[2] / moved[0], -1, 1e-9, `${mode}: forward and right together go diagonally by the yaw`);
        else ctx.assert(moved[1] < 0 && moved[0] > 0, 'free: forward is down, right is +x');
        fc.update(1 / 60, { ...noIntents(), lookDy: -100 });
        ctx.assert(camera.pitch > -Math.PI / 2 && camera.pitch < -MAX_PITCH + 0.3, `${mode}: the mouse leaves the pole: ${camera.pitch / deg} degrees`);
        ctx.assert(finite(camera.eye) && finite(camera.forward) && finite(camera.up), `${mode}: finite after the look`);
        ctx.near(Math.hypot(...camera.forward), 1, 1e-12, `${mode}: forward is a unit vector`);
      }
    },
  },
  {
    name: 'camera: setPose and setView keep a pitch of exactly straight down or up, so a pose read back at Top is set back at Top; any other pitch past 89 degrees is still clamped',
    break: 'setpose-drops-pole',
    rule: async (ctx) => {
      for (const id of ['top', 'bottom']) {
        const cam = new Camera();
        cam.placeAround([5, 6, 7], 10, 0.9, viewAngles(id).pitch);
        const pose = cam.pose();
        const copy = new Camera();
        copy.setPose(pose);
        ctx.eq(copy.pitch, pose.pitch, `${id}: setPose(pose()) keeps the pitch`);
        ctx.eq(copy.yaw, pose.yaw, `${id}: and the yaw`);
        const f = copy.forward;
        ctx.eq(f[1], pose.pitch < 0 ? -1 : 1, `${id}: and forward is exactly vertical`);
        const v = new Camera();
        v.setView({ target: [0, 0, 0], distance: 10, azimuth: 0.2, elevation: -pose.pitch });
        ctx.eq(v.pitch, pose.pitch, `${id}: setView with elevation of exactly 90 degrees keeps the pole`);
        ctx.eq(v.eye[1], pose.pitch < 0 ? 10 : -10, `${id}: the eye is straight above or below the target`);
        v.setView({ azimuth: 0.5 });
        ctx.eq(v.pitch, pose.pitch, `${id}: setView that does not name the elevation keeps it`);
      }
      const cam = new Camera();
      cam.setPose({ pitch: Math.PI / 2 + 0.1 });
      ctx.eq(cam.pitch, MAX_PITCH, 'a pitch past 90 degrees is clamped to 89');
      cam.setPose({ pitch: -89.5 * deg });
      ctx.eq(cam.pitch, -MAX_PITCH, 'and a pitch between 89 and 90 degrees is clamped too');
    },
  },
  {
    name: 'camera: straight down and straight up, the frame uniform and the five cull planes are finite and right: the picture is the right way round and only what is in view is inside',
    break: 'camera-pole-basis-degenerate',
    rule: async (ctx) => {
      const aspect = 16 / 9;
      for (const [id, upSign] of [['top', 1], ['bottom', -1]]) {
        for (const yaw of [0, 0.7, -2.5, Math.PI]) {
          const cam = new Camera();
          cam.placeAround([100, 5, -20], 12, yaw, viewAngles(id).pitch);
          cam.near = 0.2;
          const what = `${id}, yaw ${yaw}`;
          // what the picture should be, worked out here: right = (cos yaw, 0, -sin yaw); up on the screen is (-sin yaw, 0, -cos yaw) looking down and the opposite looking up
          const f = [0, -upSign, 0];
          const right = [Math.cos(yaw), 0, -Math.sin(yaw)];
          const up = [-upSign * Math.sin(yaw), 0, -upSign * Math.cos(yaw)];
          const ty = Math.tan(cam.fovY / 2);
          const tx = ty * aspect;

          const out = packFrame(cam, DEFAULT_LOOK, { width: 1600, height: 900 }, { numWork: 7, numWorkgroups: 1, listCap: 7, flags: 0 });
          const f32 = new Float32Array(out);
          ctx.assert(finite(f32.subarray(0, 56)), `${what}: every float of the frame uniform is finite`);
          // the matrix (column-major, rows x, y, z, w): a point p relative to the eye lands at ndc (x / w, y / w)
          const m = f32.subarray(0, 16);
          const project = (p) => {
            const row = (r) => m[r] * p[0] + m[4 + r] * p[1] + m[8 + r] * p[2];
            const w = row(3);
            return [row(0) / w, row(1) / w, w];
          };
          for (const [a, b] of [[0.5, 0], [0, 0.5], [-0.3, 0.7]]) {
            const p = [0, 1, 2].map((c) => f[c] * 10 + right[c] * 10 * tx * a + up[c] * 10 * ty * b);
            const [x, y, w] = project(p);
            ctx.near(x, a, 1e-5, `${what}: ndc x of a point at ${a} of the half-width`);
            ctx.near(y, b, 1e-5, `${what}: ndc y of a point at ${b} of the half-height`);
            ctx.near(w, 10, 1e-4, `${what}: w is the distance along the view`);
          }

          const planes = cam.frustumPlanes(aspect);
          ctx.assert(finite(planes), `${what}: the planes are finite`);
          for (let i = 0; i < 4; i++) ctx.near(Math.hypot(planes[i * 4], planes[i * 4 + 1], planes[i * 4 + 2]), 1, 1e-6, `${what}: plane ${i} has a unit normal`);
          const inside = (p) => [0, 1, 2, 3, 4].every((i) => planes[i * 4] * p[0] + planes[i * 4 + 1] * p[1] + planes[i * 4 + 2] * p[2] + planes[i * 4 + 3] >= 0);
          const at = (dist, a, b) => [0, 1, 2].map((c) => f[c] * dist + right[c] * dist * tx * a + up[c] * dist * ty * b);
          ctx.assert(inside(at(12, 0, 0)), `${what}: the pivot straight ahead is inside`);
          ctx.assert(inside(at(1, 0, 0)), `${what}: a point just in front of the eye is inside`);
          for (const [a, b] of [[0.9, 0.9], [-0.9, 0.9], [0.9, -0.9], [-0.9, -0.9]]) ctx.assert(inside(at(50, a, b)), `${what}: a point near the corner (${a}, ${b}) of the view is inside`);
          for (const [a, b] of [[1.1, 0], [-1.1, 0], [0, 1.1], [0, -1.1]]) ctx.assert(!inside(at(50, a, b)), `${what}: a point just past the edge (${a}, ${b}) of the view is outside`);
          ctx.assert(!inside(at(0.1, 0, 0)), `${what}: a point nearer than the near distance is outside`);
          ctx.assert(!inside(at(-5, 0, 0)), `${what}: a point behind the eye is outside`);
        }
      }
    },
  },
  {
    name: 'camera: in the Top and Bottom views the cull, with occlusion on and off, keeps a box straight below or above the eye and the boxes in view, and drops the boxes outside the view',
    break: 'camera-pole-basis-degenerate',
    rule: async (ctx) => {
      const w = new GlbWriter();
      const mesh = addMesh(w, boxData(), { material: w.material({ pbrMetallicRoughness: { baseColorFactor: [0.8, 0.3, 0.3, 1], metallicFactor: 0 } }) });
      // from 20 m up or down at 160 x 120 the view spans about +-11.5 m in z and +-15 m in x: the first five boxes are in view, the other four well outside
      const spots = [[0, 0, 0], [6, 0, 0], [-6, 0, 0], [0, 0, 8], [0, 0, -8], [30, 0, 0], [-30, 0, 0], [0, 0, 40], [0, 0, -40]];
      w.scene(spots.map((translation) => w.node({ mesh, translation })));
      const bytes = w.build();
      for (const occlusion of [false, true]) {
        const env = await makeFrame(ctx, { occlusion });
        try {
          await openBytes(env.frame, bytes);
          const fc = env.frame.flycam;
          for (const id of ['top', 'bottom']) {
            fc.setMode('orbit');
            fc.pivot = [0, 0, 0];
            env.frame.camera.setView({ target: [0, 0, 0], distance: 20, azimuth: 0.6, elevation: 20 * deg });
            fc.orbitDistance = 20;
            fc.viewFrom(id);
            ctx.eq(env.frame.camera.pitch, id === 'top' ? -Math.PI / 2 : Math.PI / 2, `${id}: exactly straight`);
            for (let frame = 0; frame < 2; frame++) { // the second frame has the history of the first
              env.frame.renderFrame();
              const r = await env.frame.culler.readBack();
              const drawn = r.lists.flatMap((l) => Array.from(l)).sort((a, b) => a - b);
              ctx.eq(drawn.join(), '0,1,2,3,4', `${id}, occlusion ${occlusion ? 'on' : 'off'}, frame ${frame + 1}: the work items drawn are the five boxes in view`);
            }
          }
        } finally { env.done(); }
      }
    },
  },
];
