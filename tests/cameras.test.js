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

// The cameras of a file: listed by the name of their node (an unnamed node by its identity key), and a
// choice jumps there. Also the identity key itself, and the frame timer's new rows.

import { loadGlb } from '../src/core/gltf.js';
import { buildGraph, nodeKey } from '../src/core/scenegraph.js';
import { Camera, fileCameras, startViewOf, MAX_PITCH } from '../src/core/camera.js';
import { FlyCam } from '../src/core/flycam.js';
import { timerRows } from '../src/ui/frametimer.js';
import { wireCameraList } from '../src/ui/cameralist.js';
import { makeFrame, openBytes } from './lib/engine.js';
import { GlbWriter } from './lib/glbwriter.js';
import { addMesh, boxData } from './lib/synth.js';

/** Four cameras: a named one, an unnamed one inside a named group, and two roots with the same name. */
function cameraFile() {
  const w = new GlbWriter();
  const mesh = addMesh(w, boxData());
  const cam = (yfov) => w.camera({ type: 'perspective', perspective: { yfov, znear: 0.1 } });
  const entrance = w.node({ name: 'Entrance', camera: cam(0.6), translation: [1, 1.6, 5] }); // looks along -z
  const unnamed = w.node({ camera: cam(0.7), translation: [0, 2, 0], rotation: [0, 0.7071068, 0, 0.7071068] }); // looks along -x
  const rig = w.node({ name: 'Rig', children: [w.node({ mesh }), unnamed] });
  const roadA = w.node({ name: 'Road', camera: cam(0.8), translation: [10, 1.2, 0] });
  const roadB = w.node({ name: 'Road', camera: cam(0.9), translation: [20, 1.2, 0] });
  w.scene([entrance, rig, roadA, roadB]);
  return w.build();
}

const stats = (extra = {}) => ({
  gpuMs: {}, occlusion: true, cpuAvgMs: 0.5, gpuBytes: null, frames: 3,
  clusters: { total: 100, inFrustum: 80, drawn: 60, phase1: 50, phase2: 10, visible: 60 },
  ...extra,
});
const row = (rows, label) => (rows.find((r) => r[0] === label) || [])[1];

export const tests = [
  {
    name: 'cameras: the list is by node name, an unnamed node uses its identity key, and choosing a name cuts to that camera',
    break: 'named-camera-wrong-index',
    rule: async (ctx) => {
      const { model } = await loadGlb(cameraFile());
      const graph = buildGraph(model);
      const cameras = fileCameras(model, graph);
      ctx.eq(cameras.map((c) => c.name).join('|'), 'Entrance|Rig/#1|Road|Road', 'names in scene order');
      ctx.eq(cameras.map((c) => c.key).join('|'), 'Entrance|Rig/#1|Road[0]|Road[1]', 'identity keys');
      const camera = new Camera();
      const fc = new FlyCam(camera);
      ctx.eq(fc.useCamera(cameras, 'Entrance'), true, 'a named camera is found');
      ctx.eq(camera.eye.join(), '1,1.6,5', 'the eye of Entrance');
      ctx.near(camera.forward[2], -1, 1e-6, 'Entrance looks along -z');
      ctx.near(camera.fovY, 0.6, 1e-9, 'its field of view');
      ctx.eq(fc.useCamera(cameras, 'Rig/#1'), true, 'an unnamed camera node is found by its key');
      ctx.eq(camera.eye.join(), '0,2,0', 'the eye of the unnamed node');
      ctx.near(camera.forward[0], -1, 1e-6, 'it looks along -x');
      ctx.near(camera.fovY, 0.7, 1e-9, 'its field of view');
      ctx.eq(fc.useCamera(cameras, 'Road'), true, 'the first of two cameras with one name');
      ctx.eq(camera.eye[0], 10, 'is the first');
      ctx.eq(fc.useCamera(cameras, 'Road[1]'), true, 'the second by its key');
      ctx.eq(camera.eye[0], 20, 'is the second');
      const before = camera.eye.slice();
      ctx.eq(fc.useCamera(cameras, 'Nowhere'), false, 'no such camera');
      ctx.eq(camera.eye.join(), before.join(), 'and nothing moved');
      // the frame: the list for the page, and the cut
      const env = await makeFrame(ctx, { width: 64, height: 48 });
      try {
        await openBytes(env.frame, cameraFile());
        ctx.eq(env.frame.cameraNames().join('|'), 'Entrance|Rig/#1|Road|Road', 'the frame lists the cameras');
        ctx.eq(env.frame.useCamera('Rig/#1'), true, 'the frame cuts by name');
        ctx.eq(env.frame.camera.eye.join(), '0,2,0', 'the frame camera is there');
        ctx.eq(env.frame.useCameraAt(3), true, 'the frame cuts by list position');
        ctx.eq(env.frame.camera.eye[0], 20, 'to the fourth camera');
        env.frame.flycam.setMode('walk');
        ctx.eq(env.frame.useCamera('Entrance'), true, 'a cut keeps the mode');
        ctx.eq(env.frame.flycam.mode, 'walk', 'still walking');
        ctx.eq(env.frame.home(), true, 'home');
        ctx.eq(env.frame.flycam.mode, 'orbit', 'home is the orbit start view');
      } finally { env.done(); }
    },
  },
  {
    name: 'scenegraph: the identity key is the names from the root down; an unnamed node is #position, same-named siblings are name[k]',
    break: 'nodekey-ignores-duplicates',
    rule: async (ctx) => {
      const w = new GlbWriter();
      const mesh = addMesh(w, boxData());
      const a = w.node({ name: 'Block', mesh });
      const b = w.node({ name: 'Block', mesh });
      const c = w.node({ mesh });
      const deep = w.node({ name: 'Door', mesh });
      const hall = w.node({ name: 'Hall', children: [w.node({ mesh }), deep] });
      w.scene([a, hall, b, c]);
      const { model } = await loadGlb(w.build());
      const graph = buildGraph(model);
      ctx.eq(nodeKey(model, graph, a), 'Block[0]', 'first of two Blocks');
      ctx.eq(nodeKey(model, graph, b), 'Block[1]', 'second of two Blocks');
      ctx.eq(nodeKey(model, graph, c), '#3', 'an unnamed root: its position among the roots');
      ctx.eq(nodeKey(model, graph, hall), 'Hall', 'a name that is alone stays as it is');
      ctx.eq(nodeKey(model, graph, deep), 'Hall/Door', 'a child: its path');
      ctx.eq(nodeKey(model, graph, model.nodes[hall].children[0]), 'Hall/#0', 'an unnamed child');
    },
  },
  {
    name: 'frame timer: shows the mode, the speed with the modifier, the eye height above ground, and a dash (not 0) for a probe that has not run',
    break: 'frametimer-probe-missing-as-zero',
    rule: async (ctx) => {
      const idle = timerRows(stats());
      ctx.eq(row(idle, 'Mode'), '—', 'no fly state yet');
      ctx.eq(row(idle, 'Probe GPU'), '—', 'no probe: GPU time is a dash');
      ctx.eq(row(idle, 'Probe round trip'), '—', 'no probe: round trip is a dash');
      const orbit = timerRows(stats({ fly: { mode: 'orbit', speed: 0, fast: false, eyeAboveGround: null }, probe: null }));
      ctx.eq(row(orbit, 'Mode'), 'orbit', 'mode');
      ctx.eq(row(orbit, 'Speed'), '—', 'orbit has no speed');
      ctx.eq(row(orbit, 'Eye above ground'), '—', 'no height above ground in orbit');
      const walk = timerRows(stats({
        fly: { mode: 'walk', speed: 1.4, fast: false, eyeAboveGround: 1.6 },
        probe: { requests: 4, gpuMs: 0.0421, roundTripMs: 2.37, clusters: { inFrustum: 3, drawn: 2 }, found: true },
      }));
      ctx.eq(row(walk, 'Mode'), 'walk', 'mode');
      ctx.eq(row(walk, 'Speed'), '1.4 m/s', 'walking speed');
      ctx.eq(row(walk, 'Eye above ground'), '1.60 m', 'height above ground');
      ctx.eq(row(walk, 'Probe GPU'), '0.042 ms', 'probe GPU time');
      ctx.eq(row(walk, 'Probe round trip'), '2.4 ms', 'probe round trip');
      const fast = timerRows(stats({ fly: { mode: 'drive', speed: 14, fast: true, eyeAboveGround: 1.2 }, probe: { requests: 0, gpuMs: null, roundTripMs: null, clusters: null, found: null } }));
      ctx.eq(row(fast, 'Speed'), '140.0 m/s', 'the modifier shows in the speed');
      ctx.eq(row(fast, 'Probe GPU'), '—', 'a probe that has not run: a dash');
      ctx.eq(row(fast, 'Probe round trip'), '—', 'a probe that has not run: a dash (round trip)');
    },
  },
  {
    name: 'cameras: a file camera looking straight down (a plan view) or straight up takes its yaw from the up axis of its node, with or without a turn about the vertical',
    break: 'camera-straight-down-yaw-from-noise',
    rule: async (ctx) => {
      // a node turned by `turn` about +Y after being turned by `tilt` about +X: -90 degrees looks down, +90 looks up
      const quaternion = (turn, tilt) => {
        const [sy, cy, sx, cx] = [Math.sin(turn / 2), Math.cos(turn / 2), Math.sin(tilt / 2), Math.cos(tilt / 2)];
        return [cy * sx, sy * cx, -sy * sx, cy * cx]; // qY(turn) * qX(tilt)
      };
      for (const tilt of [-Math.PI / 2, Math.PI / 2]) {
        for (const turn of [0, 0.8, -2.0, 3.0, Math.PI / 2]) {
          const w = new GlbWriter();
          const mesh = addMesh(w, boxData());
          const cam = w.camera({ type: 'perspective', perspective: { yfov: 0.9, znear: 0.1 } });
          w.scene([w.node({ mesh }), w.node({ name: 'Plan', camera: cam, translation: [3, 120, -4], rotation: quaternion(turn, tilt) })]);
          const { model } = await loadGlb(w.build());
          const cameras = fileCameras(model, buildGraph(model));
          const where = `${tilt < 0 ? 'down' : 'up'}, turned ${turn.toFixed(2)}`;
          ctx.near(cameras[0].forward[1], tilt < 0 ? -1 : 1, 1e-6, `${where}: the camera looks ${tilt < 0 ? 'down' : 'up'}`);
          const camera = new Camera();
          new FlyCam(camera).useCamera(cameras, 'Plan');
          ctx.near(camera.pitch, tilt < 0 ? -MAX_PITCH : MAX_PITCH, 1e-9, `${where}: pitch is at its limit`);
          // yaw 0 has the top of the picture towards -z; a turn about +Y by `turn` turns it by the same angle
          let d = camera.yaw - turn;
          d = Math.atan2(Math.sin(d), Math.cos(d));
          ctx.near(d, 0, 1e-5, `${where}: the yaw is ${camera.yaw.toFixed(4)}, the node's turn ${turn.toFixed(4)}`);
          const s = startViewOf({ cameras, box: null }, 16 / 9);
          let e = s.yaw - camera.yaw;
          e = Math.atan2(Math.sin(e), Math.cos(e));
          ctx.near(e, 0, 1e-9, `${where}: the start view takes the same yaw`);
        }
      }
    },
  },
  {
    name: 'cameras: the list of cameras goes back to its heading after each choice, so the same camera can be chosen again',
    break: 'cameralist-keeps-choice',
    rule: async (ctx) => {
      const select = document.createElement('select');
      const picks = [];
      const list = wireCameraList(select, (i) => picks.push(i));
      list.fill(['Entrance', 'Road', 'Roof']);
      ctx.eq(select.options.length, 4, 'a heading and three cameras');
      ctx.eq(select.disabled, false, 'there are cameras to choose');
      const choose = (value) => { select.value = value; select.dispatchEvent(new Event('change')); };
      choose('1');
      ctx.eq(picks.join(), '1', 'the camera was chosen');
      ctx.eq(select.value, '', 'the list is back at its heading');
      // a browser fires `change` only when the value differs from the one before: from the heading, '1' does
      ctx.assert(select.value !== '1', 'so choosing the same camera again is a change');
      choose('1');
      choose('2');
      choose('');
      ctx.eq(picks.join(), '1,1,2', 'the heading is not a camera');
      list.fill([]);
      ctx.eq(select.disabled, true, 'no cameras: nothing to choose');
      ctx.eq(select.options.length, 1, 'only the heading');
    },
  },
];
