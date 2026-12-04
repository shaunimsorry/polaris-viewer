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
import { Camera, fileCameras, startViewOf } from '../src/core/camera.js';
import { GlbWriter } from './lib/glbwriter.js';
import { addMesh, boxData } from './lib/synth.js';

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
];
