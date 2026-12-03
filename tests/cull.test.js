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

// The GPU cull: what it keeps, the order it keeps it in, and that a still view draws the
// same picture in every frame.

import { makeFrame, openBytes, readPixels, diffPictures } from './lib/engine.js';
import { GlbWriter } from './lib/glbwriter.js';
import { addMesh, boxData } from './lib/synth.js';

const deg = Math.PI / 180;

const material = (w, rgb, extra = {}) => w.material({ pbrMetallicRoughness: { baseColorFactor: [...rgb, 1], metallicFactor: 0 }, ...extra });

/** A grid of boxes, `n` x `n`, one node each, sharing one mesh; some mirrored, some double sided. */
function gridOfBoxes(n) {
  const w = new GlbWriter();
  const plain = material(w, [0.7, 0.7, 0.2]);
  const two = material(w, [0.2, 0.7, 0.7], { doubleSided: true });
  const mesh = addMesh(w, boxData(), { material: plain });
  const meshTwo = addMesh(w, boxData(), { material: two });
  const nodes = [];
  for (let j = 0; j < n; j++) {
    for (let i = 0; i < n; i++) {
      const k = j * n + i;
      nodes.push(w.node({
        mesh: k % 7 === 3 ? meshTwo : mesh,
        translation: [(i - n / 2) * 1.5, 0, (j - n / 2) * 1.5],
        scale: k % 5 === 2 ? [-1, 1, 1] : [1, 1, 1],
      }));
    }
  }
  w.scene(nodes);
  return w.build();
}

export const tests = [
  {
    name: 'cull: the lists keep work items in ascending order, in every bucket',
    break: 'cull-compaction-reversed',
    rule: async (ctx) => {
      const env = await makeFrame(ctx);
      try {
        const { info } = await openBytes(env.frame, gridOfBoxes(40));
        env.frame.camera.setView({ target: [0, 0, 0], distance: 120, azimuth: 30 * deg, elevation: 45 * deg });
        env.frame.renderFrame();
        const r = await env.frame.culler.readBack();
        ctx.eq(info.work, 1600, 'work items');
        ctx.eq(r.counts[0] + r.counts[1] + r.counts[2], r.drawn, 'bucket counts add up to the drawn count');
        ctx.eq(r.drawn, 1600, 'everything is in view');
        ctx.assert(r.counts[0] > 0 && r.counts[1] > 0 && r.counts[2] > 0, `all three buckets are used: ${r.counts}`);
        const seen = new Uint8Array(1600);
        r.lists.forEach((list, b) => {
          for (let i = 0; i < list.length; i++) {
            if (i > 0) ctx.assert(list[i] > list[i - 1], `bucket ${b}: entry ${i} (${list[i]}) is not after entry ${i - 1} (${list[i - 1]})`);
            seen[list[i]]++;
          }
        });
        ctx.assert(seen.every((v) => v === 1), 'every work item is in exactly one list');
      } finally { env.done(); }
    },
  },
  {
    name: 'cull: boxes outside the frustum are culled and the box in view is kept',
    break: 'cull-plane-flipped',
    rule: async (ctx) => {
      const w = new GlbWriter();
      const mesh = addMesh(w, boxData(), { material: material(w, [0.8, 0.3, 0.3]) });
      const at = { centre: [0, 0, 0], left: [-100, 0, 0], right: [100, 0, 0], above: [0, 100, 0], below: [0, -100, 0], behind: [0, 0, 60] };
      const nodes = Object.entries(at).map(([name, translation]) => w.node({ name, mesh, translation }));
      w.scene(nodes);
      const env = await makeFrame(ctx);
      try {
        await openBytes(env.frame, w.build());
        // eye at (0, 0, 20) looking along -z
        env.frame.camera.setView({ target: [0, 0, 0], distance: 20, azimuth: 0, elevation: 0 });
        env.frame.renderFrame();
        const r = await env.frame.culler.readBack();
        ctx.eq(r.inFrustum, 1, 'work items in the frustum');
        ctx.eq(r.drawn, 1, 'work items drawn');
        ctx.eq(Array.from(r.lists[0]).join(','), '0', 'the list holds only the centre box (work item 0)');
        // moving the camera sideways brings the left box in and takes the centre out
        env.frame.camera.setView({ target: [-100, 0, 0], distance: 20, azimuth: 0, elevation: 0 });
        env.frame.renderFrame();
        const r2 = await env.frame.culler.readBack();
        ctx.eq(Array.from(r2.lists[0]).join(','), '1', 'looking at the left box: only it is kept');
      } finally { env.done(); }
    },
  },
  {
    name: 'cull: a still view draws the same picture frame after frame, even where surfaces coincide',
    break: 'cull-order-alternates',
    rule: async (ctx) => {
      // 70 squares in one plane, each its own colour: where they overlap, equal depths are
      // decided by draw order, so the picture is stable only if the order is.
      const w = new GlbWriter();
      const sq = { positions: new Float32Array([-1, 0, -1, -1, 0, 1, 1, 0, 1, 1, 0, -1]), indices: new Uint16Array([0, 1, 2, 0, 2, 3]), min: [-1, 0, -1], max: [1, 0, 1] };
      const nodes = [];
      for (let i = 0; i < 70; i++) {
        const m = material(w, [(i * 37 % 100) / 100, (i * 53 % 100) / 100, (i * 71 % 100) / 100]);
        nodes.push(w.node({ mesh: addMesh(w, sq, { material: m }) }));
      }
      w.scene(nodes);
      const env = await makeFrame(ctx);
      try {
        await openBytes(env.frame, w.build());
        env.frame.camera.setView({ target: [0, 0, 0], distance: 5, azimuth: 0, elevation: 60 * deg });
        env.frame.renderFrame();
        const first = await readPixels(env.device, env.target.texture, env.target.width, env.target.height);
        for (let i = 1; i < 8; i++) {
          env.frame.renderFrame();
          const pic = await readPixels(env.device, env.target.texture, env.target.width, env.target.height);
          const d = diffPictures(first, pic, 0);
          ctx.eq(d.pixels, 0, `frame ${i} differs from frame 0 in ${d.pixels} pixels`);
        }
      } finally { env.done(); }
    },
  },
];
