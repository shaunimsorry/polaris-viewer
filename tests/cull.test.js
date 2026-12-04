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

import { makeFrame, openBytes, readPixels, readBuffer, diffPictures } from './lib/engine.js';
import { GlbWriter } from './lib/glbwriter.js';
import { addMesh, boxData } from './lib/synth.js';
import { createSelection } from '../src/core/selection.js';
import { createOutline } from '../src/core/outline.js';
import { createPicker } from '../src/core/pick.js';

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

/**
 * `cols` x `rows` boxes in a plane, one node each, one work item each. Node k is mirrored when
 * k % 5 == 2, uses a double-sided material when k % 7 == 3 (which wins over mirrored), and sits far
 * behind a camera at the usual place when k % 11 == 4, so the cull drops it. With `plain`, none of that.
 */
function planeOfBoxes(cols, rows, plain = false) {
  const w = new GlbWriter();
  const mesh = addMesh(w, boxData(), { material: material(w, [0.7, 0.7, 0.2]) });
  const meshTwo = addMesh(w, boxData(), { material: material(w, [0.2, 0.7, 0.7], { doubleSided: true }) });
  const nodes = [];
  for (let k = 0; k < cols * rows; k++) {
    nodes.push(w.node({
      mesh: !plain && k % 7 === 3 ? meshTwo : mesh,
      translation: [((k % cols) - cols / 2) * 2, (Math.floor(k / cols) - rows / 2) * 2, !plain && k % 11 === 4 ? 1000 : 0],
      scale: !plain && k % 5 === 2 ? [-1, 1, 1] : [1, 1, 1],
    }));
  }
  w.scene(nodes);
  return w.build();
}

/** The rules, run once with occlusion on and once with it off (the off run is the single-pass path: the fallback, and what the on-off pairs compare against). */
const cases = [
  {
    name: 'cull: with 30,000 work items (several workgroups per scan thread) the lists equal the expected lists exactly',
    break: 'cull-scan-single-chunk',
    rule: async (ctx, occlusion) => {
      const cols = 200;
      const rows = 150;
      const env = await makeFrame(ctx, { occlusion }); // 160 x 120
      try {
        const { info } = await openBytes(env.frame, planeOfBoxes(cols, rows));
        ctx.eq(info.work, cols * rows, 'work items');
        ctx.assert(env.frame.culler.numWorkgroups > 256, `the scan needs more than 256 workgroups to use chunks, has ${env.frame.culler.numWorkgroups}`);
        // eye 450 m in front of the plane, looking at it: all the boxes that are in front of the eye are in view
        env.frame.camera.setView({ target: [0, 0, 0], distance: 450, azimuth: 0, elevation: 0 });
        env.frame.renderFrame();
        const r = await env.frame.culler.readBack();
        const expected = [[], [], []]; // computed here from the rules of planeOfBoxes: ascending work index per bucket
        for (let k = 0; k < cols * rows; k++) {
          if (k % 11 === 4) continue;
          expected[k % 7 === 3 ? 2 : k % 5 === 2 ? 1 : 0].push(k);
        }
        ctx.eq(r.drawn, expected[0].length + expected[1].length + expected[2].length, 'work items drawn');
        for (let b = 0; b < 3; b++) {
          const got = r.lists[b];
          ctx.eq(got.length, expected[b].length, `bucket ${b}: list length`);
          for (let i = 0; i < got.length; i++) {
            if (got[i] !== expected[b][i]) ctx.assert(false, `bucket ${b}: entry ${i} is ${got[i]}, expected ${expected[b][i]}`);
          }
        }
      } finally { env.done(); }
    },
  },
  {
    name: 'cull: workgroups that a 2D dispatch starts past the last real one write nothing',
    break: 'cull-workgroup-guard-missing',
    rule: async (ctx, occlusion) => {
      const env = await makeFrame(ctx, { occlusion });
      try {
        const culler = env.frame.culler;
        culler.dispatchWidth = 4; // 640 work items = 10 workgroups, dispatched as 4 x 3 = 12: two too many
        culler.countsSlackWords = 16; // room after the counts, where a stray write would land
        const { info } = await openBytes(env.frame, planeOfBoxes(32, 20, true));
        ctx.eq(info.work, 640, 'work items');
        ctx.eq(culler.numWorkgroups, 10, 'workgroups');
        const slackAt = culler.numWorkgroups * 16;
        const sentinel = new Uint32Array(16).fill(0xdeadbeef);
        env.device.queue.writeBuffer(culler.buf.counts, slackAt, sentinel);
        env.frame.camera.setView({ target: [0, 0, 0], distance: 80, azimuth: 0, elevation: 0 });
        env.frame.renderFrame();
        const r = await culler.readBack();
        const words = new Uint32Array(await readBuffer(env.device, culler.buf.counts, slackAt + 64));
        for (let i = 0; i < 16; i++) ctx.eq(words[slackAt / 4 + i], 0xdeadbeef, `word ${i} after the counts was written by a workgroup that owns no counts`);
        ctx.eq(r.counts[0], 640, 'all boxes are in the plain bucket');
        ctx.assert(r.lists[0].every((v, i) => v === i), 'the list holds 0..639 in order');
      } finally { env.done(); }
    },
  },
  {
    name: 'cull: the lists keep work items in ascending order, in every bucket',
    break: 'cull-compaction-reversed',
    rule: async (ctx, occlusion) => {
      const env = await makeFrame(ctx, { occlusion });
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
    rule: async (ctx, occlusion) => {
      const w = new GlbWriter();
      const mesh = addMesh(w, boxData(), { material: material(w, [0.8, 0.3, 0.3]) });
      const at = { centre: [0, 0, 0], left: [-100, 0, 0], right: [100, 0, 0], above: [0, 100, 0], below: [0, -100, 0], behind: [0, 0, 60] };
      const nodes = Object.entries(at).map(([name, translation]) => w.node({ name, mesh, translation }));
      w.scene(nodes);
      const env = await makeFrame(ctx, { occlusion });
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
    rule: async (ctx, occlusion) => {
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
      const env = await makeFrame(ctx, { occlusion });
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

/**
 * Compute stages keep to 8 storage buffers (the default limit): every compute pipeline layout the core makes is counted, from the descriptors of its bind group
 * layouts. The cull's flag pass and the occlusion and outline passes that share the scene's cull layout have exactly 8, which is why the canonical table and the
 * index stream are not in that layout: the index pass and the table kernel have layouts of their own. The scene is loaded with the table on, the ground probe
 * and the picker are made, and a selection makes the outline (its keep pass is one of the passes with 8): a storage binding added to a layout that one of
 * them uses (a new table of the next job, say) must go outside `cullLayout`, or this test fails here and not on a device that allows 8.
 */
const layoutBudget = {
  name: 'cull: every compute pipeline of the core binds at most 8 storage buffers per stage, the table kernel and the index pass included',
  break: 'reuse-layout-over-budget',
  rule: async (ctx) => {
    const dev = (await ctx.gpu()).device;
    const described = new WeakMap(); // bind group layout -> its descriptor
    const pipelines = []; // [labels of the layouts, storage buffers of the compute stage]
    const makeLayout = dev.createBindGroupLayout.bind(dev);
    const makePipeline = dev.createPipelineLayout.bind(dev);
    dev.createBindGroupLayout = (desc) => { const l = makeLayout(desc); described.set(l, desc); return l; };
    dev.createPipelineLayout = (desc) => {
      const groups = desc.bindGroupLayouts.map((l) => described.get(l));
      const storage = groups.flatMap((g) => (g ? g.entries : [])).filter((e) => e.buffer && e.buffer.type !== 'uniform' && (e.visibility & GPUShaderStage.COMPUTE) !== 0).length;
      pipelines.push({ labels: groups.map((g) => (g && g.label) || '?').join(' + '), storage });
      return makePipeline(desc);
    };
    let env = null;
    try {
      env = await makeFrame(ctx, { occlusion: true, sceneOptions: { canonTable: true } });
      await openBytes(env.frame, planeOfBoxes(8, 4, true));
      await env.frame.ensureProbe();
      await (await createPicker(env.frame)).dispose();
      const outline = createOutline(env.frame, createSelection(env.frame));
      await outline.ready;
      outline.dispose();
      env.frame.culler._indexKernels(); // the index pass is compiled on the first indexed request; its layouts are counted here
    } finally {
      delete dev.createBindGroupLayout;
      delete dev.createPipelineLayout;
      if (env) env.done();
    }
    const names = pipelines.map((p) => p.labels).join(' | ');
    for (const needle of ['index expand', 'index args', 'canonical 1', 'cull flag (occlusion)', 'cull compact', 'bounds 0', 'outline keep']) ctx.assert(names.includes(needle), `the layouts counted include "${needle}" (${names})`);
    for (const p of pipelines) ctx.assert(p.storage <= 8, `a compute pipeline of ${p.labels} binds ${p.storage} storage buffers (at most 8)`);
  },
};

export const tests = [true, false].flatMap((occlusion) => cases.map((t) => ({
  ...t,
  name: `${t.name} [occlusion ${occlusion ? 'on' : 'off'}]`,
  rule: (ctx) => t.rule(ctx, occlusion),
}))).concat([layoutBudget]);
