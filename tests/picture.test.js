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

// Picture equality: the viewer (clusters, GPU cull, raster buckets, vertex pulling) must draw
// the same picture as a small per-primitive reference draw (tests/lib/refdraw.js) of the same
// synthetic file. Every rule has a planted break in code under src/.

import { makeFrame, openBytes, readPixels, diffPictures, coverage } from './lib/engine.js';
import { referenceDraw } from './lib/refdraw.js';
import { mixedScene } from './lib/synth.js';
import { createTextureTarget } from '../src/core/frame.js';
import { requestGpu } from '../src/platform/gpu.js';

const deg = Math.PI / 180;
const VIEWS = {
  overview: { target: [0, 1, 0], distance: 60, azimuth: 45 * deg, elevation: 35 * deg },
  behind: { target: [8, 1, -4], distance: 40, azimuth: 225 * deg, elevation: 20 * deg },
  top: { target: [0, 0, 0], distance: 55, azimuth: 10 * deg, elevation: 85 * deg },
  left: { target: [-10, 0, 0], distance: 18, azimuth: 90 * deg, elevation: 15 * deg },
  street: { target: [0, 1, 0], distance: 9, azimuth: 20 * deg, elevation: 8 * deg },
  mirror: { target: [6, 0.5, -8], distance: 9, azimuth: 160 * deg, elevation: 30 * deg },
  triangle: { target: [10, 1, -10.5], distance: 9, azimuth: 90 * deg, elevation: 15 * deg },
};

/** Draw `view` with the viewer and with the reference; return both pictures. */
async function bothPictures(env, scene, view, hide) {
  const { frame, target, device, shaders } = env;
  hide = [...new Set([...(env.permanent || []), ...hide])];
  const extra = hide.filter((n) => !(env.permanent || []).includes(n));
  for (const name of extra) frame.scene.setVisible(scene.nodes[name], false);
  frame.camera.setView(VIEWS[view]);
  frame.renderFrame();
  const mine = await readPixels(device, target.texture, target.width, target.height);
  const ref = createTextureTarget(device, target.width, target.height);
  const hidden = new Set();
  for (const name of hide) hidden.add(scene.nodes[name]);
  const r = referenceDraw(device, shaders, scene.model, scene.bin, frame, ref, hidden);
  const theirs = await readPixels(device, ref.texture, ref.width, ref.height);
  r.destroy();
  ref.destroy();
  for (const name of extra) frame.scene.setVisible(scene.nodes[name], true);
  return { mine, theirs, width: target.width, height: target.height };
}

async function setup(ctx, hide, envOptions = {}) {
  const env = await makeFrame(ctx, envOptions);
  const synth = mixedScene();
  const opened = await openBytes(env.frame, synth.bytes);
  const scene = { nodes: synth.nodes, model: opened.model, bin: opened.bin };
  for (const name of hide) env.frame.scene.setVisible(synth.nodes[name], false);
  env.permanent = hide;
  return { env, scene, synth };
}

/** The rules, run once with occlusion on and once with it off (the single-pass path: the fallback, and the reference of the on-off pairs). */
const cases = [
  {
    name: 'picture: clusters and the GPU cull draw what a per-primitive reference draws (instancing, mirrored node, indices, strips, fans)',
    break: 'mirror-flag-not-set',
    rule: async (ctx, occlusion) => {
      const { env, scene, synth } = await setup(ctx, ['hidden box'], { occlusion });
      try {
        for (const view of Object.keys(VIEWS)) {
          const { mine, theirs, width, height } = await bothPictures(env, scene, view, ['hidden box']);
          ctx.assert(coverage(mine, width, height) > 200, `${view}: the picture is empty`);
          const d = diffPictures(mine, theirs, 2);
          ctx.eq(d.pixels, 0, `${view}: ${d.pixels} of ${d.total} pixels differ from the reference (largest difference ${d.max})`);
        }
        ctx.assert(synth.nodes['wedge mirrored'] > 0);
      } finally { env.done(); }
    },
  },
  {
    name: 'picture: a double-sided material is drawn from both sides',
    break: 'double-sided-flag-not-set',
    rule: async (ctx, occlusion) => {
      const { env, scene } = await setup(ctx, [], { occlusion });
      try {
        for (const view of ['triangle', 'behind']) {
          const { mine, theirs, width, height } = await bothPictures(env, scene, view, []);
          ctx.assert(coverage(mine, width, height) > 100, `${view}: the picture is empty`);
          const d = diffPictures(mine, theirs, 2);
          ctx.eq(d.pixels, 0, `${view}: ${d.pixels} pixels differ from the reference`);
        }
        // seen from the far side, the triangle must really be there: draw with it and without it
        const view = 'triangle';
        const withIt = await bothPictures(env, scene, view, []);
        const without = await bothPictures(env, scene, view, ['parent']);
        ctx.assert(diffPictures(withIt.mine, without.mine, 2).pixels > 50, 'the triangle is not visible');
      } finally { env.done(); }
    },
  },
  {
    name: 'picture: a hidden node is not drawn, and showing it again draws it',
    break: 'hidden-flag-ignored',
    rule: async (ctx, occlusion) => {
      const { env, scene, synth } = await setup(ctx, [], { occlusion });
      try {
        const shown = await bothPictures(env, scene, 'overview', []);
        env.frame.camera.setView(VIEWS.overview);
        const changed = env.frame.scene.setVisible(synth.nodes['hidden box'], false);
        ctx.eq(changed, 1, 'nodes changed by hiding one box');
        const hiddenPic = await bothPictures(env, scene, 'overview', ['hidden box']);
        ctx.eq(diffPictures(hiddenPic.mine, hiddenPic.theirs, 2).pixels, 0, 'hidden: viewer and reference differ');
        ctx.assert(diffPictures(shown.mine, hiddenPic.mine, 2).pixels > 20, 'hiding the node changed nothing');
        env.frame.scene.setVisible(synth.nodes['hidden box'], true);
        const again = await bothPictures(env, scene, 'overview', []);
        ctx.eq(diffPictures(again.mine, shown.mine, 0).pixels, 0, 'showing it again did not restore the picture');
      } finally { env.done(); }
    },
  },
  {
    name: 'picture: a file larger than one pool page, spread over several pages, draws the same picture',
    break: 'pool-chunk-offset-ignored',
    rule: async (ctx, occlusion) => {
      // a device of our own: it asks for the adapter's limits, so the vertex stage can bind several pages
      const gpu = await requestGpu();
      try {
        const { env, scene } = await setup(ctx, [], { occlusion, device: gpu.device, sceneOptions: { pageBytes: 8192, maxPages: 4 } });
        try {
          ctx.assert(env.frame.scene.pages >= 3, `the device binds only ${env.frame.scene.pages} pool page(s); the test needs 3`);
          ctx.assert(env.frame.scene.info.pool.pages >= 3, `the file used ${env.frame.scene.info.pool.pages} page(s)`);
          for (const view of ['overview', 'street']) {
            const { mine, theirs, width, height } = await bothPictures(env, scene, view, []);
            ctx.assert(coverage(mine, width, height) > 200, `${view}: the picture is empty`);
            const d = diffPictures(mine, theirs, 2);
            ctx.eq(d.pixels, 0, `${view}: ${d.pixels} pixels differ from the reference`);
          }
        } finally { env.done(); }
      } finally { gpu.device.destroy(); }
    },
  },
];

export const tests = [true, false].flatMap((occlusion) => cases.map((t) => ({
  ...t,
  name: `${t.name} [occlusion ${occlusion ? 'on' : 'off'}]`,
  rule: (ctx) => t.rule(ctx, occlusion),
})));
