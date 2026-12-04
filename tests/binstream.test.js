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

// Reading the BIN chunk in parts while the model is built and the first parts go up to the GPU
// (src/core/binstream.js, `loadGlb` with `streamBin`). A source that answers each read late stands in
// for a slow disk, so a part is never there before it is asked for by luck. Every rule has a planted break.

import { makeFrame, readPixels, diffPictures, coverage } from './lib/engine.js';
import { boxRow, mixedScene } from './lib/synth.js';
import { layout } from './lib/glbwriter.js';
import { loadGlb } from '../src/core/gltf.js';

const SIZE = { width: 120, height: 90 };
const deg = Math.PI / 180;
const VIEW = { target: [0, 0.5, 0], distance: 12, azimuth: 20 * deg, elevation: 30 * deg };
const WIDE = { target: [0, 0, 0], distance: 70, azimuth: 20 * deg, elevation: 60 * deg }; // everything of the mixed scene
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

/** A byte source over `bytes` whose reads of the BIN (anything past the first `head` bytes) take `delayMs`, and fail from `failFrom` on. */
function slowSource(bytes, { head = 0, delayMs = 4, failFrom = Infinity } = {}) {
  const source = {
    size: bytes.byteLength,
    reads: 0,
    async read(offset, length) {
      if (offset < head) return bytes.subarray(offset, offset + length);
      source.reads++;
      await sleep(delayMs);
      if (offset >= failFrom) throw new Error('the disk went away');
      return bytes.slice(offset, offset + length);
    },
  };
  return source;
}

async function picture(env, view) {
  env.frame.camera.setView(view);
  env.frame.renderFrame();
  return readPixels(env.device, env.target.texture, env.target.width, env.target.height);
}

/** What a plain load of `bytes` draws. */
async function plain(ctx, bytes, view = VIEW) {
  const env = await makeFrame(ctx, SIZE);
  try {
    const { model, bin } = await loadGlb(bytes, { readBin: true });
    await env.frame.load(model, bin);
    return { pic: await picture(env, view), info: env.frame.scene.info };
  } finally { env.done(); }
}

/** What a streamed load of `bytes` from a slow source draws, with BIN parts of `partBytes`. */
async function streamed(ctx, bytes, partBytes, view = VIEW) {
  const env = await makeFrame(ctx, SIZE);
  try {
    const source = slowSource(bytes, { head: layout(bytes).binData });
    const { model, bin } = await loadGlb(source, { readBin: true, streamBin: true, binPartBytes: partBytes });
    ctx.assert(typeof bin.ready === 'function', 'a stream, not bytes, comes back');
    await env.frame.load(model, bin);
    await bin.done;
    return { pic: await picture(env, view), info: env.frame.scene.info, reads: source.reads };
  } finally { env.done(); }
}

export const tests = [
  {
    name: 'binstream: a file that needs no conversion is uploaded as it is read, and draws the same picture as a plain load',
    break: 'binstream-ready-ignored',
    rule: async (ctx) => {
      const bytes = boxRow(4, [0.2, 0.7, 0.3], { spacing: 2.5 });
      const a = await plain(ctx, bytes);
      ctx.assert(coverage(a.pic, SIZE.width, SIZE.height) > 300, 'the plain picture is empty');
      const b = await streamed(ctx, bytes, 64);
      ctx.assert(b.reads >= 2, `the BIN was read in ${b.reads} part(s); the test needs several`);
      ctx.eq(JSON.stringify(b.info.box), JSON.stringify(a.info.box), 'the box of the scene');
      ctx.eq(diffPictures(a.pic, b.pic, 0).pixels, 0, 'pixels that differ from the plain load');
    },
  },
  {
    name: 'binstream: a file with primitives that must be converted on the CPU waits for all of the BIN before it is planned',
    break: 'binstream-plans-early',
    rule: async (ctx) => {
      const { bytes } = mixedScene(); // 8-bit indices, strips and fans, 32-bit indices, interleaved data
      const a = await plain(ctx, bytes, WIDE);
      ctx.assert(coverage(a.pic, SIZE.width, SIZE.height) > 1000, 'the plain picture is nearly empty');
      const b = await streamed(ctx, bytes, 4096, WIDE);
      ctx.assert(b.reads >= 3, `the BIN was read in ${b.reads} part(s); the test needs several`);
      ctx.eq(b.info.triangles, a.info.triangles, 'triangles');
      ctx.eq(b.info.prims, a.info.prims, 'primitives');
      ctx.eq(diffPictures(a.pic, b.pic, 0).pixels, 0, 'pixels that differ from the plain load');
    },
  },
  {
    name: 'binstream: a read that fails part-way fails the load and leaves nothing behind, with no unhandled rejection',
    break: 'binstream-error-swallowed',
    rule: async (ctx) => {
      const env = await makeFrame(ctx, SIZE);
      try {
        const bytes = boxRow(4, [0.2, 0.7, 0.3], { spacing: 2.5 });
        const head = layout(bytes).binData;
        const source = slowSource(bytes, { head, failFrom: head + 128 });
        const { model, bin } = await loadGlb(source, { readBin: true, streamBin: true, binPartBytes: 64 });
        const e = await ctx.throws(() => env.frame.load(model, bin), 'a load whose BIN cannot be read');
        ctx.eq(e.message, 'the disk went away', 'the error');
        ctx.eq(env.frame.scene.info, null, 'the scene after the failed load');
        await sleep(30); // let the part that was already asked for fail too: it must not be an unhandled rejection
        const good = await loadGlb(bytes, { readBin: true });
        await env.frame.load(good.model, good.bin);
        ctx.eq(env.frame.scene.info.nodes, 4, 'the next file loads');
      } finally { env.done(); }
    },
  },
];
