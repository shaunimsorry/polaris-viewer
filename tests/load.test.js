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

// Loading a file into the frame: opens one after the other, a failed load that leaves nothing
// behind, GPU errors and size limits seen during a load, GPU memory that returns after a reload,
// and the geometry pool's page sizes. Every rule has a planted break checked inside src/.

import { makeFrame, readPixels, diffPictures, coverage } from './lib/engine.js';
import { GlbWriter } from './lib/glbwriter.js';
import { boxData, boxRow } from './lib/synth.js';
import { loadGlb } from '../src/core/gltf.js';
import { requestGpu, trackDevice } from '../src/platform/gpu.js';

const deg = Math.PI / 180;
const VIEW = { target: [0, 0.5, 0], distance: 9, azimuth: 30 * deg, elevation: 25 * deg };
const SMALL = { width: 96, height: 72 };

const parse = (bytes) => loadGlb(bytes, { readBin: true });

/** What the frame draws now, from VIEW. */
async function picture(env) {
  env.frame.camera.setView(VIEW);
  env.frame.renderFrame();
  return readPixels(env.device, env.target.texture, env.target.width, env.target.height);
}

/** The picture a fresh frame draws for `bytes`: what a file should look like when nothing else was ever open. */
async function pictureAlone(ctx, bytes, options = {}) {
  const env = await makeFrame(ctx, { ...SMALL, ...options });
  try {
    const { model, bin } = await parse(bytes);
    await env.frame.load(model, bin);
    return await picture(env);
  } finally { env.done(); }
}

/** Run `fn` with `limits` of the device replaced by a copy with `patch` applied (the real limits are not touched). */
async function withLimits(device, patch, fn) {
  const copy = {};
  for (const k in device.limits) copy[k] = device.limits[k];
  Object.defineProperty(device, 'limits', { value: { ...copy, ...patch }, configurable: true });
  try { return await fn(); } finally { delete device.limits; }
}

/** A file whose u8-indexed primitives must be converted (to 16-bit indices) on the CPU. Pads the BIN to `binBytes`. */
function convertedScene({ primitives, indices, binBytes = 0 }) {
  const w = new GlbWriter();
  const verts = 255;
  const pos = new Float32Array(verts * 3);
  for (let i = 0; i < verts; i++) pos.set([Math.cos(i) * 3, i * 0.02, Math.sin(i) * 3], i * 3);
  const posAcc = w.accessor(pos, 'VEC3', { min: [-3, 0, -3], max: [3, 5.1, 3], target: 34962 });
  const nodes = [];
  for (let p = 0; p < primitives; p++) {
    const idx = new Uint8Array(indices);
    for (let i = 0; i < indices; i++) idx[i] = (i * 7 + p) % verts;
    const ind = w.accessor(idx, 'SCALAR', { target: 34963 });
    nodes.push(w.node({ mesh: w.mesh([{ attributes: { POSITION: posAcc }, indices: ind }]) }));
  }
  if (binBytes > w.length) w.bufferView(new Uint8Array(binBytes - w.length - 64)); // padding nobody reads
  w.scene(nodes);
  return w.build();
}

/** The two files of the open tests: different colours and counts, so a mix-up shows. */
const fileA = () => boxRow(5, [0.9, 0.1, 0.1], { spacing: 2.5 });
/** Two green boxes like boxRow(2, ...) but with a NORMAL on the primitive, so the prims table holds an attribute row beside each prim record. */
const fileB = () => {
  const w = new GlbWriter();
  const b = boxData();
  const pos = w.accessor(b.positions, 'VEC3', { min: b.min, max: b.max, target: 34962 });
  const normal = w.accessor(Float32Array.from(b.positions, (v) => Math.sign(v)), 'VEC3', { target: 34962 });
  const ind = w.accessor(b.indices, 'SCALAR', { target: 34963 });
  const material = w.material({ pbrMetallicRoughness: { baseColorFactor: [0.1, 0.8, 0.2, 1], metallicFactor: 0 } });
  const mesh = w.mesh([{ attributes: { POSITION: pos, NORMAL: normal }, indices: ind, material }]);
  w.scene([w.node({ mesh, translation: [-2, 0.5, 0] }), w.node({ mesh, translation: [2, 0.5, 0] })]);
  return w.build();
};

export const tests = [
  {
    name: 'load: two opens that overlap run one after the other, and only the second file is drawn',
    break: 'load-not-serialized',
    rule: async (ctx) => {
      const env = await makeFrame(ctx, SMALL);
      try {
        const a = await parse(fileA());
        const b = await parse(fileB());
        const first = env.frame.load(a.model, a.bin);
        const second = env.frame.load(b.model, b.bin); // asked for while the first is still running
        const [ra, rb] = await Promise.allSettled([first, second]);
        ctx.eq(ra.status, 'fulfilled', `the first load: ${ra.reason && ra.reason.message}`);
        ctx.eq(rb.status, 'fulfilled', `the second load: ${rb.reason && rb.reason.message}`);
        ctx.eq(env.frame.scene.info.nodes, 2, 'the scene holds the second file (2 nodes)');
        ctx.eq(env.frame.scene.tables.nodes.used, 2, 'node slots in use');
        ctx.eq(env.frame.culler.numWork, 2, 'work items the cull walks');
        const mine = await picture(env);
        const alone = await pictureAlone(ctx, fileB());
        ctx.assert(coverage(mine, SMALL.width, SMALL.height) > 50, 'the picture is empty');
        const d = diffPictures(mine, alone, 0);
        ctx.eq(d.pixels, 0, `${d.pixels} pixels differ from the second file opened alone (the first file's boxes are red)`);
      } finally { env.done(); }
    },
  },
  {
    name: 'load: a load that fails leaves nothing behind, and the next file opens and draws as if it were the first',
    break: 'load-reset-skipped',
    rule: async (ctx) => {
      // one pool page of 64 KiB: the BIN fills most of it and the converted indices of the primitives do not fit
      const options = { sceneOptions: { pageBytes: 65536, maxPages: 1 } };
      const env = await makeFrame(ctx, { ...SMALL, ...options });
      try {
        const big = await parse(convertedScene({ primitives: 20, indices: 3000, binBytes: 40000 }));
        const e = await ctx.throws(() => env.frame.load(big.model, big.bin), 'a file that does not fit the pool must fail to load');
        ctx.assert(/page/.test(e.message), `the error should say the pool pages ran out: ${e.message}`);
        ctx.eq(env.frame.scene.info, null, 'no scene info after a failed load');
        ctx.eq(env.frame.scene.tables.prims.used, 0, 'primitive records left by the failed load');
        ctx.eq(env.frame.scene.pool.pages.length, 0, 'pool pages left by the failed load');
        ctx.eq(env.frame.culler.numWork, 0, 'work items left by the failed load');
        env.frame.renderFrame(); // the empty scene still draws
        const good = await parse(fileB());
        const info = await env.frame.load(good.model, good.bin);
        ctx.eq(info.attrRows, 1, 'attribute rows of the next file (one attribute on its one primitive)');
        ctx.eq(env.frame.scene.tables.prims.used, info.prims + info.attrRows, 'prims-table slots after the next file: prim records plus attribute rows');
        ctx.eq(info.firstItem, 0, 'the next file starts at the first item slot');
        const mine = await picture(env);
        const alone = await pictureAlone(ctx, fileB(), options);
        ctx.assert(coverage(mine, SMALL.width, SMALL.height) > 50, 'the picture is empty');
        const d = diffPictures(mine, alone, 0);
        ctx.eq(d.pixels, 0, `${d.pixels} pixels differ from the same file opened in a fresh viewer`);
      } finally { env.done(); }
    },
  },
  {
    name: 'load: a table or buffer that would pass a device limit is refused with a clear error before any GPU call, and the next file opens',
    break: 'buffer-limit-unchecked',
    rule: async (ctx) => {
      const env = await makeFrame(ctx, SMALL);
      try {
        const many = await parse(boxRow(300, [0.5, 0.5, 0.5], { spacing: 1.5 }));
        const e = await withLimits(env.device, { maxBufferSize: 8192, maxStorageBufferBindingSize: 8192 }, () => ctx.throws(
          () => env.frame.load(many.model, many.bin),
          '300 nodes need a table of more than 8192 bytes: the load must be refused',
        ));
        ctx.assert(/nodes table/.test(e.message) && /allows at most 8192 bytes/.test(e.message), `the message should name the table and the limit: ${e.message}`);
        ctx.eq(env.frame.scene.info, null, 'no scene after the refused load');
        ctx.eq(env.frame.scene.tables.nodes.used, 0, 'node slots left behind');
        const few = await parse(fileB());
        const info = await env.frame.load(few.model, few.bin);
        ctx.eq(info.nodes, 2, 'the next file opens with the real limits');
      } finally { env.done(); }
    },
  },
  {
    name: 'load: a GPU error during the load (a buffer over the real limit) fails the load, and the viewer is left empty and usable',
    break: 'load-gpu-errors-ignored',
    rule: async (ctx) => {
      const env = await makeFrame(ctx, SMALL);
      const device = env.device;
      const make = device.createBuffer;
      try {
        const file = await parse(fileA());
        // the pool page is asked for with a size above maxBufferSize, past every check of ours
        device.createBuffer = (desc) => make(/pool page/.test(desc.label || '') ? { ...desc, size: device.limits.maxBufferSize + 4096 } : desc);
        const e = await ctx.throws(() => env.frame.load(file.model, file.bin), 'a load whose upload raised a GPU error must not succeed');
        ctx.assert(/GPU/.test(e.message), `the error should say it came from the GPU: ${e.message}`);
        ctx.eq(env.frame.scene.info, null, 'no scene after the failed load');
        device.createBuffer = make;
        const again = await parse(fileB());
        const info = await env.frame.load(again.model, again.bin);
        ctx.eq(info.nodes, 2, 'the next file opens');
        const d = diffPictures(await picture(env), await pictureAlone(ctx, fileB()), 0);
        ctx.eq(d.pixels, 0, `${d.pixels} pixels differ from the file opened alone`);
      } finally { device.createBuffer = make; env.done(); }
    },
  },
  {
    name: 'gpu: an error the device reports on its own (uncaptured) is passed on to the page, not lost',
    break: 'gpu-uncaptured-dropped',
    rule: async (ctx) => {
      const listeners = [];
      const device = {
        limits: {}, features: new Set(), lost: new Promise(() => {}),
        addEventListener: (type, fn) => listeners.push([type, fn]),
      };
      const stand = { requestAdapter: async () => ({ info: {}, features: new Set(), limits: {}, requestDevice: async () => device }) };
      const seen = [];
      const gpu = await requestGpu({ gpu: stand, track: false, onError: (m) => seen.push(m) });
      const handlers = listeners.filter(([type]) => type === 'uncapturederror');
      ctx.eq(handlers.length, 1, 'one uncaptured-error listener');
      handlers[0][1]({ error: { message: 'a buffer could not be created' } });
      ctx.eq(seen.join('|'), 'a buffer could not be created', 'the page callback got the message');
      ctx.eq(gpu.errors.join('|'), 'a buffer could not be created', 'the error is kept in the report');
    },
  },
  {
    name: 'load: load A, B, A: the GPU byte count is the same for the same file each time, and returns to the empty level after a reset',
    break: 'reset-keeps-buffers',
    rule: async (ctx) => {
      const env = await makeFrame(ctx, SMALL);
      try {
        const mem = trackDevice(env.device);
        const settled = async () => { await env.device.queue.onSubmittedWorkDone(); await Promise.resolve(); };
        const open = async (bytes) => {
          const { model, bin } = await parse(bytes);
          await env.frame.load(model, bin);
          env.frame.renderFrame();
          await settled();
          return mem.bytes;
        };
        const empty = mem.bytes;
        const a = fileA();
        const big = boxRow(3000, [0.4, 0.4, 0.9], { spacing: 1.2 }); // grows the tables: retired buffers must go too
        const first = await open(a);
        const other = await open(big);
        const again = await open(a);
        ctx.assert(other > first, 'the bigger file should use more GPU memory');
        ctx.eq(again, first, `GPU bytes after the same file opened again (first ${first}, in between ${other})`);
        env.frame.scene.reset();
        env.frame.culler.configure(0);
        await settled();
        const staging = env.frame.culler._staging ? env.frame.culler._staging.size : 0; // the stats read-back buffer stays
        ctx.eq(mem.bytes, empty + staging, 'GPU bytes after a reset are the empty level');
      } finally { env.done(); }
    },
  },
  {
    name: 'pool: data that fits one page within 4 KiB of its size is accepted, in a first page clamped to the page size',
    break: 'pool-first-page-unclamped',
    rule: async (ctx) => {
      const env = await makeFrame(ctx, { ...SMALL, sceneOptions: { pageBytes: 16384, maxPages: 1 } });
      try {
        const w = new GlbWriter();
        const pos = new Float32Array(1000 * 3);
        for (let i = 0; i < 1000; i++) pos.set([Math.sin(i), Math.cos(i * 0.5), (i % 10) * 0.1], i * 3);
        const p = w.accessor(pos, 'VEC3', { min: [-1, -1, 0], max: [1, 1, 0.9], target: 34962 });
        const idx = new Uint16Array(300);
        for (let i = 0; i < 300; i++) idx[i] = (i * 13) % 1000;
        const ind = w.accessor(idx, 'SCALAR', { target: 34963 });
        w.scene([w.node({ mesh: w.mesh([{ attributes: { POSITION: p }, indices: ind }]) })]);
        const { model, bin } = await parse(w.build());
        ctx.eq(bin.length, 12600, 'the BIN is 12600 bytes: 12608 with alignment, 4 KiB under the 16384-byte page');
        const info = await env.frame.load(model, bin);
        ctx.eq(info.pool.pages, 1, 'pages used');
        ctx.eq(info.pool.bytes, 16384, 'the page is clamped to the page size');
      } finally { env.done(); }
    },
  },
  {
    name: 'pool: converted data that spills out of the first page gets pages sized for what is left, not 1 MiB each',
    break: 'pool-spill-page-min',
    rule: async (ctx) => {
      // a device of our own (it asks for the adapter's limits), so the vertex stage can bind two pool pages
      const gpu = await requestGpu();
      try {
        const page = 2 * 1024 * 1024;
        const env = await makeFrame(ctx, { ...SMALL, device: gpu.device, sceneOptions: { pageBytes: page, maxPages: 2 } });
        try {
          ctx.assert(env.frame.scene.pages >= 2, `the device binds only ${env.frame.scene.pages} pool page(s); the test needs 2`);
          // the BIN almost fills page 0; 60 primitives of 12498 u8 indices become 1.5 MB of 16-bit indices
          const { model, bin } = await parse(convertedScene({ primitives: 60, indices: 12498, binBytes: page - 1000 }));
          ctx.assert(bin.length <= page && bin.length > page - 4096, `BIN size ${bin.length} must be just under a page`);
          const info = await env.frame.load(model, bin);
          ctx.eq(info.pool.pages, 2, 'the BIN page and one spill page');
          ctx.eq(info.prims, 60, 'primitives');
        } finally { env.done(); }
      } finally { gpu.device.destroy(); }
    },
  },
];
