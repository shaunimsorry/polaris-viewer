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

// The page's reload of the open file (src/ui/reloadfile.js): the watcher, the stand-in for a file that the test
// saves again whenever it likes, and a real frame on the GPU. What happens when the look at the file fails
// between building the new version and swapping it in, and when the file is saved again (once, twice, quickly)
// while a reload is running. Every rule has a planted break checked inside src/.

import { makeFrame, openBytes, readPixels, diffPictures } from './lib/engine.js';
import { GlbWriter } from './lib/glbwriter.js';
import { addMesh, boxData, gridData } from './lib/synth.js';
import { loadGlb } from '../src/core/gltf.js';
import { reloadFile, createFileWatcher, retryError, binReadMs } from '../src/ui/reloadfile.js';

const deg = Math.PI / 180;
const FRONT = { target: [0, 1, 0], distance: 14, azimuth: 0, elevation: 15 * deg };
const SMALL = { width: 120, height: 90 };
const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

/** A ground and two boxes; version `n` puts the left box nearer to the viewer and gives it another colour. */
function scene(n) {
  const w = new GlbWriter();
  const colour = (rgb) => w.material({ pbrMetallicRoughness: { baseColorFactor: [rgb[0], rgb[1], rgb[2], 1], metallicFactor: 0 } });
  const ground = addMesh(w, gridData(1, 40), { material: colour([0.5, 0.5, 0.5]) });
  const left = addMesh(w, boxData(), { material: colour([0.2 + 0.1 * n, 0.9 - 0.1 * n, 0.2]) });
  const right = addMesh(w, boxData(), { material: colour([0.2, 0.3, 0.9]) });
  w.scene([
    w.node({ mesh: ground }),
    w.node({ mesh: left, translation: [-3, 0.5, n * 1.2 - 1] }),
    w.node({ mesh: right, translation: [3, 0.5, 0] }),
  ]);
  return w.build();
}

/** A file with nodes and a camera and nothing to draw: no buffers, so no BIN chunk. */
function cameraOnly() {
  const w = new GlbWriter();
  const camera = w.camera({ type: 'perspective', perspective: { yfov: 0.6, znear: 0.1 } });
  w.scene([w.node({ name: 'Eye', camera, translation: [0, 1.6, 5] }), w.node({ name: 'Empty' })]);
  return w.build();
}

/**
 * A file the test saves again with `save(bytes)`. `stat()` is its size and a version number; `open(stat)` is a byte
 * source of exactly that version, and refuses (with `retry`) a version that is not the file any more, as the page's
 * own live objects do. `failNextStat` makes the next look fail.
 */
function fakeFile(bytes) {
  const f = {
    kind: 'handle', pollMs: 25, version: 1, bytes, failNextStat: false,
    save(next) { f.bytes = next; f.version++; },
    async stat() {
      if (f.failNextStat) { f.failNextStat = false; throw new Error('the file is not there for a moment'); }
      return { size: f.bytes.byteLength, lastModified: f.version };
    },
    async open(stat) {
      if (stat.lastModified !== f.version) throw retryError('the file changed before it could be read');
      const snapshot = f.bytes;
      return {
        size: snapshot.byteLength,
        read: async (offset, length) => snapshot.subarray(offset, offset + length),
      };
    },
  };
  return f;
}

const jobFor = (stat) => ({ stat, detectMs: 0, stableMs: 0, seenAt: performance.now(), stableAt: performance.now(), attempt: 0 });

/** `promise`, or a failure after `ms`: a load that waits for a scene that was never freed must fail the rule, not hang it. */
async function within(ms, what, promise) {
  let timer = null;
  const late = new Promise((_, reject) => { timer = setTimeout(() => reject(new Error(`${what}: still waiting after ${ms} ms`)), ms); });
  try {
    return await Promise.race([promise, late]);
  } finally {
    clearTimeout(timer);
  }
}

async function until(ms, what, test) {
  const end = performance.now() + ms;
  while (!test()) {
    if (performance.now() > end) throw new Error(`${typeof what === 'function' ? what() : what}: not so after ${ms} ms`);
    await sleep(10);
  }
}

const draw = async (env) => {
  env.frame.renderFrame();
  return readPixels(env.device, env.target.texture, env.target.width, env.target.height);
};

export const tests = [
  {
    name: 'reloadfile: when the look at the file fails between building the new version and swapping it in, the new version is freed, the reload is retried, and the next load and the next reload work',
    break: 'reload-stat-throw-leaks',
    rule: async (ctx) => {
      const env = await makeFrame(ctx, SMALL);
      try {
        const f = env.frame;
        const mem = f.mem;
        await openBytes(f, scene(1));
        f.camera.setView(FRONT);
        await draw(env);
        await f.whenIdle();
        const one = mem.bytes;
        const file = fakeFile(scene(1));
        file.save(scene(2));
        const options = (stat) => ({ frame: f, live: file, isCurrent: () => true, job: jobFor(stat), checked: () => null });
        file.failNextStat = true; // the first look after the new version is staged: the file is being renamed, or the helper is gone
        const e = await ctx.throws(() => reloadFile(options({ size: file.bytes.byteLength, lastModified: file.version })), 'a reload whose look at the file fails after staging');
        ctx.eq(e.retry, true, 'the error tells the watcher to settle and try again');
        await f.whenIdle();
        ctx.eq(mem.bytes, one, 'GPU bytes after the failed reload: the staged scene must be freed');
        ctx.eq(f.scene.pool.pages.length, 1, 'pool pages after the failed reload');
        // the next load is not left waiting for the scene that was staged
        const again = await loadGlb(scene(1), { readBin: true });
        await within(3000, 'the next load', f.load(again.model, again.bin));
        ctx.eq(f.scene.info.nodes, 3, 'the scene after the next load');
        // and the next reload works
        file.save(scene(3));
        const r = await within(3000, 'the next reload', reloadFile(options({ size: file.bytes.byteLength, lastModified: file.version })));
        ctx.eq(r.stat.lastModified, file.version, 'the version the next reload shows');
        await f.whenIdle();
        ctx.eq(mem.bytes, one, 'GPU bytes after the next reload');
      } finally { env.done(); }
    },
  },
  {
    name: 'reloadfile: a save that lands while a reload reads is never shown (the latest is read again), and one that lands during the swap is queued once; the picture ends as the latest version',
    break: 'reload-skips-version-check',
    rule: async (ctx) => {
      const env = await makeFrame(ctx, SMALL);
      const file = fakeFile(scene(1));
      let watcher = null;
      try {
        const f = env.frame;
        await openBytes(f, scene(1));
        f.camera.setView(FRONT);
        f.setMode('free');
        const before = f.camera.pose();
        const shown = []; // the version of each reload that was swapped in
        watcher = createFileWatcher({ live: file, frame: f, isCurrent: () => true, onReloaded: (r) => shown.push(r.stat.lastModified) });
        const errors = [];
        watcher.on('error', (e) => errors.push(e.error.message));
        await watcher.start(await file.stat());

        // 1. two saves in a row the moment the reload begins: that reload must not show its version; the latest follows
        let armed = true;
        watcher.on('state', (e) => {
          if (e.state !== 'reloading' || !armed) return;
          armed = false;
          file.save(scene(3));
          file.save(scene(4));
        });
        file.save(scene(2)); // version 2
        await until(2500, 'the reload after the saves', () => shown.length >= 1);
        await sleep(400); // anything else that wants to reload would do it now
        ctx.eq(file.version, 4, 'versions saved');
        ctx.eq(JSON.stringify(shown), JSON.stringify([4]), 'versions swapped in: the ones read while the file changed must not be');
        ctx.eq(errors.length, 0, `errors reported for saves that only landed during a reload: ${errors.join('; ')}`);

        // 2. a save during the swap itself, after the version check has passed: the swap finishes, one more reload follows
        const stage = f.stageReload.bind(f);
        f.stageReload = async (...args) => {
          const staged = await stage(...args);
          const commit = staged.commit;
          return { ...staged, commit: () => { f.stageReload = stage; file.save(scene(6)); return commit(); } };
        };
        file.save(scene(5)); // version 5, then version 6 during its swap
        await until(2500, () => `the reloads of the saves during the swap (swapped in so far: ${JSON.stringify(shown)}; errors: ${errors.join('; ')})`, () => shown.length >= 3);
        await sleep(400);
        ctx.eq(file.version, 6, 'versions saved');
        ctx.eq(JSON.stringify(shown), JSON.stringify([4, 5, 6]), 'versions swapped in: the one that was being swapped, then exactly one reload of the latest');
        ctx.eq(errors.length, 0, `errors reported: ${errors.join('; ')}`);

        // the picture is the latest version, seen from where the camera was, and the camera is where it was
        ctx.eq(JSON.stringify(f.camera.pose()), JSON.stringify(before), 'the camera after the reloads');
        const mine = await draw(env);
        const alone = await makeFrame(ctx, SMALL);
        try {
          await openBytes(alone.frame, scene(6));
          alone.frame.camera.setPose(before);
          ctx.eq(diffPictures(mine, await draw(alone), 0).pixels, 0, 'pixels that differ from the latest version opened alone');
        } finally { alone.done(); }
      } finally {
        if (watcher) watcher.stop();
        await sleep(30);
        env.done();
      }
    },
  },
  {
    name: 'reloadfile: a GLB with no BIN chunk (nodes and a camera only) is opened and reloaded without an error, and its read time is 0',
    break: 'open-no-bin-crashes',
    rule: async (ctx) => {
      const env = await makeFrame(ctx, SMALL);
      try {
        const f = env.frame;
        const bytes = cameraOnly();
        // the page's first open: read and parse, build, load; the read time it shows comes from `binReadMs`
        const first = await loadGlb(bytes, { readBin: true, streamBin: true });
        ctx.eq(first.bin, null, 'the BIN of a file that has none');
        const info = await f.load(first.model, first.bin);
        ctx.eq(info.nodes, 2, 'nodes of the file that was opened');
        ctx.eq(binReadMs(first.bin), 0, 'the read time of a file with no BIN');
        // and the reload of such a file
        const file = fakeFile(cameraOnly());
        file.save(cameraOnly());
        const stat = { size: file.bytes.byteLength, lastModified: file.version };
        const r = await within(3000, 'the reload', reloadFile({ frame: f, live: file, isCurrent: () => true, job: jobFor(stat), checked: () => null }));
        ctx.eq(r.nodes, 2, 'nodes after the reload');
        ctx.eq(r.readMs, 0, 'the read time shown for the reload');
      } finally { env.done(); }
    },
  },
];
