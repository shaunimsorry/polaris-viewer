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

// Reloading the open file: what the page does when the watch state machine (src/core/watch.js) says the file is
// settled. It reads the new version into a scene built beside the old one, checks that the file is still that
// version, and swaps the scene in. It touches no page element (the page's own code, src/ui/app.js, shows the
// result), so a test can drive it with a frame and a stand-in for the live file.
//
//   const watcher = createFileWatcher({ live, frame, isCurrent, onReloaded });
//   await watcher.start(baseline);

import { loadGlb } from '../core/gltf.js';
import { createWatcher, verifyGlb } from '../core/watch.js';
import { isBroken } from '../core/testhooks.js';

export const sameStat = (a, b) => a !== null && b !== null && a.size === b.size && a.lastModified === b.lastModified;
export const retryError = (message) => Object.assign(new Error(message), { retry: true });

/** How long the BIN took to read: 0 for a file with no BIN chunk (cameras and empty nodes only), which has no stream to time. */
export const binReadMs = (bin) => (isBroken('open-no-bin-crashes') ? bin.ms : (bin ? bin.ms : 0)); // planted break: a file with no BIN fails on `bin.ms`

/**
 * What the page says when a reload failed: `{ head, tail }` around the error's own text. Normally the picture still shows
 * the last good version. When the reload fell back to loading in place and that failed too (`error.pictureLost`), the old
 * version was already dropped, so the message says the picture could not be loaded.
 */
export function reloadFailureText(error) {
  const lost = Boolean(error && error.pictureLost) && !isBroken('reload-failure-text-says-last-good'); // planted break: the message claims a picture that is gone
  if (lost) return { head: 'The picture could not be loaded. ', tail: ' The old version was dropped to make room, so nothing is shown now; the next save is tried automatically.' };
  return { head: 'The file could not be reloaded. ', tail: ' The picture shows the last good version; the next save is tried automatically.' };
}

/**
 * Reload the open file from `live`. The watcher calls it once the file is settled and checked. Resolves with the
 * numbers of the reload (phase times, bytes, `info` of the scene); rejects with an error that has `retry` set when
 * the file changed (or could not be looked at) before the swap, and then nothing of the new version is left on the GPU.
 * @param {object} o
 * @param {object} o.frame the engine's frame
 * @param {{ kind: string, stat: () => Promise<object>, open: (stat: object) => Promise<object> }} o.live
 * @param {() => boolean} o.isCurrent false once another file has been opened: the reload then stops
 * @param {object} o.job what the watcher passes: { stat, detectMs, stableMs, seenAt, stableAt, attempt }
 * @param {() => (null | { stat: object, read: object, ms: number })} o.checked the check that ran during the wait, when it was for this version
 * @param {number} [o.binPartBytes]
 */
export async function reloadFile({ frame, live, isCurrent, job, checked, binPartBytes }) {
  const t0 = performance.now();
  let v = checked();
  if (!v) { // the check ran on another version of the file: do it again for this one
    const tc = performance.now();
    v = { stat: job.stat, read: await verifyGlb(await live.open(job.stat)), ms: 0 };
    v.ms = performance.now() - tc;
  }
  // the BIN is read in parts while the model is built and the first parts go up to the GPU
  const { model, bin, phases } = await loadGlb(null, { readBin: true, streamBin: true, binPartBytes, read: v.read });
  const marks = {};
  let staged = null;
  let swapping = false; // `commit` has begun: it frees what it must, whatever happens
  let done;
  try {
    staged = await frame.stageReload(model, bin, (n, ms) => { marks[n] = ms; });
    // everything read must still be the version that was settled: if the file was saved again meanwhile, read it again
    const after = await live.stat();
    if (!isCurrent()) throw new Error('another file was opened meanwhile');
    if (!sameStat(after, job.stat) && !isBroken('reload-skips-version-check')) throw retryError('the file changed while it was being read'); // planted break: what was read is swapped in whatever the file is now
    swapping = true;
    done = await staged.commit();
  } catch (e) {
    if (staged && !swapping && !isBroken('reload-stat-throw-leaks')) staged.discard(); // planted break: a failure between the staging and the swap leaves the staged scene, and every later load waits for it
    if (!staged) { // the new version could not be built
      if (e && e.name === 'NotReadableError') throw retryError('the file changed while it was being read');
      throw e;
    }
    if (!isCurrent() || (e && e.retry)) throw e;
    throw retryError(`the file could not be looked at before it was swapped in (${(e && e.message) || e})`);
  }
  const t1 = performance.timeOrigin + performance.now(); // the first frame of the new version is done on the GPU
  // How long the change waited to be seen is not known; two upper bounds are: the time since the last look that
  // still saw the old file, and the time since the new file was written (its modification time)
  const written = live.kind === 'server' ? job.stat.lastModified / 1000 : job.stat.lastModified;
  const detectMs = Math.max(0, Math.min(job.detectMs, performance.timeOrigin + job.seenAt - written));
  return {
    t1,
    seenAt: performance.timeOrigin + job.seenAt, // the change was seen, the file was settled, the reload began: on the epoch clock, for measurements
    stableAt: performance.timeOrigin + job.stableAt,
    startAt: performance.timeOrigin + t0,
    detectMs,
    stableMs: job.stableMs,
    checkMs: v.ms,
    readMs: binReadMs(bin),
    parseMs: phases.buildMs + phases.boundsMs,
    tablesMs: marks.plan + marks.tables,
    uploadMs: marks.binUpload + marks.upload,
    clustersMs: marks.clusters,
    firstFrameMs: done.firstFrameMs,
    totalMs: detectMs + job.stableMs + (performance.now() - t0),
    peakBytes: done.peakBytes,
    beforeBytes: done.beforeBytes,
    afterBytes: done.afterBytes,
    attempt: job.attempt,
    nodes: done.info.nodes,
    fellBack: staged.fellBack === true,
    stat: job.stat,
    info: done.info,
  };
}

/**
 * The watcher of one open file: the state machine of src/core/watch.js with the page's way of looking at the file,
 * checking it and reloading it. `onReloaded(r)` is told the numbers of each finished reload. `timers`: `now`,
 * `setTimer` and `clearTimer` (the page's own by default).
 * @param {{ live: object, frame: object, isCurrent: () => boolean, onReloaded?: (r: object) => void, binPartBytes?: () => (number | undefined), timers?: object }} o
 */
export function createFileWatcher({ live, frame, isCurrent, onReloaded = () => {}, binPartBytes = () => undefined, timers = {} }) {
  let verified = null; // the header and JSON of the version that was checked last, reused by the reload
  return createWatcher({
    stat: () => live.stat(),
    verify: async (stat) => {
      try {
        const t0 = performance.now();
        const read = await verifyGlb(await live.open(stat));
        verified = { stat, read, ms: performance.now() - t0 };
        return null;
      } catch (e) {
        verified = null;
        return e && e.message ? e.message : String(e);
      }
    },
    reload: async (job) => {
      const r = await reloadFile({ frame, live, isCurrent, job, binPartBytes: binPartBytes(), checked: () => (verified && sameStat(verified.stat, job.stat) ? verified : null) });
      onReloaded(r);
      return r;
    },
    now: timers.now || (() => performance.now()),
    setTimer: timers.setTimer || ((fn, ms) => setTimeout(fn, ms)),
    clearTimer: timers.clearTimer || ((h) => clearTimeout(h)),
    pollMs: live.pollMs,
  });
}
