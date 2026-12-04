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

// Watching one file and reloading it when it changes: the state machine. It touches no browser
// service. The clock, the timers, the file's size and modification time (`stat`), the check that
// a file is a whole GLB (`verify`) and the reload itself are all handed in, so a test drives it
// with a fake clock and a fake file, and the page hands it the real ones (src/platform/live.js).
//
//   const w = createWatcher({ stat, verify, reload, now, setTimer, clearTimer });
//   await w.start();            // the file as it is now is the version on screen
//   w.on('reload', (e) => ...); // one event per finished reload: { detectMs, stableMs, ... }
//   w.notify();                 // a hint from outside (a file observer, a server message): look now
//   w.pause(); w.resume();
//
// How a change becomes a reload:
//   1. A poll (every `pollMs`) or a hint finds that the size or the modification time differs from
//      the version that was last taken for reading.
//   2. Settling. The file must show the same size and modification time over two looks `stableMs`
//      apart, and `verify` must accept it (the GLB header length equals the file size, the JSON
//      chunk parses). `verify` runs during the wait, so a good file costs no extra time. A file that
//      is still growing, or that does not verify yet, is looked at again; it is never read half
//      written. A file that does not verify `giveUpAfter` times in a row with nothing changing is
//      reported as an error, and the next change starts again.
//   3. `reload` is called once. While it runs, further changes only mark that one more reload is
//      owed: any number of changes during a reload make exactly one more reload after it.
//   4. A reload that throws an error with `retry` set (the file changed under the reader) settles
//      again, a few times; any other error is reported and the watcher stays armed.
//   5. A file that cannot be looked at for `MISSING_MS` in a row (deleted, or renamed away for good) is
//      `missing`: the state stays as it is, the looking goes on, and a file that comes back is reloaded.
// Pausing stops all looking: nothing is reloaded while paused, and resuming looks at once.

import { readGlb } from './glb.js';
import { isBroken } from './testhooks.js';

export const POLL_MS = 250;
export const STABLE_MS = 100;
export const RETRY_MS = 100;
/** Settling attempts in a row that find a whole, unchanging file that does not verify, before the error is reported. */
export const GIVE_UP_AFTER = 12;
/** Reads in a row that find the file changed under the reader before the error is reported. */
export const MAX_READ_RETRIES = 5;
/** Looks in a row that cannot read the file at all before the error is reported. */
export const MAX_STAT_FAILURES = 8;
/** Milliseconds of looks in a row that find no file before the watcher calls the file missing. */
export const MISSING_MS = 5000;

const same = (a, b) => a !== null && b !== null && a.size === b.size && a.lastModified === b.lastModified;

/**
 * Is `source` ({ size, read(offset, length) }) a whole GLB? Reads the header and the chunk table and parses the
 * JSON chunk (the reader's own checks). Resolves with the reader's result, which the loader can use as it is
 * (so the JSON is read and parsed once), or throws a GlbError that says what is wrong.
 */
export function verifyGlb(source) {
  return readGlb(source);
}

/**
 * @param {object} o
 * @param {() => Promise<{ size: number, lastModified: number }>} o.stat the file now; rejects when it cannot be read (it may be in the middle of a rename)
 * @param {(stat: object) => Promise<null | string>} [o.verify] null when the file is a whole GLB, else why it is not (yet)
 * @param {(job: object) => Promise<object | void>} o.reload load the file. `job`: { stat, detectMs, stableMs, seenAt, stableAt, attempt } (the times are on the clock `now` gives). Resolves with whatever the page wants reported.
 * @param {() => number} o.now milliseconds
 * @param {(fn: () => void, ms: number) => any} o.setTimer
 * @param {(handle: any) => void} o.clearTimer
 * @param {number} [o.pollMs] @param {number} [o.stableMs] @param {number} [o.retryMs]
 */
export function createWatcher(o) {
  const pollMs = o.pollMs ?? POLL_MS;
  const stableMs = o.stableMs ?? STABLE_MS;
  const retryMs = o.retryMs ?? RETRY_MS;
  const verify = o.verify || (async () => null);
  const listeners = new Map();
  let state = 'stopped'; // stopped | idle | settling | reloading | paused
  let shown = null; // the size and time of the version last taken for reading
  let token = 0; // a new number cancels the settling in progress
  let queued = false; // a change was seen during a reload
  let pollTimer = null;
  let polling = false;
  let paused = false;
  let lastSameAt = 0; // the clock at the last look that found the file as it was
  let statFailures = 0;
  let failingSince = null; // the clock at the first of the looks in a row that found no file
  let missing = false;
  let lastError = null;
  let sleeper = null; // { handle, resolve } of the wait in progress

  const emit = (name, detail) => { for (const fn of [...(listeners.get(name) || [])]) fn(detail); };
  const setState = (s) => { if (state !== s) { state = s; emit('state', { state, paused, error: lastError, missing }); } };

  const sleep = (ms) => new Promise((resolve) => {
    sleeper = { resolve, handle: o.setTimer(() => { sleeper = null; resolve(); }, ms) };
  });
  const wake = () => { if (sleeper) { o.clearTimer(sleeper.handle); const r = sleeper.resolve; sleeper = null; r(); } };

  /** The file now, or null when it cannot be read. A run of failures is reported once, and one that lasts is `missing`. */
  async function look() {
    try {
      const s = await o.stat();
      statFailures = 0;
      failingSince = null;
      if (missing) { missing = false; emit('state', { state, paused, error: lastError, missing }); }
      return s;
    } catch (e) {
      if (failingSince === null) failingSince = o.now();
      if (++statFailures === MAX_STAT_FAILURES) {
        lastError = new Error(`the file cannot be read: ${(e && e.message) || e}`);
        emit('error', { error: lastError, stat: null, unreadable: true });
      }
      if (!missing && o.now() - failingSince >= MISSING_MS && !isBroken('watch-missing-not-reported')) { // planted break: a file that is gone is never called missing
        missing = true;
        emit('state', { state, paused, error: lastError, missing });
      }
      return null;
    }
  }

  function schedulePoll() {
    if (pollTimer !== null || state === 'stopped' || paused) return;
    pollTimer = o.setTimer(() => { pollTimer = null; poll().finally(schedulePoll); }, pollMs);
  }

  /** One look: a change starts settling (or, during a reload, marks one more reload owed). */
  async function poll() {
    if (polling || paused || state === 'stopped') return;
    polling = true;
    try {
      const s = await look();
      if (s === null || paused || state === 'stopped') return;
      if (same(s, shown)) { lastSameAt = o.now(); return; }
      if (state === 'idle') begin(s);
      else if (state === 'reloading') noticed(s);
    } finally { polling = false; }
  }

  /**
   * A change seen while a reload runs: it owes one more reload after this one (however many come). `shown` stays the
   * version that is being read, so a change that this note does not turn into a reload (watching paused meanwhile, or
   * the look after the reload finding no file) is still a difference from `shown`, and the next poll starts its reload.
   */
  function noticed(s) {
    if (same(s, shown)) return;
    if (isBroken('watch-pause-drops-owed')) shown = s; // planted break: the owed change is written over the version on screen
    queued = true;
  }

  function begin(first, since = null, attempt = 0) {
    const mine = ++token;
    setState('settling');
    run(mine, first, since === null ? lastSameAt : since, attempt).catch((e) => {
      // a bug in a handed-in function must not leave the watcher stuck in 'settling'
      lastError = e instanceof Error ? e : new Error(String(e));
      emit('error', { error: lastError, stat: first });
      if (mine === token) { setState(paused ? 'paused' : 'idle'); schedulePoll(); }
    });
  }

  async function run(mine, first, since, attempt) {
    const seenAt = o.now();
    emit('change', { at: seenAt, stat: first });
    let prev = first;
    let failures = 0;
    for (;;) {
      const verdict = verify(prev).then((v) => v, (e) => (e && e.message) || String(e));
      await sleep(stableMs);
      if (mine !== token) return;
      const next = await look();
      const reason = await verdict;
      if (mine !== token) return;
      if (next === null) { failures = 0; await sleep(retryMs); if (mine !== token) return; continue; }
      if (!same(next, prev) && !isBroken('watch-skips-stability')) { prev = next; failures = 0; continue; } // still changing
      if (reason !== null && !isBroken('watch-skips-verify')) {
        if (++failures >= GIVE_UP_AFTER) {
          shown = prev;
          lastError = new Error(`the file is not a GLB that can be read: ${reason}`);
          emit('error', { error: lastError, stat: prev, invalid: true });
          setState(paused ? 'paused' : 'idle');
          schedulePoll();
          return;
        }
        await sleep(retryMs);
        if (mine !== token) return;
        continue; // the same file again, looked at afresh
      }
      return reloadOnce(prev, since, seenAt, attempt);
    }
  }

  async function reloadOnce(stat, since, seenAt, attempt) {
    const stableAt = o.now();
    shown = stat;
    queued = false;
    setState('reloading');
    emit('stable', { at: stableAt, stat });
    let again = false;
    try {
      const result = await o.reload({ stat, detectMs: seenAt - since, stableMs: stableAt - seenAt, seenAt, stableAt, attempt });
      lastError = null;
      emit('reload', { stat, detectMs: seenAt - since, stableMs: stableAt - seenAt, result });
    } catch (e) {
      if (e && e.retry && attempt + 1 < MAX_READ_RETRIES && !isBroken('watch-no-retry')) again = true; // planted break: a file that changed under the reader is an error
      else {
        lastError = e instanceof Error ? e : new Error(String(e));
        emit('error', { error: lastError, stat });
        if (isBroken('watch-stops-after-error')) watcher.stop(); // planted break: one bad file ends the watching
      }
    }
    if (state === 'stopped') return;
    lastSameAt = o.now();
    if (isBroken('watch-reloads-twice')) queued = true; // planted break: every reload owes another
    const owed = again || (queued && !isBroken('watch-drops-queued-change'));
    queued = false;
    if (paused) { setState('paused'); return; }
    if (owed) {
      const s = await look();
      if (state === 'stopped' || paused) { if (paused) setState('paused'); return; }
      if (s !== null) { begin(s, lastSameAt, again ? attempt + 1 : 0); return; }
    }
    setState('idle');
    schedulePoll();
  }

  const watcher = {
    get state() { return state; },
    get paused() { return paused; },
    get error() { return lastError; },
    /** The file has been gone for `MISSING_MS`: it is still looked for. */
    get missing() { return missing; },
    /** The version on screen is the file as it is now (or `baseline`, a size and time). Starts the polling. */
    async start(baseline = null) {
      if (state !== 'stopped') return;
      shown = baseline || (await look());
      lastSameAt = o.now();
      lastError = null;
      setState(paused ? 'paused' : 'idle');
      schedulePoll();
    },
    /** Stop for good. */
    stop() {
      token++;
      wake();
      if (pollTimer !== null && !isBroken('watch-stop-keeps-timer')) { o.clearTimer(pollTimer); pollTimer = null; } // planted break: the poll timer is left pending
      queued = false;
      setState('stopped');
    },
    /** Look at nothing until `resume`. A reload that has begun finishes. */
    pause() {
      if (paused || isBroken('watch-pause-ignored')) return; // planted break: pausing does nothing
      paused = true;
      if (state === 'stopped') return;
      token++;
      wake();
      if (pollTimer !== null) { o.clearTimer(pollTimer); pollTimer = null; }
      if (state !== 'reloading') setState('paused');
      else emit('state', { state, paused, error: lastError, missing });
    },
    /** Look again, now: a change made while paused is reloaded. */
    resume() {
      if (!paused) return;
      paused = false;
      if (state === 'stopped') return;
      if (state === 'paused') setState('idle');
      else emit('state', { state, paused, error: lastError, missing });
      schedulePoll();
      poll();
    },
    /** Something outside saw the file change (or may have): look now. `since`: the clock at the last look that saw the old file. */
    notify(since = null) {
      if (isBroken('watch-ignores-hint')) return; // planted break: a hint from outside is not heard
      if (paused || state === 'stopped' || (state !== 'idle' && state !== 'reloading')) return;
      look().then((s) => {
        if (s === null || paused) return;
        if (state === 'idle') {
          if (same(s, shown)) lastSameAt = o.now();
          else begin(s, since);
        } else if (state === 'reloading') noticed(s);
      });
    },
    on(name, fn) {
      if (!listeners.has(name)) listeners.set(name, new Set());
      listeners.get(name).add(fn);
      return () => listeners.get(name).delete(fn);
    },
  };
  return watcher;
}
