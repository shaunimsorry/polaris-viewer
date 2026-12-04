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

// What the watch state machine (src/core/watch.js) needs from the browser: for one open file, a "live" object
//
//   kind          'handle' | 'server'
//   name          the file name
//   how           a short text on how changes are found (for the page to show)
//   pollMs        how often to look when nothing has been heard
//   stat()        -> Promise<{ size, lastModified }>   the file now; metadata only, nothing is read
//   stats         { calls, totalMs, maxMs } of the looks so far
//   open(stat)    -> Promise<source>   a byte source (src/platform/source.js) for exactly that version; rejects
//                 with an error that has `retry` set when the file is not that version any more
//   subscribe(onHint)  -> () => void   tell `onHint(sinceMs)` the moment the browser says the file changed, and
//                 when the page becomes visible again (a hidden page's timers are slowed down, so the poll may
//                 have been asleep); the returned function stops it. `sinceMs` is the clock (performance.now) of
//                 the last look that saw the old file, when known, else null.
//
// Two kinds exist.
//   - A file handle (picker or drop): `handle.getFile()` gives the file as it is now, `lastModified` and `size`
//     without reading it. A FileSystemObserver, when the browser has one and accepts the file, says at once that
//     something changed; the poll in the state machine is always there as well.
//   - A file served by the helper at `/file`: the helper looks at the file every 100 ms and pushes a message over
//     Server-Sent Events (`/events`); `/file-stat` gives its size and time as the file is now. Every range read
//     carries the ETag of the version it was opened for (If-Range), so a save of the same size between two reads is caught.
// A page served by anything else has neither, and says the file is not watched.

import { openSource } from './source.js';
import { isBroken } from '../core/testhooks.js';

const retryError = (message) => Object.assign(new Error(message), { retry: true });

const same = (a, b) => a.size === b.size && a.lastModified === b.lastModified;

/** Call `onHint(null)` whenever the page becomes visible; returns the function that stops it. `doc` is the document, or a stand-in. */
function onVisible(doc, onHint) {
  if (!doc || typeof doc.addEventListener !== 'function' || isBroken('live-visibility-ignored')) return () => {}; // planted break: coming back to the page is not a reason to look
  const fn = () => { if (doc.visibilityState === 'visible') onHint(null); };
  doc.addEventListener('visibilitychange', fn);
  return () => doc.removeEventListener('visibilitychange', fn);
}

/** Make `live.stat` count its calls and time them: `live.stats` = { calls, totalMs, maxMs } (what a look at the file costs). */
function timed(live) {
  const look = live.stat;
  live.stats = { calls: 0, totalMs: 0, maxMs: 0 };
  live.stat = async () => {
    const t0 = performance.now();
    try {
      return await look();
    } finally {
      const ms = performance.now() - t0;
      live.stats.calls++;
      live.stats.totalMs += ms;
      if (ms > live.stats.maxMs) live.stats.maxMs = ms;
    }
  };
  return live;
}

/** A live object for a file handle. `observerClass` is the browser's FileSystemObserver, or a stand-in in tests. */
export function handleLive(handle, { observerClass = globalThis.FileSystemObserver, doc = globalThis.document } = {}) {
  const live = {
    kind: 'handle',
    name: handle.name || '',
    how: 'file handle, polled every 250 ms',
    pollMs: 250,
    observing: false,
    hints: 0, // messages heard from the observer
    records: '', // the kinds of change the last message named
    observeError: '', // why the observer could not be used, when it could not
    async stat() {
      const f = await handle.getFile();
      return { size: f.size, lastModified: f.lastModified };
    },
    async open(stat) {
      const f = await handle.getFile();
      if (!same(f, stat) && !isBroken('live-open-skips-version-check')) throw retryError('the file changed before it could be read'); // planted break: any version is read
      return guard(await openSource(f), (e) => e && e.name === 'NotReadableError', 'the file changed while it was being read');
    },
    subscribe(onHint) {
      const stopVisible = onVisible(doc, onHint);
      if (typeof observerClass !== 'function' || isBroken('live-observer-ignored')) return stopVisible;
      let observer = null;
      let stopped = false;
      try {
        observer = new observerClass((records) => { if (!stopped) { live.hints++; live.records = (records || []).map((r) => r.type).join(','); onHint(null); } });
        Promise.resolve(observer.observe(handle)).then(() => { live.observing = !stopped; live.how = 'file handle, observed and polled every 250 ms'; }, (e) => {
          live.observeError = (e && e.message) || String(e);
          observer = null; // the browser does not observe this file: the poll alone looks
        });
      } catch {
        observer = null;
      }
      return () => {
        stopVisible();
        stopped = true;
        live.observing = false;
        try { if (observer) observer.disconnect(); } catch { /* already gone */ }
      };
    },
  };
  return timed(live);
}

/**
 * A byte source whose reads fail with `retry` when `isChange(error)` (a function, or an async one) says the file is not
 * the version the source was opened for. An error that already has `retry` is passed on as it is.
 */
function guard(source, isChange, message) {
  const turn = async (e) => { // planted break: a read that finds the file changed is an error, not a retry
    if (e && e.retry) throw e;
    throw (await isChange(e)) && !isBroken('helper-changed-not-retry') ? retryError(message) : e;
  };
  const read = source.read;
  source.read = async (offset, length) => {
    try {
      return await read(offset, length);
    } catch (e) {
      return turn(e);
    }
  };
  if (typeof source.slices === 'function') {
    const slices = source.slices;
    source.slices = async function* (offset, length) {
      try {
        yield* slices.call(source, offset, length);
      } catch (e) {
        await turn(e);
      }
    };
  }
  return source;
}

/** A read of the served file that found another version of it: the response named another ETag or Last-Modified, or the body was not the size that was announced. */
const servedChanged = (e) => e && e.name === 'SourceError' && (e.code === 'changed' || e.code === 'size');

/**
 * A live object for the file the helper serves at `url` (the page's own `/file`), or null when this page's server
 * does not offer watching (no `/file-stat`). `fetchFn`, `eventSourceClass` and `now` are the browser's, or stand-ins.
 */
export async function serverLive(url, { fetchFn = globalThis.fetch.bind(globalThis), eventSourceClass = globalThis.EventSource, now = () => performance.now(), doc = globalThis.document } = {}) {
  const base = new URL(url, globalThis.location.href);
  const statUrl = new URL('/file-stat', base).href;
  const eventsUrl = new URL('/events', base).href;
  const look = async () => {
    const r = await fetchFn(statUrl, { cache: 'no-store' });
    if (!r.ok) throw new Error(`the server answered ${r.status} for the file's size and time`);
    const j = await r.json();
    return { size: j.size, lastModified: j.mtimeUs };
  };
  try {
    if (!isBroken('live-server-probe-skipped')) await look(); // planted break: a server that cannot report is taken for one that can
  } catch {
    return null;
  }
  const live = {
    kind: 'server',
    name: base.pathname.split('/').pop() || base.pathname,
    how: 'served by the helper, which pushes a message when the file changes',
    pollMs: 1000,
    connected: false,
    stat: look,
    async open(stat) {
      // A read that breaks off is the file changed under the reader whenever a fresh look at the file differs from
      // `stat`, whatever the error is: the helper ends an answer short when it sees the file change, and the browser
      // reports that as a TypeError (a body cut short), not as a size error. An error with the file unchanged is real.
      const changedSince = async () => {
        if (isBroken('helper-cut-body-not-retry')) return false; // planted break: only a size or version error is a retry
        try { return !same(await look(), stat); } catch { return false; }
      };
      const source = guard(await openSource(base.href), async (e) => servedChanged(e) || changedSince(), 'the file changed while it was being read');
      const after = await look();
      if (!same(after, stat)) throw retryError('the file changed before it could be read');
      return source;
    },
    subscribe(onHint) {
      const stopVisible = onVisible(doc, onHint);
      if (typeof eventSourceClass !== 'function') return stopVisible;
      const es = new eventSourceClass(eventsUrl);
      es.addEventListener('open', () => { live.connected = true; });
      es.addEventListener('error', () => { live.connected = false; });
      es.addEventListener('change', (ev) => {
        let since = null;
        try {
          const m = JSON.parse(ev.data);
          if (typeof m.prevAt === 'number') since = now() - (Date.now() - m.prevAt);
        } catch { /* a message without a time: the state machine uses its own */ }
        if (!isBroken('live-event-ignored')) onHint(since); // planted break: a pushed message is not passed on
      });
      return () => { stopVisible(); es.close(); };
    },
  };
  return timed(live);
}
