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

// What the page does to find that the open file changed: a dropped file keeps its handle, a handle gives the
// file as it is now (and says when a snapshot of it is out of date), a file observer's message and a message
// pushed by the helper are passed on, and the last handle is kept in IndexedDB. Browser services are replaced
// by stand-ins where a test cannot make them (a dropped item, the helper's event stream); the stored handle is
// a real one from the page's private file system. Every rule has a planted break checked inside src/.

import { wireFileInputs } from '../src/platform/files.js';
import { handleLive, serverLive } from '../src/platform/live.js';
import { saveHandle, loadHandle, forgetHandle } from '../src/platform/handlestore.js';

/** A stand-in for an element: listeners by name, and `fire`. */
function target() {
  const listeners = new Map();
  return {
    classList: { add() {}, remove() {} },
    value: '',
    files: null,
    addEventListener(name, fn) { listeners.set(name, fn); },
    removeEventListener(name) { listeners.delete(name); },
    fire(name, ev = {}) { listeners.get(name)({ preventDefault() {}, ...ev }); },
  };
}

const tick = () => new Promise((r) => setTimeout(r, 0));

/** A handle whose file the test changes with `save(size, time)`: `getFile()` gives a File of that size and time, and counts. */
function fakeHandle(name = 'scene.glb') {
  const h = {
    name, kind: 'file', size: 100, lastModified: 10, calls: 0,
    async getFile() { h.calls++; return new File([new Uint8Array(h.size)], name, { lastModified: h.lastModified }); },
    save(size, lastModified) { h.size = size; h.lastModified = lastModified; },
  };
  return h;
}


/** A stand-in for a document: `visibilityState`, and listeners by name that the test fires. */
function fakeDocument() {
  const listeners = new Set();
  const d = {
    visibilityState: 'visible',
    addEventListener(name, fn) { if (name === 'visibilitychange') listeners.add(fn); },
    removeEventListener(name, fn) { if (name === 'visibilitychange') listeners.delete(fn); },
    count: () => listeners.size,
    show(state) { d.visibilityState = state; for (const fn of [...listeners]) fn(); },
  };
  return d;
}

/**
 * The helper's `/file` and `/file-stat` as `fetch` sees them: a file the test saves again with `save(bytes)`, a strong ETag
 * of its version, ranges, and If-Range honoured (a range read that names another version gets the whole file). `short`
 * makes a range answer carry fewer bytes than it announces; `cut` (the ETag text the answer began with) makes the body
 * break off with a network error, as the browser reports an answer that ends before its Content-Length; `ignoreIfRange` makes a range answer name the file's own
 * ETag whatever If-Range said. `requests` records what was asked, and `unread()` counts the bodies given out that were
 * neither read to the end nor cancelled (each holds one of the browser's connections to the server).
 */
function fakeHelper(bytes) {
  const h = {
    bytes, version: 1, short: false, cut: '', ignoreIfRange: false, requests: [], opened: 0, finished: 0,
    save(next) { h.bytes = next; h.version++; },
    etag: () => `"v${h.version}"`,
    unread: () => h.opened - h.finished,
    body(data, breaks = false) {
      h.opened++;
      let done = false;
      let sent = false;
      const finish = () => { if (!done) { done = true; h.finished++; } };
      return new ReadableStream({
        pull(controller) {
          if (!sent) { sent = true; controller.enqueue(data); return; }
          finish();
          if (breaks) controller.error(new TypeError('network error')); else controller.close();
        },
        cancel() { finish(); },
      });
    },
    async fetch(url, init = {}) {
      const path = new URL(url, 'http://127.0.0.1/').pathname;
      const method = init.method || 'GET';
      const headers = init.headers || {};
      h.requests.push({ method, path, headers: { ...headers } });
      if (path === '/file-stat') return new Response(JSON.stringify({ size: h.bytes.byteLength, mtimeUs: h.version }), { status: 200 });
      const base = { 'accept-ranges': 'bytes', etag: (method !== 'HEAD' && h.cut) || h.etag() };
      if (method === 'HEAD') return new Response(null, { status: 200, headers: { ...base, 'content-length': String(h.bytes.byteLength) } });
      const m = /^bytes=(\d+)-(\d+)$/.exec(headers.Range || '');
      if (!m || (headers['If-Range'] && headers['If-Range'] !== h.etag() && !h.ignoreIfRange && !h.cut)) {
        return new Response(h.body(h.bytes), { status: 200, headers: { ...base, 'content-length': String(h.bytes.byteLength) } });
      }
      const lo = Number(m[1]);
      const hi = Math.min(Number(m[2]), h.bytes.byteLength - 1);
      const body = h.bytes.subarray(lo, hi + 1);
      const sent = h.short ? body.subarray(0, body.byteLength - 2) : h.cut ? body.subarray(0, body.byteLength >> 1) : body;
      return new Response(h.body(sent, h.cut), {
        status: 206,
        headers: { ...base, 'content-range': `bytes ${lo}-${hi}/${h.bytes.byteLength}`, 'content-length': String(body.byteLength) },
      });
    },
  };
  return h;
}

/** Run `fn` with the page's global `fetch` replaced by `helper.fetch` (the byte source reads through it). */
async function withHelperFetch(helper, fn) {
  const real = globalThis.fetch;
  globalThis.fetch = (url, init) => helper.fetch(url, init);
  try {
    return await fn();
  } finally {
    globalThis.fetch = real;
  }
}

const fileBytes = (fill) => new Uint8Array(64).fill(fill);

export const tests = [
  {
    name: 'files: a dropped file keeps the handle the browser gives for it; a plain file input gives none',
    break: 'drop-handle-ignored',
    rule: async (ctx) => {
      const input = target();
      const drop = target();
      const seen = [];
      wireFileInputs({ input, dropTarget: drop, onFile: (file, handle) => seen.push({ file, handle }) });
      const file = { name: 'a.glb' };
      const handle = fakeHandle('a.glb');
      let asked = 0;
      drop.fire('drop', {
        dataTransfer: {
          files: [file],
          items: [{ kind: 'string' }, { kind: 'file', getAsFileSystemHandle: () => { asked++; return Promise.resolve(handle); } }],
        },
      });
      ctx.eq(seen.length, 1, 'files opened by the drop');
      ctx.eq(asked, 1, 'times the handle was asked for during the drop');
      ctx.eq(await seen[0].handle, handle, 'the handle given with the file');
      // a browser that cannot give handles, and a handle request that fails
      drop.fire('drop', { dataTransfer: { files: [file], items: [{ kind: 'file' }] } });
      ctx.eq(seen[1].handle, null, 'handle where the browser has none');
      drop.fire('drop', { dataTransfer: { files: [file], items: [{ kind: 'file', getAsFileSystemHandle: () => Promise.reject(new Error('no')) }] } });
      ctx.eq(await seen[2].handle, null, 'handle when asking for it fails');
      input.files = [file];
      input.fire('change');
      ctx.eq(seen[3].handle, null, 'handle from a plain file input');
    },
  },
  {
    name: 'live: a handle gives the file as it is now without reading it, and refuses to open a version that is no longer the one asked for',
    break: 'live-open-skips-version-check',
    rule: async (ctx) => {
      const h = fakeHandle();
      const live = handleLive(h, { observerClass: undefined });
      const s1 = await live.stat();
      ctx.eq(JSON.stringify(s1), JSON.stringify({ size: 100, lastModified: 10 }), 'the look at the file');
      const src = await live.open(s1);
      ctx.eq(src.size, 100, 'the source of the version that was asked for');
      h.save(140, 11); // saved again
      const e = await ctx.throws(() => live.open(s1), 'opening a version that was replaced');
      ctx.eq(e.retry, true, 'the error tells the watcher to settle and try again');
      ctx.eq(live.stats.calls, 1, 'looks counted');
      ctx.assert(live.stats.totalMs >= 0 && live.stats.maxMs >= 0, 'looks timed');
    },
  },
  {
    name: 'live: a file observer\'s message is passed on as a hint, and a browser without one is polled only',
    break: 'live-observer-ignored',
    rule: async (ctx) => {
      const made = [];
      class Observer {
        constructor(cb) { this.cb = cb; this.observed = null; this.disconnected = false; made.push(this); }
        async observe(h) { this.observed = h; }
        disconnect() { this.disconnected = true; }
      }
      const h = fakeHandle();
      const live = handleLive(h, { observerClass: Observer });
      const hints = [];
      const off = live.subscribe((since) => hints.push(since));
      await tick();
      ctx.eq(made.length, 1, 'observers made');
      ctx.eq(made[0].observed, h, 'the file observed');
      ctx.eq(live.observing, true, 'the page knows the file is observed');
      made[0].cb([{ type: 'modified' }]);
      ctx.eq(hints.length, 1, 'hints after a message');
      off();
      ctx.eq(made[0].disconnected, true, 'the observer is disconnected when watching stops');
      made[0].cb([{ type: 'modified' }]);
      ctx.eq(hints.length, 1, 'hints after watching stopped');
      const plain = handleLive(h, { observerClass: undefined });
      ctx.eq(typeof plain.subscribe(() => {}), 'function', 'a browser without an observer still gives a function that stops it');
      ctx.eq(plain.observing, false, 'not observed');
    },
  },
  {
    name: 'live: a server that cannot report the size and time of the file is not taken for one that can',
    break: 'live-server-probe-skipped',
    rule: async (ctx) => {
      const fetchFn = async () => ({ ok: false, status: 404, json: async () => ({}) });
      const none = await serverLive('/file', { fetchFn, eventSourceClass: undefined });
      ctx.eq(none, null, 'a server that has no /file-stat');
      let size = 100;
      const answers = async () => ({ ok: true, status: 200, json: async () => ({ size, mtimeUs: 5 }) });
      const live = await serverLive('/file', { fetchFn: answers, eventSourceClass: undefined });
      ctx.assert(live !== null, 'a server that reports');
      size = 220;
      ctx.eq(JSON.stringify(await live.stat()), JSON.stringify({ size: 220, lastModified: 5 }), 'the look at the file');
    },
  },
  {
    name: 'live: a message pushed by the helper is passed on as a hint, with the clock of the last look that saw the old file',
    break: 'live-event-ignored',
    rule: async (ctx) => {
      const sources = [];
      class FakeEventSource {
        constructor(url) { this.url = url; this.on = new Map(); this.closed = false; sources.push(this); }
        addEventListener(name, fn) { this.on.set(name, fn); }
        close() { this.closed = true; }
      }
      const fetchFn = async () => ({ ok: true, status: 200, json: async () => ({ size: 1, mtimeUs: 2 }) });
      const live = await serverLive('/file', { fetchFn, eventSourceClass: FakeEventSource, now: () => 1000 });
      const hints = [];
      const off = live.subscribe((since) => hints.push(since));
      ctx.eq(sources.length, 1, 'event streams opened');
      ctx.assert(/\/events$/.test(sources[0].url), `the stream's address: ${sources[0].url}`);
      sources[0].on.get('open')();
      ctx.eq(live.connected, true, 'connected');
      sources[0].on.get('change')({ data: JSON.stringify({ size: 9, mtimeUs: 3, prevAt: Date.now() - 40 }) });
      ctx.eq(hints.length, 1, 'hints after a message');
      ctx.assert(hints[0] <= 1000 - 30 && hints[0] >= 1000 - 400, `the clock of the last look at the old file: ${hints[0]}`);
      sources[0].on.get('change')({ data: 'not json' });
      ctx.eq(hints.length, 2, 'a message without a time is still a hint');
      ctx.eq(hints[1], null, 'and has no time');
      off();
      ctx.eq(sources[0].closed, true, 'the stream is closed when watching stops');
    },
  },
  {
    name: 'live: every range read of the helper\'s file carries the ETag of the version it began with, so a save of the same size between two reads is a retry, never a mixed picture',
    break: 'source-url-no-change-check',
    rule: async (ctx) => {
      const helper = fakeHelper(fileBytes(1));
      await withHelperFetch(helper, async () => {
        const live = await serverLive('/file', { fetchFn: (u, i) => helper.fetch(u, i), eventSourceClass: undefined, doc: null });
        const source = await live.open(await live.stat());
        const first = await source.read(0, 16);
        ctx.eq(first[0], 1, 'the first range read');
        helper.save(fileBytes(2)); // the same size, other bytes: a recolour
        const e = await ctx.throws(() => source.read(16, 16), 'a range read after a save of the same size');
        ctx.eq(e.retry, true, 'the error tells the watcher to settle and try again');
        const reads = helper.requests.filter((r) => r.headers.Range);
        ctx.assert(reads.length >= 2 && reads.every((r) => r.headers['If-Range'] === '"v1"'), `range reads must name the version they began with: ${JSON.stringify(reads.map((r) => r.headers))}`);
      });
    },
  },
  {
    name: 'live: on the helper path a read that finds the file changed (another ETag) or the wrong size is a retry for the watcher, not a failure',
    break: 'helper-changed-not-retry',
    rule: async (ctx) => {
      const helper = fakeHelper(fileBytes(1));
      await withHelperFetch(helper, async () => {
        const live = await serverLive('/file', { fetchFn: (u, i) => helper.fetch(u, i), eventSourceClass: undefined, doc: null });
        let source = await live.open(await live.stat());
        helper.save(fileBytes(3));
        const changed = await ctx.throws(() => source.read(0, 16), 'a read of a file that was saved again');
        ctx.eq(changed.retry, true, 'a read that found another version: retry');
        source = await live.open(await live.stat());
        helper.short = true; // the answer is shorter than it announced: the file shrank under the reader
        const size = await ctx.throws(() => source.read(0, 16), 'a read whose answer is cut short');
        ctx.eq(size.retry, true, 'a read whose answer was cut short: retry');
        helper.short = false;
        const fine = await (await live.open(await live.stat())).read(0, 16);
        ctx.eq(fine.byteLength, 16, 'a read of a file that did not change');
      });
    },
  },
  {
    name: 'live: on the helper path a read that breaks off with any error (the browser\'s TypeError for a body cut short) is a retry when the file now differs from the version that was opened; with the file unchanged it is a real failure',
    break: 'helper-cut-body-not-retry',
    rule: async (ctx) => {
      const helper = fakeHelper(fileBytes(1));
      await withHelperFetch(helper, async () => {
        const live = await serverLive('/file', { fetchFn: (u, i) => helper.fetch(u, i), eventSourceClass: undefined, doc: null });
        helper.cut = helper.etag(); // the answers begin as the version that was opened and break off
        let source = await live.open(await live.stat());
        helper.save(fileBytes(3)); // saved while the answer is read: the helper ends the answer short, the browser says TypeError
        const cut = await ctx.throws(() => source.read(0, 16), 'a read whose body breaks off after a save');
        ctx.eq(cut.retry, true, 'a body cut short by a save: retry');
        source = await live.open(await live.stat());
        helper.cut = helper.etag();
        const real = await ctx.throws(() => source.read(0, 16), 'a read whose body breaks off with the file unchanged');
        ctx.assert(!real.retry, 'a body cut short with the file unchanged is a failure, not a retry');
        ctx.assert(real instanceof TypeError, `the failure is the browser's own error: ${real}`);
      });
    },
  },
  {
    name: 'live: a read that finds the file changed leaves no unread response body behind, on the whole-file answer and on a range answer of another version',
    break: 'changed-body-not-cancelled',
    rule: async (ctx) => {
      const helper = fakeHelper(fileBytes(1));
      await withHelperFetch(helper, async () => {
        const live = await serverLive('/file', { fetchFn: (u, i) => helper.fetch(u, i), eventSourceClass: undefined, doc: null });
        let source = await live.open(await live.stat());
        ctx.eq((await source.read(0, 16))[0], 1, 'a read of the version that was opened');
        ctx.eq(helper.unread(), 0, 'bodies left unread after a good read');
        helper.save(fileBytes(2)); // If-Range fails: the answer is the whole new file
        const e1 = await ctx.throws(() => source.read(16, 16), 'a read after a save');
        ctx.eq(e1.retry, true, 'the retry');
        ctx.eq(helper.unread(), 0, 'bodies left unread after the whole-file answer of a changed file');
        helper.ignoreIfRange = true; // a range answer that names the new version
        source = await live.open(await live.stat());
        helper.save(fileBytes(3));
        const e2 = await ctx.throws(() => source.read(16, 16), 'a range read answered by another version');
        ctx.eq(e2.retry, true, 'the retry');
        ctx.eq(helper.unread(), 0, 'bodies left unread after a range answer of a changed file');
      });
    },
  },
  {
    name: 'live: coming back to the page (it becomes visible) is a hint to look at the file at once, on both paths; hidden is not',
    break: 'live-visibility-ignored',
    rule: async (ctx) => {
      const helper = fakeHelper(fileBytes(1));
      const doc = fakeDocument();
      const lives = [
        handleLive(fakeHandle(), { observerClass: undefined, doc }),
        await serverLive('/file', { fetchFn: (u, i) => helper.fetch(u, i), eventSourceClass: undefined, doc }),
      ];
      for (const live of lives) {
        const hints = [];
        const off = live.subscribe((since) => hints.push(since));
        doc.show('hidden');
        ctx.eq(hints.length, 0, `${live.kind}: hints when the page is hidden`);
        doc.show('visible');
        ctx.eq(hints.length, 1, `${live.kind}: hints when the page is visible again`);
        ctx.eq(hints[0], null, `${live.kind}: the hint has no time of a last look`);
        off();
        doc.show('visible');
        ctx.eq(hints.length, 1, `${live.kind}: hints after watching stopped`);
        ctx.eq(doc.count(), 0, `${live.kind}: listeners left on the document`);
      }
    },
  },
  {
    name: 'handles: the last handle is kept in IndexedDB and comes back as the same file; forgetting it leaves none',
    break: 'handle-store-skips-save',
    rule: async (ctx) => {
      const root = await navigator.storage.getDirectory();
      const handle = await root.getFileHandle('live-test.glb', { create: true });
      try {
        await forgetHandle();
        ctx.eq(await loadHandle(), null, 'a stored handle before anything was saved');
        ctx.eq(await saveHandle(handle), true, 'saved');
        const back = await loadHandle();
        ctx.assert(back !== null, 'nothing came back');
        ctx.eq(await back.isSameEntry(handle), true, 'the handle that came back is the same file');
        ctx.eq(back.name, 'live-test.glb', 'its name');
        await forgetHandle();
        ctx.eq(await loadHandle(), null, 'a stored handle after forgetting');
      } finally {
        await forgetHandle();
        await root.removeEntry('live-test.glb');
      }
    },
  },
];
