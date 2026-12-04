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

// Byte source adapter for the browser: turns a File or Blob, a FileSystemFileHandle,
// a URL, or an ArrayBuffer into a plain byte-source object. This is the only place
// the reader touches browser services; src/core/ takes the plain object and nothing
// else, so another host swaps this file for its own adapter.
//
// The plain byte-source object (the interface src/core/glb.js reads):
//   size          total bytes (number)                                   required
//   read(offset, length) -> Promise<Uint8Array>  exactly `length` bytes   required
// and, for callers that want them:
//   kind          'array' | 'blob' | 'handle' | 'url'
//   name          file name or URL ('' when unknown)
//   lastModified  milliseconds since the epoch, or null when not known
//   sliceBytes    the largest single read made against the underlying input
//   slices(offset, length)  async iterator of { offset, bytes }, each at most
//                 `sliceBytes` long, for callers that stream (GPU upload)
//
// Reads are always made in slices (default 64 MiB). A single `arrayBuffer()` of a
// multi-gigabyte file fails in the browser, so no code path reads a whole big
// input in one call. A read longer than one slice is assembled from slices into
// one pre-sized buffer; a URL is streamed into a pre-sized buffer.
//
// An ArrayBuffer source never copies: `read` returns a view into the input.
// Do not write into what a source returns.

import { isBroken } from '../core/testhooks.js';

/** Default size of one read against a File, handle or URL. */
export const SLICE_BYTES = 64 * 1024 * 1024;

export class SourceError extends Error {
  /** @param {string} code  'range' | 'http' | 'type' | 'size' | 'changed' */
  constructor(code, message) {
    super(message);
    this.name = 'SourceError';
    this.code = code;
  }
}

function checkSliceBytes(n) {
  if (!Number.isInteger(n) || n < 1) throw new SourceError('type', `sliceBytes must be a positive integer, got ${n}`);
  return n;
}

function checkRange(offset, length, size) {
  if (!Number.isInteger(offset) || offset < 0 || !Number.isInteger(length) || length < 0) {
    throw new SourceError('range', `read(offset, length) needs non-negative integers, got (${offset}, ${length})`);
  }
  if (offset + length > size && !isBroken('source-no-range-check')) {
    throw new SourceError('range', `read of ${length} bytes at ${offset} is beyond the end of the source (${size} bytes)`);
  }
}

function checkSignal(signal) {
  if (signal && signal.aborted) throw signal.reason || new DOMException('aborted', 'AbortError');
}

/**
 * Build the shared methods of a source around one primitive: `readPart(offset, length)`,
 * which returns at most `sliceBytes` bytes as a fresh or aliased Uint8Array.
 */
function makeSource(props, readPart, sliceBytes, signal) {
  const src = {
    ...props,
    sliceBytes,
    async read(offset, length) {
      checkRange(offset, length, src.size);
      if (length <= sliceBytes) {
        checkSignal(signal);
        return readPart(offset, length);
      }
      const out = new Uint8Array(length);
      for await (const part of src.slices(offset, length)) {
        const at = part.offset - offset - (isBroken('source-slices-misplaced') && part.offset > offset ? 1 : 0);
        out.set(part.bytes, at);
      }
      return out;
    },
    async *slices(offset, length) {
      checkRange(offset, length, src.size);
      // Planted break: ignore the slice limit and read everything in one piece.
      const step = isBroken('source-whole-read') ? Math.max(length, 1) : sliceBytes;
      const end = offset + length;
      for (let pos = offset; pos < end; pos += step) {
        checkSignal(signal);
        yield { offset: pos, bytes: await readPart(pos, Math.min(step, end - pos)) };
      }
    },
  };
  return src;
}

// ------------------------------------------------------------------ array

function arraySource(input, name, sliceBytes, signal, kind = 'array', lastModified = null) {
  const bytes = ArrayBuffer.isView(input)
    ? new Uint8Array(input.buffer, input.byteOffset, input.byteLength)
    : new Uint8Array(input);
  return makeSource(
    { kind, name, size: bytes.byteLength, lastModified },
    async (offset, length) => {
      const view = bytes.subarray(offset, offset + length);
      return isBroken('source-array-copies') ? view.slice() : view;
    },
    sliceBytes,
    signal,
  );
}

// ------------------------------------------------------------------- blob

function blobSource(blob, kind, name, sliceBytes, signal) {
  const lastModified = typeof blob.lastModified === 'number' && !isBroken('source-hides-last-modified') ? blob.lastModified : null;
  return makeSource(
    { kind, name, size: blob.size, lastModified },
    async (offset, length) => new Uint8Array(await blob.slice(offset, offset + length).arrayBuffer()),
    sliceBytes,
    signal,
  );
}

// -------------------------------------------------------------------- url

/**
 * Copy a response body into `target` starting at `at`. The body must hold exactly
 * `expected` bytes. Streaming means no second copy of the data is ever made.
 */
async function streamInto(response, target, at, expected, url) {
  const wrong = (got) => new SourceError('size',
    `${url}: ${expected} bytes were expected but the response has ${got}; the file changed while reading, or the response is compressed`);
  const lenient = isBroken('source-url-accept-size-mismatch'); // planted break: take whatever arrives
  if (!response.body) {
    const whole = new Uint8Array(await response.arrayBuffer());
    if (whole.byteLength !== expected && !lenient) throw wrong(whole.byteLength);
    target.set(whole.subarray(0, expected), at);
    return;
  }
  const reader = response.body.getReader();
  let pos = at;
  const end = at + expected;
  try {
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      if (pos + value.byteLength > end) {
        if (!lenient) throw wrong(`more (at least ${pos - at + value.byteLength})`);
        target.set(value.subarray(0, end - pos), pos);
        pos = end;
        break;
      }
      target.set(value, pos);
      pos += value.byteLength;
    }
  } catch (e) {
    try { await reader.cancel(); } catch { /* already closed */ }
    throw e;
  }
  if (pos !== end && !lenient) throw wrong(pos - at);
}

const changed = (href) => new SourceError('changed', `${href}: the file changed while reading`);

/** The error for a response that names another version of the file. Its body is cancelled first: unread, the browser keeps the connection until the body is collected. */
async function changedAfter(res, href) {
  if (!isBroken('changed-body-not-cancelled')) { // planted break: the whole new file is left unread on its connection
    try { await res.body?.cancel(); } catch { /* already closed */ }
  }
  return changed(href);
}

/** The Last-Modified header of `res` in milliseconds, or null. */
function lastModifiedOf(res) {
  const lm = Date.parse(res.headers.get('last-modified') || '');
  return Number.isFinite(lm) ? lm : null;
}

async function urlSource(url, sliceBytes, signal) {
  const href = String(url);
  let size = -1;
  let lastModified = null;
  let ranges = false;
  let etag = null; // the ETag and Last-Modified text seen first; later responses must agree
  let lmText = null;
  try {
    const head = await fetch(href, { method: 'HEAD', cache: 'no-store', signal });
    if (head.ok) {
      const len = head.headers.get('content-length');
      if (len !== null && /^\d+$/.test(len)) size = Number(len);
      lastModified = lastModifiedOf(head);
      etag = head.headers.get('etag');
      lmText = head.headers.get('last-modified');
      ranges = (head.headers.get('accept-ranges') || '').toLowerCase() === 'bytes';
    }
  } catch (e) {
    if ((signal && signal.aborted) || isBroken('source-url-no-head-fallback')) throw e;
    // Some URLs (blob:, data:) do not answer HEAD. Fall through to one whole GET below.
  }

  /** If-Range value: a strong ETag, else the Last-Modified text. */
  const validator = etag && !etag.startsWith('W/') ? etag : lmText;

  /** False when the response names a different version of the file than the first one. */
  const sameFile = (res) => {
    const e = res.headers.get('etag');
    if (etag && e && e !== etag) return false;
    const l = res.headers.get('last-modified');
    if (lmText && l && l !== lmText) return false;
    return true;
  };

  /** Stream a 200 response, which holds the whole file, into one pre-sized buffer. */
  async function wholeBody(res, announced) {
    if (announced >= 0) {
      const buf = new Uint8Array(announced);
      await streamInto(res, buf, 0, announced, href);
      return buf;
    }
    const len = res.headers.get('content-length');
    if (len !== null && /^\d+$/.test(len)) {
      const buf = new Uint8Array(Number(len));
      await streamInto(res, buf, 0, buf.byteLength, href);
      return buf;
    }
    // Length unknown: collect the chunks, then join once (this peaks at twice the file size).
    const parts = [];
    let total = 0;
    const reader = res.body.getReader();
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      parts.push(value);
      total += value.byteLength;
    }
    const buf = new Uint8Array(total);
    let at = 0;
    for (const p of parts) { buf.set(p, at); at += p.byteLength; }
    return buf;
  }

  if (size < 0 || !ranges) {
    // No usable HEAD answer, or no range support: stream the whole body once.
    const res = await fetch(href, { cache: 'no-store', signal });
    if (!res.ok) throw new SourceError('http', `${href}: HTTP ${res.status}`);
    const lm = isBroken('source-url-drops-last-modified') ? lastModified : (lastModified ?? lastModifiedOf(res));
    return arraySource(await wholeBody(res, size), href, sliceBytes, signal, 'url', lm);
  }

  let whole = null; // a promise for the file, once a server has sent all of it for a range request
  const src = makeSource(
    { kind: 'url', name: href, size, lastModified },
    async (offset, length) => {
      if (length === 0) return new Uint8Array(0);
      if (whole && !isBroken('source-url-200-refetch')) return (await whole).subarray(offset, offset + length);
      const check = !isBroken('source-url-no-change-check'); // planted break: neither If-Range nor a version comparison
      const headers = isBroken('source-url-ignores-range') ? {} : { Range: `bytes=${offset}-${offset + length - 1}` };
      if (check && validator) headers['If-Range'] = validator;
      const res = await fetch(href, { headers, cache: 'no-store', signal });
      if (src.lastModified === null && !isBroken('source-url-drops-last-modified')) src.lastModified = lastModifiedOf(res);
      if (res.status === 206) {
        if (check) {
          const m = /^bytes (\d+)-(\d+)\/(\d+|\*)$/.exec(res.headers.get('content-range') || '');
          if (!sameFile(res) || (m && (Number(m[1]) !== offset || (m[3] !== '*' && Number(m[3]) !== size)))) throw await changedAfter(res, href);
        }
        const buf = new Uint8Array(length);
        await streamInto(res, buf, 0, length, href);
        return buf;
      }
      if (res.status === 200) {
        // Either the file changed (a failed If-Range gets the new file in full) or the server
        // ignores Range. In the second case this one full body is kept and every later read
        // is served from memory: the file is never downloaded again.
        if (check && !sameFile(res)) throw await changedAfter(res, href);
        whole = wholeBody(res, size);
        return (await whole).subarray(offset, offset + length);
      }
      throw new SourceError('http', `${href}: HTTP ${res.status} for bytes ${offset}-${offset + length - 1}`);
    },
    sliceBytes,
    signal,
  );
  return src;
}

// ------------------------------------------------------------------- open

/**
 * Open a byte source.
 * @param {File | Blob | FileSystemFileHandle | string | URL | ArrayBuffer | ArrayBufferView | object} input
 *   A File/Blob, a file handle, a URL (string or URL), an ArrayBuffer or typed array, or
 *   an object that is already a source (returned as it is).
 * @param {{ sliceBytes?: number, signal?: AbortSignal, name?: string }} [opts]
 * @returns {Promise<object>} the source (see the top of this file)
 */
export async function openSource(input, opts = {}) {
  const sliceBytes = checkSliceBytes(opts.sliceBytes === undefined ? SLICE_BYTES : opts.sliceBytes);
  const signal = opts.signal || null;
  if (input && typeof input.read === 'function' && typeof input.size === 'number') return input;
  if (input instanceof ArrayBuffer || ArrayBuffer.isView(input)) return arraySource(input, opts.name || '', sliceBytes, signal);
  if (typeof Blob !== 'undefined' && input instanceof Blob) {
    return blobSource(input, 'blob', typeof input.name === 'string' ? input.name : (opts.name || ''), sliceBytes, signal);
  }
  if (input && typeof input.getFile === 'function') {
    const file = await input.getFile();
    return blobSource(file, 'handle', file.name || input.name || '', sliceBytes, signal);
  }
  if (typeof input === 'string' || (typeof URL !== 'undefined' && input instanceof URL)) return urlSource(input, sliceBytes, signal);
  throw new SourceError('type', 'openSource: expected a File, Blob, file handle, URL, ArrayBuffer or typed array');
}
