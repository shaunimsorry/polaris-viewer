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

// The BIN chunk read in parts into one buffer while the rest of the load goes on. The reader
// (`loadGlb` with `streamBin`) hands this out instead of the bytes; the scene waits for exactly
// the part it is about to upload (`ready(end)`) and, when it must look at the data on the CPU
// (a conversion, bounds that are missing), for all of it (`done`). Reading, parsing, building
// the tables and uploading then overlap instead of following one another.
//
//   const bin = readBinStreamed(source, { offset, length });
//   bin.length    total bytes
//   bin.bytes     the buffer, filled from the front; only `ready(n)` says that bytes [0, n) are valid
//   bin.ready(n)  resolves when the first n bytes are in; rejects when a read failed
//   bin.done      resolves when all of it is in
//   bin.ms        how long the reading took (set when it is done)
//
// A plain Uint8Array is what every other caller passes; `binBytes` and `binReady` below let code
// that takes either treat them alike.

import { isBroken } from './testhooks.js';

/** Bytes read per request. Measured on a 99 MB file: parts of 2 and 4 MiB are slower (each request costs), 16 and 32 MiB are alike. */
export const BIN_PART_BYTES = 32 * 1024 * 1024;

/** @param {{ size: number, read: (offset: number, length: number) => Promise<Uint8Array> }} source @param {{ offset: number, length: number }} range */
export function readBinStreamed(source, range, { partBytes = BIN_PART_BYTES } = {}) {
  const bytes = new Uint8Array(range.length);
  let filled = 0;
  let failure = null;
  const waiting = []; // { n, resolve, reject }
  const settle = () => {
    for (let i = waiting.length - 1; i >= 0; i--) {
      const w = waiting[i];
      if (failure) { waiting.splice(i, 1); w.reject(failure); } else if (filled >= w.n) { waiting.splice(i, 1); w.resolve(); }
    }
  };
  const t0 = performance.now();
  const bin = {
    length: range.length,
    bytes,
    ms: 0,
    ready(n) {
      if (isBroken('binstream-ready-ignored')) return Promise.resolve(); // planted break: the part is taken to be there
      if (failure) return Promise.reject(failure);
      if (filled >= n) return Promise.resolve();
      return new Promise((resolve, reject) => waiting.push({ n, resolve, reject }));
    },
    done: null,
  };
  bin.done = (async () => {
    // two requests in flight: the next part is being read while this one is copied in
    let next = 0;
    const request = () => {
      if (next >= range.length) return null;
      const at = next;
      const n = Math.min(partBytes, range.length - at);
      next += n;
      const promise = source.read(range.offset + at, n);
      promise.catch(() => {}); // a failure is seen by whoever awaits this part; the part after it may fail unseen
      return { at, n, promise };
    };
    let a = request();
    let b = request();
    while (a) {
      let piece;
      try {
        piece = await a.promise;
      } catch (e) {
        if (!isBroken('binstream-error-swallowed')) throw e;
        piece = new Uint8Array(a.n); // planted break: a failed read counts as a part of zeros
      }
      if (piece.byteLength !== a.n) throw new Error(`a read of ${a.n} bytes gave ${piece.byteLength}`);
      bytes.set(piece, a.at);
      filled = a.at + a.n;
      settle();
      a = b;
      b = request();
    }
    bin.ms = performance.now() - t0;
  })();
  bin.done.catch((e) => { failure = e; settle(); }); // whoever waits sees it; nobody waiting is not an unhandled rejection
  return bin;
}

/** The bytes of a BIN given either as a Uint8Array (or null) or as a stream from `readBinStreamed`. */
export const binBytes = (bin) => (bin && typeof bin.ready === 'function' ? bin.bytes : bin);

/** Resolves when the first `n` bytes of `bin` (an array, or a stream) can be read. */
export const binReady = (bin, n) => (bin && typeof bin.ready === 'function' ? bin.ready(n) : Promise.resolve());

/** Resolves when all of `bin` can be read. */
export const binDone = (bin) => (bin && typeof bin.ready === 'function' ? bin.done : Promise.resolve());
