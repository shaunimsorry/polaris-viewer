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

// The GLB container (glTF 2.0 binary): a 12-byte header, then chunks.
//
//   header  uint32 magic 0x46546C67 ('glTF'), uint32 version (2), uint32 total length
//   chunk   uint32 data length (multiple of 4), uint32 type, then the data
//           first chunk: JSON (type 0x4E4F534A); an optional BIN chunk (0x004E4942) follows
//
// `readGlb` reads the header, walks the chunk table with small reads, reads and
// decodes the JSON chunk, and records where the BIN chunk is as a byte range
// (offset, length) in the source. The BIN bytes are not read: the loader reads or
// streams them in slices, and they are never copied here.
//
// This module takes a plain byte source only (no browser services); the adapter is
// src/platform/source.js.
//
// Every refusal is a GlbError with a `code` and a message that says what is wrong.

import { isBroken } from './testhooks.js';

export const GLB_MAGIC = 0x46546c67; // 'glTF', read as a little-endian uint32
export const CHUNK_JSON = 0x4e4f534a; // 'JSON'
export const CHUNK_BIN = 0x004e4942; // 'BIN\0'

/** V8 cannot hold a string longer than this many characters; a JSON chunk this long cannot be decoded. */
export const MAX_JSON_BYTES = 536870888;

const MAX_CHUNKS = 4096;

export class GlbError extends Error {
  /**
   * @param {string} code  magic | version | truncated | length | trailing | bounds | unaligned |
   *                       no-json | json-too-large | json-decode | json-parse | chunks
   * @param {string} message
   */
  constructor(code, message) {
    super(message);
    this.name = 'GlbError';
    this.code = code;
  }
}

function chunkName(type) {
  const text = String.fromCharCode(type & 255, (type >>> 8) & 255, (type >>> 16) & 255, type >>> 24).replace(/[^\x20-\x7e]/g, '?');
  return `0x${type.toString(16).padStart(8, '0')} "${text}"`;
}

/**
 * The plain byte source this module reads: `{ size, read(offset, length) -> Promise<Uint8Array> }`.
 * A browser adapter (src/platform/source.js) makes one from a file, handle or URL. A
 * bare ArrayBuffer or typed array is also accepted and wrapped here (no copy).
 */
function asSource(input) {
  if (input && typeof input.read === 'function' && typeof input.size === 'number') return input;
  if (input instanceof ArrayBuffer || ArrayBuffer.isView(input)) {
    const bytes = ArrayBuffer.isView(input) ? new Uint8Array(input.buffer, input.byteOffset, input.byteLength) : new Uint8Array(input);
    return { kind: 'array', name: '', size: bytes.byteLength, lastModified: null, read: async (offset, length) => bytes.subarray(offset, offset + length) };
  }
  throw new TypeError('readGlb: expected a byte source ({ size, read }), an ArrayBuffer or a typed array');
}

const dv = (bytes) => new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);

/**
 * Read a GLB from a byte source (see `asSource`).
 * @param {{ size: number, read: Function } | ArrayBuffer | ArrayBufferView} input
 * @param {{ onBin?: (range: { offset: number, length: number }, source: object) => void }} [opts] `onBin` is called as soon as
 *   the chunk table says where the BIN chunk is, before the JSON is read
 * @returns {Promise<{
 *   source: object, version: number, length: number,
 *   chunks: { type: number, offset: number, length: number }[],
 *   json: object, jsonRange: { offset: number, length: number },
 *   bin: { offset: number, length: number } | null, warnings: string[],
 *   phases: { readMs: number, decodeMs: number, parseMs: number } }>}
 *   Chunk offsets point at the chunk data, not at its 8-byte header.
 */
export async function readGlb(input, opts = {}) {
  const t0 = performance.now();
  const source = asSource(input);
  const size = source.size;

  // ---- header
  if (size < 12 && !isBroken('glb-skip-short-header-check')) {
    throw new GlbError('truncated', `not a GLB: the file is ${size} bytes, a GLB header needs 12`);
  }
  const head = dv(await source.read(0, 12));
  const magic = head.getUint32(0, true);
  if (magic !== GLB_MAGIC && !isBroken('glb-skip-magic-check')) {
    throw new GlbError('magic', `not a GLB: the first four bytes are 0x${magic.toString(16).padStart(8, '0')}, expected 0x${GLB_MAGIC.toString(16)} ("glTF")`);
  }
  const version = head.getUint32(4, true);
  if (version !== 2 && !isBroken('glb-skip-version-check')) {
    throw new GlbError('version', `unsupported GLB version ${version}: only version 2 can be read`);
  }
  const length = head.getUint32(8, true);
  if (length > size && !isBroken('glb-skip-truncation-check')) {
    throw new GlbError('truncated', `the file is truncated or still being written: the header says ${length} bytes, the file has ${size}`);
  }
  if (length < size && !isBroken('glb-skip-trailing-check')) {
    throw new GlbError('trailing', `length mismatch: the header says ${length} bytes, the file has ${size} (${size - length} extra bytes at the end)`);
  }
  if (length % 4 !== 0 && !isBroken('glb-skip-alignment-check')) {
    throw new GlbError('unaligned', `GLB length ${length} is not a multiple of 4`);
  }

  // ---- chunk table (small reads; no chunk data yet)
  const chunks = [];
  let at = 12;
  while (at < length) {
    if (chunks.length >= MAX_CHUNKS && !isBroken('glb-skip-chunk-limit')) throw new GlbError('chunks', `more than ${MAX_CHUNKS} chunks`);
    let ch;
    if (at + 8 > length) {
      if (!isBroken('glb-skip-header-bounds-check')) {
        throw new GlbError('bounds', `chunk ${chunks.length} at byte ${at}: its 8-byte header runs past the end of the file (${length} bytes)`);
      }
      ch = dv(new Uint8Array(8)); // only reached with the planted break
    } else {
      ch = dv(await source.read(at, 8));
    }
    const len = ch.getUint32(0, true);
    const type = ch.getUint32(4, true);
    if (len % 4 !== 0 && !isBroken('glb-skip-chunk-alignment-check')) {
      throw new GlbError('unaligned', `chunk ${chunks.length} (${chunkName(type)}) at byte ${at}: length ${len} is not a multiple of 4`);
    }
    if (at + 8 + len > length && !isBroken('glb-skip-bounds-check')) {
      throw new GlbError('bounds', `chunk ${chunks.length} (${chunkName(type)}) at byte ${at}: ${len} bytes of data run past the end of the file (${length} bytes)`);
    }
    chunks.push({ type, offset: at + 8, length: len });
    at += 8 + len;
  }

  // ---- JSON chunk (must be first) and BIN chunk (optional, second)
  if ((!chunks[0] || chunks[0].type !== CHUNK_JSON) && !isBroken('glb-skip-json-check')) {
    throw new GlbError('no-json', chunks[0]
      ? `missing JSON chunk: the first chunk is ${chunkName(chunks[0].type)}, a GLB must start with a JSON chunk`
      : 'missing JSON chunk: the file has no chunks');
  }
  const first = chunks[0] || { type: CHUNK_JSON, offset: 12, length: 0 }; // the stand-in is only reached with the planted break
  if (first.length > MAX_JSON_BYTES && !isBroken('glb-skip-json-size-check')) {
    throw new GlbError('json-too-large', `JSON chunk is ${first.length} bytes; more than ${MAX_JSON_BYTES} cannot be decoded`);
  }
  let bin = null;
  const warnings = [];
  for (let i = 1; i < chunks.length; i++) {
    const c = chunks[i];
    if (c.type === CHUNK_BIN) { // the first BIN chunk; other types are skipped
      bin = { offset: c.offset, length: c.length };
      if (i !== 1 && !isBroken('glb-skip-bin-position-warning')) {
        warnings.push(`the BIN chunk is chunk ${i}, not chunk 1 (${i - 1} unknown chunk(s) come before it); it is used anyway`);
      }
      break;
    }
    if (isBroken('glb-unknown-chunk-fatal')) throw new GlbError('chunks', `unknown chunk ${chunkName(c.type)}`);
  }
  if (isBroken('glb-reads-bin') && bin) await source.read(bin.offset, bin.length); // planted break: copy the BIN
  if (opts.onBin && bin) opts.onBin(bin, source); // the caller may start reading the BIN now, while the JSON is read and parsed

  // ---- JSON: bytes -> string -> object
  const jsonBytes = await source.read(first.offset, first.length);
  const t2 = performance.now();
  // `fatal` costs nothing measurable here (checked on a 7.5 MB chunk); latin1 would be
  // faster but is wrong for any non-ASCII name.
  let text;
  try {
    text = new TextDecoder(isBroken('glb-latin1-decode') ? 'latin1' : 'utf-8', { fatal: !isBroken('glb-lenient-utf8') }).decode(jsonBytes);
  } catch {
    throw new GlbError('json-decode', 'the JSON chunk is not valid UTF-8');
  }
  const t3 = performance.now();
  let json;
  try {
    json = JSON.parse(text);
  } catch (e) {
    if (isBroken('glb-json-error-swallowed')) json = {};
    else throw new GlbError('json-parse', `the JSON chunk does not parse: ${e.message}`);
  }
  if ((json === null || typeof json !== 'object' || Array.isArray(json)) && !isBroken('glb-json-error-swallowed')) {
    throw new GlbError('json-parse', 'the JSON chunk is not an object');
  }
  const t4 = performance.now();

  return {
    source,
    version,
    length,
    chunks,
    json,
    jsonRange: { offset: first.offset, length: first.length },
    bin,
    warnings,
    phases: { readMs: t2 - t0, decodeMs: t3 - t2, parseMs: t4 - t3 },
  };
}
