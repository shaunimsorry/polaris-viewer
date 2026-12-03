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

// Tests for the reader: src/platform/source.js and src/core/glb.js, gltf.js.
//
// Every file read here is made by tests/lib/glbwriter.js. One test per rule; each
// has its own planted break, which is checked inside the module under test.

import { openSource, SourceError } from '../src/platform/source.js';
import { readGlb, GlbError } from '../src/core/glb.js';
import {
  accessorView, buildModel, computeMissingBounds, GltfError, loadGlb, nodeLocalMatrix, readAccessor, readAccessorFloat, sceneRoots,
} from '../src/core/gltf.js';
import { sample } from '../src/core/hostprobe.js';
import { assembleGlb, GlbWriter, layout, MODES, patchU32, truncate } from './lib/glbwriter.js';

// ---------------------------------------------------------------- helpers

const f32 = (...a) => new Float32Array(a);

/** Expect `fn` to throw an `Error` of class `Cls` with `code`, and a message matching `re`. */
async function refuses(ctx, fn, Cls, code, re) {
  const e = await ctx.throws(fn, `expected ${Cls.name} "${code}" but nothing was thrown`);
  ctx.assert(e instanceof Cls, `expected ${Cls.name}, got ${e && e.name}: ${e && e.message}`);
  ctx.eq(e.code, code, `error code (message: ${e.message})`);
  if (re) ctx.assert(re.test(e.message), `message "${e.message}" should match ${re}`);
  return e;
}

const refusesGlb = (ctx, bytes, code, re) => refuses(ctx, () => readGlb(bytes), GlbError, code, re);
const refusesGltf = (ctx, w, code, re) => refuses(ctx, () => loadGlb(w.build()), GltfError, code, re);

function sameValues(ctx, actual, expected, msg) {
  const a = Array.from(actual);
  const e = Array.from(expected);
  ctx.eq(a.length, e.length, `${msg}: length`);
  for (let i = 0; i < e.length; i++) {
    if (!Object.is(a[i], e[i])) ctx.assert(false, `${msg}: element ${i} is ${a[i]}, expected ${e[i]}`);
  }
}

/** A writer holding one triangle with positions, u16 indices, a material and a node in a scene. */
function triangle(w = new GlbWriter()) {
  const pos = w.accessor(f32(0, 0, 0, 1, 0, 0, 0, 1, 0), 'VEC3', { min: [0, 0, 0], max: [1, 1, 0] });
  const idx = w.accessor(new Uint16Array([0, 1, 2]), 'SCALAR', { target: 34963 });
  const mat = w.material({ pbrMetallicRoughness: { baseColorFactor: [1, 0, 0, 1] } });
  const mesh = w.mesh([{ attributes: { POSITION: pos }, indices: idx, material: mat }]);
  const node = w.node({ mesh, name: 'tri' });
  w.scene([node]);
  return { w, pos, idx, mat, mesh, node };
}

/** Run `fn`; if it throws, fail on this test's own assertion (not with the thrown error): the thing must be accepted. */
async function accepts(ctx, fn, what) {
  try {
    return await fn();
  } catch (e) {
    ctx.assert(false, `${what} must be accepted, but it was refused: ${e && e.message}`);
    return null;
  }
}

/** The writer's file, read through the whole chain (container, model, BIN bytes). */
const load = (w, opts) => loadGlb(w.build(), { readBin: true, ...opts });
const loadOk = (ctx, w, opts) => accepts(ctx, () => load(w, opts), 'this file');

/** Lay `dense` elements out as the file stores them (matrix columns padded to 4 bytes). */
function pack(Ctor, type, dense, count) {
  const shape = { SCALAR: [1, 1], VEC2: [1, 2], VEC3: [1, 3], VEC4: [1, 4], MAT2: [2, 2], MAT3: [3, 3], MAT4: [4, 4] }[type];
  const [cols, rows] = shape;
  const colElems = cols === 1 ? rows : (Math.ceil((rows * Ctor.BYTES_PER_ELEMENT) / 4) * 4) / Ctor.BYTES_PER_ELEMENT;
  const per = cols * colElems;
  const out = new Ctor(count * per);
  for (let e = 0; e < count; e++) {
    for (let c = 0; c < cols; c++) {
      for (let r = 0; r < rows; r++) out[e * per + c * colElems + r] = dense[e * cols * rows + c * rows + r];
    }
  }
  return out;
}

// ---------------------------------------------------------- no browser code in core

/** Names that code under src/core/ must not use: browser services, DOM types, ways to reach them. */
const FORBIDDEN = new RegExp(
  '\\b(document|window|navigator|File|Blob|fetch|Response|Request|localStorage|sessionStorage|indexedDB|'
  + 'OffscreenCanvas|createImageBitmap|Worker|SharedWorker|location|globalThis|self|eval|XMLHttpRequest|'
  + 'WebSocket|FileReader|FileSystem\\w*|HTML\\w*|DOM\\w*)\\b', 'g');

/**
 * The code of a JavaScript module with comments, string literals and the text parts of
 * template literals blanked out (code inside `${...}` is kept). Regular-expression literals
 * are not understood, so a quote inside one would confuse it; none of the scanned files has one.
 */
function codeOnly(text) {
  let i = 0;
  let out = '';
  function template() {
    while (i < text.length && text[i] !== '`') {
      if (text[i] === '\\') i += 2;
      else if (text[i] === '$' && text[i + 1] === '{') { i += 2; code(true); }
      else i++;
    }
    i++;
  }
  function code(stopAtBrace) {
    let depth = 0;
    while (i < text.length) {
      const c = text[i];
      const d = text[i + 1];
      if (c === '/' && d === '/') {
        while (i < text.length && text[i] !== '\n') i++;
      } else if (c === '/' && d === '*') {
        const end = text.indexOf('*/', i + 2);
        i = end < 0 ? text.length : end + 2;
        out += ' ';
      } else if (c === '"' || c === "'") {
        i++;
        while (i < text.length && text[i] !== c) { if (text[i] === '\\') i++; i++; }
        i++;
        out += ' ';
      } else if (c === '`') {
        i++;
        template();
        out += ' ';
      } else if (c === '{') {
        depth++; out += c; i++;
      } else if (c === '}') {
        if (stopAtBrace && depth === 0) { i++; return; }
        depth--; out += c; i++;
      } else {
        out += c; i++;
      }
    }
  }
  code(false);
  return out;
}

/** Forbidden names used as code in `text`. */
function forbiddenNames(text) {
  return [...codeOnly(text).matchAll(FORBIDDEN)].map((m) => m[0]);
}

/** The files this reader added under src/core/ (the list is kept by hand). */
const CORE_FILES = ['glb.js', 'gltf.js', 'hostprobe.js'];

/** Run `fn(calls)` with `fetch` replaced by `handler(call)`, which returns a Response. `calls` records every request. */
async function withFakeFetch(handler, fn) {
  const original = globalThis.fetch;
  const calls = [];
  globalThis.fetch = async (url, init = {}) => {
    const call = { url: String(url), method: init.method || 'GET', headers: init.headers || {} };
    calls.push(call);
    return handler(call);
  };
  try {
    return await fn(calls);
  } finally {
    globalThis.fetch = original;
  }
}

// ----------------------------------------------------------------- source

const PATTERN = (n) => Uint8Array.from({ length: n }, (_, i) => (i * 7 + 3) & 255);

export const tests = [
  {
    name: 'core: the reader modules in src/core/ use no browser services',
    break: 'core-touches-browser',
    rule: async (ctx) => {
      // The scanner sees code, but not comments or strings.
      ctx.eq(forbiddenNames('// fetch(x)\n/* Blob */ const a = "window" + `text ${1}`;').length, 0, 'comments and strings are ignored');
      sameValues(ctx, forbiddenNames('const r = fetch(u);'), ['fetch'], 'plain code');
      sameValues(ctx, forbiddenNames('const t = `a ${document.title} b`;'), ['document'], 'code inside a template');
      sameValues(ctx, forbiddenNames('x = new FileSystemHandle(); y = HTMLElement; z = globalThis;'), ['FileSystemHandle', 'HTMLElement', 'globalThis'], 'families');
      // The real files.
      for (const name of CORE_FILES) {
        const text = await (await fetch(new URL(`../src/core/${name}`, import.meta.url))).text();
        ctx.assert(text.length > 100, `${name} was not found`);
        sameValues(ctx, forbiddenNames(text), [], `browser names used as code in src/core/${name}`);
      }
      // The sample module is clean; the planted break makes it call a browser service.
      sameValues(ctx, forbiddenNames(sample()), [], 'the sample module');
    },
  },
  {
    name: 'source: sliced reads return exactly the bytes asked for',
    break: 'source-slices-misplaced',
    rule: async (ctx) => {
      const data = PATTERN(1000);
      const src = await openSource(new Blob([data]), { sliceBytes: 300 });
      sameValues(ctx, await src.read(0, 1000), data, 'whole range');
      sameValues(ctx, await src.read(250, 500), data.subarray(250, 750), 'inner range');
      const lengths = [];
      for await (const part of src.slices(0, 1000)) lengths.push(part.bytes.length);
      sameValues(ctx, lengths, [300, 300, 300, 100], 'slice sizes');
    },
  },
  {
    name: 'source: a Blob is never read in one piece',
    break: 'source-whole-read',
    rule: async (ctx) => {
      const sizes = [];
      const original = Blob.prototype.slice;
      Blob.prototype.slice = function slice(a, b, c) { sizes.push(b - a); return original.call(this, a, b, c); };
      try {
        const src = await openSource(new Blob([PATTERN(1000)]), { sliceBytes: 300 });
        await src.read(0, 1000);
      } finally {
        Blob.prototype.slice = original;
      }
      ctx.assert(sizes.length >= 4, `expected at least 4 slice calls, got ${sizes.length}`);
      ctx.assert(Math.max(...sizes) <= 300, `a slice of ${Math.max(...sizes)} bytes is over the 300-byte limit`);
    },
  },
  {
    name: 'source: a read beyond the end is refused',
    break: 'source-no-range-check',
    rule: async (ctx) => {
      const blob = await openSource(new Blob([PATTERN(100)]));
      await refuses(ctx, () => blob.read(90, 20), SourceError, 'range', /beyond the end/);
      const arr = await openSource(PATTERN(100));
      await refuses(ctx, () => arr.read(101, 0), SourceError, 'range', /beyond the end/);
    },
  },
  {
    name: 'source: an ArrayBuffer is read without copying',
    break: 'source-array-copies',
    rule: async (ctx) => {
      const buffer = PATTERN(64).buffer;
      const src = await openSource(buffer);
      const part = await src.read(8, 16);
      ctx.assert(part.buffer === buffer, 'the bytes returned must be a view into the original buffer');
      ctx.eq(part.byteOffset, 8, 'view offset');
      const inner = await openSource(new Uint8Array(buffer, 16, 32));
      ctx.eq(inner.size, 32, 'size of a typed-array source');
      const b = await inner.read(0, 4);
      ctx.eq(b.byteOffset, 16, 'a typed array source keeps its own offset');
    },
  },
  {
    name: 'source: File and file handle report name, size and lastModified',
    break: 'source-hides-last-modified',
    rule: async (ctx) => {
      const file = new File([PATTERN(50)], 'part.glb', { lastModified: 1234567890123 });
      const fromFile = await openSource(file);
      ctx.eq(fromFile.name, 'part.glb', 'name');
      ctx.eq(fromFile.size, 50, 'size');
      ctx.eq(fromFile.lastModified, 1234567890123, 'lastModified of a File');
      const handle = { kind: 'file', name: 'part.glb', getFile: async () => file };
      const fromHandle = await openSource(handle);
      ctx.eq(fromHandle.kind, 'handle', 'kind');
      ctx.eq(fromHandle.size, 50, 'handle size');
      ctx.eq(fromHandle.lastModified, 1234567890123, 'lastModified through a handle');
      const plain = await openSource(new Blob([PATTERN(5)]));
      ctx.eq(plain.lastModified, null, 'a Blob has no lastModified');
    },
  },
  {
    name: 'source: a URL is read by ranges, each into its own pre-sized buffer',
    break: 'source-url-ignores-range',
    rule: async (ctx) => {
      const url = new URL('./lib/glbwriter.js', import.meta.url).href;
      const whole = new Uint8Array(await (await fetch(url)).arrayBuffer());
      const src = await openSource(url, { sliceBytes: 1000 });
      ctx.eq(src.kind, 'url', 'kind');
      ctx.eq(src.size, whole.length, 'size from the server');
      const middle = await src.read(100, 3000);
      sameValues(ctx, middle, whole.subarray(100, 3100), 'range across three slices');
      for await (const part of src.slices(500, 2500)) {
        ctx.eq(part.bytes.buffer.byteLength, part.bytes.length, `slice at ${part.offset} must have a buffer of its own size, not the whole file`);
      }
    },
  },
  {
    name: 'source: a URL that cannot answer HEAD is streamed whole into one buffer',
    break: 'source-url-no-head-fallback',
    rule: async (ctx) => {
      const data = PATTERN(5000);
      const url = URL.createObjectURL(new Blob([data]));
      try {
        const src = await accepts(ctx, () => openSource(url, { sliceBytes: 1000 }), 'a URL that cannot answer HEAD');
        ctx.eq(src.size, 5000, 'size');
        sameValues(ctx, await src.read(1234, 2000), data.subarray(1234, 3234), 'range');
      } finally {
        URL.revokeObjectURL(url);
      }
    },
  },

  // -------------------------------------------------------------------- glb

  {
    name: 'glb: a file shorter than the 12-byte header is refused',
    break: 'glb-skip-short-header-check',
    rule: async (ctx) => {
      await refusesGlb(ctx, new Uint8Array(8), 'truncated', /needs 12/);
      await refusesGlb(ctx, new Uint8Array(0), 'truncated', /needs 12/);
    },
  },
  {
    name: 'glb: wrong magic is refused',
    break: 'glb-skip-magic-check',
    rule: async (ctx) => {
      const bytes = triangle().w.build();
      await refusesGlb(ctx, patchU32(bytes, 0, 0x12345678), 'magic', /not a GLB/);
    },
  },
  {
    name: 'glb: a version other than 2 is refused',
    break: 'glb-skip-version-check',
    rule: async (ctx) => {
      const w = triangle().w;
      await refusesGlb(ctx, w.build({ version: 1 }), 'version', /version 1/);
      await refusesGlb(ctx, w.build({ version: 3 }), 'version', /version 3/);
    },
  },
  {
    name: 'glb: a truncated or half-written file is refused',
    break: 'glb-skip-truncation-check',
    rule: async (ctx) => {
      const bytes = triangle().w.build();
      await refusesGlb(ctx, truncate(bytes, bytes.length - 5), 'truncated', /truncated or still being written/);
      await refusesGlb(ctx, truncate(bytes, 30), 'truncated', /truncated or still being written/);
    },
  },
  {
    name: 'glb: bytes after the declared length are refused',
    break: 'glb-skip-trailing-check',
    rule: async (ctx) => {
      const bytes = triangle().w.build({ trailing: new Uint8Array(8) });
      await refusesGlb(ctx, bytes, 'trailing', /length mismatch.*8 extra bytes/);
    },
  },
  {
    name: 'glb: a length that is not a multiple of 4 is refused',
    break: 'glb-skip-alignment-check',
    rule: async (ctx) => {
      const w = new GlbWriter();
      const bytes = assembleGlb(w.json, null, { unpaddedJson: true });
      ctx.assert(bytes.length % 4 !== 0, 'the test file must have an odd length');
      await refusesGlb(ctx, bytes, 'unaligned', /GLB length/);
    },
  },
  {
    name: 'glb: a chunk whose length is not a multiple of 4 is refused',
    break: 'glb-skip-chunk-alignment-check',
    rule: async (ctx) => {
      const w = triangle().w;
      const bytes = w.build({ chunks: [{ type: 0x58585858, data: new Uint8Array(3), length: 3 }] });
      await refusesGlb(ctx, bytes, 'unaligned', /chunk 1.*length 3 is not a multiple of 4/);
    },
  },
  {
    name: 'glb: a chunk that runs past the end of the file is refused',
    break: 'glb-skip-bounds-check',
    rule: async (ctx) => {
      const bytes = triangle().w.build();
      const { binHeader } = layout(bytes);
      await refusesGlb(ctx, patchU32(bytes, binHeader, 4096), 'bounds', /chunk 1.*run past the end/);
      const first = patchU32(bytes, 12, bytes.length);
      await refusesGlb(ctx, first, 'bounds', /chunk 0.*run past the end/);
    },
  },
  {
    name: 'glb: a file without a JSON chunk is refused',
    break: 'glb-skip-json-check',
    rule: async (ctx) => {
      const w = triangle().w;
      w.build();
      const bin = w.binBytes();
      await refusesGlb(ctx, assembleGlb(w.json, bin, { omitJson: true }), 'no-json', /missing JSON chunk.*first chunk is/);
      await refusesGlb(ctx, assembleGlb(w.json, null, { omitJson: true }), 'no-json', /missing JSON chunk/);
    },
  },
  {
    name: 'glb: the BIN chunk is located as a byte range and not read',
    break: 'glb-reads-bin',
    rule: async (ctx) => {
      const w = new GlbWriter();
      w.accessor(new Uint8Array(8192).fill(7), 'SCALAR');
      const bytes = w.build();
      const where = layout(bytes);
      let total = 0;
      const counting = {
        kind: 'test', name: 'counting', size: bytes.length, lastModified: null,
        async read(offset, length) { total += length; return bytes.subarray(offset, offset + length); },
      };
      const glb = await readGlb(counting);
      ctx.eq(glb.bin.offset, where.binData, 'BIN offset');
      ctx.eq(glb.bin.length, where.binLength, 'BIN length');
      ctx.eq(glb.bin.offset % 4, 0, 'BIN data is 4-byte aligned');
      ctx.assert(total <= 12 + 8 + 8 + where.jsonLength, `${total} bytes were read; the BIN chunk (${where.binLength} bytes) must not be among them`);
      ctx.eq(glb.chunks.length, 2, 'chunk count');
    },
  },
  {
    name: 'glb: the JSON chunk is decoded as UTF-8 and parsed to an object',
    break: 'glb-latin1-decode',
    rule: async (ctx) => {
      const w = new GlbWriter();
      const name = 'Grüße ☃ \u{1F642}';
      w.node({ name, extras: { text: name } });
      w.scene([0]);
      const glb = await readGlb(w.build());
      ctx.eq(glb.json.nodes[0].name, name, 'node name');
      ctx.eq(glb.json.nodes[0].extras.text, name, 'extras text');
      ctx.eq(glb.version, 2, 'version');
      ctx.assert(glb.phases.readMs >= 0 && glb.phases.decodeMs >= 0 && glb.phases.parseMs >= 0, 'phase times');
    },
  },
  {
    name: 'glb: JSON that is not valid UTF-8 is refused',
    break: 'glb-lenient-utf8',
    rule: async (ctx) => {
      const bytes = triangle().w.build();
      const { jsonData, jsonLength } = layout(bytes);
      const text = new TextDecoder().decode(bytes.subarray(jsonData, jsonData + jsonLength));
      const at = jsonData + text.indexOf('polaris');
      const broken = bytes.slice();
      broken[at] = 0xff;
      await refusesGlb(ctx, broken, 'json-decode', /not valid UTF-8/);
    },
  },
  {
    name: 'glb: JSON that does not parse, or is not an object, is refused',
    break: 'glb-json-error-swallowed',
    rule: async (ctx) => {
      await refusesGlb(ctx, assembleGlb('{"asset": {"version": ', null), 'json-parse', /does not parse/);
      await refusesGlb(ctx, assembleGlb('[1, 2]', null), 'json-parse', /not an object/);
    },
  },
  {
    name: 'glb: a chunk of an unknown type is skipped and the BIN chunk after it is found',
    break: 'glb-unknown-chunk-fatal',
    rule: async (ctx) => {
      const w = triangle().w;
      const bytes = w.build({ chunks: [{ type: 0x58585858, data: new Uint8Array(8) }] });
      const glb = await accepts(ctx, () => readGlb(bytes), 'an unknown chunk');
      ctx.eq(glb.chunks.length, 3, 'chunk count');
      ctx.assert(glb.bin !== null, 'BIN chunk found');
      const head = await glb.source.read(glb.bin.offset, 4);
      sameValues(ctx, head, w.binBytes().subarray(0, 4), 'first BIN bytes');
    },
  },

  // ------------------------------------------------------------ gltf: file level

  {
    name: 'gltf: a file that requires an extension is refused, naming it',
    break: 'gltf-ignores-required-extensions',
    rule: async (ctx) => {
      const { w } = triangle();
      w.extensionsUsed('KHR_materials_unlit').extensionsRequired('KHR_draco_mesh_compression', 'EXT_meshopt_compression');
      await refusesGltf(ctx, w, 'extensions-required', /KHR_draco_mesh_compression, EXT_meshopt_compression.*cannot be opened/);
      const ok = triangle().w.extensionsUsed('KHR_materials_unlit');
      const { model } = await load(ok);
      sameValues(ctx, model.extensionsUsed, ['KHR_materials_unlit'], 'extensionsUsed');
      ctx.eq(model.extensionsRequired.length, 0, 'extensionsRequired');
    },
  },
  {
    name: 'gltf: an asset version other than 2.x is refused',
    break: 'gltf-skip-asset-version-check',
    rule: async (ctx) => {
      const a = triangle().w;
      a.json.asset.version = '1.0';
      await refusesGltf(ctx, a, 'asset-version', /version "1\.0"/);
      const b = triangle().w;
      b.json.asset.minVersion = '2.1';
      await refusesGltf(ctx, b, 'asset-version', /minVersion 2\.1/);
      const c = triangle().w;
      delete c.json.asset;
      await refusesGltf(ctx, c, 'asset', /asset: missing/);
    },
  },
  {
    name: 'gltf: buffer 0 larger than the BIN chunk is refused',
    break: 'gltf-skip-bin-length-check',
    rule: async (ctx) => {
      const w = triangle().w;
      w.build();
      w.json.buffers[0].byteLength += 1000;
      await refusesGltf(ctx, w, 'buffer-bin', /buffer 0: byteLength .* more than the BIN chunk/);
    },
  },
  {
    name: 'gltf: a bufferView beyond its buffer is refused',
    break: 'gltf-skip-bufferview-bounds-check',
    rule: async (ctx) => {
      const w = triangle().w;
      w.json.bufferViews[1].byteLength += 100;
      await refusesGltf(ctx, w, 'bufferview-bounds', /bufferView 1: byteOffset \+ byteLength .* beyond buffer 0/);
    },
  },

  // ------------------------------------------------------------ gltf: accessors

  {
    name: 'gltf: an accessor beyond its bufferView is refused, naming both indices',
    break: 'gltf-skip-accessor-bounds-check',
    rule: async (ctx) => {
      const w = new GlbWriter();
      w.accessor(f32(1, 2, 3), 'SCALAR');
      w.accessor(f32(1, 2, 3), 'SCALAR');
      w.accessor(f32(1, 2, 3, 4, 5, 6), 'VEC3');
      w.json.accessors[2].count = 3;
      await refusesGltf(ctx, w, 'accessor-bounds', /^accessor 2: byteOffset \+ size .* beyond bufferView 2/);
      const w2 = new GlbWriter();
      w2.accessor(f32(1, 2, 3, 4), 'SCALAR', { byteOffset: 8 });
      await refusesGltf(ctx, w2, 'accessor-bounds', /^accessor 0: byteOffset \+ size .* beyond bufferView 0/);
    },
  },
  {
    name: 'gltf: an accessor element larger than the bufferView byteStride is refused',
    break: 'gltf-skip-element-stride-check',
    rule: async (ctx) => {
      const w = new GlbWriter();
      const view = w.bufferView(new Float32Array(9), { byteStride: 8 });
      w.accessor(new Float32Array(9), 'VEC3', { bufferView: view, count: 3 });
      await refusesGltf(ctx, w, 'accessor-stride', /accessor 0: element size 12 is more than byteStride 8 of bufferView 0/);
    },
  },
  {
    name: 'gltf: normalized float or unsigned int data is refused',
    break: 'gltf-skip-normalized-check',
    rule: async (ctx) => {
      const w = new GlbWriter();
      w.accessor(f32(1, 2, 3), 'SCALAR', { normalized: true });
      await refusesGltf(ctx, w, 'accessor-normalized', /accessor 0: normalized cannot be used with FLOAT/);
      const w2 = new GlbWriter();
      w2.accessor(new Uint32Array([1, 2, 3]), 'SCALAR', { normalized: true });
      await refusesGltf(ctx, w2, 'accessor-normalized', /UNSIGNED_INT/);
    },
  },
  {
    name: 'gltf: every component type and accessor type reads back, matrix columns padded to 4 bytes',
    break: 'gltf-matrix-padding-ignored',
    rule: async (ctx) => {
      const w = new GlbWriter();
      const cases = [];
      const types = { SCALAR: 1, VEC2: 2, VEC3: 3, VEC4: 4, MAT2: 4, MAT3: 9, MAT4: 16 };
      for (const Ctor of [Int8Array, Uint8Array, Int16Array, Uint16Array, Uint32Array, Float32Array]) {
        const signed = Ctor === Int8Array || Ctor === Int16Array || Ctor === Float32Array;
        for (const [type, n] of Object.entries(types)) {
          const dense = Ctor.from({ length: 3 * n }, (_, i) => ((i * 31 + 5) % 100) - (signed ? 40 : 0) + (Ctor === Float32Array ? 0.5 : 0));
          cases.push({ Ctor, type, dense, accessor: w.accessor(pack(Ctor, type, dense, 3), type) });
        }
      }
      const { model, bin } = await load(w);
      for (const c of cases) {
        const a = model.accessors[c.accessor];
        const label = `${c.Ctor.name} ${c.type}`;
        ctx.eq(a.count, 3, `${label} count`);
        ctx.eq(a.numComponents, types[c.type], `${label} numComponents`);
        const padded = c.type === 'MAT3' ? 12 : c.type === 'MAT2' ? 8 : c.type === 'MAT4' ? 16 : types[c.type] * c.Ctor.BYTES_PER_ELEMENT;
        const expected = c.type.startsWith('MAT') && c.Ctor.BYTES_PER_ELEMENT < 4
          ? ({ MAT2: 2 * 4, MAT3: 3 * (c.Ctor.BYTES_PER_ELEMENT === 1 ? 4 : 8), MAT4: 4 * (c.Ctor.BYTES_PER_ELEMENT === 1 ? 4 : 8) })[c.type]
          : (c.type.startsWith('MAT') ? types[c.type] * c.Ctor.BYTES_PER_ELEMENT : padded);
        ctx.eq(a.elementSize, expected, `${label} element bytes`);
        const got = readAccessor(model, c.accessor, bin);
        ctx.assert(got instanceof c.Ctor, `${label}: result class`);
        sameValues(ctx, got, c.dense, label);
      }
    },
  },
  {
    name: 'gltf: interleaved attributes read in place with their stride',
    break: 'gltf-view-copies',
    rule: async (ctx) => {
      const w = new GlbWriter();
      const P = f32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11);
      const N = f32(0, 0, 1, 0, 1, 0, 1, 0, 0, 0, 0, -1);
      const T = new Uint16Array([0, 1, 100, 200, 300, 400, 65535, 65535]);
      const il = w.interleaved([
        { name: 'POSITION', data: P, type: 'VEC3' },
        { name: 'NORMAL', data: N, type: 'VEC3' },
        { name: 'TEXCOORD_0', data: T, type: 'VEC2', normalized: true },
      ]);
      const idx = w.accessor(new Uint16Array([0, 1, 2, 2, 1, 3]), 'SCALAR');
      w.mesh([{ attributes: il.attributes, indices: idx }]);
      ctx.eq(il.stride, 28, 'stride the writer used');
      const { model, bin } = await load(w);
      ctx.eq(model.bufferViews[il.bufferView].byteStride, 28, 'model byteStride');
      const pos = accessorView(model, il.attributes.POSITION, bin);
      ctx.assert(pos.array.buffer === bin.buffer, 'POSITION must be a view over the BIN bytes, not a copy');
      ctx.eq(pos.array.byteOffset, bin.byteOffset + model.accessors[il.attributes.POSITION].bufferOffset, 'view offset');
      ctx.eq(pos.stride, 7, 'POSITION stride in floats');
      sameValues(ctx, pos.array.subarray(7, 10), [3, 4, 5], 'second vertex position');
      const nor = accessorView(model, il.attributes.NORMAL, bin);
      sameValues(ctx, nor.array.subarray(14, 17), [1, 0, 0], 'third vertex normal');
      const tex = accessorView(model, il.attributes.TEXCOORD_0, bin);
      ctx.eq(tex.stride, 14, 'TEXCOORD_0 stride in u16');
      sameValues(ctx, readAccessor(model, il.attributes.POSITION, bin), P, 'POSITION dense');
      sameValues(ctx, readAccessor(model, il.attributes.TEXCOORD_0, bin), T, 'TEXCOORD_0 dense');
      const f = readAccessorFloat(model, il.attributes.TEXCOORD_0, bin);
      ctx.near(f[7], 1, 0, 'normalized 65535');
      ctx.near(f[3], 200 / 65535, 1e-7, 'normalized 200');
    },
  },
  {
    name: 'gltf: data that is not aligned to its component size is not viewed, only copied',
    break: 'gltf-view-ignores-alignment',
    rule: async (ctx) => {
      const w = new GlbWriter();
      w.accessor(f32(1.5, 2.5, 3.5), 'SCALAR', { align: 1, skip: 1 });
      const { model, bin } = await load(w);
      ctx.eq(model.accessors[0].aligned, false, 'aligned flag');
      ctx.eq(accessorView(model, 0, bin), null, 'no view for unaligned data');
      sameValues(ctx, readAccessor(model, 0, bin), [1.5, 2.5, 3.5], 'copied values');
      ctx.assert(model.warnings.some((t) => /not aligned/.test(t)), 'a warning names the problem');
    },
  },
  {
    name: 'gltf: normalized integers are scaled as the specification says',
    break: 'gltf-normalize-signed-bug',
    rule: async (ctx) => {
      const w = new GlbWriter();
      const i8 = w.accessor(new Int8Array([-128, -127, 0, 127]), 'SCALAR', { normalized: true });
      const u8 = w.accessor(new Uint8Array([0, 51, 255]), 'SCALAR', { normalized: true });
      const i16 = w.accessor(new Int16Array([-32768, -32767, 0, 32767]), 'SCALAR', { normalized: true });
      const u16 = w.accessor(new Uint16Array([0, 65535]), 'SCALAR', { normalized: true });
      const raw = w.accessor(new Int16Array([-5, 7]), 'SCALAR');
      const { model, bin } = await load(w);
      sameValues(ctx, readAccessorFloat(model, i8, bin), [-1, -1, 0, 1], 'i8');
      sameValues(ctx, readAccessorFloat(model, u8, bin), [0, Math.fround(51 / 255), 1], 'u8');
      sameValues(ctx, readAccessorFloat(model, i16, bin), [-1, -1, 0, 1], 'i16');
      sameValues(ctx, readAccessorFloat(model, u16, bin), [0, 1], 'u16');
      sameValues(ctx, readAccessorFloat(model, raw, bin), [-5, 7], 'not normalized');
    },
  },
  {
    name: 'gltf: sparse accessors replace elements of the base data',
    break: 'gltf-sparse-ignored',
    rule: async (ctx) => {
      const w = new GlbWriter();
      const a = w.sparseAccessor({
        base: new Float32Array(15), type: 'VEC3', indices: [1, 3], indexArray: Uint16Array,
        values: f32(1, 2, 3, 4, 5, 6),
      });
      const b = w.sparseAccessor({ ctor: Float32Array, type: 'SCALAR', count: 4, indices: [0, 2], indexArray: Uint8Array, values: f32(9, 8) });
      const c = w.sparseAccessor({
        base: new Int16Array([10, 11, 12, 13, 14, 15]), type: 'VEC2', indices: [2], indexArray: Uint32Array, values: new Int16Array([-1, -2]),
      });
      const { model, bin } = await load(w);
      sameValues(ctx, readAccessor(model, a, bin), [0, 0, 0, 1, 2, 3, 0, 0, 0, 4, 5, 6, 0, 0, 0], 'zero base, u16 indices');
      sameValues(ctx, readAccessor(model, b, bin), [9, 0, 8, 0], 'no bufferView, u8 indices');
      sameValues(ctx, readAccessor(model, c, bin), [10, 11, 12, 13, -1, -2], 'int16 base, u32 indices');
      ctx.eq(accessorView(model, a, bin), null, 'a sparse accessor has no plain view');
      ctx.eq(model.accessors[a].sparse.count, 2, 'sparse count in the model');
    },
  },
  {
    name: 'gltf: a sparse accessor whose count or data does not fit is refused',
    break: 'gltf-skip-sparse-bounds-check',
    rule: async (ctx) => {
      const w = new GlbWriter();
      w.sparseAccessor({ base: new Float32Array(5), type: 'SCALAR', indices: [1, 3], values: f32(1, 2), sparseCount: 6 });
      await refusesGltf(ctx, w, 'sparse-count', /accessor 0: sparse count 6 must be from 1 to the accessor count \(5\)/);
      const w2 = new GlbWriter();
      w2.sparseAccessor({ base: new Float32Array(5), type: 'SCALAR', indices: [1, 3], values: f32(1, 2), sparseCount: 3 });
      await refusesGltf(ctx, w2, 'sparse-bounds', /accessor 0: sparse indices .* beyond bufferView/);
      const w3 = new GlbWriter();
      w3.sparseAccessor({ base: new Float32Array(5), type: 'SCALAR', indices: [1, 3], values: f32(1, 2), sparseCount: 2 });
      w3.json.bufferViews[2].byteLength = 4;
      await refusesGltf(ctx, w3, 'sparse-bounds', /accessor 0: sparse values .* beyond bufferView/);
    },
  },
  {
    name: 'gltf: sparse indices that are out of range or not increasing are refused when read',
    break: 'gltf-skip-sparse-index-check',
    rule: async (ctx) => {
      const make = (indices) => {
        const w = new GlbWriter();
        w.sparseAccessor({ base: new Float32Array(5), type: 'SCALAR', indices, values: f32(1, 2) });
        return load(w);
      };
      const out = await make([1, 7]);
      await refuses(ctx, () => readAccessor(out.model, 0, out.bin), GltfError, 'sparse-index', /accessor 0: sparse index 7 .* not less than the accessor count 5/);
      const order = await make([3, 1]);
      await refuses(ctx, () => readAccessor(order.model, 0, order.bin), GltfError, 'sparse-index', /strictly increase/);
    },
  },
  {
    name: 'gltf: data in an external buffer is refused, not read from the BIN',
    break: 'gltf-external-buffer-unchecked',
    rule: async (ctx) => {
      const w = new GlbWriter();
      w.accessor(f32(1, 2, 3), 'SCALAR');
      w.build();
      w.json.buffers.push({ byteLength: 12, uri: 'other.bin' });
      w.json.bufferViews.push({ buffer: 1, byteOffset: 0, byteLength: 12 });
      w.json.accessors.push({ bufferView: 1, componentType: 5126, count: 3, type: 'SCALAR' });
      const { model, bin } = await load(w);
      ctx.eq(model.buffers[1].glb, false, 'buffer 1 is external');
      ctx.eq(accessorView(model, 1, bin), null, 'no view');
      await refuses(ctx, () => readAccessor(model, 1, bin), GltfError, 'external-buffer', /accessor 1/);
      ctx.assert(model.warnings.some((t) => /buffer 1/.test(t)), 'a warning names the external buffer');
    },
  },

  // --------------------------------------------------------- gltf: primitives

  {
    name: 'gltf: a primitive mode outside 0 to 6 is refused',
    break: 'gltf-skip-mode-check',
    rule: async (ctx) => {
      const { w } = triangle();
      w.json.meshes[0].primitives[0].mode = 7;
      await refusesGltf(ctx, w, 'primitive-mode', /mesh 0 primitive 0: mode 7/);
    },
  },
  {
    name: 'gltf: attributes and morph targets of different lengths are refused',
    break: 'gltf-skip-attribute-count-check',
    rule: async (ctx) => {
      const w = new GlbWriter();
      const pos = w.accessor(new Float32Array(9), 'VEC3');
      const nor = w.accessor(new Float32Array(12), 'VEC3');
      w.mesh([{ attributes: { POSITION: pos, NORMAL: nor } }]);
      await refusesGltf(ctx, w, 'attribute-count', /mesh 0 primitive 0: attribute NORMAL has 4 elements but POSITION has 3/);
      const t = new GlbWriter();
      const p = t.accessor(new Float32Array(9), 'VEC3');
      const d = t.accessor(new Float32Array(12), 'VEC3');
      t.mesh([{ attributes: { POSITION: p }, targets: [{ POSITION: d }] }]);
      await refusesGltf(ctx, t, 'attribute-count', /mesh 0 primitive 0: target 0/);
    },
  },
  {
    name: 'gltf: an index accessor that is not unsigned byte, short or int is refused',
    break: 'gltf-skip-index-type-check',
    rule: async (ctx) => {
      for (const make of [
        (w) => w.accessor(f32(0, 1, 2), 'SCALAR'),
        (w) => w.accessor(new Uint16Array(6), 'VEC2'),
        (w) => w.accessor(new Int16Array([0, 1, 2]), 'SCALAR'),
      ]) {
        const w = new GlbWriter();
        const pos = w.accessor(new Float32Array(9), 'VEC3');
        const idx = make(w);
        w.mesh([{ attributes: { POSITION: pos }, indices: idx }]);
        await refusesGltf(ctx, w, 'index-type', /mesh 0 primitive 0: indices accessor 1 must be SCALAR of unsigned/);
      }
    },
  },
  {
    name: 'gltf: an attribute accessor of the wrong type is refused, naming the semantic',
    break: 'gltf-skip-position-type-check',
    rule: async (ctx) => {
      const cases = [
        ['POSITION', (w) => w.accessor(new Float32Array(12), 'VEC4'), /POSITION accessor 0 must be VEC3 of float, not VEC4 of FLOAT/],
        ['POSITION', (w) => w.accessor(new Uint16Array(9), 'VEC3'), /POSITION accessor 0 must be VEC3 of float, not VEC3 of UNSIGNED_SHORT/],
        ['TEXCOORD_0', (w) => w.accessor(new Uint16Array(6), 'VEC2'), /TEXCOORD_0 accessor 0 must be VEC2/],
        ['JOINTS_0', (w) => w.accessor(new Float32Array(12), 'VEC4'), /JOINTS_0 accessor 0 must be VEC4 of unsigned/],
      ];
      for (const [name, make, re] of cases) {
        const w = new GlbWriter();
        const acc = make(w);
        w.mesh([{ attributes: { [name]: acc }, mode: MODES.POINTS }]);
        await refusesGltf(ctx, w, 'attribute-type', re);
      }
    },
  },
  {
    name: 'gltf: an index accessor whose max is not below the vertex count is refused',
    break: 'gltf-skip-index-max-check',
    rule: async (ctx) => {
      const w = new GlbWriter();
      const pos = w.accessor(new Float32Array(9), 'VEC3');
      const idx = w.accessor(new Uint16Array([0, 1, 5]), 'SCALAR', { min: [0], max: [5] });
      w.mesh([{ attributes: { POSITION: pos }, indices: idx }]);
      await refusesGltf(ctx, w, 'index-range', /mesh 0 primitive 0: indices accessor 1 has max 5, but the primitive has 3 vertices/);
    },
  },
  {
    name: 'gltf: a primitive material that does not exist is refused',
    break: 'gltf-skip-material-ref-check',
    rule: async (ctx) => {
      const { w } = triangle();
      w.json.meshes[0].primitives[0].material = 4;
      await refusesGltf(ctx, w, 'material-ref', /mesh 0 primitive 0: material 4 does not exist \(the file has 1 material\)/);
    },
  },

  // ------------------------------------------------------- gltf: materials etc.

  {
    name: 'gltf: a material keeps its full metallic-roughness record, with spec defaults',
    break: 'gltf-metallic-default-zero',
    rule: async (ctx) => {
      const w = triangle().w;
      const sampler = w.sampler({ magFilter: 9729, minFilter: 9987, wrapS: 33071 });
      const image = w.image({ uri: 'a.png', name: 'img' });
      const tex = w.texture({ sampler, source: image, name: 'tex' });
      w.material({
        name: 'full', extras: { id: 7 }, alphaMode: 'MASK', alphaCutoff: 0.25, doubleSided: true, emissiveFactor: [0.1, 0.2, 0.3],
        pbrMetallicRoughness: {
          baseColorFactor: [0.5, 0.25, 0.125, 0.75], metallicFactor: 0.2, roughnessFactor: 0.8,
          baseColorTexture: { index: tex, texCoord: 1 }, metallicRoughnessTexture: { index: tex },
        },
        normalTexture: { index: tex, scale: 0.5 },
        occlusionTexture: { index: tex, strength: 0.7 },
        emissiveTexture: { index: tex },
      });
      w.material({});
      w.material({ pbrMetallicRoughness: { baseColorFactor: [0, 1, 0, 1] } });
      const { model } = await load(w);
      const full = model.materials[1];
      const p = full.pbrMetallicRoughness;
      sameValues(ctx, p.baseColorFactor, [0.5, 0.25, 0.125, 0.75], 'baseColorFactor');
      ctx.eq(p.metallicFactor, 0.2, 'metallicFactor');
      ctx.eq(p.roughnessFactor, 0.8, 'roughnessFactor');
      ctx.eq(p.baseColorTexture.index, tex, 'baseColorTexture');
      ctx.eq(p.baseColorTexture.texCoord, 1, 'baseColorTexture.texCoord');
      ctx.eq(p.metallicRoughnessTexture.texCoord, 0, 'default texCoord');
      ctx.eq(full.normalTexture.scale, 0.5, 'normal scale');
      ctx.eq(full.occlusionTexture.strength, 0.7, 'occlusion strength');
      ctx.eq(full.emissiveTexture.index, tex, 'emissiveTexture');
      sameValues(ctx, full.emissiveFactor, [0.1, 0.2, 0.3], 'emissiveFactor');
      ctx.eq(full.alphaMode, 'MASK', 'alphaMode');
      ctx.eq(full.alphaCutoff, 0.25, 'alphaCutoff');
      ctx.eq(full.doubleSided, true, 'doubleSided');
      ctx.eq(full.extras.id, 7, 'extras');
      for (const index of [2, 3]) {
        const d = model.materials[index];
        const dp = d.pbrMetallicRoughness;
        ctx.eq(dp.metallicFactor, 1, `material ${index} default metallicFactor`);
        ctx.eq(dp.roughnessFactor, 1, `material ${index} default roughnessFactor`);
        ctx.eq(d.alphaMode, 'OPAQUE', `material ${index} default alphaMode`);
        ctx.eq(d.alphaCutoff, 0.5, `material ${index} default alphaCutoff`);
        ctx.eq(d.doubleSided, false, `material ${index} default doubleSided`);
        sameValues(ctx, d.emissiveFactor, [0, 0, 0], `material ${index} default emissiveFactor`);
        ctx.eq(dp.baseColorTexture, null, `material ${index} no baseColorTexture`);
        ctx.eq(d.normalTexture, null, `material ${index} no normalTexture`);
      }
      sameValues(ctx, model.materials[2].pbrMetallicRoughness.baseColorFactor, [1, 1, 1, 1], 'default baseColorFactor');
      const s = model.samplers[0];
      ctx.eq(s.magFilter, 9729, 'magFilter');
      ctx.eq(s.wrapS, 33071, 'wrapS');
      ctx.eq(s.wrapT, 10497, 'default wrapT');
      ctx.eq(model.textures[0].source, image, 'texture source');
      ctx.eq(model.images[0].uri, 'a.png', 'image uri');
      ctx.eq(model.meshes[0].primitives[0].mode, 4, 'default primitive mode');
    },
  },
  {
    name: 'gltf: an alphaMode that is not OPAQUE, MASK or BLEND is refused',
    break: 'gltf-skip-alpha-mode-check',
    rule: async (ctx) => {
      const w = triangle().w;
      w.material({ alphaMode: 'SOMETIMES' });
      await refusesGltf(ctx, w, 'enum', /material 1: alphaMode "SOMETIMES"/);
    },
  },
  {
    name: 'gltf: a material texture that does not exist is refused',
    break: 'gltf-skip-texture-ref-check',
    rule: async (ctx) => {
      const w = triangle().w;
      w.material({ normalTexture: { index: 3 } });
      await refusesGltf(ctx, w, 'texture-ref', /material 1: normalTexture\.index 3 does not exist \(the file has 0 textures\)/);
    },
  },
  {
    name: 'gltf: an image needs exactly one of uri and bufferView, and a mimeType with a bufferView',
    break: 'gltf-skip-image-check',
    rule: async (ctx) => {
      const both = triangle().w;
      both.image({ uri: 'a.png', bufferView: 0, mimeType: 'image/png' });
      await refusesGltf(ctx, both, 'image-source', /image 0: needs exactly one of uri and bufferView/);
      const none = triangle().w;
      none.image({});
      await refusesGltf(ctx, none, 'image-source', /image 0: needs exactly one/);
      const noMime = triangle().w;
      noMime.image({ bufferView: 0 });
      await refusesGltf(ctx, noMime, 'image-source', /image 0: a bufferView image needs a mimeType/);
      const ok = triangle().w;
      ok.image({ bufferView: 0, mimeType: 'image/png' });
      const { model } = await load(ok);
      ctx.eq(model.images[0].bufferView, 0, 'bufferView image');
    },
  },
  {
    name: 'gltf: cameras are read, and invalid ones are refused',
    break: 'gltf-skip-camera-check',
    rule: async (ctx) => {
      const w = triangle().w;
      const persp = w.camera({ type: 'perspective', name: 'p', perspective: { yfov: 0.8, znear: 0.1, aspectRatio: 1.5 }, extras: { k: 1 } });
      const ortho = w.camera({ type: 'orthographic', orthographic: { xmag: 2, ymag: 1, znear: 0, zfar: 50 } });
      w.node({ camera: persp, translation: [0, 0, 5] });
      w.node({ camera: ortho });
      const { model } = await load(w);
      const p = model.cameras[0];
      ctx.eq(p.type, 'perspective', 'type');
      ctx.eq(p.perspective.yfov, 0.8, 'yfov');
      ctx.eq(p.perspective.zfar, null, 'infinite zfar is null');
      ctx.eq(p.perspective.aspectRatio, 1.5, 'aspectRatio');
      ctx.eq(p.extras.k, 1, 'extras');
      ctx.eq(model.cameras[1].orthographic.zfar, 50, 'ortho zfar');
      ctx.eq(model.nodes[1].camera, 0, 'node camera');
      const bads = [
        [{ type: 'perspective', perspective: { yfov: 0, znear: 0.1 } }, /camera 0: yfov must be greater than 0/],
        [{ type: 'perspective', perspective: { yfov: 1, znear: -1 } }, /camera 0: znear must be greater than 0/],
        [{ type: 'perspective', perspective: { yfov: 1, znear: 2, zfar: 1 } }, /camera 0: zfar 1 must be greater than znear 2/],
        [{ type: 'orthographic', orthographic: { xmag: 0, ymag: 1, znear: 0, zfar: 1 } }, /camera 0: xmag and ymag/],
        [{ type: 'orthographic', orthographic: { xmag: 1, ymag: 1, znear: 1, zfar: 1 } }, /camera 0: zfar 1 must be greater than znear 1/],
        [{ type: 'fisheye' }, /camera 0: type "fisheye"/],
      ];
      for (const [cam, re] of bads) {
        const b = new GlbWriter();
        b.camera(cam);
        await refusesGltf(ctx, b, 'camera', re);
      }
    },
  },

  // ------------------------------------------------------------ gltf: nodes

  {
    name: 'gltf: parents and roots are worked out, and a node with two parents is refused',
    break: 'gltf-skip-parent-check',
    rule: async (ctx) => {
      const w = new GlbWriter();
      const c = w.node({ name: 'c' });
      const b = w.node({ name: 'b', children: [c] });
      const a = w.node({ name: 'a', children: [b] });
      const lone = w.node({ name: 'lone' });
      w.scene([a, lone]);
      const { model } = await load(w);
      sameValues(ctx, model.nodes.map((n) => n.parent), [1, 2, -1, -1], 'parents');
      sameValues(ctx, model.roots, [2, 3], 'roots');
      sameValues(ctx, sceneRoots(model), [2, 3], 'scene roots');
      const two = new GlbWriter();
      const shared = two.node({});
      two.node({ children: [shared] });
      two.node({ children: [shared] });
      await refusesGltf(ctx, two, 'node-parent', /node 0: has more than one parent \(nodes 1 and 2\)/);
    },
  },
  {
    name: 'gltf: a cycle in the node hierarchy is refused',
    break: 'gltf-skip-cycle-check',
    rule: async (ctx) => {
      const w = new GlbWriter();
      w.node({ children: [1] });
      w.node({ children: [0] });
      w.node({});
      await refusesGltf(ctx, w, 'node-cycle', /node 0: is part of a cycle/);
      const self = new GlbWriter();
      self.node({});
      self.node({ children: [1] });
      await refusesGltf(ctx, self, 'node-cycle', /node 1: is part of a cycle/);
    },
  },
  {
    name: 'gltf: a child that does not exist is refused',
    break: 'gltf-skip-child-ref-check',
    rule: async (ctx) => {
      const w = new GlbWriter();
      w.node({ children: [5] });
      await refusesGltf(ctx, w, 'node-ref', /node 0: child 5 does not exist \(the file has 1 node\)/);
    },
  },
  {
    name: 'gltf: a node with both a matrix and translation, rotation or scale is refused',
    break: 'gltf-skip-matrix-trs-check',
    rule: async (ctx) => {
      const w = new GlbWriter();
      w.node({ matrix: [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1], scale: [2, 2, 2] });
      await refusesGltf(ctx, w, 'node-matrix', /node 0: has a matrix and also translation, rotation or scale/);
    },
  },
  {
    name: 'gltf: a scene root that is a child of another node is refused',
    break: 'gltf-skip-scene-root-check',
    rule: async (ctx) => {
      const w = new GlbWriter();
      const child = w.node({});
      w.node({ children: [child] });
      w.scene([child]);
      await refusesGltf(ctx, w, 'scene-root', /scene 0: node 0 is listed as a root but is a child of node 1/);
      const d = new GlbWriter();
      d.node({});
      d.scene([0]);
      d.json.scene = 3;
      await refusesGltf(ctx, d, 'scene-ref', /default scene 3 does not exist/);
    },
  },
  {
    name: 'gltf: node transforms: translation, rotation and scale compose as T * R * S, a matrix passes through',
    break: 'gltf-trs-order-swapped',
    rule: async (ctx) => {
      const w = new GlbWriter();
      const q = Math.SQRT1_2;
      w.node({ translation: [1, 2, 3], rotation: [0, 0, q, q], scale: [2, 3, 4] });
      const m = [1, 2, 3, 0, 4, 5, 6, 0, 7, 8, 9, 0, 10, 11, 12, 1];
      w.node({ matrix: m });
      w.node({});
      const { model } = await load(w);
      const expected = [0, 2, 0, 0, -3, 0, 0, 0, 0, 0, 4, 0, 1, 2, 3, 1];
      const got = nodeLocalMatrix(model.nodes[0]);
      for (let i = 0; i < 16; i++) ctx.near(got[i], expected[i], 1e-12, `TRS element ${i}`);
      sameValues(ctx, nodeLocalMatrix(model.nodes[1]), m, 'matrix');
      const id = nodeLocalMatrix(model.nodes[2]);
      sameValues(ctx, id, [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1], 'identity');
      sameValues(ctx, model.nodes[2].scale, [1, 1, 1], 'default scale');
      sameValues(ctx, model.nodes[2].rotation, [0, 0, 0, 1], 'default rotation');
    },
  },
  {
    name: 'gltf: extras are kept on every element',
    break: 'gltf-drops-extras',
    rule: async (ctx) => {
      const w = new GlbWriter();
      const tag = (n) => ({ tag: n, nested: { list: [n, 'x'] } });
      const pos = w.accessor(f32(0, 0, 0, 1, 0, 0, 0, 1, 0), 'VEC3', { extras: tag('accessor') });
      const mat = w.material({ extras: tag('material'), pbrMetallicRoughness: { extras: tag('pbr') } });
      const mesh = w.mesh([{ attributes: { POSITION: pos }, material: mat, extras: tag('primitive') }], { extras: tag('mesh'), name: 'm' });
      const cam = w.camera({ type: 'perspective', perspective: { yfov: 1, znear: 0.1, extras: tag('perspective') }, extras: tag('camera') });
      const image = w.image({ uri: 'x.png', extras: tag('image') });
      const sampler = w.sampler({ extras: tag('sampler') });
      w.texture({ source: image, sampler, extras: tag('texture') });
      const node = w.node({ mesh, extras: tag('node'), name: 'n' });
      w.node({ camera: cam });
      w.scene([node], { extras: tag('scene') });
      w.json.extras = tag('root');
      w.json.asset.extras = tag('asset');
      w.build();
      w.json.buffers[0].extras = tag('buffer');
      w.json.bufferViews[0].extras = tag('bufferView');
      const { model } = await load(w);
      const check = (got, name) => ctx.eq(JSON.stringify(got), JSON.stringify(tag(name)), `${name} extras`);
      check(model.asset.extras, 'asset');
      check(model.extras, 'root');
      check(model.buffers[0].extras, 'buffer');
      check(model.bufferViews[0].extras, 'bufferView');
      check(model.accessors[0].extras, 'accessor');
      check(model.materials[0].extras, 'material');
      check(model.materials[0].pbrMetallicRoughness.extras, 'pbr');
      check(model.meshes[0].extras, 'mesh');
      check(model.meshes[0].primitives[0].extras, 'primitive');
      check(model.cameras[0].extras, 'camera');
      check(model.cameras[0].perspective.extras, 'perspective');
      check(model.images[0].extras, 'image');
      check(model.samplers[0].extras, 'sampler');
      check(model.textures[0].extras, 'texture');
      check(model.nodes[0].extras, 'node');
      check(model.scenes[0].extras, 'scene');
      ctx.eq(model.nodes[1].extras, null, 'absent extras are null');
    },
  },

  // ======================================================== fix round 1: source

  {
    name: 'source: a server that answers a range request with 200 is downloaded once, not once per slice',
    break: 'source-url-200-refetch',
    rule: async (ctx) => {
      const data = PATTERN(13556);
      await withFakeFetch((call) => {
        if (call.method === 'HEAD') return new Response(null, { status: 200, headers: { 'content-length': String(data.length), 'accept-ranges': 'bytes' } });
        return new Response(data, { status: 200, headers: { 'content-length': String(data.length) } }); // Range ignored
      }, async (calls) => {
        const src = await openSource('http://test.invalid/a.glb', { sliceBytes: 1000 });
        const out = new Uint8Array(data.length);
        for await (const part of src.slices(0, data.length)) out.set(part.bytes, part.offset);
        sameValues(ctx, out, data, 'bytes read');
        const gets = calls.filter((c) => c.method === 'GET').length;
        ctx.eq(gets, 1, 'number of downloads (14 slices of the same file)');
      });
    },
  },
  {
    name: 'source: a file that changes between range requests is detected, not mixed',
    break: 'source-url-no-change-check',
    rule: async (ctx) => {
      let data = PATTERN(3000);
      let etag = '"v1"';
      await withFakeFetch((call) => {
        const base = { 'accept-ranges': 'bytes', etag };
        if (call.method === 'HEAD') return new Response(null, { status: 200, headers: { ...base, 'content-length': String(data.length) } });
        const m = /^bytes=(\d+)-(\d+)$/.exec(call.headers.Range || '');
        const wanted = call.headers['If-Range'];
        if (!m || (wanted !== undefined && wanted !== etag)) return new Response(data, { status: 200, headers: base }); // new version, in full
        const lo = Number(m[1]);
        const hi = Number(m[2]);
        return new Response(data.subarray(lo, hi + 1), { status: 206, headers: { ...base, 'content-range': `bytes ${lo}-${hi}/${data.length}` } });
      }, async (calls) => {
        const src = await openSource('http://test.invalid/b.glb', { sliceBytes: 1000 });
        sameValues(ctx, await src.read(0, 1000), data.subarray(0, 1000), 'first slice');
        ctx.eq(calls[1].headers['If-Range'], '"v1"', 'If-Range header of the first range request');
        data = PATTERN(3000).map((b) => b ^ 0x55);
        etag = '"v2"';
        await refuses(ctx, () => src.read(1000, 1000), SourceError, 'changed', /file changed while reading/);
      });
    },
  },
  {
    name: 'source: a body whose size differs from the announced size fails with a clear message',
    break: 'source-url-accept-size-mismatch',
    rule: async (ctx) => {
      await withFakeFetch((call) => {
        if (call.method === 'HEAD') return new Response(null, { status: 200, headers: { 'content-length': '1000', 'accept-ranges': 'bytes' } });
        return new Response(new Uint8Array(900), { status: 206, headers: { 'content-range': 'bytes 0-999/1000' } });
      }, async () => {
        const src = await openSource('http://test.invalid/c.glb');
        await refuses(ctx, () => src.read(0, 1000), SourceError, 'size', /1000 bytes were expected but the response has 900.*compressed/);
      });
      await withFakeFetch((call) => {
        if (call.method === 'HEAD') return new Response(null, { status: 200, headers: { 'content-length': '1000', 'accept-ranges': 'bytes' } });
        return new Response(new Uint8Array(1200), { status: 200 }); // Range ignored, and a different size
      }, async () => {
        const src = await openSource('http://test.invalid/c.glb', { sliceBytes: 500 });
        await refuses(ctx, () => src.read(0, 500), SourceError, 'size', /1000 bytes were expected but the response has more/);
      });
    },
  },
  {
    name: 'source: lastModified is kept when HEAD fails but a later response carries it',
    break: 'source-url-drops-last-modified',
    rule: async (ctx) => {
      const text = 'Wed, 01 Jan 2025 00:00:00 GMT';
      const data = PATTERN(400);
      await withFakeFetch((call) => {
        if (call.method === 'HEAD') throw new TypeError('no HEAD here');
        return new Response(data, { status: 200, headers: { 'content-length': '400', 'last-modified': text } });
      }, async () => {
        const src = await openSource('http://test.invalid/d.glb');
        ctx.eq(src.lastModified, Date.parse(text), 'lastModified from the whole-file GET');
      });
      await withFakeFetch((call) => {
        if (call.method === 'HEAD') return new Response(null, { status: 200, headers: { 'content-length': '400', 'accept-ranges': 'bytes' } });
        return new Response(data.subarray(0, 100), { status: 206, headers: { 'content-range': 'bytes 0-99/400', 'last-modified': text } });
      }, async () => {
        const src = await openSource('http://test.invalid/d.glb');
        ctx.eq(src.lastModified, null, 'not known after HEAD');
        await src.read(0, 100);
        ctx.eq(src.lastModified, Date.parse(text), 'lastModified from a range response');
      });
    },
  },

  // ============================================== fix round 1: glb container

  {
    name: 'glb: a header with no room for a chunk header is refused as such',
    break: 'glb-skip-header-bounds-check',
    rule: async (ctx) => {
      const bytes = new Uint8Array(16);
      const d = new DataView(bytes.buffer);
      d.setUint32(0, 0x46546c67, true);
      d.setUint32(4, 2, true);
      d.setUint32(8, 16, true);
      await refusesGlb(ctx, bytes, 'bounds', /chunk 0 at byte 12: its 8-byte header runs past the end/);
    },
  },
  {
    name: 'glb: a JSON chunk too long to decode is refused before it is read',
    break: 'glb-skip-json-size-check',
    rule: async (ctx) => {
      const jsonLength = 536870892; // 4 more than a decoder can hold, and a multiple of 4
      const size = 20 + jsonLength;
      const head = new Uint8Array(20);
      const d = new DataView(head.buffer);
      d.setUint32(0, 0x46546c67, true);
      d.setUint32(4, 2, true);
      d.setUint32(8, size, true);
      d.setUint32(12, jsonLength, true);
      d.setUint32(16, 0x4e4f534a, true);
      const fake = {
        size,
        async read(offset, length) {
          if (length > 64) throw new Error(`the huge chunk was read (${length} bytes)`);
          return head.subarray(offset, offset + length);
        },
      };
      await refusesGlb(ctx, fake, 'json-too-large', /JSON chunk is 536870892 bytes/);
    },
  },
  {
    name: 'glb: a file with an absurd number of chunks is refused',
    break: 'glb-skip-chunk-limit',
    rule: async (ctx) => {
      const w = triangle().w;
      const many = Array.from({ length: 4100 }, () => ({ type: 0x58585858, data: new Uint8Array(0) }));
      await refusesGlb(ctx, w.build({ chunks: many }), 'chunks', /more than 4096 chunks/);
    },
  },
  {
    name: 'glb: a BIN chunk that is not the second chunk is used, with a warning',
    break: 'glb-skip-bin-position-warning',
    rule: async (ctx) => {
      const w = triangle().w;
      const bytes = w.build({ chunks: [{ type: 0x58585858, data: new Uint8Array(8) }] });
      const glb = await readGlb(bytes);
      ctx.assert(glb.bin !== null, 'BIN chunk found');
      ctx.eq(glb.warnings.length, 1, 'one warning');
      ctx.assert(/chunk 2, not chunk 1/.test(glb.warnings[0]), `warning text: ${glb.warnings[0]}`);
      const { model } = await loadGlb(bytes);
      ctx.assert(model.warnings.some((t) => /not chunk 1/.test(t)), 'the model carries the warning');
      const plain = await readGlb(triangle().w.build());
      ctx.eq(plain.warnings.length, 0, 'no warning when the BIN chunk is second');
    },
  },

  // ======================================== fix round 1: accessors and enums

  {
    name: 'gltf: a componentType that is not one of the six integers is refused with a message, never a crash',
    break: 'gltf-skip-component-type-check',
    rule: async (ctx) => {
      for (const bad of [5124, '5121', 'toString', 'constructor', 5121.5, null, 0]) {
        const w = new GlbWriter();
        w.accessor(f32(1, 2, 3), 'SCALAR');
        w.json.accessors[0].componentType = bad;
        await refusesGltf(ctx, w, 'accessor-component-type', new RegExp(`accessor 0: componentType ${JSON.stringify(bad).replace(/[.*+?^${}()|[\]\\]/g, '\\$&')} must be one of the integers`));
      }
      const missing = new GlbWriter();
      missing.accessor(f32(1, 2, 3), 'SCALAR');
      delete missing.json.accessors[0].componentType;
      await refusesGltf(ctx, missing, 'accessor-component-type', /accessor 0: componentType undefined/);
    },
  },
  {
    name: 'gltf: an accessor type that is not SCALAR to MAT4 is refused',
    break: 'gltf-skip-accessor-type-check',
    rule: async (ctx) => {
      for (const bad of ['VEC5', 'constructor', 'toString', 'scalar', 3]) {
        const w = new GlbWriter();
        w.accessor(f32(1, 2, 3), 'SCALAR');
        w.json.accessors[0].type = bad;
        await refusesGltf(ctx, w, 'accessor-type', /accessor 0: type .* is not one of SCALAR, VEC2/);
      }
    },
  },
  {
    name: 'gltf: an accessor with count 0 is refused',
    break: 'gltf-skip-count-check',
    rule: async (ctx) => {
      const w = new GlbWriter();
      w.accessor(f32(1, 2, 3), 'SCALAR');
      w.json.accessors[0].count = 0;
      await refusesGltf(ctx, w, 'accessor-count', /accessor 0: count must be a positive integer/);
    },
  },
  {
    name: 'gltf: a bufferView target and sampler filter that are not GL enums are refused',
    break: 'gltf-skip-enum-check',
    rule: async (ctx) => {
      const w = new GlbWriter();
      w.accessor(f32(1, 2, 3), 'SCALAR');
      w.json.bufferViews[0].target = 123;
      await refusesGltf(ctx, w, 'enum', /bufferView 0: target 123 is not 34962 or 34963/);
      const s = new GlbWriter();
      s.sampler({ magFilter: 1 });
      await refusesGltf(ctx, s, 'enum', /sampler 0: magFilter 1 is not one of/);
    },
  },
  {
    name: 'gltf: each invalid byteStride is refused by the bufferView rule itself',
    break: 'gltf-skip-stride-check',
    rule: async (ctx) => {
      for (const bad of [1, 2, 3, 5, 6, 250, 256, 1024]) {
        const w = new GlbWriter();
        // An accessor of 1-byte elements, so no accessor rule can fire first: only the byteStride rule is left.
        const view = w.bufferView(new Uint8Array(2000), { byteStride: bad });
        w.accessor(new Uint8Array(2), 'SCALAR', { bufferView: view, count: 2 });
        await refusesGltf(ctx, w, 'bufferview-stride', new RegExp(`^bufferView 0: byteStride ${bad} must be a multiple of 4 from 4 to 252`));
      }
      for (const good of [4, 8, 252]) {
        const w = new GlbWriter();
        const view = w.bufferView(new Uint8Array(2000), { byteStride: good });
        w.accessor(new Uint8Array(2), 'SCALAR', { bufferView: view, count: 2 });
        const { model } = await loadOk(ctx, w);
        ctx.eq(model.bufferViews[0].byteStride, good, `byteStride ${good} accepted`);
      }
    },
  },
  {
    name: 'gltf: a mesh with no primitives is refused',
    break: 'gltf-skip-primitives-check',
    rule: async (ctx) => {
      const w = new GlbWriter();
      w.mesh([]);
      await refusesGltf(ctx, w, 'mesh-primitives', /mesh 0: primitives must be a non-empty array/);
    },
  },
  {
    name: 'gltf: a primitive with no attributes is refused',
    break: 'gltf-skip-attributes-check',
    rule: async (ctx) => {
      const w = new GlbWriter();
      w.mesh([{ attributes: {} }]);
      await refusesGltf(ctx, w, 'primitive-attributes', /mesh 0 primitive 0: attributes must hold at least one attribute/);
    },
  },
  {
    name: 'gltf: a node mesh that does not exist is refused',
    break: 'gltf-skip-mesh-ref-check',
    rule: async (ctx) => {
      const m = new GlbWriter();
      m.node({ mesh: 2 });
      await refusesGltf(ctx, m, 'mesh-ref', /node 0: mesh 2 does not exist \(the file has 0 meshes\)/);
    },
  },
  {
    name: 'gltf: a scene node that does not exist is refused',
    break: 'gltf-skip-scene-node-ref-check',
    rule: async (ctx) => {
      const w = new GlbWriter();
      w.node({});
      w.scene([0, 4]);
      await refusesGltf(ctx, w, 'node-ref', /scene 0: node 4 does not exist \(the file has 1 node\)/);
    },
  },
  {
    name: 'gltf: a texture whose sampler or image does not exist is refused',
    break: 'gltf-skip-texture-link-check',
    rule: async (ctx) => {
      const a = new GlbWriter();
      a.texture({ sampler: 5 });
      await refusesGltf(ctx, a, 'sampler-ref', /texture 0: sampler 5 does not exist \(the file has 0 samplers\)/);
      const b = new GlbWriter();
      b.texture({ source: 3 });
      await refusesGltf(ctx, b, 'image-ref', /texture 0: source 3 does not exist \(the file has 0 images\)/);
    },
  },
  {
    name: 'gltf: a negative alphaCutoff is refused',
    break: 'gltf-skip-alpha-cutoff-check',
    rule: async (ctx) => {
      const w = new GlbWriter();
      w.material({ alphaMode: 'MASK', alphaCutoff: -0.1 });
      await refusesGltf(ctx, w, 'type', /material 0: alphaCutoff must not be negative/);
    },
  },
  {
    name: 'gltf: a perspective camera aspectRatio of 0 or less is refused',
    break: 'gltf-skip-aspect-ratio-check',
    rule: async (ctx) => {
      for (const ratio of [0, -1.5]) {
        const w = new GlbWriter();
        w.camera({ type: 'perspective', perspective: { yfov: 1, znear: 0.1, aspectRatio: ratio } });
        await refusesGltf(ctx, w, 'camera', /camera 0: aspectRatio must be greater than 0/);
      }
    },
  },
  {
    name: 'gltf: a buffer other than buffer 0 without a uri is refused',
    break: 'gltf-skip-buffer-uri-check',
    rule: async (ctx) => {
      const w = triangle().w;
      w.build();
      w.json.buffers.push({ byteLength: 8 });
      await refusesGltf(ctx, w, 'buffer-uri', /buffer 1: has no uri, but only buffer 0 can be the BIN chunk/);
    },
  },
  {
    name: 'gltf: buffer 0 without a uri needs a BIN chunk',
    break: 'gltf-skip-buffer-bin-check',
    rule: async (ctx) => {
      const json = { asset: { version: '2.0' }, buffers: [{ byteLength: 4 }] };
      await refuses(ctx, () => loadGlb(assembleGlb(json, null)), GltfError, 'buffer-bin', /buffer 0: has no uri, but the file has no BIN chunk/);
    },
  },

  // ======================================= fix round 1: vertex data and buffers

  {
    name: 'gltf: vertex attributes not on a 4-byte offset and stride are flagged not aligned, with a warning',
    break: 'gltf-skip-vertex-alignment-check',
    rule: async (ctx) => {
      const w = new GlbWriter();
      const col = w.accessor(new Uint8Array(12), 'VEC3', { normalized: true }); // u8 VEC3: stride 3
      const pos = w.accessor(f32(0, 0, 0, 1, 0, 0, 0, 1, 0), 'VEC3', { align: 1, skip: 2 }); // float at byte 2 of a 4-byte boundary
      const col1 = w.accessor(new Uint16Array(12), 'VEC3', { normalized: true }); // u16 VEC3: stride 6, fine for u16 but not for vertex data
      const good = w.accessor(new Uint16Array(8), 'VEC2', { normalized: true }); // u16 VEC2: stride 4
      const pos2 = w.accessor(f32(0, 0, 0, 1, 0, 0, 0, 1, 0, 1, 1, 0), 'VEC3');
      w.mesh([{ attributes: { POSITION: pos2, COLOR_0: col, COLOR_1: col1, TEXCOORD_0: good }, mode: MODES.POINTS }]);
      w.mesh([{ attributes: { POSITION: pos }, mode: MODES.POINTS }]);
      const { model } = await loadOk(ctx, w);
      const acc = (i) => model.accessors[i];
      ctx.eq(acc(col).aligned, false, 'u8 VEC3 with stride 3');
      ctx.eq(acc(pos).aligned, false, 'float POSITION at an odd offset');
      ctx.eq(acc(col1).aligned, false, 'u16 VEC3 with stride 6');
      ctx.eq(acc(good).aligned, true, 'u16 VEC2 with stride 4 is fine');
      ctx.eq(acc(pos2).aligned, true, 'a plain float POSITION is fine');
      ctx.assert(model.warnings.some((t) => new RegExp(`accessor ${col}: used as COLOR_0 of mesh 0 primitive 0, but its offset .* or stride \\(3\\) is not a multiple of 4`).test(t)), `warning for accessor ${col}: ${model.warnings.join(' | ')}`);
      ctx.assert(model.warnings.some((t) => new RegExp(`accessor ${col1}: used as COLOR_1`).test(t)), `warning for accessor ${col1}`);
      ctx.eq(accessorView(model, col1, (await loadOk(ctx, w)).bin), null, 'no zero-copy view of a flagged accessor');
    },
  },
  {
    name: 'gltf: morph targets accept normalized signed byte and short TEXCOORD and COLOR',
    break: 'gltf-target-signed-normalized-refused',
    rule: async (ctx) => {
      const w = new GlbWriter();
      const pos = w.accessor(new Float32Array(9), 'VEC3');
      const uv = w.accessor(new Int8Array(6), 'VEC2', { normalized: true });
      const color = w.accessor(new Int16Array(12), 'VEC4', { normalized: true });
      const dpos = w.accessor(new Float32Array(9), 'VEC3');
      w.mesh([{ attributes: { POSITION: pos }, targets: [{ POSITION: dpos, TEXCOORD_0: uv, COLOR_0: color }] }]);
      const { model } = await loadOk(ctx, w);
      sameValues(ctx, Object.keys(model.meshes[0].primitives[0].targets[0]), ['POSITION', 'TEXCOORD_0', 'COLOR_0'], 'target attributes');
      // The same accessor is still wrong on the primitive itself.
      const base = new GlbWriter();
      const p = base.accessor(new Float32Array(9), 'VEC3');
      const t = base.accessor(new Int8Array(6), 'VEC2', { normalized: true });
      base.mesh([{ attributes: { POSITION: p, TEXCOORD_0: t } }]);
      await refusesGltf(ctx, base, 'attribute-type', /TEXCOORD_0 accessor 1 must be VEC2 of float or normalized unsigned byte or short/);
    },
  },
  {
    name: 'gltf: a draw count that does not fit the mode is warned about, and only whole shapes are drawn',
    break: 'gltf-draw-count-refuses',
    rule: async (ctx) => {
      const fits = { POINTS: 1, LINES: 4, LINE_LOOP: 2, LINE_STRIP: 2, TRIANGLES: 6, TRIANGLE_STRIP: 3, TRIANGLE_FAN: 5 };
      const w = new GlbWriter();
      const prims = [];
      for (const [mode, n] of Object.entries(fits)) {
        const pos = w.accessor(new Float32Array(3 * Math.max(n, 3)), 'VEC3');
        const idx = w.accessor(Uint16Array.from({ length: n }, (_, i) => i % 3), 'SCALAR');
        prims.push({ attributes: { POSITION: pos }, indices: idx, mode: MODES[mode] });
      }
      w.mesh(prims);
      const ok = await loadOk(ctx, w);
      ctx.eq(ok.model.counts.primitives, 7, 'primitive count');
      sameValues(ctx, ok.model.meshes[0].primitives.map((p) => p.mode), [0, 1, 2, 3, 4, 5, 6], 'modes');
      sameValues(ctx, ok.model.meshes[0].primitives.map((p) => p.drawCount), Object.values(fits), 'draw counts');
      sameValues(ctx, ok.model.meshes[0].primitives.map((p) => p.usableCount), Object.values(fits), 'usable counts equal the counts when they fit');
      ctx.eq(ok.model.warnings.filter((t) => /do not fit mode/.test(t)).length, 0, 'no warning when they fit');
      // [mode, indices, usable, whole shapes]
      for (const [mode, n, usable, shapes] of [['TRIANGLES', 4, 3, 1], ['TRIANGLES', 8, 6, 2], ['LINES', 3, 2, 1], ['TRIANGLE_STRIP', 2, 0, 0], ['TRIANGLE_FAN', 1, 0, 0], ['LINE_STRIP', 1, 0, 0]]) {
        const bad = new GlbWriter();
        const pos = bad.accessor(new Float32Array(30), 'VEC3');
        const idx = bad.accessor(Uint16Array.from({ length: n }, (_, i) => i % 3), 'SCALAR');
        bad.mesh([{ attributes: { POSITION: pos }, indices: idx, mode: MODES[mode] }]);
        const { model } = await loadOk(ctx, bad);
        const prim = model.meshes[0].primitives[0];
        ctx.eq(prim.drawCount, n, `${mode} ${n}: drawCount`);
        ctx.eq(prim.usableCount, usable, `${mode} ${n}: usableCount`);
        ctx.eq(prim.shapeCount, shapes, `${mode} ${n}: shapeCount`);
        ctx.assert(model.warnings.some((t) => new RegExp(`mesh 0 primitive 0: ${n} indices do not fit mode ${mode}`).test(t)), `${mode} ${n}: warning in ${model.warnings.join(' | ')}`);
      }
      const noIndex = new GlbWriter();
      noIndex.mesh([{ attributes: { POSITION: noIndex.accessor(new Float32Array(12), 'VEC3') } }]);
      const r = await loadOk(ctx, noIndex);
      ctx.eq(r.model.meshes[0].primitives[0].usableCount, 3, 'vertices without indices');
      ctx.assert(r.model.warnings.some((t) => /4 vertices do not fit mode TRIANGLES/.test(t)), 'warning for vertices');
    },
  },
  {
    name: 'gltf: an index bufferView with a byteStride is accepted with a warning',
    break: 'gltf-index-stride-unchecked',
    rule: async (ctx) => {
      const w = new GlbWriter();
      const pos = w.accessor(new Float32Array(9), 'VEC3');
      const view = w.bufferView(new Uint16Array(6), { byteStride: 4, target: 34963 });
      const idx = w.accessor(new Uint16Array(6), 'SCALAR', { bufferView: view, count: 3 });
      w.mesh([{ attributes: { POSITION: pos }, indices: idx }]);
      const { model } = await loadOk(ctx, w);
      ctx.assert(model.warnings.some((t) => new RegExp(`accessor ${idx}: indices of mesh 0 primitive 0 are in bufferView ${view}, which has a byteStride`).test(t)), `warning: ${model.warnings.join(' | ')}`);
    },
  },
  {
    name: 'gltf: a data URI buffer is decoded and read; bad data URIs are refused',
    break: 'gltf-data-uri-ignored',
    rule: async (ctx) => {
      const make = (uri, byteLength = 36) => {
        const w = triangle().w;
        w.build();
        w.json.buffers.push({ byteLength, uri });
        w.json.bufferViews.push({ buffer: 1, byteOffset: 0, byteLength });
        const acc = w.json.accessors.length;
        w.json.accessors.push({ bufferView: w.json.bufferViews.length - 1, componentType: 5126, count: 3, type: 'VEC3', min: [0, 0, 0], max: [2, 2, 0] });
        w.json.meshes.push({ primitives: [{ attributes: { POSITION: acc } }] });
        return { w, acc };
      };
      const bytes = new Uint8Array(f32(0, 0, 0, 2, 0, 0, 0, 2, 0).buffer);
      const b64 = btoa(String.fromCharCode(...bytes));
      const ok = make(`data:application/octet-stream;base64,${b64}`);
      const { model, bin } = await loadOk(ctx, ok.w);
      ctx.eq(model.buffers[1].glb, false, 'not the BIN chunk');
      ctx.eq(model.buffers[1].external, false, 'not external');
      ctx.eq(model.buffers[1].data.length, 36, 'decoded length');
      ctx.assert(model.buffers[1].uri.length < 60, 'the long uri is not kept');
      sameValues(ctx, readAccessor(model, ok.acc, bin), [0, 0, 0, 2, 0, 0, 0, 2, 0], 'positions from the data URI');
      const view = accessorView(model, ok.acc, bin);
      ctx.assert(view !== null && view.array.buffer !== bin.buffer, 'a view over the data URI bytes, not over the BIN');
      sameValues(ctx, view.array, [0, 0, 0, 2, 0, 0, 0, 2, 0], 'view values');
      // With padding, and with whitespace inside.
      const withWhitespace = make(`data:;base64,${b64.slice(0, 20)}\n${b64.slice(20)}`);
      sameValues(ctx, readAccessor((await loadOk(ctx, withWhitespace.w)).model, withWhitespace.acc, bin), [0, 0, 0, 2, 0, 0, 0, 2, 0], 'whitespace is skipped');
      await refusesGltf(ctx, make('data:application/octet-stream,%00%01').w, 'buffer-uri', /buffer 1: has a data URI that is not base64/);
      await refusesGltf(ctx, make('data:;base64,AAAA!AAA').w, 'buffer-uri', /buffer 1: data URI is not valid base64 \(bad character at 4\)/);
      await refusesGltf(ctx, make(`data:;base64,${b64.slice(0, 20)}`).w, 'buffer-uri', /buffer 1: data URI holds 15 bytes but byteLength says 36/);
    },
  },
  {
    name: 'gltf: geometry in an external buffer is refused at load; an unused external buffer only warns',
    break: 'gltf-external-geometry-accepted',
    rule: async (ctx) => {
      const make = (primitive) => {
        const w = triangle().w;
        w.build();
        w.json.buffers.push({ byteLength: 48, uri: 'other.bin' });
        w.json.bufferViews.push({ buffer: 1, byteOffset: 0, byteLength: 48 });
        w.json.accessors.push({ bufferView: w.json.bufferViews.length - 1, componentType: 5126, count: 3, type: 'VEC3', min: [0, 0, 0], max: [1, 1, 0] });
        if (primitive) w.json.meshes.push({ primitives: [primitive(w.json.accessors.length - 1)] });
        return w;
      };
      await refusesGltf(ctx, make((acc) => ({ attributes: { POSITION: acc } })), 'external-buffer',
        /mesh 1 primitive 0: accessor 2 is stored in buffer 1 \(uri "other\.bin"\), which is not part of this file/);
      await refusesGltf(ctx, make((acc) => ({ attributes: { POSITION: 0 }, targets: [{ POSITION: acc }] })), 'external-buffer', /target 0: accessor 2 is stored in buffer 1/);
      const sparse = triangle().w;
      sparse.build();
      sparse.json.buffers.push({ byteLength: 32, uri: 'other.bin' });
      sparse.json.bufferViews.push({ buffer: 1, byteOffset: 0, byteLength: 32 });
      sparse.json.accessors[0].sparse = { count: 1, indices: { bufferView: 2, componentType: 5123 }, values: { bufferView: 2, byteOffset: 4 } };
      await refusesGltf(ctx, sparse, 'external-buffer', /accessor 0 is stored in buffer 1/);
      const unused = make(null);
      const { model } = await loadOk(ctx, unused);
      ctx.eq(model.buffers[1].external, true, 'buffer 1 is external');
      ctx.assert(model.warnings.some((t) => /buffer 1: uri "other\.bin" is not loaded/.test(t)), `warning: ${model.warnings.join(' | ')}`);
    },
  },

  // ============================================ fix round 1: lenient accepts

  {
    name: 'gltf: metallic and roughness outside 0 to 1 are clamped with a warning',
    break: 'gltf-factor-range-unchecked',
    rule: async (ctx) => {
      const w = triangle().w;
      w.material({ pbrMetallicRoughness: { metallicFactor: 1.5, roughnessFactor: -0.25 } });
      w.material({ pbrMetallicRoughness: { metallicFactor: 0.5, roughnessFactor: 1 } });
      const { model } = await loadOk(ctx, w);
      const p = model.materials[1].pbrMetallicRoughness;
      ctx.eq(p.metallicFactor, 1, 'metallic clamped');
      ctx.eq(p.roughnessFactor, 0, 'roughness clamped');
      ctx.assert(model.warnings.some((t) => /material 1: metallicFactor 1\.5 is outside 0 to 1; clamped/.test(t)), 'metallic warning');
      ctx.assert(model.warnings.some((t) => /material 1: roughnessFactor -0\.25 is outside 0 to 1/.test(t)), 'roughness warning');
      ctx.eq(model.materials[2].pbrMetallicRoughness.metallicFactor, 0.5, 'in-range value untouched');
      ctx.eq(model.warnings.filter((t) => /material 2/.test(t)).length, 0, 'no warning for material 2');
    },
  },
  {
    name: 'gltf: a node listed twice in a scene is used once, with a warning',
    break: 'gltf-scene-duplicates-kept',
    rule: async (ctx) => {
      const w = new GlbWriter();
      w.node({});
      w.node({});
      w.scene([0, 0, 1, 0]);
      const { model } = await loadOk(ctx, w);
      sameValues(ctx, model.scenes[0].nodes, [0, 1], 'scene nodes');
      ctx.assert(model.warnings.some((t) => /scene 0: lists a node more than once; duplicates ignored/.test(t)), 'warning');
      const clean = new GlbWriter();
      clean.node({});
      clean.scene([0]);
      ctx.eq((await loadOk(ctx, clean)).model.warnings.length, 0, 'no warning without duplicates');
    },
  },
  {
    name: 'gltf: POSITION without min and max is warned about, and the bounds are computed from the data',
    break: 'gltf-bounds-not-computed',
    rule: async (ctx) => {
      const w = new GlbWriter();
      const pos = w.accessor(f32(-1, 2, 3, 4, -5, 6, 0, 0, -9), 'VEC3'); // no min/max
      const withBounds = w.accessor(f32(0, 0, 0, 1, 1, 1, 2, 2, 2), 'VEC3', { min: [0, 0, 0], max: [2, 2, 2] });
      w.mesh([{ attributes: { POSITION: pos }, mode: MODES.POINTS }, { attributes: { POSITION: withBounds }, mode: MODES.POINTS }]);
      const bytes = w.build();
      const bare = await loadGlb(bytes); // BIN not read: the bounds cannot be computed yet
      ctx.eq(bare.model.accessors[pos].boundsMissing, true, 'flagged');
      ctx.eq(bare.model.accessors[pos].min, null, 'no min yet');
      ctx.assert(bare.model.warnings.some((t) => new RegExp(`accessor ${pos}: POSITION of mesh 0 primitive 0 has no min/max`).test(t)), `warning: ${bare.model.warnings.join(' | ')}`);
      ctx.eq(bare.model.accessors[withBounds].boundsMissing, false, 'bounds present: not flagged');
      ctx.eq(bare.model.warnings.filter((t) => /has no min\/max/.test(t)).length, 1, 'one warning only');
      const full = await loadGlb(bytes, { readBin: true });
      const a = full.model.accessors[pos];
      ctx.assert(a.min !== null && a.max !== null, 'the bounds were computed');
      sameValues(ctx, a.min, [-1, -5, -9], 'min');
      sameValues(ctx, a.max, [4, 2, 6], 'max');
      ctx.eq(a.boundsMissing, false, 'no longer flagged');
      sameValues(ctx, full.model.accessors[withBounds].max, [2, 2, 2], 'declared bounds untouched');
      ctx.eq(computeMissingBounds(bare.model, full.bin), 1, 'the same call can be made later with the BIN bytes');
    },
  },
  {
    name: 'gltf: a rotation that is not a unit quaternion is normalised, a zero one replaced, with warnings',
    break: 'gltf-quaternion-not-normalised',
    rule: async (ctx) => {
      const w = new GlbWriter();
      w.node({ rotation: [0, 0, 1, 1] });
      w.node({ rotation: [0, 0, 0, 0] });
      w.node({ rotation: [0, 0, Math.SQRT1_2, Math.SQRT1_2] });
      const { model } = await loadOk(ctx, w);
      const q = model.nodes[0].rotation;
      ctx.near(q[2], Math.SQRT1_2, 1e-12, 'z');
      ctx.near(q[3], Math.SQRT1_2, 1e-12, 'w');
      const m = nodeLocalMatrix(model.nodes[0]);
      ctx.near(m[0], 0, 1e-12, 'matrix m0 (rotation by 90 degrees)');
      ctx.near(m[1], 1, 1e-12, 'matrix m1');
      sameValues(ctx, model.nodes[1].rotation, [0, 0, 0, 1], 'zero quaternion becomes no rotation');
      ctx.assert(model.warnings.some((t) => /node 0: rotation is not a unit quaternion/.test(t)), 'warning for node 0');
      ctx.assert(model.warnings.some((t) => /node 1: rotation is all zeros/.test(t)), 'warning for node 1');
      ctx.eq(model.warnings.filter((t) => /node 2/.test(t)).length, 0, 'a unit quaternion within rounding is left alone');
    },
  },
  {
    name: 'gltf: a node skin that does not exist is ignored with a warning',
    break: 'gltf-skin-ref-unchecked',
    rule: async (ctx) => {
      const w = new GlbWriter();
      w.node({ skin: 3 });
      const { model } = await loadOk(ctx, w);
      ctx.eq(model.nodes[0].skin, -1, 'skin');
      ctx.assert(model.warnings.some((t) => /node 0: skin 3 does not exist \(the file has 0 skins\); ignored/.test(t)), 'warning');
    },
  },
  {
    name: 'gltf: normalized JOINTS are accepted with a warning',
    break: 'gltf-normalized-joints-unchecked',
    rule: async (ctx) => {
      const w = new GlbWriter();
      const pos = w.accessor(new Float32Array(9), 'VEC3');
      const joints = w.accessor(new Uint8Array(12), 'VEC4', { normalized: true });
      w.mesh([{ attributes: { POSITION: pos, JOINTS_0: joints } }]);
      const { model } = await loadOk(ctx, w);
      ctx.assert(model.warnings.some((t) => new RegExp(`accessor ${joints}: JOINTS_0 is normalized`).test(t)), `warning: ${model.warnings.join(' | ')}`);
    },
  },
  {
    name: 'gltf: loadGlb does not return the parsed JSON unless asked',
    break: 'gltf-load-keeps-json',
    rule: async (ctx) => {
      const bytes = triangle().w.build();
      const plain = await loadGlb(bytes);
      ctx.eq('json' in plain, false, 'no json in the result');
      ctx.eq('json' in plain.glb, false, 'no json in the glb part either');
      ctx.assert(plain.model.counts.nodes === 1 && plain.glb.bin !== null, 'the model and the BIN range are there');
      const asked = await loadGlb(bytes, { keepJson: true });
      ctx.eq(asked.json.asset.version, '2.0', 'json when asked');
    },
  },
];

// `buildModel` is used directly by tools and later modules; keep it reachable from here.
void buildModel;
