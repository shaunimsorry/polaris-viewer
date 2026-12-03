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

// A GLB writer for tests, built from the public glTF 2.0 specification. It is not
// part of the viewer and shares no code with the reader: a test makes a small
// synthetic file here, the reader reads it, and the test compares.
//
//   const w = new GlbWriter();
//   const pos = w.accessor(new Float32Array([0,0,0, 1,0,0, 0,1,0]), 'VEC3', { min: [0,0,0], max: [1,1,0] });
//   const idx = w.accessor(new Uint16Array([0, 1, 2]), 'SCALAR');
//   const mesh = w.mesh([{ attributes: { POSITION: pos }, indices: idx }]);
//   w.scene([w.node({ mesh })]);
//   const bytes = w.build();                 // Uint8Array holding a complete GLB
//
// `w.json` is the plain JSON object; a test can edit it before `build()` to make a
// deliberately wrong file. Helpers at the end (`assembleGlb`, `patchU32`, `truncate`,
// `layout`) make broken containers.
//
// Data is given as typed arrays, so component types follow from the array class.
// Matrix accessors take data already laid out with columns padded to 4 bytes,
// as the specification requires.

const COMPONENT = new Map([
  [Int8Array, 5120], [Uint8Array, 5121], [Int16Array, 5122],
  [Uint16Array, 5123], [Uint32Array, 5125], [Float32Array, 5126],
]);
const SIZE = { 5120: 1, 5121: 1, 5122: 2, 5123: 2, 5125: 4, 5126: 4 };
const SHAPES = { SCALAR: [1, 1], VEC2: [1, 2], VEC3: [1, 3], VEC4: [1, 4], MAT2: [2, 2], MAT3: [3, 3], MAT4: [4, 4] };

export const MODES = { POINTS: 0, LINES: 1, LINE_LOOP: 2, LINE_STRIP: 3, TRIANGLES: 4, TRIANGLE_STRIP: 5, TRIANGLE_FAN: 6 };

const utf8 = new TextEncoder();

function asBytes(data) {
  if (data instanceof ArrayBuffer) return new Uint8Array(data);
  return new Uint8Array(data.buffer, data.byteOffset, data.byteLength);
}

/** Bytes of one accessor element for `type` and a component of `size` bytes (matrix columns padded to 4). */
export function elementBytes(type, size) {
  const [cols, rows] = SHAPES[type];
  if (cols === 1) return rows * size;
  return cols * Math.ceil((rows * size) / 4) * 4;
}

export class GlbWriter {
  constructor() {
    /** The glTF JSON; edit it freely before `build()`. */
    this.json = { asset: { version: '2.0', generator: 'polaris test writer' } };
    this.parts = [];
    this.length = 0;
  }

  // ---- the BIN chunk

  /** Append bytes to the BIN chunk at an offset that is a multiple of `align`; returns that offset. `skip` adds odd bytes first (to make unaligned data). */
  append(data, { align = 4, skip = 0 } = {}) {
    const pad = (align - (this.length % align)) % align + skip;
    if (pad > 0) { this.parts.push(new Uint8Array(pad)); this.length += pad; }
    const at = this.length;
    const bytes = asBytes(data);
    this.parts.push(bytes);
    this.length += bytes.byteLength;
    return at;
  }

  binBytes() {
    const out = new Uint8Array(this.length);
    let at = 0;
    for (const p of this.parts) { out.set(p, at); at += p.byteLength; }
    return out;
  }

  // ---- buffer views and accessors

  _list(key) { return (this.json[key] ||= []); }

  /** Add `data` as a bufferView of buffer 0; returns its index. */
  bufferView(data, { target, byteStride, align = 4, skip = 0, name, extras } = {}) {
    const byteOffset = this.append(data, { align, skip });
    const view = { buffer: 0, byteOffset, byteLength: asBytes(data).byteLength };
    if (byteStride !== undefined) view.byteStride = byteStride;
    if (target !== undefined) view.target = target;
    if (name !== undefined) view.name = name;
    if (extras !== undefined) view.extras = extras;
    this._list('bufferViews').push(view);
    return this.json.bufferViews.length - 1;
  }

  /**
   * Add an accessor over `data` (a typed array) in a new bufferView; returns its index.
   * opts: normalized, min, max, name, extras, target, align, skip (see `bufferView`),
   * bufferView (use this one instead of making one), byteOffset, count (override).
   */
  accessor(data, type, opts = {}) {
    const componentType = COMPONENT.get(data.constructor);
    if (componentType === undefined) throw new Error('accessor: data must be a typed array of a glTF component type');
    const perElement = elementBytes(type, SIZE[componentType]) / SIZE[componentType];
    const acc = { componentType, count: opts.count !== undefined ? opts.count : data.length / perElement, type };
    if (opts.bufferView !== undefined) acc.bufferView = opts.bufferView;
    else acc.bufferView = this.bufferView(data, { target: opts.target, align: opts.align, skip: opts.skip });
    if (opts.byteOffset !== undefined) acc.byteOffset = opts.byteOffset;
    for (const k of ['normalized', 'min', 'max', 'name', 'extras']) if (opts[k] !== undefined) acc[k] = opts[k];
    this._list('accessors').push(acc);
    return this.json.accessors.length - 1;
  }

  /**
   * Interleave several attributes in one bufferView with a byteStride.
   * attrs: [{ name: 'POSITION', data: Float32Array, type: 'VEC3', normalized? }, ...]; every
   * `data` must hold the same number of elements. Each attribute starts on a 4-byte offset.
   * Returns { attributes: { POSITION: accessorIndex, ... }, bufferView, stride }.
   */
  interleaved(attrs, { target = 34962 } = {}) {
    let stride = 0;
    let count = 0;
    const layoutOf = attrs.map((a, k) => {
      const ct = COMPONENT.get(a.data.constructor);
      const size = elementBytes(a.type, SIZE[ct]);
      const n = a.data.byteLength / size;
      if (k === 0) count = n;
      else if (n !== count) throw new Error('interleaved: every attribute needs the same number of elements');
      const at = stride;
      stride += Math.ceil(size / 4) * 4;
      return { a, ct, size, at };
    });
    const bytes = new Uint8Array(count * stride);
    for (const { a, size, at } of layoutOf) {
      const src = asBytes(a.data);
      for (let e = 0; e < count; e++) bytes.set(src.subarray(e * size, (e + 1) * size), e * stride + at);
    }
    const view = this.bufferView(bytes, { target, byteStride: stride });
    const attributes = {};
    for (const { a, ct, at } of layoutOf) {
      const acc = { bufferView: view, byteOffset: at, componentType: ct, count, type: a.type };
      if (a.normalized) acc.normalized = true;
      if (a.min) acc.min = a.min;
      if (a.max) acc.max = a.max;
      this._list('accessors').push(acc);
      attributes[a.name] = this.json.accessors.length - 1;
    }
    return { attributes, bufferView: view, stride };
  }

  /**
   * A sparse accessor. `base` is the dense typed array underneath (omit it for all zeros; then
   * give `ctor`), `indices` the positions to replace (plain numbers, increasing), `indexArray`
   * the class used to store them (Uint8Array, Uint16Array or Uint32Array), `values` a typed
   * array of the replacement elements. opts: type, count (needed when there is no base), ctor.
   */
  sparseAccessor({ base, ctor, type, count, indices, indexArray = Uint16Array, values, extras, sparseCount }) {
    const Ctor = base ? base.constructor : ctor;
    const componentType = COMPONENT.get(Ctor);
    const perElement = elementBytes(type, SIZE[componentType]) / SIZE[componentType];
    const acc = { componentType, count: count !== undefined ? count : base.length / perElement, type };
    if (base) acc.bufferView = this.bufferView(base);
    const indexView = this.bufferView(new indexArray(indices));
    const valueView = this.bufferView(values);
    acc.sparse = {
      count: sparseCount !== undefined ? sparseCount : indices.length,
      indices: { bufferView: indexView, componentType: COMPONENT.get(indexArray) },
      values: { bufferView: valueView },
    };
    if (extras !== undefined) acc.extras = extras;
    this._list('accessors').push(acc);
    return this.json.accessors.length - 1;
  }

  // ---- everything else: records are pushed as given

  _push(key, record) {
    this._list(key).push(record);
    return this.json[key].length - 1;
  }

  /** @param {object} material a glTF material object, as in the specification */
  material(material = {}) { return this._push('materials', material); }

  /** @param {object[]} primitives glTF primitives: { attributes, indices?, material?, mode?, targets? } */
  mesh(primitives, extra = {}) { return this._push('meshes', { primitives, ...extra }); }

  /** @param {object} node a glTF node: { name?, mesh?, camera?, children?, matrix? | translation? rotation? scale?, extras? } */
  node(node = {}) { return this._push('nodes', node); }

  camera(camera) { return this._push('cameras', camera); }
  sampler(sampler = {}) { return this._push('samplers', sampler); }
  image(image) { return this._push('images', image); }
  texture(texture) { return this._push('textures', texture); }

  /** Add a scene listing `nodes`; the first scene added becomes the default scene. Returns its index. */
  scene(nodes, extra = {}) {
    const i = this._push('scenes', { nodes, ...extra });
    if (this.json.scene === undefined) this.json.scene = i;
    return i;
  }

  extensionsUsed(...names) { this.json.extensionsUsed = [...(this.json.extensionsUsed || []), ...names]; return this; }
  extensionsRequired(...names) { this.json.extensionsRequired = [...(this.json.extensionsRequired || []), ...names]; return this; }

  /**
   * The complete GLB. Buffer 0 is set to the BIN chunk when there is BIN data.
   * opts are passed to `assembleGlb` (to break the container on purpose).
   */
  build(opts = {}) {
    const bin = this.binBytes();
    if (bin.byteLength > 0 && !(this.json.buffers && this.json.buffers.length)) this.json.buffers = [{ byteLength: bin.byteLength }];
    return assembleGlb(this.json, bin.byteLength > 0 ? bin : null, opts);
  }
}

// ------------------------------------------------------------------ container

function u32(n) {
  const b = new Uint8Array(4);
  new DataView(b.buffer).setUint32(0, n >>> 0, true);
  return b;
}

function padded(bytes, fill) {
  const extra = (4 - (bytes.byteLength % 4)) % 4;
  if (extra === 0) return bytes;
  const out = new Uint8Array(bytes.byteLength + extra).fill(fill);
  out.set(bytes);
  return out;
}

/**
 * Join a JSON value (or JSON text) and optional BIN bytes into a GLB.
 * The JSON chunk is padded with spaces and the BIN chunk with zeros to multiples of 4.
 * opts, all for making broken files:
 *   magic, version, length    replace the header fields (length: the declared total)
 *   jsonType, binType         replace the chunk type words
 *   jsonLength, binLength     replace the declared chunk lengths
 *   omitJson                  leave the JSON chunk out (the BIN chunk comes first)
 *   unpaddedJson              do not pad the JSON chunk (its length may not be a multiple of 4)
 *   chunks                    extra chunks [{ type, data }] placed after the JSON chunk and before the BIN chunk
 *   trailing                  bytes appended after the last chunk, not counted in the header length
 */
export function assembleGlb(json, bin, opts = {}) {
  const text = typeof json === 'string' ? json : JSON.stringify(json);
  const jsonRaw = utf8.encode(text);
  const jsonData = opts.unpaddedJson ? jsonRaw : padded(jsonRaw, 0x20);
  const chunks = [];
  const chunk = (type, data, declared) => {
    chunks.push(u32(declared !== undefined ? declared : data.byteLength), u32(type), data);
  };
  if (!opts.omitJson) chunk(opts.jsonType !== undefined ? opts.jsonType : 0x4e4f534a, jsonData, opts.jsonLength);
  for (const c of opts.chunks || []) chunk(c.type, padded(asBytes(c.data), 0), c.length);
  if (bin) chunk(opts.binType !== undefined ? opts.binType : 0x004e4942, padded(asBytes(bin), 0), opts.binLength);
  let total = 12;
  for (const c of chunks) total += c.byteLength;
  const out = [
    u32(opts.magic !== undefined ? opts.magic : 0x46546c67),
    u32(opts.version !== undefined ? opts.version : 2),
    u32(opts.length !== undefined ? opts.length : total),
    ...chunks,
  ];
  if (opts.trailing) out.push(asBytes(opts.trailing));
  const all = new Uint8Array(total + (opts.trailing ? opts.trailing.byteLength : 0));
  let at = 0;
  for (const p of out) { all.set(p, at); at += p.byteLength; }
  return all;
}

/** A copy of `bytes` with the uint32 at `offset` replaced. */
export function patchU32(bytes, offset, value) {
  const out = bytes.slice();
  new DataView(out.buffer).setUint32(offset, value >>> 0, true);
  return out;
}

/** The first `n` bytes of `bytes` (a truncated file). */
export function truncate(bytes, n) {
  return bytes.slice(0, n);
}

/** Where things are in a GLB made by this writer: { jsonHeader, jsonData, jsonLength, binHeader, binData, binLength }. */
export function layout(bytes) {
  const d = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const jsonLength = d.getUint32(12, true);
  const out = { jsonHeader: 12, jsonData: 20, jsonLength, binHeader: -1, binData: -1, binLength: 0 };
  const at = 20 + jsonLength;
  if (at + 8 <= bytes.byteLength) {
    out.binHeader = at;
    out.binData = at + 8;
    out.binLength = d.getUint32(at, true);
  }
  return out;
}
