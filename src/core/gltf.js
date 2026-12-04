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

// The core glTF 2.0 model: the JSON of a GLB (plus the length of its BIN chunk)
// turned into plain, validated data. Written from the public glTF 2.0 specification.
//
//   buildModel(json, { binLength })   validate and build the model (throws GltfError)
//   loadGlb(input, opts)              readGlb + buildModel, with phase timings
//   accessorView(model, i, bin)       zero-copy typed-array view over the BIN, or null
//   readAccessor(model, i, bin)       a dense copy (sparse applied), raw component type
//   readAccessorFloat(model, i, bin)  the same as Float32Array, normalized ints scaled
//   nodeLocalMatrix(node, out)        column-major 4x4 from matrix or translation/rotation/scale
//   sceneRoots(model)                 root nodes of the default scene
//
// Conventions of the model:
//   * Every list is an array of records; every record has its own `index`, a `name`
//     ('' when absent), `extras` and `extensions` (the JSON values, or null).
//   * An absent reference is -1.
//   * Records of the JSON that need no checking are passed through as they are
//     (arrays like accessor min/max are not copied), so `model` shares objects with the JSON.
//   * The model holds no geometry. `bin` bytes are an argument of the data functions.
//   * Files whose `extensionsRequired` names an extension other than `UNDERSTOOD_EXTENSIONS` are refused.
//
// Every refusal is a GltfError whose message names the element and its index, for
// example "accessor 12: byteOffset + size beyond bufferView 3".

import { readGlb } from './glb.js';
import { readBinStreamed, BIN_PART_BYTES } from './binstream.js';
import { isBroken } from './testhooks.js';

export class GltfError extends Error {
  /** @param {string} code a short rule id; `what` and `index` name the element when there is one */
  constructor(code, message, what = null, index = null) {
    super(message);
    this.name = 'GltfError';
    this.code = code;
    this.what = what;
    this.index = index;
  }
}

/** "the file has 1 node", "the file has 3 nodes". */
const has = (n, word) => `the file has ${n} ${n === 1 ? word : /(s|sh|ch|x)$/.test(word) ? `${word}es` : `${word}s`}`;

function bad(code, what, index, msg) {
  throw new GltfError(code, index === null ? `${what}: ${msg}` : `${what} ${index}: ${msg}`, what, index);
}

// ------------------------------------------------------------------ tables

export const COMPONENT_TYPES = {
  5120: { name: 'BYTE', size: 1, Array: Int8Array },
  5121: { name: 'UNSIGNED_BYTE', size: 1, Array: Uint8Array },
  5122: { name: 'SHORT', size: 2, Array: Int16Array },
  5123: { name: 'UNSIGNED_SHORT', size: 2, Array: Uint16Array },
  5125: { name: 'UNSIGNED_INT', size: 4, Array: Uint32Array },
  5126: { name: 'FLOAT', size: 4, Array: Float32Array },
};

const SHAPES = { SCALAR: [1, 1], VEC2: [1, 2], VEC3: [1, 3], VEC4: [1, 4], MAT2: [2, 2], MAT3: [3, 3], MAT4: [4, 4] }; // [columns, rows]

/** Extensions a file may require: they add data that changes no geometry or material (`KHR_lights_punctual`: lights; the start sun reads them, see look.js). */
export const UNDERSTOOD_EXTENSIONS = Object.freeze(['KHR_lights_punctual']);

export const PRIMITIVE_MODES = ['POINTS', 'LINES', 'LINE_LOOP', 'LINE_STRIP', 'TRIANGLES', 'TRIANGLE_STRIP', 'TRIANGLE_FAN'];
const MODE_MIN_COUNT = [1, 2, 2, 2, 3, 3, 3];
const MODE_MULTIPLE = [1, 2, 1, 1, 3, 1, 1];

const EMPTY = Object.freeze([]);
const DEFAULT_T = Object.freeze([0, 0, 0]);
const DEFAULT_R = Object.freeze([0, 0, 0, 1]);
const DEFAULT_S = Object.freeze([1, 1, 1]);

/** Bytes of one accessor element. Matrix columns start on 4-byte boundaries (spec, "Accessor Data Types"). */
function elementBytes(type, size) {
  const [cols, rows] = SHAPES[type];
  if (cols === 1) return rows * size;
  const col = rows * size;
  return cols * (isBroken('gltf-matrix-padding-ignored') ? col : Math.ceil(col / 4) * 4);
}

// ----------------------------------------------------------------- helpers

const isObj = (v) => v !== null && typeof v === 'object' && !Array.isArray(v);

function list(json, key) {
  const v = json[key];
  if (v === undefined) return EMPTY;
  if (!Array.isArray(v)) bad('type', key, null, 'must be an array');
  return v;
}

function item(arr, i, what) {
  const o = arr[i];
  if (!isObj(o)) bad('type', what, i, 'must be an object');
  return o;
}

function uint(o, key, what, i, def) {
  const v = o[key];
  if (v === undefined) return def;
  if (!Number.isInteger(v) || v < 0) bad('type', what, i, `${key} must be a non-negative integer, got ${JSON.stringify(v)}`);
  return v;
}

function num(o, key, what, i, def) {
  const v = o[key];
  if (v === undefined) return def;
  if (typeof v !== 'number' || !Number.isFinite(v)) bad('type', what, i, `${key} must be a number, got ${JSON.stringify(v)}`);
  return v;
}

function str(o, key, what, i, def) {
  const v = o[key];
  if (v === undefined) return def;
  if (typeof v !== 'string') bad('type', what, i, `${key} must be a string`);
  return v;
}

/** An optional index into a list of `count` items named `target`; -1 when absent. */
function ref(o, key, count, what, i, target, brk = null) {
  const v = o[key];
  if (v === undefined) return -1;
  if ((!Number.isInteger(v) || v < 0 || v >= count) && !(brk !== null && isBroken(brk))) {
    bad(`${target}-ref`, what, i, `${key} ${JSON.stringify(v)} does not exist (${has(count, target)})`);
  }
  return v;
}

/** An optional array of exactly `n` finite numbers, each in [lo, hi]. */
function numbers(o, key, n, what, i, def, lo = -Infinity, hi = Infinity) {
  const v = o[key];
  if (v === undefined) return def;
  if (!Array.isArray(v) || v.length !== n) bad('type', what, i, `${key} must be an array of ${n} numbers`);
  for (let k = 0; k < n; k++) {
    const x = v[k];
    if (typeof x !== 'number' || !Number.isFinite(x) || x < lo || x > hi) {
      bad('type', what, i, `${key}[${k}] must be a number${hi !== Infinity ? ` from ${lo} to ${hi}` : ''}, got ${JSON.stringify(x)}`);
    }
  }
  return v;
}

function oneOf(v, allowed, what, i, key) {
  if (!allowed.includes(v) && !isBroken('gltf-skip-enum-check')) bad('enum', what, i, `${key} ${JSON.stringify(v)} is not one of ${allowed.join(', ')}`);
  return v;
}

const BASE64 = new Int8Array(128).fill(-1);
for (let c = 0; c < 64; c++) BASE64['ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/'.charCodeAt(c)] = c;

/** The bytes of a `data:...;base64,` URI. Anything else is refused. */
function decodeDataUri(uri, i) {
  const comma = uri.indexOf(',');
  if (comma < 0 || !uri.slice(5, comma).split(';').includes('base64')) {
    bad('buffer-uri', 'buffer', i, 'has a data URI that is not base64; only base64 data URIs can be read');
  }
  const out = new Uint8Array(Math.floor(((uri.length - comma - 1) * 3) / 4));
  let acc = 0;
  let bits = 0;
  let n = 0;
  for (let k = comma + 1; k < uri.length; k++) {
    const code = uri.charCodeAt(k);
    if (code === 61) break; // '=' padding
    if (code === 10 || code === 13 || code === 32) continue;
    const v = code < 128 ? BASE64[code] : -1;
    if (v < 0) bad('buffer-uri', 'buffer', i, `data URI is not valid base64 (bad character at ${k - comma - 1})`);
    acc = (acc << 6) | v;
    bits += 6;
    if (bits >= 8) { bits -= 8; out[n++] = (acc >> bits) & 255; }
  }
  return out.subarray(0, n);
}

/** At most this many warnings are kept; the rest are counted in a last line. */
const MAX_WARNINGS = 100;

// ------------------------------------------------------------------- build

/**
 * Validate the glTF JSON and build the model.
 * @param {object} json the parsed JSON chunk
 * @param {{ binLength?: number }} [opts] length of the BIN chunk; leave out when the file has none
 * @returns {object} the model (see the top of this file)
 */
export function buildModel(json, opts = {}) {
  if (!isObj(json)) bad('json', 'glTF', null, 'the JSON root must be an object');
  const binLength = opts.binLength;
  const dropExtras = isBroken('gltf-drops-extras');
  const metallicDefault = isBroken('gltf-metallic-default-zero') ? 0 : 1;
  const extrasOf = (o) => (o.extras === undefined || dropExtras ? null : o.extras);
  const extOf = (o) => (o.extensions === undefined ? null : o.extensions);

  // ---- asset and extensions
  const rawAsset = json.asset;
  if (!isObj(rawAsset)) bad('asset', 'asset', null, 'missing (every glTF file must have an asset object)');
  const version = rawAsset.version;
  if ((typeof version !== 'string' || !/^2\.\d+$/.test(version)) && !isBroken('gltf-skip-asset-version-check')) {
    bad('asset-version', 'asset', null, `version ${JSON.stringify(version)} is not a glTF 2.x version`);
  }
  if (typeof rawAsset.minVersion === 'string') {
    const m = /^(\d+)\.(\d+)$/.exec(rawAsset.minVersion);
    if (m && (Number(m[1]) > 2 || (Number(m[1]) === 2 && Number(m[2]) > 0)) && !isBroken('gltf-skip-asset-version-check')) {
      bad('asset-version', 'asset', null, `minVersion ${rawAsset.minVersion} needs a newer reader than glTF 2.0`);
    }
  }
  const asset = {
    version: typeof version === 'string' ? version : '',
    minVersion: typeof rawAsset.minVersion === 'string' ? rawAsset.minVersion : '',
    generator: typeof rawAsset.generator === 'string' ? rawAsset.generator : '',
    copyright: typeof rawAsset.copyright === 'string' ? rawAsset.copyright : '',
    extras: extrasOf(rawAsset),
    extensions: extOf(rawAsset),
  };
  const extensionsUsed = stringList(json.extensionsUsed, 'extensionsUsed');
  const extensionsRequired = stringList(json.extensionsRequired, 'extensionsRequired');
  // an extension that only adds data the viewer reads on the side (a light) is understood: a file may require it
  const missing = extensionsRequired.filter((name) => !UNDERSTOOD_EXTENSIONS.includes(name) || isBroken('gltf-lights-extension-unknown')); // planted break: the lights extension is not known
  if (missing.length > 0 && !isBroken('gltf-ignores-required-extensions')) {
    bad('extensions-required', 'extensionsRequired', null,
      `this file requires ${missing.join(', ')}, which this viewer cannot read, so it cannot be opened`);
  }

  const warnings = [];
  let warningTotal = 0;
  const warn = (msg) => { warningTotal++; if (warnings.length < MAX_WARNINGS) warnings.push(msg); };

  // ---- buffers
  const rawBuffers = list(json, 'buffers');
  const buffers = new Array(rawBuffers.length);
  for (let i = 0; i < buffers.length; i++) {
    const b = item(rawBuffers, i, 'buffer');
    const byteLength = uint(b, 'byteLength', 'buffer', i, -1);
    if (byteLength < 1) bad('buffer-length', 'buffer', i, 'byteLength must be a positive integer');
    const uri = str(b, 'uri', 'buffer', i, null);
    const glb = uri === null; // the BIN chunk of the GLB
    let data = null; // the decoded bytes of a data: URI
    let external = false; // a uri that is a file or address: not loaded (single GLB files only)
    if (glb) {
      if (i !== 0 && !isBroken('gltf-skip-buffer-uri-check')) bad('buffer-uri', 'buffer', i, 'has no uri, but only buffer 0 can be the BIN chunk of a GLB');
      if (binLength === undefined && !isBroken('gltf-skip-buffer-bin-check')) bad('buffer-bin', 'buffer', i, 'has no uri, but the file has no BIN chunk');
      if (byteLength > binLength && !isBroken('gltf-skip-bin-length-check')) {
        bad('buffer-bin', 'buffer', i, `byteLength ${byteLength} is more than the BIN chunk (${binLength} bytes)`);
      }
    } else if (uri.startsWith('data:') && !isBroken('gltf-data-uri-ignored')) {
      data = decodeDataUri(uri, i);
      if (data.byteLength < byteLength) bad('buffer-uri', 'buffer', i, `data URI holds ${data.byteLength} bytes but byteLength says ${byteLength}`);
    } else {
      external = true;
      warn(`buffer ${i}: uri ${JSON.stringify(uri.length > 60 ? `${uri.slice(0, 57)}...` : uri)} is not loaded (only single GLB files are opened); geometry in it is refused`);
    }
    buffers[i] = {
      index: i, name: str(b, 'name', 'buffer', i, ''), byteLength,
      uri: data ? uri.slice(0, uri.indexOf(',') + 1) : uri, // a data URI is kept short: the bytes are in `data`
      glb, data, external, extras: extrasOf(b), extensions: extOf(b),
    };
  }

  // ---- bufferViews
  const rawViews = list(json, 'bufferViews');
  const bufferViews = new Array(rawViews.length);
  for (let i = 0; i < bufferViews.length; i++) {
    const v = item(rawViews, i, 'bufferView');
    const buffer = ref(v, 'buffer', buffers.length, 'bufferView', i, 'buffer');
    if (buffer < 0) bad('type', 'bufferView', i, 'buffer is required');
    const byteOffset = uint(v, 'byteOffset', 'bufferView', i, 0);
    const byteLength = uint(v, 'byteLength', 'bufferView', i, -1);
    if (byteLength < 1) bad('bufferview-length', 'bufferView', i, 'byteLength must be a positive integer');
    if (byteOffset + byteLength > buffers[buffer].byteLength && !isBroken('gltf-skip-bufferview-bounds-check')) {
      bad('bufferview-bounds', 'bufferView', i, `byteOffset + byteLength (${byteOffset + byteLength}) beyond buffer ${buffer} (${buffers[buffer].byteLength} bytes)`);
    }
    const stride = uint(v, 'byteStride', 'bufferView', i, 0);
    if (stride !== 0 && (stride < 4 || stride > 252 || stride % 4 !== 0) && !isBroken('gltf-skip-stride-check')) {
      bad('bufferview-stride', 'bufferView', i, `byteStride ${stride} must be a multiple of 4 from 4 to 252`);
    }
    const target = uint(v, 'target', 'bufferView', i, 0);
    if (target !== 0 && target !== 34962 && target !== 34963 && !isBroken('gltf-skip-enum-check')) bad('enum', 'bufferView', i, `target ${target} is not 34962 or 34963`);
    bufferViews[i] = {
      index: i, name: str(v, 'name', 'bufferView', i, ''), buffer, byteOffset, byteLength,
      byteStride: stride === 0 ? -1 : stride, target: target === 0 ? -1 : target,
      extras: extrasOf(v), extensions: extOf(v),
    };
  }

  // ---- accessors
  const rawAccessors = list(json, 'accessors');
  const accessors = new Array(rawAccessors.length);
  let unaligned = 0;
  for (let i = 0; i < accessors.length; i++) {
    const a = item(rawAccessors, i, 'accessor');
    const componentType = a.componentType;
    // Integers only, own properties only: "5121" and "toString" are not component types.
    let comp = typeof componentType === 'number' && Object.prototype.hasOwnProperty.call(COMPONENT_TYPES, componentType)
      ? COMPONENT_TYPES[componentType] : undefined;
    if (comp === undefined) {
      if (!isBroken('gltf-skip-component-type-check')) {
        bad('accessor-component-type', 'accessor', i, `componentType ${JSON.stringify(componentType)} must be one of the integers 5120, 5121, 5122, 5123, 5125, 5126`);
      }
      comp = COMPONENT_TYPES[5126]; // only reached with the planted break
    }
    let type = a.type;
    if (typeof type !== 'string' || !Object.prototype.hasOwnProperty.call(SHAPES, type)) {
      if (!isBroken('gltf-skip-accessor-type-check')) {
        bad('accessor-type', 'accessor', i, `type ${JSON.stringify(type)} is not one of ${Object.keys(SHAPES).join(', ')}`);
      }
      type = 'SCALAR'; // only reached with the planted break
    }
    const count = uint(a, 'count', 'accessor', i, 0);
    if (count < 1 && !isBroken('gltf-skip-count-check')) bad('accessor-count', 'accessor', i, 'count must be a positive integer');
    const normalized = a.normalized === true;
    if (a.normalized !== undefined && typeof a.normalized !== 'boolean') bad('type', 'accessor', i, 'normalized must be true or false');
    if (normalized && (componentType === 5126 || componentType === 5125) && !isBroken('gltf-skip-normalized-check')) {
      bad('accessor-normalized', 'accessor', i, `normalized cannot be used with ${comp.name}`);
    }
    const size = comp.size;
    const shape = SHAPES[type];
    const numComponents = shape[0] * shape[1];
    const elementSize = elementBytes(type, size);
    const bufferView = ref(a, 'bufferView', bufferViews.length, 'accessor', i, 'bufferView');
    const byteOffset = uint(a, 'byteOffset', 'accessor', i, 0);
    let bufferOffset = 0;
    let byteStride = elementSize;
    let aligned = true;
    if (bufferView >= 0) {
      const view = bufferViews[bufferView];
      if (view.byteStride !== -1) {
        if (view.byteStride < elementSize && !isBroken('gltf-skip-element-stride-check')) {
          bad('accessor-stride', 'accessor', i, `element size ${elementSize} is more than byteStride ${view.byteStride} of bufferView ${bufferView}`);
        }
        byteStride = view.byteStride;
      }
      const extent = (count - 1) * byteStride + elementSize;
      if (byteOffset + extent > view.byteLength && !isBroken('gltf-skip-accessor-bounds-check')) {
        bad('accessor-bounds', 'accessor', i, `byteOffset + size (${byteOffset + extent}) beyond bufferView ${bufferView} (${view.byteLength} bytes)`);
      }
      bufferOffset = view.byteOffset + byteOffset;
      aligned = bufferOffset % size === 0 && byteStride % size === 0;
      if (!aligned) unaligned++;
    }
    const min = a.min === undefined ? null : checkBound(a.min, numComponents, 'min', i);
    const max = a.max === undefined ? null : checkBound(a.max, numComponents, 'max', i);

    let sparse = null;
    if (a.sparse !== undefined) {
      const s = a.sparse;
      if (!isObj(s)) bad('type', 'accessor', i, 'sparse must be an object');
      const sc = uint(s, 'count', 'accessor', i, 0);
      if ((sc < 1 || sc > count) && !isBroken('gltf-skip-sparse-bounds-check')) {
        bad('sparse-count', 'accessor', i, `sparse count ${sc} must be from 1 to the accessor count (${count})`);
      }
      const si = s.indices;
      const sv = s.values;
      if (!isObj(si) || !isObj(sv)) bad('type', 'accessor', i, 'sparse needs indices and values objects');
      const iView = ref(si, 'bufferView', bufferViews.length, 'accessor', i, 'bufferView');
      const vView = ref(sv, 'bufferView', bufferViews.length, 'accessor', i, 'bufferView');
      if (iView < 0 || vView < 0) bad('type', 'accessor', i, 'sparse indices and values each need a bufferView');
      const iType = si.componentType;
      if (iType !== 5121 && iType !== 5123 && iType !== 5125) {
        bad('sparse-index-type', 'accessor', i, `sparse index componentType ${JSON.stringify(iType)} must be 5121, 5123 or 5125`);
      }
      const iOff = uint(si, 'byteOffset', 'accessor', i, 0);
      const vOff = uint(sv, 'byteOffset', 'accessor', i, 0);
      const iBytes = sc * COMPONENT_TYPES[iType].size;
      const vBytes = sc * elementSize;
      if (iOff + iBytes > bufferViews[iView].byteLength && !isBroken('gltf-skip-sparse-bounds-check')) {
        bad('sparse-bounds', 'accessor', i, `sparse indices (byteOffset + size = ${iOff + iBytes}) beyond bufferView ${iView} (${bufferViews[iView].byteLength} bytes)`);
      }
      if (vOff + vBytes > bufferViews[vView].byteLength && !isBroken('gltf-skip-sparse-bounds-check')) {
        bad('sparse-bounds', 'accessor', i, `sparse values (byteOffset + size = ${vOff + vBytes}) beyond bufferView ${vView} (${bufferViews[vView].byteLength} bytes)`);
      }
      sparse = {
        count: sc,
        indices: { bufferView: iView, byteOffset: iOff, componentType: iType, bufferOffset: bufferViews[iView].byteOffset + iOff },
        values: { bufferView: vView, byteOffset: vOff, bufferOffset: bufferViews[vView].byteOffset + vOff },
      };
    }

    accessors[i] = {
      index: i, name: str(a, 'name', 'accessor', i, ''),
      bufferView, byteOffset, componentType, componentSize: size, normalized, count, type, numComponents,
      elementSize, byteStride, bufferOffset, byteLength: (count - 1) * byteStride + elementSize, aligned,
      min, max, boundsMissing: false, sparse, extras: extrasOf(a), extensions: extOf(a),
    };
  }
  if (unaligned > 0) warn(`${unaligned} accessor(s) are not aligned to their component size; they are read by copying`);

  // ---- samplers, images, textures
  const rawSamplers = list(json, 'samplers');
  const samplers = new Array(rawSamplers.length);
  for (let i = 0; i < samplers.length; i++) {
    const s = item(rawSamplers, i, 'sampler');
    const mag = uint(s, 'magFilter', 'sampler', i, 0);
    const min = uint(s, 'minFilter', 'sampler', i, 0);
    if (mag !== 0) oneOf(mag, [9728, 9729], 'sampler', i, 'magFilter');
    if (min !== 0) oneOf(min, [9728, 9729, 9984, 9985, 9986, 9987], 'sampler', i, 'minFilter');
    const wrapS = oneOf(uint(s, 'wrapS', 'sampler', i, 10497), [33071, 33648, 10497], 'sampler', i, 'wrapS');
    const wrapT = oneOf(uint(s, 'wrapT', 'sampler', i, 10497), [33071, 33648, 10497], 'sampler', i, 'wrapT');
    samplers[i] = { index: i, name: str(s, 'name', 'sampler', i, ''), magFilter: mag === 0 ? -1 : mag, minFilter: min === 0 ? -1 : min, wrapS, wrapT, extras: extrasOf(s), extensions: extOf(s) };
  }

  const rawImages = list(json, 'images');
  const images = new Array(rawImages.length);
  for (let i = 0; i < images.length; i++) {
    const m = item(rawImages, i, 'image');
    const uri = str(m, 'uri', 'image', i, null);
    const bufferView = ref(m, 'bufferView', bufferViews.length, 'image', i, 'bufferView');
    const mimeType = str(m, 'mimeType', 'image', i, '');
    if ((uri === null) === (bufferView < 0) && !isBroken('gltf-skip-image-check')) {
      bad('image-source', 'image', i, 'needs exactly one of uri and bufferView');
    }
    if (bufferView >= 0 && mimeType === '' && !isBroken('gltf-skip-image-check')) bad('image-source', 'image', i, 'a bufferView image needs a mimeType');
    images[i] = { index: i, name: str(m, 'name', 'image', i, ''), uri, mimeType, bufferView, extras: extrasOf(m), extensions: extOf(m) };
  }

  const rawTextures = list(json, 'textures');
  const textures = new Array(rawTextures.length);
  for (let i = 0; i < textures.length; i++) {
    const t = item(rawTextures, i, 'texture');
    textures[i] = {
      index: i, name: str(t, 'name', 'texture', i, ''),
      sampler: ref(t, 'sampler', samplers.length, 'texture', i, 'sampler', 'gltf-skip-texture-link-check'),
      source: ref(t, 'source', images.length, 'texture', i, 'image', 'gltf-skip-texture-link-check'),
      extras: extrasOf(t), extensions: extOf(t),
    };
  }

  // ---- materials
  const rawMaterials = list(json, 'materials');
  const materials = new Array(rawMaterials.length);
  const texInfo = (t, field, i, withScale) => {
    if (t === undefined) return null;
    if (!isObj(t)) bad('type', 'material', i, `${field} must be an object`);
    const index = t.index;
    if ((!Number.isInteger(index) || index < 0 || index >= textures.length) && !isBroken('gltf-skip-texture-ref-check')) {
      bad('texture-ref', 'material', i, `${field}.index ${JSON.stringify(index)} does not exist (${has(textures.length, 'texture')})`);
    }
    const out = { index, texCoord: uint(t, 'texCoord', 'material', i, 0), extras: extrasOf(t), extensions: extOf(t) };
    if (withScale === 'scale') out.scale = num(t, 'scale', 'material', i, 1);
    else if (withScale === 'strength') out.strength = num(t, 'strength', 'material', i, 1);
    return out;
  };
  for (let i = 0; i < materials.length; i++) {
    const m = item(rawMaterials, i, 'material');
    const pbrRaw = m.pbrMetallicRoughness === undefined ? {} : m.pbrMetallicRoughness;
    if (!isObj(pbrRaw)) bad('type', 'material', i, 'pbrMetallicRoughness must be an object');
    const alphaMode = str(m, 'alphaMode', 'material', i, 'OPAQUE');
    if (!['OPAQUE', 'MASK', 'BLEND'].includes(alphaMode) && !isBroken('gltf-skip-alpha-mode-check')) {
      bad('enum', 'material', i, `alphaMode ${JSON.stringify(alphaMode)} is not OPAQUE, MASK or BLEND`);
    }
    const doubleSided = m.doubleSided === undefined ? false : m.doubleSided;
    if (typeof doubleSided !== 'boolean') bad('type', 'material', i, 'doubleSided must be true or false');
    const alphaCutoff = num(m, 'alphaCutoff', 'material', i, 0.5);
    if (alphaCutoff < 0 && !isBroken('gltf-skip-alpha-cutoff-check')) bad('type', 'material', i, 'alphaCutoff must not be negative');
    const unit = (key, def) => {
      const v = num(pbrRaw, key, 'material', i, def);
      if ((v < 0 || v > 1) && !isBroken('gltf-factor-range-unchecked')) {
        warn(`material ${i}: ${key} ${v} is outside 0 to 1; clamped`);
        return v < 0 ? 0 : 1;
      }
      return v;
    };
    materials[i] = {
      index: i, name: str(m, 'name', 'material', i, ''),
      pbrMetallicRoughness: {
        baseColorFactor: numbers(pbrRaw, 'baseColorFactor', 4, 'material', i, [1, 1, 1, 1], 0, 1),
        baseColorTexture: texInfo(pbrRaw.baseColorTexture, 'baseColorTexture', i, null),
        metallicFactor: unit('metallicFactor', metallicDefault),
        roughnessFactor: unit('roughnessFactor', 1),
        metallicRoughnessTexture: texInfo(pbrRaw.metallicRoughnessTexture, 'metallicRoughnessTexture', i, null),
        extras: extrasOf(pbrRaw),
        extensions: extOf(pbrRaw),
      },
      normalTexture: texInfo(m.normalTexture, 'normalTexture', i, 'scale'),
      occlusionTexture: texInfo(m.occlusionTexture, 'occlusionTexture', i, 'strength'),
      emissiveTexture: texInfo(m.emissiveTexture, 'emissiveTexture', i, null),
      emissiveFactor: numbers(m, 'emissiveFactor', 3, 'material', i, [0, 0, 0], 0, 1),
      alphaMode, alphaCutoff, doubleSided,
      extras: extrasOf(m), extensions: extOf(m),
    };
  }

  // ---- meshes and primitives
  const attributeUsers = new Map(); // bufferView -> accessors used as vertex attributes (only views without a byteStride)
  const env = { accessors, bufferViews, buffers, materialCount: materials.length, extrasOf, extOf, warn, attributeUsers };
  const rawMeshes = list(json, 'meshes');
  const meshes = new Array(rawMeshes.length);
  let primitiveCount = 0;
  for (let i = 0; i < meshes.length; i++) {
    const m = item(rawMeshes, i, 'mesh');
    const rawPrims = m.primitives;
    if (!Array.isArray(rawPrims) || (rawPrims.length === 0 && !isBroken('gltf-skip-primitives-check'))) bad('mesh-primitives', 'mesh', i, 'primitives must be a non-empty array');
    const prims = new Array(rawPrims.length);
    for (let k = 0; k < prims.length; k++) {
      prims[k] = buildPrimitive(rawPrims[k], i, k, env);
    }
    primitiveCount += prims.length;
    meshes[i] = {
      index: i, name: str(m, 'name', 'mesh', i, ''), primitives: prims,
      weights: m.weights === undefined ? null : m.weights, extras: extrasOf(m), extensions: extOf(m),
    };
  }

  // Two or more attribute accessors in one bufferView need a byteStride there (the specification says so).
  // Without one they are still read, each tightly packed with its own element size as the stride.
  for (const [view, users] of attributeUsers) {
    if (users.size < 2 || isBroken('gltf-shared-view-stride-warning-skipped')) continue;
    const ids = [...users].slice(0, 4).join(', ');
    warn(`bufferView ${view} has no byteStride but is used by ${users.size} vertex attribute accessors (${ids}${users.size > 4 ? ', ...' : ''}); the specification requires a byteStride there. Each accessor is read tightly packed, with its element size as the stride`);
  }

  // ---- cameras
  const rawCameras = list(json, 'cameras');
  const cameras = new Array(rawCameras.length);
  for (let i = 0; i < cameras.length; i++) {
    const c = item(rawCameras, i, 'camera');
    const type = c.type;
    let perspective = null;
    let orthographic = null;
    if (type === 'perspective') {
      const p = c.perspective;
      if (!isObj(p)) bad('camera', 'camera', i, 'type perspective needs a perspective object');
      const yfov = num(p, 'yfov', 'camera', i, NaN);
      const znear = num(p, 'znear', 'camera', i, NaN);
      const zfar = num(p, 'zfar', 'camera', i, null);
      const aspectRatio = num(p, 'aspectRatio', 'camera', i, null);
      if (!(yfov > 0) && !isBroken('gltf-skip-camera-check')) bad('camera', 'camera', i, `yfov must be greater than 0, got ${yfov}`);
      if (!(znear > 0) && !isBroken('gltf-skip-camera-check')) bad('camera', 'camera', i, `znear must be greater than 0, got ${znear}`);
      if (zfar !== null && !(zfar > znear) && !isBroken('gltf-skip-camera-check')) bad('camera', 'camera', i, `zfar ${zfar} must be greater than znear ${znear}`);
      if (aspectRatio !== null && !(aspectRatio > 0) && !isBroken('gltf-skip-aspect-ratio-check')) bad('camera', 'camera', i, 'aspectRatio must be greater than 0');
      perspective = { yfov, znear, zfar, aspectRatio, extras: extrasOf(p), extensions: extOf(p) };
    } else if (type === 'orthographic') {
      const o = c.orthographic;
      if (!isObj(o)) bad('camera', 'camera', i, 'type orthographic needs an orthographic object');
      const xmag = num(o, 'xmag', 'camera', i, NaN);
      const ymag = num(o, 'ymag', 'camera', i, NaN);
      const znear = num(o, 'znear', 'camera', i, NaN);
      const zfar = num(o, 'zfar', 'camera', i, NaN);
      if (!(xmag !== 0 && ymag !== 0 && Number.isFinite(xmag + ymag)) && !isBroken('gltf-skip-camera-check')) bad('camera', 'camera', i, 'xmag and ymag must be numbers other than 0');
      if (!(znear >= 0) && !isBroken('gltf-skip-camera-check')) bad('camera', 'camera', i, `znear must be 0 or more, got ${znear}`);
      if (!(zfar > znear) && !isBroken('gltf-skip-camera-check')) bad('camera', 'camera', i, `zfar ${zfar} must be greater than znear ${znear}`);
      orthographic = { xmag, ymag, znear, zfar, extras: extrasOf(o), extensions: extOf(o) };
    } else if (!isBroken('gltf-skip-camera-check')) {
      bad('camera', 'camera', i, `type ${JSON.stringify(type)} is not perspective or orthographic`);
    }
    cameras[i] = { index: i, name: str(c, 'name', 'camera', i, ''), type, perspective, orthographic, extras: extrasOf(c), extensions: extOf(c) };
  }

  // ---- nodes
  const rawNodes = list(json, 'nodes');
  const rawSkins = list(json, 'skins');
  const nodes = new Array(rawNodes.length);
  for (let i = 0; i < nodes.length; i++) {
    const n = item(rawNodes, i, 'node');
    const hasMatrix = n.matrix !== undefined;
    if (hasMatrix && (n.translation !== undefined || n.rotation !== undefined || n.scale !== undefined) && !isBroken('gltf-skip-matrix-trs-check')) {
      bad('node-matrix', 'node', i, 'has a matrix and also translation, rotation or scale; use one or the other');
    }
    let children = EMPTY;
    if (n.children !== undefined) {
      if (!Array.isArray(n.children)) bad('type', 'node', i, 'children must be an array');
      children = n.children;
      for (let k = 0; k < children.length; k++) {
        const c = children[k];
        if ((!Number.isInteger(c) || c < 0 || c >= nodes.length) && !isBroken('gltf-skip-child-ref-check')) {
          bad('node-ref', 'node', i, `child ${JSON.stringify(c)} does not exist (${has(nodes.length, 'node')})`);
        }
      }
    }
    let skin = uint(n, 'skin', 'node', i, -1);
    if (skin >= rawSkins.length && !isBroken('gltf-skin-ref-unchecked')) {
      warn(`node ${i}: skin ${skin} does not exist (${has(rawSkins.length, 'skin')}); ignored`);
      skin = -1;
    }
    let rotation = numbers(n, 'rotation', 4, 'node', i, DEFAULT_R);
    if (rotation !== DEFAULT_R) {
      const len2 = rotation[0] * rotation[0] + rotation[1] * rotation[1] + rotation[2] * rotation[2] + rotation[3] * rotation[3];
      if (Math.abs(len2 - 1) > 2e-4 && !isBroken('gltf-quaternion-not-normalised')) {
        if (len2 < 1e-24) {
          warn(`node ${i}: rotation is all zeros; replaced by no rotation`);
          rotation = DEFAULT_R;
        } else {
          const inv = 1 / Math.sqrt(len2);
          warn(`node ${i}: rotation is not a unit quaternion (length ${Math.sqrt(len2)}); normalised`);
          rotation = [rotation[0] * inv, rotation[1] * inv, rotation[2] * inv, rotation[3] * inv];
        }
      }
    }
    nodes[i] = {
      index: i, name: str(n, 'name', 'node', i, ''),
      children, parent: -1,
      mesh: ref(n, 'mesh', meshes.length, 'node', i, 'mesh', 'gltf-skip-mesh-ref-check'),
      camera: ref(n, 'camera', cameras.length, 'node', i, 'camera'),
      skin,
      matrix: hasMatrix ? numbers(n, 'matrix', 16, 'node', i, null) : null,
      translation: numbers(n, 'translation', 3, 'node', i, DEFAULT_T),
      rotation,
      scale: numbers(n, 'scale', 3, 'node', i, DEFAULT_S),
      weights: n.weights === undefined ? null : n.weights,
      extras: extrasOf(n), extensions: extOf(n),
    };
  }
  // parents, then a check that no node is its own ancestor
  for (let i = 0; i < nodes.length; i++) {
    const kids = nodes[i].children;
    for (let k = 0; k < kids.length; k++) {
      const c = kids[k];
      if (c < 0 || c >= nodes.length) continue; // only reachable when the range check is broken
      if (nodes[c].parent !== -1 && !isBroken('gltf-skip-parent-check')) {
        bad('node-parent', 'node', c, `has more than one parent (nodes ${nodes[c].parent} and ${i})`);
      }
      nodes[c].parent = i;
    }
  }
  const roots = [];
  for (let i = 0; i < nodes.length; i++) if (nodes[i].parent === -1) roots.push(i);
  {
    const seen = new Uint8Array(nodes.length);
    const stack = roots.slice();
    let visited = 0;
    while (stack.length) {
      const at = stack.pop();
      if (seen[at]) continue;
      seen[at] = 1;
      visited++;
      const kids = nodes[at].children;
      for (let k = 0; k < kids.length; k++) if (kids[k] >= 0 && kids[k] < nodes.length && !seen[kids[k]]) stack.push(kids[k]);
    }
    if (visited < nodes.length && !isBroken('gltf-skip-cycle-check')) {
      let first = 0;
      while (seen[first]) first++;
      bad('node-cycle', 'node', first, 'is part of a cycle: a node cannot be its own ancestor');
    }
  }

  // ---- scenes
  const rawScenes = list(json, 'scenes');
  const scenes = new Array(rawScenes.length);
  for (let i = 0; i < scenes.length; i++) {
    const s = item(rawScenes, i, 'scene');
    let sceneNodes = EMPTY;
    if (s.nodes !== undefined) {
      if (!Array.isArray(s.nodes)) bad('type', 'scene', i, 'nodes must be an array');
      sceneNodes = s.nodes;
      const seenRoots = new Set();
      let duplicates = false;
      for (const n of sceneNodes) {
        if ((!Number.isInteger(n) || n < 0 || n >= nodes.length) && !isBroken('gltf-skip-scene-node-ref-check')) {
          bad('node-ref', 'scene', i, `node ${JSON.stringify(n)} does not exist (${has(nodes.length, 'node')})`);
        }
        if (nodes[n] !== undefined && nodes[n].parent !== -1 && !isBroken('gltf-skip-scene-root-check')) {
          bad('scene-root', 'scene', i, `node ${n} is listed as a root but is a child of node ${nodes[n].parent}`);
        }
        if (seenRoots.has(n)) duplicates = true;
        seenRoots.add(n);
      }
      if (duplicates && !isBroken('gltf-scene-duplicates-kept')) {
        warn(`scene ${i}: lists a node more than once; duplicates ignored`);
        sceneNodes = [...seenRoots];
      }
    }
    scenes[i] = { index: i, name: str(s, 'name', 'scene', i, ''), nodes: sceneNodes, extras: extrasOf(s), extensions: extOf(s) };
  }
  let scene = -1;
  if (json.scene !== undefined) {
    if (!Number.isInteger(json.scene) || json.scene < 0 || json.scene >= scenes.length) {
      bad('scene-ref', 'scene', null, `default scene ${JSON.stringify(json.scene)} does not exist (${has(scenes.length, 'scene')})`);
    }
    scene = json.scene;
  }

  if (warningTotal > warnings.length) warnings.push(`... and ${warningTotal - warnings.length} more warnings`);

  return {
    asset,
    extensionsUsed,
    extensionsRequired,
    extras: extrasOf(json),
    extensions: extOf(json),
    binLength: binLength === undefined ? -1 : binLength,
    buffers, bufferViews, accessors, meshes, nodes, scenes, scene, roots, cameras,
    materials, textures, samplers, images,
    skins: rawSkins, // passed through, not checked
    animations: list(json, 'animations'), // passed through, not checked
    warnings,
    counts: {
      buffers: buffers.length, bufferViews: bufferViews.length, accessors: accessors.length,
      meshes: meshes.length, primitives: primitiveCount, nodes: nodes.length, scenes: scenes.length,
      cameras: cameras.length, materials: materials.length, textures: textures.length,
      samplers: samplers.length, images: images.length,
    },
  };
}

function stringList(v, key) {
  if (v === undefined) return EMPTY;
  if (!Array.isArray(v) || v.some((s) => typeof s !== 'string')) bad('type', key, null, 'must be an array of strings');
  return v;
}

function checkBound(v, n, key, i) {
  if (!Array.isArray(v) || v.length !== n) bad('accessor-minmax', 'accessor', i, `${key} must have one number per component (${n})`);
  for (let k = 0; k < n; k++) if (typeof v[k] !== 'number' || !Number.isFinite(v[k])) bad('accessor-minmax', 'accessor', i, `${key}[${k}] must be a number`);
  return v;
}

// What each attribute semantic must be: its accessor types, whether normalized unsigned
// byte/short is allowed, and (morph targets only) normalized signed byte/short too.
function checkSemantic(name, acc, inTarget) {
  let types = null;
  let norm = false;
  let ints = false;
  if (name === 'POSITION' || name === 'NORMAL') types = ['VEC3'];
  else if (name === 'TANGENT') types = [inTarget ? 'VEC3' : 'VEC4'];
  else if (name.startsWith('TEXCOORD_')) { types = ['VEC2']; norm = true; }
  else if (name.startsWith('COLOR_')) { types = ['VEC3', 'VEC4']; norm = true; }
  else if (name.startsWith('JOINTS_')) { types = ['VEC4']; ints = true; }
  else if (name.startsWith('WEIGHTS_')) { types = ['VEC4']; norm = true; }
  else return null; // application-specific attribute: no rule
  const ct = acc.componentType;
  const okType = types.includes(acc.type);
  // Morph-target displacements of TEXCOORD_n and COLOR_n may be normalized signed byte or short.
  const signedOk = inTarget && !isBroken('gltf-target-signed-normalized-refused');
  const normInt = norm && acc.normalized && (ct === 5121 || ct === 5123 || (signedOk && (ct === 5120 || ct === 5122)));
  const okComp = (ct === 5126 && !ints) || normInt || (ints && (ct === 5121 || ct === 5123));
  if (okType && okComp) return null;
  const want = ints ? 'unsigned byte or short' : norm ? `float or normalized ${inTarget ? 'signed or unsigned' : 'unsigned'} byte or short` : 'float';
  return `${name} accessor ${acc.index} must be ${types.join(' or ')} of ${want}, not ${acc.type} of ${COMPONENT_TYPES[ct].name}${acc.normalized ? ' (normalized)' : ''}`;
}

/** Whole shapes (points, lines, triangles) that `n` usable indices or vertices make in `mode`. */
function shapesOf(mode, n) {
  switch (mode) {
    case 0: return n;
    case 1: return n >> 1;
    case 2: return n >= 2 ? n : 0;
    case 3: return n >= 2 ? n - 1 : 0;
    case 4: return Math.floor(n / 3);
    default: return n >= 3 ? n - 2 : 0;
  }
}

function buildPrimitive(p, meshIndex, k, env) {
  const { accessors, bufferViews, buffers, materialCount, extrasOf, extOf, warn, attributeUsers } = env;
  const where = `mesh ${meshIndex} primitive ${k}`;
  const fail = (code, msg) => { throw new GltfError(code, `${where}: ${msg}`, 'mesh', meshIndex); };
  if (!isObj(p)) fail('type', 'must be an object');
  const mode = p.mode === undefined ? 4 : p.mode;
  if ((!Number.isInteger(mode) || mode < 0 || mode > 6) && !isBroken('gltf-skip-mode-check')) fail('primitive-mode', `mode ${JSON.stringify(p.mode)} must be an integer from 0 to 6`);
  if (!isObj(p.attributes)) fail('primitive-attributes', 'attributes must be an object');
  if (Object.keys(p.attributes).length === 0 && !isBroken('gltf-skip-attributes-check')) fail('primitive-attributes', 'attributes must hold at least one attribute');

  /** The buffer of `acc` (or of its sparse data) that is neither the BIN chunk nor a data URI, or null. */
  const externalOf = (acc) => {
    if (acc.bufferView >= 0 && buffers[bufferViews[acc.bufferView].buffer].external) return buffers[bufferViews[acc.bufferView].buffer];
    if (acc.sparse !== null) {
      for (const v of [acc.sparse.indices.bufferView, acc.sparse.values.bufferView]) {
        if (buffers[bufferViews[v].buffer].external) return buffers[bufferViews[v].buffer];
      }
    }
    return null;
  };
  const checkBuffer = (acc, label) => {
    const ext = externalOf(acc);
    if (ext !== null && !isBroken('gltf-external-geometry-accepted')) {
      fail('external-buffer', `${label}accessor ${acc.index} is stored in buffer ${ext.index} (uri ${JSON.stringify(ext.uri.length > 60 ? `${ext.uri.slice(0, 57)}...` : ext.uri)}), which is not part of this file; only single GLB files (or data URIs) can be opened`);
    }
  };

  const readAttributes = (src, inTarget, label) => {
    const out = {};
    let count = -1;
    let countOf = '';
    for (const name in src) {
      const idx = src[name];
      if (!Number.isInteger(idx) || idx < 0 || idx >= accessors.length) {
        fail('accessor-ref', `${label}${name} accessor ${JSON.stringify(idx)} does not exist (${has(accessors.length, 'accessor')})`);
      }
      const acc = accessors[idx];
      const problem = checkSemantic(name, acc, inTarget);
      if (problem && !isBroken('gltf-skip-position-type-check')) fail('attribute-type', `${label}${problem}`);
      if (count === -1) { count = acc.count; countOf = name; }
      else if (acc.count !== count && !isBroken('gltf-skip-attribute-count-check')) {
        fail('attribute-count', `${label}attribute ${name} has ${acc.count} elements but ${countOf} has ${count}; all attributes of a primitive must have the same count`);
      }
      checkBuffer(acc, label);
      if (acc.bufferView >= 0 && bufferViews[acc.bufferView].byteStride === -1) {
        if (!attributeUsers.has(acc.bufferView)) attributeUsers.set(acc.bufferView, new Set());
        attributeUsers.get(acc.bufferView).add(idx);
      }
      // The 4-byte rule for vertex attributes: each element starts on a 4-byte boundary, so offset
      // and stride are multiples of 4. Vertex pulling depends on it. The offset is taken in the
      // whole buffer, because that is where the geometry pool will find it. Not met: the
      // accessor is accepted, flagged `aligned: false`, and the renderer converts it.
      if (acc.aligned && acc.bufferView >= 0 && (acc.bufferOffset % 4 !== 0 || acc.byteStride % 4 !== 0) && !isBroken('gltf-skip-vertex-alignment-check')) {
        acc.aligned = false;
        warn(`accessor ${acc.index}: used as ${label}${name} of ${where}, but its offset (${acc.bufferOffset}) or stride (${acc.byteStride}) is not a multiple of 4, which vertex attributes need; it will be converted`);
      }
      if (name === 'POSITION' && !inTarget && (acc.min === null || acc.max === null) && !acc.boundsMissing) {
        acc.boundsMissing = true;
        warn(`accessor ${acc.index}: POSITION of ${where} has no min/max; its bounds will be computed from the data (computeMissingBounds)`);
      }
      if (name.startsWith('JOINTS_') && acc.normalized && !isBroken('gltf-normalized-joints-unchecked')) {
        warn(`accessor ${acc.index}: ${label}${name} is normalized, which joint indices must not be; the flag is ignored`);
      }
      out[name] = idx;
    }
    return { out, count };
  };

  const attrs = readAttributes(p.attributes, false, '');
  const vertexCount = attrs.count;

  // Known limit: index VALUES are not scanned at load (that would read every index of a big file).
  // Only the accessor's declared max is checked, below. An index past the last vertex is
  // harmless to draw: the GPU's robust buffer access keeps the read inside the buffer.
  let indices = -1;
  let drawCount = vertexCount;
  if (p.indices !== undefined) {
    const idx = p.indices;
    if (!Number.isInteger(idx) || idx < 0 || idx >= accessors.length) fail('accessor-ref', `indices accessor ${JSON.stringify(idx)} does not exist (${has(accessors.length, 'accessor')})`);
    const acc = accessors[idx];
    const ct = acc.componentType;
    if ((acc.type !== 'SCALAR' || (ct !== 5121 && ct !== 5123 && ct !== 5125)) && !isBroken('gltf-skip-index-type-check')) {
      fail('index-type', `indices accessor ${idx} must be SCALAR of unsigned byte, short or int, not ${acc.type} of ${COMPONENT_TYPES[ct].name}`);
    }
    if (acc.max !== null && acc.max[0] >= vertexCount && !isBroken('gltf-skip-index-max-check')) {
      fail('index-range', `indices accessor ${idx} has max ${acc.max[0]}, but the primitive has ${vertexCount} vertices`);
    }
    checkBuffer(acc, '');
    if (acc.bufferView >= 0 && bufferViews[acc.bufferView].byteStride !== -1 && !isBroken('gltf-index-stride-unchecked')) {
      warn(`accessor ${idx}: indices of ${where} are in bufferView ${acc.bufferView}, which has a byteStride; index views must not; read with that stride`);
    }
    indices = idx;
    drawCount = acc.count;
  }

  // A count that does not fit the mode is drawn as far as it goes: whole triangles/lines only.
  let usableCount = drawCount;
  if (mode >= 0 && mode <= 6 && (drawCount < MODE_MIN_COUNT[mode] || drawCount % MODE_MULTIPLE[mode] !== 0)) {
    const what = p.indices !== undefined ? 'indices' : 'vertices';
    const needs = `needs at least ${MODE_MIN_COUNT[mode]}${MODE_MULTIPLE[mode] > 1 ? `, a multiple of ${MODE_MULTIPLE[mode]}` : ''}`;
    if (isBroken('gltf-draw-count-refuses')) fail('draw-count', `${drawCount} ${what} do not fit mode ${PRIMITIVE_MODES[mode]} (${needs})`);
    usableCount = drawCount < MODE_MIN_COUNT[mode] ? 0 : drawCount - (drawCount % MODE_MULTIPLE[mode]);
    warn(`${where}: ${drawCount} ${what} do not fit mode ${PRIMITIVE_MODES[mode]} (${needs}); ${shapesOf(mode, usableCount)} whole shape(s) will be drawn from the first ${usableCount}`);
  }

  let material = -1;
  if (p.material !== undefined) {
    const m = p.material;
    if ((!Number.isInteger(m) || m < 0 || m >= materialCount) && !isBroken('gltf-skip-material-ref-check')) {
      fail('material-ref', `material ${JSON.stringify(m)} does not exist (${has(materialCount, 'material')})`);
    }
    material = m;
  }

  let targets = EMPTY;
  if (p.targets !== undefined) {
    if (!Array.isArray(p.targets)) fail('type', 'targets must be an array');
    targets = p.targets.map((t, ti) => {
      if (!isObj(t)) fail('type', `target ${ti} must be an object`);
      const r = readAttributes(t, true, `target ${ti}: `);
      if (r.count !== -1 && r.count !== vertexCount && !isBroken('gltf-skip-attribute-count-check')) {
        fail('attribute-count', `target ${ti} has ${r.count} elements but the primitive has ${vertexCount}`);
      }
      return r.out;
    });
  }

  return {
    mode, attributes: attrs.out, indices, material, targets, vertexCount, drawCount, usableCount,
    shapeCount: shapesOf(mode, usableCount), extras: extrasOf(p), extensions: extOf(p),
  };
}

// ---------------------------------------------------------------- data

/** Accessor `index` of `model`, or a RangeError. */
function accessorAt(model, index) {
  const a = model.accessors[index];
  if (a === undefined) throw new RangeError(`accessor ${index} does not exist (the model has ${model.accessors.length})`);
  return a;
}

function needBin(model, a, bin) {
  if (!bin || bin.byteLength < model.binLength) {
    throw new GltfError('bin-missing', `accessor ${a.index}: the BIN bytes are ${bin ? `${bin.byteLength}` : 'not'} given but the model needs ${model.binLength}`, 'accessor', a.index);
  }
}

/**
 * The bytes that bufferView `view` lives in: `bin` for the GLB's own buffer, the decoded
 * bytes of a data URI, or null for an external buffer.
 */
function bufferBytes(model, a, view, bin) {
  const buf = model.buffers[model.bufferViews[view].buffer];
  if (buf.glb) {
    needBin(model, a, bin);
    return bin;
  }
  return buf.data;
}

/**
 * A zero-copy typed-array view of an accessor's bytes, straight over the BIN (or over the
 * bytes of a data-URI buffer).
 * `array` starts at the first element; element `e` begins at `array[e * stride]` and
 * has `elementSize / componentSize` slots (matrix columns are padded to 4 bytes).
 * Returns null when there is nothing to view without copying: the accessor has no
 * bufferView, is sparse, lives in an external buffer, or is not aligned (`aligned` is false:
 * not to its component size, or, for a vertex attribute, not to 4 bytes). Use `readAccessor`
 * for those.
 *
 * Memory: a view keeps the whole `bin` array alive (it is a window onto its ArrayBuffer).
 * That is intended: stage 1 uploads the BIN to the GPU and then drops the views and `bin`.
 * @param {object} model
 * @param {number} index
 * @param {Uint8Array} bin the BIN chunk bytes (may be null when the accessor is in a data-URI buffer)
 * @returns {{ array: ArrayBufferView, stride: number, count: number, numComponents: number } | null}
 */
export function accessorView(model, index, bin) {
  const a = accessorAt(model, index);
  if (a.bufferView < 0 || a.sparse !== null) return null;
  const bytes = bufferBytes(model, a, a.bufferView, bin);
  if (bytes === null) return null;
  const size = a.componentSize;
  const at = bytes.byteOffset + a.bufferOffset;
  const Ctor = COMPONENT_TYPES[a.componentType].Array;
  if (!a.aligned || at % size !== 0) {
    if (!isBroken('gltf-view-ignores-alignment')) return null;
    // planted break: hand out a view of something that is not the data (a viewer would draw garbage)
    return { array: new Ctor(a.byteLength / size), stride: a.byteStride / size, count: a.count, numComponents: a.numComponents };
  }
  let array = new Ctor(bytes.buffer, at, a.byteLength / size);
  if (isBroken('gltf-view-copies')) array = array.slice(); // planted break: copy instead of view
  return { array, stride: a.byteStride / size, count: a.count, numComponents: a.numComponents };
}

function getComponent(d, off, ct) {
  switch (ct) {
    case 5120: return d.getInt8(off);
    case 5121: return d.getUint8(off);
    case 5122: return d.getInt16(off, true);
    case 5123: return d.getUint16(off, true);
    case 5125: return d.getUint32(off, true);
    default: return d.getFloat32(off, true);
  }
}

/** Dense copy of `count` elements starting at byte `start` of `bytes`, `strideBytes` apart, through a DataView. */
function gather(bytes, start, count, strideBytes, a, out, outAt) {
  const [cols, rows] = SHAPES[a.type];
  const size = a.componentSize;
  const colBytes = cols === 1 ? rows * size : (a.elementSize / cols);
  const d = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  let o = outAt;
  for (let e = 0; e < count; e++) {
    const base = start + e * strideBytes;
    for (let c = 0; c < cols; c++) {
      for (let r = 0; r < rows; r++) out[o++] = getComponent(d, base + c * colBytes + r * size, a.componentType);
    }
  }
}

const externalError = (a, what) => new GltfError('external-buffer', `accessor ${a.index}: ${what} is in an external buffer, which is not loaded`, 'accessor', a.index);

/**
 * A dense, tightly packed copy of an accessor: `count * numComponents` values of the
 * accessor's own component type (matrix padding removed), with sparse substitution applied.
 * Reads zeros for an accessor without a bufferView.
 * @param {object} model
 * @param {number} index
 * @param {Uint8Array} bin the BIN chunk bytes
 */
export function readAccessor(model, index, bin) {
  const a = accessorAt(model, index);
  const n = a.numComponents;
  const out = new COMPONENT_TYPES[a.componentType].Array(a.count * n);
  if (a.bufferView >= 0) {
    let bytes = bufferBytes(model, a, a.bufferView, bin);
    if (bytes === null) {
      if (!isBroken('gltf-external-buffer-unchecked')) throw externalError(a, 'its data');
      bytes = bin; // planted break: read the wrong bytes instead of refusing
    }
    const view = accessorView(model, index, bin);
    const padded = a.elementSize / a.componentSize !== n;
    if (view && !padded && view.stride === n) out.set(view.array.subarray(0, a.count * n));
    else gather(bytes, a.bufferOffset, a.count, a.byteStride, a, out, 0);
  }
  if (a.sparse !== null) applySparse(model, a, bin, out);
  return out;
}

function applySparse(model, a, bin, out) {
  if (isBroken('gltf-sparse-ignored')) return;
  const s = a.sparse;
  const indexBytes = bufferBytes(model, a, s.indices.bufferView, bin);
  const valueBytes = bufferBytes(model, a, s.values.bufferView, bin);
  if (indexBytes === null || valueBytes === null) throw externalError(a, 'its sparse data');
  const d = new DataView(indexBytes.buffer, indexBytes.byteOffset, indexBytes.byteLength);
  const isize = COMPONENT_TYPES[s.indices.componentType].size;
  const n = a.numComponents;
  const values = new out.constructor(s.count * n);
  gather(valueBytes, s.values.bufferOffset, s.count, a.elementSize, a, values, 0);
  let previous = -1;
  for (let k = 0; k < s.count; k++) {
    const at = s.indices.bufferOffset + k * isize;
    const idx = isize === 1 ? d.getUint8(at) : isize === 2 ? d.getUint16(at, true) : d.getUint32(at, true);
    if ((idx >= a.count || idx <= previous) && !isBroken('gltf-skip-sparse-index-check')) {
      bad('sparse-index', 'accessor', a.index,
        idx >= a.count ? `sparse index ${idx} (entry ${k}) is not less than the accessor count ${a.count}`
          : `sparse indices must strictly increase, but entry ${k} is ${idx} after ${previous}`);
    }
    previous = idx;
    for (let c = 0; c < n; c++) out[idx * n + c] = values[k * n + c];
  }
}

/**
 * `readAccessor` as a Float32Array. Normalized integers are scaled to 0..1 or -1..1 as
 * the specification says; other values are converted as they are.
 */
export function readAccessorFloat(model, index, bin) {
  const a = accessorAt(model, index);
  const raw = readAccessor(model, index, bin);
  const out = new Float32Array(raw.length);
  if (!a.normalized) { out.set(raw); return out; }
  switch (a.componentType) {
    case 5121: for (let i = 0; i < raw.length; i++) out[i] = raw[i] / 255; break;
    case 5123: for (let i = 0; i < raw.length; i++) out[i] = raw[i] / 65535; break;
    case 5120: { const d = isBroken('gltf-normalize-signed-bug') ? 128 : 127; for (let i = 0; i < raw.length; i++) out[i] = Math.max(raw[i] / d, -1); break; }
    default: { const d = isBroken('gltf-normalize-signed-bug') ? 32768 : 32767; for (let i = 0; i < raw.length; i++) out[i] = Math.max(raw[i] / d, -1); break; }
  }
  return out;
}

/**
 * Fill `min` and `max` of every POSITION accessor that came without them (the build warned:
 * `boundsMissing` is true), from the data. Accessors whose bytes are not at hand (the BIN was
 * not given, or the data is external) are skipped. Returns how many were filled.
 * @param {object} model
 * @param {Uint8Array | null} bin the BIN chunk bytes
 */
export function computeMissingBounds(model, bin) {
  if (isBroken('gltf-bounds-not-computed')) return 0;
  let filled = 0;
  for (const a of model.accessors) {
    if (!a.boundsMissing) continue;
    const buf = a.bufferView >= 0 ? model.buffers[model.bufferViews[a.bufferView].buffer] : null;
    if (buf !== null && (buf.external || (buf.glb && !bin))) continue;
    const data = readAccessor(model, a.index, bin);
    const k = a.numComponents;
    const min = new Array(k).fill(Infinity);
    const max = new Array(k).fill(-Infinity);
    for (let e = 0; e < a.count; e++) {
      for (let c = 0; c < k; c++) {
        const v = data[e * k + c];
        if (v < min[c]) min[c] = v;
        if (v > max[c]) max[c] = v;
      }
    }
    a.min = min;
    a.max = max;
    a.boundsMissing = false;
    filled++;
  }
  return filled;
}

// ------------------------------------------------------------------ nodes

/**
 * The local transform of a node as a column-major 4x4 matrix: its `matrix`, or
 * translation * rotation * scale (a point is scaled first, then rotated, then moved).
 * @param {object} node a model node
 * @param {Float64Array} [out]
 */
export function nodeLocalMatrix(node, out = new Float64Array(16)) {
  if (node.matrix !== null) {
    for (let i = 0; i < 16; i++) out[i] = node.matrix[i];
    return out;
  }
  const [x, y, z, w] = node.rotation;
  const [sx, sy, sz] = node.scale;
  const [tx, ty, tz] = node.translation;
  const xx = x * x, yy = y * y, zz = z * z;
  const xy = x * y, xz = x * z, yz = y * z, wx = w * x, wy = w * y, wz = w * z;
  const swapped = isBroken('gltf-trs-order-swapped'); // planted break: scale the translation too (T and S in the wrong order)
  out[0] = (1 - 2 * (yy + zz)) * sx; out[1] = 2 * (xy + wz) * sx; out[2] = 2 * (xz - wy) * sx; out[3] = 0;
  out[4] = 2 * (xy - wz) * sy; out[5] = (1 - 2 * (xx + zz)) * sy; out[6] = 2 * (yz + wx) * sy; out[7] = 0;
  out[8] = 2 * (xz + wy) * sz; out[9] = 2 * (yz - wx) * sz; out[10] = (1 - 2 * (xx + yy)) * sz; out[11] = 0;
  out[12] = swapped ? tx * sx : tx; out[13] = swapped ? ty * sy : ty; out[14] = swapped ? tz * sz : tz; out[15] = 1;
  return out;
}

/** The root nodes to show: the default scene, else the first scene, else every node without a parent. */
export function sceneRoots(model) {
  if (model.scene >= 0) return model.scenes[model.scene].nodes;
  if (model.scenes.length > 0) return model.scenes[0].nodes;
  return model.roots;
}

// ------------------------------------------------------------------- load

/**
 * Read a GLB and build its model. The BIN bytes are read only when `readBin` is true.
 *
 * What the model holds: its own records, plus the sub-objects of the JSON it shares (accessor
 * min/max, extras, extensions, node children/matrix arrays, skins, animations). It does not
 * hold the JSON root, so the rest of the parsed JSON can be freed. The result does not carry
 * the parsed JSON either, unless `keepJson` is true.
 * @param {{ size: number, read: Function } | ArrayBuffer | ArrayBufferView} input a byte source (see glb.js)
 * @param {{ readBin?: boolean, streamBin?: boolean, binPartBytes?: number, keepJson?: boolean, read?: object }} [opts] `read`: the result of `readGlb` for this
 *   input, when the caller has it already (a file that was checked before loading): the header and the JSON are not read again.
 *   `streamBin` (with `readBin`): `bin` is a stream that is still being filled, not the bytes (see binstream.js); `binPartBytes` sets the size of a part
 * @returns {Promise<{ model: object, glb: object, bin: Uint8Array | object | null, phases: object, json?: object }>}
 *   `glb` is what `readGlb` returned without `json`. `phases`: readMs (open, header, chunk
 *   table, JSON bytes), decodeMs, parseMs, buildMs, and binMs and boundsMs (0 unless `readBin`).
 */
export async function loadGlb(input, opts = {}) {
  // streamBin: the BIN is read in parts while the model is built, and `bin` is a stream (src/core/binstream.js)
  const streaming = Boolean(opts.readBin && opts.streamBin);
  let stream = null;
  const start = (range, source) => { stream = readBinStreamed(source, range, { partBytes: opts.binPartBytes || BIN_PART_BYTES }); };
  const { json, ...glb } = opts.read || await readGlb(input, streaming ? { onBin: start } : {});
  if (streaming && glb.bin && stream === null) start(glb.bin, glb.source);
  const t0 = performance.now();
  const model = buildModel(json, { binLength: glb.bin ? glb.bin.length : undefined });
  for (const w of glb.warnings) model.warnings.push(w);
  const t1 = performance.now();
  let bin = null;
  if (stream) {
    if (model.accessors.some((a) => a.boundsMissing)) { await stream.done; computeMissingBounds(model, stream.bytes); } // the data is needed now
    bin = stream;
  } else if (opts.readBin && glb.bin) bin = await glb.source.read(glb.bin.offset, glb.bin.length);
  const t2 = performance.now();
  if (bin && !stream) computeMissingBounds(model, bin);
  const t3 = performance.now();
  const out = { model, glb, bin, phases: { ...glb.phases, buildMs: t1 - t0, binMs: t2 - t1, boundsMs: t3 - t2 } };
  if (opts.keepJson || isBroken('gltf-load-keeps-json')) out.json = json;
  return out;
}
