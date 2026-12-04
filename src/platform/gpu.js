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

// Adapter and device creation, with what the page needs to know about them:
//   requestGpu(opts)     adapter (with a power preference hint), device with the limits the
//                        viewer needs, a report of vendor, limits and features, uncaptured
//                        errors, our own GPU byte count, and a flag for software adapters
//   noWebGpuMessage(k)   the text shown when there is no WebGPU
//   trackDevice(device)  count the bytes of every buffer and texture made through the device
//   TimestampRing        GPU time per pass, read back a few frames late (when the adapter allows)
//
// A web page cannot choose a particular GPU: `powerPreference` is a hint to the browser.

import { isBroken } from '../core/testhooks.js';

export class NoWebGpuError extends Error {
  /** @param {'no-api' | 'no-adapter' | 'no-device'} kind */
  constructor(kind, detail = '') {
    super(noWebGpuMessage(kind, detail));
    this.name = 'NoWebGpuError';
    this.kind = kind;
  }
}

/** What is missing, and what to try (current Chrome or Edge, the driver, chrome://gpu). */
export function noWebGpuMessage(kind, detail = '') {
  const what = {
    'no-api': 'This browser has no WebGPU (navigator.gpu is missing).',
    'no-adapter': 'The browser has WebGPU, but it found no graphics adapter to use.',
    'no-device': `The browser found a graphics adapter but could not open it${detail ? ` (${detail})` : ''}.`,
  }[kind];
  const advice = [
    'Use a current version of Chrome or Edge.',
    'Update the graphics driver.',
    'Open chrome://gpu and look at "WebGPU" under Graphics Feature Status; it says why WebGPU is off.',
  ];
  if (isBroken('nogpu-message-vague')) return what;
  return `${what} ${advice.join(' ')}`;
}

export const SOFTWARE_WARNING = 'software GPU — slow: the browser gave a software adapter, not a graphics card.';

const WANTED_LIMITS = [
  'maxStorageBufferBindingSize', 'maxBufferSize', 'maxStorageBuffersPerShaderStage',
  'maxStorageBuffersInVertexStage', 'maxTextureDimension2D', 'maxComputeWorkgroupsPerDimension',
];

const TEXEL_BYTES = { rgba8unorm: 4, bgra8unorm: 4, rgba8unorm_srgb: 4, 'rgba8unorm-srgb': 4, depth32float: 4, r32uint: 4, r32float: 4, rg32uint: 8, rgba16float: 8, rgba32float: 16 };

/** Texels in all the mip levels of a texture of `w` x `h` (each level half the one before, at least 1 x 1). */
function mipTexels(w, h, levels) {
  let n = 0;
  for (let k = 0; k < levels; k++) n += Math.max(1, w >> k) * Math.max(1, h >> k);
  return n;
}

/** Count the bytes of buffers and textures made through `device` (and subtract them when destroyed). */
export function trackDevice(device) {
  if (device.__mem) return device.__mem;
  const mem = { bytes: 0, peak: 0, buffers: 0, textures: 0 };
  const add = (n) => { mem.bytes += n; if (mem.bytes > mem.peak) mem.peak = mem.bytes; };
  const wrap = (kind, name, sizeOf) => {
    const make = device[name].bind(device);
    device[name] = (desc) => {
      const obj = make(desc);
      const n = sizeOf(desc);
      add(n);
      mem[kind]++;
      const destroy = obj.destroy.bind(obj);
      let done = false;
      obj.destroy = () => { if (!done) { done = true; mem.bytes -= n; mem[kind]--; } destroy(); };
      return obj;
    };
  };
  wrap('buffers', 'createBuffer', (d) => d.size);
  wrap('textures', 'createTexture', (d) => {
    const size = Array.isArray(d.size) ? d.size : [d.size.width, d.size.height ?? 1, d.size.depthOrArrayLayers ?? 1];
    return mipTexels(size[0] || 1, size[1] || 1, d.mipLevelCount || 1) * (size[2] || 1) * (d.sampleCount || 1) * (TEXEL_BYTES[d.format] || 4);
  });
  Object.defineProperty(device, '__mem', { value: mem });
  return mem;
}

function infoOf(adapter) {
  const i = adapter.info || {};
  return {
    vendor: i.vendor || '', architecture: i.architecture || '', device: i.device || '',
    description: i.description || '', driver: i.driver || '', backend: i.backend || '',
  };
}

/**
 * @param {{ gpu?: object, preference?: 'high-performance' | 'low-power', track?: boolean, onError?: (message: string) => void }} [opts]
 *   `gpu` is navigator.gpu (a stand-in in tests)
 * @returns {Promise<{ adapter: object, device: GPUDevice, fallback: boolean, warnings: string[], info: object,
 *   features: string[], limits: object, timestamps: boolean, mem: object, errors: string[], preference: string }>}
 * @throws {NoWebGpuError}
 */
export async function requestGpu(opts = {}) {
  const gpu = 'gpu' in opts ? opts.gpu : (typeof navigator !== 'undefined' ? navigator.gpu : undefined);
  const preference = opts.preference || 'high-performance';
  if (!gpu) throw new NoWebGpuError('no-api');
  let adapter = await gpu.requestAdapter({ powerPreference: preference });
  if (!adapter) adapter = await gpu.requestAdapter({ powerPreference: preference, forceFallbackAdapter: true });
  if (!adapter) throw new NoWebGpuError('no-adapter');
  if (adapter.info === undefined && typeof adapter.requestAdapterInfo === 'function') {
    try { adapter = Object.assign(Object.create(adapter), { info: await adapter.requestAdapterInfo() }); } catch { /* optional */ }
  }
  const fallback = isBroken('fallback-flag-dropped') ? false : !!(adapter.isFallbackAdapter ?? (adapter.info && adapter.info.isFallbackAdapter));
  const requiredLimits = {};
  for (const k of WANTED_LIMITS) if (adapter.limits && adapter.limits[k] !== undefined) requiredLimits[k] = adapter.limits[k];
  const requiredFeatures = adapter.features && adapter.features.has('timestamp-query') ? ['timestamp-query'] : [];
  let device;
  try {
    device = await adapter.requestDevice({ requiredLimits, requiredFeatures });
  } catch (first) {
    try {
      device = await adapter.requestDevice();
    } catch (e) {
      throw new NoWebGpuError('no-device', (e && e.message) || String(first));
    }
  }
  const errors = [];
  device.addEventListener('uncapturederror', (ev) => {
    if (isBroken('gpu-uncaptured-dropped')) return;
    const msg = (ev.error && ev.error.message) || 'unknown GPU error';
    if (errors.length < 20) errors.push(msg);
    if (opts.onError) opts.onError(msg);
  });
  const lost = new Promise((resolve) => device.lost.then(resolve));
  const limits = {};
  for (const k in device.limits) limits[k] = device.limits[k]; // limits are accessors on the prototype
  return {
    adapter, device, fallback,
    warnings: fallback ? [SOFTWARE_WARNING] : [],
    info: infoOf(adapter),
    features: [...(adapter.features || [])].sort(),
    limits,
    timestamps: device.features.has('timestamp-query'),
    mem: opts.track === false ? null : trackDevice(device),
    errors, lost, preference,
  };
}

// ------------------------------------------------------------------ timestamps

/**
 * Milliseconds per pass from one frame's timestamps (`stamps[2 * i]` begins and `stamps[2 * i + 1]`
 * ends pass `names[i]`). A pass the frame did not write (`wrote` does not hold its name) did not
 * run: its entry is `null`, whatever the slot still holds from an earlier frame.
 * @param {BigUint64Array} stamps @param {string[]} names @param {Set<string>} wrote
 * @returns {{ [name: string]: number | null }}
 */
export function passTimes(stamps, names, wrote) {
  const out = {};
  names.forEach((n, i) => {
    if (!wrote.has(n) && !isBroken('timestamps-unwritten-read-as-zero')) { out[n] = null; return; }
    const d = Number(stamps[i * 2 + 1] - stamps[i * 2]);
    if (d >= 0) out[n] = d / 1e6;
  });
  return out;
}

/**
 * GPU time per named pass. A ring of `slots` frames: results arrive a few frames late and
 * a frame whose slot is still being read is simply not timed. `latest[name]` is in ms, or
 * `null` for a pass the frame did not run (see `passTimes`).
 */
export class TimestampRing {
  /** @param {GPUDevice} device @param {string[]} names pass names, two timestamps each */
  constructor(device, names, slots = 3) {
    this.device = device;
    this.names = names;
    this.slots = slots;
    this.perSlot = names.length * 2;
    this.querySet = device.createQuerySet({ type: 'timestamp', count: this.perSlot * slots });
    this.resolveBuffer = device.createBuffer({ size: 256 * slots, usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC });
    this.read = Array.from({ length: slots }, () => device.createBuffer({ size: 256, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST }));
    this.busy = new Array(slots).fill(false);
    this.wrote = Array.from({ length: slots }, () => new Set()); // the passes each slot's frame wrote
    this.slot = -1;
    this.active = false;
    this.latest = {};
  }

  /** Start a frame. */
  begin() {
    this.slot = (this.slot + 1) % this.slots;
    this.active = !this.busy[this.slot];
    if (this.active) this.wrote[this.slot] = new Set();
  }

  /** timestampWrites for a pass: which = 'begin', 'end' or 'both'. undefined when this frame is not timed. */
  writes(name, which) {
    if (!this.active) return undefined;
    this.wrote[this.slot].add(name);
    const base = this.slot * this.perSlot + this.names.indexOf(name) * 2;
    const w = { querySet: this.querySet };
    if (which !== 'end') w.beginningOfPassWriteIndex = base;
    if (which !== 'begin') w.endOfPassWriteIndex = base + 1;
    return w;
  }

  /** Copy this frame's timestamps to a readable buffer. */
  resolve(encoder) {
    if (!this.active) return;
    encoder.resolveQuerySet(this.querySet, this.slot * this.perSlot, this.perSlot, this.resolveBuffer, this.slot * 256);
    encoder.copyBufferToBuffer(this.resolveBuffer, this.slot * 256, this.read[this.slot], 0, this.perSlot * 8);
  }

  /** After the submit: read the slot back when the GPU is done. */
  collect() {
    if (!this.active) return;
    const slot = this.slot;
    const wrote = this.wrote[slot];
    this.busy[slot] = true;
    this.read[slot].mapAsync(GPUMapMode.READ, 0, this.perSlot * 8).then(() => {
      const t = new BigUint64Array(this.read[slot].getMappedRange(0, this.perSlot * 8).slice(0));
      this.read[slot].unmap();
      Object.assign(this.latest, passTimes(t, this.names, wrote));
      this.busy[slot] = false;
    }, () => { this.busy[slot] = false; });
  }

  dispose() {
    this.querySet.destroy();
    this.resolveBuffer.destroy();
    for (const b of this.read) b.destroy();
  }
}
