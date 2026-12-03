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

// The geometry pool: GPU buffer pages that hold vertex and index bytes, and the range
// allocator that hands out space in them. The range allocator is also used by the slot
// tables (src/core/tables.js), where a "unit" is one slot.
//
//   RangeAllocator   sorted free list, first fit, coalescing; units are bytes/16 here, slots there
//   GeometryPool     pages (storage buffers), allocation by bytes, upload, deferred free
//
// Freed ranges are not reused at once: `free()` queues them, and `release(epoch)` frees
// everything queued up to that epoch. The frame loop calls `retire()` after each submit, so
// a range is never rewritten while a frame that reads it is still in flight.

import { isBroken } from './testhooks.js';

export class RangeAllocator {
  /** @param {number} capacity units */
  constructor(capacity) {
    this.capacity = capacity;
    this.ranges = capacity > 0 ? [{ start: 0, len: capacity }] : []; // free ranges, sorted by start
  }

  /** First fit. @returns {number} the start unit, or -1 when no free range is long enough */
  alloc(n, align = 1) {
    if (!(n > 0)) throw new RangeError('alloc: n must be positive');
    for (let i = 0; i < this.ranges.length; i++) {
      const r = this.ranges[i];
      const at = Math.ceil(r.start / align) * align;
      const end = at + n;
      if (end > r.start + r.len) continue;
      const tail = r.start + r.len - end;
      if (at > r.start && tail > 0) {
        this.ranges.splice(i, 1, { start: r.start, len: at - r.start }, { start: end, len: tail });
      } else if (at > r.start) {
        r.len = at - r.start;
      } else if (tail > 0) {
        r.start = end;
        r.len = tail;
      } else {
        this.ranges.splice(i, 1);
      }
      return at;
    }
    return -1;
  }

  /** Give a range back. It must have been allocated and not freed since. */
  free(start, n) {
    const rs = this.ranges;
    let i = 0;
    while (i < rs.length && rs[i].start < start) i++;
    if ((i > 0 && rs[i - 1].start + rs[i - 1].len > start) || (i < rs.length && start + n > rs[i].start)) {
      throw new Error(`free(${start}, ${n}): overlaps a free range (double free?)`);
    }
    if (start < 0 || start + n > this.capacity) throw new RangeError('free: outside the allocator');
    const joinPrev = i > 0 && rs[i - 1].start + rs[i - 1].len === start && !isBroken('pool-no-coalesce');
    const joinNext = i < rs.length && start + n === rs[i].start && !isBroken('pool-no-coalesce');
    if (joinPrev && joinNext) {
      rs[i - 1].len += n + rs[i].len;
      rs.splice(i, 1);
    } else if (joinPrev) {
      rs[i - 1].len += n;
    } else if (joinNext) {
      rs[i].start = start;
      rs[i].len += n;
    } else {
      rs.splice(i, 0, { start, len: n });
    }
  }

  /** Make the allocator longer; the new units are free. */
  grow(newCapacity) {
    if (newCapacity <= this.capacity) return;
    const add = newCapacity - this.capacity;
    const last = this.ranges[this.ranges.length - 1];
    if (last && last.start + last.len === this.capacity) last.len += add;
    else this.ranges.push({ start: this.capacity, len: add });
    this.capacity = newCapacity;
  }

  get freeUnits() { return this.ranges.reduce((n, r) => n + r.len, 0); }
  get usedUnits() { return this.capacity - this.freeUnits; }
  get largestFree() { return this.ranges.reduce((n, r) => Math.max(n, r.len), 0); }

  /** Throws when the free list is not sorted, overlaps itself, leaves gaps uncoalesced, or leaves the capacity. */
  check() {
    let prevEnd = -1;
    for (const r of this.ranges) {
      if (!(r.len > 0)) throw new Error('empty free range');
      if (r.start < 0 || r.start + r.len > this.capacity) throw new Error('free range outside the capacity');
      if (r.start < prevEnd) throw new Error('free ranges overlap or are not sorted');
      if (r.start === prevEnd) throw new Error('adjacent free ranges were not coalesced');
      prevEnd = r.start + r.len;
    }
  }
}

const UNIT = 16; // bytes: allocation granularity and alignment

export class GeometryPool {
  /**
   * @param {GPUDevice} device
   * @param {{ pageBytes?: number, maxPages?: number, label?: string }} [opts]
   *   pageBytes: the largest page; maxPages: how many pages the scene can bind
   */
  constructor(device, opts = {}) {
    this.device = device;
    const lim = device.limits || {};
    this.pageBytes = Math.floor(Math.min(opts.pageBytes || 1 << 30, lim.maxStorageBufferBindingSize || 1 << 27, lim.maxBufferSize || 1 << 28) / UNIT) * UNIT;
    this.maxPages = opts.maxPages || 1;
    this.label = opts.label || 'pool';
    this.pages = []; // { buffer, size, alloc }
    this.version = 0; // changes when a page is added
    this.epoch = 0;
    this.pending = []; // { epoch, page, offset, bytes }
  }

  /**
   * Make page `pages.length` with at least `bytes` free; throws when pages or size run out. The
   * page is `wanted` bytes when that is more (never over the page limit), so a run of small
   * allocations that is known to follow does not need one page each.
   */
  addPage(bytes, wanted = 0) {
    if (this.pages.length >= this.maxPages) throw new Error(`geometry pool: all ${this.maxPages} page(s) in use (the device binds at most ${this.maxPages})`);
    const need = Math.ceil(bytes / UNIT) * UNIT;
    if (need > this.pageBytes) throw new Error(`geometry pool: ${need} bytes do not fit one page (${this.pageBytes} bytes)`);
    const size = Math.min(this.pageBytes, Math.max(need, 1 << 20, isBroken('pool-spill-page-min') ? 0 : Math.ceil(wanted / UNIT) * UNIT));
    const buffer = this.device.createBuffer({
      label: `${this.label} page ${this.pages.length}`,
      size,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
    });
    this.pages.push({ buffer, size, alloc: new RangeAllocator(size / UNIT) });
    this.version++;
    return this.pages.length - 1;
  }

  /**
   * Allocate `bytes` (rounded up to 16). `expected` is how many bytes (this one included) are about
   * to be allocated in all; a page made for this allocation is sized for them.
   * @returns {{ page: number, offset: number, bytes: number }} offset in bytes
   */
  alloc(bytes, expected = 0) {
    const units = Math.max(1, Math.ceil(bytes / UNIT));
    for (let p = 0; p < this.pages.length; p++) {
      const at = this.pages[p].alloc.alloc(units);
      if (at >= 0) return { page: p, offset: at * UNIT, bytes: units * UNIT };
    }
    const page = this.addPage(units * UNIT, expected);
    const at = this.pages[page].alloc.alloc(units);
    if (at < 0) throw new Error('geometry pool: allocation failed in a new page');
    return { page, offset: at * UNIT, bytes: units * UNIT };
  }

  /** Copy `bytes` (a Uint8Array) to `offset` of `page`. The length must be a multiple of 4. */
  write(page, offset, bytes) {
    this.device.queue.writeBuffer(this.pages[page].buffer, offset, bytes.buffer, bytes.byteOffset, bytes.byteLength);
  }

  /** Queue a range for freeing after the work submitted so far is done. */
  free(range) {
    if (isBroken('pool-free-immediately')) { this.pages[range.page].alloc.free(range.offset / UNIT, range.bytes / UNIT); return; }
    this.pending.push({ epoch: this.epoch, ...range });
  }

  /** Call after each submit: returns a function that frees what was queued before it, to call once that work is done. */
  retire() {
    const epoch = this.epoch++;
    return () => this.release(epoch);
  }

  release(epoch) {
    const keep = [];
    for (const r of this.pending) {
      if (r.epoch <= epoch) this.pages[r.page].alloc.free(r.offset / UNIT, r.bytes / UNIT);
      else keep.push(r);
    }
    this.pending = keep;
  }

  get usedBytes() { return this.pages.reduce((n, p) => n + p.alloc.usedUnits * UNIT, 0); }
  get totalBytes() { return this.pages.reduce((n, p) => n + p.size, 0); }

  dispose() {
    for (const p of this.pages) p.buffer.destroy();
    this.pages = [];
    this.pending = [];
  }
}
