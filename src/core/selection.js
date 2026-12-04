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

// The selection: a set of node identity keys (architecture note section 3.4), on the CPU, in the order they were added
// (the last one is the active one). A selection writes no table: the `SELECTED` node flag stays unused, so a click bumps
// the selection revision (`frame.noteSelection()`) and nothing else, never the visibility revision, and no shadow map is redrawn.
//
// It follows the reload (a new version of the open file, `swap` with `reload: true`): the keys stay and the ones the new
// version no longer has drop out, and the nodes behind the keys that stay are found again by `resolve`. A new file
// (`reload: false`) starts with no selection. A scene that is emptied and filled again in place (the out-of-memory fallback
// of a reload resets the scene first) gives the keys back at its swap, as the reload it is. The selection revision goes up
// when the set changes; the nodes behind the same keys change at every swap, so what is cached from `resolve` is kept for
// the pair (selection revision, scene revision).
//
//   const selection = createSelection(frame);
//   selection.add('site/block');  selection.toggle('site/tower');  selection.remove('site/block');  selection.clear();
//   selection.keys();             // in the order added
//   selection.resolve();          // { keys, nodes, slots } for the scene shown: the glTF node indices and node table slots

import { escapeName } from './scenegraph.js';
import { isBroken } from './testhooks.js';

const KEY_INDEXES = new WeakMap(); // a scene's graph -> Map(key -> node index)

/** The segment of every child of `list` in a key: the escaped name, `name[k]` for siblings of one name, `#k` when unnamed (the rule of `nodeKey`). */
function segmentsOf(model, list, into) {
  const byName = new Map();
  list.forEach((node) => {
    const name = model.nodes[node].name;
    if (name === '') return;
    if (!byName.has(name)) byName.set(name, []);
    byName.get(name).push(node);
  });
  list.forEach((node, at) => {
    if (into.has(node)) return; // a node listed twice: its first place counts, as in `nodeKey`
    const name = model.nodes[node].name;
    if (name === '') { into.set(node, `#${at}`); return; }
    const same = byName.get(name);
    into.set(node, same.length > 1 && !isBroken('selection-key-ignores-duplicates') ? `${escapeName(name)}[${same.indexOf(node)}]` : escapeName(name)); // planted break: siblings of one name share a key
  });
}

/**
 * The keys of the live nodes of `scene`, as a Map from key to glTF node index. The same keys as `nodeKey` (src/core/scenegraph.js)
 * gives, made in one pass (a file of 60,000 siblings would take `nodeKey` a pass over the siblings for each of them). Made once per load.
 * @returns {Map<string, number>} empty when no file is shown
 */
export function keyIndex(scene) {
  const graph = scene.graph;
  if (!graph || !scene.model) return new Map();
  const cached = KEY_INDEXES.get(graph);
  if (cached) return cached;
  const model = scene.model;
  const segment = new Map(); // node -> its own segment
  segmentsOf(model, graph.roots, segment);
  for (const i of graph.order) if (model.nodes[i].children.length) segmentsOf(model, model.nodes[i].children, segment);
  const keyOf = new Map();
  const index = new Map();
  for (const i of graph.order) { // parents first
    const parent = model.nodes[i].parent;
    const own = segment.get(i);
    const key = parent < 0 || !graph.live[parent] ? own : `${keyOf.get(parent)}/${own}`;
    keyOf.set(i, key);
    if (!index.has(key)) index.set(key, i);
  }
  KEY_INDEXES.set(graph, index);
  return index;
}

export class Selection {
  /** @param {object} frame the Frame (it counts the revisions and tells 'swap' and 'reset') */
  constructor(frame) {
    this.frame = frame;
    this._keys = new Set();
    this._held = new Set(); // the keys of a scene that was emptied, until the scene that follows it is shown
    this.disposed = false;
    this._off = [frame.on('swap', (e) => this._swapped(e)), frame.on('reset', () => this._reset())];
  }

  get size() { return this._keys.size; }

  /** The keys, in the order they were added. */
  keys() { return [...this._keys]; }

  /** The key added last (the active object), or null. */
  get active() {
    let last = null;
    for (const k of this._keys) last = k;
    return last;
  }

  has(key) { return this._keys.has(key); }

  /** The set changed: the frame is told (the selection revision goes up and a picture is drawn), unless a planted break keeps it quiet. */
  _changed() {
    if (!isBroken('selection-no-revision')) this.frame.noteSelection(); // planted break: the revision stays
  }

  /** Add keys (one, or a list); keys that are not in the file shown are ignored. @returns {number} how many were added */
  add(keys) {
    const index = keyIndex(this.frame.scene);
    let n = 0;
    for (const key of [].concat(keys)) {
      if (this._keys.has(key) || !index.has(key)) continue;
      this._keys.add(key);
      n++;
    }
    if (n > 0) this._changed();
    return n;
  }

  /** Take keys out of the set. @returns {number} how many were taken out */
  remove(keys) {
    let n = 0;
    for (const key of [].concat(keys)) if (this._keys.delete(key)) n++;
    if (n > 0) this._changed();
    return n;
  }

  /** Add the key when it is not in the set, take it out when it is. @returns {boolean} whether it is in the set now */
  toggle(key) {
    if (this._keys.has(key)) { this.remove(key); return false; }
    return this.add(key) > 0;
  }

  /** Make the set exactly `keys` (the ones the file has). @returns {boolean} whether the set changed */
  set(keys) {
    const index = keyIndex(this.frame.scene);
    const next = [...new Set([].concat(keys))].filter((k) => index.has(k));
    const now = [...this._keys];
    const same = next.length === now.length && next.every((k, i) => k === now[i]);
    if (same) return false;
    this._keys = new Set(next);
    this._changed();
    return true;
  }

  clear() {
    if (this._keys.size === 0) return false;
    this._keys.clear();
    this._changed();
    return true;
  }

  /**
   * The selected nodes of `scene` (the one shown by default): `keys` that it has, the glTF node index of each and its slot in the
   * nodes table. Keys the scene has not are left out (they are dropped from the set at the swap).
   * @returns {{ keys: string[], nodes: number[], slots: number[] }}
   */
  resolve(scene = this.frame.scene) {
    const index = keyIndex(scene);
    const out = { keys: [], nodes: [], slots: [] };
    for (const key of this._keys) {
      const node = index.get(key);
      if (node === undefined) continue;
      out.keys.push(key);
      out.nodes.push(node);
      out.slots.push(scene.nodeSlot[node]);
    }
    return out;
  }

  /** The scene shown was emptied in place: the selection is empty for now, and its keys wait for the scene that follows (a reload that fell back to loading in place). */
  _reset() {
    if (this._keys.size === 0) return;
    this._held = new Set(this._keys);
    this._keys.clear();
    this._changed();
  }

  /** A scene is shown: a new version of the file keeps the keys it has, a new file starts empty. */
  _swapped({ scene, reload }) {
    const source = this._keys.size > 0 || isBroken('selection-drops-held') ? this._keys : this._held; // planted break: the keys held at a 'reset' are not given back
    this._held = new Set();
    if (source.size === 0) return;
    const index = keyIndex(scene);
    const before = this._keys.size;
    const keep = reload && !isBroken('selection-lost-on-reload') ? [...source].filter((k) => index.has(k) || isBroken('selection-keeps-gone-key')) : []; // planted breaks: the set is lost at a reload; keys the file no longer has stay
    const now = [...this._keys];
    const same = keep.length === before && keep.every((k, i) => k === now[i]);
    this._keys = new Set(keep);
    if (!same) this._changed();
  }

  dispose() {
    if (this.disposed) return;
    this.disposed = true;
    for (const off of this._off) off();
    this._off = [];
    this._keys.clear();
    this._held.clear();
  }
}

/**
 * The selection of `frame`. It listens to the frame's 'swap' and 'reset'; `dispose()` stops that (the frame's own `dispose` ends every listener).
 * @param {object} frame @returns {Selection}
 */
export function createSelection(frame) {
  return new Selection(frame);
}
