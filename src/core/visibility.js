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

// Show, hide and isolate objects by node key (view modes design, sections 5.1 and 5.3). Every change goes through `frame.setVisible`, so the
// visibility revision counts it and a picture is drawn; the keys of the nodes that are hidden are kept here, so they survive a reload (a
// new version of the open file: the keys that are still in the file are hidden again before its first picture) and are forgotten when
// another file is opened. Pure data and the frame: no page.
//
//   const vis = visibilityOf(frame);          // one controller per frame
//   vis.hide('site/block');  vis.show('site/block');  vis.isolate(['site/tower']);  vis.showAll();
//   vis.state(node)                           // 'on' | 'off' | 'mixed' (some of the subtree is shown), for the eye of a row of the tree
//   vis.hiddenKeys()                          // the keys of the nodes that are hidden

import { keyIndex } from './selection.js';
import { keyMap, subtreeOf } from './objects.js';
import { isBroken } from './testhooks.js';

const CONTROLLERS = new WeakMap(); // a frame -> its controller

/** The controller of `frame` (made on first use). */
export function visibilityOf(frame) {
  let v = CONTROLLERS.get(frame);
  if (!v) { v = new Visibility(frame); CONTROLLERS.set(frame, v); }
  return v;
}

export class Visibility {
  /** @param {object} frame the Frame (it tells 'swap' and counts the revisions) */
  constructor(frame) {
    this.frame = frame;
    this.hidden = new Set(); // the keys of the nodes whose own flag is off
    this._counts = null; // { key, size, shown }: per node, the nodes in its subtree and how many are shown
    this._off = [frame.on('swap', (e) => this._swapped(e))];
  }

  get scene() { return this.frame.scene; }

  /** Is node `node` (a glTF node index) drawn by its own flag? A node the scene has no slot for counts as shown. */
  isVisible(node) {
    const scene = this.scene;
    const slot = scene.nodeSlot ? scene.nodeSlot[node] : -1;
    if (slot === undefined || slot < 0) return true;
    return (scene.tables.nodes.u32[slot * 16 + 12] & 1) !== 0;
  }

  /** The keys of the nodes that are hidden, in the order they were hidden. */
  hiddenKeys() { return [...this.hidden]; }

  /**
   * Show or hide one node, and everything below it unless `subtree` is false. The hidden keys follow what really changed.
   * @returns {number} how many nodes changed
   */
  setNode(node, on, { subtree = true } = {}) { // (`subtree` is reassigned by the planted break below)
    const scene = this.scene;
    if (!scene.model || !scene.nodeSlot || !scene.graph.live[node]) return 0;
    const keys = keyMap(scene);
    if (isBroken('visibility-subtree-ignored')) subtree = false; // planted break: only the node itself is shown or hidden, never what is below it
    const nodes = subtree ? subtreeOf(scene, node) : [node];
    let changed = 0;
    for (const i of nodes) {
      if (scene.nodeSlot[i] < 0 || this.isVisible(i) === on) continue;
      changed++;
      const key = keys.get(i);
      if (on) this.hidden.delete(key); else this.hidden.add(key);
    }
    if (changed > 0) this.frame.setVisible(node, on, { subtree });
    return changed;
  }

  /** The nodes the keys name in the scene shown (keys the file has not are left out). */
  _nodesOf(keys) {
    const index = keyIndex(this.scene);
    const out = [];
    for (const key of [].concat(keys)) { const n = index.get(key); if (n !== undefined) out.push(n); }
    return out;
  }

  /** Hide the nodes of these keys, with everything below each. @returns {number} nodes changed */
  hide(keys) { return this._nodesOf(keys).reduce((n, node) => n + this.setNode(node, false), 0); }

  /** Show the nodes of these keys, with everything below each. @returns {number} nodes changed */
  show(keys) { return this._nodesOf(keys).reduce((n, node) => n + this.setNode(node, true), 0); }

  /** Show or hide the node of `key` with its subtree: shown when any of it is hidden, else hidden (what a click on an eye does). @returns {boolean} whether it is shown now */
  toggle(key) {
    const [node] = this._nodesOf(key);
    if (node === undefined) return false;
    const now = this.state(node) === 'on';
    this.setNode(node, !now);
    return !now;
  }

  /** Hide the whole scene. @returns {number} nodes changed */
  hideAll() {
    const scene = this.scene;
    if (!scene.graph) return 0;
    return scene.graph.roots.reduce((n, root) => n + this.setNode(root, false), 0);
  }

  /** Show the whole scene. @returns {number} nodes changed */
  showAll() {
    const scene = this.scene;
    if (!scene.graph) return 0;
    return scene.graph.roots.reduce((n, root) => n + this.setNode(root, true), 0);
  }

  /** Hide everything, then show the nodes of these keys with what is below them (Blender's "hide unselected"). @returns {number} nodes changed */
  isolate(keys) {
    const nodes = this._nodesOf(keys);
    if (nodes.length === 0) return 0;
    let n = 0;
    if (!isBroken('isolate-keeps-others')) n += this.hideAll(); // planted break: what is not isolated stays shown
    for (const node of nodes) n += this.setNode(node, true);
    return n;
  }

  /**
   * 'on' when the node and everything below it is shown, 'off' when none of it is, 'mixed' otherwise. The counts are made for all the
   * nodes in one pass and kept for the pair (visibility revision, scene revision).
   */
  state(node) {
    const scene = this.scene;
    const c = this._countsFor(scene);
    if (!c || !(c.size[node] > 0)) return 'on';
    const shown = c.shown[node];
    return shown === c.size[node] ? 'on' : shown === 0 ? 'off' : 'mixed';
  }

  _countsFor(scene) {
    if (!scene.graph || !scene.model) return null;
    const r = this.frame.revisions;
    const key = `${r.visibility}:${r.scene}`;
    if (this._counts && this._counts.key === key && this._counts.scene === scene) return this._counts;
    const n = scene.model.nodes.length;
    const size = new Int32Array(n);
    const shown = new Int32Array(n);
    const order = scene.graph.order;
    const nodes = scene.model.nodes;
    const live = scene.graph.live;
    for (let k = order.length - 1; k >= 0; k--) { // children before parents
      const i = order[k];
      size[i] += 1;
      if (this.isVisible(i)) shown[i] += 1;
      const p = nodes[i].parent;
      if (p >= 0 && live[p]) { size[p] += size[i]; shown[p] += shown[i]; }
    }
    this._counts = { key, scene, size, shown };
    return this._counts;
  }

  /** A scene is shown: a new version of the file keeps what was hidden (the keys it still has), a new file starts all shown. */
  _swapped({ scene, reload }) {
    this._counts = null;
    if (!reload) { this.hidden.clear(); return; }
    if (this.hidden.size === 0 || isBroken('visibility-lost-on-reload')) return; // planted break: the new version is all shown
    const index = keyIndex(scene);
    const model = scene.model;
    const live = scene.graph.live;
    const off = new Uint8Array(model.nodes.length); // nodes to hide
    for (const key of [...this.hidden]) {
      const node = index.get(key);
      if (node === undefined) this.hidden.delete(key); // the file no longer has it
      else off[node] = 1;
    }
    // hide each whole subtree that is hidden through and through with one call, and the other nodes one by one
    const all = new Uint8Array(model.nodes.length); // hidden through and through
    const order = scene.graph.order;
    for (let k = order.length - 1; k >= 0; k--) {
      const i = order[k];
      if (!off[i]) continue;
      all[i] = 1;
      for (const c of model.nodes[i].children) if (live[c] && !all[c]) { all[i] = 0; break; }
    }
    for (const i of order) {
      if (!off[i]) continue;
      const p = model.nodes[i].parent;
      const underFull = p >= 0 && live[p] && all[p];
      if (!underFull) this.frame.setVisible(i, false, { subtree: all[i] === 1 });
    }
  }

  dispose() {
    for (const off of this._off) off();
    this._off = [];
    this.hidden.clear();
    this._counts = null;
    CONTROLLERS.delete(this.frame);
  }
}
