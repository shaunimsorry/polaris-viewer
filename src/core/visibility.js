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
//   vis.onChange(fn)                          // `fn()` after visibility changed: once for a whole `hideAll`, `isolate` or `hide([...])`, however many
//                                             // `frame.setVisible` calls they made (the panels refresh from this, not from the frame's 'visibility' event)
//   vis.batch(() => { ... })                  // the changes made inside tell `onChange` once, at the end
//
// A node hidden together with everything below it (the eye of a group, Hide, Isolate) is remembered as a whole (`tops`): after a reload a child
// the new version added to that group is hidden too. Once a part of such a group is shown again, the group is no longer remembered as a whole.

import { keyIndex } from './selection.js';
import { keyMap, subtreeOf } from './objects.js';
import { NODE_FLAG, STRIDES } from './scene.js';
import { isBroken } from './testhooks.js';

const FLAGS_WORD = 12; // the word of a nodes-table record that holds the flags (scene.js writes them there)

const CONTROLLERS = new WeakMap(); // a frame -> its controller

/** Is node `node` (a glTF node index) drawn by its own flag in `scene`? A node the scene has no slot for counts as shown. (The picture reads the flag of the node itself: setting a subtree writes every node of it.) */
export function nodeShown(scene, node) {
  const slot = scene.nodeSlot ? scene.nodeSlot[node] : -1;
  if (slot === undefined || slot < 0) return true;
  return (scene.tables.nodes.u32[slot * (STRIDES.nodes / 4) + FLAGS_WORD] & NODE_FLAG.VISIBLE) !== 0;
}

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
    this.tops = new Set(); // the keys of the nodes that were hidden together with everything below them, and have not been touched since
    this._counts = null; // { key, size, shown }: per node, the nodes in its subtree and how many are shown
    this._listeners = [];
    this._batch = 0; // how many `batch` calls are open
    this._dirty = false; // a change was made inside a batch: the listeners are told at its end
    this._perCall = false; // planted break `visibility-refresh-per-root`: a batch tells the listeners at every change
    this._off = [frame.on('swap', (e) => this._swapped(e)), frame.on('visibility', () => this._changed())];
  }

  /** Listen to visibility changes: `fn()` runs after a change (once for a batch of them). @returns {() => void} stops listening */
  onChange(fn) {
    this._listeners.push(fn);
    return () => { const i = this._listeners.indexOf(fn); if (i >= 0) this._listeners.splice(i, 1); };
  }

  _changed() {
    if (this._batch > 0 && !this._perCall) { this._dirty = true; return; }
    this._notify();
  }

  _notify() {
    for (const fn of [...this._listeners]) {
      try { fn(); } catch (e) { console.error(e); } // a listener that throws does not stop the others
    }
  }

  _enter() {
    if (this._batch === 0) this._perCall = isBroken('visibility-refresh-per-root'); // planted break: every change inside tells the listeners, as one `frame.setVisible` after another does
    this._batch++;
  }

  /** @param {boolean} tell whether the listeners are told of what changed (a swap is not told: the panels refresh at it themselves) */
  _leave(tell) {
    this._batch--;
    if (this._batch === 0 && this._dirty) { this._dirty = false; if (tell) this._notify(); }
  }

  /** Run `fn`; the changes it makes tell the `onChange` listeners once, when it returns. @returns {*} what `fn` returned */
  batch(fn) {
    this._enter();
    try { return fn(); } finally { this._leave(true); }
  }

  get scene() { return this.frame.scene; }

  /** Is node `node` (a glTF node index) drawn by its own flag? A node the scene has no slot for counts as shown. */
  isVisible(node) { return nodeShown(this.scene, node); }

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
      const key = keys.get(i);
      if (!on && i !== node) this.tops.delete(key); // below a node hidden as a whole: the node stands for them
      if (scene.nodeSlot[i] < 0 || this.isVisible(i) === on) continue;
      changed++;
      if (on) { this.hidden.delete(key); this.tops.delete(key); } else this.hidden.add(key);
    }
    if (!on && subtree) this.tops.add(keys.get(node));
    if (on && changed > 0) { // a part of the groups above is shown: they are no longer hidden as a whole
      for (let p = scene.model.nodes[node].parent; p >= 0 && scene.graph.live[p]; p = scene.model.nodes[p].parent) this.tops.delete(keys.get(p));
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
  hide(keys) { return this.batch(() => this._nodesOf(keys).reduce((n, node) => n + this.setNode(node, false), 0)); }

  /** Show the nodes of these keys, with everything below each. @returns {number} nodes changed */
  show(keys) { return this.batch(() => this._nodesOf(keys).reduce((n, node) => n + this.setNode(node, true), 0)); }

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
    return this.batch(() => scene.graph.roots.reduce((n, root) => n + this.setNode(root, false), 0));
  }

  /** Show the whole scene. @returns {number} nodes changed */
  showAll() {
    const scene = this.scene;
    if (!scene.graph) return 0;
    return this.batch(() => scene.graph.roots.reduce((n, root) => n + this.setNode(root, true), 0));
  }

  /** Hide everything, then show the nodes of these keys with what is below them (Blender's "hide unselected"). @returns {number} nodes changed */
  isolate(keys) {
    const nodes = this._nodesOf(keys);
    if (nodes.length === 0) return 0;
    return this.batch(() => {
      let n = 0;
      if (!isBroken('isolate-keeps-others')) n += this.hideAll(); // planted break: what is not isolated stays shown
      for (const node of nodes) n += this.setNode(node, true);
      return n;
    });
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

  /**
   * A scene is shown: a new version of the file keeps what was hidden (the keys it still has: a group hidden as a whole is hidden as a whole again,
   * so a child the new version added is hidden too), a new file starts all shown. The panels refresh at this swap themselves: no change is told.
   */
  _swapped({ scene, reload }) {
    this._counts = null;
    if (!reload) { this.hidden.clear(); this.tops.clear(); return; }
    if (this.hidden.size === 0 || isBroken('visibility-lost-on-reload')) return; // planted break: the new version is all shown
    const index = keyIndex(scene);
    for (const key of [...this.hidden]) if (!index.has(key)) this.hidden.delete(key); // the file no longer has it
    const tops = [];
    if (isBroken('visibility-new-child-shown')) this.tops.clear(); // planted break: a group is hidden node by node, so a child the new version added is shown
    for (const key of [...this.tops]) { const node = index.get(key); if (node === undefined) this.tops.delete(key); else tops.push(node); }
    this._enter();
    try {
      for (const node of tops) this.setNode(node, false); // each whole subtree with one call, the new children with it
      for (const key of [...this.hidden]) {
        const node = index.get(key);
        if (this.isVisible(node)) this.setNode(node, false, { subtree: false }); // the rest one by one
      }
    } finally { this._leave(false); }
  }

  dispose() {
    for (const off of this._off) off();
    this._off = [];
    this.hidden.clear();
    this.tops.clear();
    this._listeners = [];
    this._counts = null;
    CONTROLLERS.delete(this.frame);
  }
}
