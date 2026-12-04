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

// The rows of the Objects panel (view modes design, section 5.1) as data: the live nodes of a scene as a tree with some branches open, and the
// list of the rows that are shown, in order, for a file that reaches 60,000 nodes. The page draws only the rows that are on screen; this holds all
// of them as typed arrays, made in one pass over the nodes. No page, no GPU.
//
//   const model = createTreeModel(scene);      // roots open, the rest closed
//   model.rowCount;  model.nodeAt(i);  model.depthAt(i);  model.rowOf(node);
//   model.toggle(node);  model.expandTo(node);  model.setSearch('beam');
//   model.childCount(node);  model.label(node);
//   model.posInSet(node);  model.setSize(node);   // the place of a row among its siblings that are shown, and how many there are (for aria-posinset / aria-setsize)
//
// A search shows the nodes whose name holds the text (any case) and the nodes above them, all open; an empty search is the tree as it was.

import { isBroken } from './testhooks.js';

/** The text a row shows for a node: its name, or `(no name)`. */
export const labelOf = (name) => (name === '' ? '(no name)' : name);

export class TreeModel {
  /** @param {object} scene a loaded scene (`model`, `graph`) */
  constructor(scene) {
    const t0 = performance.now();
    this.scene = scene;
    const model = scene.model;
    const graph = scene.graph;
    const n = model ? model.nodes.length : 0;
    this.nodes = model ? model.nodes : [];
    this.live = graph ? graph.live : new Uint8Array(0);
    this.roots = graph ? graph.roots.filter((r) => this.live[r]) : [];
    this.order = graph ? graph.order : [];
    this.kids = new Int32Array(n); // live children of each node
    for (const i of this.order) {
      let c = 0;
      for (const k of this.nodes[i].children) if (this.live[k]) c++;
      this.kids[i] = c;
    }
    this.open = new Uint8Array(n); // 1 where a node's children are shown
    for (const r of this.roots) this.open[r] = 1;
    this.depth = new Int32Array(n);
    for (const i of this.order) {
      const p = this.nodes[i].parent;
      this.depth[i] = p >= 0 && this.live[p] ? this.depth[p] + 1 : 0;
    }
    this._lower = null; // lower-case labels, made at the first search
    this.query = '';
    this.rows = new Int32Array(0);
    this.rowIndex = new Int32Array(n).fill(-1); // node -> its row, -1 when it has none
    this.pos = new Int32Array(n); // node -> its place (from 1) among the siblings that are shown
    this.size = new Int32Array(n); // node -> how many siblings are shown, itself included
    this._rebuild();
    this.buildMs = performance.now() - t0;
  }

  get rowCount() { return this.rows.length; }

  nodeAt(row) { return this.rows[row]; }

  depthAt(row) { return this.depth[this.rows[row]]; }

  childCount(node) { return this.kids[node]; }

  label(node) { return labelOf(this.nodes[node].name); }

  isOpen(node) { return this.open[node] === 1; }

  /** The place of a row (from 1) among the siblings that are shown (the roots are siblings), for `aria-posinset`. */
  posInSet(node) { return this.pos[node]; }

  /** How many siblings are shown, the row's own included, for `aria-setsize`. */
  setSize(node) { return this.size[node]; }

  /** The row of a node, or -1 when it is not shown (a branch above it is closed, or the search does not show it). */
  rowOf(node) { return this.rowIndex[node]; }

  /** Open or close a node's children (a node with none is left as it is). @returns {boolean} whether the rows changed */
  toggle(node, on = this.open[node] !== 1) {
    if (this.kids[node] === 0 || (this.open[node] === 1) === on) return false;
    this.open[node] = on ? 1 : 0;
    this._rebuild();
    return true;
  }

  /** Open every branch above `node`, so that it has a row (unless the search hides it). @returns {number[]} the nodes that were opened (empty: nothing changed) */
  expandTo(node) {
    const opened = [];
    for (let p = this.nodes[node].parent; p >= 0 && this.live[p]; p = this.nodes[p].parent) {
      if (this.open[p] !== 1) { this.open[p] = 1; opened.push(p); }
    }
    if (opened.length) this._rebuild();
    return opened;
  }

  /** The nodes of the branches that are open, for keeping them over a reload (the page maps them to keys). */
  openNodes() {
    const out = [];
    for (const i of this.order) if (this.open[i] === 1 && this.kids[i] > 0) out.push(i);
    return out;
  }

  /** Show the nodes whose label holds `text` (any case) and the ones above them; '' shows the tree. @returns {boolean} whether the rows changed */
  setSearch(text) {
    const q = isBroken('tree-search-keeps-all') ? '' : text.trim().toLowerCase(); // planted break: the search shows every row
    if (q === this.query) return false;
    this.query = q;
    this._rebuild();
    return true;
  }

  _rebuild() {
    const rows = [];
    const place = (list, shown) => { // the places of the siblings in `list` that are shown (all of them when `shown` is null)
      let count = 0;
      for (const c of list) if (this.live[c] && (shown === null || shown[c])) this.pos[c] = ++count;
      for (const c of list) if (this.live[c] && (shown === null || shown[c])) this.size[c] = count;
    };
    if (this.query === '') {
      const stack = [];
      place(this.roots, null);
      for (let k = this.roots.length - 1; k >= 0; k--) stack.push(this.roots[k]);
      while (stack.length) {
        const i = stack.pop();
        rows.push(i);
        if (this.open[i] === 1 && this.kids[i] > 0) {
          const kids = this.nodes[i].children;
          place(kids, null);
          for (let k = kids.length - 1; k >= 0; k--) if (this.live[kids[k]]) stack.push(kids[k]);
        }
      }
    } else {
      if (!this._lower) {
        this._lower = new Array(this.nodes.length);
        for (const i of this.order) this._lower[i] = labelOf(this.nodes[i].name).toLowerCase();
      }
      const n = this.nodes.length;
      const shown = new Uint8Array(n); // 1: matches, 2: has a match below it
      for (let k = this.order.length - 1; k >= 0; k--) { // children before parents
        const i = this.order[k];
        if (this._lower[i].includes(this.query)) shown[i] |= 1;
        if (shown[i] !== 0) {
          const p = this.nodes[i].parent;
          if (p >= 0 && this.live[p]) shown[p] |= 2;
        }
      }
      const stack = [];
      place(this.roots, shown);
      for (let k = this.roots.length - 1; k >= 0; k--) if (shown[this.roots[k]]) stack.push(this.roots[k]);
      while (stack.length) {
        const i = stack.pop();
        rows.push(i);
        const kids = this.nodes[i].children;
        place(kids, shown);
        for (let k = kids.length - 1; k >= 0; k--) if (this.live[kids[k]] && shown[kids[k]]) stack.push(kids[k]);
      }
    }
    this.rowIndex.fill(-1);
    this.rows = Int32Array.from(rows);
    for (let r = 0; r < this.rows.length; r++) this.rowIndex[this.rows[r]] = r;
  }
}

/** The tree model of `scene`. */
export function createTreeModel(scene) {
  return new TreeModel(scene);
}
