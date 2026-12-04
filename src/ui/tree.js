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

// The Objects panel (T): the group tree with a search box, an eye toggle on each row (it shows or hides the object and everything below it), the name
// and the number of children; a click selects, Shift or Ctrl+click adds or takes out, a double click frames. Drawn for the rows that are on screen
// only: a file of 60,000 nodes has 60,000 rows in the model (src/core/treemodel.js) and about thirty elements on the page. Selection and visibility
// are kept by node key (src/core/selection.js, src/core/visibility.js), so they survive a reload, and the branches that were open stay open.
// The container is `#treeBody` in index.html; this fills it.
//
// Keys, with the list focused: Up and Down move along the rows, Home and End go to the first and last, Right opens a branch (and goes into it), Left
// closes it (and goes up to its parent), Enter or Space selects the row. The list is a `tree` of `treeitem`s; the row that the arrows are on is
// `aria-activedescendant`.

import { createTreeModel } from '../core/treemodel.js';
import { keyMap } from '../core/objects.js';
import { keyIndex } from '../core/selection.js';
import { visibilityOf } from '../core/visibility.js';
import { isBroken } from '../core/testhooks.js';
import { frameKeys } from './select.js';

/** The height of a row in CSS pixels, and the rows drawn beyond each edge of the list. */
export const ROW_HEIGHT = 24;
export const OVERSCAN = 2;
const STYLE_ID = 'polaris-tree-style';
const CSS = `
.polaris-tree .tree-search { width: 100%; background: var(--bg); color: var(--text); border: 1px solid var(--line); border-radius: 6px; padding: 4px 8px; font: inherit; }
.polaris-tree .tree-search:focus-visible, .polaris-tree .tree-scroll:focus-visible { outline: 2px solid #6aa7ff; outline-offset: 1px; }
.polaris-tree .tree-summary { color: var(--dim); margin: 4px 0; min-height: 1.4em; }
.polaris-tree .tree-scroll { position: relative; overflow-x: hidden; overflow-y: auto; height: calc(100vh - var(--bar-h, 52px) - 150px); min-height: 120px; border: 1px solid var(--line); border-radius: 6px; }
.polaris-tree .tree-spacer { position: relative; width: 100%; }
.polaris-tree .tree-row { position: absolute; left: 0; right: 0; height: ${ROW_HEIGHT}px; display: flex; align-items: center; gap: 4px; padding-right: 6px; white-space: nowrap; cursor: default; }
.polaris-tree .tree-row:hover { background: #2a2f38; }
.polaris-tree .tree-row[aria-selected="true"] { background: #2b4268; }
.polaris-tree .tree-row[data-active="true"] { box-shadow: inset 0 0 0 1px #6aa7ff; }
.polaris-tree .tree-row[data-state="off"] .label, .polaris-tree .tree-row[data-state="off"] .count { opacity: 0.45; }
.polaris-tree .tree-row .twisty { width: 14px; text-align: center; color: var(--dim); flex: none; }
.polaris-tree .tree-row .eye { flex: none; width: 20px; height: 20px; padding: 0; border: 0; background: transparent; color: var(--text); cursor: pointer; border-radius: 4px; font: inherit; line-height: 1; }
.polaris-tree .tree-row .eye:hover { background: #3a414d; }
.polaris-tree .tree-row .eye:focus-visible { outline: 2px solid #6aa7ff; }
.polaris-tree .tree-row .label { overflow: hidden; text-overflow: ellipsis; }
.polaris-tree .tree-row .count { color: var(--dim); flex: none; }
`;

const EYE = { on: '●', off: '○', mixed: '◐' }; // a full, an empty and a half circle

function ensureStyle(doc) {
  if (doc.getElementById(STYLE_ID)) return;
  const s = doc.createElement('style');
  s.id = STYLE_ID;
  s.textContent = CSS;
  doc.head.append(s);
}

/**
 * Fill the Objects panel.
 * @param {HTMLElement} el the panel's body
 * @param {object} ctx the panel context (src/ui/panelcontext.js): the frame, the key registry and the selection
 * @returns {{ dispose(): void, render(): void, model(): object | null, rowElements(): HTMLElement[], scroller: HTMLElement, search(text: string): void, reveal(key: string): boolean }}
 */
export function mountTree(el, ctx) {
  const doc = el.ownerDocument;
  ensureStyle(doc);
  el.classList.add('polaris-tree');
  const frame = ctx.frame;
  const selection = ctx.selection;
  const vis = visibilityOf(frame);
  const make = (tag, props = {}, ...kids) => { const n = doc.createElement(tag); Object.assign(n, props); n.append(...kids); return n; };

  const input = make('input', { type: 'search', className: 'tree-search', placeholder: 'Search objects' });
  input.setAttribute('aria-label', 'Search objects');
  const summary = make('div', { className: 'tree-summary', role: 'status' });
  const scroller = make('div', { className: 'tree-scroll', tabIndex: 0, role: 'tree' });
  scroller.setAttribute('aria-label', 'Objects');
  scroller.setAttribute('aria-multiselectable', 'true');
  const spacer = make('div', { className: 'tree-spacer' });
  scroller.append(spacer);
  el.append(input, summary, scroller);

  let model = null;
  let activeNode = -1; // the row the arrow keys are on
  let fromTree = false; // the selection is being changed by a click here: the list does not scroll to it
  let total = 0;
  const open = new Map(); // key -> whether its branch is open, for what the user opened or closed (kept over a reload)
  const pool = []; // the row elements that exist

  const keyOf = (node) => keyMap(frame.scene).get(node);

  function makeRow() {
    const row = make('div', { className: 'tree-row', role: 'treeitem' });
    const twisty = make('span', { className: 'twisty' });
    twisty.setAttribute('aria-hidden', 'true');
    const eye = make('button', { type: 'button', className: 'eye', tabIndex: -1 });
    eye.dataset.part = 'eye';
    twisty.dataset.part = 'twisty';
    row.append(twisty, eye, make('span', { className: 'label' }), make('span', { className: 'count' }));
    return row;
  }

  function paint(row, r) {
    const node = model.nodeAt(r);
    const kids = model.childCount(node);
    const state = vis.state(node);
    const label = model.label(node);
    const key = keyOf(node);
    row.dataset.node = String(node);
    row.id = `tree-row-${node}`;
    row.style.top = `${r * ROW_HEIGHT}px`;
    row.style.paddingLeft = `${4 + Math.min(model.depthAt(r), 14) * 12}px`;
    row.title = key;
    row.dataset.state = state;
    row.setAttribute('aria-level', String(model.depthAt(r) + 1));
    row.setAttribute('aria-posinset', String(r + 1));
    row.setAttribute('aria-setsize', String(model.rowCount));
    if (kids > 0) row.setAttribute('aria-expanded', String(model.isOpen(node))); else row.removeAttribute('aria-expanded');
    row.setAttribute('aria-selected', String(Boolean(selection && selection.has(key))));
    row.dataset.active = String(node === activeNode);
    row.children[0].textContent = kids > 0 ? (model.isOpen(node) ? '▾' : '▸') : '';
    const eye = row.children[1];
    eye.textContent = EYE[state];
    eye.setAttribute('aria-label', `${state === 'on' ? 'Hide' : 'Show'} ${label}`);
    eye.dataset.state = state;
    row.children[2].textContent = label;
    row.children[3].textContent = kids > 0 ? `(${kids})` : '';
  }

  /** Draw the rows that are on screen (and `OVERSCAN` beyond each edge), reusing the elements. */
  function render() {
    if (!model) return;
    const rows = model.rowCount;
    spacer.style.height = `${rows * ROW_HEIGHT}px`;
    const height = scroller.clientHeight;
    let first = Math.max(0, Math.floor(scroller.scrollTop / ROW_HEIGHT) - OVERSCAN);
    let last = Math.min(rows - 1, Math.ceil((scroller.scrollTop + height) / ROW_HEIGHT) + OVERSCAN);
    if (height === 0) last = first - 1; // the panel is closed: nothing to draw until it has a size
    if (isBroken('tree-renders-all-rows')) { first = 0; last = rows - 1; } // planted break: every row has an element
    const count = Math.max(0, last - first + 1);
    while (pool.length < count) { const row = makeRow(); pool.push(row); spacer.append(row); }
    while (pool.length > count) pool.pop().remove();
    for (let k = 0; k < count; k++) paint(pool[k], first + k);
    if (activeNode >= 0 && model.rowOf(activeNode) >= 0) scroller.setAttribute('aria-activedescendant', `tree-row-${activeNode}`); else scroller.removeAttribute('aria-activedescendant');
    summary.textContent = model.query === '' ? `${total.toLocaleString('en-US')} objects` : `${rows.toLocaleString('en-US')} of ${total.toLocaleString('en-US')} objects match`;
  }

  /** Make the model for the scene shown. `keepOpen`: the branches the user opened or closed stay as they were (a reload). */
  function rebuild({ keepOpen }) {
    const scene = frame.scene;
    model = createTreeModel(scene);
    total = model.order.length;
    if (!keepOpen) open.clear();
    else if (scene.model) { // (a scene that was emptied has no keys: what was open waits for the swap that follows)
      const index = keyIndex(scene);
      for (const [key, on] of [...open]) {
        const node = index.get(key);
        if (node === undefined) open.delete(key); else model.toggle(node, on);
      }
    }
    if (input.value !== '') model.setSearch(input.value);
    if (activeNode >= 0 && !(activeNode < model.nodes.length && model.live[activeNode])) activeNode = -1;
    render();
  }

  function reveal(key) {
    if (!model) return false;
    const node = keyIndex(frame.scene).get(key);
    if (node === undefined) return false;
    for (const p of model.expandTo(node)) open.set(keyOf(p), true);
    const r = model.rowOf(node);
    if (r < 0) return false;
    const top = r * ROW_HEIGHT;
    const height = scroller.clientHeight;
    if (height === 0) scroller.scrollTop = Math.max(0, top - 4 * ROW_HEIGHT); // the panel is closed and has no height yet: near the row will do
    else if (top < scroller.scrollTop) scroller.scrollTop = top;
    else if (top + ROW_HEIGHT > scroller.scrollTop + height) scroller.scrollTop = top + ROW_HEIGHT - height;
    return true;
  }

  function toggleOpen(node, on) {
    if (model.toggle(node, on)) open.set(keyOf(node), model.isOpen(node));
    render();
  }

  function choose(node, ev) {
    if (!selection) return;
    const key = keyOf(node);
    activeNode = node;
    fromTree = true;
    try {
      if (ev && (ev.shiftKey || ev.ctrlKey || ev.metaKey)) selection.toggle(key); else selection.set([key]);
    } finally { fromTree = false; }
    render();
  }

  scroller.addEventListener('click', (ev) => {
    const rowEl = ev.target.closest('.tree-row');
    if (!rowEl || !model) return;
    const node = Number(rowEl.dataset.node);
    const part = ev.target.closest('[data-part]');
    if (part && part.dataset.part === 'eye') { vis.toggle(keyOf(node)); scroller.focus({ preventScroll: true }); return; }
    if (part && part.dataset.part === 'twisty') { toggleOpen(node); return; }
    choose(node, ev);
  });
  scroller.addEventListener('dblclick', (ev) => {
    const rowEl = ev.target.closest('.tree-row');
    if (!rowEl || !model || ev.target.closest('[data-part]')) return;
    const node = Number(rowEl.dataset.node);
    if (selection) { fromTree = true; try { selection.set([keyOf(node)]); } finally { fromTree = false; } }
    frameKeys(ctx, [keyOf(node)]);
    render();
  });
  scroller.addEventListener('scroll', render);

  function moveTo(row) {
    if (!model || model.rowCount === 0) return;
    const r = Math.max(0, Math.min(model.rowCount - 1, row));
    activeNode = model.nodeAt(r);
    reveal(keyOf(activeNode));
    render();
  }
  scroller.addEventListener('keydown', (ev) => {
    if (!model || ev.altKey || ev.ctrlKey || ev.metaKey) return;
    const cur = activeNode >= 0 ? model.rowOf(activeNode) : -1;
    const stop = () => { ev.preventDefault(); ev.stopPropagation(); }; // the arrows are for the list, not for the camera
    switch (ev.code) {
      case 'ArrowDown': stop(); moveTo(cur < 0 ? 0 : cur + 1); break;
      case 'ArrowUp': stop(); moveTo(cur < 0 ? 0 : cur - 1); break;
      case 'Home': stop(); moveTo(0); break;
      case 'End': stop(); moveTo(model.rowCount - 1); break;
      case 'ArrowRight': {
        stop();
        if (cur < 0) { moveTo(0); break; }
        if (model.childCount(activeNode) > 0 && !model.isOpen(activeNode)) toggleOpen(activeNode, true);
        else if (cur + 1 < model.rowCount && model.depthAt(cur + 1) > model.depthAt(cur)) moveTo(cur + 1);
        break;
      }
      case 'ArrowLeft': {
        stop();
        if (cur < 0) break;
        if (model.childCount(activeNode) > 0 && model.isOpen(activeNode) && model.query === '') toggleOpen(activeNode, false);
        else {
          const p = model.nodes[activeNode].parent;
          if (p >= 0 && model.live[p] && model.rowOf(p) >= 0) moveTo(model.rowOf(p));
        }
        break;
      }
      case 'Enter': case 'Space': stop(); if (activeNode >= 0) choose(activeNode, ev); break;
      default:
    }
  });

  input.addEventListener('input', () => {
    if (!model) return;
    model.setSearch(input.value);
    scroller.scrollTop = 0;
    render();
  });

  const offs = [
    frame.on('swap', (e) => rebuild({ keepOpen: e.reload })),
    frame.on('reset', () => rebuild({ keepOpen: true })),
    frame.on('visibility', render),
    frame.on('selection', () => {
      if (!fromTree && selection && selection.active !== null && model) { reveal(selection.active); activeNode = keyIndex(frame.scene).get(selection.active) ?? activeNode; }
      render();
    }),
  ];
  let sizes = null;
  if (typeof ResizeObserver !== 'undefined') { sizes = new ResizeObserver(render); sizes.observe(scroller); }
  rebuild({ keepOpen: false });

  return {
    scroller,
    render,
    model: () => model,
    rowElements: () => [...pool],
    search(text) { input.value = text; input.dispatchEvent(new Event('input')); },
    reveal,
    dispose() {
      for (const off of offs) off();
      if (sizes) sizes.disconnect();
      input.remove();
      summary.remove();
      scroller.remove();
      el.classList.remove('polaris-tree');
    },
  };
}
