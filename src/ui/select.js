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

// Click to select (view modes design, sections 5.3 and 6.2) and the object actions the Info panel and the tree share. A left click (under 4 px, told
// from a drag by the platform input) picks the object under the pointer and selects it; Shift+click adds it, or takes it out when it is already
// selected; a click on the sky clears the selection (Shift+click on the sky changes nothing). Nothing is picked while the mouse is captured
// (Walk, Drive, Free). The handlers are registered for the actions `select` and `select.extend` and return `true` when they take the click, so a
// handler registered later (Measure) comes first and can take it instead.
//
// The actions `object.hide`, `object.showAll` and `object.isolate` are registered here with their handlers (the buttons of the Info panel and of the
// tree call them through the registry); the key rows for H, Alt+H and Shift+H wait for the owner (D1), and when they come the table is the only edit.

import { isBroken } from '../core/testhooks.js';
import { visibilityOf } from '../core/visibility.js';
import { boxOfSubtrees } from '../core/objects.js';
import { keyIndex } from '../core/selection.js';

/**
 * Where a click on the page is in the pixels of the picture (the target of the frame): the CSS pixels of the click, scaled by the size of the canvas on
 * the page (`x = (clientX - left) * canvas.width / rect.width`: never by devicePixelRatio, the canvas size is rounded).
 */
export function canvasPoint(canvas, clientX, clientY) {
  const rect = canvas.getBoundingClientRect();
  if (!(rect.width > 0) || !(rect.height > 0)) return null;
  return { x: (clientX - rect.left) * canvas.width / rect.width, y: (clientY - rect.top) * canvas.height / rect.height };
}

/**
 * Frame the subtrees of `keys` in the view (the box of everything below them, as the Frame button and a double click in the tree do).
 * @returns {boolean} whether there was a box to frame
 */
export function frameKeys(ctx, keys) {
  const scene = ctx.frame.scene;
  const index = keyIndex(scene);
  const nodes = [].concat(keys).map((k) => index.get(k)).filter((n) => n !== undefined);
  const box = nodes.length ? boxOfSubtrees(scene, nodes) : null;
  if (!box) return false;
  const ok = ctx.frame.flycam.frameBox(box.min, box.max, ctx.frame.aspect);
  if (ok) {
    if (typeof document !== 'undefined') for (const b of document.querySelectorAll('[data-mode]')) b.setAttribute('aria-pressed', String(b.dataset.mode === ctx.frame.flycam.mode)); // the camera mode buttons, as the page keeps them
    ctx.frame.wake();
  }
  return ok;
}

/**
 * Register the click-to-select handlers and the object actions.
 * @param {object} ctx the panel context (frame, keys, input, picker, selection; `canvas` may name the canvas, else the element with id "canvas")
 * @param {{ onPick?(pick: object | null): void }} [o] `onPick` is told of every click that was answered: the pick of an object (`{ key, position, distance, ... }`), or null for the sky
 * @returns {{ last(): object | null, dispose(): void }} `last()` is the last pick that hit an object
 */
export function wireSelect(ctx, { onPick = () => {} } = {}) {
  const keys = ctx.keys;
  let lastPick = null;
  let order = 0; // clicks answered in the order they were made: an answer that comes after a newer click's is dropped

  const canvas = () => ctx.canvas || (typeof document !== 'undefined' ? document.getElementById('canvas') : null);

  const click = (g, extend) => {
    const picker = ctx.picker;
    const selection = ctx.selection;
    if (!picker || !selection) return false; // not ready: nothing takes the click
    if (ctx.input && typeof ctx.input.locked === 'function' && ctx.input.locked() && !isBroken('select-picks-under-lock')) return false; // the mouse is captured: a click looks, it does not pick (planted break: it picks)
    const el = canvas();
    const p = el ? canvasPoint(el, g.x, g.y) : null;
    if (!p) return false;
    const mine = ++order;
    picker.request(p).then((r) => {
      if (mine !== order || r.stale) return; // a newer click, or the scene changed while the pick was on the GPU
      if (!r.hit) {
        if (r.error) return;
        if (!extend) { lastPick = null; selection.clear(); onPick(null); }
        return;
      }
      lastPick = { key: r.key, node: r.node, name: r.name, position: r.position, distance: r.distance, eye: r.eye, triangle: r.triangle, material: r.material, roundTripMs: r.roundTripMs };
      if (!extend) selection.set([r.key]);
      else if (isBroken('select-extend-replaces')) selection.set([r.key]); // planted break: Shift+click replaces the selection
      else selection.toggle(r.key);
      onPick(lastPick);
    }, () => {});
    return true;
  };
  const offs = [keys.on('select', (g) => click(g, false)), keys.on('select.extend', (g) => click(g, true))];

  const vis = visibilityOf(ctx.frame);
  const selected = () => (ctx.selection ? ctx.selection.keys() : []);
  offs.push(
    keys.on('object.hide', () => { vis.hide(selected()); return true; }),
    keys.on('object.showAll', () => { vis.showAll(); return true; }),
    keys.on('object.isolate', () => { vis.isolate(selected()); return true; }),
  );

  return {
    last: () => lastPick,
    dispose() { for (const off of offs) off(); offs.length = 0; order++; },
  };
}
