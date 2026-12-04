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

// The view keys and the mouse routes that move the view (view modes design, sections 5.2 and 5.3; owner decisions D2 and D6): what the
// table of src/ui/keys.js names, done. It registers handlers with the key registry and never edits the table.
//
//   view.front back right left top bottom   Numpad 1, 3, 7 and, with Ctrl, the opposite side. These are always Blender's views (Front looks along +Y of
//                                           Blender's axes), whatever the axis preset is: the preset (src/core/axes.js) changes labels only, and a key does
//                                           not move with a label
//   view.show { id }                        the widget's click on an axis end: the view `id` of `VIEWS` (src/core/camera.js)
//   view.flip                               Numpad 9, as Blender's: a view along an axis goes to its opposite; any other turns 180 degrees round the vertical and keeps its elevation
//   view.orbitLeft Right Up Down            Numpad 4, 6, 8, 2: a step of 15 degrees (a held key repeats)
//   view.zoomIn view.zoomOut                Numpad + and -: a notch of the wheel (a held key repeats)
//   view.camera                             Numpad 0: the file's first camera
//   view.frame                              F: the selection, or everything shown when nothing is selected (what is hidden is not framed)
//   view.frameSelected                      Numpad .: the selection (nothing happens when nothing is selected)
//   view.orbit, view.pan, view.zoom         the drags: the left and middle buttons orbit, Shift+middle and the right button pan, Ctrl+middle zooms
//   view.ortho                              Numpad 5: not registered yet (job J11); the Help says "(not yet)"
//
// Every one of them leaves a fly mode the way a mode button does: it asks the page for the action `camera.orbit`, which goes through the page's
// mode switch (the hooks of src/ui/panelcontext.js, the pointer lock, the mode buttons), and only then moves the view. The fly camera's own
// `viewFrom`, `frameBox`, `pan` and `orbitStep` would switch to Orbit by themselves, behind the page's back: the Walk button would stay pressed and
// the mouse stay captured. A key asks even when the mode reads Orbit: a choice of Walk may be pending (its steps before the mode change are not
// all quick), and the ask overtakes it. A key or a drag that has nothing to do (Numpad 0 with no camera in the file, Numpad . with nothing selected,
// F with nothing shown) leaves the mode alone. Home is the action `view.home` and is the page's already. The drags of the middle and right button
// are read only while the mouse is not captured (the input drops every press under the pointer lock), so from Walk, Drive or Free they work only
// before the first click, or after Esc.

import { isBroken } from '../core/testhooks.js';
import { ORBIT_STEP } from '../core/flycam.js';
import { VIEWS, viewAngles } from '../core/camera.js';
import { VIEW_ROLES, viewIdFor } from '../core/axes.js';
import { boxOfNodes } from '../core/objects.js';
import { nodeShown } from '../core/visibility.js';
import { frameKeys } from './select.js';
import { axisSettings } from './axis.js';

export const ORBIT_RADIANS_PER_PIXEL = 0.005;
/** One pixel of a Ctrl+middle drag is this many units of a wheel's `deltaY` (a notch of the wheel is 100). */
export const ZOOM_WHEEL_PER_PIXEL = 4;
/** The `deltaY` of a notch of the wheel: one press of Numpad + or - is one notch. */
export const ZOOM_KEY_WHEEL = 100;
/** A mode switch with only quick steps ends within this many turns of the microtask queue; after them the view action polls with a timer. */
const SWITCH_TURNS = 20;
/** How long (ms) a view action waits for the mode to become Orbit before it gives up, and how often (ms) it looks. */
const SWITCH_WAIT_MS = 1000;
const SWITCH_POLL_MS = 4;

/** The id of the view of `VIEWS` that the camera is looking from now (the same pitch and yaw), or null when it is not one of them. */
export function currentViewId(camera) {
  const same = (a, b) => Math.abs(Math.sin((a - b) / 2)) < 1e-6; // angles, round the circle
  for (const id of Object.keys(VIEWS)) {
    const v = viewAngles(id);
    if (Math.abs(camera.pitch - v.pitch) < 1e-6 && same(camera.yaw, v.yaw)) return id;
  }
  return null;
}

/** The view of `VIEWS` that looks the opposite way to `id`. */
function oppositeOf(id) {
  const f = VIEWS[id].forward;
  return Object.keys(VIEWS).find((o) => VIEWS[o].forward.every((v, k) => v === (f[k] === 0 ? 0 : -f[k])));
}

/**
 * The box of what is shown: the meshes of the nodes that are not hidden, or the file's box when nothing says which are (a scene without a node table).
 * @returns {{ min: number[], max: number[] } | null} null when there is no file, or everything is hidden
 */
function shownBox(scene) {
  const info = scene && scene.info;
  const whole = info && info.box && info.box.min && info.box.max ? info.box : null;
  if (!scene || !scene.model || !scene.graph || isBroken('frame-all-includes-hidden')) return whole; // planted break: hidden objects are framed too
  const shown = [];
  for (let n = 0; n < scene.model.nodes.length; n++) if (scene.graph.live[n] && nodeShown(scene, n)) shown.push(n);
  return boxOfNodes(scene, shown);
}

/**
 * Register the handlers of the view actions.
 * @param {object} keys the key registry
 * @param {{ frame: object, selection?: object | null, canvas?: object, axisSettings?: object }} ctx the panel context (src/ui/panelcontext.js);
 *   `canvas` names the canvas (the element with id "canvas" otherwise); `axisSettings` is another setting than the page's (tests)
 * @returns {{ dispose(): void }}
 */
export function registerNavKeys(keys, ctx) {
  const settings = () => ctx.axisSettings || axisSettings();
  const frame = () => ctx.frame;
  const offs = [];
  const on = (action, fn) => offs.push(keys.on(action, fn));

  const wake = () => { if (typeof frame().wake === 'function') frame().wake(); };

  let disposed = false;
  const timers = new Set();

  /** `fn` once the mode reads Orbit: looked at each turn of the microtask queue for a few turns, then by a timer, for about a second. */
  const whenOrbit = (fn) => {
    const fc = frame().flycam;
    const until = Date.now() + SWITCH_WAIT_MS;
    let turns = 0;
    const poll = () => {
      if (disposed) return;
      if (fc.mode === 'orbit') { fn(); return; }
      if (Date.now() >= until) return;
      if (turns++ < SWITCH_TURNS) { Promise.resolve().then(poll); return; }
      if (isBroken('in-orbit-gives-up-early')) return; // planted break: a switch whose steps are not quick (a timer, a read-back) is given up
      const t = setTimeout(() => { timers.delete(t); poll(); }, SWITCH_POLL_MS);
      timers.add(t);
    };
    poll();
  };

  /**
   * Run `fn` once the view is in Orbit: the page's own switch is asked (`camera.orbit` through the registry, which goes through the hooks, the pointer lock and
   * the buttons), and `fn` runs when the mode is Orbit (the steps before a mode change are not all quick). `settle` false (a drag): in Orbit `fn` runs at once,
   * and a choice of Walk that is pending is not overtaken; a key (`settle` true) asks even then, which overtakes a pending choice.
   */
  const inOrbit = (fn, { settle = true } = {}) => {
    const fc = frame().flycam;
    if (isBroken('view-key-bypasses-mode-switch')) { fn(); return; } // planted break: the fly camera switches by itself, behind the page's back
    if (fc.mode === 'orbit' && (!settle || isBroken('view-key-ignores-pending-mode'))) { fn(); return; } // planted break: a pending choice of Walk is not overtaken
    if (!keys.dispatch('camera.orbit', { source: 'view' })) { fn(); return; } // nothing handles the mode switch (no page): the camera does it
    if (fc.mode === 'orbit') fn();
    else whenOrbit(fn);
  };

  /** A key's action: the key press is the page's no more (the browser does not also use it), the handler takes the event. */
  const take = (fn) => (detail) => {
    if (detail && detail.event && typeof detail.event.preventDefault === 'function') detail.event.preventDefault();
    fn(detail || {});
    return true;
  };

  const show = (id) => inOrbit(() => { frame().flycam.viewFrom(id); wake(); });
  // always Blender's views, whatever the preset (every preset names the same physical views); planted break: Front and Back are exchanged
  const swapped = { front: 'back', back: 'front' };
  for (const role of VIEW_ROLES) on(`view.${role}`, take(() => show(viewIdFor('blender', isBroken('numpad-front-back-swapped') && swapped[role] ? swapped[role] : role))));
  on('view.show', take((d) => { if (Object.hasOwn(VIEWS, d.id)) show(d.id); }));

  on('view.flip', take(() => inOrbit(() => {
    const fc = frame().flycam;
    const id = currentViewId(fc.camera);
    if (id) fc.viewFrom(oppositeOf(id));
    else fc.orbitStep(12, isBroken('flip-mirrors-pitch') ? (2 * fc.camera.pitch) / ORBIT_STEP : 0); // 180 degrees round the vertical, the elevation kept (planted break: the height of the eye mirrored)
    wake();
  })));

  const step = (turns, lifts) => take(() => inOrbit(() => { frame().flycam.orbitStep(turns, lifts); wake(); }));
  on('view.orbitLeft', step(-1, 0));
  on('view.orbitRight', step(1, 0));
  on('view.orbitUp', step(0, 1));
  on('view.orbitDown', step(0, -1));

  const zoom = (sign) => take(() => inOrbit(() => { frame().flycam.wheel(sign * ZOOM_KEY_WHEEL * (isBroken('zoom-key-wrong-way') ? -1 : 1)); wake(); })); // planted break: + moves away
  on('view.zoomIn', zoom(-1));
  on('view.zoomOut', zoom(1));

  on('view.camera', take(() => {
    const info = frame().scene && frame().scene.info;
    if (!(info && info.cameras && info.cameras.length) && !isBroken('camera-key-leaves-mode')) return; // no camera in the file: nothing to cut to, and the mode stays (planted break: it is left first)
    inOrbit(() => { if (frame().useCameraAt(0)) wake(); });
  }));

  /**
   * What F (`all`) or Numpad . frames, as a function that does it, or null when there is nothing to frame (the mode is left alone then): the selection,
   * or with `all` and nothing selected the box of what is shown.
   */
  const framing = (all) => {
    const selected = ctx.selection ? ctx.selection.keys() : [];
    if (selected.length) return () => frameKeys(ctx, selected);
    if (!all || isBroken('frame-empty-selection')) return null; // planted break: with nothing selected F does nothing
    const box = shownBox(frame().scene);
    if (!box) return null;
    return () => { const ok = frame().flycam.frameBox(box.min, box.max, frame().aspect); if (ok) wake(); return ok; };
  };
  const frameKey = (all) => take(() => {
    const go = framing(all);
    if (go || isBroken('frame-key-leaves-mode')) inOrbit(() => { if (go) go(); }); // planted break: the mode is left even when nothing is framed
  });
  on('view.frame', frameKey(true));
  on('view.frameSelected', frameKey(false));

  // the drags: the registry's gesture is `{ type: 'drag', phase: 'start' | 'move' | 'end', button, dx, dy, mode, ... }` (pixels of the page)
  const canvasHeight = () => {
    const el = ctx.canvas || (typeof document !== 'undefined' ? document.getElementById('canvas') : null);
    const r = el && el.getBoundingClientRect ? el.getBoundingClientRect() : null;
    return r && r.height > 0 ? r.height : frame().size.height;
  };
  /** A drag handler: `fn(g)` for the start and the moves, once the view is in Orbit; the end only closes it. The left button in a fly mode is the pointer lock's, not a drag. */
  const drag = (fn) => (g) => {
    if (g.button === 0 && g.mode !== 'orbit') return false;
    if (g.phase !== 'end') inOrbit(() => { fn(g); wake(); }, { settle: false });
    return true;
  };
  if (!isBroken('middle-drag-unrouted')) { // planted break: the drags of the view are not registered
    on('view.orbit', drag((g) => frame().flycam.orbit(-g.dx * ORBIT_RADIANS_PER_PIXEL, g.dy * ORBIT_RADIANS_PER_PIXEL)));
    // a drag takes hold of the picture: the picture follows the pointer, so the camera goes the other way
    on('view.pan', drag((g) => { const h = canvasHeight(); frame().flycam.pan(-g.dx / h, g.dy / h); }));
    on('view.zoom', drag((g) => frame().flycam.wheel(g.dy * ZOOM_WHEEL_PER_PIXEL)));
  }

  return {
    dispose() {
      disposed = true;
      for (const t of timers) clearTimeout(t);
      timers.clear();
      for (const off of offs) off();
      offs.length = 0;
    },
  };
}
