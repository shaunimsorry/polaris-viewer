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

// The names of the axes: a setting with presets (view modes design, section 12, decision D6). The picture and the data are glTF's
// (Y up, the camera of a file looks along -Z, a file's front faces +Z) whatever the preset; a preset only says what the three axes
// are CALLED and in which direction each one counts, so a person who works in Blender, Maya or a Z-up, X-forward game engine reads the axis widget, the names
// of the views, the size of an object and (later) the measure's differences in the names they know.
//
// One table maps glTF's axes to each preset's: the preset's axis X, Y and Z is `sign * (glTF axis `from`)`. Nothing here changes a
// number that is stored or drawn: `toPreset` turns a shown delta or size into the preset's axes, and that is all it is for.
//
//   preset   up   how its axes are made from glTF's (x, y, z)           handed   its front view looks along
//   blender  Z    X = x,  Y = -z, Z = y   (-Y is forward)               right    +Y
//   maya     Y    X = x,  Y = y,  Z = z   (+Z toward the viewer)        right    -Z
//   zup-xfwd-lh   Z    X = z,  Y = -x, Z = y   (X forward, Y to the right)   left     +X
//   gltf     Y    X = x,  Y = y,  Z = z   (+Z toward the viewer)        right    -Z
//
// The front of a file faces +Z in glTF. Blender's front faces -Y, so Y = -z; the third preset's faces +X, so X = z, and a character that faces +X
// has +Y on its right, which is glTF's -x, so Y = -x: that sign makes the system left-handed, as that convention is.
//
// OPEN QUESTION (the zup-xfwd-lh row, unverified): that row of the table is the owner's literal "X forward, Y right, Z up". It could not be checked against
// the engine's own tools (a documentation page did not state the glTF importer's axis mapping). From memory, not from a source: such an engine's glTF importer
// may map a file's axes as X = x, Y = z, Z = y, so the same file would face +Y there, not +X as this row says. The chooser therefore calls the
// preset "Z up, X forward (left-handed, unverified)". If the importer's mapping is wanted instead, only this row, its `views` and its test lines change. The owner is to check.
//
// The views are named by what each preset calls them: Blender's Front looks along +Y (the camera is at the front of the thing), the third preset's
// Front looks along +X. `viewIdFor` finds the view of `VIEWS` (src/core/camera.js, which names the physical views) that a preset's name
// stands for. The view keys do NOT use it for the preset chosen: the numpad always goes to Blender's views (the lead's decision), and only
// the names in the widget's screen-reader text and the Help follow the preset.
//
// Browser-free: the setting is kept in a `storage` the caller gives (the page gives it localStorage).

import { VIEWS } from './camera.js';
import { isBroken } from './testhooks.js';

export const DEFAULT_PRESET = 'blender';
/** The key the setting is kept under in the storage. */
export const PRESET_STORAGE_KEY = 'polaris.axes';

const unit = (from, sign) => { const v = [0, 0, 0]; v[from] = sign; return v; };

/**
 * `axes`: the preset's X, Y, Z as `[name, from, sign]` (the axis is `sign` times glTF's axis number `from`).
 * `views`: for each role of a view (front, back, right, left, top, bottom) `[name, along]`: what the preset calls the view whose camera looks along `along`.
 */
const PRESET_TABLE = [
  {
    id: 'blender', label: 'Blender (Z up, right-handed)', up: 'Z', text: 'Blender: Z up, -Y forward',
    axes: [['X', 0, 1], ['Y', 2, -1], ['Z', 1, 1]],
    views: { front: ['Front', '+Y'], back: ['Back', '-Y'], right: ['Right', '-X'], left: ['Left', '+X'], top: ['Top', '-Z'], bottom: ['Bottom', '+Z'] },
  },
  {
    id: 'maya', label: 'Maya (Y up, right-handed)', up: 'Y', text: 'Maya: Y up, +Z toward the viewer',
    axes: [['X', 0, 1], ['Y', 1, 1], ['Z', 2, 1]],
    views: { front: ['Front', '-Z'], back: ['Back', '+Z'], right: ['Side', '-X'], left: ['Left side', '+X'], top: ['Top', '-Y'], bottom: ['Bottom', '+Y'] },
  },
  {
    id: 'zup-xfwd-lh', label: 'Z up, X forward (left-handed, unverified)', up: 'Z', text: 'Z up, X forward, Y right (left-handed, unverified)',
    axes: [['X', 2, 1], ['Y', 0, -1], ['Z', 1, 1]],
    views: { front: ['Front', '+X'], back: ['Back', '-X'], right: ['Right', '-Y'], left: ['Left', '+Y'], top: ['Top', '-Z'], bottom: ['Bottom', '+Z'] },
  },
  {
    id: 'gltf', label: 'glTF (Y up, right-handed)', up: 'Y', text: 'glTF: Y up, +Z toward the viewer',
    axes: [['X', 0, 1], ['Y', 1, 1], ['Z', 2, 1]],
    views: { front: ['Front', '-Z'], back: ['Back', '+Z'], right: ['Right', '-X'], left: ['Left', '+X'], top: ['Top', '-Y'], bottom: ['Bottom', '+Y'] },
  },
];

/** The presets, by id, frozen: `{ id, label, text, up, axes: [[name, from, sign] x 3], views }`. */
export const PRESETS = Object.freeze(Object.fromEntries(PRESET_TABLE.map((p) => [p.id, Object.freeze({ ...p, axes: Object.freeze(p.axes.map((a) => Object.freeze(a))), views: Object.freeze(p.views) })])));
/** The ids of the presets, in the order the chooser lists them. */
export const PRESET_IDS = Object.freeze(PRESET_TABLE.map((p) => p.id));
/** The roles of a view, the names the keys use. */
export const VIEW_ROLES = Object.freeze(['front', 'back', 'right', 'left', 'top', 'bottom']);

function presetOf(id) {
  const p = Object.hasOwn(PRESETS, id) ? PRESETS[id] : null;
  if (!p) throw new Error(`unknown axis preset: ${id}`);
  return p;
}

/** The preset's axis number `i` as `[name, from, sign]`. */
function rowOf(p, i) {
  const [name, from, sign] = p.axes[i];
  // planted break: the Z-up, X-forward preset's Y counts the other way, so its system is right-handed like glTF's
  return isBroken('axis-preset-handedness') && p.id === 'zup-xfwd-lh' && i === 1 ? [name, from, -sign] : [name, from, sign];
}

const axisIndex = (a) => (typeof a === 'number' ? a : 'xyz'.indexOf(String(a).toLowerCase()));

/** The names of the preset's three axes in order: `['X', 'Y', 'Z']`. */
export function axisNames(preset) {
  return presetOf(preset).axes.map((a) => a[0]);
}

/**
 * What the preset calls glTF's axis `glTFAxis` ('x', 'y', 'z' or 0, 1, 2) counted in the direction `sign` (+1, the default, or -1): a name with its sign,
 * `'+X'`, `'-Y'`. In Blender glTF's +z is `'-Y'` and glTF's +y is `'+Z'`.
 */
export function axisLabel(preset, glTFAxis, sign = 1) {
  const g = axisIndex(glTFAxis);
  if (!(g >= 0 && g <= 2)) throw new Error(`not a glTF axis: ${glTFAxis}`);
  const p = presetOf(preset);
  const [name, , s] = [0, 1, 2].map((i) => rowOf(p, i)).find((a) => a[1] === g);
  return `${s * sign > 0 ? '+' : '-'}${name}`;
}

/** The direction of the preset's axis number `i` (0 X, 1 Y, 2 Z), counting up, as a unit vector in glTF's axes. */
export function axisDirection(preset, i) {
  const [, from, sign] = rowOf(presetOf(preset), i);
  return unit(from, sign);
}

/**
 * A vector given in glTF's axes (a shown difference, a size) in the preset's axes, in the order X, Y, Z of the preset. A size is the absolute
 * value of this (`sizeInPreset`). Only for what is shown: nothing stored is changed.
 */
export function toPreset(preset, vec) {
  const p = presetOf(preset);
  return [0, 1, 2].map((i) => { const [, from, sign] = rowOf(p, i); return sign * vec[from] + 0; }); // + 0: no minus zero
}

/** The size of a box (glTF's axes) in the preset's axes and order: the extent along the preset's X, then Y, then Z. */
export function sizeInPreset(preset, size) {
  return toPreset(preset, size).map((v) => Math.abs(v));
}

/** Whether the preset's axes make a left-handed system (X cross Y points against Z): the Z-up, X-forward preset's. */
export function isLeftHanded(preset) {
  const [a, b, c] = [0, 1, 2].map((i) => axisDirection(preset, i));
  const cross = [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
  return cross[0] * c[0] + cross[1] * c[1] + cross[2] * c[2] < 0;
}

/** The glTF direction (a unit vector) that `along` ('+Y', '-X') names in the preset. */
function alongDirection(preset, along) {
  const p = presetOf(preset);
  const i = p.axes.findIndex((a) => a[0] === along.slice(1));
  return axisDirection(preset, i).map((v) => v * (along[0] === '-' ? -1 : 1) + 0);
}

/** The id of the view of `VIEWS` (src/core/camera.js) whose camera looks along `dir` (glTF axes), or null. */
function viewLookingAlong(dir) {
  for (const id of Object.keys(VIEWS)) if (VIEWS[id].forward.every((v, k) => v === dir[k])) return id;
  return null;
}

/**
 * The view of `VIEWS` that the preset calls `role` ('front', 'back', 'right', 'left', 'top', 'bottom'). In Blender and Maya the front is `'front'`; in
 * the Z-up, X-forward preset, whose Front looks along +X (the +Z of glTF), it is `'back'`. (The view keys always ask for Blender's.)
 */
export function viewIdFor(preset, role) {
  const p = presetOf(preset);
  if (!Object.hasOwn(p.views, role)) throw new Error(`not a view role: ${role}`);
  return viewLookingAlong(alongDirection(preset, p.views[role][1]));
}

/** What the preset calls the view `viewId` of `VIEWS`: `{ role, name, along }`, `along` the way the camera looks in the preset's axes (`'+Y'`). */
export function viewName(preset, viewId) {
  const p = presetOf(preset);
  for (const role of VIEW_ROLES) {
    if (viewIdFor(preset, role) === viewId) return { role, name: p.views[role][0], along: p.views[role][1] };
  }
  throw new Error(`unknown view: ${viewId}`);
}

/**
 * The six ends of the three axes as the camera sees them, for the axis widget: `x` to the right of the picture, `y` up it (both -1..1, a
 * unit axis seen from the side is 1 long), `depth` along the view (positive: pointing away from the viewer), `dir` in glTF's axes.
 * @param {string} preset
 * @param {{ right: number[], up: number[], forward: number[] }} basis the camera's axes in glTF's axes
 * @returns {{ id: string, axis: string, positive: boolean, dir: number[], x: number, y: number, depth: number }[]} X+, X-, Y+, Y-, Z+, Z-
 */
export function projectAxes(preset, basis) {
  const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  const out = [];
  axisNames(preset).forEach((name, i) => {
    const up = axisDirection(preset, i);
    for (const positive of [true, false]) {
      const dir = up.map((v) => (positive ? v : -v) + 0);
      out.push({ id: `${positive ? '+' : '-'}${name}`, axis: name, positive, dir, x: dot(dir, basis.right) + 0, y: dot(dir, basis.up) + 0, depth: dot(dir, basis.forward) + 0 });
    }
  });
  return out;
}

/** The view of `VIEWS` whose camera looks along `dir` (an axis end that was clicked: the camera goes to that end, so it looks the other way). */
export function viewAlongAxisEnd(dir) {
  return viewLookingAlong(dir.map((v) => (v === 0 ? 0 : -v)));
}

function readPreset(storage) {
  let value = null;
  try { value = storage ? storage.getItem(PRESET_STORAGE_KEY) : null; } catch { value = null; }
  return Object.hasOwn(PRESETS, value) ? value : DEFAULT_PRESET;
}

/**
 * The setting: which preset is chosen, remembered in `storage` (`getItem`/`setItem`, as localStorage has them; none, and it is not remembered).
 * A stored value that is not a preset (an older version, a hand edit) is the default. Listeners hear every change.
 * @param {{ storage?: { getItem(k: string): string | null, setItem(k: string, v: string): void } | null }} [o]
 */
export function createAxisSettings({ storage = null } = {}) {
  let id = readPreset(storage);
  const listeners = [];
  return {
    /** The id of the preset chosen. */
    get() { return id; },
    /** Choose a preset; false for one that is not in the table (nothing changes). */
    set(next) {
      if (!Object.hasOwn(PRESETS, next)) return false;
      if (next === id) return true;
      id = next;
      if (storage && !isBroken('axis-preset-not-saved')) { try { storage.setItem(PRESET_STORAGE_KEY, id); } catch { /* the browser keeps nothing: the choice lasts until the page closes */ } } // planted break: the choice is not kept
      for (const fn of [...listeners]) fn(id);
      return true;
    },
    /** `fn(id)` after each change; returns the function that stops it. */
    onChange(fn) {
      listeners.push(fn);
      return () => { const i = listeners.indexOf(fn); if (i >= 0) listeners.splice(i, 1); };
    },
  };
}
