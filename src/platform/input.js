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

// Keyboard, mouse and pointer lock, turned into the intents the fly camera takes
// (src/core/flycam.js): which of forward, back, left, right, up, down are held, how far the mouse
// moved since the last read, and whether the modifier is down.
//
//   W A S D or the arrow keys   move (forward, left, back, right)
//   E and Q                     up and down (free mode)
//   Shift                       ten times faster
//   1 2 3 4                     orbit, walk, drive, free
//   Home or H                   the start view
//   (whenever the mode becomes orbit, by a key, a button or Home, the mouse capture is given back)
//   mouse                       orbit mode: drag to turn round the pivot, wheel to move in and out;
//                               walk, drive, free: click to capture the mouse (Esc gives it back),
//                               move to look; free mode: the wheel scales the speed
//
// Every key that is down is forgotten when the window loses focus, the page is hidden or the pointer
// lock ends, so no key can stay "held" after its release went to another window.

import { isBroken } from '../core/testhooks.js';
import { noIntents } from '../core/flycam.js';

export const MOVE_KEYS = Object.freeze({
  KeyW: 'forward', ArrowUp: 'forward',
  KeyS: 'back', ArrowDown: 'back',
  KeyA: 'left', ArrowLeft: 'left',
  KeyD: 'right', ArrowRight: 'right',
  KeyE: 'up', KeyQ: 'down',
});
export const MODE_KEYS = Object.freeze({
  Digit1: 'orbit', Numpad1: 'orbit',
  Digit2: 'walk', Numpad2: 'walk',
  Digit3: 'drive', Numpad3: 'drive',
  Digit4: 'free', Numpad4: 'free',
});
export const HOME_KEYS = Object.freeze(['Home', 'KeyH']);
const ORBIT_RADIANS_PER_PIXEL = 0.005;

/** True when the key press belongs to a form control (the camera list, the file picker), not to the camera. */
function typingTarget(t) {
  if (isBroken('input-typing-captured')) return false; // planted break: keys typed in a form control move the camera
  const tag = t && t.tagName;
  return tag === 'INPUT' || tag === 'SELECT' || tag === 'TEXTAREA' || !!(t && t.isContentEditable);
}

/**
 * @param {HTMLElement} el the canvas
 * @param {object} opts
 * @param {() => string} opts.mode the camera mode now
 * @param {{ orbit(dAzimuth: number, dElevation: number): void, wheel(deltaY: number): void }} opts.flycam
 * @param {(mode: string) => void} opts.onMode a mode was chosen (by a key; the page's buttons call `chooseMode`)
 * @param {() => void} opts.onHome the start view was chosen (by a key; the page's button calls `goHome`)
 * @param {() => void} opts.onChange called after each input (to wake the frame loop)
 * @param {EventTarget} [opts.keyTarget] where key and blur events arrive (the window)
 * @param {Document} [opts.doc] the document (pointer lock, visibility)
 * @returns {{ read(): object, active(): boolean, release(): void, leaveLock(): void, chooseMode(mode: string): void, goHome(): void, dispose(): void }}
 */
export function wireInput(el, { mode, flycam, onMode, onHome, onChange, keyTarget = window, doc = document }) {
  const down = new Set(); // codes of the movement keys that are down
  let fast = false;
  let lookDx = 0;
  let lookDy = 0;
  let drag = null;
  const locked = () => doc.pointerLockElement === el;

  const release = () => {
    down.clear();
    fast = false;
    lookDx = 0;
    lookDy = 0;
  };

  // Orbit is turned by dragging, which needs the pointer: under a capture the pointer position is frozen and
  // the cursor hidden, so every way to the orbit mode gives the capture back first.
  const leaveLock = () => {
    if (isBroken('input-lock-kept-in-orbit')) return; // planted break: the capture stays when the mode becomes orbit
    if (locked() && doc.exitPointerLock) doc.exitPointerLock();
  };
  const chooseMode = (m) => {
    if (m === 'orbit') leaveLock();
    onMode(m);
  };
  const goHome = () => {
    leaveLock(); // the start view is an orbit
    onHome();
  };

  const keydown = (ev) => {
    if (ev.ctrlKey || ev.altKey || ev.metaKey || typingTarget(ev.target)) return;
    fast = !!ev.shiftKey && !isBroken('input-modifier-ignored'); // planted break: the modifier does nothing
    if (ev.code in MOVE_KEYS) {
      ev.preventDefault();
      down.add(ev.code);
      onChange();
    } else if (ev.code in MODE_KEYS) {
      if (!ev.repeat) chooseMode(MODE_KEYS[ev.code]);
    } else if (HOME_KEYS.includes(ev.code)) {
      if (!ev.repeat) goHome();
    } else if (ev.code === 'ShiftLeft' || ev.code === 'ShiftRight') {
      onChange();
    }
  };
  const keyup = (ev) => {
    down.delete(ev.code);
    fast = !!ev.shiftKey && !isBroken('input-modifier-ignored');
    onChange();
  };
  // the window lost focus, or the page was hidden, or the lock ended: a key release may never arrive
  const forget = () => {
    if (isBroken('input-keys-stick-on-blur')) return; // planted break: keys stay down
    release();
    onChange();
  };
  const lockChange = () => { if (!locked()) forget(); };
  const hidden = () => { if (doc.visibilityState === 'hidden') forget(); };

  const pointerdown = (ev) => {
    if (ev.button !== 0) return;
    if (mode() === 'orbit') {
      drag = { x: ev.clientX, y: ev.clientY, id: ev.pointerId };
      el.setPointerCapture(ev.pointerId);
    } else if (!locked() && el.requestPointerLock) {
      try { const p = el.requestPointerLock(); if (p && p.catch) p.catch(() => {}); } catch { /* the browser refused: no look until the next click */ }
    }
  };
  const pointermove = (ev) => {
    if (locked() && mode() !== 'orbit') {
      lookDx += ev.movementX || 0;
      lookDy += ev.movementY || 0;
      onChange();
      return;
    }
    if (!drag || ev.pointerId !== drag.id) return;
    const dx = ev.clientX - drag.x;
    const dy = ev.clientY - drag.y;
    drag.x = ev.clientX;
    drag.y = ev.clientY;
    flycam.orbit(-dx * ORBIT_RADIANS_PER_PIXEL, dy * ORBIT_RADIANS_PER_PIXEL);
    onChange();
  };
  const pointerup = (ev) => {
    if (drag && ev.pointerId === drag.id) { el.releasePointerCapture(ev.pointerId); drag = null; }
  };
  const wheel = (ev) => {
    ev.preventDefault();
    flycam.wheel(ev.deltaY);
    onChange();
  };

  keyTarget.addEventListener('keydown', keydown);
  keyTarget.addEventListener('keyup', keyup);
  keyTarget.addEventListener('blur', forget);
  doc.addEventListener('pointerlockchange', lockChange);
  doc.addEventListener('visibilitychange', hidden);
  el.addEventListener('pointerdown', pointerdown);
  el.addEventListener('pointermove', pointermove);
  el.addEventListener('pointerup', pointerup);
  el.addEventListener('pointercancel', pointerup);
  el.addEventListener('wheel', wheel, { passive: false });

  return {
    /** The intents of this moment; the mouse movement is handed over once. */
    read() {
      const out = noIntents();
      for (const code of down) out[MOVE_KEYS[code]] = true;
      out.fast = fast;
      out.lookDx = lookDx;
      out.lookDy = lookDy;
      lookDx = 0;
      lookDy = 0;
      return out;
    },
    /** A key is held or the mouse moved: the frame loop must keep running. */
    active() { return down.size > 0 || lookDx !== 0 || lookDy !== 0; },
    release,
    leaveLock,
    chooseMode,
    goHome,
    dispose() {
      keyTarget.removeEventListener('keydown', keydown);
      keyTarget.removeEventListener('keyup', keyup);
      keyTarget.removeEventListener('blur', forget);
      doc.removeEventListener('pointerlockchange', lockChange);
      doc.removeEventListener('visibilitychange', hidden);
      el.removeEventListener('pointerdown', pointerdown);
      el.removeEventListener('pointermove', pointermove);
      el.removeEventListener('pointerup', pointerup);
      el.removeEventListener('pointercancel', pointerup);
      el.removeEventListener('wheel', wheel);
    },
  };
}
