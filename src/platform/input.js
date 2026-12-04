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

// Raw input, turned into the intents the fly camera takes (src/core/flycam.js): which of forward, back, left, right,
// up, down are held, how far the mouse moved since the last read, and whether the modifier is down. Nothing here knows
// what a key or a button means: the table of keys and mouse routes is src/ui/keys.js, and this module asks it.
//
//   held keys       the table says which keys are movement keys (`keys.held`); they are held down here, and read as intents
//   other keys      handed to `keys.key(event)`, which runs the action of the key's row
//   pointer lock    walk, drive, free: a click on the view captures the mouse, and moving it looks round; Esc gives it back
//   clicks, drags   for each button: a press that ends within CLICK_DRAG_PIXELS of where it began is a click, one that goes
//                   farther is a drag from then on; both are handed to `keys.pointer(gesture)`:
//                     { type: 'click', button, x, y, shift, ctrl, alt, mode }
//                     { type: 'drag', phase: 'start' | 'move' | 'end', button, dx, dy, x, y, shift, ctrl, alt, mode }
//                   (the first drag event carries the distance since the press, so no movement is lost)
//   wheel           handed to the fly camera (dolly, or the speed in free)
//
// Every key that is down is forgotten when the window loses focus, the page is hidden or the pointer lock ends, so no key
// can stay "held" after its release went to another window. Under a pointer lock no click or drag is reported.

import { isBroken } from '../core/testhooks.js';
import { noIntents } from '../core/flycam.js';

/** A press that moves this many pixels or more is a drag; one that ends nearer its start is a click. */
export const CLICK_DRAG_PIXELS = 4;

/** True when the key press belongs to a form control (the camera list, the file picker), not to the camera. */
export function typingTarget(t) {
  if (isBroken('input-typing-captured')) return false; // planted break: keys typed in a form control move the camera
  const tag = t && t.tagName;
  return tag === 'INPUT' || tag === 'SELECT' || tag === 'TEXTAREA' || !!(t && t.isContentEditable);
}

/**
 * @param {HTMLElement} el the canvas
 * @param {object} opts
 * @param {() => string} opts.mode the camera mode now
 * @param {{ wheel(deltaY: number): void }} opts.flycam
 * @param {{ held(ev: object): string | null, key(ev: object): boolean, pointer(g: object): boolean }} opts.keys the registry (src/ui/keys.js)
 * @param {(mode: string) => void} opts.onMode a camera mode was chosen (through `chooseMode`, which the page's buttons and keys call)
 * @param {() => void} opts.onHome the start view was chosen (through `goHome`)
 * @param {() => void} opts.onChange called after each input (to wake the frame loop)
 * @param {EventTarget} [opts.keyTarget] where key and blur events arrive (the window)
 * @param {Document} [opts.doc] the document (pointer lock, visibility)
 * @returns {{ read(): object, active(): boolean, locked(): boolean, release(): void, leaveLock(): void, chooseMode(mode: string): void, goHome(): void, dispose(): void }}
 */
export function wireInput(el, { mode, flycam, keys, onMode, onHome, onChange, keyTarget = window, doc = document }) {
  const down = new Map(); // code of each held key that is down -> its intent
  let fast = false;
  let lookDx = 0;
  let lookDy = 0;
  const presses = new Map(); // button -> { id, x0, y0, x, y, dragging, shift, ctrl, alt }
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
    if (typingTarget(ev.target)) return;
    if (!(ev.ctrlKey || ev.altKey || ev.metaKey)) fast = !!ev.shiftKey && !isBroken('input-modifier-ignored'); // planted break: the modifier does nothing
    const intent = keys.held(ev);
    if (intent) {
      ev.preventDefault();
      down.set(ev.code, intent);
      onChange();
    } else if (ev.code === 'ShiftLeft' || ev.code === 'ShiftRight') {
      onChange();
    } else {
      keys.key(ev);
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

  const gesture = (p, button, more) => ({ button, x: p.x, y: p.y, shift: p.shift, ctrl: p.ctrl, alt: p.alt, mode: mode(), ...more });
  const report = (g) => { keys.pointer(g); onChange(); };

  const pointerdown = (ev) => {
    if (locked() && !isBroken('input-click-under-lock')) return; // under a capture nothing is clicked or dragged (planted break: it is)
    if (ev.button === 0 && mode() !== 'orbit') {
      if (el.requestPointerLock) {
        try { const p = el.requestPointerLock(); if (p && p.catch) p.catch(() => {}); } catch { /* the browser refused: no look until the next click */ }
      }
      return;
    }
    presses.set(ev.button, { id: ev.pointerId, x0: ev.clientX, y0: ev.clientY, x: ev.clientX, y: ev.clientY, dragging: false, shift: !!ev.shiftKey, ctrl: !!ev.ctrlKey, alt: !!ev.altKey });
    try { el.setPointerCapture(ev.pointerId); } catch { /* the pointer is not active (a synthetic event): the events still arrive */ }
  };
  /** The bit of a button in `PointerEvent.buttons` (left 1, right 2, middle 4, then 8, 16 for the side buttons). */
  const bitOf = (button) => (button === 1 ? 4 : button === 2 ? 2 : 1 << button);
  /** A press ends: its drag finishes, or it was a click. `ev` says where. */
  const endPress = (button, p, ev) => {
    presses.delete(button);
    if (!presses.size) { try { el.releasePointerCapture(ev.pointerId); } catch { /* it was not held */ } }
    p.x = ev.clientX;
    p.y = ev.clientY;
    if (p.dragging) report(gesture(p, button, { type: 'drag', phase: 'end', dx: 0, dy: 0 }));
    else report(gesture(p, button, { type: 'click' }));
  };
  /**
   * End every press of this pointer whose button is no longer down. A mouse sends pointerdown for the first button of a chord and
   * pointerup for the last, and the buttons between arrive as pointermove carrying `buttons`, so a release is told by its bit being
   * clear, not by which button the event names. `also`: a button the event itself says went up.
   */
  const endReleased = (ev, also = -1) => {
    for (const [button, p] of [...presses]) {
      if (ev.pointerId !== p.id) continue;
      const gone = isBroken('release-keyed-by-button') ? button === also : button === also || !(ev.buttons & bitOf(button)); // planted break: only the button the event names is let go
      if (gone) endPress(button, p, ev);
    }
  };
  const pointermove = (ev) => {
    if (locked() && mode() !== 'orbit') {
      lookDx += ev.movementX || 0;
      lookDy += ev.movementY || 0;
      onChange();
      return;
    }
    endReleased(ev);
    const limit = isBroken('click-drag-threshold') ? 10 * CLICK_DRAG_PIXELS : CLICK_DRAG_PIXELS; // planted break: a drag of a few pixels is still a click
    for (const [button, p] of presses) {
      if (ev.pointerId !== p.id) continue;
      let phase = 'move';
      let dx = ev.clientX - p.x;
      let dy = ev.clientY - p.y;
      if (!p.dragging) {
        if (Math.hypot(ev.clientX - p.x0, ev.clientY - p.y0) < limit) continue;
        p.dragging = true;
        phase = 'start';
        dx = ev.clientX - p.x0;
        dy = ev.clientY - p.y0;
      }
      p.x = ev.clientX;
      p.y = ev.clientY;
      report(gesture(p, button, { type: 'drag', phase, dx, dy }));
    }
  };
  const pointerup = (ev) => endReleased(ev, ev.button);
  const pointercancel = (ev) => { // the browser took the pointer away: a drag ends, a press that was not yet a drag is no click
    for (const [button, p] of [...presses]) {
      if (ev.pointerId !== p.id) continue;
      presses.delete(button);
      if (p.dragging) report(gesture(p, button, { type: 'drag', phase: 'end', dx: 0, dy: 0, cancelled: true }));
    }
  };
  const wheel = (ev) => {
    ev.preventDefault();
    flycam.wheel(ev.deltaY);
    onChange();
  };
  const noMenu = (ev) => ev.preventDefault(); // the right button drags: no context menu
  const noAutoscroll = (ev) => { if (ev.button === 1) ev.preventDefault(); }; // the middle button drags: no autoscroll

  keyTarget.addEventListener('keydown', keydown);
  keyTarget.addEventListener('keyup', keyup);
  keyTarget.addEventListener('blur', forget);
  doc.addEventListener('pointerlockchange', lockChange);
  doc.addEventListener('visibilitychange', hidden);
  el.addEventListener('pointerdown', pointerdown);
  el.addEventListener('pointermove', pointermove);
  el.addEventListener('pointerup', pointerup);
  el.addEventListener('pointercancel', pointercancel);
  el.addEventListener('mousedown', noAutoscroll);
  el.addEventListener('contextmenu', noMenu);
  el.addEventListener('wheel', wheel, { passive: false });

  return {
    /** The intents of this moment; the mouse movement is handed over once. */
    read() {
      const out = noIntents();
      for (const intent of down.values()) out[intent] = true;
      out.fast = fast;
      out.lookDx = lookDx;
      out.lookDy = lookDy;
      lookDx = 0;
      lookDy = 0;
      return out;
    },
    /** A key is held or the mouse moved: the frame loop must keep running. */
    active() { return down.size > 0 || lookDx !== 0 || lookDy !== 0; },
    /** Is the mouse captured (walk, drive, free)? */
    locked,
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
      el.removeEventListener('pointercancel', pointercancel);
      el.removeEventListener('mousedown', noAutoscroll);
      el.removeEventListener('contextmenu', noMenu);
      el.removeEventListener('wheel', wheel);
    },
  };
}
