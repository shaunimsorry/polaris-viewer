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

// What every panel module is given when the page mounts it (`mount*(element, context)`), and the two hooks on the frame that
// are shared between them. The frame has a single slot for "after each frame" and no place to run something before the camera
// mode changes; the panels must not fight over the one or edit the page to get the other, so the page makes the fan-out here and
// hands out the subscriptions.
//
// The context:
//   frame            the frame (src/core/frame.js)
//   keys             the key registry (keys.js): `keys.on(action, handler)`; a handler that returns true takes the event
//   input            the platform input (release, leave the pointer lock, choose a mode, go home)
//   modeBar          the mode bar; `modeBar.update()` brings its buttons up to date
//   panels           the containers: `panels.measure.on` (is Measure on), `panels.tree`, `panels.side`; each with `on`, `set(on)`, `toggle()`
//   picker           the pick core's picker, or null until the page has one
//   selection        the selection set, or null until the page has one
//   notice(text)     a line in the page's warning box (each text once): what a panel says when something it needs is not available
//   onFrame(fn)      `fn(stats)` after every frame drawn; returns the function that stops it. Any number of listeners
//   beforeMode(fn)   `fn({ from, to })` runs before the camera mode changes, whichever way it was chosen (a key, a button, a panel).
//                    It may be async, and may move the eye first (Walk and Drive entering at the ground under the screen centre);
//                    the mode changes after it has finished. Returns the function that stops it

import { isBroken } from '../core/testhooks.js';

/**
 * The hooks on the frame: the fan-out of `frame.onFrame` and the "before the camera mode changes" step.
 * @param {object} frame a frame, or anything with `onFrame`, `setMode(mode)` and `flycam.mode`
 * @param {{ report?(e: unknown): void }} [o] where a listener's error goes (the console by default); it never stops the others
 * @returns {{ onFrame(fn: Function): () => void, beforeMode(fn: Function): () => void, setMode(mode: string, after?: () => void): boolean | Promise<boolean>, dispose(): void }}
 */
export function createHooks(frame, { report = (e) => console.error(e) } = {}) {
  const frameFns = [];
  const beforeFns = [];
  let latest = 0; // a mode choice that is not the newest stops when its handlers are done: the newest wins
  const earlier = frame.onFrame;

  frame.onFrame = (stats) => {
    for (const fn of [...frameFns]) { try { fn(stats); } catch (e) { report(e); } }
  };
  if (typeof earlier === 'function') frameFns.push(earlier);

  return {
    onFrame(fn) {
      if (isBroken('onframe-single-slot')) { // planted break: the frame's own slot, which the next listener overwrites
        frame.onFrame = fn;
        return () => { if (frame.onFrame === fn) frame.onFrame = null; };
      }
      frameFns.push(fn);
      return () => { const i = frameFns.indexOf(fn); if (i >= 0) frameFns.splice(i, 1); };
    },
    beforeMode(fn) {
      beforeFns.push(fn);
      return () => { const i = beforeFns.indexOf(fn); if (i >= 0) beforeFns.splice(i, 1); };
    },
    /**
     * Choose the camera mode: the `beforeMode` handlers first, in the order they were added and one at a time, then the frame's
     * `setMode`, then `after()`. With no handler (or no change) it happens at once and returns true; otherwise it returns a promise of
     * true when the mode was set, false when a newer choice took over while the handlers ran.
     */
    setMode(mode, after = () => {}) {
      const mine = ++latest;
      const from = frame.flycam.mode;
      const apply = () => { frame.setMode(mode); after(); };
      if (mode === from || !beforeFns.length || isBroken('before-mode-skipped')) { apply(); return true; } // planted break: the handlers are never asked
      return (async () => {
        for (const fn of [...beforeFns]) {
          try { await fn({ from, to: mode }); } catch (e) { report(e); }
          if (mine !== latest) return false;
        }
        apply();
        return true;
      })();
    },
    dispose() {
      frameFns.length = 0;
      beforeFns.length = 0;
      frame.onFrame = null;
    },
  };
}

/**
 * The context the panel modules are mounted with.
 * @param {object} parts `{ frame, keys, input, modeBar, panels, hooks, notice }`: `hooks` is what `createHooks` made, `panels` the containers, `notice` the page's function
 * that adds a line to its warning box (a function that does nothing when the page gives none)
 * @returns {object} the context
 */
export function createPanelContext({ frame, keys, input, modeBar, panels, hooks, notice = () => {} }) {
  return {
    frame,
    keys,
    input,
    ...(isBroken('panel-context-incomplete') ? {} : { modeBar, panels, notice }), // planted break: the mode bar, the containers and the notice function are not handed on
    picker: null, // the pick core's picker: the page sets it when it has one
    selection: null, // the selection set: the same
    onFrame: hooks.onFrame,
    beforeMode: hooks.beforeMode,
  };
}
