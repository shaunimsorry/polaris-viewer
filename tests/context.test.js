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

// What the page hands every panel module (src/ui/panelcontext.js): any number of listeners for "after each frame" over the frame's single
// slot, a step that runs before the camera mode changes (it may be async and may move the eye), and the members a later panel reads.

import { makeFrame, openBytes } from './lib/engine.js';
import { boxRow } from './lib/synth.js';
import { createHooks, createPanelContext } from '../src/ui/panelcontext.js';
import { createKeys } from '../src/ui/keys.js';

const tick = (ms = 0) => new Promise((r) => setTimeout(r, ms));

/** A stand-in for the frame: the camera mode, the single slot, and a log of what was asked. */
function fakeFrame() {
  const f = { flycam: { mode: 'orbit' }, onFrame: null, log: [], setMode(m) { f.log.push(`mode ${m}`); f.flycam.mode = m; } };
  return f;
}

export const tests = [
  {
    name: 'context: every listener of "after each frame" hears each frame, one that stops is not heard again, one that throws does not silence the others',
    break: 'onframe-single-slot',
    rule: async (ctx) => {
      const env = await makeFrame(ctx, { width: 96, height: 64 });
      const errors = [];
      const hooks = createHooks(env.frame, { report: (e) => errors.push(e) });
      try {
        await openBytes(env.frame, boxRow(2, [0.8, 0.3, 0.3]));
        const a = [];
        const b = [];
        const offA = hooks.onFrame((stats) => a.push(stats));
        hooks.onFrame((stats) => b.push(stats)); // a second panel: it must not take the first one's place
        env.frame.renderFrame();
        ctx.eq(a.length, 1, 'the first listener heard the frame');
        ctx.eq(b.length, 1, 'and so did the second');
        ctx.assert(a[0] && typeof a[0] === 'object', 'with the frame\'s stats');
        offA();
        env.frame.renderFrame();
        ctx.eq(a.length, 1, 'a listener that stopped hears no more');
        ctx.eq(b.length, 2, 'the other still does');
        hooks.onFrame(() => { throw new Error('a panel failed'); });
        const c = [];
        hooks.onFrame(() => c.push(1));
        env.frame.renderFrame();
        ctx.eq(c.length, 1, 'a listener after one that throws still hears the frame');
        ctx.eq(b.length, 3, 'and the one before it');
        ctx.eq(errors.length, 1, 'the error was reported');
        await env.frame.settled();
      } finally { hooks.dispose(); env.done(); }
    },
  },
  {
    name: 'context: the camera mode changes only after every step hooked before it has finished, whichever way it was chosen, and the newest choice wins',
    break: 'before-mode-skipped',
    rule: async (ctx) => {
      const frame = fakeFrame();
      const hooks = createHooks(frame);
      try {
        // no step hooked: the mode changes at once
        const now = hooks.setMode('walk', () => frame.log.push('after'));
        ctx.eq(now, true, 'with nothing hooked the mode is set at once');
        ctx.eq(frame.log.join(' | '), 'mode walk | after', 'and then `after` ran');
        frame.log.length = 0;
        frame.flycam.mode = 'orbit';
        const seen = [];
        const off = hooks.beforeMode(async ({ from, to }) => { seen.push(`${from}>${to}`); frame.log.push('step 1'); await tick(5); frame.log.push('eye moved'); });
        hooks.beforeMode(() => { frame.log.push('step 2'); }); // a plain function is a step too
        const done = hooks.setMode('walk', () => frame.log.push('after'));
        ctx.assert(done instanceof Promise, 'with a step hooked the answer is a promise');
        ctx.eq(frame.log.join(' | '), 'step 1', 'the first step has begun, the mode has not changed');
        ctx.eq(frame.flycam.mode, 'orbit', 'the camera is still in orbit while the step works');
        ctx.eq(await done, true, 'the choice went through');
        ctx.eq(frame.log.join(' | '), 'step 1 | eye moved | step 2 | mode walk | after', 'the steps in order, one at a time, then the mode, then `after`');
        ctx.eq(seen.join(), 'orbit>walk', 'a step is told the mode it leaves and the one it enters');
        // choosing the mode that is shown asks nothing
        frame.log.length = 0;
        ctx.eq(hooks.setMode('walk'), true, 'the mode that is shown: done at once');
        ctx.eq(seen.length, 1, 'and no step is asked');
        // the newest choice wins: the first is dropped when its steps end after the second was chosen
        frame.log.length = 0;
        const first = hooks.setMode('drive');
        const second = hooks.setMode('free');
        ctx.eq(await first, false, 'the older choice was dropped');
        ctx.eq(await second, true, 'the newer one went through');
        ctx.eq(frame.log.filter((l) => l.startsWith('mode')).join(), 'mode free', 'only the newer mode was set');
        // a step that throws is reported and does not stop the change
        frame.flycam.mode = 'orbit';
        off();
        const errors = [];
        const h2 = createHooks(fakeFrame(), { report: (e) => errors.push(e) });
        h2.beforeMode(() => { throw new Error('the pick failed'); });
        ctx.eq(await h2.setMode('walk'), true, 'a failing step does not leave the camera in the old mode');
        ctx.eq(errors.length, 1, 'it was reported');
      } finally { hooks.dispose(); }
    },
  },
  {
    name: 'context: the panel context carries the frame, the keys, the input, the mode bar and the containers, the notice function, the slots for the picker and the selection, and the two hooks',
    break: 'panel-context-incomplete',
    rule: async (ctx) => {
      const frame = fakeFrame();
      const hooks = createHooks(frame);
      try {
        const modeBar = { update() {} };
        const measure = { on: false };
        const lines = [];
        const notice = (text) => lines.push(text);
        const context = createPanelContext({ frame, keys: createKeys(), input: { release() {} }, modeBar, panels: { measure }, hooks, notice });
        ctx.eq(context.frame, frame, 'frame');
        ctx.eq(context.notice, notice, 'notice: the function of the page that adds a line to its warning box');
        context.notice('hello');
        ctx.eq(lines.join(), 'hello', 'and it is the one that was given');
        ctx.eq(typeof createPanelContext({ frame, keys: createKeys(), input: {}, modeBar, panels: {}, hooks }).notice, 'function', 'a page that gives none still has a notice function (it does nothing)');
        ctx.assert(context.keys && typeof context.keys.on === 'function', 'keys');
        ctx.assert(context.input && typeof context.input.release === 'function', 'input');
        ctx.eq(context.modeBar, modeBar, 'the mode bar, whose update() brings its buttons up to date');
        ctx.eq(context.panels && context.panels.measure, measure, 'panels.measure, the state of Measure');
        ctx.assert('picker' in context && context.picker === null, 'a slot for the picker, empty until the page has one');
        ctx.assert('selection' in context && context.selection === null, 'a slot for the selection, empty until the page has one');
        ctx.eq(typeof context.onFrame, 'function', 'onFrame');
        ctx.eq(typeof context.beforeMode, 'function', 'beforeMode');
        // the two hooks are the real ones: they work when read off the context
        let heard = 0;
        context.onFrame(() => { heard++; });
        frame.onFrame({});
        ctx.eq(heard, 1, 'onFrame from the context listens');
        let asked = 0;
        context.beforeMode(() => { asked++; });
        await hooks.setMode('walk');
        ctx.eq(asked, 1, 'beforeMode from the context runs before a mode change');
      } finally { hooks.dispose(); }
    },
  },
];
