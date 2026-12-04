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

// What the viewer page does before and around loading a file: which ?file= addresses it accepts,
// what it says when it is opened from a file instead of through the helper server, shader text
// from a checkout with Windows line ends, the mode bar of the top bar and the notes badge.

import { checkFileUrl } from '../src/platform/files.js';
import { composeShader } from '../src/core/shadertext.js';
import { isBroken } from '../src/core/testhooks.js';
import { shaders, makeFrame, openBytes } from './lib/engine.js';
import { GlbWriter } from './lib/glbwriter.js';
import { addMesh, boxRow } from './lib/synth.js';
import { loadGlb } from '../src/core/gltf.js';
import { createDebugRenderer, DEBUG_WGSL, DEBUG_VIEWS } from '../src/render/debug/index.js';
import { createModeBar, createNotesBadge, collectNotes, wireLoadNotes, VIEW_MODE_KEY, DEBUG_VIEW_KEY, MAX_NOTE_ROWS } from '../src/ui/viewmodes.js';
import { wireCameraList } from '../src/ui/cameralist.js';
import { wireTabs } from '../src/ui/tabs.js';

const memoryStorage = () => { const m = new Map(); return { getItem: (k) => (m.has(k) ? m.get(k) : null), setItem: (k, v) => m.set(k, String(v)) }; };

/** The notice script (src/ui/needserver.js), loaded once as a classic script, as the page loads it. */
async function needServer() {
  if (typeof globalThis.polarisNeedServer === 'function') return globalThis.polarisNeedServer;
  globalThis.polarisTestHook = isBroken; // the script asks this switch whether the planted break is on
  await new Promise((resolve, reject) => {
    const s = document.createElement('script');
    s.src = '/src/ui/needserver.js';
    s.onload = resolve;
    s.onerror = () => reject(new Error('could not load /src/ui/needserver.js'));
    document.head.append(s);
  });
  return globalThis.polarisNeedServer;
}

export const tests = [
  {
    name: 'page: ?file= opens only an http(s) address on the page\'s own origin; anything else is refused with an explanation',
    break: 'file-url-any-origin',
    rule: async (ctx) => {
      const base = 'http://127.0.0.1:8123/index.html';
      const accepted = {
        '/file': 'http://127.0.0.1:8123/file',
        'model.glb': 'http://127.0.0.1:8123/model.glb',
        'sub/dir/x.glb?v=2': 'http://127.0.0.1:8123/sub/dir/x.glb?v=2',
        'http://127.0.0.1:8123/a/b.glb': 'http://127.0.0.1:8123/a/b.glb',
      };
      for (const [value, url] of Object.entries(accepted)) {
        const r = checkFileUrl(value, base);
        ctx.eq(r.error, null, `${value} should be accepted`);
        ctx.eq(r.url, url, `${value} resolves to`);
      }
      const refused = [
        'https://other.example/x.glb', // another host
        'http://127.0.0.1:9999/x.glb', // another port
        'http://localhost:8123/x.glb', // another host name for the same machine
        'https://127.0.0.1:8123/x.glb', // another scheme, so another origin
        '//other.example/x.glb', // protocol-relative: resolves to another host
        'data:model/gltf-binary;base64,AAAA',
        'blob:http://127.0.0.1:8123/1b2c3d4e-0000-0000-0000-000000000000', // same origin, but not http(s)
        'file:///C:/x.glb',
        'javascript:alert(1)',
        'ftp://127.0.0.1:8123/x.glb',
        'http://user:secret@127.0.0.1:8123/x.glb', // credentials in the address
        'http://[bad',
      ];
      for (const value of refused) {
        const r = checkFileUrl(value, base);
        ctx.eq(r.url, null, `${value} must not be loaded`);
        ctx.assert(typeof r.error === 'string' && /Open GLB/.test(r.error), `${value}: the refusal should say what to do instead: ${r.error}`);
      }
    },
  },
  {
    name: 'page: opened from a file address, the page says plainly that it must be opened through start-polaris.cmd',
    break: 'file-notice-skipped',
    rule: async (ctx) => {
      const show = await needServer();
      const doc = document.implementation.createHTMLDocument('stand-in');
      ctx.eq(show({ protocol: 'file:' }, doc), true, 'the notice is shown for a file: address');
      const box = doc.getElementById('needServer');
      ctx.assert(box !== null, 'the notice is on the page');
      ctx.assert(/start-polaris\.cmd/.test(box.textContent) && /file/.test(box.textContent), `the notice should name start-polaris.cmd: ${box && box.textContent}`);
      const other = document.implementation.createHTMLDocument('stand-in');
      ctx.eq(show({ protocol: 'http:' }, other), false, 'no notice for http:');
      ctx.eq(show({ protocol: 'https:' }, other), false, 'no notice for https:');
      ctx.eq(other.getElementById('needServer'), null, 'nothing is added for http:');
    },
  },
  {
    name: 'shaders: the shared WGSL is cut into sections the same way when the file has Windows line ends',
    break: 'shader-crlf-not-handled',
    rule: async (ctx) => {
      const lf = (await shaders()).scene.replace(/\r\n/g, '\n');
      const crlf = lf.replace(/\n/g, '\r\n');
      const names = ['types', 'frame', 'shade', 'pull', 'bindings', 'vertex'];
      ctx.eq(composeShader(crlf, names), composeShader(lf, names), 'sections of the CR LF text and of the LF text');
    },
  },
  {
    name: 'mode bar: a button for each registered mode, "preparing" on the one asked for until its first picture is done, toggles greyed where the mode ignores them',
    break: 'modebar-ignores-preparing',
    rule: async (ctx) => {
      const env = await makeFrame(ctx, { width: 160, height: 120, renderers: { debug: () => createDebugRenderer() }, wgsl: [DEBUG_WGSL] });
      const root = document.createElement('span');
      const bar = createModeBar({ root, frame: env.frame, storage: memoryStorage(), debugViews: DEBUG_VIEWS });
      try {
        await openBytes(env.frame, boxRow(2, [0.8, 0.3, 0.3]));
        const button = (name) => root.querySelector(`button[data-view="${name}"]`);
        const toggles = [...root.querySelectorAll('button[data-toggle]')];
        ctx.eq([...root.querySelectorAll('button[data-view]')].map((b) => b.dataset.view).join(), 'flat,debug', 'one button for each registered renderer, Flat first');
        ctx.eq(button('flat').getAttribute('aria-pressed'), 'true', 'Flat is the mode shown at the start');
        ctx.eq(button('debug').getAttribute('aria-pressed'), 'false', 'Debug is not');
        ctx.eq(toggles.length, 4, 'four toggles');
        ctx.assert(toggles.every((t) => t.getAttribute('aria-disabled') === 'true'), 'Flat has no toggles: all four are greyed');
        const list = root.querySelector('select');
        ctx.assert(list && !list.hidden && list.options.length === DEBUG_VIEWS.length, 'the Debug view list is there, with a line for each view');

        const asked = env.frame.setViewMode('debug');
        ctx.eq(button('debug').dataset.state, 'preparing', 'asked for: the Debug button is preparing');
        ctx.assert(/preparing/.test(button('debug').textContent), `and says so: "${button('debug').textContent}"`);
        ctx.eq(button('flat').getAttribute('aria-pressed'), 'true', 'Flat still draws meanwhile');
        await env.frame.warmModes(); // the renderer is made and sized: the next frame switches
        ctx.assert(/preparing/.test(button('debug').textContent), 'still preparing before any frame');
        env.frame.renderFrame(); // the first frame of Debug is submitted, the GPU is not done with it
        ctx.eq(button('debug').getAttribute('aria-pressed'), 'true', 'Debug is the mode shown from this frame on');
        ctx.assert(/preparing/.test(button('debug').textContent), 'but preparing until its first picture is done on the GPU');
        ctx.eq(await asked, true, 'the switch resolved true');
        ctx.eq(button('debug').dataset.state, 'shown', 'then it is just shown');
        ctx.assert(!/preparing/.test(button('debug').textContent), 'and says no more of preparing');
        ctx.assert(toggles.every((t) => t.getAttribute('aria-disabled') === 'true'), 'Debug has no toggles either');
        await env.frame.settled();
      } finally { bar.dispose(); env.done(); }
    },
  },
  {
    name: 'mode bar: the last choice (the mode and the Debug view) is kept in the browser and asked for again by the next bar',
    break: 'modebar-forgets-choice',
    rule: async (ctx) => {
      const storage = memoryStorage();
      const one = await makeFrame(ctx, { width: 160, height: 120, renderers: { debug: () => createDebugRenderer() }, wgsl: [DEBUG_WGSL] });
      const root = document.createElement('span');
      const bar = createModeBar({ root, frame: one.frame, storage, debugViews: DEBUG_VIEWS });
      try {
        await openBytes(one.frame, boxRow(2, [0.8, 0.3, 0.3]));
        ctx.eq(storage.getItem(VIEW_MODE_KEY), null, 'nothing is kept before a choice');
        root.querySelector('button[data-view="debug"]').click();
        await one.frame.settled();
        ctx.eq(storage.getItem(VIEW_MODE_KEY), 'debug', 'the choice is kept');
        const list = root.querySelector('select');
        list.value = 'materials';
        list.dispatchEvent(new Event('change'));
        ctx.eq(storage.getItem(DEBUG_VIEW_KEY), 'materials', 'and so is the Debug view');
        ctx.eq(bar.debugView(), 'materials', 'the bar says which view the renderer is to draw');
      } finally { bar.dispose(); one.done(); }
      // a page start later: a new frame, a new bar over the same storage
      const two = await makeFrame(ctx, { width: 160, height: 120, renderers: { debug: () => createDebugRenderer() }, wgsl: [DEBUG_WGSL] });
      const root2 = document.createElement('span');
      const again = createModeBar({ root: root2, frame: two.frame, storage, debugViews: DEBUG_VIEWS });
      try {
        await openBytes(two.frame, boxRow(2, [0.8, 0.3, 0.3]));
        ctx.eq(two.frame.viewMode, 'flat', 'a new frame starts in Flat');
        ctx.eq(again.debugView(), 'materials', 'the new bar has the kept Debug view');
        again.restore();
        await two.frame.settled();
        ctx.eq(two.frame.viewMode, 'debug', 'restoring asks for the kept mode');
        ctx.eq(root2.querySelector('button[data-view="debug"]').getAttribute('aria-pressed'), 'true', 'and the bar shows it');
        // a kept mode that is not registered (a renderer taken out) is ignored
        storage.setItem(VIEW_MODE_KEY, 'lit');
        again.restore();
        ctx.eq(two.frame.viewMode, 'debug', 'a mode no renderer has is not asked for');
        // storage that throws is no reason for the bar to
        const throwing = { getItem() { throw new Error('blocked'); }, setItem() { throw new Error('blocked'); } };
        const three = createModeBar({ root: document.createElement('span'), frame: two.frame, storage: throwing, debugViews: DEBUG_VIEWS });
        three.restore();
        const back = three.choose('flat');
        await two.frame.settled();
        ctx.eq(await back, true, 'a bar whose storage throws still switches modes');
        three.dispose();
      } finally { again.dispose(); two.done(); }
    },
  },
  {
    name: 'notes: the loader\'s warnings and the shapes that were not drawn show as "N notes", each text once with its count, and the badge goes when a file has none',
    break: 'load-notes-hidden',
    rule: async (ctx) => {
      // the lists: a text that comes twice is one line with a count, and every one counts in the badge
      const c = collectNotes({ warnings: ['a', 'a', 'b'], skipped: ['c', 'a'] });
      ctx.eq(c.total, 5, 'five notes in all');
      ctx.eq(c.notes.map((n) => `${n.kind}:${n.text}:${n.count}`).join(), 'file:a:2,file:b:1,not drawn:c:1,not drawn:a:1', 'each text once for each kind, with how many times it came');
      ctx.eq(collectNotes({}).total, 0, 'nothing, no notes');
      // a file with a primitive that is not drawn (points) and one whose index count does not fit its mode
      const w = new GlbWriter();
      const points = w.mesh([{ attributes: { POSITION: w.accessor(new Float32Array([0, 0, 0, 1, 0, 0]), 'VEC3', { min: [0, 0, 0], max: [1, 0, 0] }) }, mode: 0 }]);
      const odd = addMesh(w, { positions: new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0]), indices: new Uint16Array([0, 1, 2, 0]), min: [0, 0, 0], max: [1, 1, 0] });
      w.scene([w.node({ name: 'points', mesh: points }), w.node({ name: 'odd', mesh: odd })]);
      const noisy = w.build();
      const env = await makeFrame(ctx, { width: 160, height: 120 });
      const button = document.createElement('button');
      const panel = document.createElement('div');
      const badge = createNotesBadge({ button, panel });
      const off = wireLoadNotes(env.frame, badge);
      try {
        await openBytes(env.frame, boxRow(1, [0.5, 0.5, 0.5]));
        ctx.eq(button.hidden, true, 'a file without notes: no badge');
        // a new version of the open file comes in by a reload
        const parsed = await loadGlb(noisy, { readBin: true });
        const want = collectNotes({ warnings: parsed.model.warnings, skipped: [] });
        await env.frame.reload(parsed.model, parsed.bin);
        const info = env.frame.scene.info;
        ctx.assert(info.skipped.length >= 1, `the scene skipped the points: ${info.skipped}`);
        ctx.assert(parsed.model.warnings.length >= 1, `the reader warned of the odd index count: ${parsed.model.warnings}`);
        const all = collectNotes({ warnings: parsed.model.warnings, skipped: info.skipped });
        ctx.assert(want.total >= 1 && all.total >= 2, 'at least a warning and a skipped shape');
        ctx.eq(button.hidden, false, 'a file with notes: the badge is there');
        ctx.eq(button.textContent, `${all.total} notes`, 'it says how many');
        ctx.eq(panel.querySelectorAll('li').length, all.notes.length, 'the list has each note once');
        ctx.assert([...panel.querySelectorAll('li')].some((li) => /points/.test(li.textContent)), 'the skipped points are named');
        button.click();
        ctx.eq(panel.style.display, 'block', 'pressing the badge opens the list');
        button.click();
        ctx.eq(panel.style.display, 'none', 'and again closes it');
        // a reload that is discarded leaves the notes as they were
        const other = await loadGlb(boxRow(1, [0.2, 0.2, 0.2]), { readBin: true });
        const staged = await env.frame.stageReload(other.model, other.bin);
        staged.discard();
        ctx.eq(button.hidden, false, 'a version that was built and not used changes nothing');
        // the next version has none
        const clean = await loadGlb(boxRow(1, [0.2, 0.2, 0.2]), { readBin: true });
        await env.frame.reload(clean.model, clean.bin);
        ctx.eq(button.hidden, true, 'a new version without notes: the badge goes');
        // and a file opened afresh: the first one's notes appear, then go with the next file
        await openBytes(env.frame, noisy);
        ctx.eq(button.hidden, false, 'a file opened with notes shows them');
        await openBytes(env.frame, boxRow(1, [0.5, 0.5, 0.5]));
        ctx.eq(button.hidden, true, 'and the next file without any hides them');
      } finally { off(); env.done(); }
    },
  },
  {
    name: 'mode bar: a toggle changed from anywhere (the Look panel, a later job) shows on the bar at once',
    break: 'modebar-toggles-stale',
    rule: async (ctx) => {
      const env = await makeFrame(ctx, { width: 96, height: 64, renderers: { debug: () => createDebugRenderer() }, wgsl: [DEBUG_WGSL] });
      const root = document.createElement('span');
      const bar = createModeBar({ root, frame: env.frame, storage: memoryStorage(), debugViews: DEBUG_VIEWS });
      try {
        const button = (key) => root.querySelector(`button[data-toggle="${key}"]`);
        ctx.eq(button('ao').getAttribute('aria-pressed'), String(env.frame.toggles.ao), 'the bar starts as the frame is');
        const was = env.frame.toggles.ao;
        env.frame.setToggles({ ao: !was }); // not the bar's own button
        ctx.eq(button('ao').getAttribute('aria-pressed'), String(!was), 'a change made through the frame is on the button');
        env.frame.setToggles({ ao: was, shadows: !env.frame.toggles.shadows });
        ctx.eq(button('ao').getAttribute('aria-pressed'), String(was), 'a change back too');
        ctx.eq(button('shadows').getAttribute('aria-pressed'), String(env.frame.toggles.shadows), 'and two at once');
        const ao = button('ao');
        bar.dispose();
        const after = env.frame.toggles.ao;
        env.frame.setToggles({ ao: !after });
        ctx.eq(ao.getAttribute('aria-pressed'), String(after), 'a bar that was disposed is left alone');
        ctx.eq(Object.prototype.hasOwnProperty.call(env.frame, 'setToggles'), false, 'and the frame has its own setToggles again');
      } finally { bar.dispose(); env.done(); }
    },
  },
  {
    name: 'mode bar: a toggle the mode shown does not use is aria-disabled, not disabled: it can be focused, says why, and does nothing when pressed',
    break: 'toggle-hard-disabled',
    rule: async (ctx) => {
      const env = await makeFrame(ctx, { width: 96, height: 64 });
      const root = document.createElement('span');
      document.body.append(root);
      const bar = createModeBar({ root, frame: env.frame, storage: memoryStorage() });
      try {
        const toggles = [...root.querySelectorAll('button[data-toggle]')];
        ctx.eq(toggles.length, 4, 'four toggles');
        for (const t of toggles) {
          ctx.eq(t.getAttribute('aria-disabled'), 'true', `${t.textContent}: greyed with aria-disabled`);
          ctx.eq(t.disabled, false, `${t.textContent}: not disabled, so the keyboard reaches it`);
          t.focus();
          ctx.eq(document.activeElement, t, `${t.textContent}: it takes the focus`);
          const why = document.getElementById(t.getAttribute('aria-describedby'));
          ctx.assert(why && /Flat does not use this/.test(why.textContent), `${t.textContent}: the reason is its description: "${why && why.textContent}"`);
        }
        const before = JSON.stringify(env.frame.toggles);
        toggles[1].click();
        ctx.eq(JSON.stringify(env.frame.toggles), before, 'pressing a greyed toggle changes nothing');
        // a mode that uses the toggles: they are live again, with no reason left
        Object.defineProperty(env.frame, 'viewMode', { get: () => 'lit', configurable: true });
        bar.update();
        for (const t of toggles.filter((x) => ['shadows', 'ao', 'sky'].includes(x.dataset.toggle))) {
          ctx.eq(t.hasAttribute('aria-disabled'), false, `${t.textContent}: in Lit it is live`);
          ctx.eq(t.hasAttribute('aria-describedby'), false, `${t.textContent}: and has no reason`);
        }
        delete env.frame.viewMode;
      } finally { bar.dispose(); root.remove(); env.done(); }
    },
  },
  {
    name: 'page: the tabs of the right panel say which one is selected (aria-selected, not a pressed state) and show only its panel',
    break: 'tabs-pressed-not-selected',
    rule: async (ctx) => {
      // the tabs as the page wires them: the selected one says so, the other panel is hidden
      const mk = (n) => { const b = document.createElement('button'); const p = document.createElement('div'); b.id = n; return { name: n, button: b, panel: p }; };
      const one = mk('one');
      const two = mk('two');
      const changes = [];
      const tabs = wireTabs([one, two], { onChange: (n) => changes.push(n) });
      ctx.eq(one.button.hasAttribute('aria-pressed'), false, 'a tab has no pressed state: that belongs to a toggle button');
      ctx.eq(one.button.getAttribute('aria-selected'), 'true', 'the first tab is selected at the start');
      ctx.eq(two.button.getAttribute('aria-selected'), 'false', 'the second is not');
      ctx.eq([one.panel.hidden, two.panel.hidden].join(), 'false,true', 'only the first panel shows');
      two.button.click();
      ctx.eq([one.button.getAttribute('aria-selected'), two.button.getAttribute('aria-selected')].join(), 'false,true', 'a click selects the other tab');
      ctx.eq([one.panel.hidden, two.panel.hidden].join(), 'true,false', 'and shows its panel');
      tabs.show('one');
      ctx.eq(tabs.selected(), 'one', 'show() selects by name');
      ctx.eq(changes.join(), 'two,one', 'and every change is announced once');
    },
  },
  {
    name: 'page: choosing a Debug view gives the focus back to the page, so W A S D move the camera again',
    break: 'debugview-keeps-focus',
    rule: async (ctx) => {
      const env = await makeFrame(ctx, { width: 96, height: 64, renderers: { debug: () => createDebugRenderer() }, wgsl: [DEBUG_WGSL] });
      const root = document.createElement('span');
      document.body.append(root);
      const bar = createModeBar({ root, frame: env.frame, storage: memoryStorage(), debugViews: DEBUG_VIEWS });
      try {
        await openBytes(env.frame, boxRow(1, [0.5, 0.5, 0.5]));
        const list = root.querySelector('select');
        list.focus();
        ctx.eq(document.activeElement, list, 'the Debug view list has the focus');
        list.value = 'normals';
        list.dispatchEvent(new Event('change'));
        ctx.assert(document.activeElement !== list, 'after a choice it does not');
        await env.frame.settled();
      } finally { bar.dispose(); root.remove(); env.done(); }
    },
  },
  {
    name: 'page: choosing a camera of the file gives the focus back to the page',
    break: 'cameralist-keeps-focus',
    rule: async (ctx) => {
      const select = document.createElement('select');
      document.body.append(select);
      try {
        const picks = [];
        const list = wireCameraList(select, (i) => picks.push(i));
        list.fill(['north', 'south']);
        select.focus();
        ctx.eq(document.activeElement, select, 'the camera list has the focus');
        select.value = '1';
        select.dispatchEvent(new Event('change'));
        ctx.eq(picks.join(), '1', 'the camera was chosen');
        ctx.assert(document.activeElement !== select, 'and the list gave the focus back');
      } finally { select.remove(); }
    },
  },
  {
    name: 'notes: the list shows at most a fixed number of rows and the badge counts every note, including the ones the reader left out',
    break: 'notes-list-uncapped',
    rule: async (ctx) => {
      // a file of line primitives: thousands of different shapes not drawn; and a reader that kept 100 warnings of 1,000
      const warnings = Array.from({ length: 100 }, (_, i) => `warning ${i}`);
      warnings.push('... and 900 more warnings');
      const skipped = Array.from({ length: 5000 }, (_, i) => `mesh ${i}, primitive 0: lines are not drawn yet`);
      const c = collectNotes({ warnings, skipped });
      ctx.eq(c.total, 100 + 900 + 5000, 'every note counts: the closing line stands for the 900 it left out, it is not one more');
      ctx.eq(c.notes.length, MAX_NOTE_ROWS, 'the list has the most rows');
      ctx.eq(c.unlisted, 101 + 5000 - MAX_NOTE_ROWS, 'and says how many kinds did not fit');
      const button = document.createElement('button');
      const panel = document.createElement('div');
      const badge = createNotesBadge({ button, panel });
      badge.set({ warnings, skipped });
      ctx.eq(button.textContent, '6,000 notes', 'the badge says the true total');
      ctx.eq(panel.querySelectorAll('li').length, MAX_NOTE_ROWS + 1, 'the panel has the capped rows and one line for the rest');
      ctx.assert(/4,901 more/.test(panel.querySelector('li[data-kind="more"]').textContent), `the last line: "${panel.querySelector('li[data-kind="more"]').textContent}"`);
      // a small file: no cap line
      badge.set({ warnings: ['a'], skipped: [] });
      ctx.eq(panel.querySelector('li[data-kind="more"]'), null, 'a short list has no "more" line');
      ctx.eq(button.textContent, '1 note', 'one note');
    },
  },
];
