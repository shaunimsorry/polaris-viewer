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

// The Objects panel (src/ui/tree.js, src/core/treemodel.js) and what the eyes and the buttons do (src/core/visibility.js): a file of 60,000 nodes
// has 60,000 rows and a few dozen elements; the search; select and frame by click; show, hide and isolate by key, and over a reload.

import { makeFrame, openBytes, readPixels, diffPictures } from './lib/engine.js';
import { GlbWriter } from './lib/glbwriter.js';
import { addMesh, boxData } from './lib/synth.js';
import { createSelection, keyIndex } from '../src/core/selection.js';
import { createKeys } from '../src/ui/keys.js';
import { mountTree, ROW_HEIGHT } from '../src/ui/tree.js';
import { mountInfo } from '../src/ui/info.js';
import { visibilityOf } from '../src/core/visibility.js';
import { loadGlb } from '../src/core/gltf.js';

const material = (w, rgb) => w.material({ pbrMetallicRoughness: { baseColorFactor: [...rgb, 1], metallicFactor: 0 } });

/** site (a group) > block, tower, yard (a group) > shed, tank (and the boxes named in `extra`, in the yard); and road, at the top. Every node with a mesh is a box. */
function groupScene(omit = [], extra = []) {
  const w = new GlbWriter();
  const mesh = addMesh(w, boxData(), { material: material(w, [0.7, 0.6, 0.3]) });
  const nodes = {};
  const box = (name, x, z) => { nodes[name] = w.node({ name, mesh, translation: [x, 0.5, z] }); return nodes[name]; };
  const group = (name, children) => { nodes[name] = w.node({ name, children }); return nodes[name]; };
  const keep = (name, make) => (omit.includes(name) ? null : make());
  const yard = group('yard', [box('shed', 6, 0), box('tank', 8, 0), ...extra.map((name, k) => box(name, 10 + 2 * k, 0))]);
  const site = group('site', [keep('block', () => box('block', 0, 0)), box('tower', 3, 0), yard].filter((n) => n !== null));
  const road = keep('road', () => box('road', 0, 6));
  w.scene([site, road].filter((n) => n !== null));
  return { bytes: w.build(), nodes };
}

const KEYS = ['site', 'site/block', 'site/tower', 'site/yard', 'site/yard/shed', 'site/yard/tank', 'road'];

let roots = null;
/** 60,000 nodes "part 0" ... "part 59999", every one of them a root, each a box of the one shared mesh. */
function rootsScene() {
  if (roots) return roots;
  const w = new GlbWriter();
  const mesh = addMesh(w, boxData(), { material: material(w, [0.5, 0.6, 0.7]) });
  const list = [];
  for (let i = 0; i < 60000; i++) list.push(w.node({ name: `part ${i}`, mesh, translation: [(i % 300) * 2, 0, Math.floor(i / 300) * 2] }));
  w.scene(list);
  roots = w.build();
  return roots;
}

let big = null;
/** One root with 60,000 children named "part 0" ... "part 59999", each a box of the one shared mesh. */
function bigScene() {
  if (big) return big;
  const w = new GlbWriter();
  const mesh = addMesh(w, boxData(), { material: material(w, [0.5, 0.6, 0.7]) });
  const kids = [];
  for (let i = 0; i < 60000; i++) kids.push(w.node({ name: `part ${i}`, mesh, translation: [(i % 300) * 2, 0, Math.floor(i / 300) * 2] }));
  const root = w.node({ name: 'root', children: kids });
  w.scene([root]);
  big = w.build();
  return big;
}

async function open(ctx, file, options = {}) {
  const env = await makeFrame(ctx, { width: 96, height: 72, ...options });
  const f = file.bytes || file;
  await openBytes(env.frame, f);
  env.nodes = file.nodes || {};
  return env;
}

/** The tree panel in a page element of 600 px height, with a selection. */
function mount(env, extra = {}) {
  const host = document.createElement('div');
  document.body.append(host);
  const selection = createSelection(env.frame);
  const keys = createKeys();
  const ctx = { frame: env.frame, keys, selection, ...extra };
  const tree = mountTree(host, ctx);
  tree.scroller.style.height = '600px';
  tree.render();
  const done = env.done;
  env.done = () => { tree.dispose(); host.remove(); selection.dispose(); done(); };
  return { tree, selection, keys, host, ctx };
}

const labelsOf = (tree) => tree.rowElements().map((r) => r.querySelector('.label').textContent);
const rowOf = (tree, label) => tree.rowElements().find((r) => r.querySelector('.label').textContent === label);
const click = (el, init = {}) => el.dispatchEvent(new MouseEvent('click', { bubbles: true, cancelable: true, ...init }));

export const tests = [
  {
    name: 'tree: 60,000 nodes are 60,000 rows and at most 60 elements, whatever the scroll position; the search finds one node among them; building the keys and the rows stays quick',
    break: 'tree-renders-all-rows',
    rule: async (ctx) => {
      const env = await open(ctx, bigScene());
      try {
        const f = env.frame;
        const t0 = performance.now();
        const index = keyIndex(f.scene);
        const keyMs = performance.now() - t0;
        ctx.eq(index.size, 60001, 'the keys of all the nodes');
        ctx.assert(keyMs < 2000, `keyIndex of 60,000 nodes took ${keyMs.toFixed(0)} ms`);
        const { tree } = mount(env);
        const model = tree.model();
        ctx.eq(model.rowCount, 60001, 'the root and its 60,000 children are rows (the root is open)');
        ctx.assert(model.buildMs < 1000, `the tree model of 60,000 nodes took ${model.buildMs.toFixed(0)} ms`);
        ctx.assert(tree.rowElements().length <= 60, `rows on the page at the top: ${tree.rowElements().length}`);
        ctx.assert(tree.rowElements().length >= 10, `and enough of them to fill 600 px: ${tree.rowElements().length}`);
        ctx.eq(labelsOf(tree)[0], 'root', 'the first row at the top');
        for (const row of [30000, 59999, 12345]) {
          tree.scroller.scrollTop = row * ROW_HEIGHT;
          tree.render();
          const els = tree.rowElements();
          ctx.assert(els.length <= 60, `rows on the page at row ${row}: ${els.length}`);
          const labels = labelsOf(tree);
          ctx.assert(labels.includes(`part ${row - 1}`), `the row ${row} (part ${row - 1}) is on the page at its place: ${labels.slice(0, 3).join(', ')} ...`);
          const at = els.find((e) => e.querySelector('.label').textContent === `part ${row - 1}`);
          ctx.eq(at.offsetTop, row * ROW_HEIGHT, 'and at the height of its row');
          ctx.eq(Number(at.getAttribute('aria-posinset')), row, 'and says its place among its siblings (the root is alone, the parts are 60,000)');
          ctx.eq(Number(at.getAttribute('aria-setsize')), 60000, 'of 60,000');
        }
        tree.search('part 59999');
        ctx.eq(model.rowCount, 2, 'the search shows the match and the root above it');
        ctx.eq(labelsOf(tree).join('|'), 'root|part 59999', 'the rows of the search');
        tree.search('');
        ctx.eq(model.rowCount, 60001, 'an empty search shows the tree again');
      } finally { env.done(); }
    },
  },
  {
    name: 'tree: the eye of a row shows or hides the object and everything below it, a group with some of it hidden shows a half eye, and Show all brings everything back',
    break: 'visibility-subtree-ignored',
    rule: async (ctx) => {
      const env = await open(ctx, groupScene());
      try {
        const f = env.frame;
        const { tree } = mount(env);
        const vis = visibilityOf(f);
        const idx = keyIndex(f.scene);
        const node = (k) => idx.get(k);
        ctx.eq(labelsOf(tree).join('|'), 'site|block|tower|yard|road', 'the roots are open, the yard is closed');
        const eye = (label) => rowOf(tree, label).querySelector('[data-part="eye"]');
        click(eye('site'));
        for (const k of KEYS.filter((k) => k.startsWith('site'))) ctx.eq(vis.isVisible(node(k)), false, `${k} is hidden with the site`);
        ctx.eq(vis.isVisible(node('road')), true, 'the road is not');
        ctx.eq(eye('site').dataset.state, 'off', 'the eye of the site is closed');
        ctx.eq(eye('block').dataset.state, 'off', 'and the eye of the block');
        ctx.eq(eye('road').dataset.state, 'on', 'and the road is open');
        ctx.eq(eye('road').title, 'Hide road', 'the tooltip says what a click does');
        ctx.eq(eye('site').title, 'Show site', 'and for the closed one');
        ctx.eq(f.revisions.visibility, 1, 'one change counted: one call for a subtree');
        click(eye('block'));
        ctx.eq(eye('block').dataset.state, 'on', 'the block shown by its own eye');
        ctx.eq(eye('site').dataset.state, 'mixed', 'the site is then partly shown');
        ctx.eq(vis.isVisible(node('site')), false, 'the site itself is still hidden');
        click(eye('site')); // mixed -> everything shown
        for (const k of KEYS) ctx.eq(vis.isVisible(node(k)), true, `${k} is shown again`);
        ctx.eq(vis.hiddenKeys().length, 0, 'nothing is hidden');
        vis.hide(['site/yard', 'road']);
        ctx.eq(vis.hiddenKeys().sort().join(','), 'road,site/yard,site/yard/shed,site/yard/tank', 'the hidden keys');
        f.setVisible(node('site/tower'), false, { subtree: true }); // hidden behind the controller's back: its own count is not what the eye is read from
        ctx.eq(eye('tower').dataset.state, 'off', 'the eye is read from the flags');
        f.setVisible(node('site/tower'), true);
        f.renderFrame();
        await f.whenIdle();
        // the tables that went to the GPU follow: a hidden object leaves the picture
        const withAll = await readPixels(env.device, env.target.texture, 96, 72);
        vis.showAll();
        f.renderFrame();
        await f.whenIdle();
        const shown = await readPixels(env.device, env.target.texture, 96, 72);
        ctx.assert(diffPictures(withAll, shown, 0).pixels > 0, 'hiding the yard and the road changed the picture');
      } finally { env.done(); }
    },
  },
  {
    name: 'tree: the search shows the nodes that match and the ones above them, a click selects by key (Shift adds), a double click frames, a selection made elsewhere opens the branch and shows its row, and the arrow keys stay in the list',
    break: 'tree-search-keeps-all',
    rule: async (ctx) => {
      const env = await open(ctx, groupScene());
      try {
        const f = env.frame;
        const { tree, selection } = mount(env);
        const idx = keyIndex(f.scene);
        click(rowOf(tree, 'yard').querySelector('[data-part="twisty"]'));
        ctx.eq(labelsOf(tree).join('|'), 'site|block|tower|yard|shed|tank|road', 'the yard opened by its twisty');
        ctx.eq(rowOf(tree, 'yard').getAttribute('aria-expanded'), 'true', 'and says so');
        ctx.eq(rowOf(tree, 'shed').getAttribute('aria-level'), '3', 'the level of a node two below a root');
        ctx.eq(rowOf(tree, 'site').querySelector('.count').textContent, '(3)', 'a group shows its number of children');
        tree.search('SH');
        ctx.eq(labelsOf(tree).join('|'), 'site|yard|shed', 'the search (in any case) shows the match and what is above it');
        click(rowOf(tree, 'shed'));
        ctx.eq(JSON.stringify(selection.keys()), JSON.stringify(['site/yard/shed']), 'a click on a row of the search selects that node by its key');
        ctx.eq(rowOf(tree, 'shed').getAttribute('aria-selected'), 'true', 'and the row says so');
        tree.search('');
        click(rowOf(tree, 'road'), { shiftKey: true });
        ctx.eq(JSON.stringify(selection.keys()), JSON.stringify(['site/yard/shed', 'road']), 'Shift+click adds');
        click(rowOf(tree, 'road'), { shiftKey: true });
        ctx.eq(JSON.stringify(selection.keys()), JSON.stringify(['site/yard/shed']), 'Shift+click on a selected row takes it out');
        // a double click frames the node: the pivot goes to the middle of its box
        const before = f.flycam.pivot.slice();
        rowOf(tree, 'tower').dispatchEvent(new MouseEvent('dblclick', { bubbles: true, cancelable: true }));
        ctx.eq(JSON.stringify(selection.keys()), JSON.stringify(['site/tower']), 'a double click selects too');
        ctx.assert(Math.hypot(f.flycam.pivot[0] - 3, f.flycam.pivot[1] - 0.5, f.flycam.pivot[2]) < 1e-6, `the pivot is at the tower (${f.flycam.pivot}, was ${before})`);
        // a selection made elsewhere (a click on the picture) opens the branch that hides it and brings its row on screen
        click(rowOf(tree, 'site').querySelector('[data-part="twisty"]'));
        ctx.eq(labelsOf(tree).join('|'), 'site|road', 'the site is closed');
        selection.set(['site/yard/tank']);
        ctx.eq(labelsOf(tree).join('|'), 'site|block|tower|yard|shed|tank|road', 'the selection of the tank opened the site');
        ctx.eq(rowOf(tree, 'tank').getAttribute('aria-selected'), 'true', 'and its row is selected');
        // the keys of the list: the arrows move along the rows, Enter selects, and none of them reaches the page's own key handlers (the camera)
        let heard = 0;
        const spy = () => { heard++; };
        window.addEventListener('keydown', spy);
        try {
          const key = (code) => tree.scroller.dispatchEvent(new KeyboardEvent('keydown', { code, bubbles: true, cancelable: true }));
          key('Home');
          key('ArrowDown');
          key('ArrowDown');
          ctx.eq(tree.scroller.getAttribute('aria-activedescendant'), `tree-row-${idx.get('site/tower')}`, 'two Downs from the top row are on the third row');
          key('Enter');
          ctx.eq(JSON.stringify(selection.keys()), JSON.stringify(['site/tower']), 'Enter selects the row the arrows are on');
          key('End');
          key('ArrowLeft'); // the road is a leaf with no parent: stays
          ctx.eq(tree.scroller.getAttribute('aria-activedescendant'), `tree-row-${idx.get('road')}`, 'End is the last row');
          key('Home');
          key('ArrowLeft'); // the site is open: closes
          ctx.eq(labelsOf(tree).join('|'), 'site|road', 'Left closes an open group');
          key('ArrowRight');
          ctx.eq(labelsOf(tree).join('|'), 'site|block|tower|yard|shed|tank|road', 'Right opens it');
          ctx.eq(heard, 0, 'no key of the list reached the window');
        } finally { window.removeEventListener('keydown', spy); }
      } finally { env.done(); }
    },
  },
  {
    name: 'visibility: what is hidden stays hidden over a reload by key (before the first picture of the new version), a key the new version lacks is forgotten, and another file opened starts all shown',
    break: 'visibility-lost-on-reload',
    rule: async (ctx) => {
      const env = await open(ctx, groupScene());
      try {
        const f = env.frame;
        const vis = visibilityOf(f);
        vis.hide(['site/yard', 'road']);
        const draw = async () => { f.renderFrame(); await f.whenIdle(); return readPixels(env.device, env.target.texture, 96, 72); };
        const before = await draw();
        const reload = async (file) => { const p = await loadGlb(file.bytes, { readBin: true }); await f.reload(p.model, p.bin); };
        await reload(groupScene());
        const idx = keyIndex(f.scene);
        const shown = (k) => vis.isVisible(idx.get(k));
        ctx.eq(shown('site/yard'), false, 'the yard is still hidden after a reload');
        ctx.eq(shown('site/yard/tank'), false, 'and what is below it');
        ctx.eq(shown('road'), false, 'and the road');
        ctx.eq(shown('site/block'), true, 'the block was never hidden');
        ctx.eq(vis.hiddenKeys().sort().join(','), 'road,site/yard,site/yard/shed,site/yard/tank', 'the hidden keys are the same');
        const after = await draw();
        ctx.eq(diffPictures(before, after, 0).max, 0, 'the first picture of the new version is the picture of the old one');
        // a version without the road and the block: their keys drop out, the rest stays
        await reload(groupScene(['road', 'block']));
        ctx.eq(vis.hiddenKeys().sort().join(','), 'site/yard,site/yard/shed,site/yard/tank', 'the key of the road is forgotten');
        const idx2 = keyIndex(f.scene);
        ctx.eq(vis.isVisible(idx2.get('site/yard/shed')), false, 'the shed is hidden in the second version');
        ctx.eq(vis.isVisible(idx2.get('site/tower')), true, 'the tower is shown');
        // another file in place: all shown
        const p = await loadGlb(groupScene().bytes, { readBin: true });
        await f.load(p.model, p.bin);
        ctx.eq(vis.hiddenKeys().length, 0, 'another file starts with nothing hidden');
        const idx3 = keyIndex(f.scene);
        for (const k of KEYS) ctx.eq(vis.isVisible(idx3.get(k)), true, `${k} is shown in the new file`);
      } finally { env.done(); }
    },
  },
  {
    name: 'visibility: isolate hides everything and shows the subtree of the selection; the tree shows a half eye on the way down; Show all brings everything back; an unknown key changes nothing',
    break: 'isolate-keeps-others',
    rule: async (ctx) => {
      const env = await open(ctx, groupScene());
      try {
        const f = env.frame;
        const vis = visibilityOf(f);
        const idx = keyIndex(f.scene);
        const node = (k) => idx.get(k);
        const rev = f.revisions.visibility;
        ctx.eq(vis.isolate(['no such key']), 0, 'an unknown key isolates nothing');
        ctx.eq(f.revisions.visibility, rev, 'and counts no change');
        vis.isolate(['site/yard/shed']);
        for (const k of KEYS) ctx.eq(vis.isVisible(node(k)), k === 'site/yard/shed', `${k} after isolating the shed`);
        ctx.eq(vis.state(node('site')), 'mixed', 'the site has a shown node below it');
        ctx.eq(vis.state(node('road')), 'off', 'the road is off');
        ctx.eq(vis.state(node('site/yard/shed')), 'on', 'the shed is on');
        vis.isolate(['site/yard']);
        for (const k of KEYS) ctx.eq(vis.isVisible(node(k)), k.startsWith('site/yard'), `${k} after isolating the yard (a group: its subtree is shown)`);
        vis.isolate(['road', 'site/tower']);
        for (const k of KEYS) ctx.eq(vis.isVisible(node(k)), k === 'road' || k === 'site/tower', `${k} after isolating two nodes`);
        vis.showAll();
        for (const k of KEYS) ctx.eq(vis.isVisible(node(k)), true, `${k} after Show all`);
        ctx.eq(vis.hiddenKeys().length, 0, 'nothing is hidden after Show all');
        f.renderFrame();
        await f.whenIdle();
      } finally { env.done(); }
    },
  },
  {
    name: 'visibility: Hide all, Show all, Isolate and a hide of several keys are one change for the panels however many nodes they touch; with 60,000 roots Isolate takes under 100 ms, and the tree and the Info tab refresh once',
    break: 'visibility-refresh-per-root',
    rule: async (ctx) => {
      const env = await open(ctx, rootsScene());
      const host = document.createElement('div');
      document.body.append(host);
      let info = null;
      try {
        const f = env.frame;
        const vis = visibilityOf(f);
        // a listener that does nothing: it counts the changes the panels would be told of (checked first and alone, so that a controller that tells at every root fails here and not after minutes of refreshing)
        let told = 0;
        const off = vis.onChange(() => { told++; });
        const once = (what, act) => {
          const before = told;
          act();
          ctx.eq(told - before, 1, `${what}: the listeners are told once`);
        };
        once('Hide all', () => ctx.eq(vis.hideAll(), 60000, 'Hide all changes every node'));
        once('Show all', () => vis.showAll());
        once('Isolate', () => vis.isolate(['part 7']));
        vis.showAll();
        once('a hide of three keys', () => vis.hide(['part 1', 'part 2', 'part 3']));
        once('a show of two keys', () => vis.show(['part 1', 'part 2']));
        off();
        vis.showAll();
        // the panels: refreshed once for the whole of it
        const { tree, selection, keys } = mount(env);
        info = mountInfo(host, { frame: f, keys, selection });
        selection.set(['part 5']);
        const count = () => [tree.stats().visibilityRefreshes, info.stats().visibilityRefreshes];
        const refreshed = (what, from) => {
          const now = count();
          ctx.eq(now[0] - from[0], 1, `${what}: the tree refreshed once`);
          ctx.eq(now[1] - from[1], 1, `${what}: the Info tab refreshed once`);
        };
        let from = count();
        vis.hideAll();
        refreshed('Hide all', from);
        from = count();
        vis.showAll();
        refreshed('Show all', from);
        from = count();
        const t0 = performance.now();
        vis.isolate(['part 5']);
        const ms = performance.now() - t0;
        refreshed('Isolate', from);
        ctx.assert(ms < 100, `Isolate with 60,000 roots took ${ms.toFixed(0)} ms`);
        ctx.eq(vis.isVisible(keyIndex(f.scene).get('part 5')), true, 'the isolated root is shown');
        ctx.eq(vis.isVisible(keyIndex(f.scene).get('part 6')), false, 'and the others are hidden');
        ctx.eq(tree.rowElements()[5].dataset.state, 'on', 'the tree shows the isolated one open');
        ctx.eq(tree.rowElements()[6].dataset.state, 'off', 'and the next one closed');
        vis.showAll();
        from = count();
        vis.hide(['part 1', 'part 2', 'part 3']);
        refreshed('a hide of three keys', from);
        // a reload hides them again before the first picture, and the panels refresh at the swap (not once more for the hiding)
        from = count();
        const p = await loadGlb(rootsScene(), { readBin: true });
        await f.reload(p.model, p.bin);
        const now = count();
        ctx.eq(now[0] - from[0], 0, 'the re-hide at a reload tells the tree nothing of its own');
        ctx.eq(now[1] - from[1], 0, 'nor the Info tab');
        const idx = keyIndex(f.scene);
        ctx.eq(vis.isVisible(idx.get('part 2')), false, 'part 2 is still hidden after the reload');
        ctx.eq(vis.isVisible(idx.get('part 5')), true, 'part 5 is still shown');
      } finally {
        if (info) info.dispose();
        host.remove();
        env.done();
      }
    },
  },
  {
    name: 'visibility: a group that was hidden as a whole is hidden as a whole after a reload, so a child the new version added to it is hidden too; once a part of it was shown, only what was hidden is hidden again',
    break: 'visibility-new-child-shown',
    rule: async (ctx) => {
      const env = await open(ctx, groupScene());
      try {
        const f = env.frame;
        const vis = visibilityOf(f);
        const reload = async (file) => { const p = await loadGlb(file.bytes, { readBin: true }); await f.reload(p.model, p.bin); };
        vis.hide(['site/yard']);
        await reload(groupScene([], ['hut']));
        let idx = keyIndex(f.scene);
        ctx.eq(vis.isVisible(idx.get('site/yard/shed')), false, 'the shed is hidden after the reload');
        ctx.eq(vis.isVisible(idx.get('site/yard/hut')), false, 'and so is the hut, which the new version added to the yard');
        ctx.eq(vis.isVisible(idx.get('site/tower')), true, 'the tower, outside it, is shown');
        ctx.eq(vis.hiddenKeys().sort().join(), 'site/yard,site/yard/hut,site/yard/shed,site/yard/tank', 'the hidden keys now name the hut');
        // part of the yard is shown again: it is no longer hidden as a whole
        vis.show(['site/yard/shed']);
        await reload(groupScene([], ['hut', 'barn']));
        idx = keyIndex(f.scene);
        ctx.eq(vis.isVisible(idx.get('site/yard/shed')), true, 'the shed that was shown stays shown');
        ctx.eq(vis.isVisible(idx.get('site/yard/tank')), false, 'the tank stays hidden');
        ctx.eq(vis.isVisible(idx.get('site/yard/hut')), false, 'and the hut');
        ctx.eq(vis.isVisible(idx.get('site/yard/barn')), true, 'a barn the next version adds to a yard that is partly shown is shown');
        // the eye of a group that is shown as a whole again forgets it
        vis.showAll();
        await reload(groupScene([], ['hut', 'barn', 'shop']));
        idx = keyIndex(f.scene);
        ctx.eq(vis.hiddenKeys().length, 0, 'nothing was hidden, nothing is');
        ctx.eq(vis.isVisible(idx.get('site/yard/shop')), true, 'a new child of a group that was shown again is shown');
      } finally { env.done(); }
    },
  },
  {
    name: 'tree: a row is named by its own label (name, number of children, hidden), the eye is hidden from assistive technology, a row says its place among its siblings, and Space on the row shows or hides it (Enter selects)',
    break: 'tree-accessibility-old',
    rule: async (ctx) => {
      const env = await open(ctx, groupScene());
      try {
        const f = env.frame;
        const { tree, selection } = mount(env);
        const vis = visibilityOf(f);
        const idx = keyIndex(f.scene);
        const key = (code) => tree.scroller.dispatchEvent(new KeyboardEvent('keydown', { code, bubbles: true, cancelable: true }));
        click(rowOf(tree, 'yard').querySelector('[data-part="twisty"]'));
        ctx.eq(rowOf(tree, 'site').getAttribute('aria-label'), 'site, 3 children', 'a group is named with its number of children');
        ctx.eq(rowOf(tree, 'road').getAttribute('aria-label'), 'road', 'a leaf by its name');
        ctx.eq(rowOf(tree, 'shed').getAttribute('aria-label'), 'shed', 'and a row that is shown says nothing of it');
        const eye = rowOf(tree, 'road').querySelector('[data-part="eye"]');
        ctx.eq(eye.getAttribute('aria-hidden'), 'true', 'the eye is hidden from assistive technology');
        ctx.assert(eye.tagName !== 'BUTTON' && eye.tabIndex < 0, 'and is not something to tab to');
        const place = (label) => `${rowOf(tree, label).getAttribute('aria-posinset')} of ${rowOf(tree, label).getAttribute('aria-setsize')}`;
        ctx.eq([place('site'), place('road')].join(', '), '1 of 2, 2 of 2', 'the roots are two siblings');
        ctx.eq([place('block'), place('tower'), place('yard')].join(', '), '1 of 3, 2 of 3, 3 of 3', 'the children of the site are three');
        ctx.eq([place('shed'), place('tank')].join(', '), '1 of 2, 2 of 2', 'those of the yard are two');
        tree.search('sh');
        ctx.eq([place('site'), place('yard'), place('shed')].join(', '), '1 of 1, 1 of 1, 1 of 1', 'with a search, among the siblings that are shown');
        tree.search('');
        // Space: the eye of the row the arrows are on
        key('Home');
        ctx.eq(tree.scroller.getAttribute('aria-activedescendant'), `tree-row-${idx.get('site')}`, 'the arrows are on the site');
        key('Space');
        ctx.eq(vis.state(idx.get('site')), 'off', 'Space hides the site and what is below it');
        ctx.eq(selection.size, 0, 'and does not select it');
        ctx.eq(rowOf(tree, 'site').getAttribute('aria-label'), 'site, 3 children, hidden', 'the row says it is hidden');
        ctx.eq(rowOf(tree, 'shed').getAttribute('aria-label'), 'shed, hidden', 'and so does a row below it');
        key('Space');
        ctx.eq(vis.state(idx.get('site')), 'on', 'Space again shows it');
        vis.hide(['site/tower']);
        ctx.eq(rowOf(tree, 'site').getAttribute('aria-label'), 'site, 3 children, partly hidden', 'a group with some of it hidden says so');
        key('Enter');
        ctx.eq(JSON.stringify(selection.keys()), JSON.stringify(['site']), 'Enter selects the row');
      } finally { env.done(); }
    },
  },
  {
    name: 'tree: aria-activedescendant names the row the arrows are on only while that row has an element',
    break: 'tree-activedescendant-unchecked',
    rule: async (ctx) => {
      const env = await open(ctx, groupScene());
      try {
        const f = env.frame;
        const { tree } = mount(env);
        const idx = keyIndex(f.scene);
        tree.scroller.style.height = `${ROW_HEIGHT}px`; // one row high: not every row has an element
        tree.render();
        const key = (code) => tree.scroller.dispatchEvent(new KeyboardEvent('keydown', { code, bubbles: true, cancelable: true }));
        key('End');
        const id = `tree-row-${idx.get('road')}`;
        ctx.eq(tree.scroller.getAttribute('aria-activedescendant'), id, 'on the last row, which is on the page, the list names it');
        ctx.assert(document.getElementById(id) !== null, 'and the element is there');
        tree.scroller.scrollTop = 0;
        tree.render();
        ctx.eq(document.getElementById(id), null, 'scrolled away, its element is gone');
        ctx.eq(tree.scroller.getAttribute('aria-activedescendant'), null, 'and the list names no row');
        tree.scroller.scrollTop = 10 * ROW_HEIGHT;
        tree.render();
        ctx.eq(tree.scroller.getAttribute('aria-activedescendant'), id, 'it names it again when it is back');
      } finally { env.done(); }
    },
  },
  {
    name: 'tree: the status line is written only when its text changes (a scroll does not write it), so a screen reader does not read it out again',
    break: 'tree-summary-rewritten',
    rule: async (ctx) => {
      const env = await open(ctx, groupScene());
      try {
        const { tree, host } = mount(env);
        const summary = host.querySelector('[role="status"]');
        ctx.eq(summary.textContent, '7 objects', 'the summary');
        const seen = new MutationObserver(() => {});
        seen.observe(summary, { childList: true, characterData: true, subtree: true });
        for (let k = 0; k < 5; k++) { tree.scroller.scrollTop = k * 10; tree.render(); }
        ctx.eq(seen.takeRecords().length, 0, 'five renders with the same text write nothing');
        tree.search('sh');
        ctx.assert(seen.takeRecords().length > 0 && summary.textContent === '3 of 7 objects match', `a search changes it (${summary.textContent})`);
        seen.disconnect();
      } finally { env.done(); }
    },
  },
  {
    name: 'tree: the row the arrows are on is found again after a reload by its key, not by its node number (a reload that inserts or removes nodes moves the numbers)',
    break: 'tree-cursor-by-index',
    rule: async (ctx) => {
      const env = await open(ctx, groupScene());
      try {
        const f = env.frame;
        const { tree } = mount(env);
        const key = (code) => tree.scroller.dispatchEvent(new KeyboardEvent('keydown', { code, bubbles: true, cancelable: true }));
        key('Home');
        key('ArrowDown');
        key('ArrowDown');
        const active = () => tree.rowElements().filter((r) => r.dataset.active === 'true').map((r) => r.querySelector('.label').textContent);
        ctx.eq(active().join(), 'tower', 'the arrows are on the tower');
        const before = keyIndex(f.scene).get('site/tower');
        const p = await loadGlb(groupScene(['block']).bytes, { readBin: true }); // the block is gone: the nodes after it have other numbers
        await f.reload(p.model, p.bin);
        ctx.assert(keyIndex(f.scene).get('site/tower') !== before, 'the tower has another node number in the new version');
        ctx.eq(active().join(), 'tower', 'and the arrows are still on the tower');
        ctx.eq(tree.scroller.getAttribute('aria-activedescendant'), `tree-row-${keyIndex(f.scene).get('site/tower')}`, 'which is the row the list names');
        key('ArrowDown');
        ctx.eq(active().join(), 'yard', 'the next row is the one below the tower');
      } finally { env.done(); }
    },
  },
];
