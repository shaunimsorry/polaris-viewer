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
// what it says when it is opened from a file instead of through the helper server, and shader text
// from a checkout with Windows line ends.

import { checkFileUrl } from '../src/platform/files.js';
import { composeShader } from '../src/core/shadertext.js';
import { isBroken } from '../src/core/testhooks.js';
import { shaders } from './lib/engine.js';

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
];
