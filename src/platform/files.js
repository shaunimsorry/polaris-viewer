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

// Getting a GLB into the page: a file picker, drag and drop, and the ?file=<url> parameter.
// Every path ends in a callback with something `openSource` (src/platform/source.js) accepts:
// a File, or a URL string. A URL from the address bar is checked first (`checkFileUrl`): the page
// opens files from its own server only.

import { isBroken } from '../core/testhooks.js';

/** Wire a file input and a drop zone. `onFile(file)` is called with a File. Returns a function that removes the listeners. */
export function wireFileInputs({ input, dropTarget, onFile }) {
  const onChange = () => {
    const f = input.files && input.files[0];
    if (f) onFile(f);
    input.value = '';
  };
  const onOver = (ev) => { ev.preventDefault(); dropTarget.classList.add('dragging'); };
  const onLeave = () => dropTarget.classList.remove('dragging');
  const onDrop = (ev) => {
    ev.preventDefault();
    dropTarget.classList.remove('dragging');
    const f = ev.dataTransfer && ev.dataTransfer.files && ev.dataTransfer.files[0];
    if (f) onFile(f);
  };
  input.addEventListener('change', onChange);
  dropTarget.addEventListener('dragover', onOver);
  dropTarget.addEventListener('dragleave', onLeave);
  dropTarget.addEventListener('drop', onDrop);
  return () => {
    input.removeEventListener('change', onChange);
    dropTarget.removeEventListener('dragover', onOver);
    dropTarget.removeEventListener('dragleave', onLeave);
    dropTarget.removeEventListener('drop', onDrop);
  };
}

/** The ?file=<url> parameter of the page, or null. */
export function fileParameter(search = location.search) {
  const v = new URLSearchParams(search).get('file');
  return v && v.length > 0 ? v : null;
}

/**
 * Decide whether the page may fetch `value` (the ?file= parameter). Only an http or https address
 * on the page's own origin is accepted, so a shared link cannot make the viewer download a file
 * from, or send a request to, another host. A relative address is resolved against `base`.
 * @param {string} value
 * @param {string} [base] the page address (location.href)
 * @returns {{ url: string, error: null } | { url: null, error: string }}
 */
export function checkFileUrl(value, base = location.href) {
  const refuse = (why) => ({ url: null, error: `${why} The viewer only opens files from the server it came from. Download the file and open it with the Open GLB button, or drop it on the page.` });
  let u;
  let page;
  try {
    page = new URL(base);
    u = new URL(value, page);
  } catch {
    return refuse('This address is not a valid URL.');
  }
  if (u.protocol !== 'http:' && u.protocol !== 'https:') return refuse(`The address uses "${u.protocol}", not http or https.`);
  if (u.username !== '' || u.password !== '') return refuse('The address contains a user name or password.');
  if (u.origin !== page.origin && !isBroken('file-url-any-origin')) return refuse(`The address is on another origin (${u.origin}), not ${page.origin}.`);
  return { url: u.href, error: null };
}
