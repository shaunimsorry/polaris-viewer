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
//
// Where the browser can give a file handle (the picker `showOpenFilePicker`, a dropped item's
// `getAsFileSystemHandle()`), the callback gets it as a second argument: a handle can be asked again
// for the file as it is now, which is how the page sees that the file was saved (src/platform/live.js).
// Without one (a plain file input, an older browser) the second argument is null and the file is not watched.

import { isBroken } from '../core/testhooks.js';

/** Whether this browser has the file picker that returns a handle. */
export const canPickHandle = () => typeof showOpenFilePicker === 'function';

/**
 * Ask the user for a GLB with the picker that returns a handle. Resolves with `{ file, handle }`, or with null
 * when the user cancelled.
 */
export async function pickHandle() {
  let handles;
  try {
    handles = await showOpenFilePicker({
      multiple: false,
      types: [{ description: 'GLB files', accept: { 'model/gltf-binary': ['.glb'] } }],
    });
  } catch (e) {
    if (e && e.name === 'AbortError') return null;
    throw e;
  }
  const handle = handles[0];
  return { handle, file: await handle.getFile() };
}

/**
 * Wire a file input and a drop zone. `onFile(file, handle)` is called with a File and, when the browser gave one,
 * its handle (else null). The handle may be a promise: a dropped item's handle is asked for during the drop and
 * answers a moment later. Returns a function that removes the listeners.
 */
export function wireFileInputs({ input, dropTarget, onFile }) {
  const onChange = () => {
    const f = input.files && input.files[0];
    if (f) onFile(f, null);
    input.value = '';
  };
  const onOver = (ev) => { ev.preventDefault(); dropTarget.classList.add('dragging'); };
  const onLeave = () => dropTarget.classList.remove('dragging');
  const onDrop = (ev) => {
    ev.preventDefault();
    dropTarget.classList.remove('dragging');
    const dt = ev.dataTransfer;
    if (!dt) return;
    // the handle must be asked for now, while the drop is being handled: the items are gone afterwards
    const item = dt.items ? [...dt.items].find((i) => i.kind === 'file') : null;
    const handle = item && typeof item.getAsFileSystemHandle === 'function' && !isBroken('drop-handle-ignored')
      ? item.getAsFileSystemHandle().then((h) => (h && h.kind === 'file' ? h : null), () => null)
      : null;
    const f = dt.files && dt.files[0];
    if (f) onFile(f, handle);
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
