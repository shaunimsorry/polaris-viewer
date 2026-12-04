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

// The last file handle the page opened, kept in IndexedDB so that after a page reload the page can offer
// to open (and watch) the same file again with one click. A handle can be stored but its permission
// cannot: the browser asks the user once, when the page asks `requestPermission` on the click.
// Everything here fails quietly (a private window, blocked storage): the page just has nothing to offer.

import { isBroken } from '../core/testhooks.js';

const DB = 'polaris';
const STORE = 'handles';
const KEY = 'last';

/** @param {IDBFactory} [factory] indexedDB; a stand-in in tests */
function open(factory) {
  return new Promise((resolve, reject) => {
    const req = factory.open(DB, 1);
    req.onupgradeneeded = () => { req.result.createObjectStore(STORE); };
    req.onsuccess = () => resolve(req.result);
    req.onerror = () => reject(req.error);
    req.onblocked = () => reject(new Error('the database is blocked'));
  });
}

async function run(factory, mode, fn) {
  const db = await open(factory);
  try {
    return await new Promise((resolve, reject) => {
      const tx = db.transaction(STORE, mode);
      const req = fn(tx.objectStore(STORE));
      tx.oncomplete = () => resolve(req ? req.result : undefined);
      tx.onerror = () => reject(tx.error);
      tx.onabort = () => reject(tx.error || new Error('the transaction was aborted'));
    });
  } finally { db.close(); }
}

/** Remember `handle` as the last file opened. Resolves true when it was stored. */
export async function saveHandle(handle, factory = globalThis.indexedDB) {
  if (!factory || !handle || isBroken('handle-store-skips-save')) return false;
  try {
    await run(factory, 'readwrite', (store) => store.put(handle, KEY));
    return true;
  } catch {
    return false;
  }
}

/** The handle stored last, or null when there is none (or storage is not available). */
export async function loadHandle(factory = globalThis.indexedDB) {
  if (!factory) return null;
  try {
    const h = await run(factory, 'readonly', (store) => store.get(KEY));
    return h && typeof h.getFile === 'function' ? h : null;
  } catch {
    return null;
  }
}

/** Forget the stored handle. */
export async function forgetHandle(factory = globalThis.indexedDB) {
  if (!factory) return;
  try { await run(factory, 'readwrite', (store) => store.delete(KEY)); } catch { /* nothing to forget */ }
}

/**
 * Ask permission to read the file behind `handle`, which the browser may show to the user (once). Needs a user
 * gesture the first time. Resolves true when reading is allowed.
 */
export async function allowRead(handle) {
  const opts = { mode: 'read' };
  try {
    if (typeof handle.queryPermission === 'function' && (await handle.queryPermission(opts)) === 'granted') return true;
    if (typeof handle.requestPermission === 'function') return (await handle.requestPermission(opts)) === 'granted';
  } catch {
    return false;
  }
  return true; // a handle that has no permission calls (a stand-in) can be read
}
