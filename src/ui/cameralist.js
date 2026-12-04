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

// The list of the file's cameras (a <select>): choosing one cuts to it. The list goes back to its heading
// after each choice, so choosing the same camera again, after moving away, fires a `change` again.

import { isBroken } from '../core/testhooks.js';

/**
 * @param {HTMLSelectElement} select
 * @param {(index: number) => void} pick called with the position in the list of names given to `fill`
 * @returns {{ fill(names: string[]): void }}
 */
export function wireCameraList(select, pick) {
  select.addEventListener('change', () => {
    if (select.value === '') return;
    pick(Number(select.value));
    if (!isBroken('cameralist-keeps-choice')) select.value = ''; // planted break: the choice stays, so the same camera cannot be chosen again
    if (!isBroken('cameralist-keeps-focus')) select.blur(); // planted break: focus stays in the list, and W A S D are typing until the view is clicked
  });
  return {
    /** The cameras of the open file, by node name. */
    fill(names) {
      select.textContent = '';
      const first = document.createElement('option');
      first.value = '';
      first.textContent = names.length ? 'Cameras of the file' : 'No cameras in the file';
      select.append(first);
      names.forEach((name, i) => { const o = document.createElement('option'); o.value = String(i); o.textContent = name; select.append(o); });
      select.disabled = names.length === 0;
    },
  };
}
