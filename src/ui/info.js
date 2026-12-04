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

// The Info tab of the right panel (N): the selected object's name, path, key, materials, extras, size and the clicked point: a stub.
// Owner: job J8b (view modes design, sections 5.1 and 8.1). The container is `#info` in index.html; this fills it.

/**
 * Fill the Info tab.
 * @param {HTMLElement} el the tab's container
 * @param {{ frame: object, keys: object }} ctx the frame and the key registry
 * @returns {{ dispose(): void }}
 */
export function mountInfo(el, ctx) {
  void ctx;
  const p = document.createElement('p');
  p.className = 'soon';
  p.textContent = 'Select an object to see what it is: this arrives in a later version.';
  el.append(p);
  return { dispose() { p.remove(); } };
}
