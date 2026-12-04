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

// The Look tab of the right panel (N): sun, sky, exposure and the toggles with their parameters: a stub. Owner: job J3 (view modes design,
// sections 4 and 8.1). The container is `#look` in index.html; this fills it.

/**
 * Fill the Look tab.
 * @param {HTMLElement} el the tab's container
 * @param {{ frame: object, keys: object }} ctx the frame and the key registry
 * @returns {{ dispose(): void }}
 */
export function mountLookPanel(el, ctx) {
  void ctx;
  const p = document.createElement('p');
  p.className = 'soon';
  p.textContent = 'The sun, sky and exposure controls arrive in a later version.';
  el.append(p);
  return { dispose() { p.remove(); } };
}
