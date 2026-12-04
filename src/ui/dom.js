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

// The one little helper the panels that build their own elements share (the Info tab, the Objects panel). Their styles are in index.html, with the
// page's colour tokens: a panel module sets no `<style>` of its own.

/**
 * Make an element: `make(doc, 'button', { type: 'button', className: 'btn' }, 'Hide')`. `props` are assigned to the element, and the children
 * (nodes or text) appended.
 * @param {Document} doc @param {string} tag @param {object} [props] @param {...(Node | string)} kids @returns {HTMLElement}
 */
export function make(doc, tag, props = {}, ...kids) {
  const n = doc.createElement(tag);
  Object.assign(n, props);
  n.append(...kids);
  return n;
}
