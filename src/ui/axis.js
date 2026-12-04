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

// The axis widget (top right, 96 px): the axes as the camera sees them; a click on an axis looks along it, a drag orbits: a stub.
// Owner: job J9b (view modes design, sections 5.1 and 8.1). The container is `#axis` in index.html (hidden until this shows it).

/**
 * Fill the axis widget.
 * @param {HTMLElement} el the widget's container
 * @param {{ frame: object, keys: object }} ctx the frame and the key registry
 * @returns {{ dispose(): void }}
 */
export function mountAxis(el, ctx) {
  void el;
  void ctx;
  return { dispose() {} };
}
