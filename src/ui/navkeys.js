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

// The view keys: Numpad views, F (frame), the middle and right drags (pan, zoom): a stub. Owner: job J9b (view modes design, sections 5.3 and 8.1).
// It registers handlers with the key registry (src/ui/keys.js) for the actions `view.frame`, `view.pan` and `view.zoom`, and never edits the table.

/**
 * Register the handlers of the view actions.
 * @param {object} keys the key registry
 * @param {{ frame: object, input: object }} ctx the frame and the page's input
 * @returns {{ dispose(): void }}
 */
export function registerNavKeys(keys, ctx) {
  void keys;
  void ctx;
  return { dispose() {} };
}
