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

// Minimal look-around input (stage 1; the fly camera is stage 2): drag to orbit around the
// view target, wheel to zoom. Pointer events on the canvas.

/**
 * @param {HTMLElement} el the canvas
 * @param {{ orbit(dAzimuth: number, dElevation: number): void, zoom(factor: number): void }} camera
 * @param {() => void} onChange called after each change (to draw again)
 * @returns {() => void} removes the listeners
 */
export function wireOrbit(el, camera, onChange) {
  let drag = null;
  const down = (ev) => {
    if (ev.button !== 0) return;
    drag = { x: ev.clientX, y: ev.clientY, id: ev.pointerId };
    el.setPointerCapture(ev.pointerId);
  };
  const move = (ev) => {
    if (!drag || ev.pointerId !== drag.id) return;
    const dx = ev.clientX - drag.x;
    const dy = ev.clientY - drag.y;
    drag.x = ev.clientX;
    drag.y = ev.clientY;
    camera.orbit(-dx * 0.005, dy * 0.005);
    onChange();
  };
  const up = (ev) => {
    if (drag && ev.pointerId === drag.id) { el.releasePointerCapture(ev.pointerId); drag = null; }
  };
  const wheel = (ev) => {
    ev.preventDefault();
    camera.zoom(Math.exp(ev.deltaY * 0.001));
    onChange();
  };
  el.addEventListener('pointerdown', down);
  el.addEventListener('pointermove', move);
  el.addEventListener('pointerup', up);
  el.addEventListener('pointercancel', up);
  el.addEventListener('wheel', wheel, { passive: false });
  return () => {
    el.removeEventListener('pointerdown', down);
    el.removeEventListener('pointermove', move);
    el.removeEventListener('pointerup', up);
    el.removeEventListener('pointercancel', up);
    el.removeEventListener('wheel', wheel);
  };
}
