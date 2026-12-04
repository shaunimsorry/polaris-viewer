# Polaris

**A GLB / glTF 2.0 viewer for large 3D scenes, built from scratch on WebGPU.**

Plain JavaScript modules, WGSL shaders, no outside libraries and no build step. Open a file, fly through it at street level, click anything to see what it is, and see your edits the moment you save them.

> Work in progress. What is listed below is built and tested; what is not built yet is under [Coming next](#coming-next).

## What it does

- **Opens big files fast and keeps them smooth.** Geometry is cut into clusters of 128 triangles and culled on the GPU, with two-phase occlusion culling, so only what you can see is drawn. Files are read in slices and drawn straight from their own bytes.
- **Automatic reload.** Save the GLB again in the tool that made it and the new picture appears, usually in well under a second, with the camera, the view and the selection kept. A half-written file is never shown.
- **Walk, drive and fly.** Orbit like a modelling tool, or walk at eye height (1.6 m) and drive at car height (1.2 m) with the eye following the ground. Free flight, ten times faster with Shift. The file's own cameras are one click away.
- **Blender-style navigation.** Numpad views (front, right, top and their opposites), 15° orbit steps, F to frame, an axis widget, and axis names for Blender, Maya, glTF or a Z-up left-handed convention.
- **View modes.** Flat, Solid (smooth shading from the file's normals), Wire and Wire over Flat, and Debug views that colour by cluster, object, material, normal, occlusion phase or depth.
- **Select and inspect.** Click any object to outline it and see its name, path, materials, size and its own data from the file. An object tree with search, show and hide, isolate (H, Alt+H, Shift+H, as in Blender).
- **Measure.** Click two points for the distance and its X, Y and Z parts, exact to the millimetre even 20 km from the origin.
- **Light the scene.** Sun direction and brightness, sky, exposure and lighting presets; a sun stored in the file is used as the start.
- **Private by default.** The small helper server listens on `127.0.0.1` only and serves nothing but the viewer and the file you give it.

## Quick start

1. Install **Python 3** (from python.org; tick "Add python.exe to PATH").
2. Double-click **`start-polaris.cmd`**. Chrome (or Edge) opens on the viewer.
3. Drag a `.glb` onto the page, use **Open GLB**, or drag the file onto `start-polaris.cmd` itself.

Then: drag to orbit, wheel to zoom, **2** to walk, **3** to drive; the **Help** button lists everything else.

Options for `start-polaris.cmd` (or `tools/helper.py serve`): `--browser chrome|edge|default`, `--port 9000`, `--no-open`. Opening `index.html` straight from a folder does not work, because browsers do not let a page loaded from a file load its own modules; the page says so.

Page option `?reuse=1` (added to the address of the viewer): Flat, Solid and Debug draw each shared vertex of a cluster once, from an index stream, with the same picture byte for byte. It costs GPU memory (a table and a stream per file) and a little time at load, and is off by default while its gain is measured.

## Controls at a glance

| | |
|---|---|
| **Orbit** (1) | Drag to turn, wheel to zoom, Shift+middle or right drag to pan. |
| **Walk** (2), **Drive** (3), **Free** (4) | W A S D or arrows; click the view to look with the mouse, Esc to give it back; Shift for ten times the speed. |
| **Numpad** 1 / 3 / 7 | Front / Right / Top (Ctrl: the opposite side); 9 flips, 2 4 6 8 orbit, + − zoom, . frames the selection. |
| **F**, **Home** | Frame the selection (or everything); back to the start view. |
| **Click**, **Shift+click** | Select; add to or take out of the selection. |
| **H**, **Alt+H**, **Shift+H** | Hide the selection, show all, isolate. |
| **Z**, **Shift+Z** | Next view mode; Wire on and off. |
| **T**, **N**, **M** | Objects tree, Info and Look panel, Measure. |

The full guide, with every key, every panel and the known limits, is in **[docs/user-guide.md](docs/user-guide.md)**. The Help button in the viewer lists every key from the same table the viewer uses.

## Requirements

- Windows.
- Python 3 (standard library only; nothing else is installed or downloaded).
- A browser with WebGPU: current Chrome or Edge, with an up-to-date graphics driver.

## How it is built

- **No outside code.** The glTF reader, the renderer, the culling, the camera and the UI are written here from the public specifications. Python's standard library runs the helper and the tests.
- **A browser-free core.** `src/core/` holds the scene, culling, camera and frame logic with no browser code; `src/platform/` and `src/ui/` hold the rest. Renderers (`src/render/`) plug into one frame core.
- **Precision far from the origin.** The eye is kept in 64-bit and positions are made relative to it, so large coordinates do not jitter.
- **Tested.** Every test has a planted break that must make it fail; a self-check proves each guard of the test harness matters; today's Flat picture is pinned byte for byte.

## Coming next

Not built yet, in roughly this order: a lit mode with sun, sky and haze; shadows and ambient occlusion; textures and full materials; orthographic views; faster drawing on weak GPUs through vertex reuse.

## Tests

```
python -I tools/helper.py test
python -I tools/selfcheck.py
python -I tools/ssecheck.py
```

`test` runs every test in `tests/` in a headless, throw-away Chrome and exits 0 only when all pass. `selfcheck` switches each guard of the harness off and shows that a false pass appears. `ssecheck` checks the routes with which the helper tells the page that its file changed.

## Licence

Apache License 2.0. See [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE).
