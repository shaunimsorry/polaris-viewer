# Polaris

Polaris is a GLB / glTF 2.0 viewer for large 3D scenes, built from scratch on the browser's WebGPU with no outside libraries. It is plain JavaScript modules with no build step, made to open big scenes quickly and keep them smooth to move through. Work in progress.

## Run it

1. Double-click `start-polaris.cmd`.
2. A small server starts on your own computer and Chrome (or else Edge, or else your default browser) opens on the viewer. The window prints the address, for example `http://127.0.0.1:8080/`. Close the window to stop.
3. Open a GLB: drag it onto the page, use the file picker on the page, or drag the `.glb` file onto `start-polaris.cmd` itself.

The server listens on `127.0.0.1` only, so no other machine can reach it. It uses port 8080, or the next free port if that one is taken. It serves only the viewer pages and the `src/` folder, plus the one GLB you dragged onto the script.

Options (give them to `start-polaris.cmd` after the name, or to `tools/helper.py serve`):

- `--browser chrome`, `--browser edge` or `--browser default` chooses the browser. The default is Chrome, else Edge, else your default browser.
- `--port 9000` starts at another port. `--no-open` prints the address and opens no browser.

Opening `index.html` straight from a folder does not work, because browsers do not let a page loaded from a file load its own modules. The page tells you so and points to `start-polaris.cmd`.

## Automatic reload

Save the GLB again in the tool that made it and the new picture appears within about half a second, with the camera, the mode and the panels where they were.

- A file opened with the **Open GLB** button (the picker that gives the page a file handle, in Chrome or Edge), dropped on the page, or reopened with the **Reopen** button after a page reload, is watched. So is a file given to `start-polaris.cmd`: the small server looks at it every 0.1 s and tells the page when it changes. A file opened any other way (an old browser, a plain file chooser) is not watched, and the bar says so and why.
- The page waits until the file has stopped changing (same size and time over two looks 100 ms apart, the header length equals the file size, the JSON parses). A file that is still being written is never shown half done. Writing a temporary file and renaming it over the old one is the safest way for a tool to save, but any way works.
- The new version is built beside the old one, which stays on screen until the new one has drawn its first frame. A file that fails to load leaves the picture as it was and shows a message; the next good save is picked up.
- The chip in the bar says **Watching**, **Reloading**, **Not watched** or **Reload failed**; the button next to it pauses the watching. The Load times panel shows where the time of the last reload went.
- After a page reload the page offers one click to open the same file again (the browser may ask once to allow reading it).
- A file that is saved again while it is being read is read again, never shown half old and half new, and two quick saves in a row give one reload of the last one. A file that is gone for 5 s is called missing in the bar; if it comes back it is reloaded. When the graphics memory cannot hold the old and the new version together, the old picture is dropped first (a blank moment, with a notice) and the new one is loaded in its place.
- The small server answers only requests whose `Host` is `127.0.0.1` or `localhost` with its own port, and opens the file only for the moment each part is read, so the tool that saves the file can still rename a temporary file over it.
- Known limits: every open viewer tab keeps one of the browser's six connections to the server for its change messages, so with six or more tabs on the server at once the reads of a reload can wait; a file system with 2 s file times (FAT32) can hide a save of the same size within 2 s of the last one; Windows refuses to rename a file onto one that is open, so a save that lands in the fraction of a second while Polaris reads the previous save can be refused ("access denied" in the tool that saves): saving again works.

## Controls

The buttons at the top choose the camera mode; the keys 1 to 4 do the same.

| Mode (key) | What it does |
|---|---|
| Orbit (1) | Drag to turn round the view, wheel to move in and out. The eye stops 0.5 m above the ground under it, so you cannot orbit, zoom or pan under the ground (the pivot may be under it); the Bottom view is the one way to look up from under it. |
| Walk (2) | 1.4 m/s, eye 1.6 m above the ground. |
| Drive (3) | 14 m/s, eye 1.2 m above the ground. |
| Free (4) | Flies along the view direction with no ground. Starts at 14 m/s; the wheel changes the speed. |

- In Walk, Drive and Free, click the view to capture the mouse and move it to look. Esc gives the mouse back. While the mouse is captured the panels cannot be clicked and a click does not pick: press Esc first.
- W A S D or the arrow keys move; in Free, E goes up and Q goes down. Hold Shift for ten times the speed.
- Walk and Drive follow the ground under you and glide over steps. Walls are not solid yet: you can walk and fly through them.
- Choosing Walk or Drive from Orbit or Free puts you on the ground under the middle of the picture, looking the same way with the view levelled; if that is a wall you stand one metre in front of it, and if it is a roof you stand on the roof. When the middle of the picture is the sky you start under the point Orbit was turning round. Switching between Walk and Drive does not move you.
- Home (button or the Home key) returns to the start view. The list of cameras cuts to a camera of the file, by the name of its node.
- The Frame timer shows the view mode, the mode, the speed, the eye height above the ground, what the ground check costs, and the GPU time of every pass the view mode draws with.

### View modes

The bar after the camera buttons has one button for each way the picture can be drawn; a button appears when the viewer has that renderer. **Flat** is the plain picture and the default. **Debug** colours the surfaces by what they are, and the list beside it chooses by what: the cluster, the object, the material, the world normal of the face, the occlusion phase that drew it (blue: from last frame's visible set, orange: found this frame, grey: occlusion off), or the distance from the eye in bands of 1 m, 10 m and 100 m. While a mode is being made ready its button says "preparing" and the old mode goes on drawing; the choice is remembered by the browser for the next start.

The toggles next to the buttons (Shadows, AO, Sky & haze, Wire overlay) are greyed where the mode shown does not use them. Z steps through Flat, Solid, Lit and Material (the ones that exist), and Shift+Z switches Wire on and off.

### The axis widget and the names of the axes

The widget at the top right (not in a still) shows the three axes as the camera sees them, so it also shows which way you are heading in Walk, Drive and Free. Click an end to look along that axis from that end (the click is a view key: from Walk, Drive or Free it goes to Orbit and gives the mouse back), drag it to turn round the view. Every end can be reached with Tab and used with Enter or Space, and is read out with the view it leads to. The list under it chooses what the axes are called:

| Preset | Up | Axes |
|---|---|---|
| Blender (the default) | Z | X right, Y into the picture from the front, so -Y is forward |
| Maya | Y | +Z toward the viewer |
| Z up, X forward (left-handed) | Z | X = glTF x, Y = glTF z, Z = glTF y (a left-handed system, as in the glTF importer of a game engine, read from its source and not yet tested live); a file's front faces +Y |
| glTF | Y | +Z toward the viewer |

The preset changes only labels: the widget, the names of the views the widget reads out, the order of an object's size in the Info tab, and the differences the measure shows. The picture and the file never change. The keys do not follow the labels: the numpad always goes to Blender's views (Numpad 1 is the view Blender calls Front), whatever the preset. The choice is remembered by the browser. The list can be stepped through with the arrow keys; Enter or Esc gives the focus back to the page.

### All keys and mouse buttons

The Help button lists every key and mouse route, made from the same table the viewer uses, so the list is never out of date; one that nothing does yet says "not yet".

| Key or button | What it does |
|---|---|
| W A S D, arrows, E, Q, Shift | Move, up and down, ten times faster. |
| 1 2 3 4 (the top row) | Orbit, Walk, Drive, Free. |
| Numpad 1, 3, 7 | Blender's Front, Right and Top view, round the point the view turns about (Orbit's pivot); with Ctrl the opposite side (Back, Left, Bottom). Top and Bottom look exactly straight down and up. |
| Numpad 9 | Turn half way round the vertical, keeping the elevation, as Blender does; a view along an axis goes to its opposite. |
| Numpad 4, 6, 8, 2 | Orbit left, right, up and down by 15 degrees; held down, they repeat. |
| Numpad + and - | Zoom in and out by a notch of the wheel; held down, they repeat. |
| Numpad 0 | Cut to the first camera of the file (nothing happens when the file has none). |
| Numpad . | Frame the selected objects (nothing happens when nothing is selected). |
| Numpad 5 | Orthographic view on and off (not yet). |
| Home | Back to the start view. |
| H, Alt+H, Shift+H | Hide the selected objects (and deselect them), show all objects, hide everything except the selected objects. |
| F | Frame the selection, or everything shown when nothing is selected (hidden objects are left out). |
| Z, Shift+Z | Next view mode; Wire on and off. |
| T, N, M | The Objects panel on the left, the Info and Look panel on the right, Measure (see Measuring). The Objects panel, the Info tab and Measure work; the Look tab is a placeholder for now. |
| Left drag, middle drag | Turn round the view (Orbit). A press that moves less than 4 px is a click, one that moves 4 px or more is a drag. A middle drag in Walk, Drive or Free goes to Orbit first, but only while the mouse is not captured: with the mouse captured no press is read, so press Esc first. |
| Left click, Shift+left click | Select the object under the pointer; Shift adds it to the selection, or takes it out when it is already selected. A click on the sky clears the selection. A press that moves 4 px or more is a drag, not a click, and no click picks while the mouse is captured (Walk, Drive, Free). |
| Shift+middle drag, right drag | Pan: the picture follows the pointer (not while the mouse is captured). |
| Ctrl+middle drag | Zoom: drag down to move away, up to come closer. |
| Wheel | Move in and out; in Free the speed. |

### Selecting objects

Click an object to select it. The selection is drawn with an orange outline in every view mode: light orange round the object selected last (the active one), darker orange round the others. Where the object is behind something else the line is fainter. The outline costs nothing while nothing is selected, and the picture is then exactly the one without it.

- **Info tab** (right panel, N): the name of the object, its path and key, its materials with a swatch of the colour, its triangles, its size, its extras as a table, and, when you clicked it, the point you clicked and how far that is from the eye. The buttons: **Hide** (hide the selected objects and everything below them, and deselect them; key H), **Isolate** (hide everything except the selected objects; key Shift+H), **Frame** (put the selected objects in the middle of the view), **Copy key** (the identity key, the names from the top of the file down, which is what the page uses to remember a selection), and **Show all** (key Alt+H).
- **Objects panel** (left panel, T): every node of the file as a tree, with a search box (it shows the nodes whose name holds the text, and the ones above them). A click selects, Shift or Ctrl+click adds or takes out, a double click frames. The eye in front of a row shows or hides that node and everything below it (a half eye: some of what is below is hidden). The list is drawn only for the rows on screen, so a file of 60,000 nodes stays smooth. With the list focused, Up, Down, Home and End move along the rows, Right opens a group and Left closes it, Enter selects, Space shows or hides the row (what a click on its eye does). Each row is read out with its name, how many children it has and whether it is hidden, and its place among its siblings.
- What is selected and what is hidden is kept by node key: when the file is saved again and reloaded, the objects that are still in it stay selected and hidden. A different file starts with nothing selected and nothing hidden.
- A group that was hidden as a whole stays hidden as a whole over a reload: a child that the new version of the file added to it is hidden too (once part of the group has been shown again, only what is hidden is remembered).

### Measuring

Measure (the button, or M) measures the distance between two points on the surfaces of the file. Choosing it gives the mouse back and shows the Orbit view, and nothing is picked while the mouse is captured.

- **Click the first point, then the second.** A line joins them over the picture, with a label of the distance; the readout at the bottom of the page gives the distance in metres to the millimetre and the difference along each of the three axes, named, ordered and signed as the axis names chosen say (Blender's Y, for example, is glTF's -z). A third click starts a new measurement. A click on the sky does nothing, and while Measure is on a click does not select.
- **Clear**, **Esc** and turning Measure off end the measurement; so does showing another file, because the points belong to the file they were picked in. A new version of the same file (saved again from Blender, say) keeps it: the points are positions in the world, not in the file's triangles.
- The line and the label are drawn over the picture, not in it (a still does not have them), and follow the camera after every frame. A line that runs off the picture is cut at its edge, and the label stays on the part that shows, clear of the readout. The text of the readout (not the Clear button) is read out by a screen reader when it changes.
- **Exact far from the origin.** A point is not read from the GPU's own numbers (they are 32-bit, up to 2 mm out 20 km from the origin). The triangle that was clicked is read back, and the point is where the ray through the pixel meets that triangle's plane, worked out in 64-bit from the numbers the file holds and the object's 64-bit matrix. A box edge of 10 m 20 km from the origin measures 10.000 m to within a millimetre. A refined point is kept only when it lies in the clicked triangle (to 2 mm) or within 3 mm of the GPU's own point; a pixel a millimetre from an edge can be given to the face on the other side, whose plane the ray may meet far away. When the point could not be refined (the read-back failed, or the refined point is not near the triangle) the GPU's own point is used, which can be a few millimetres out at 20 km (more at a grazing angle), and the readout says "(approx.)".
- The point is where the ray through the middle of the clicked pixel meets the surface: to pick a corner, click as close to it as the picture allows (zoom in for a millimetre). There is no snapping to vertices yet.

### Notes about the file

When the reader had something to say about the file (a warning, or a shape that cannot be drawn yet, such as points and lines), a badge "N notes" appears in the bar after the file is opened or reloaded. It opens a list of every note, each text once with how many times it came. The badge is gone when a file has none.

## Requirements

- Windows.
- Python 3 (from python.org; tick "Add python.exe to PATH" in the installer). Nothing else is installed or downloaded, and Python's standard library is all that is used.
- A browser with WebGPU: current Chrome or Edge, with an up-to-date graphics driver.

If Python is missing, `start-polaris.cmd` says so and waits for a key.

## Tests

```
python -I tools/helper.py test
python -I tools/selfcheck.py
python -I tools/ssecheck.py
```

`test` runs every test in `tests/` in a headless, throw-away Chrome and exits 0 only when all pass. Every test has a planted break that must make it fail. `selfcheck` proves that each guard of the test harness matters by switching it off and showing that a false pass appears; it exits 0 when every guard is proven. `ssecheck` checks the routes with which `start-polaris.cmd` tells the page that its file changed, the same way (each rule must fail with a defect planted in the server).

## Licence

Apache License 2.0. See `LICENSE` and `NOTICE`.
