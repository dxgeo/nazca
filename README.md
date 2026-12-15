# Nazca

Nazca renders geospatial data. It is a Rust library that draws interactive
maps and writes static layouts from one pipeline, natively and in
WebAssembly. Geometry is prepared once into tiles, then either redrawn every
frame by the GPU backend or written once at print resolution by the SVG
backend.

Current version: 0.4.2.


## PHILOSOPHY

-   **Maps and layouts are equally important.** Neither is a by-product of
    the other. Both run the same preparation, so a layout shows what the
    screen shows.
-   **Lightweight, fast, memory-efficient.** These decide between two designs
    that otherwise tie. Geometry is streamed into a `Sink` and never
    collected into a feature model, and the tile cache holds prepared
    meshes under one byte budget.
-   **The default build is standard-library only.** WKB reading,
    preparation, the tile cache, the camera and the SVG backend need no
    other crate. The GPU backend adds `glow`, and symbols from SVG add
    `resvg` and `usvg`. The `mvt` and `mlt` decoders are hand-written and add nothing.
    Any dependency is pure Rust and builds for `wasm32-unknown-unknown`
    unmodified.
-   **Compose rather than embed.** Nazca does not read files, fetch tiles,
    open windows or reproject. It names the tiles a camera needs, and the
    embedder fetches them and hands the bytes in. Coordinates arrive in the
    map's CRS, already projected by the caller. Reprojection is planned for
    [Geoscribe](https://github.com/dxgeo/geoscribe), but is not implemented
    as of its 0.5.1.
-   **No sibling dependencies.** Nazca depends on neither
    [Geosetta](https://github.com/dxgeo/geosetta) nor Geoscribe, and neither
    depends on it as of Geosetta 0.27.0 and Geoscribe 0.5.1. A caller that
    links several of them wires them together.


## SETUP

Nazca needs Rust 1.88 or later (edition 2024).

To use it as a library:

```sh
cargo add nazca
cargo add nazca --features gl,symbols,mvt,mlt
```

The tests run with `cargo test --all-features`. The MLT conformance tests
are `#[ignore]`d and need the specification's fixtures, which Nazca does not
redistribute:

```sh
tests/fixtures/fetch_mlt_fixtures.sh
cargo test --features mvt,mlt -- --ignored
```


## USAGE

### A layout

A view is prepared at the camera's resolution and written as SVG:

```rust
use nazca::svg::SvgWriter;
use nazca::{Camera, MeshBuilder, Palette, Style, wkb};

let mut camera = Camera::new([0.0, 0.0], 1.0, [1200, 900]);   // 8 x 6 in at 150 dpi
camera.fit_bounds(bounds, 40.0);

let mut mesh = MeshBuilder::for_view(&camera);
mesh.set_class(1);
for geom in &wkb_polygons {
    wkb::read(geom, &mut mesh)?;
}

let mut style = Style::default();   // draws nothing until given colours
style.fill = [0.8, 0.85, 0.76, 1.0];
style.line = [0.36, 0.43, 0.33, 1.0];
style.line_width = 1.0;
let mut palette = Palette::new();
palette.set(1, style);

let mut svg = SvgWriter::new(camera.size_px, None);
svg.begin_layer();
svg.draw(&mesh.finish(), &camera, &palette);
std::fs::write("map.svg", svg.finish())?;
```

`examples/layout.rs` does the same on a page with two layers: an MLT
basemap tile under Massachusetts counties.

    cargo run --features mlt,symbols --example layout -- out.svg --bearing 20

### An interactive map

Each frame, a `TileSelector` names the tiles the `Camera` needs, and a
`TileCache` splits them into the tiles to draw and the ones to fetch, standing
in for a missing tile with its cached ancestors or children. The embedder
fetches each tile, prepares it with `MeshBuilder::for_tile`, and puts the
mesh in the cache. The `gl` backend draws the plan over the embedder's GL
context and picks the feature under the cursor. To draw chosen features
differently, `Renderer::state` uploads a byte of flags per feature, and
`Renderer::draw_state` draws only those holding a bit of a mask.
`Picker::draw_state` and `SvgWriter::draw_state` follow the same flags, so a
layer drawn only through a state, as a filter, picks and exports only what
is on screen.

The embedder owns the GL context and wraps it in a `gl::Context`, which
every call takes:

```rust
use nazca::gl::{Context, Renderer};
use nazca::{TileKey, TileSelector};

// Natively through the context's loader (glutin's here); in a browser,
// Context::from_webgl2(webgl2_context).
let gl = unsafe { Context::from_loader(|name| display.get_proc_address(name)) };
let mut renderer = Renderer::new(&gl)?;
let gpu_palette = renderer.palette(&gl, &palette)?;

// Each frame:
renderer.begin_frame(&gl, &camera, background);
cache.begin_frame();
needed.clear();
grid.select(&camera, &mut needed);
cache.plan(SOURCE, &grid, &needed, &mut plan);
// ... fetch plan.fetch, prepare each with MeshBuilder::for_tile, upload
// it with renderer.upload and cache.insert it ...
renderer.begin_layer(&gl);
for &tile in &plan.draw {
    let mesh = cache.get(TileKey { source: SOURCE, tile }).unwrap();
    renderer.draw(&gl, mesh, &camera, &gpu_palette);
}
```

`Renderer::new` compiles the shaders and waits for them. In a browser, where
a first visit can find the driver's shader cache empty, the embedder can
start them with `Renderer::compile` instead, which asks nothing of the
driver, and finish once they are done. With `KHR_parallel_shader_compile`,
which browsers offer, the driver compiles them off the main thread
meanwhile; elsewhere `ready` is at once true:

```rust
let mut compiling = Some(Renderer::compile(&gl)?);
let mut renderer = None;

// Each frame until there is a renderer, showing the map as loading:
if compiling.as_ref().is_some_and(|c| c.ready(&gl)) {
    renderer = compiling.take().map(|c| c.finish(&gl)).transpose()?;
    // ... upload the tiles prepared meanwhile, and draw from now on ...
}
```

A raster tile decoded by the browser, as `createImageBitmap(blob,
{ premultiplyAlpha: "none", colorSpaceConversion: "none" })` decodes it, is
uploaded from the `ImageBitmap` by `Renderer::upload_raster_bitmap`: the
browser copies it to the texture, and its pixels never pass through wasm.

The native spike draws the Massachusetts counties in a window, and a click
picks one and selects it. F shows every other county through a state, M
and P cycle markers and patterns (`--markers vector` and `--patterns
vector` open with vector symbols), and `--svg out.svg` writes the view as
an SVG:

    cargo run --features gl,symbols --example spike
    cargo run --features gl,symbols --example spike -- --screenshot out.png
    cargo run --features gl,symbols --example spike -- --filter --svg out.svg

`spike-web/` is the same in a browser, starting with `Renderer::compile`
polled once a frame:

    cd spike-web && wasm-pack build --target web --release
    python3 -m http.server   # then open http://localhost:8000/

A browser binding belongs in its own crate, as in `spike-web/`, rather than
in Nazca.

### Symbols

A style class can draw with images: a **marker** in place of a point's dot,
a **dash** pattern on its lines and outlines, and a **pattern** repeated over
its fill in place of the flat colour. A `Symbol` is an RGBA image, or shapes
(vector symbols, below), and a `Symbols` packs the images into one atlas,
each symbol named by a `SymbolId`. An image is one of two kinds. A colour
symbol is drawn as it is, its alpha multiplied by the class's fill alpha. A
mask uses only its alpha, tinted by the class's fill colour, so one pin or
one hatch serves every colour a palette gives it.

```rust
use nazca::symbol::Kind;
use nazca::{Dash, Detail, Marker, Palette, Pattern, Style, Symbol, Symbols};

let mut symbols = Symbols::new();
// A pin 24 pixels tall, rasterized at twice that for a pixel ratio of 2
// (feature `symbols`), its tip on the point.
let mut pin = Symbol::from_svg(PIN_SVG, 24.0, 2.0, Kind::Mask)?;
pin.anchor = [0.5, 1.0];
let pin = symbols.add(pin)?;
let hatch = symbols.add(hatch)?;   // a Symbol::new of the embedder's pixels

let mut style = Style::default();
style.fill = [0.13, 0.4, 0.85, 1.0];
style.line = [0.2, 0.2, 0.2, 1.0];
style.line_width = 1.5;
style.point_size = 24.0;   // a marker's longest side
style.marker = Some(Marker::new(pin));
style.dash = Dash::new(&[6.0, 4.0], 0.0);
style.pattern = Some(Pattern::new(hatch, 16.0));
let mut palette = Palette::new();
palette.set(1, style);
palette.check_reach(&symbols, Detail::default().guard_px)?;

renderer.set_symbols(&gl, &symbols)?;   // the GPU's atlas
svg.symbols(&symbols);                  // or a layout's
```

-   **Sizes.** A symbol has no size of its own; the style gives it one, in
    pixels. Rasterize it at the device's pixel ratio or more and say so in
    its `scale`. Drawn larger than its pixels divided by its scale it
    blurs, and `Palette::blurred` names the classes that do; drawn smaller
    than a quarter of that it can shimmer. Either way, add it again at
    another size.
-   **The guard band.** A tile draws a marker cut at its edge, and the
    neighbour draws the rest from its own copy of the point, so a marker
    must reach no further than half the tiles' guard band.
    `Palette::check_reach` says whether every marker does, and what guard
    band one needs.
-   **Dashes** are up to eight on and off lengths in pixels, with round
    ends as lines have, so each dash is drawn a line width longer than its
    on length and each gap that much shorter. An on length of 0 is a dot.
    A line handed in as pieces starts each piece where the ones before end,
    with `MeshBuilder::set_line_start` of their `MeshBuilder::line_length`s
    summed, so the pattern runs on across the seams. Nazca clips to tiles
    itself and carries the pattern across their edges; geometry clipped
    before it reaches nazca restarts its pattern at the clip, a polygon's
    outline included, so hand it whole geometry where dashes must run on.
-   **Through a zoom.** A pattern keeps its size in pixels, so a zoom
    slides it over the map, by the change in scale times its pixels from
    the map's origin: deep in, a smooth zoom makes it strobe. Dashes do the
    same along a long line. `Renderer::set_hold` holds both at the scale a
    zoom gesture starts at, so they grow and shrink with the map until it
    ends; its weight then fades them back to their sizes in pixels. The
    first held frame draws as the unheld one, and with no hold nothing
    changes. The SVG writer takes no hold, as a layout is a still frame.
-   **From SVG.** With the `symbols` feature, `Symbol::from_svg` rasterizes
    any static SVG with `resvg`, but its text, which needs fonts. It adds
    about 1 MB to a WebAssembly build, under 400 KB gzipped. A browser
    embedder can instead draw its icons to a canvas and hand in the pixels
    with `Symbol::new`, at no cost, though a layout then writes them as
    images.
-   **In a layout**, each symbol used is written once: as its markup if
    `Symbol::from_svg` made it, cleaned of scripts, styles and external
    references and its ids made unique, as its shapes if it is a vector
    symbol (below), or else as a PNG. Markers are
    `<use>`s of it, patterns `<pattern>`s, and dashes `stroke-dasharray`.

A **vector symbol** is shapes rather than pixels, so it is sharp at every
size and can be built from data. It is a box, as an SVG `viewBox`, and up to
64 parts drawn in order, each path data or geometry fed through a `Sink`.
A part's fill and stroke are each none, a colour of its own, or a slot: the
class's fill or line colour, so one pin takes every class's colour while its
glyph stays white. It is held in the same `Symbols` under the same ids, so a
`Marker` or a `Pattern` names either.

```rust
use nazca::symbol::{Geometry, Paint, Part, Vector};
use nazca::{Sink, Symbol};

// A pin: its body in the class's fill, outlined in its line colour, and a
// white dot fed as geometry, as an embedder's own data would be.
let mut body = Part::path("M16 46.5 3.2 22.9A14.5 14.5 0 1 1 28.8 22.9Z")?;
body.stroke = Paint::Line;
body.stroke_width = 1.5;
let mut dot = Geometry::new();
dot.point([16.0, 16.0]);
let mut dot = Part::geometry(dot)?;
dot.stroke = Paint::Colour([1.0; 4]);
dot.stroke_width = 11.0;
let mut pin = Symbol::from_vector(Vector::new([0.0, 0.0, 32.0, 48.0], vec![body, dot])?);
pin.anchor = [0.5, 46.5 / 48.0];
let pin = symbols.add(pin)?;
// Or an icon's SVG (feature `symbols`), its currentColor the fill slot.
let star = symbols.add(Symbol::vector_from_svg(STAR_SVG)?)?;
```

-   **Drawn once into pixels.** The GPU backend draws each vector symbol a
    class uses into an atlas of its own, at the class's size and in its
    colours, the first time a palette asks for it: a marker at its
    `point_size`, a pattern at its `repeat`, rounded to whole pixels. It
    then draws as cheaply as a pixel marker. A palette that asks again for
    a size that rounds to a box already drawn, in the same colours, draws
    nothing, nor does fading a class, since the fill's alpha fades the
    whole symbol as it does a colour symbol's. A new box or colour costs
    tens of microseconds an icon natively, a few times that in a browser,
    so a `point_size` on a zoom curve draws a new image only as it passes
    a whole pixel. A marker up to 64 pixels is drawn at its own box: upright,
    it lands on whole pixels, so it shows exact coverage and moves a pixel
    at a time. A larger one is drawn at the next of 16 sizes an octave
    above it and scaled down to its size, by at most 4.4%, so it is no
    longer pixel-exact, and a zoom draws a new image a step rather than a
    pixel. A class whose image can't be drawn (too large for the atlas, or
    no room left in it) draws nothing, and `GpuPalette::undrawn` names it
    and why.
-   **Strokes** have round ends and joins, and a point, or a subpath of no
    length, is a dot the stroke's width across. Path data fills by its
    `fill_rule`, crossing subpaths included; geometry's polygons say
    which rings are holes.
-   **From SVG.** `Symbol::vector_from_svg` reads any SVG made only of paths
    with solid fills and round strokes, through the same `usvg` as
    `Symbol::from_svg`, transforms and styles applied. What else it holds
    is refused by name: gradients, clip paths, masks, filters, a group's
    opacity, images, text, strokes dashed or not round. `Symbol::from_svg`
    draws those as pixels.
-   **In a layout** a vector symbol is written as its shapes, once for each
    class's colours: path data as it was handed in, geometry with every
    vertex. So it is exact at any print size, as long as geometry's curves
    were fed finely enough; `Vector::facets` says where they would show
    facets at a given size, for the author to judge: a part, a vertex and
    about how many pixels off. `svg::vector_svg` writes that element for
    an embedder writing SVG of its own, to place with a `<use>` or in a
    `<pattern>` as the layout does.
-   **Limits.** At most 64 parts a symbol and 16,384 vertices a part, its
    curves flattened at the size drawn, each an error naming the part, so a
    symbol built from data can't grow without bound. `Symbol::rasterize`
    draws one into a colour symbol, for a legend or a canvas of the
    embedder's own.

### Vector tiles

The `mvt` and `mlt` features decode basemap tiles straight into a `Sink`:

```rust
for layer in nazca::mlt::layers(&tile_bytes) {
    let features = layer?.decode()?;
    for i in 0..features.len() {
        features.read(i, tile_bounds, &mut mesh)?;
    }
}
```


## SUPPORTED

| Input | Feature | Notes |
|---|---|---|
| WKB | default | Streamed into a `Sink`; any `Sink` adapter takes other sources |
| MVT | `mvt` | Mapbox Vector Tile, geometry and ids |
| MLT | `mlt` | MapLibre Tile v1, geometry and ids; passes all 366 conformance fixtures |
| Rasters | default | R8 categorical, R32F continuous with NaN or nodata, RGBA; with `gl` in a browser, an `ImageBitmap` |
| Symbols | default | RGBA images, as markers, dashes' patterns and pattern fills |
| SVG symbols | `symbols` | Any static SVG but its text, rasterized by `resvg` |

| Backend | Feature | Draws |
|---|---|---|
| GPU | `gl` | WebGL2 in a browser, OpenGL 3.3 core natively, through `glow` |
| SVG | default | Layouts, one path per style class per layer |

**Preparation.** Each tile's geometry is snapped to a grid finer than its
pixels, decimated, clipped to the tile plus a guard band, and triangulated
with a port of earcut. Neighbouring tiles snap to the same grid, so shared
borders agree point for point. Point features keep their exact position.

**GPU backend.** It has eight shader programs: fills, lines and points, each
on screen and for picking, and a raster and a stencil one. They compile
together, and in a browser off the main thread, so a first visit with no
shaders cached doesn't stop the page. Fills are coloured through a
palette held as a lookup texture, so restyling uploads one small texture. Lines are expanded in the
vertex shader, antialiased, with round caps and joins at every zoom. Rasters
are coloured by a colormap texture, unwarped or stretched over a
caller-projected control grid. Each pixel belongs to one tile, so tiles that
overlap never blend twice. Picking draws feature ids into a one-pixel integer
target; a fill picks wherever it covers, even where its class draws no
fill. Feature state redraws only the features a small texture of flags
marks, with the same programs as any draw, so a selection or a hover
rewrites that texture and no geometry; a pick can follow the same flags, so
a filtered layer picks only what it shows.
Markers, dash patterns and pattern fills come from one mipmapped atlas and
the palette texture, so restyling them uploads no image and no geometry. A
marker picks where its image is at least half opaque; dashes run on across
tile edges without crawling as the map pans; a pattern is anchored to the
map, seamless across tiles at every zoom. A zoom hold draws both as at the
scale a gesture started at, blended in by a weight in the same draw.

**SVG backend.** Fills come from the polygon rings rather than the triangles,
and lines are exactly the segments the GPU strokes. A layer's fills and lines
are gathered into one path per class, so a polygon split along tile edges
shows no seams in an antialiasing viewer. A border two polygons share is
drawn once, on screen and in SVG, in the look of the last feature fed that
outlines it, so every tile must be fed its features in one order, the same
for each (by feature id, say). Feature state works as on the GPU, from the
same bytes of flags.

**Camera.** Pan, zoom and rotate about a point, fit to bounds, and convert
between screen and map. Matrices are composed in `f64`, so a tile's offset
cancels before the cast to `f32`.

**Styles.** Zoom-dependent values interpolate the way MapLibre's zoom curves
do (`style::interpolate`), on MapLibre's zoom (`TileGrid::fractional_level`).


## LIMITATIONS

-   **No text.** Labels, and their placement and collision, are not drawn yet,
    and an SVG symbol's text is dropped.
-   **Pixel symbols are images.** One drawn much larger or smaller than its
    pixels blurs or shimmers, and is added again at another size, or made a
    vector symbol, which stays sharp.
-   **No raster output.** The SVG backend does not write rasters, and there is
    no CPU rasterizer for PNG layouts.
-   **Flat maps only.** A globe is planned; v1 is designed so it is not
    foreclosed, but there is no globe camera or selector.
-   **No reprojection.** Coordinates must arrive in the map's CRS.
-   **No feature attributes.** Nazca holds geometry and a feature id. A pick
    returns the id, and the embedder looks up the rest.
-   **MVT and MLT properties are skipped.** Only geometry and ids are decoded.
-   **SVG fills by class.** Two features of one class that overlap fill as
    their union, where the GPU blends a translucent fill twice, and a layer's
    fills stack by class rather than in feature order.
-   **The API will change.** Nazca is pre-1.0.

Design notes are in [plans/rendering.org](plans/rendering.org), the scope in
[project.org](project.org), and the open items in
[plans/todo.org](plans/todo.org).


## IMPLEMENTATION

-   **`sink.rs`:** the `Sink` trait every geometry source drives.
-   **`wkb.rs`:** the streaming WKB reader.
-   **`grid.rs`:** tile grids (Web Mercator and custom quadtrees), tile ids
    and bounds.
-   **`prepare.rs`:** snapping, decimation, clipping and tessellation into a
    `Mesh`.
-   **`earcut.rs`:** a port of mapbox/earcut.
-   **`camera.rs`, `select.rs`:** the camera and the `TileSelector` trait.
-   **`cache.rs`:** the tile cache and each frame's draw and fetch plan.
-   **`style.rs`:** palettes with their markers, dashes and patterns,
    colormaps and zoom curves.
-   **`symbol.rs`:** symbols and their atlas, and `Symbol::from_svg`
    (feature `symbols`); `symbol/vector.rs`, vector symbols' shapes and
    path data; `symbol/coverage.rs`, their rasterizer, which the GPU
    backend draws vector markers and patterns with; `symbol/vector_svg.rs`,
    `Symbol::vector_from_svg` (feature `symbols`).
-   **`raster.rs`:** raster bands and the meshes they are drawn over.
-   **`gl.rs`:** the GPU backend (feature `gl`), the only module allowed
    `unsafe`.
-   **`svg.rs`:** the SVG backend.
-   **`mvt.rs`, `mlt.rs`:** the vector tile decoders (features `mvt`, `mlt`).


## PRIOR ART

-   [MapLibre GL JS and Native](https://maplibre.org/) draw vector and raster
    tiles on the GPU from a style document. Nazca's zoom curves and Web
    Mercator zoom follow MapLibre's.
-   [Mapnik](https://mapnik.org/) renders maps on the CPU for tile servers
    and print.

The difference is scope. MapLibre owns the fetching, the style document and
the DOM, and Mapnik is a C++ library with many dependencies. Nazca draws
both interactive maps and layouts from one pipeline, leaves I/O and events to
its embedder, and builds for WebAssembly with nothing but pure-Rust crates.


## LICENSE

Released under the [MIT License](LICENSE). `src/earcut.rs` is a port of
[mapbox/earcut](https://github.com/mapbox/earcut), under its ISC licence, and the
FastPFOR decoder in `src/mlt.rs` follows
[maplibre-tile-spec](https://github.com/maplibre/maplibre-tile-spec)'s reference
decoder, under its MIT licence; see [NOTICE](NOTICE).
