//! The GPU backend, over `glow`: WebGL2 in a browser, OpenGL 3.3 core
//! natively. Enabled by the `gl` feature (`../plans/rendering.org` §
//! BACKENDS).
//!
//! The embedder makes the GL context and wraps it in a [`Context`]
//! (`Context::from_webgl2` in a browser, `Context::from_loader`
//! natively), which every call here takes. `glow` is not part of the API.
//! An embedder with GL calls of its own keeps its own binding over the same
//! context; no handle passes between the two. Draws set the bindings they
//! use (program, arrays, textures, the uniform buffer at binding 0, stencil
//! function), but the frame's state is set once, by
//! [`Renderer::begin_frame`]: calls of the embedder's own
//! between it and the frame's last draw restore what they change of the
//! viewport, blending, the stencil, depth and scissor tests, face culling
//! and the bound framebuffer.
//!
//! - *Shaders*: eight programs, fill, line and marker each on screen and
//!   for picking, a raster and a stencil one; a draw program's two share
//!   their vertex shader. [`Renderer::new`] compiles them and waits.
//!   [`Renderer::compile`] starts them, asking nothing of the driver, so
//!   nothing waits, and the embedder polls [`Compiling::ready`] once a frame
//!   before [`Compiling::finish`]; with `KHR_parallel_shader_compile`, as
//!   browsers offer it, the driver compiles them off the calling thread.
//! - *Fills* are the mesh's triangles, coloured by a [`Palette`] held as a
//!   lookup texture, so restyling uploads one small texture. A class with a
//!   [`crate::Pattern`] samples its symbol instead, repeated from the map's
//!   origin. The repeat is found from the fragment's pixel on screen, not
//!   the tile's coordinates, so tiles meet without a seam and a stand-in
//!   ancestor, whose coordinates are coarse at a deep zoom, draws it as
//!   finely; where the screen's centre lies in a class's repeat is reduced
//!   in `f64` for each draw, from the camera. The mipmap is picked from the
//!   unwrapped coordinate, and a sample is kept to the middle of the
//!   symbol's edge texels, so neither the wrap nor the atlas's padding
//!   leaves a line at a repeat's edge. Picking ignores the pattern: a fill
//!   picks wherever it covers.
//! - *Lines* are uploaded as centerline segments and expanded in the vertex
//!   shader: each segment is one instanced quad around it, and the fragment
//!   shader keeps what lies within half the width of the segment, with a
//!   one-pixel antialiased edge. That draws round caps and round joins with
//!   no neighbour information, and widths stay right at every zoom. A class
//!   with a [`crate::Dash`] keeps only what lies within half the width of an
//!   on length of its pattern, measured in pixels from the segment's
//!   distance along its line, so dash ends are round too and an on length of
//!   0 is a dot. A run of segments chained end to start shares a base
//!   distance and each carries its offset from it, so a run far along its
//!   line keeps one phase: `f32` loses the base's pixels, up to about one
//!   1,000 km along at the deepest level, but alike for every segment, a
//!   jump at the run's ends rather than a jitter at each vertex. A segment
//!   whose partner draws the same stretch of a shared border
//!   ([`Mesh::partners`]) collapses wherever the partner is drawn: its class
//!   has a line, and in a state draw it holds the state.
//! - *A zoom hold* ([`Renderer::set_hold`]) draws patterns and dashes as at
//!   another scale, so they zoom with the map instead of sliding over it.
//!   A pattern's place in its repeat and a dash's in its pattern are found
//!   in that scale's pixels, a screen pixel scaled by the ratio of the
//!   camera's scale to the held one; a held pattern's place is reduced in
//!   `f64` as an unheld one's is, from the camera at the held scale. Each
//!   class's two places, unheld and held, go to the fill program in a
//!   uniform buffer, which leaves the default uniforms the room they had.
//!   Between none and a full hold, the fragment shader blends the unheld
//!   and the held drawing by the hold's weight, in the one draw, so a
//!   translucent fill or line blends once.
//! - *Points* are an instanced quad each, drawn by one program: a round dot
//!   in the fill colour, or, where the class has a [`crate::Marker`], its
//!   symbol sized by the point size, placed by its anchor and turned against
//!   the screen or the map. A layer mixing the two is one draw. A marker
//!   picks where its image is at least half opaque, so a click on a pin's
//!   transparent corner picks what lies under it.
//! - *Vector markers and patterns* are drawn into pixels first, by the atlas
//!   route (`../plans/custom-symbols.org` § OPEN QUESTIONS 7): each *look*,
//!   a vector symbol at a class's point size, or its pattern's repeat, in
//!   its colours, drawn once by [`Symbol::rasterize`] into an atlas the
//!   renderer holds for every palette, and drawn from it as a colour marker
//!   or pattern is. A palette names its classes' looks by an id that a
//!   repack doesn't change, so neither a repack nor [`Renderer::set_symbols`]
//!   touches a palette, and a palette drawing a look already drawn draws
//!   nothing again: fading a class, which leaves its look as it was, costs
//!   no drawing. A look is keyed by the whole-pixel box it is drawn into,
//!   not the size asked, so sizes that round to one box, as a zoom curve's
//!   do from frame to frame, draw one look. A marker up to 64 pixels is
//!   drawn at its own box; a larger one at the next of 16 sizes an octave
//!   above it, scaled down to its size by at most 4.4%, so a zoom draws a
//!   look a step and the drawn atlas holds a few dozen large looks. A
//!   pattern's look is its repeat, a texel a pixel, so it needs no mipmaps.
//!   Upright, a look of its own box lands on whole pixels, a marker's corner
//!   and a pattern's texels, so it shows its exact coverage and moves a
//!   pixel at a time. Looks added where the atlas was blank upload alone,
//!   with the table; a repack uploads the atlas whole. A class whose look
//!   can't be drawn, too large or with no room left, draws nothing and is
//!   named by [`GpuPalette::undrawn`].
//! - *Symbols* are one atlas texture and a table of where each id lies in
//!   it, held by the renderer and set by [`Renderer::set_symbols`]. A
//!   palette names a symbol by id, so a repack touches no palette. The atlas
//!   is mipmapped to level 2, which its 4 pixels of padding keep from
//!   averaging two symbols together ([`crate::symbol`]).
//! - *Rasters* are drawn over their [`RasterMesh`], the band coloured in the
//!   shader through a [`Colormap`] texture. In a browser an RGBA raster can
//!   come from an `ImageBitmap` (`Renderer::upload_raster_bitmap`), which
//!   the browser copies to the texture itself.
//! - *Picking* draws feature ids instead of colours into a one-pixel integer
//!   framebuffer and reads it back ([`Picker`]).
//! - *Feature state* draws a mesh again showing only the features whose
//!   flags a small texture marks ([`Renderer::draw_state`]), so choosing a
//!   feature rewrites one texture and touches no geometry. The test is in
//!   every draw program's vertex shader, switched by a uniform, so a draw
//!   with no state passes every feature. A pick can follow
//!   the same state ([`Picker::draw_state`]), so a layer drawn only through
//!   a state picks only what it shows.
//!
//! *Each pixel belongs to one tile.* Tiles overlap -- each keeps a guard
//! band past its edge, and an ancestor standing in for a missing tile
//! covers its loaded siblings too -- and anything translucent drawn twice
//! would blend twice. So each tile first *claims* the pixels of its own area
//! not yet claimed (stencil 0 -> 2), draws only there (stencil == 2), and
//! then *settles* them (-> 1). Drawn finest first, as
//! [`crate::cache::Plan::draw`] lists them, a loaded tile keeps its area and
//! a stand-in fills only the rest. A tile's claimed area is its square grown
//! by one pixel, so the rounding of two neighbours' matrices cannot open a
//! seam between them; the guard band holds the same geometry there.
//!
//! This is the one module allowed `unsafe`: every `glow` call is an
//! `unsafe fn`, because GL itself checks nothing. The crate denies `unsafe`
//! everywhere else.
#![allow(unsafe_code)]

use crate::camera::Camera;
use crate::grid::TileFrame;
use crate::prepare::Mesh;
use crate::raster::{Band, Raster, RasterMesh};
use crate::style::{Align, CLASSES, Colormap, DASH_LENGTHS, Palette, Pattern, Style, pattern_phase};
use crate::symbol::{Kind, PADDING, Symbol, SymbolId, Symbols};
use glow::HasContext;
use std::borrow::Cow;
use std::cell::{Cell, RefCell};
use std::collections::{BTreeMap, HashMap};
use std::sync::{Arc, Weak};
#[cfg(any(not(target_family = "wasm"), target_os = "emscripten"))]
use std::ffi::{CStr, c_void};

const IDENTITY: [f32; 16] = [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0];

/// Bytes a vertex: X, Y and the style class as `f32`, the feature id as `u32`.
const VERTEX_BYTES: usize = 16;
/// Bytes a segment instance: both ends' X and Y, the class, the feature id,
/// the distance along its line at its start as its run's base and its
/// offset from it, and its partner's class (-1 for none) and feature id.
const SEGMENT_BYTES: usize = 40;
/// Features a row of a state texture; `STATE_VS` wraps on the same number.
/// OpenGL 3.3 guarantees textures this wide.
const STATE_ROW: usize = 1024;
/// Rows of a palette texture (`palette_texels`).
const PALETTE_ROWS: i32 = 8;
/// Symbol ids a row of the symbol table; each takes two texels.
const SYMBOL_ROW: usize = 256;
/// The uniform buffer binding `FILL_FS`'s `Phases` block reads from.
const PHASES_BINDING: u32 = 0;

// Prepended to the fill, line and marker vertex shaders. A draw through a
// state sets `u_state_test`; any other clears it, and every feature passes,
// so one program serves both. Ids wrap as `uint`s, so a span may run past
// the top of the range; any id outside it holds no state.
const STATE_VS: &str = r#"
uniform bool u_state_test;
uniform highp usampler2D u_state;
uniform uint u_state_first;
uniform uint u_state_count;
uniform uint u_state_mask;
bool has_state(uint id) {
    if (!u_state_test) return true;
    uint i = id - u_state_first;
    if (i >= u_state_count) return false;
    return (texelFetch(u_state, ivec2(i & 1023u, i >> 10u), 0).r & u_state_mask) != 0u;
}
"#;

const FILL_VS: &str = r#"
layout(location = 0) in vec2 a_pos;
layout(location = 1) in float a_class;
layout(location = 2) in uint a_id;
uniform mat4 u_matrix;
uniform mat4 u_post;
flat out int v_class;
flat out uint v_id;
void main() {
    if (!has_state(a_id)) {
        gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
        return;
    }
    gl_Position = u_post * (u_matrix * vec4(a_pos, 0.0, 1.0));
    v_class = int(a_class + 0.5);
    v_id = a_id;
}
"#;

const FILL_FS: &str = r#"
flat in int v_class;
flat in uint v_id;
#ifdef PICK
uniform uint u_layer;
out uvec4 o_pick;
void main() {
    o_pick = uvec4(u_layer, v_id, 1u, 0u);
}
#else
uniform highp sampler2D u_palette;
uniform highp sampler2D u_table;
uniform highp sampler2D u_atlas;
uniform highp sampler2D u_looks;
uniform highp sampler2D u_drawn;
uniform vec2 u_viewport;
uniform vec2 u_turn;
// Each class's place in its repeat, unheld then held.
layout(std140) uniform Phases {
    vec4 u_phases[256];
};
// The hold: held pixels a screen pixel, and its weight, 0 for none.
uniform vec2 u_hold;
out vec4 o_color;
// The pattern's colour at `q`, a place in the repeat in pixels `scale`
// screen pixels wide: 1 unheld, the hold's ratio held.
vec4 sample_repeat(vec2 q, float scale, vec4 rect, bool drawn, vec2 cell, float repeat) {
    // Upright, a look's texels land on whole pixels, as a marker's do: the
    // pattern shows its exact coverage and moves a pixel at a time. Held
    // at another scale, a texel is no pixel, and is filtered.
    if (drawn && abs(u_turn.y) < 1e-4 && u_turn.x > 0.0 && scale == 1.0) q = floor(q) + 0.5;
    // In repeats, Y down as the image's rows run.
    vec2 w = vec2(q.x, -q.y) / cell;
    if (drawn) {
        // Not mipmapped, and kept to the middle of the look's edge texels.
        vec2 uv = clamp(rect.xy + fract(w) * rect.zw, rect.xy + 0.5, rect.xy + rect.zw - 0.5);
        return textureLod(u_drawn, uv / vec2(textureSize(u_drawn, 0)), 0.0);
    }
    // The gradient is the unwrapped coordinate's, worked out rather than
    // taken by dFdx, which the branches above leave undefined; the wrapped
    // one jumps at each repeat's edge and would pick the smallest mipmap
    // along it.
    vec2 size = vec2(textureSize(u_atlas, 0));
    vec2 dx = vec2(u_turn.x, u_turn.y) * scale / cell * rect.zw / size;
    vec2 dy = vec2(u_turn.y, -u_turn.x) * scale / cell * rect.zw / size;
    // Clamped to the middle of the edge texels of the coarser of the two
    // levels the gradient blends, so a repeat's edge takes nothing from the
    // padding around it.
    float lod = clamp(log2(max(rect.z, rect.w) * scale / repeat), 0.0, 2.0);
    vec2 inset = min(vec2(0.5 * exp2(ceil(lod))), 0.5 * rect.zw);
    vec2 uv = clamp(rect.xy + fract(w) * rect.zw, rect.xy + inset, rect.xy + rect.zw - inset);
    return textureGrad(u_atlas, uv / size, dx, dy);
}
void main() {
    vec4 fill = texelFetch(u_palette, ivec2(v_class, 0), 0);
    vec4 pattern = texelFetch(u_palette, ivec2(v_class, 6), 0);
    int id = int(pattern.x + 0.5) - 1;
    if (id < 0) {
        o_color = fill;
        return;
    }
    // The symbol's rectangle in the atlas and its kind, as for a marker; a
    // vector symbol's, its look's at the repeat in the drawn atlas.
    vec4 rect = vec4(0.0);
    float kind = 0.0;
    if (id / 256 < textureSize(u_table, 0).y) {
        ivec2 at = ivec2(2 * (id % 256), id / 256);
        rect = texelFetch(u_table, at, 0);
        kind = texelFetch(u_table, at + ivec2(1, 0), 0).z;
    }
    bool drawn = kind > 1.5;
    if (drawn) {
        int look = int(texelFetch(u_palette, ivec2(v_class, 7), 0).y + 0.5) - 1;
        bool held = look >= 0 && look / 256 < textureSize(u_looks, 0).y;
        rect = held ? texelFetch(u_looks, ivec2(look % 256, look / 256), 0) : vec4(0.0);
    }
    if (rect.z <= 0.0 || !(pattern.y > 0.0)) discard;
    // A look is drawn at the repeat, so is one, a texel a pixel.
    vec2 cell = drawn ? rect.zw : rect.zw * (pattern.y / max(rect.z, rect.w));
    vec4 phases = u_phases[v_class];
    // The fragment's pixels from the viewport's centre, Y up, turned onto
    // the map's axes, from the centre's place in its repeat: the pattern
    // depends on no tile's coordinates, so tiles meet without a seam.
    vec2 v = gl_FragCoord.xy - 0.5 * u_viewport;
    vec4 t = vec4(0.0);
    if (u_hold.y < 1.0) t = sample_repeat(phases.xy + vec2(u_turn.x * v.x + u_turn.y * v.y, u_turn.x * v.y - u_turn.y * v.x), 1.0, rect, drawn, cell, pattern.y);
    if (u_hold.y > 0.0) {
        // Held, the same repeat in the held scale's pixels, worked out as
        // the unheld place is, so a hold at the camera's own scale draws
        // exactly as none.
        vec2 h = v * u_hold.x;
        vec4 held = sample_repeat(phases.zw + vec2(u_turn.x * h.x + u_turn.y * h.y, u_turn.x * h.y - u_turn.y * h.x), u_hold.x, rect, drawn, cell, pattern.y);
        t = u_hold.y < 1.0 ? mix(t, held, u_hold.y) : held;
    }
    // A mask takes the fill's colour; a colour symbol and a look their own.
    vec3 rgb = abs(kind - 1.0) < 0.5 ? fill.rgb : (t.a > 0.0 ? t.rgb / t.a : vec3(0.0));
    float a = t.a * fill.a;
    if (a <= 0.0) discard;
    o_color = vec4(rgb, a);
}
#endif
"#;

// One instance a segment; the four vertices of its quad come from
// gl_VertexID, drawn as a triangle strip. The expansion happens in the
// full viewport's pixels, before `u_post`, so a pick sees the same shapes.
const LINE_VS: &str = r#"
layout(location = 0) in vec2 a_p0;
layout(location = 1) in vec2 a_p1;
layout(location = 2) in float a_class;
layout(location = 3) in uint a_id;
layout(location = 4) in float a_base;
layout(location = 5) in float a_offset;
layout(location = 6) in float a_partner_class;
layout(location = 7) in uint a_partner_id;
uniform mat4 u_matrix;
uniform mat4 u_post;
uniform vec2 u_viewport;
uniform highp sampler2D u_palette;
uniform float u_min_half;
uniform float u_unit_px;
// A local unit in the held scale's pixels.
uniform float u_held_unit_px;
flat out vec2 v_a;
flat out vec2 v_b;
flat out float v_half;
flat out vec4 v_color;
flat out uint v_id;
flat out vec4 v_dash0;
flat out vec4 v_dash1;
flat out float v_dash_count;
flat out float v_period;
flat out float v_start;
flat out float v_held_start;
out vec2 v_px;
vec2 to_px(vec2 p) {
    vec4 c = u_matrix * vec4(p, 0.0, 1.0);
    return (c.xy / c.w * 0.5 + 0.5) * u_viewport;
}
bool draws_line(int cls) {
    return texelFetch(u_palette, ivec2(cls, 2), 0).x > 0.0 && texelFetch(u_palette, ivec2(cls, 1), 0).a > 0.0;
}
void main() {
    if (!has_state(a_id)) {
        gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
        return;
    }
    // The later copy of a shared border draws it, where it is drawn at all.
    if (a_partner_class >= 0.0) {
        if (draws_line(int(a_partner_class + 0.5)) && has_state(a_partner_id)) {
            gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
            return;
        }
    }
    int cls = int(a_class + 0.5);
    float width = texelFetch(u_palette, ivec2(cls, 2), 0).x;
    v_color = texelFetch(u_palette, ivec2(cls, 1), 0);
    v_half = width > 0.0 ? max(width * 0.5, u_min_half) : 0.0;
    // The dash pattern, an odd count of lengths repeated twice, and where
    // in it the segment starts: the run's base reduced by the pattern
    // before the offset is added, so the base's rounding, the same for the
    // whole run, is all a segment far along its line loses.
    v_dash0 = texelFetch(u_palette, ivec2(cls, 4), 0);
    v_dash1 = texelFetch(u_palette, ivec2(cls, 5), 0);
    vec4 phase_count = texelFetch(u_palette, ivec2(cls, 6), 0);
    v_dash_count = phase_count.w;
    float sum = dot(v_dash0, vec4(1.0)) + dot(v_dash1, vec4(1.0));
    v_period = mod(phase_count.w, 2.0) > 0.5 ? 2.0 * sum : sum;
    v_start = v_period > 0.0 ? mod(mod(a_base * u_unit_px, v_period) + a_offset * u_unit_px + phase_count.z, v_period) : 0.0;
    v_held_start = v_period > 0.0 ? mod(mod(a_base * u_held_unit_px, v_period) + a_offset * u_held_unit_px + phase_count.z, v_period) : 0.0;
    vec2 a = to_px(a_p0);
    vec2 b = to_px(a_p1);
    vec2 d = b - a;
    float len = length(d);
    vec2 dir = len > 1e-6 ? d / len : vec2(1.0, 0.0);
    vec2 n = vec2(-dir.y, dir.x);
    // A pixel past the half-width leaves room for the antialiased edge;
    // no width, no quad.
    float r = v_half > 0.0 ? v_half + 1.0 : 0.0;
    vec2 corner = vec2(float(gl_VertexID & 1), float(gl_VertexID >> 1)) * 2.0 - 1.0;
    vec2 p = (corner.x < 0.0 ? a : b) + (dir * corner.x + n * corner.y) * r;
    v_a = a;
    v_b = b;
    v_px = p;
    v_id = a_id;
    gl_Position = u_post * vec4(p / u_viewport * 2.0 - 1.0, 0.0, 1.0);
}
"#;

const LINE_FS: &str = r#"
flat in vec2 v_a;
flat in vec2 v_b;
flat in float v_half;
flat in vec4 v_color;
flat in uint v_id;
flat in vec4 v_dash0;
flat in vec4 v_dash1;
flat in float v_dash_count;
flat in float v_period;
flat in float v_start;
flat in float v_held_start;
in vec2 v_px;
float distance_to_segment() {
    vec2 ab = v_b - v_a;
    vec2 ap = v_px - v_a;
    float l = dot(ab, ab);
    float t = l > 0.0 ? clamp(dot(ap, ab) / l, 0.0, 1.0) : 0.0;
    return length(ap - ab * t);
}
// How far the fragment lies from the nearest on length of the dash
// pattern, laid along the segment's line from `start`, where the segment
// starts in it, in pixels `scale` screen pixels long: 0 along it inside a
// dash, so a dash is a capsule and its ends round.
float distance_to_dash(float start, float scale) {
    vec2 ab = v_b - v_a;
    float len = length(ab);
    vec2 dir = len > 0.0 ? ab / len : vec2(1.0, 0.0);
    vec2 ap = v_px - v_a;
    float u = mod(start + dot(ap, dir) * scale, v_period);
    float across = abs(dot(ap, vec2(-dir.y, dir.x)));
    float lengths[8] = float[8](v_dash0.x, v_dash0.y, v_dash0.z, v_dash0.w, v_dash1.x, v_dash1.y, v_dash1.z, v_dash1.w);
    int n = int(v_dash_count + 0.5);
    int total = n % 2 == 1 ? 2 * n : n;
    float at = 0.0;
    float gap = 1e30;
    for (int i = 0; i < 16; i++) {
        if (i >= total) break;
        float l = lengths[i % n];
        if (i % 2 == 0) {
            for (int k = -1; k <= 1; k++) {
                float lo = at + float(k) * v_period;
                gap = min(gap, max(max(lo - u, u - lo - l), 0.0));
            }
        }
        at += l;
    }
    return length(vec2(gap / scale, across));
}
#ifdef PICK
uniform uint u_layer;
out uvec4 o_pick;
void main() {
    if (distance_to_segment() > v_half) discard;
    o_pick = uvec4(u_layer, v_id, 1u, 0u);
}
#else
// The hold: held pixels a screen pixel, and its weight, 0 for none.
uniform vec2 u_hold;
out vec4 o_color;
void main() {
    float d = distance_to_segment();
    float cover = clamp(v_half + 0.5 - d, 0.0, 1.0);
    if (v_period > 0.0) {
        float unheld = u_hold.y < 1.0 ? clamp(v_half + 0.5 - max(d, distance_to_dash(v_start, 1.0)), 0.0, 1.0) : 0.0;
        float held = u_hold.y > 0.0 ? clamp(v_half + 0.5 - max(d, distance_to_dash(v_held_start, u_hold.x)), 0.0, 1.0) : 0.0;
        cover = u_hold.y <= 0.0 ? unheld : u_hold.y < 1.0 ? mix(unheld, held, u_hold.y) : held;
    }
    if (cover <= 0.0) discard;
    o_color = vec4(v_color.rgb, v_color.a * cover);
}
#endif
"#;

// One instance a point, as for lines: a dot where its class has no marker,
// the marker's symbol where it has one, so a layer mixing the two is one
// draw. A marker's quad is its symbol's box, its longest side the point
// size, placed by its anchor and turned by its rotation, plus a pixel on
// every side for the atlas's transparent padding to soften the edge.
const MARKER_VS: &str = r#"
layout(location = 0) in vec2 a_pos;
layout(location = 2) in float a_class;
layout(location = 3) in uint a_id;
uniform mat4 u_matrix;
uniform mat4 u_post;
uniform vec2 u_viewport;
uniform highp sampler2D u_palette;
uniform highp sampler2D u_table;
uniform highp sampler2D u_looks;
uniform float u_min_half;
flat out vec2 v_center;
flat out float v_half;
flat out vec4 v_color;
flat out uint v_id;
flat out int v_kind;
flat out vec4 v_rect;
out vec2 v_px;
out vec2 v_uv;
vec2 to_px(vec2 p) {
    vec4 c = u_matrix * vec4(p, 0.0, 1.0);
    return (c.xy / c.w * 0.5 + 0.5) * u_viewport;
}
void main() {
    if (!has_state(a_id)) {
        gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
        return;
    }
    int cls = int(a_class + 0.5);
    float size = texelFetch(u_palette, ivec2(cls, 2), 0).y;
    vec4 marker = texelFetch(u_palette, ivec2(cls, 3), 0);
    v_color = texelFetch(u_palette, ivec2(cls, 0), 0);
    v_id = a_id;
    vec2 c = to_px(a_pos);
    v_center = c;
    vec2 corner = vec2(float(gl_VertexID & 1), float(gl_VertexID >> 1));
    // The symbol's rectangle in the atlas, and its anchor and kind; a
    // symbol the table doesn't hold has no width.
    int id = int(marker.x + 0.5) - 1;
    vec4 rect = vec4(0.0);
    vec4 shape = vec4(0.0);
    if (id >= 0 && id / 256 < textureSize(u_table, 0).y) {
        ivec2 at = ivec2(2 * (id % 256), id / 256);
        rect = texelFetch(u_table, at, 0);
        shape = texelFetch(u_table, at + ivec2(1, 0), 0);
    }
    // A vector symbol's image is its class's look, in the drawn atlas.
    int kind = int(shape.z + 0.5);
    if (kind == 2) {
        int look = int(texelFetch(u_palette, ivec2(cls, 7), 0).x + 0.5) - 1;
        bool held = look >= 0 && look / 256 < textureSize(u_looks, 0).y;
        rect = held ? texelFetch(u_looks, ivec2(look % 256, look / 256), 0) : vec4(0.0);
    }
    vec2 p;
    if (rect.z > 0.0 && size > 0.0) {
        // A look up to LOOK_EXACT_PX, 64 pixels, was drawn at its size, a
        // pixel a pixel; a larger one a step up, and is scaled to its size,
        // as a colour symbol is.
        bool exact = kind == 2 && max(rect.z, rect.w) <= 64.0;
        vec2 box = exact ? rect.zw : rect.zw * (size / max(rect.z, rect.w));
        vec2 grow = 1.0 / box;
        // Fractions of the image, Y down, and their offset from the anchor
        // in pixels, Y up.
        vec2 u = mix(-grow, 1.0 + grow, corner);
        vec2 off = vec2(u.x - shape.x, shape.y - u.y) * box;
        float turn = radians(marker.y);
        if (marker.z > 0.5) {
            // Against the map: map north's direction on screen, clockwise
            // from up.
            vec2 north = (u_matrix * vec4(0.0, 1.0, 0.0, 0.0)).xy * u_viewport;
            turn += atan(north.x, north.y);
        }
        float cs = cos(turn);
        float sn = sin(turn);
        // Upright, a look lands on whole pixels, so it shows its exact
        // coverage rather than a resampling of it.
        if (exact && abs(sn) < 1e-4 && cs > 0.0) {
            vec2 top_left = c + vec2(-shape.x, shape.y) * box;
            c += floor(top_left + 0.5) - top_left;
        }
        p = c + vec2(off.x * cs + off.y * sn, off.y * cs - off.x * sn);
        v_uv = rect.xy + u * rect.zw;
        v_rect = rect;
        v_kind = kind;
        v_half = 0.0;
    } else {
        v_half = id < 0 && size > 0.0 ? max(size * 0.5, u_min_half) : 0.0;
        float r = v_half > 0.0 ? v_half + 1.0 : 0.0;
        p = c + (corner * 2.0 - 1.0) * r;
        v_uv = vec2(0.0);
        v_rect = vec4(0.0);
        v_kind = -1;
    }
    v_px = p;
    gl_Position = u_post * vec4(p / u_viewport * 2.0 - 1.0, 0.0, 1.0);
}
"#;

// v_kind: -1 a dot, 0 a colour symbol, 1 a mask, 2 a look in the drawn
// atlas, drawn as a colour symbol is. Both atlases are premultiplied
// (`crate::symbol`), so a colour sample is divided back to straight alpha.
// The lookup is clamped a texel past the symbol's rectangle, inside its
// padding, and its gradient taken, in atlas pixels, before the clamp and the
// branches.
const MARKER_FS: &str = r#"
flat in vec2 v_center;
flat in float v_half;
flat in vec4 v_color;
flat in uint v_id;
flat in int v_kind;
flat in vec4 v_rect;
in vec2 v_px;
in vec2 v_uv;
uniform highp sampler2D u_atlas;
uniform highp sampler2D u_drawn;
vec4 sample_atlas(vec2 dx, vec2 dy) {
    vec2 uv = clamp(v_uv, v_rect.xy - 1.0, v_rect.xy + v_rect.zw + 1.0);
    if (v_kind == 2) {
        vec2 size = vec2(textureSize(u_drawn, 0));
        return textureGrad(u_drawn, uv / size, dx / size, dy / size);
    }
    vec2 size = vec2(textureSize(u_atlas, 0));
    return textureGrad(u_atlas, uv / size, dx / size, dy / size);
}
#ifdef PICK
uniform uint u_layer;
out uvec4 o_pick;
void main() {
    vec2 dx = dFdx(v_uv);
    vec2 dy = dFdy(v_uv);
    if (v_kind < 0) {
        if (length(v_px - v_center) > v_half) discard;
    } else if (sample_atlas(dx, dy).a < 0.5) {
        discard;
    }
    o_pick = uvec4(u_layer, v_id, 1u, 0u);
}
#else
out vec4 o_color;
void main() {
    vec2 dx = dFdx(v_uv);
    vec2 dy = dFdy(v_uv);
    vec4 c;
    if (v_kind < 0) {
        float cover = clamp(v_half + 0.5 - length(v_px - v_center), 0.0, 1.0);
        c = vec4(v_color.rgb, v_color.a * cover);
    } else {
        vec4 t = sample_atlas(dx, dy);
        vec3 rgb = v_kind == 1 ? v_color.rgb : (t.a > 0.0 ? t.rgb / t.a : vec3(0.0));
        c = vec4(rgb, t.a * v_color.a);
    }
    if (c.a <= 0.0) discard;
    o_color = c;
}
#endif
"#;

const RASTER_VS: &str = r#"
layout(location = 0) in vec2 a_pos;
layout(location = 1) in vec2 a_uv;
uniform mat4 u_matrix;
uniform mat4 u_post;
out vec2 v_uv;
void main() {
    gl_Position = u_post * (u_matrix * vec4(a_pos, 0.0, 1.0));
    v_uv = a_uv;
}
"#;

// u_kind: 0 RGBA as is, 1 categorical (entry by value), 2 continuous (ramp
// over u_domain).
const RASTER_FS: &str = r#"
in vec2 v_uv;
uniform highp sampler2D u_band;
uniform highp sampler2D u_ramp;
uniform int u_kind;
uniform vec2 u_domain;
uniform float u_opacity;
uniform int u_has_nodata;
uniform float u_nodata;
out vec4 o_color;
void main() {
    vec4 c;
    if (u_kind == 0) {
        c = texture(u_band, v_uv);
    } else if (u_kind == 1) {
        int k = int(texture(u_band, v_uv).r * 255.0 + 0.5);
        c = texelFetch(u_ramp, ivec2(k, 0), 0);
    } else {
        float v = texture(u_band, v_uv).r;
        if (isnan(v) || (u_has_nodata != 0 && v == u_nodata)) discard;
        float span = u_domain.y - u_domain.x;
        float t = span > 0.0 ? clamp((v - u_domain.x) / span, 0.0, 1.0) : 0.0;
        c = texture(u_ramp, vec2((t * 255.0 + 0.5) / 256.0, 0.5));
    }
    o_color = vec4(c.rgb, c.a * u_opacity);
}
"#;

// Writes only stencil: no colour output at all, so it suits the colour
// framebuffer and the picker's integer one alike.
const STENCIL_VS: &str = r#"
layout(location = 0) in vec2 a_pos;
uniform mat4 u_matrix;
uniform mat4 u_post;
uniform float u_grow;
void main() {
    gl_Position = u_post * (u_matrix * vec4(a_pos * u_grow, 0.0, 1.0));
}
"#;

const STENCIL_FS: &str = "void main() {}\n";

/// The texture unit each sampler reads from, the same in every program
/// that has it, set once as the program is linked: a draw binds its
/// textures to these.
const SAMPLERS: [(&str, i32); 8] = [("u_palette", 0), ("u_band", 0), ("u_state", 1), ("u_ramp", 1), ("u_table", 2), ("u_atlas", 3), ("u_looks", 4), ("u_drawn", 5)];

/// A linked program and its uniforms' locations.
struct Program {
    program: glow::Program,
    uniforms: HashMap<&'static str, glow::UniformLocation>,
}

impl Program {
    fn u(&self, name: &str) -> Option<&glow::UniformLocation> {
        self.uniforms.get(name)
    }
}

/// Whether a draw goes to the screen, to the screen for the features holding
/// a state, or to the picker, for every feature or those holding a state.
#[derive(Clone, Copy)]
enum Mode {
    Screen,
    State(StateTest),
    Pick { post: [f32; 16], layer: u32, min_half: f32, state: Option<StateTest> },
}

/// A [`GpuState`] and the mask a draw tests its flags against.
#[derive(Clone, Copy)]
struct StateTest {
    texture: glow::Texture,
    first: u32,
    count: u32,
    mask: u32,
}

impl StateTest {
    fn new(state: &GpuState, mask: u8) -> StateTest {
        StateTest { texture: state.texture, first: state.first, count: state.count, mask: u32::from(mask) }
    }
}

impl Mode {
    fn post(&self) -> [f32; 16] {
        match self {
            Mode::Screen | Mode::State(_) => IDENTITY,
            Mode::Pick { post, .. } => *post,
        }
    }

    fn state(&self) -> Option<StateTest> {
        match *self {
            Mode::Screen => None,
            Mode::State(state) => Some(state),
            Mode::Pick { state, .. } => state,
        }
    }
}

/// The GL context nazca draws with: WebGL2 in a browser, OpenGL 3.3 core
/// or OpenGL ES 3.0 natively. It wraps the embedder's context and names no
/// binding, so the embedder needs no `glow` of its own and a `glow` upgrade
/// changes nothing it sees. Every call below takes it.
pub struct Context {
    raw: glow::Context,
    /// The browser's context itself, for the calls `glow` would unwrap
    /// rather than return an error from.
    #[cfg(all(target_family = "wasm", not(target_os = "emscripten")))]
    web: web_sys::WebGl2RenderingContext,
}

impl Context {
    /// Wraps a browser's WebGL2 context. Every extension the browser offers
    /// is turned on, among them the float filtering continuous rasters use.
    #[cfg(all(target_family = "wasm", not(target_os = "emscripten")))]
    pub fn from_webgl2(context: web_sys::WebGl2RenderingContext) -> Context {
        Context { raw: glow::Context::from_webgl2_context(context.clone()), web: context }
    }

    /// Wraps a native context through its loader, which returns the address
    /// of a GL function by name (`eglGetProcAddress`, glutin's
    /// `get_proc_address`).
    ///
    /// # Safety
    ///
    /// `load` returns OpenGL 3.3 core or OpenGL ES 3.0 functions of one
    /// context, and that context is current on the calling thread whenever
    /// this `Context` is handed to nazca.
    #[cfg(any(not(target_family = "wasm"), target_os = "emscripten"))]
    pub unsafe fn from_loader(load: impl FnMut(&CStr) -> *const c_void) -> Context {
        // SAFETY: the caller's contract is glow's.
        Context { raw: unsafe { glow::Context::from_loader_function_cstr(load) } }
    }

    /// The context's `GL_VERSION` string.
    pub fn version(&self) -> String {
        // SAFETY: a string query, on the caller's context.
        unsafe { self.raw.get_parameter_string(glow::VERSION) }
    }

    /// Reads `size` pixels from the bound framebuffer's lower left corner,
    /// as RGBA8, bottom row first.
    pub fn read_pixels(&self, size: [u32; 2]) -> Vec<u8> {
        let [w, h] = size;
        let mut pixels = vec![0u8; w as usize * h as usize * 4];
        // SAFETY: reads `w * h` RGBA8 pixels into a buffer of exactly that
        // size; their rows are whole words, so the default pack alignment
        // adds no padding.
        unsafe {
            self.raw.read_pixels(0, 0, w as i32, h as i32, glow::RGBA, glow::UNSIGNED_BYTE, glow::PixelPackData::Slice(Some(&mut pixels)));
        }
        pixels
    }
}

/// The compiled shaders and the shared unit square, built once per GL
/// context.
pub struct Renderer {
    fill: Program,
    fill_pick: Program,
    line: Program,
    line_pick: Program,
    marker: Program,
    marker_pick: Program,
    raster: Program,
    stencil: Program,
    /// An integer texture of one texel, on `u_state`'s unit for a draw
    /// through no state: every draw program has the sampler, and WebGL
    /// refuses a draw whose sampler meets a texture of another kind, as a
    /// raster's colormap left on that unit would be.
    no_state: glow::Texture,
    square_vao: glow::VertexArray,
    square_vbo: glow::Buffer,
    float_linear: bool,
    symbols: GpuSymbols,
    /// Every palette's looks, drawn on the CPU as palettes ask for them;
    /// behind a cell, so making and updating a palette keep taking `&self`.
    looks: RefCell<Looks>,
    drawn: RefCell<GpuLooks>,
    /// The uniform buffer of each class's places in its repeat
    /// (`Phases` in `FILL_FS`), written for a draw with patterns when they
    /// differ from what it holds: the places depend on the palette, the
    /// camera and the hold, not the tile, so a frame's tiles share them.
    phases: glow::Buffer,
    /// What `phases` holds; NaN until first written, so equal to nothing.
    phases_written: RefCell<Box<[f32; 4 * CLASSES]>>,
    hold: Option<Hold>,
}

/// Patterns and dashes drawn as at another scale, `units_per_px`, so
/// through a zoom they grow and shrink with the map rather than slide over
/// it ([`Renderer::set_hold`]). Set at the scale a zoom gesture starts at,
/// the first frame is drawn exactly as unheld; `weight` blends the unheld
/// drawing (0) into the held one (1), to fade the hold out when the
/// gesture ends.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Hold {
    /// The map units a pixel spans at the scale held.
    pub units_per_px: f64,
    /// How much of the held drawing shows, from 0 to 1; outside that,
    /// clamped to it.
    pub weight: f32,
}

impl Hold {
    /// `None` for a `units_per_px` that is not a positive number, or a
    /// `weight` that is not finite.
    pub fn new(units_per_px: f64, weight: f32) -> Option<Hold> {
        (units_per_px > 0.0 && units_per_px.is_finite() && weight.is_finite()).then_some(Hold { units_per_px, weight })
    }

    /// The scale held and the weight, clamped, for a draw, or `None` to
    /// draw unheld: no hold, a hold of weight 0 or one whose fields were
    /// set out of range.
    fn active(hold: Option<Hold>) -> Option<(f64, f32)> {
        let h = hold?;
        let weight = h.weight.clamp(0.0, 1.0);
        (h.units_per_px > 0.0 && h.units_per_px.is_finite() && weight > 0.0).then_some((h.units_per_px, weight))
    }
}

/// A [`Mesh`] uploaded to the GPU. Nazca keeps no CPU copy once it is here
/// (`../plans/rendering.org` § TILE CACHE); [`GpuMesh::free`] releases it.
pub struct GpuMesh {
    frame: TileFrame,
    fill_vao: glow::VertexArray,
    line_vao: glow::VertexArray,
    point_vao: glow::VertexArray,
    buffers: [glow::Buffer; 3],
    fill_count: i32,
    line_count: i32,
    point_count: i32,
    bytes: usize,
}

/// A raster band and its mesh, uploaded. [`GpuRaster::free`] releases it.
pub struct GpuRaster {
    frame: TileFrame,
    vao: glow::VertexArray,
    buffers: [glow::Buffer; 2],
    texture: glow::Texture,
    index_count: i32,
    kind: i32,
    nodata: Option<f32>,
    bytes: usize,
}

/// A [`Palette`] as a lookup texture: 256 x 8 RGBA32F, a column per class,
/// rows fill colour, line colour, line width and point size, marker, two of
/// dash lengths, pattern, and looks (`palette_texels`). The classes with a
/// pattern are kept on the CPU too, with the look a vector pattern draws, to
/// place their repeats for each draw, and a hold on each look its classes
/// draw, so the renderer keeps them.
pub struct GpuPalette {
    texture: glow::Texture,
    patterns: Vec<(u8, Pattern, Option<usize>)>,
    looks: Vec<Arc<()>>,
    undrawn: Vec<(u8, String)>,
}

/// [`Symbols`] on the GPU, held by the [`Renderer`]: the atlas as an RGBA8
/// texture mipmapped to level 2, and an RGBA32F table, 512 wide, of two
/// texels an id: its rectangle in atlas pixels, then its anchor and kind.
/// Each id's width and height are kept on the CPU too, by id, 0 for an id
/// not held, to size a pattern's repeat, and the vector symbols, which
/// palettes' looks are drawn from.
struct GpuSymbols {
    atlas: glow::Texture,
    table: glow::Texture,
    sizes: Vec<[u32; 2]>,
    vectors: BTreeMap<SymbolId, Symbol>,
    bytes: usize,
}

/// A look's key: its vector symbol, the whole-pixel box it is drawn into
/// ([`look_box`]), and, as bits, its fill's colour but not its alpha, which
/// fades the drawn image, and its line's colour. The image depends on these
/// alone, so sizes that round to one box draw one look, and a marker and a
/// pattern alike in these draw one look too.
type LookKey = (SymbolId, [u32; 2], [u32; 7]);

/// The longest side in pixels up to which a marker's look is drawn at its
/// own box. A larger marker is drawn at the next of [`LOOK_STEPS`] sizes an
/// octave up from it and scaled down to its size by `MARKER_VS`, which
/// holds this value too; a zoom then draws a look a step rather than a
/// pixel, and the drawn atlas holds a few dozen large looks, not one for
/// every size.
const LOOK_EXACT_PX: f64 = 64.0;

/// The sizes an octave a large marker's look is drawn at: steps of 4.4%, so
/// it is scaled down by at most that.
const LOOK_STEPS: f64 = 16.0;

/// Each class's looks as `palette_texels` takes them, a hold on each, and
/// the classes whose looks draw nothing, with why ([`Renderer::looks`]).
type ClassLooks = (Vec<[f32; 4]>, Vec<Arc<()>>, Vec<(u8, String)>);

/// A look drawn: its key, the size it was first asked at and whether a
/// marker asked, to draw it again from a changed symbol, whether a palette
/// holds it, and its image in the drawn atlas, or why it has none.
#[derive(Debug)]
struct Look {
    key: LookKey,
    size: f32,
    marker: bool,
    held: Weak<()>,
    image: Result<SymbolId, String>,
}

/// Every palette's looks, by look id, and the atlas of their images, on the
/// CPU. A look no palette holds is kept, so a palette drawing it again finds
/// it drawn, until more looks are unheld than held when a palette asks for
/// one: then the unheld are dropped and the atlas made again, which keeps it
/// within twice what palettes draw, and its ids, which a [`Symbols`] gives
/// once, from running out. A dropped look's id is given again, as no
/// palette names it.
#[derive(Debug, Default)]
struct Looks {
    looks: Vec<Option<Look>>,
    keys: HashMap<LookKey, usize>,
    atlas: Symbols,
    /// What changed since the GPU's copy.
    changed: Changed,
}

/// What changed in [`Looks`] since the GPU's copy.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
enum Changed {
    #[default]
    Nothing,
    /// Only these looks were added, each image where the atlas was blank,
    /// so they are uploaded in place with the table.
    Added(Vec<usize>),
    /// The atlas was made or packed again: uploaded whole.
    All,
}

impl Changed {
    fn add(&mut self, id: usize) {
        match self {
            Changed::Nothing => *self = Changed::Added(vec![id]),
            Changed::Added(ids) => ids.push(id),
            Changed::All => {}
        }
    }
}

/// [`Looks`] on the GPU: the drawn atlas, RGBA8 and premultiplied, drawn
/// from a texel a pixel and so not mipmapped, and an RGBA32F table, 256
/// wide, of each look's rectangle in it, by look id.
struct GpuLooks {
    atlas: glow::Texture,
    table: glow::Texture,
    side: u32,
    rows: usize,
    bytes: usize,
}

/// A [`Colormap`] as a 256 x 1 RGBA8 lookup texture.
pub struct GpuColormap {
    texture: glow::Texture,
    domain: [f32; 2],
}

/// A byte of flags for each of a span of feature ids, one per bit, as an
/// R8UI texture. An id outside the span has none. [`GpuState::free`] releases
/// it.
pub struct GpuState {
    texture: glow::Texture,
    first: u32,
    count: u32,
    bytes: usize,
}

/// What a pick found: the layer number the embedder drew it under, and the
/// feature id prepare was given ([`crate::MeshBuilder::set_feature`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Pick {
    pub layer: u32,
    pub feature: u32,
}

impl GpuMesh {
    /// The GPU memory it holds, the size to give [`crate::TileCache::insert`].
    pub fn bytes(&self) -> usize {
        self.bytes
    }

    pub fn free(self, gl: &Context) {
        let gl = &gl.raw;
        // SAFETY: deletes objects this mesh created and alone refers to.
        unsafe {
            for vao in [self.fill_vao, self.line_vao, self.point_vao] {
                gl.delete_vertex_array(vao);
            }
            for b in self.buffers {
                gl.delete_buffer(b);
            }
        }
    }
}

impl GpuRaster {
    pub fn bytes(&self) -> usize {
        self.bytes
    }

    pub fn free(self, gl: &Context) {
        let gl = &gl.raw;
        // SAFETY: deletes objects this raster created and alone refers to.
        unsafe {
            gl.delete_vertex_array(self.vao);
            for b in self.buffers {
                gl.delete_buffer(b);
            }
            gl.delete_texture(self.texture);
        }
    }
}

impl GpuPalette {
    /// The classes whose vector marker or pattern draws nothing, each with
    /// why: a size too large for the atlas, a part past its vertex limit at
    /// that size, or no room left in the atlas for its look. As of the last
    /// [`Renderer::palette`] or [`Renderer::update_palette`] that wrote it.
    pub fn undrawn(&self) -> &[(u8, String)] {
        &self.undrawn
    }

    pub fn free(self, gl: &Context) {
        let gl = &gl.raw;
        // SAFETY: deletes the palette's own texture.
        unsafe { gl.delete_texture(self.texture) }
    }
}

impl GpuSymbols {
    /// Uploads `symbols`' atlas and the table of where each id lies in it.
    fn new(gl: &glow::Context, symbols: &Symbols) -> Result<GpuSymbols, String> {
        let side = symbols.atlas_side() as i32;
        let (rows, table) = symbol_table_texels(symbols);
        // SAFETY: textures of their own, filled from the atlas of `side`
        // squared RGBA8 pixels and a local of `2 * SYMBOL_ROW * rows` texels.
        unsafe {
            let atlas = texture(gl, glow::RGBA8, side, side, glow::RGBA, glow::UNSIGNED_BYTE, symbols.atlas(), true)?;
            gl.tex_parameter_i32(glow::TEXTURE_2D, glow::TEXTURE_MIN_FILTER, glow::LINEAR_MIPMAP_LINEAR as i32);
            gl.tex_parameter_i32(glow::TEXTURE_2D, glow::TEXTURE_MAX_LEVEL, PADDING.ilog2() as i32);
            gl.generate_mipmap(glow::TEXTURE_2D);
            let table = match texture(gl, glow::RGBA32F, 2 * SYMBOL_ROW as i32, rows as i32, glow::RGBA, glow::FLOAT, &table, false) {
                Ok(table) => table,
                Err(e) => {
                    gl.delete_texture(atlas);
                    return Err(e);
                }
            };
            // Level 0 and the two mipmaps below it, then the table.
            let texels = (side * side) as usize;
            let bytes = 4 * (texels + texels / 4 + texels / 16) + 2 * SYMBOL_ROW * rows * 16;
            let mut sizes = vec![[0; 2]; symbols.iter().last().map_or(0, |(id, _, _)| id.0 as usize + 1)];
            for (id, symbol, _) in symbols.iter() {
                sizes[id.0 as usize] = [symbol.width(), symbol.height()];
            }
            let vectors = symbols.iter().filter(|(_, s, _)| s.vector().is_some()).map(|(id, s, _)| (id, s.clone())).collect();
            Ok(GpuSymbols { atlas, table, sizes, vectors, bytes })
        }
    }

    fn free(self, gl: &glow::Context) {
        // SAFETY: deletes the symbols' own textures.
        unsafe {
            gl.delete_texture(self.atlas);
            gl.delete_texture(self.table);
        }
    }
}

impl Looks {
    /// The look of `key`'s symbol in `vectors`, drawn if it isn't yet, and
    /// a hold on it: its id, as a palette's row 7 names it. A look not drawn
    /// yet was asked at `size`, by a marker if `marker`.
    fn get(&mut self, vectors: &BTreeMap<SymbolId, Symbol>, key: LookKey, size: f32, marker: bool) -> (usize, Arc<()>) {
        if let Some(&id) = self.keys.get(&key) {
            let look = self.looks[id].as_mut().expect("a key names a look");
            let held = look.held.upgrade().unwrap_or_else(|| {
                let held = Arc::new(());
                look.held = Arc::downgrade(&held);
                held
            });
            return (id, held);
        }
        let packs = self.atlas.packs();
        let image = draw_look(vectors, key).and_then(|image| self.add(image));
        let held = Arc::new(());
        let look = Look { key, size, marker, held: Arc::downgrade(&held), image };
        let id = match self.looks.iter().position(Option::is_none) {
            Some(id) => {
                self.looks[id] = Some(look);
                id
            }
            None => {
                self.looks.push(Some(look));
                self.looks.len() - 1
            }
        };
        self.keys.insert(key, id);
        if self.atlas.packs() == packs {
            self.changed.add(id);
        } else {
            self.changed = Changed::All;
        }
        (id, held)
    }

    /// Each class's looks of `palette`, as [`Renderer::looks`] gives them,
    /// from the vector symbols `vectors`.
    fn palette(&mut self, vectors: &BTreeMap<SymbolId, Symbol>, palette: &Palette) -> ClassLooks {
        self.tidy();
        let mut rows = vec![[0.0; 4]; CLASSES];
        let mut held = Vec::new();
        let mut undrawn = Vec::new();
        for (class, s) in palette.styles().iter().enumerate() {
            let marker = s.marker.filter(|_| s.point_size > 0.0).map(|m| (m.symbol, s.point_size));
            let pattern = s.pattern.filter(|p| p.repeat > 0.0 && p.repeat.is_finite()).map(|p| (p.symbol, p.repeat));
            for (slot, drawn) in [marker, pattern].into_iter().enumerate() {
                let Some((symbol, size)) = drawn else { continue };
                let Some(vector) = vectors.get(&symbol) else { continue };
                let what = ["marker", "pattern"][slot];
                // A size with no box has no look: its row stays 0.
                let boxed = match look_box(vector, size, slot == 0) {
                    Ok(boxed) => boxed,
                    Err(e) => {
                        undrawn.push((class as u8, format!("{what}: {e}")));
                        continue;
                    }
                };
                let (id, hold) = self.get(vectors, look_key(symbol, boxed, s), size, slot == 0);
                if let Some(e) = self.error(id) {
                    undrawn.push((class as u8, format!("{what}: {e}")));
                }
                rows[class][slot] = id as f32 + 1.0;
                held.push(hold);
            }
        }
        (rows, held, undrawn)
    }

    /// Adds an image to the atlas, or the reason it can't fit, even once
    /// the looks no palette holds are dropped.
    fn add(&mut self, image: Symbol) -> Result<SymbolId, String> {
        if let Ok(id) = self.atlas.add(image.clone()) {
            return Ok(id);
        }
        self.remake(HashMap::new());
        self.atlas.add(image)
    }

    /// Drops the looks no palette holds and makes the atlas again from the
    /// rest, if more are unheld than held.
    fn tidy(&mut self) {
        let unheld = self.looks.iter().flatten().filter(|l| l.held.strong_count() == 0).count();
        if 2 * unheld > self.looks.iter().flatten().count() {
            self.remake(HashMap::new());
        }
    }

    /// Drops the looks no palette holds, and makes the atlas again with each
    /// held look's image, `fresh`'s for its id if it has one and its last
    /// otherwise, under the same look ids.
    fn remake(&mut self, mut fresh: HashMap<usize, Result<Symbol, String>>) {
        let old = std::mem::take(&mut self.atlas);
        for (id, slot) in self.looks.iter_mut().enumerate() {
            let Some(look) = slot else { continue };
            if look.held.strong_count() == 0 {
                if self.keys.get(&look.key) == Some(&id) {
                    self.keys.remove(&look.key);
                }
                *slot = None;
                continue;
            }
            let image = match fresh.remove(&id) {
                Some(image) => image,
                None => look.image.clone().map(|last| old.get(last).expect("a look's image is in the atlas").clone()),
            };
            look.image = image.and_then(|image| self.atlas.add(image));
        }
        while self.looks.last().is_some_and(Option::is_none) {
            self.looks.pop();
        }
        self.changed = Changed::All;
    }

    /// Draws again the looks whose symbol `new` holds otherwise than `old`
    /// did, or not at all, the rest kept, after [`Renderer::set_symbols`].
    /// Each is drawn at the box its symbol now gives the size it was first
    /// asked at, and keyed by it, unless another look holds that key.
    fn resymbol(&mut self, old: &BTreeMap<SymbolId, Symbol>, new: &BTreeMap<SymbolId, Symbol>) {
        if self.looks.iter().flatten().all(|l| old.get(&l.key.0) == new.get(&l.key.0)) {
            return;
        }
        let mut fresh = HashMap::new();
        for (id, slot) in self.looks.iter_mut().enumerate() {
            let Some(look) = slot else { continue };
            let symbol = look.key.0;
            if old.get(&symbol) == new.get(&symbol) {
                continue;
            }
            // A look whose symbol went, or can't be drawn, keeps its id and
            // its key, and draws nothing.
            let boxed = new.get(&symbol).ok_or_else(|| gone(symbol)).and_then(|s| look_box(s, look.size, look.marker));
            if let Ok(boxed) = boxed {
                let key = (symbol, boxed, look.key.2);
                if self.keys.get(&look.key) == Some(&id) {
                    self.keys.remove(&look.key);
                }
                self.keys.entry(key).or_insert(id);
                look.key = key;
            }
            fresh.insert(id, boxed.and_then(|_| draw_look(new, look.key)));
        }
        self.remake(fresh);
    }

    /// Where look `id`'s image lies in the atlas; `None` for none.
    fn rect(&self, id: usize) -> Option<crate::symbol::Rect> {
        let image = self.looks.get(id)?.as_ref()?.image.as_ref().ok()?;
        self.atlas.rect(*image)
    }

    /// The width and height of look `id`'s image; `None` for none.
    fn size(&self, id: usize) -> Option<[u32; 2]> {
        self.rect(id).map(|r| [r.width, r.height])
    }

    /// Why look `id` has no image; `None` where it has one.
    fn error(&self, id: usize) -> Option<&str> {
        self.looks.get(id)?.as_ref()?.image.as_ref().err().map(String::as_str)
    }

    /// The table's rows and texels: look `n` at column `n % 256` of row `n /
    /// 256`, its image's rectangle in the atlas, all zeros for none. At least
    /// one row.
    fn table_texels(&self) -> (usize, Vec<u8>) {
        let rows = self.looks.len().div_ceil(SYMBOL_ROW).max(1);
        let mut texels = vec![0.0f32; rows * SYMBOL_ROW * 4];
        for id in 0..self.looks.len() {
            if let Some(r) = self.rect(id) {
                texels[id * 4..id * 4 + 4].copy_from_slice(&[r.x, r.y, r.width, r.height].map(|v| v as f32));
            }
        }
        (rows, f32_bytes(&texels))
    }
}

/// The box a look of the vector `symbol` at `size` is drawn into: its own
/// box at that size ([`Symbol::drawn_size`]), or, for a marker whose box is
/// longer than [`LOOK_EXACT_PX`], the box of the next of [`LOOK_STEPS`]
/// sizes an octave up from it, which the marker is scaled down from. A
/// pattern repeats its look's image a texel a pixel, so it is always drawn
/// at its own box. An error for a size that can't be drawn, or a box larger
/// than the atlas.
fn look_box(symbol: &Symbol, size: f32, marker: bool) -> Result<[u32; 2], String> {
    let own = symbol.drawn_size(size, 1.0)?;
    if !marker || own[0].max(own[1]) as f64 <= LOOK_EXACT_PX {
        return Ok(own);
    }
    let steps = (LOOK_STEPS * (size as f64 / LOOK_EXACT_PX).log2()).ceil();
    // Its own box where the step up is past the atlas.
    Ok(symbol.drawn_size((LOOK_EXACT_PX * (steps / LOOK_STEPS).exp2()) as f32, 1.0).unwrap_or(own))
}

/// The look of `symbol` into `boxed` drawn by a class styled `s`.
fn look_key(symbol: SymbolId, boxed: [u32; 2], s: &Style) -> LookKey {
    let ([r, g, b, _], [lr, lg, lb, la]) = (s.fill, s.line);
    (symbol, boxed, [r, g, b, lr, lg, lb, la].map(f32::to_bits))
}

/// A look drawn by [`Symbol::rasterize_box`] into its key's box, a pixel a
/// drawn pixel, its fill opaque; an error for a symbol `vectors` doesn't
/// hold, or that can't be drawn into that box.
fn draw_look(vectors: &BTreeMap<SymbolId, Symbol>, (symbol, boxed, bits): LookKey) -> Result<Symbol, String> {
    let [r, g, b, lr, lg, lb, la] = bits.map(f32::from_bits);
    vectors.get(&symbol).ok_or_else(|| gone(symbol))?.rasterize_box(boxed, 1.0, [r, g, b, 1.0], [lr, lg, lb, la])
}

/// Why a look of `symbol`, no longer set, draws nothing.
fn gone(symbol: SymbolId) -> String {
    format!("symbol {} is not in the symbols last set", symbol.0)
}

impl GpuLooks {
    /// Uploads `looks`' atlas and table.
    fn new(gl: &glow::Context, looks: &Looks) -> Result<GpuLooks, String> {
        let side = looks.atlas.atlas_side() as i32;
        let (rows, table) = looks.table_texels();
        // SAFETY: textures of their own, filled from the atlas of `side`
        // squared RGBA8 pixels and a local of `SYMBOL_ROW * rows` texels.
        unsafe {
            let atlas = texture(gl, glow::RGBA8, side, side, glow::RGBA, glow::UNSIGNED_BYTE, looks.atlas.atlas(), true)?;
            let table = match texture(gl, glow::RGBA32F, SYMBOL_ROW as i32, rows as i32, glow::RGBA, glow::FLOAT, &table, false) {
                Ok(table) => table,
                Err(e) => {
                    gl.delete_texture(atlas);
                    return Err(e);
                }
            };
            Ok(GpuLooks { atlas, table, side: side as u32, rows, bytes: 4 * (side * side) as usize + SYMBOL_ROW * rows * 16 })
        }
    }

    /// Uploads in place the images of looks `ids`, which `looks` placed
    /// where its atlas was blank since this copy was made, on an atlas of
    /// the same side, and the table, made again if it grew.
    fn add(&mut self, gl: &glow::Context, looks: &Looks, ids: &[usize]) -> Result<(), String> {
        let side = self.side as usize;
        let atlas = looks.atlas.atlas();
        let (rows, table) = looks.table_texels();
        // SAFETY: rewrites rectangles of the looks' own atlas, each inside
        // it, from locals of their pixels, then the whole of the table at
        // the size it was made with, or a table of its own.
        unsafe {
            gl.bind_texture(glow::TEXTURE_2D, Some(self.atlas));
            gl.pixel_store_i32(glow::UNPACK_ALIGNMENT, 1);
            for r in ids.iter().filter_map(|&id| looks.rect(id)) {
                let (x, w) = (r.x as usize, r.width as usize);
                let pixels: Vec<u8> = (r.y as usize..(r.y + r.height) as usize).flat_map(|y| &atlas[4 * (y * side + x)..4 * (y * side + x + w)]).copied().collect();
                gl.tex_sub_image_2d(glow::TEXTURE_2D, 0, r.x as i32, r.y as i32, r.width as i32, r.height as i32, glow::RGBA, glow::UNSIGNED_BYTE, glow::PixelUnpackData::Slice(Some(&pixels)));
            }
            if rows == self.rows {
                gl.bind_texture(glow::TEXTURE_2D, Some(self.table));
                gl.tex_sub_image_2d(glow::TEXTURE_2D, 0, 0, 0, SYMBOL_ROW as i32, rows as i32, glow::RGBA, glow::FLOAT, glow::PixelUnpackData::Slice(Some(&table)));
            } else {
                let new = texture(gl, glow::RGBA32F, SYMBOL_ROW as i32, rows as i32, glow::RGBA, glow::FLOAT, &table, false)?;
                gl.delete_texture(std::mem::replace(&mut self.table, new));
                self.rows = rows;
                self.bytes = 4 * side * side + SYMBOL_ROW * rows * 16;
            }
        }
        Ok(())
    }

    fn free(self, gl: &glow::Context) {
        // SAFETY: deletes the looks' own textures.
        unsafe {
            gl.delete_texture(self.atlas);
            gl.delete_texture(self.table);
        }
    }
}

impl GpuColormap {
    pub fn free(self, gl: &Context) {
        let gl = &gl.raw;
        // SAFETY: deletes the colormap's own texture.
        unsafe { gl.delete_texture(self.texture) }
    }
}

impl GpuState {
    /// The GPU memory it holds, to count against the tile budget.
    pub fn bytes(&self) -> usize {
        self.bytes
    }

    pub fn free(self, gl: &Context) {
        let gl = &gl.raw;
        // SAFETY: deletes the state's own texture.
        unsafe { gl.delete_texture(self.texture) }
    }
}

impl Renderer {
    /// Compiles the shaders and waits for them: [`Renderer::compile`], then
    /// [`Compiling::finish`].
    pub fn new(gl: &Context) -> Result<Renderer, String> {
        Renderer::compile(gl)?.finish(gl)
    }

    /// Starts compiling the shaders, asking nothing of them, so nothing
    /// waits for the driver: poll [`Compiling::ready`] once a frame, then
    /// [`Compiling::finish`]. Where the context offers
    /// `KHR_parallel_shader_compile`, as browsers' do, the driver compiles
    /// them meanwhile, off the calling thread; elsewhere `ready` is at once
    /// true and `finish` waits as [`Renderer::new`] does.
    pub fn compile(gl: &Context) -> Result<Compiling, String> {
        let raw = &gl.raw;
        let header = if raw.version().is_embedded { "#version 300 es\nprecision highp float;\nprecision highp int;\n" } else { "#version 330 core\n" };
        let pick = "#define PICK\n";
        let (vertex, fragment) = (glow::VERTEX_SHADER, glow::FRAGMENT_SHADER);
        let sources = [
            (vertex, format!("{header}{STATE_VS}{FILL_VS}")),
            (fragment, format!("{header}{FILL_FS}")),
            (fragment, format!("{header}{pick}{FILL_FS}")),
            (vertex, format!("{header}{STATE_VS}{LINE_VS}")),
            (fragment, format!("{header}{LINE_FS}")),
            (fragment, format!("{header}{pick}{LINE_FS}")),
            (vertex, format!("{header}{STATE_VS}{MARKER_VS}")),
            (fragment, format!("{header}{MARKER_FS}")),
            (fragment, format!("{header}{pick}{MARKER_FS}")),
            (vertex, format!("{header}{RASTER_VS}")),
            (fragment, format!("{header}{RASTER_FS}")),
            (vertex, format!("{header}{STENCIL_VS}")),
            (fragment, format!("{header}{STENCIL_FS}")),
        ];
        let extensions = raw.supported_extensions();
        let parallel = ["KHR_parallel_shader_compile", "GL_KHR_parallel_shader_compile", "GL_ARB_parallel_shader_compile"].iter().any(|e| extensions.contains(*e));
        let mut compiling = Compiling { shaders: Vec::new(), programs: Vec::new(), parallel, done: Cell::new(0) };
        // SAFETY: creates, compiles and links objects of its own.
        match unsafe { compiling.start(raw, &sources) } {
            Ok(()) => Ok(compiling),
            Err(e) => {
                compiling.free(gl);
                Err(e)
            }
        }
    }

    /// Uploads `mesh`: one buffer of vertices for the fill triangles' index
    /// buffer to point into, and one of segment instances, the outline
    /// segments then the points.
    pub fn upload(&self, gl: &Context, mesh: &Mesh) -> Result<GpuMesh, String> {
        let gl = &gl.raw;
        let mut vertices = Vec::with_capacity(mesh.vertex_count() * VERTEX_BYTES);
        for (v, id) in mesh.vertices.chunks_exact(3).zip(&mesh.ids) {
            put_f32s(&mut vertices, v);
            vertices.extend_from_slice(&id.to_ne_bytes());
        }
        let line_count = mesh.outlines.len() / 2;
        let point_count = mesh.points.len();
        let mut segments = Vec::with_capacity((line_count + point_count) * SEGMENT_BYTES);
        let mut segment = |a: u32, b: u32, base: f32, partner: Option<usize>| {
            let v = &mesh.vertices;
            let (i, j) = (a as usize, b as usize);
            put_f32s(&mut segments, &[v[i * 3], v[i * 3 + 1], v[j * 3], v[j * 3 + 1], v[i * 3 + 2]]);
            segments.extend_from_slice(&mesh.ids[i].to_ne_bytes());
            let (class, id) = partner.map_or((-1.0, 0), |p| {
                let pa = mesh.outlines[p * 2] as usize;
                (v[pa * 3 + 2], mesh.ids[pa])
            });
            let offset = (mesh.distance(a) - base as f64) as f32;
            put_f32s(&mut segments, &[base, offset, class]);
            segments.extend_from_slice(&id.to_ne_bytes());
        };
        // A run goes on while each segment starts where the last ended, its
        // distance rising: a ring's closing edge ends where its distance
        // starts again. The base is the run's first distance as an `f32`,
        // the offsets taking up its rounding.
        let (mut base, mut last) = (0.0f32, None);
        for (k, s) in mesh.outlines.chunks_exact(2).enumerate() {
            let d = mesh.distance(s[0]);
            if !matches!(last, Some((end, before)) if end == s[0] && d >= before) {
                base = d as f32;
            }
            segment(s[0], s[1], base, mesh.partner(k));
            last = Some((s[1], d));
        }
        for &p in &mesh.points {
            segment(p, p, 0.0, None);
        }
        let indices = u32_bytes(&mesh.fills);
        // SAFETY: every object is created and bound here; `buffer_data`
        // copies from slices that live for the whole call; the attribute
        // layouts match the bytes just written.
        unsafe {
            let vbo = gl.create_buffer()?;
            gl.bind_buffer(glow::ARRAY_BUFFER, Some(vbo));
            gl.buffer_data_u8_slice(glow::ARRAY_BUFFER, &vertices, glow::STATIC_DRAW);
            let fill_vao = gl.create_vertex_array()?;
            gl.bind_vertex_array(Some(fill_vao));
            let ebo = gl.create_buffer()?;
            gl.bind_buffer(glow::ELEMENT_ARRAY_BUFFER, Some(ebo));
            gl.buffer_data_u8_slice(glow::ELEMENT_ARRAY_BUFFER, &indices, glow::STATIC_DRAW);
            gl.enable_vertex_attrib_array(0);
            gl.vertex_attrib_pointer_f32(0, 2, glow::FLOAT, false, VERTEX_BYTES as i32, 0);
            gl.enable_vertex_attrib_array(1);
            gl.vertex_attrib_pointer_f32(1, 1, glow::FLOAT, false, VERTEX_BYTES as i32, 8);
            gl.enable_vertex_attrib_array(2);
            gl.vertex_attrib_pointer_i32(2, 1, glow::UNSIGNED_INT, VERTEX_BYTES as i32, 12);

            let sbo = gl.create_buffer()?;
            gl.bind_buffer(glow::ARRAY_BUFFER, Some(sbo));
            gl.buffer_data_u8_slice(glow::ARRAY_BUFFER, &segments, glow::STATIC_DRAW);
            // Two arrays over the one buffer, since WebGL2 cannot start an
            // instanced draw at an instance other than the first.
            let segment_vao = |first: usize| -> Result<glow::VertexArray, String> {
                let vao = gl.create_vertex_array()?;
                gl.bind_vertex_array(Some(vao));
                let base = (first * SEGMENT_BYTES) as i32;
                let stride = SEGMENT_BYTES as i32;
                for (loc, size, offset) in [(0, 2, 0), (1, 2, 8), (2, 1, 16), (4, 1, 24), (5, 1, 28), (6, 1, 32)] {
                    gl.enable_vertex_attrib_array(loc);
                    gl.vertex_attrib_pointer_f32(loc, size, glow::FLOAT, false, stride, base + offset);
                    gl.vertex_attrib_divisor(loc, 1);
                }
                for (loc, offset) in [(3, 20), (7, 36)] {
                    gl.enable_vertex_attrib_array(loc);
                    gl.vertex_attrib_pointer_i32(loc, 1, glow::UNSIGNED_INT, stride, base + offset);
                    gl.vertex_attrib_divisor(loc, 1);
                }
                Ok(vao)
            };
            let line_vao = segment_vao(0)?;
            let point_vao = segment_vao(line_count)?;
            gl.bind_vertex_array(None);
            Ok(GpuMesh {
                frame: mesh.frame,
                fill_vao,
                line_vao,
                point_vao,
                buffers: [vbo, ebo, sbo],
                fill_count: mesh.fills.len() as i32,
                line_count: line_count as i32,
                point_count: point_count as i32,
                bytes: vertices.len() + indices.len() + segments.len(),
            })
        }
    }

    /// Uploads a raster band and the mesh it is drawn over. A categorical
    /// band samples its nearest pixel, since classes cannot be blended; a
    /// continuous one blends its neighbours where the GPU can filter float
    /// textures and the band has no `nodata` value to blend into them.
    pub fn upload_raster(&self, gl: &Context, mesh: &RasterMesh, raster: &Raster) -> Result<GpuRaster, String> {
        let gl = &gl.raw;
        let (w, h) = (raster.width() as i32, raster.height() as i32);
        let (internal, format, ty, data, kind, nodata, linear) = match raster.band() {
            Band::Categorical(v) => (glow::R8, glow::RED, glow::UNSIGNED_BYTE, Cow::Borrowed(v), 1, None, false),
            Band::Continuous { values, nodata } => {
                (glow::R32F, glow::RED, glow::FLOAT, Cow::Owned(f32_bytes(values)), 2, nodata, self.float_linear && nodata.is_none())
            }
            Band::Rgba(v) => (glow::RGBA8, glow::RGBA, glow::UNSIGNED_BYTE, Cow::Borrowed(v), 0, None, true),
        };
        // SAFETY: the texture data is exactly `w * h` pixels of
        // `format`/`ty` (checked by `Raster::new`), read with an unpack
        // alignment of 1 so rows need no padding.
        let texture = unsafe { texture(gl, internal, w, h, format, ty, &data, linear)? };
        raster_mesh(gl, mesh, texture, kind, nodata, data.len())
    }

    /// Uploads an RGBA raster from a browser's `ImageBitmap`, as
    /// [`Renderer::upload_raster`] uploads a [`Band::Rgba`] band, but with
    /// the browser copying the bitmap to the texture itself: its pixels
    /// never pass through wasm, nor through the main thread's memory.
    ///
    /// The bitmap's pixels are taken as they are, since WebGL ignores its
    /// `UNPACK_` settings for a bitmap: create it with `premultiplyAlpha:
    /// "none"` and `colorSpaceConversion: "none"` for the pixels a decoder
    /// reading the image's bytes would give. An error if the bitmap is
    /// closed or the browser refuses it. Browsers only.
    #[cfg(all(target_family = "wasm", not(target_os = "emscripten")))]
    pub fn upload_raster_bitmap(&self, gl: &Context, mesh: &RasterMesh, bitmap: &web_sys::ImageBitmap) -> Result<GpuRaster, String> {
        let (w, h) = (bitmap.width() as usize, bitmap.height() as usize);
        // A closed bitmap has no size, and WebGL would only warn of it.
        if w == 0 || h == 0 {
            return Err("the image bitmap is closed or empty".to_string());
        }
        let raw = &gl.raw;
        // SAFETY: a texture of its own, bound on the browser's context that
        // `raw` wraps, which the bitmap then fills.
        let texture = unsafe {
            let texture = raw.create_texture()?;
            raw.bind_texture(glow::TEXTURE_2D, Some(texture));
            let filled = gl.web.tex_image_2d_with_u32_and_u32_and_image_bitmap(glow::TEXTURE_2D, 0, glow::RGBA8 as i32, glow::RGBA, glow::UNSIGNED_BYTE, bitmap);
            if let Err(e) = filled {
                raw.delete_texture(texture);
                return Err(format!("the browser refused the image bitmap: {e:?}"));
            }
            sample(raw, true);
            texture
        };
        raster_mesh(raw, mesh, texture, 0, None, w * h * 4)
    }

    /// Uploads `palette`, drawing any of its classes' looks not drawn yet.
    /// The classes whose looks can't be drawn at all are
    /// [`GpuPalette::undrawn`].
    pub fn palette(&self, gl: &Context, palette: &Palette) -> Result<GpuPalette, String> {
        let gl = &gl.raw;
        let (rows, looks, undrawn) = self.looks(palette);
        self.upload_looks(gl)?;
        // SAFETY: a texture of its own, filled from a local of 256 x 8 texels.
        let texture = unsafe { texture(gl, glow::RGBA32F, CLASSES as i32, PALETTE_ROWS, glow::RGBA, glow::FLOAT, &palette_texels(palette, &rows), false)? };
        Ok(GpuPalette { texture, patterns: patterns(palette, &rows), looks, undrawn })
    }

    /// Restyles: rewrites `gpu` from `palette`, drawing any of its classes'
    /// looks not drawn yet. No tile is touched. Should the looks' textures
    /// fail to upload, the classes with new looks draw no marker until a
    /// later restyle uploads them. The classes whose looks can't be drawn
    /// at all are [`GpuPalette::undrawn`].
    pub fn update_palette(&self, gl: &Context, gpu: &mut GpuPalette, palette: &Palette) {
        let gl = &gl.raw;
        let (rows, looks, undrawn) = self.looks(palette);
        gpu.patterns = patterns(palette, &rows);
        gpu.undrawn = undrawn;
        // Held before the last palette's holds go, so a look both draw is
        // kept.
        gpu.looks = looks;
        let _ = self.upload_looks(gl);
        let texels = palette_texels(palette, &rows);
        // SAFETY: rewrites the whole of the palette's own texture, at the
        // size it was made with, from a local.
        unsafe {
            gl.bind_texture(glow::TEXTURE_2D, Some(gpu.texture));
            gl.pixel_store_i32(glow::UNPACK_ALIGNMENT, 1);
            gl.tex_sub_image_2d(glow::TEXTURE_2D, 0, 0, 0, CLASSES as i32, PALETTE_ROWS, glow::RGBA, glow::FLOAT, glow::PixelUnpackData::Slice(Some(&texels)));
        }
    }

    /// Uploads the symbols every draw and pick takes markers from, in place
    /// of the last ones set; a renderer starts with none. Call it after
    /// adding or removing symbols. No palette or tile is touched: palettes
    /// name symbols by id.
    pub fn set_symbols(&mut self, gl: &Context, symbols: &Symbols) -> Result<(), String> {
        let gl = &gl.raw;
        let new = GpuSymbols::new(gl, symbols)?;
        self.looks.get_mut().resymbol(&self.symbols.vectors, &new.vectors);
        std::mem::replace(&mut self.symbols, new).free(gl);
        self.upload_looks(gl)
    }

    /// The GPU memory the symbols last set hold, and the looks drawn from
    /// them.
    pub fn symbols_bytes(&self) -> usize {
        self.symbols.bytes + self.drawn.borrow().bytes
    }

    /// Each class's looks as `palette_texels` takes them, its marker's and
    /// its pattern's, each id + 1 or 0 for none, drawing those not drawn
    /// yet, a hold on each, and the classes whose looks draw nothing, with
    /// why. First drops the looks no palette holds, if they are most of
    /// them.
    fn looks(&self, palette: &Palette) -> ClassLooks {
        self.looks.borrow_mut().palette(&self.symbols.vectors, palette)
    }

    /// Uploads what changed in the looks since: only the images added and
    /// the table, where nothing moved, or else the whole atlas.
    fn upload_looks(&self, gl: &glow::Context) -> Result<(), String> {
        let mut looks = self.looks.borrow_mut();
        let mut drawn = self.drawn.borrow_mut();
        let done = match std::mem::take(&mut looks.changed) {
            Changed::Nothing => Ok(()),
            Changed::Added(ids) if drawn.side == looks.atlas.atlas_side() => drawn.add(gl, &looks, &ids),
            _ => GpuLooks::new(gl, &looks).map(|new| std::mem::replace(&mut *drawn, new).free(gl)),
        };
        if done.is_err() {
            looks.changed = Changed::All;
        }
        done
    }

    /// Uploads feature flags: `flags[i]` belongs to feature id `first + i`,
    /// each bit a state of its own. A span too long for a texture is an
    /// error.
    pub fn state(&self, gl: &Context, first: u32, flags: &[u8]) -> Result<GpuState, String> {
        let gl = &gl.raw;
        let texels = state_texels(flags);
        let rows = texels.len() / STATE_ROW;
        // SAFETY: an integer query, then a texture of its own, filled from
        // a local of `STATE_ROW * rows` single-byte texels.
        unsafe {
            let limit = gl.get_parameter_i32(glow::MAX_TEXTURE_SIZE) as usize;
            if rows > limit {
                return Err(format!("flags for {} features need {rows} rows, past the texture limit of {limit}", flags.len()));
            }
            let texture = texture(gl, glow::R8UI, STATE_ROW as i32, rows as i32, glow::RED_INTEGER, glow::UNSIGNED_BYTE, &texels, false)?;
            Ok(GpuState { texture, first, count: flags.len() as u32, bytes: texels.len() })
        }
    }

    /// Changes features' states: rewrites `gpu` from `flags`, as long as the
    /// flags it was made with. No tile is touched.
    pub fn update_state(&self, gl: &Context, gpu: &GpuState, flags: &[u8]) -> Result<(), String> {
        let gl = &gl.raw;
        if flags.len() != gpu.count as usize {
            return Err(format!("{} flags for a state of {} features", flags.len(), gpu.count));
        }
        let texels = state_texels(flags);
        let rows = (texels.len() / STATE_ROW) as i32;
        // SAFETY: rewrites the whole of the state's own texture, at the size
        // it was made with, since the length is the same, from a local.
        unsafe {
            gl.bind_texture(glow::TEXTURE_2D, Some(gpu.texture));
            gl.pixel_store_i32(glow::UNPACK_ALIGNMENT, 1);
            gl.tex_sub_image_2d(glow::TEXTURE_2D, 0, 0, 0, STATE_ROW as i32, rows, glow::RED_INTEGER, glow::UNSIGNED_BYTE, glow::PixelUnpackData::Slice(Some(&texels)));
        }
        Ok(())
    }

    pub fn colormap(&self, gl: &Context, colormap: &Colormap) -> Result<GpuColormap, String> {
        let gl = &gl.raw;
        let texels: Vec<u8> = colormap.entries.iter().flatten().copied().collect();
        // SAFETY: a texture of its own, filled from a local of 256 texels.
        // Linear, so a continuous ramp is smooth between entries; a
        // categorical lookup reads exact entries by `texelFetch`.
        let texture = unsafe { texture(gl, glow::RGBA8, 256, 1, glow::RGBA, glow::UNSIGNED_BYTE, &texels, true)? };
        Ok(GpuColormap { texture, domain: colormap.domain })
    }

    /// Starts a frame on the bound framebuffer: sets the viewport to the
    /// camera's, clears to `background`, and sets the blending and stencil
    /// state every draw relies on. Needs a stencil buffer; without one,
    /// overlapping tiles draw over each other.
    pub fn begin_frame(&self, gl: &Context, camera: &Camera, background: [f32; 4]) {
        let gl = &gl.raw;
        let [w, h] = camera.size_px;
        let [r, g, b, a] = background;
        // SAFETY: global state and a clear, on the caller's context.
        unsafe {
            gl.viewport(0, 0, w as i32, h as i32);
            gl.clear_color(r, g, b, a);
            gl.stencil_mask(0xff);
            gl.clear_stencil(0);
            gl.clear(glow::COLOR_BUFFER_BIT | glow::STENCIL_BUFFER_BIT);
            gl.disable(glow::DEPTH_TEST);
            gl.disable(glow::CULL_FACE);
            gl.enable(glow::BLEND);
            gl.blend_func_separate(glow::SRC_ALPHA, glow::ONE_MINUS_SRC_ALPHA, glow::ONE, glow::ONE_MINUS_SRC_ALPHA);
            gl.enable(glow::STENCIL_TEST);
        }
    }

    /// Starts a layer: every pixel is unclaimed again, so this layer's tiles
    /// draw over the last layer's.
    pub fn begin_layer(&self, gl: &Context) {
        let gl = &gl.raw;
        // SAFETY: a stencil clear on the bound framebuffer.
        unsafe {
            gl.stencil_mask(0xff);
            gl.clear(glow::STENCIL_BUFFER_BIT);
        }
    }

    /// Draws `mesh` where `camera` puts it, styled by `palette`: fills, then
    /// lines, then points as dots or markers, all within the pixels the tile
    /// claims.
    pub fn draw(&self, gl: &Context, mesh: &GpuMesh, camera: &Camera, palette: &GpuPalette) {
        let gl = &gl.raw;
        self.draw_mesh(gl, mesh, camera, palette, Mode::Screen);
    }

    /// Draws only the features of `mesh` whose flags in `state` share a bit
    /// with `mask`, styled by `palette`, as [`Renderer::draw`] draws: start
    /// a layer for it and it lands over the layers before.
    pub fn draw_state(&self, gl: &Context, mesh: &GpuMesh, camera: &Camera, palette: &GpuPalette, state: &GpuState, mask: u8) {
        let gl = &gl.raw;
        self.draw_mesh(gl, mesh, camera, palette, Mode::State(StateTest::new(state, mask)));
    }

    /// Draws a raster tile through `colormap` at `opacity`, within the
    /// pixels its mesh claims.
    pub fn draw_raster(&self, gl: &Context, raster: &GpuRaster, camera: &Camera, colormap: &GpuColormap, opacity: f32) {
        let gl = &gl.raw;
        let matrix = camera.matrix(&raster.frame);
        let footprint = |gl: &glow::Context| {
            // SAFETY: draws the raster's own triangles from its own array.
            unsafe { gl.draw_elements(glow::TRIANGLES, raster.index_count, glow::UNSIGNED_INT, 0) }
        };
        // SAFETY: binds the raster's own array and textures to this
        // renderer's program, and draws within its own index buffer.
        unsafe {
            gl.bind_vertex_array(Some(raster.vao));
            self.claim(gl, &matrix, &IDENTITY, 1.0, footprint);
            let p = &self.raster;
            gl.use_program(Some(p.program));
            gl.uniform_matrix_4_f32_slice(p.u("u_matrix"), false, &matrix);
            gl.uniform_matrix_4_f32_slice(p.u("u_post"), false, &IDENTITY);
            gl.active_texture(glow::TEXTURE0);
            gl.bind_texture(glow::TEXTURE_2D, Some(raster.texture));
            gl.active_texture(glow::TEXTURE1);
            gl.bind_texture(glow::TEXTURE_2D, Some(colormap.texture));
            gl.active_texture(glow::TEXTURE0);
            gl.uniform_1_i32(p.u("u_kind"), raster.kind);
            gl.uniform_2_f32(p.u("u_domain"), colormap.domain[0], colormap.domain[1]);
            gl.uniform_1_f32(p.u("u_opacity"), opacity);
            gl.uniform_1_i32(p.u("u_has_nodata"), raster.nodata.is_some() as i32);
            gl.uniform_1_f32(p.u("u_nodata"), raster.nodata.unwrap_or(0.0));
            gl.stencil_func(glow::EQUAL, 2, 0xff);
            gl.stencil_op(glow::KEEP, glow::KEEP, glow::KEEP);
            footprint(gl);
            gl.bind_vertex_array(Some(raster.vao));
            self.settle(gl, &matrix, &IDENTITY, 1.0, footprint);
            gl.bind_vertex_array(None);
        }
    }

    fn draw_mesh(&self, gl: &glow::Context, mesh: &GpuMesh, camera: &Camera, palette: &GpuPalette, mode: Mode) {
        let matrix = camera.matrix(&mesh.frame);
        let post = mode.post();
        // One pixel of the tile's own square, in its local units: the claim
        // grows by it so neighbours' claims overlap rather than leave a seam.
        let grow = 1.0 + (camera.units_per_px / mesh.frame.half_span) as f32;
        let square = |gl: &glow::Context| {
            // SAFETY: draws the four vertices of the renderer's own square.
            unsafe { gl.draw_arrays(glow::TRIANGLE_STRIP, 0, 4) }
        };
        let state = mode.state();
        let (fill, line, marker) = match mode {
            Mode::Screen | Mode::State(_) => (&self.fill, &self.line, &self.marker),
            Mode::Pick { .. } => (&self.fill_pick, &self.line_pick, &self.marker_pick),
        };
        let state_uniforms = |gl: &glow::Context, p: &Program| {
            // SAFETY: sets uniforms of the program the caller bound.
            unsafe {
                gl.uniform_1_i32(p.u("u_state_test"), state.is_some() as i32);
                if let Some(StateTest { first, count, mask, .. }) = state {
                    gl.uniform_1_u32(p.u("u_state_first"), first);
                    gl.uniform_1_u32(p.u("u_state_count"), count);
                    gl.uniform_1_u32(p.u("u_state_mask"), mask);
                }
            }
        };
        // SAFETY: binds this renderer's programs and the mesh's own arrays,
        // and draws index and instance ranges that lie inside its buffers.
        unsafe {
            gl.bind_vertex_array(Some(self.square_vao));
            self.claim(gl, &matrix, &post, grow, square);
            gl.stencil_func(glow::EQUAL, 2, 0xff);
            gl.stencil_op(glow::KEEP, glow::KEEP, glow::KEEP);
            gl.active_texture(glow::TEXTURE1);
            gl.bind_texture(glow::TEXTURE_2D, Some(state.map_or(self.no_state, |s| s.texture)));
            gl.active_texture(glow::TEXTURE2);
            gl.bind_texture(glow::TEXTURE_2D, Some(self.symbols.table));
            gl.active_texture(glow::TEXTURE3);
            gl.bind_texture(glow::TEXTURE_2D, Some(self.symbols.atlas));
            let drawn = self.drawn.borrow();
            gl.active_texture(glow::TEXTURE4);
            gl.bind_texture(glow::TEXTURE_2D, Some(drawn.table));
            gl.active_texture(glow::TEXTURE5);
            gl.bind_texture(glow::TEXTURE_2D, Some(drawn.atlas));
            gl.active_texture(glow::TEXTURE0);
            gl.bind_texture(glow::TEXTURE_2D, Some(palette.texture));

            // Held pixels a screen pixel, and the weight; 1 and 0 unheld.
            let held = Hold::active(self.hold);
            let hold = held.map_or([1.0, 0.0], |(units_per_px, weight)| [(camera.units_per_px / units_per_px) as f32, weight]);
            gl.use_program(Some(fill.program));
            gl.uniform_matrix_4_f32_slice(fill.u("u_matrix"), false, &matrix);
            gl.uniform_matrix_4_f32_slice(fill.u("u_post"), false, &post);
            state_uniforms(gl, fill);
            match mode {
                Mode::Pick { layer, .. } => gl.uniform_1_u32(fill.u("u_layer"), layer),
                Mode::Screen | Mode::State(_) => {
                    // The block must have a buffer whether or not a class
                    // reads it.
                    gl.bind_buffer_base(glow::UNIFORM_BUFFER, PHASES_BINDING, Some(self.phases));
                    // Picking ignores patterns: a fill picks wherever it
                    // covers.
                    if !palette.patterns.is_empty() {
                        gl.uniform_2_f32(fill.u("u_viewport"), camera.size_px[0] as f32, camera.size_px[1] as f32);
                        let (s, c) = camera.bearing.sin_cos();
                        gl.uniform_2_f32(fill.u("u_turn"), c as f32, s as f32);
                        gl.uniform_2_f32(fill.u("u_hold"), hold[0], hold[1]);
                        let phases = self.pattern_phases(palette, camera, held.map(|(units_per_px, _)| units_per_px));
                        let mut written = self.phases_written.borrow_mut();
                        if **written != phases {
                            gl.bind_buffer(glow::UNIFORM_BUFFER, Some(self.phases));
                            gl.buffer_sub_data_u8_slice(glow::UNIFORM_BUFFER, 0, &f32_bytes(&phases));
                            **written = phases;
                        }
                    }
                }
            }
            gl.bind_vertex_array(Some(mesh.fill_vao));
            gl.draw_elements(glow::TRIANGLES, mesh.fill_count, glow::UNSIGNED_INT, 0);

            gl.use_program(Some(line.program));
            gl.uniform_matrix_4_f32_slice(line.u("u_matrix"), false, &matrix);
            gl.uniform_matrix_4_f32_slice(line.u("u_post"), false, &post);
            gl.uniform_2_f32(line.u("u_viewport"), camera.size_px[0] as f32, camera.size_px[1] as f32);
            state_uniforms(gl, line);
            let min_half = match mode {
                Mode::Screen | Mode::State(_) => 0.0,
                Mode::Pick { layer, min_half, .. } => {
                    gl.uniform_1_u32(line.u("u_layer"), layer);
                    min_half
                }
            };
            gl.uniform_1_f32(line.u("u_min_half"), min_half);
            gl.uniform_1_f32(line.u("u_unit_px"), (mesh.frame.half_span / camera.units_per_px) as f32);
            let held_units_per_px = held.map_or(camera.units_per_px, |(units_per_px, _)| units_per_px);
            gl.uniform_1_f32(line.u("u_held_unit_px"), (mesh.frame.half_span / held_units_per_px) as f32);
            gl.uniform_2_f32(line.u("u_hold"), hold[0], hold[1]);
            if mesh.line_count > 0 {
                gl.bind_vertex_array(Some(mesh.line_vao));
                gl.draw_arrays_instanced(glow::TRIANGLE_STRIP, 0, 4, mesh.line_count);
            }

            if mesh.point_count > 0 {
                gl.use_program(Some(marker.program));
                gl.uniform_matrix_4_f32_slice(marker.u("u_matrix"), false, &matrix);
                gl.uniform_matrix_4_f32_slice(marker.u("u_post"), false, &post);
                gl.uniform_2_f32(marker.u("u_viewport"), camera.size_px[0] as f32, camera.size_px[1] as f32);
                gl.uniform_1_f32(marker.u("u_min_half"), min_half);
                state_uniforms(gl, marker);
                if let Mode::Pick { layer, .. } = mode {
                    gl.uniform_1_u32(marker.u("u_layer"), layer);
                }
                gl.bind_vertex_array(Some(mesh.point_vao));
                gl.draw_arrays_instanced(glow::TRIANGLE_STRIP, 0, 4, mesh.point_count);
            }

            gl.bind_vertex_array(Some(self.square_vao));
            self.settle(gl, &matrix, &post, grow, square);
            gl.bind_vertex_array(None);
        }
    }

    /// Where the camera's centre lies in each patterned class's repeat, as
    /// `FILL_FS`'s `Phases` block takes it ([`phases`]), held at
    /// `held_units_per_px` if given.
    fn pattern_phases(&self, palette: &GpuPalette, camera: &Camera, held_units_per_px: Option<f64>) -> [f32; 4 * CLASSES] {
        let looks = self.looks.borrow();
        let cells = palette.patterns.iter().filter_map(|&(class, pattern, look)| {
            // A vector pattern repeats its look's image, drawn at the repeat.
            let cell = match look {
                Some(look) => looks.size(look).map(|size| size.map(f64::from)),
                None => pattern.cell(self.symbols.sizes.get(pattern.symbol.0 as usize).copied().unwrap_or_default().map(f64::from)),
            };
            cell.map(|cell| (class, cell))
        });
        phases(cells, camera, held_units_per_px)
    }

    /// Draws patterns and dashes as at the scale `hold` names, blended in by
    /// its weight, until set again; `None`, as a renderer starts, draws
    /// them unheld. A zoom gesture sets the scale it starts at for each
    /// frame it lasts, then fades the weight to 0 or sets `None`: the
    /// patterns and dashes zoom with the map, then settle to their sizes in
    /// pixels. Unheld, a pattern keeps its size on screen, and a zoom slides
    /// it over the map by the change in scale times its pixels from the
    /// map's origin, as a dash by that times its pixels along its line.
    /// Picking and the SVG writer take no hold.
    pub fn set_hold(&mut self, hold: Option<Hold>) {
        self.hold = hold;
    }

    /// Marks the unclaimed pixels `footprint` covers as this tile's
    /// (stencil 0 -> 2), writing no colour. The footprint's array is bound.
    ///
    /// The test passes where the low bit is clear -- 0, or 2, which no pixel
    /// holds between tiles -- and writes the reference, 2.
    unsafe fn claim(&self, gl: &glow::Context, matrix: &[f32; 16], post: &[f32; 16], grow: f32, footprint: impl Fn(&glow::Context)) {
        // SAFETY: state changes and a draw with this renderer's program, on
        // the array the caller bound.
        unsafe {
            self.footprint_pass(gl, matrix, post, grow);
            gl.stencil_func(glow::EQUAL, 2, 0x01);
            gl.stencil_op(glow::KEEP, glow::KEEP, glow::REPLACE);
            footprint(gl);
            gl.color_mask(true, true, true, true);
        }
    }

    /// Marks this tile's claimed pixels as settled (-> 1), so no later tile
    /// draws there. Inside the footprint every pixel is 2 or already 1, so
    /// writing 1 throughout is exact.
    unsafe fn settle(&self, gl: &glow::Context, matrix: &[f32; 16], post: &[f32; 16], grow: f32, footprint: impl Fn(&glow::Context)) {
        // SAFETY: as for `claim`.
        unsafe {
            self.footprint_pass(gl, matrix, post, grow);
            gl.stencil_func(glow::ALWAYS, 1, 0xff);
            gl.stencil_op(glow::KEEP, glow::KEEP, glow::REPLACE);
            footprint(gl);
            gl.color_mask(true, true, true, true);
        }
    }

    unsafe fn footprint_pass(&self, gl: &glow::Context, matrix: &[f32; 16], post: &[f32; 16], grow: f32) {
        let p = &self.stencil;
        // SAFETY: binds this renderer's own program and sets its uniforms.
        unsafe {
            gl.color_mask(false, false, false, false);
            gl.stencil_mask(0xff);
            gl.use_program(Some(p.program));
            gl.uniform_matrix_4_f32_slice(p.u("u_matrix"), false, matrix);
            gl.uniform_matrix_4_f32_slice(p.u("u_post"), false, post);
            gl.uniform_1_f32(p.u("u_grow"), grow);
        }
    }

    /// Frees the shaders and the shared square.
    pub fn free(self, gl: &Context) {
        let gl = &gl.raw;
        // SAFETY: deletes objects this renderer created and alone refers to.
        unsafe {
            for p in [self.fill, self.fill_pick, self.line, self.line_pick, self.marker, self.marker_pick, self.raster, self.stencil] {
                gl.delete_program(p.program);
            }
            gl.delete_texture(self.no_state);
            self.symbols.free(gl);
            self.drawn.into_inner().free(gl);
            gl.delete_vertex_array(self.square_vao);
            gl.delete_buffer(self.square_vbo);
            gl.delete_buffer(self.phases);
        }
    }
}

/// ID-buffer picking (`../plans/rendering.org` § HIT-TESTING): the tiles
/// are drawn again into a one-pixel integer framebuffer, each fragment
/// writing its layer and feature id, and the pixel is read back.
///
/// The camera's view is mapped so that the one pixel asked about fills the
/// framebuffer, which keeps the picker's memory at sixteen bytes whatever
/// the viewport. The line expansion happens in the full viewport's pixels
/// first, so what picks is exactly what draws; draw order and stencil claims
/// are the same as on screen, so the feature on top wins.
///
/// A pick can follow a feature state ([`Picker::draw_state`]), as a screen
/// draw does. A fill picks wherever it covers, even where its class's fill
/// is transparent, and a polygon drawn only by its outline picks inside; a
/// line or point picks only where its class gives it a width or size. So
/// an embedder leaves out, or draws through a state, a feature that shouldn't
/// pick. Rasters are not picked, and do not hide the features beneath
/// them from a pick. Reading back stalls the GPU pipeline, which is free for a click but
/// wants throttling for hover.
pub struct Picker {
    framebuffer: glow::Framebuffer,
    renderbuffers: [glow::Renderbuffer; 2],
    post: [f32; 16],
    min_half: f32,
}

impl Picker {
    pub fn new(gl: &Context) -> Result<Picker, String> {
        let gl = &gl.raw;
        // SAFETY: creates a framebuffer and renderbuffers of its own and
        // checks the result is complete before it is used.
        unsafe {
            let framebuffer = gl.create_framebuffer()?;
            gl.bind_framebuffer(glow::FRAMEBUFFER, Some(framebuffer));
            let color = gl.create_renderbuffer()?;
            gl.bind_renderbuffer(glow::RENDERBUFFER, Some(color));
            gl.renderbuffer_storage(glow::RENDERBUFFER, glow::RGBA32UI, 1, 1);
            gl.framebuffer_renderbuffer(glow::FRAMEBUFFER, glow::COLOR_ATTACHMENT0, glow::RENDERBUFFER, Some(color));
            let stencil = gl.create_renderbuffer()?;
            gl.bind_renderbuffer(glow::RENDERBUFFER, Some(stencil));
            gl.renderbuffer_storage(glow::RENDERBUFFER, glow::DEPTH24_STENCIL8, 1, 1);
            gl.framebuffer_renderbuffer(glow::FRAMEBUFFER, glow::DEPTH_STENCIL_ATTACHMENT, glow::RENDERBUFFER, Some(stencil));
            let status = gl.check_framebuffer_status(glow::FRAMEBUFFER);
            gl.bind_framebuffer(glow::FRAMEBUFFER, None);
            gl.bind_renderbuffer(glow::RENDERBUFFER, None);
            if status != glow::FRAMEBUFFER_COMPLETE {
                return Err(format!("pick framebuffer incomplete: 0x{status:x}"));
            }
            Ok(Picker { framebuffer, renderbuffers: [color, stencil], post: IDENTITY, min_half: 0.0 })
        }
    }

    /// Starts a pick of the pixel at screen position `px` in `camera`'s view.
    /// Lines and points narrower than `tolerance_px` pick as if that wide,
    /// so a hairline can still be clicked. Binds the pick framebuffer until
    /// [`Picker::finish`].
    pub fn begin(&mut self, gl: &Context, camera: &Camera, px: [f64; 2], tolerance_px: f32) {
        let gl = &gl.raw;
        let [w, h] = [camera.size_px[0] as f64, camera.size_px[1] as f64];
        // The pixel's centre in clip space, then a map from clip space that
        // puts it at the centre and one pixel across the whole target.
        let cx = 2.0 * (px[0].floor() + 0.5) / w - 1.0;
        let cy = 1.0 - 2.0 * (px[1].floor() + 0.5) / h;
        self.post = [w as f32, 0.0, 0.0, 0.0, 0.0, h as f32, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, (-cx * w) as f32, (-cy * h) as f32, 0.0, 1.0];
        self.min_half = tolerance_px / 2.0;
        // SAFETY: binds and clears the picker's own framebuffer.
        unsafe {
            gl.bind_framebuffer(glow::FRAMEBUFFER, Some(self.framebuffer));
            gl.viewport(0, 0, 1, 1);
            gl.disable(glow::BLEND);
            gl.enable(glow::STENCIL_TEST);
            gl.stencil_mask(0xff);
            gl.clear_buffer_u32_slice(glow::COLOR, 0, &[0, 0, 0, 0]);
            gl.clear_buffer_depth_stencil(glow::DEPTH_STENCIL, 0, 1.0, 0);
        }
    }

    /// Starts a layer, as [`Renderer::begin_layer`] does on screen.
    pub fn begin_layer(&self, gl: &Context) {
        let gl = &gl.raw;
        // SAFETY: a stencil clear on the picker's framebuffer.
        unsafe { gl.clear_buffer_depth_stencil(glow::DEPTH_STENCIL, 0, 1.0, 0) }
    }

    /// Draws `mesh` for picking, as `layer`. Call in the order the screen
    /// draws.
    pub fn draw(&self, gl: &Context, renderer: &Renderer, mesh: &GpuMesh, camera: &Camera, palette: &GpuPalette, layer: u32) {
        let gl = &gl.raw;
        renderer.draw_mesh(gl, mesh, camera, palette, Mode::Pick { post: self.post, layer, min_half: self.min_half, state: None });
    }

    /// Draws for picking only the features of `mesh` whose flags in `state`
    /// share a bit with `mask`, as [`Renderer::draw_state`] draws them. The
    /// rest pick nothing, so what lies beneath them is picked instead: given
    /// the state and mask the screen drew a layer with, a pick sees exactly
    /// what is on screen.
    #[allow(clippy::too_many_arguments)]
    pub fn draw_state(&self, gl: &Context, renderer: &Renderer, mesh: &GpuMesh, camera: &Camera, palette: &GpuPalette, layer: u32, state: &GpuState, mask: u8) {
        let gl = &gl.raw;
        let state = Some(StateTest::new(state, mask));
        renderer.draw_mesh(gl, mesh, camera, palette, Mode::Pick { post: self.post, layer, min_half: self.min_half, state });
    }

    /// Reads the pixel back and rebinds the default framebuffer. `None` if
    /// nothing was drawn there. The next frame's [`Renderer::begin_frame`]
    /// restores the viewport and blending.
    pub fn finish(&self, gl: &Context) -> Option<Pick> {
        let gl = &gl.raw;
        let mut texel = [0u8; 16];
        // SAFETY: reads one RGBA32UI texel of the picker's own framebuffer
        // into a buffer of exactly that size.
        unsafe {
            gl.read_pixels(0, 0, 1, 1, glow::RGBA_INTEGER, glow::UNSIGNED_INT, glow::PixelPackData::Slice(Some(&mut texel)));
            gl.bind_framebuffer(glow::FRAMEBUFFER, None);
        }
        let word = |i: usize| u32::from_ne_bytes(texel[i * 4..i * 4 + 4].try_into().unwrap());
        (word(2) == 1).then(|| Pick { layer: word(0), feature: word(1) })
    }

    pub fn free(self, gl: &Context) {
        let gl = &gl.raw;
        // SAFETY: deletes the picker's own objects.
        unsafe {
            gl.delete_framebuffer(self.framebuffer);
            for r in self.renderbuffers {
                gl.delete_renderbuffer(r);
            }
        }
    }
}

/// Each program's vertex and fragment shader, by their place in
/// `Renderer::compile`'s sources, in the order of `Renderer`'s fields. A
/// draw program's screen and pick programs share its vertex shader, which
/// on the parallel path makes the programs ready about a tenth sooner
/// (`plans/performance.org` § START-UP 2).
const PROGRAMS: [(usize, usize); 8] = [(0, 1), (0, 2), (3, 4), (3, 5), (6, 7), (6, 8), (9, 10), (11, 12)];

/// A [`Renderer`]'s shaders compiling ([`Renderer::compile`]). Finish it,
/// or free it if the renderer is no longer wanted.
pub struct Compiling {
    shaders: Vec<glow::Shader>,
    programs: Vec<glow::Program>,
    parallel: bool,
    /// How many programs, in order, the driver has said are done.
    done: Cell<usize>,
}

impl Compiling {
    /// Compiles every shader and links every program, asking nothing of
    /// them: each question would wait for the driver. On an error, what
    /// was made so far is in `self`, to free.
    unsafe fn start(&mut self, gl: &glow::Context, sources: &[(u32, String)]) -> Result<(), String> {
        // SAFETY: plain GL object creation, on objects made here.
        unsafe {
            for (kind, source) in sources {
                let shader = gl.create_shader(*kind)?;
                self.shaders.push(shader);
                gl.shader_source(shader, source);
                gl.compile_shader(shader);
            }
            for (vs, fs) in PROGRAMS {
                let program = gl.create_program()?;
                self.programs.push(program);
                gl.attach_shader(program, self.shaders[vs]);
                gl.attach_shader(program, self.shaders[fs]);
                gl.link_program(program);
            }
        }
        Ok(())
    }

    /// Whether the driver is done with every program, so that
    /// [`Compiling::finish`] won't wait. Asks only about those not yet done.
    pub fn ready(&self, gl: &Context) -> bool {
        if !self.parallel {
            return true;
        }
        let gl = &gl.raw;
        while let Some(&program) = self.programs.get(self.done.get()) {
            // SAFETY: a query of the extension `compile` found, on a program
            // of this compile's own.
            if !unsafe { gl.get_program_completion_status(program) } {
                return false;
            }
            self.done.set(self.done.get() + 1);
        }
        true
    }

    /// The renderer, once its programs are linked, waiting for any not
    /// yet done; or the first compile or link error.
    pub fn finish(self, gl: &Context) -> Result<Renderer, String> {
        let raw = &gl.raw;
        // SAFETY: status queries on this compile's own objects.
        let error = unsafe {
            self.programs.iter().zip(PROGRAMS).find_map(|(&program, (vs, fs))| {
                if raw.get_program_link_status(program) {
                    return None;
                }
                let failed = [vs, fs].into_iter().find(|&i| !raw.get_shader_compile_status(self.shaders[i]));
                Some(failed.map_or_else(|| raw.get_program_info_log(program), |i| raw.get_shader_info_log(self.shaders[i])))
            })
        };
        if let Some(e) = error {
            self.free(gl);
            return Err(e);
        }
        // SAFETY: detaches and deletes this compile's own shaders, which the
        // linked programs no longer need.
        unsafe {
            for (&program, (vs, fs)) in self.programs.iter().zip(PROGRAMS) {
                raw.detach_shader(program, self.shaders[vs]);
                raw.detach_shader(program, self.shaders[fs]);
            }
            for &shader in &self.shaders {
                raw.delete_shader(shader);
            }
        }
        #[rustfmt::skip]
        let fill_u = &["u_matrix", "u_post", "u_palette", "u_table", "u_atlas", "u_looks", "u_drawn", "u_viewport", "u_turn", "u_hold", "u_layer", "u_state_test", "u_state", "u_state_first", "u_state_count", "u_state_mask"][..];
        #[rustfmt::skip]
        let line_u = &["u_matrix", "u_post", "u_viewport", "u_palette", "u_min_half", "u_unit_px", "u_held_unit_px", "u_hold", "u_layer", "u_state_test", "u_state", "u_state_first", "u_state_count", "u_state_mask"][..];
        #[rustfmt::skip]
        let marker_u = &["u_matrix", "u_post", "u_viewport", "u_palette", "u_table", "u_looks", "u_atlas", "u_drawn", "u_min_half", "u_layer", "u_state_test", "u_state", "u_state_first", "u_state_count", "u_state_mask"][..];
        let raster_u = &["u_matrix", "u_post", "u_band", "u_ramp", "u_kind", "u_domain", "u_opacity", "u_has_nodata", "u_nodata"][..];
        let stencil_u = &["u_matrix", "u_post", "u_grow"][..];
        let uniforms = [fill_u, fill_u, line_u, line_u, marker_u, marker_u, raster_u, stencil_u];
        let [fill, fill_pick, line, line_pick, marker, marker_pick, raster, stencil] = std::array::from_fn(|i| program(raw, self.programs[i], uniforms[i]));
        let renderer = Renderer {
            fill,
            fill_pick,
            line,
            line_pick,
            marker,
            marker_pick,
            raster,
            stencil,
            // SAFETY: a texture of its own, filled from a local of one texel.
            no_state: unsafe { texture(raw, glow::R8UI, 1, 1, glow::RED_INTEGER, glow::UNSIGNED_BYTE, &[0], false)? },
            // SAFETY: creates and fills a buffer and array of its own; the
            // slice outlives the copy.
            square_vao: unsafe { raw.create_vertex_array()? },
            square_vbo: unsafe { raw.create_buffer()? },
            // Desktop GL filters float textures linearly; WebGL2 only with
            // the extension (which glow enables when it is offered).
            float_linear: !raw.version().is_embedded || raw.supported_extensions().contains("OES_texture_float_linear"),
            symbols: GpuSymbols::new(raw, &Symbols::new())?,
            looks: RefCell::new(Looks::default()),
            drawn: RefCell::new(GpuLooks::new(raw, &Looks::default())?),
            // SAFETY: creates a buffer of its own, sized below.
            phases: unsafe { raw.create_buffer()? },
            phases_written: RefCell::new(Box::new([f32::NAN; 4 * CLASSES])),
            hold: None,
        };
        let square: [f32; 8] = [-1.0, -1.0, 1.0, -1.0, -1.0, 1.0, 1.0, 1.0];
        // SAFETY: binds the square's own objects and copies from a local.
        unsafe {
            raw.bind_vertex_array(Some(renderer.square_vao));
            raw.bind_buffer(glow::ARRAY_BUFFER, Some(renderer.square_vbo));
            raw.buffer_data_u8_slice(glow::ARRAY_BUFFER, &f32_bytes(&square), glow::STATIC_DRAW);
            raw.enable_vertex_attrib_array(0);
            raw.vertex_attrib_pointer_f32(0, 2, glow::FLOAT, false, 8, 0);
            raw.bind_vertex_array(None);
            raw.bind_buffer(glow::UNIFORM_BUFFER, Some(renderer.phases));
            raw.buffer_data_size(glow::UNIFORM_BUFFER, (16 * CLASSES) as i32, glow::DYNAMIC_DRAW);
            raw.bind_buffer(glow::UNIFORM_BUFFER, None);
        }
        Ok(renderer)
    }

    /// Frees the shaders and programs, compiled or not.
    pub fn free(self, gl: &Context) {
        let gl = &gl.raw;
        // SAFETY: deletes this compile's own objects.
        unsafe {
            for program in self.programs {
                gl.delete_program(program);
            }
            for shader in self.shaders {
                gl.delete_shader(shader);
            }
        }
    }
}

/// A linked program's uniforms, and its samplers set to their units.
fn program(gl: &glow::Context, program: glow::Program, uniforms: &[&'static str]) -> Program {
    // SAFETY: queries and uniforms on a linked program.
    unsafe {
        // A uniform the compiler optimised away has no location; setting it
        // through `None` is a no-op.
        let uniforms: HashMap<_, _> = uniforms.iter().filter_map(|&n| gl.get_uniform_location(program, n).map(|l| (n, l))).collect();
        gl.use_program(Some(program));
        for (name, unit) in SAMPLERS {
            gl.uniform_1_i32(uniforms.get(name), unit);
        }
        if let Some(block) = gl.get_uniform_block_index(program, "Phases") {
            gl.uniform_block_binding(program, block, PHASES_BINDING);
        }
        gl.use_program(None);
        Program { program, uniforms }
    }
}

/// A raster's mesh uploaded and drawn with `texture`, which holds
/// `texture_bytes` of a band of `kind`, as `RASTER_FS` takes it.
fn raster_mesh(gl: &glow::Context, mesh: &RasterMesh, texture: glow::Texture, kind: i32, nodata: Option<f32>, texture_bytes: usize) -> Result<GpuRaster, String> {
    let vertices = f32_bytes(&mesh.vertices);
    let indices = u32_bytes(&mesh.triangles);
    // SAFETY: as for `Renderer::upload`: objects of its own, filled from
    // locals that outlive the copies, with attribute layouts that match.
    unsafe {
        let vao = gl.create_vertex_array()?;
        gl.bind_vertex_array(Some(vao));
        let vbo = gl.create_buffer()?;
        gl.bind_buffer(glow::ARRAY_BUFFER, Some(vbo));
        gl.buffer_data_u8_slice(glow::ARRAY_BUFFER, &vertices, glow::STATIC_DRAW);
        let ebo = gl.create_buffer()?;
        gl.bind_buffer(glow::ELEMENT_ARRAY_BUFFER, Some(ebo));
        gl.buffer_data_u8_slice(glow::ELEMENT_ARRAY_BUFFER, &indices, glow::STATIC_DRAW);
        gl.enable_vertex_attrib_array(0);
        gl.vertex_attrib_pointer_f32(0, 2, glow::FLOAT, false, 16, 0);
        gl.enable_vertex_attrib_array(1);
        gl.vertex_attrib_pointer_f32(1, 2, glow::FLOAT, false, 16, 8);
        gl.bind_vertex_array(None);
        Ok(GpuRaster {
            frame: mesh.frame,
            vao,
            buffers: [vbo, ebo],
            texture,
            index_count: mesh.triangles.len() as i32,
            kind,
            nodata,
            bytes: vertices.len() + indices.len() + texture_bytes,
        })
    }
}

/// A 2D texture of `w` x `h` texels, clamped at its edges.
///
/// # Safety
/// `data` must hold exactly `w * h` texels of `format` and `ty`.
#[allow(clippy::too_many_arguments)]
unsafe fn texture(gl: &glow::Context, internal: u32, w: i32, h: i32, format: u32, ty: u32, data: &[u8], linear: bool) -> Result<glow::Texture, String> {
    // SAFETY: a texture of its own, filled per the caller's guarantee.
    unsafe {
        let texture = gl.create_texture()?;
        gl.bind_texture(glow::TEXTURE_2D, Some(texture));
        gl.pixel_store_i32(glow::UNPACK_ALIGNMENT, 1);
        gl.tex_image_2d(glow::TEXTURE_2D, 0, internal as i32, w, h, 0, format, ty, glow::PixelUnpackData::Slice(Some(data)));
        sample(gl, linear);
        Ok(texture)
    }
}

/// Sets the bound 2D texture's filter, linear or nearest, and clamps it at
/// its edges.
fn sample(gl: &glow::Context, linear: bool) {
    let filter = if linear { glow::LINEAR } else { glow::NEAREST } as i32;
    // SAFETY: parameters of the texture the caller bound.
    unsafe {
        gl.tex_parameter_i32(glow::TEXTURE_2D, glow::TEXTURE_MIN_FILTER, filter);
        gl.tex_parameter_i32(glow::TEXTURE_2D, glow::TEXTURE_MAG_FILTER, filter);
        gl.tex_parameter_i32(glow::TEXTURE_2D, glow::TEXTURE_WRAP_S, glow::CLAMP_TO_EDGE as i32);
        gl.tex_parameter_i32(glow::TEXTURE_2D, glow::TEXTURE_WRAP_T, glow::CLAMP_TO_EDGE as i32);
    }
}

/// A state texture's texels: `flags`, padded with zeros to whole rows, and
/// at least one row.
fn state_texels(flags: &[u8]) -> Vec<u8> {
    let mut texels = flags.to_vec();
    texels.resize(flags.len().div_ceil(STATE_ROW).max(1) * STATE_ROW, 0);
    texels
}

/// The palette's texels, a row each of:
///
/// 0. fill colours,
/// 1. line colours,
/// 2. (line width, point size, 0, 0),
/// 3. markers: (symbol, rotation in degrees, 1 against the map or 0 the
///    screen, 0),
/// 4. and 5. dash lengths, four each, 0 past the dash's count,
/// 6. patterns: (symbol, repeat, dash phase, dash count),
/// 7. looks: `looks`, a texel a class, (marker's look, pattern's look, 0,
///    0).
///
/// A symbol is its id + 1, and a look too, so 0 is none and a default style
/// is all zeros; an `f32` holds every id exactly.
fn palette_texels(palette: &Palette, looks: &[[f32; 4]]) -> Vec<u8> {
    let mut texels = Vec::with_capacity(PALETTE_ROWS as usize * CLASSES * 16);
    for row in 0..PALETTE_ROWS as usize {
        for (s, look) in palette.styles().iter().zip(looks) {
            put_f32s(&mut texels, &if row == 7 { *look } else { palette_texel(s, row) });
        }
    }
    texels
}

/// One class's texel in `row` of the palette.
fn palette_texel(s: &Style, row: usize) -> [f32; 4] {
    let symbol = |id: SymbolId| id.0 as f32 + 1.0;
    let mut lengths = [0.0; DASH_LENGTHS];
    if let Some(d) = s.dash {
        lengths[..d.lengths().len()].copy_from_slice(d.lengths());
    }
    match row {
        0 => s.fill,
        1 => s.line,
        2 => [s.line_width, s.point_size, 0.0, 0.0],
        3 => s.marker.map_or([0.0; 4], |m| [symbol(m.symbol), m.rotation, (m.align == Align::Map) as u8 as f32, 0.0]),
        4 | 5 => std::array::from_fn(|i| lengths[(row - 4) * 4 + i]),
        _ => {
            let (id, repeat) = s.pattern.map_or((0.0, 0.0), |p| (symbol(p.symbol), p.repeat));
            let (phase, count) = s.dash.map_or((0.0, 0.0), |d| (d.phase, d.lengths().len() as f32));
            [id, repeat, phase, count]
        }
    }
}

/// The classes of `palette` with a pattern, and the look of each vector
/// one, from its row of `looks`.
fn patterns(palette: &Palette, looks: &[[f32; 4]]) -> Vec<(u8, Pattern, Option<usize>)> {
    let look = |class: usize| (looks[class][1] > 0.0).then(|| looks[class][1] as usize - 1);
    palette.styles().iter().enumerate().filter_map(|(class, s)| s.pattern.map(|p| (class as u8, p, look(class)))).collect()
}

/// The symbol table's rows and texels: id `n` at column `2 * (n % 256)` of
/// row `n / 256`, as (x, y, width, height) in atlas pixels, then (anchor x,
/// anchor y, kind, 0), the kind 0 for colour and 1 for a mask. A vector
/// symbol has no image in the atlas, a palette's looks drawing it, so its
/// first texel is all zeros and its kind 2. An id not held is all zeros, so
/// has no width. As many rows as the highest id held needs, and at least
/// one.
fn symbol_table_texels(symbols: &Symbols) -> (usize, Vec<u8>) {
    let rows = symbols.iter().last().map_or(1, |(id, _, _)| id.0 as usize / SYMBOL_ROW + 1);
    let mut texels = vec![0.0f32; rows * SYMBOL_ROW * 8];
    for (id, symbol, r) in symbols.iter() {
        let (rect, kind) = match r {
            Some(r) => ([r.x, r.y, r.width, r.height].map(|v| v as f32), (symbol.kind == Kind::Mask) as u8 as f32),
            None => ([0.0; 4], 2.0),
        };
        let at = id.0 as usize * 8;
        texels[at..at + 8].copy_from_slice(&[rect[0], rect[1], rect[2], rect[3], symbol.anchor[0], symbol.anchor[1], kind, 0.0]);
    }
    (rows, f32_bytes(&texels))
}

/// Each class's place in its repeat, as `FILL_FS`'s `Phases` block takes
/// it, a `vec4` a class: the pixels east and north of the corner of the
/// repeat that holds the camera's centre, unheld and then at
/// `held_units_per_px` (0 without), for each class and repeat `cells`
/// gives; 0 for a class that draws no pattern.
fn phases(cells: impl Iterator<Item = (u8, [f64; 2])>, camera: &Camera, held_units_per_px: Option<f64>) -> [f32; 4 * CLASSES] {
    let mut phases = [0.0; 4 * CLASSES];
    let held = held_units_per_px.map(|units_per_px| Camera { units_per_px, ..*camera });
    for (class, cell) in cells {
        let [x, y] = pattern_phase(camera, cell);
        let [hx, hy] = held.map_or([0.0; 2], |held| pattern_phase(&held, cell));
        phases[4 * class as usize..][..4].copy_from_slice(&[x as f32, y as f32, hx as f32, hy as f32]);
    }
    phases
}

fn f32_bytes(v: &[f32]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(4 * v.len());
    put_f32s(&mut bytes, v);
    bytes
}

fn u32_bytes(v: &[u32]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(4 * v.len());
    for i in v {
        bytes.extend_from_slice(&i.to_ne_bytes());
    }
    bytes
}

/// Appends `v`'s bytes to `bytes`, with no allocation of its own, as
/// packing a mesh does for every vertex and segment.
fn put_f32s(bytes: &mut Vec<u8>, v: &[f32]) {
    for f in v {
        bytes.extend_from_slice(&f.to_ne_bytes());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn texel(texels: &[u8], width: usize, x: usize, y: usize) -> [f32; 4] {
        let at = (y * width + x) * 16;
        std::array::from_fn(|i| f32::from_ne_bytes(texels[at + i * 4..at + i * 4 + 4].try_into().unwrap()))
    }

    #[test]
    fn palette_texels_hold_a_row_each() {
        let mut symbols = Symbols::new();
        let pin = symbols.add(crate::Symbol::new(1, 1, vec![0; 4]).unwrap()).unwrap();
        let hatch = symbols.add(crate::Symbol::new(1, 1, vec![0; 4]).unwrap()).unwrap();
        let mut palette = Palette::new();
        let s = Style {
            fill: [0.1, 0.2, 0.3, 0.4],
            line_width: 2.0,
            point_size: 6.0,
            marker: Some(crate::Marker { rotation: 45.0, align: Align::Map, ..crate::Marker::new(pin) }),
            dash: crate::Dash::new(&[4.0, 2.0, 0.0, 2.0, 1.0], 3.0),
            pattern: Some(crate::Pattern::new(hatch, 12.0)),
            ..Style::default()
        };
        palette.set(9, s);
        let mut looks = vec![[0.0; 4]; CLASSES];
        looks[9] = [3.0, 5.0, 0.0, 0.0];
        let texels = palette_texels(&palette, &looks);
        assert_eq!(texels.len(), CLASSES * PALETTE_ROWS as usize * 16);
        let at = |row| texel(&texels, CLASSES, 9, row);
        assert_eq!(at(0), [0.1, 0.2, 0.3, 0.4]);
        assert_eq!(at(2), [2.0, 6.0, 0.0, 0.0]);
        assert_eq!(at(3), [1.0, 45.0, 1.0, 0.0]);
        assert_eq!(at(4), [4.0, 2.0, 0.0, 2.0]);
        assert_eq!(at(5), [1.0, 0.0, 0.0, 0.0]);
        assert_eq!(at(6), [2.0, 12.0, 3.0, 5.0]);
        assert_eq!(at(7), [3.0, 5.0, 0.0, 0.0]);
        // A default style is all zeros: no marker, no dash, no pattern.
        assert!((0..PALETTE_ROWS as usize).all(|row| texel(&texels, CLASSES, 8, row) == [0.0; 4]));
    }

    #[test]
    fn the_symbol_table_grows_by_rows_of_256_ids() {
        let mut symbols = Symbols::new();
        assert_eq!(symbol_table_texels(&symbols).0, 1);
        let mut first = crate::Symbol::new(3, 5, vec![0; 60]).unwrap();
        first.anchor = [0.5, 1.0];
        first.kind = Kind::Mask;
        let first = symbols.add(first).unwrap();
        for _ in 0..SYMBOL_ROW {
            let id = symbols.add(crate::Symbol::new(1, 1, vec![0; 4]).unwrap()).unwrap();
            symbols.remove(id);
        }
        let last = symbols.add(crate::Symbol::new(1, 1, vec![0; 4]).unwrap()).unwrap();
        assert_eq!(last.0 as usize, SYMBOL_ROW + 1);
        let (rows, texels) = symbol_table_texels(&symbols);
        assert_eq!((rows, texels.len()), (2, 2 * SYMBOL_ROW * 2 * 16));
        let r = symbols.rect(first).unwrap();
        assert_eq!(texel(&texels, 2 * SYMBOL_ROW, 0, 0), [r.x as f32, r.y as f32, 3.0, 5.0]);
        assert_eq!(texel(&texels, 2 * SYMBOL_ROW, 1, 0), [0.5, 1.0, 1.0, 0.0]);
        // A removed id has no width; the last sits in row 1, column 2.
        assert_eq!(texel(&texels, 2 * SYMBOL_ROW, 2, 0), [0.0; 4]);
        assert_eq!(texel(&texels, 2 * SYMBOL_ROW, 2, 1)[2], 1.0);
    }

    #[test]
    fn a_vector_symbol_is_kind_2_with_no_rectangle() {
        let mut symbols = Symbols::new();
        let mut pin = vector("M0 0 H24 V12 Z", [24.0, 12.0]);
        pin.anchor = [0.5, 1.0];
        symbols.add(pin).unwrap();
        let (_, texels) = symbol_table_texels(&symbols);
        assert_eq!(texel(&texels, 2 * SYMBOL_ROW, 0, 0), [0.0; 4]);
        assert_eq!(texel(&texels, 2 * SYMBOL_ROW, 1, 0), [0.5, 1.0, 2.0, 0.0]);
    }

    fn vector(d: &str, [w, h]: [f64; 2]) -> Symbol {
        let part = crate::symbol::Part::path(d).unwrap();
        Symbol::from_vector(crate::symbol::Vector::new([0.0, 0.0, w, h], vec![part]).unwrap())
    }

    /// A square and a triangle, by ids 0 and 1, as `GpuSymbols` keeps them.
    fn vectors() -> BTreeMap<SymbolId, Symbol> {
        BTreeMap::from([(SymbolId(0), vector("M0 0 H10 V10 H0 Z", [10.0, 10.0])), (SymbolId(1), vector("M0 10 L5 0 L10 10 Z", [10.0, 10.0]))])
    }

    /// The look of `symbol` into a square box of `side`, in a red fill.
    fn key(symbol: u16, side: u32) -> LookKey {
        look_key(SymbolId(symbol), [side, side], &Style { fill: [1.0, 0.0, 0.0, 1.0], ..Style::default() })
    }

    /// The look of `key`, a marker's of its box's side.
    fn get(looks: &mut Looks, vectors: &BTreeMap<SymbolId, Symbol>, key: LookKey) -> (usize, Arc<()>) {
        looks.get(vectors, key, key.1[0] as f32, true)
    }

    /// Where look `id`'s image lies, and the image.
    fn image(looks: &Looks, id: usize) -> Option<(crate::symbol::Rect, Vec<u8>)> {
        let image = *looks.looks[id].as_ref()?.image.as_ref().ok()?;
        Some((looks.atlas.rect(image)?, looks.atlas.get(image)?.pixels().to_vec()))
    }

    #[test]
    fn a_look_is_drawn_once_and_kept_while_held() {
        let (vectors, mut looks) = (vectors(), Looks::default());
        let (a, hold_a) = get(&mut looks, &vectors, key(0, 12));
        let (b, _hold_b) = get(&mut looks, &vectors, key(1, 12));
        assert_eq!((a, b, looks.atlas.len()), (0, 1, 2));
        assert_eq!(image(&looks, a).unwrap().0.width, 12);
        // Asked again, held or not, it is the same look, not drawn again.
        looks.changed = Changed::Nothing;
        let (again, _) = get(&mut looks, &vectors, key(0, 12));
        drop(hold_a);
        let (revived, _hold) = get(&mut looks, &vectors, key(0, 12));
        assert_eq!((again, revived, looks.atlas.len(), &looks.changed), (a, a, 2, &Changed::Nothing));
        // A fill's alpha fades the drawn image, so it draws the same look.
        let faded = look_key(SymbolId(0), [12, 12], &Style { fill: [1.0, 0.0, 0.0, 0.3], ..Style::default() });
        assert_eq!(faded, key(0, 12));
        // A symbol not held draws nothing, under an id of its own.
        let (none, _hold_none) = get(&mut looks, &vectors, key(7, 12));
        assert_eq!((none, image(&looks, none)), (2, None));
        assert_eq!(looks.error(none), Some("symbol 7 is not in the symbols last set"));
    }

    #[test]
    fn sizes_that_round_to_one_box_draw_one_look() {
        let (vectors, mut looks) = (vectors(), Looks::default());
        let square = &vectors[&SymbolId(0)];
        let red = Style { fill: [1.0, 0.0, 0.0, 1.0], ..Style::default() };
        let mut ask = |size: f32| {
            let boxed = look_box(square, size, true).unwrap();
            looks.get(&vectors, look_key(SymbolId(0), boxed, &red), size, true)
        };
        let (a, _hold_a) = ask(12.0);
        let (b, _hold_b) = ask(12.3);
        let (c, _hold_c) = ask(11.6);
        let (d, _hold_d) = ask(12.6);
        assert_eq!((a, b, c, d), (0, 0, 0, 1));
        assert_eq!(image(&looks, a).unwrap().0.width, 12);
        assert_eq!(image(&looks, d).unwrap().0.width, 13);
        // The look shared is the image every one of its sizes draws.
        for size in [12.0, 12.3, 11.6] {
            let drawn = square.rasterize(size, 1.0, [1.0, 0.0, 0.0, 1.0], [0.0; 4]).unwrap();
            let held = looks.atlas.get(looks.looks[a].as_ref().unwrap().image.clone().unwrap()).unwrap();
            assert_eq!(held.pixels(), drawn.pixels());
        }
    }

    #[test]
    fn large_markers_are_drawn_a_step_up_and_patterns_at_their_box() {
        let wide = vector("M0 0 H20 V10 H0 Z", [20.0, 10.0]);
        // Up to 64 pixels, a marker is drawn at its own box.
        assert_eq!(look_box(&wide, 12.3, true), Ok([12, 6]));
        assert_eq!(look_box(&wide, 64.4, true), Ok([64, 32]));
        // Past it, at the next of 16 steps an octave: 100 is between
        // 64 x 2^(10/16), 98.7, and 64 x 2^(11/16), 103.3.
        assert_eq!(look_box(&wide, 64.6, true), Ok([67, 33]));
        assert_eq!(look_box(&wide, 100.0, true), Ok([103, 52]));
        assert_eq!(look_box(&wide, 103.0, true), Ok([103, 52]));
        assert_eq!(look_box(&wide, 128.0, true), Ok([128, 64]));
        // Never scaled down by more than a step.
        for size in (65..2048).map(|s| s as f32 + 0.5) {
            let [w, _] = look_box(&wide, size, true).unwrap();
            assert!(w as f32 >= size - 0.5 && (w as f32) < size * 1.045 + 0.5, "{size} {w}");
        }
        // Its own box where the step up is past the atlas, and an error
        // where that is.
        assert_eq!(look_box(&wide, 2048.4, true), Ok([2048, 1024]));
        assert!(look_box(&wide, 2049.0, true).unwrap_err().contains("can't fit an atlas"));
        // A pattern repeats its look a texel a pixel: always its own box.
        assert_eq!(look_box(&wide, 100.0, false), Ok([100, 50]));
        // MARKER_VS scales the looks past the same length.
        assert_eq!(LOOK_EXACT_PX, 64.0);
        assert!(MARKER_VS.contains("bool exact = kind == 2 && max(rect.z, rect.w) <= 64.0;"));
    }

    #[test]
    fn looks_added_in_place_upload_alone_and_a_repack_uploads_all() {
        let (vectors, mut looks) = (vectors(), Looks::default());
        let (a, _hold_a) = get(&mut looks, &vectors, key(0, 12));
        let (b, _hold_b) = get(&mut looks, &vectors, key(1, 12));
        assert_eq!(looks.changed, Changed::Added(vec![a, b]));
        // A look with no image is added too, for its row of the table.
        let (none, _hold_none) = get(&mut looks, &vectors, key(7, 12));
        assert_eq!(looks.changed, Changed::Added(vec![a, b, none]));
        // Too large for the 64-pixel atlas: packed again, larger.
        looks.changed = Changed::Nothing;
        let side = looks.atlas.atlas_side();
        let (big, _hold_big) = get(&mut looks, &vectors, key(0, 60));
        assert!(looks.atlas.atlas_side() > side);
        assert_eq!(looks.changed, Changed::All);
        assert_eq!(image(&looks, big).unwrap().0.width, 60);
        // A tidy that drops looks makes the atlas again.
        looks.changed = Changed::Nothing;
        for side in 13..18 {
            get(&mut looks, &vectors, key(0, side));
        }
        looks.tidy();
        assert_eq!(looks.changed, Changed::All);
    }

    #[test]
    fn a_look_that_cant_fit_names_its_class() {
        let (vectors, mut looks) = (vectors(), Looks::default());
        let square = SymbolId(0);
        let mut palette = Palette::new();
        let fill = [1.0, 0.0, 0.0, 1.0];
        palette.set(1, Style { fill, point_size: 12.0, marker: Some(crate::Marker::new(square)), ..Style::default() });
        palette.set(3, Style { fill, point_size: 5000.0, marker: Some(crate::Marker::new(square)), ..Style::default() });
        palette.set(4, Style { fill, pattern: Some(crate::Pattern::new(square, 3000.0)), ..Style::default() });
        // A box the atlas takes, but not with its padding.
        palette.set(5, Style { fill, point_size: 2048.0, marker: Some(crate::Marker::new(square)), ..Style::default() });
        let (rows, _held, undrawn) = looks.palette(&vectors, &palette);
        assert_eq!(undrawn.iter().map(|u| u.0).collect::<Vec<_>>(), vec![3, 4, 5]);
        assert!(undrawn[0].1.starts_with("marker: a vector symbol drawn at 5000 x 5000 pixels can't fit"), "{undrawn:?}");
        assert!(undrawn[1].1.starts_with("pattern: a vector symbol drawn at 3000 x 3000 pixels"), "{undrawn:?}");
        assert!(undrawn[2].1.starts_with("marker: a symbol of 2048 x 2048 pixels can't fit"), "{undrawn:?}");
        // The drawn class keeps its look; the others draw nothing.
        assert!(rows[1][0] > 0.0 && image(&looks, rows[1][0] as usize - 1).is_some());
        assert_eq!((rows[3], rows[4][1]), ([0.0; 4], 0.0));
        assert_eq!(image(&looks, rows[5][0] as usize - 1), None);
    }

    #[test]
    fn looks_no_palette_holds_go_once_they_are_most() {
        let (vectors, mut looks) = (vectors(), Looks::default());
        let (kept, hold) = get(&mut looks, &vectors, key(0, 12));
        let drawn = image(&looks, kept).unwrap().1;
        for side in [13, 14, 15] {
            get(&mut looks, &vectors, key(0, side));
        }
        // One held of four: the other three go, and their ids come back.
        looks.tidy();
        assert_eq!((looks.looks.len(), looks.atlas.len(), looks.keys.len()), (1, 1, 1));
        assert_eq!(image(&looks, kept).unwrap().1, drawn);
        let (next, _hold_next) = get(&mut looks, &vectors, key(1, 20));
        assert_eq!(next, 1);
        // Half unheld is not most.
        get(&mut looks, &vectors, key(1, 21));
        looks.tidy();
        assert_eq!(looks.looks.iter().flatten().count(), 3);
        drop(hold);
    }

    #[test]
    fn setting_symbols_draws_again_the_looks_whose_symbol_changed() {
        let (old, mut looks) = (vectors(), Looks::default());
        let (square, _hold_square) = get(&mut looks, &old, key(0, 12));
        let (triangle, _hold_triangle) = get(&mut looks, &old, key(1, 12));
        let (later, _hold_later) = get(&mut looks, &old, key(2, 12));
        let before = image(&looks, triangle).unwrap().1;
        // The square's symbol unchanged, the triangle's a narrower one, a
        // symbol under the third's id at last.
        let mut new = old.clone();
        new.insert(SymbolId(1), vector("M0 10 L5 0 L10 10 Z", [10.0, 20.0]));
        new.insert(SymbolId(2), vector("M0 0 H10 V10 H0 Z", [10.0, 10.0]));
        looks.changed = Changed::Nothing;
        looks.resymbol(&old, &new);
        assert_eq!(looks.changed, Changed::All);
        assert_eq!(image(&looks, square).unwrap().0.width, 12);
        let (rect, after) = image(&looks, triangle).unwrap();
        assert_eq!((rect.width, rect.height), (6, 12));
        assert_ne!(after, before);
        assert_eq!(image(&looks, later).unwrap().0.width, 12);
        // A symbol gone draws nothing, its look kept.
        let mut gone = new.clone();
        gone.remove(&SymbolId(0));
        looks.resymbol(&new, &gone);
        assert_eq!(image(&looks, square), None);
        assert_eq!(get(&mut looks, &gone, key(0, 12)).0, square);
    }

    #[test]
    fn state_texels_fill_whole_rows() {
        assert_eq!(state_texels(&[]).len(), STATE_ROW);
        assert_eq!(state_texels(&[1; STATE_ROW]).len(), STATE_ROW);
        let texels = state_texels(&[7; STATE_ROW + 1]);
        assert_eq!(texels.len(), 2 * STATE_ROW);
        assert_eq!((texels[STATE_ROW], texels[STATE_ROW + 1]), (7, 0));
    }

    // Two patterned classes, one a vector look's whole pixels, one a
    // raster symbol's repeat, and a camera far from the origin at about
    // zoom 10, turned.
    const CELLS: [(u8, [f64; 2]); 2] = [(3, [24.0, 24.0]), (200, [30.0, 15.0])];

    fn far_camera() -> Camera {
        let mut camera = Camera::new([-7_912_345.6, 5_212_345.4], 152.87, [800, 600]);
        camera.bearing = 0.4;
        camera
    }

    /// `FILL_FS`'s place in the repeat, in its pixels, for the fragment at
    /// window pixel `px` (Y down), from a class's `vec4` of the `Phases`
    /// block: unheld, or held at `ratio` held pixels a screen pixel.
    fn place(phases: &[f32], camera: &Camera, px: [f64; 2], held: Option<f64>) -> [f64; 2] {
        let scale = held.unwrap_or(1.0);
        let v = [(px[0] - camera.size_px[0] as f64 / 2.0) * scale, (camera.size_px[1] as f64 / 2.0 - px[1]) * scale];
        let (s, c) = camera.bearing.sin_cos();
        let phase = if held.is_some() { &phases[2..4] } else { &phases[..2] };
        [phase[0] as f64 + c * v[0] + s * v[1], phase[1] as f64 + c * v[1] - s * v[0]]
    }

    #[test]
    fn unheld_phases_are_as_before_the_hold() {
        let camera = far_camera();
        let phases = phases(CELLS.into_iter(), &camera, None);
        for (class, cell) in CELLS {
            let [x, y] = pattern_phase(&camera, cell);
            assert_eq!(phases[4 * class as usize..][..4], [x as f32, y as f32, 0.0, 0.0]);
        }
        let drawn = CELLS.map(|(class, _)| 4 * class as usize);
        assert!(phases.iter().enumerate().all(|(i, &v)| drawn.contains(&(i / 4 * 4)) || v == 0.0));
        // No hold, a hold of weight 0 and one whose fields were set out of
        // range all draw unheld.
        assert_eq!(Hold::active(None), None);
        assert_eq!(Hold::active(Hold::new(10.0, 0.0)), None);
        assert_eq!(Hold::active(Hold::new(10.0, -2.0)), None);
        let mut bad = Hold::new(10.0, 1.0).unwrap();
        bad.units_per_px = f64::NAN;
        assert_eq!(Hold::active(Some(bad)), None);
        bad.units_per_px = 10.0;
        bad.weight = f32::NAN;
        assert_eq!(Hold::active(Some(bad)), None);
        assert_eq!(Hold::active(Hold::new(10.0, 3.0)), Some((10.0, 1.0)));
        for (units_per_px, weight) in [(0.0, 1.0), (-1.0, 1.0), (f64::INFINITY, 1.0), (1.0, f32::NAN), (1.0, f32::INFINITY)] {
            assert_eq!(Hold::new(units_per_px, weight), None);
        }
    }

    #[test]
    fn a_hold_at_the_cameras_scale_draws_as_unheld() {
        // The places held at the camera's own scale are the unheld ones bit
        // for bit, at one held pixel a screen pixel, so the first frame of
        // a gesture draws as the one before it.
        let camera = far_camera();
        let phases = phases(CELLS.into_iter(), &camera, Some(camera.units_per_px));
        for (class, _) in CELLS {
            let v = &phases[4 * class as usize..][..4];
            assert_eq!([v[0].to_bits(), v[1].to_bits()], [v[2].to_bits(), v[3].to_bits()]);
        }
        assert_eq!((camera.units_per_px / camera.units_per_px) as f32, 1.0);
    }

    #[test]
    fn a_held_pattern_follows_the_map_through_a_zoom() {
        let start = far_camera();
        let held_at = start.units_per_px;
        // Map points over the first view, each in the repeat at the held
        // scale, reduced in `f64` from the map's origin.
        let points: Vec<[f64; 2]> = (0..5).flat_map(|i| (0..4).map(move |j| start.screen_to_map([40.0 + 180.0 * i as f64, 30.0 + 170.0 * j as f64]))).collect();
        let wrap = |v: f64, cell: f64| {
            let f = v.rem_euclid(cell);
            f.min(cell - f)
        };
        // A wheel gesture: 1% steps in about a point off the centre, then
        // out past the start, panning on the way.
        let mut camera = start;
        let unheld = |camera: &Camera, cell: [f64; 2], m: [f64; 2]| place(&phases([(0, cell)].into_iter(), camera, None)[..4], camera, camera.map_to_screen(m), None)[0];
        let mut slid: f64 = 0.0;
        for step in 0..120 {
            if step == 60 {
                camera.pan_px([37.0, -23.0]);
            }
            camera.zoom_about([230.0, 410.0], if step < 80 { 1.01 } else { 1.0 / 1.02 });
            let ratio = camera.units_per_px / held_at;
            let phases = phases(CELLS.into_iter(), &camera, Some(held_at));
            for (class, cell) in CELLS {
                let phases = &phases[4 * class as usize..][..4];
                for &m in &points {
                    let px = camera.map_to_screen(m);
                    let q = place(phases, &camera, px, Some(ratio));
                    for i in 0..2 {
                        // Y north, as the phase's.
                        let want = if i == 0 { m[0] } else { m[1] } / held_at;
                        let off = wrap(q[i] - want, cell[i]);
                        assert!(off < 2e-3, "step {step}: class {class}'s held place off by {off} px");
                    }
                    // Unheld, the same point's place in its repeat slides.
                    slid = slid.max(wrap(unheld(&camera, cell, m) - unheld(&start, cell, m), cell[0]));
                }
            }
        }
        assert!(slid > 5.0, "unheld, the pattern slid at most {slid} px");
    }
}
