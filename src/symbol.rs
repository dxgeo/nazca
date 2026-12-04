//! Images a style draws with: markers at points and pattern fills
//! (`../plans/custom-symbols.org`). Standard library only, so the SVG writer
//! and a GPU backend agree on every symbol's id without a GPU in the room.
//!
//! A [`Symbol`] is an image the embedder hands in, RGBA8 with straight
//! alpha. Nazca reads no files: an embedder rasterizes its icons itself, at
//! the device's pixel ratio or more, and says so in the symbol's scale. A
//! symbol has no size of its own; the style gives it one.
//!
//! With the `symbols` feature, `Symbol::from_svg` rasterizes an icon's SVG
//! markup with `resvg` instead, and keeps `usvg`'s rewrite of it, which the
//! SVG writer writes in place of the pixels. Pixels and markup come from one
//! parsed tree, so they can't disagree. That rewrite is the only markup a
//! symbol carries (`../plans/custom-symbols.org` § OPEN QUESTIONS 8):
//!
//! - *It is one `<svg>` root of a known size*, with no prolog, no `<style>`,
//!   no scripts and no external references; an `<image>` it embeds is a data
//!   URL, and one naming a file or a URL is dropped, so nazca still reads no
//!   files. Text is dropped too: the feature has no fonts.
//! - *Its ids are prefixed by a hash of it*, so two icons that each define
//!   `id="a"` keep their own gradients and clips in one document.
//! - *A mask's `currentColor` is white*, so it masks the same in a viewer
//!   that reads masks by luminance as in one that reads `mask-type: alpha`.
//!   A colour symbol's is black, a browser's default.
//!
//! A vector symbol ([`Symbol::from_vector`], [`vector`]) is shapes rather
//! than pixels, so it stays sharp at any size; it is held under the same ids
//! and takes no atlas space. With the `symbols` feature,
//! `Symbol::vector_from_svg` reads one from SVG markup that holds only
//! paths with solid fills and round strokes. Like a pixel symbol within its image, it draws
//! within its box.
//!
//! [`Symbols`] holds them by [`SymbolId`] and packs the pixel symbols into
//! one atlas, in shelves:
//!
//! - *Each image has 4 transparent pixels of padding, and each slot starts
//!   on a multiple of 4*, so a GPU's mipmaps up to level 2 (an aligned 4 x 4
//!   block a texel) never average two symbols together. A symbol drawn at a
//!   quarter of its pixels divided by its scale or larger is smooth; drawn
//!   smaller it can shimmer, and the embedder adds it again at a smaller
//!   size.
//! - *The atlas is premultiplied*, so filtering a colour edge beside a
//!   transparent pixel doesn't darken it. Each [`Symbol`] keeps its bytes as
//!   handed in, for repacking and for the SVG writer.
//! - *The atlas is at most [`ATLAS_MAX`] square*, the largest texture WebGL2
//!   promises. An image that can't fit is an error.
//! - *An id is never reused*, so a stale palette can't draw whatever took a
//!   removed symbol's place. Every [`Symbols::add`] takes one, a symbol
//!   added again at another size included, and after 65,536 adds to one
//!   [`Symbols`] an add is an error. Removing a symbol frees its space at the
//!   next repack, which an add that doesn't fit makes.

use std::collections::BTreeMap;

mod coverage;
pub mod vector;
#[cfg(feature = "symbols")]
mod vector_svg;
pub use vector::{Facet, FillRule, Geometry, Paint, Part, Vector};

/// The largest atlas side, in pixels: WebGL2's guaranteed texture size.
pub const ATLAS_MAX: u32 = 2048;
/// Transparent pixels around each image in the atlas, and the alignment of
/// each slot. A GPU's mipmaps stop at level log2(`PADDING`).
pub const PADDING: u32 = 4;
/// The smallest atlas side, so a few small symbols don't repack at every add.
const ATLAS_MIN: u32 = 64;

/// A symbol's name in a [`Symbols`] and a [`crate::Palette`]. Never reused
/// within one [`Symbols`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SymbolId(pub(crate) u16);

/// How a symbol is coloured. `#[non_exhaustive]`, so a kind added
/// later breaks no one: a `match` on it keeps a `_` arm.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Kind {
    /// Drawn as it is. The alpha of the class's `fill` multiplies its alpha,
    /// so fading a class's fill fades its markers too.
    #[default]
    Colour,
    /// Only its alpha is used, tinted by the class's `fill`: one hatch or one
    /// pin serves every colour a palette gives it.
    Mask,
    /// Shapes, each in its own paint ([`Paint`]). As for a colour symbol,
    /// the alpha of the class's `fill` multiplies its alpha, every part's
    /// alike. A symbol made by [`Symbol::from_vector`] has this kind and no
    /// other.
    Vector,
}

/// An image a style draws: RGBA8, straight alpha, rows top first; or a
/// vector symbol's shapes.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct Symbol {
    body: Body,
    /// Image pixels per drawn pixel, in the pixels widths are in: 2 for an
    /// icon rasterized at a device pixel ratio of 2. A vector symbol has
    /// none, and ignores it.
    pub scale: f32,
    /// The point of the image, or of a vector symbol's box, that sits on the
    /// feature, as fractions of its width and height from its top left. The
    /// centre by default.
    pub anchor: [f32; 2],
    pub kind: Kind,
    markup: Option<Markup>,
}

#[derive(Debug, Clone, PartialEq)]
enum Body {
    Pixels { width: u32, height: u32, pixels: Vec<u8> },
    Vector(Vector),
}

/// `usvg`'s rewrite of the markup a symbol was rasterized from, and its
/// root's size, which the pixels fill.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Markup {
    pub(crate) svg: String,
    pub(crate) size: [f32; 2],
}

impl Symbol {
    /// A colour symbol of `width` x `height` pixels at scale 1, anchored at
    /// its centre. `None` unless `pixels` holds exactly `width * height`
    /// RGBA8 pixels and neither side is 0.
    pub fn new(width: u32, height: u32, pixels: Vec<u8>) -> Option<Symbol> {
        if width == 0 || height == 0 || pixels.len() as u64 != width as u64 * height as u64 * 4 {
            return None;
        }
        Some(Symbol { body: Body::Pixels { width, height, pixels }, scale: 1.0, anchor: [0.5, 0.5], kind: Kind::Colour, markup: None })
    }

    /// A vector symbol, of kind [`Kind::Vector`], anchored at its box's
    /// centre.
    pub fn from_vector(vector: Vector) -> Symbol {
        Symbol { body: Body::Vector(vector), scale: 1.0, anchor: [0.5, 0.5], kind: Kind::Vector, markup: None }
    }

    /// A vector symbol drawn into a colour symbol, its longest side `size`
    /// drawn pixels at `scale` image pixels each, with its slots in `fill`
    /// and `line`, as a class's colours; anchored where it is. Its box fills
    /// the image, stretched if rounding to whole pixels changed its aspect.
    /// For a legend, or an embedder's own canvas: drawn as a marker, a
    /// colour symbol's alpha is multiplied by its class's fill's again. An
    /// error for a pixel symbol, a size or scale that isn't positive, an
    /// image larger than [`ATLAS_MAX`], or a part past [`vector::MAX_VERTICES`]
    /// at that size.
    pub fn rasterize(&self, size: f32, scale: f32, fill: [f32; 4], line: [f32; 4]) -> Result<Symbol, String> {
        if self.vector().is_none() {
            return Err("only a vector symbol is rasterized: a pixel symbol is pixels already".into());
        }
        self.rasterize_box(self.drawn_size(size, scale)?, scale, fill, line)
    }

    /// A vector symbol drawn into an image of `width` x `height` pixels, as
    /// [`Symbol::rasterize`] draws it into the box [`Symbol::drawn_size`]
    /// gives, so a caller that keeps the box draws the same image from it.
    pub(crate) fn rasterize_box(&self, [width, height]: [u32; 2], scale: f32, fill: [f32; 4], line: [f32; 4]) -> Result<Symbol, String> {
        let Body::Vector(vector) = &self.body else {
            return Err("only a vector symbol is rasterized: a pixel symbol is pixels already".into());
        };
        let pixels = coverage::rasterize(vector, width, height, fill, line)?;
        Ok(Symbol { body: Body::Pixels { width, height, pixels }, scale, anchor: self.anchor, kind: Kind::Colour, markup: None })
    }

    /// The image [`Symbol::rasterize`] draws at `size` and `scale`: its box
    /// with the longest side `size * scale`, rounded to whole pixels. A
    /// vector pattern repeats at this size, on screen and in SVG.
    pub(crate) fn drawn_size(&self, size: f32, scale: f32) -> Result<[u32; 2], String> {
        if !(size.is_finite() && size > 0.0 && scale.is_finite() && scale > 0.0) {
            return Err(format!("a vector symbol is drawn at a positive size and scale, not {size} and {scale}"));
        }
        let [w, h] = self.extent();
        let k = (size * scale) as f64 / w.max(h);
        let [pw, ph] = [w, h].map(|side| ((side * k).round() as u32).max(1));
        if pw > ATLAS_MAX || ph > ATLAS_MAX {
            return Err(format!("a vector symbol drawn at {pw} x {ph} pixels can't fit an atlas of {ATLAS_MAX} x {ATLAS_MAX}"));
        }
        Ok([pw, ph])
    }

    /// A symbol rasterized from SVG `markup`, its longest side `size` drawn
    /// pixels at `scale` image pixels each, anchored at its centre. Its root
    /// fills the image, stretched if rounding to whole pixels changed its
    /// aspect. `kind` decides what the markup's `currentColor` is: white for
    /// a mask, black for a colour symbol. An error for a size or scale that
    /// isn't positive, markup `usvg` can't parse, or an image larger than
    /// [`ATLAS_MAX`].
    #[cfg(feature = "symbols")]
    pub fn from_svg(markup: &str, size: f32, scale: f32, kind: Kind) -> Result<Symbol, String> {
        use resvg::tiny_skia;
        if !(size.is_finite() && size > 0.0 && scale.is_finite() && scale > 0.0) {
            return Err(format!("an SVG symbol needs a positive size and scale, not {size} and {scale}"));
        }
        let mut options = usvg::Options::default();
        // Nazca reads no files: an image naming one draws nothing.
        options.image_href_resolver.resolve_string = Box::new(|_, _| None);
        if kind == Kind::Mask {
            options.style_sheet = Some("* { color: white }".into());
        }
        let tree = usvg::Tree::from_str(markup, &options).map_err(|e| format!("SVG markup nazca can't read: {e}"))?;
        let [w, h] = [tree.size().width(), tree.size().height()];
        let k = size * scale / w.max(h);
        let [pw, ph] = [w, h].map(|side| ((side * k).round() as u32).max(1));
        if pw > ATLAS_MAX || ph > ATLAS_MAX {
            return Err(format!("an SVG symbol of {pw} x {ph} pixels can't fit an atlas of {ATLAS_MAX} x {ATLAS_MAX}"));
        }
        let mut pixmap = tiny_skia::Pixmap::new(pw, ph).ok_or("an SVG symbol's pixmap couldn't be made")?;
        resvg::render(&tree, tiny_skia::Transform::from_scale(pw as f32 / w, ph as f32 / h), &mut pixmap.as_mut());
        let pixels = pixmap.pixels().iter().flat_map(|p| {
            let c = p.demultiply();
            [c.red(), c.green(), c.blue(), c.alpha()]
        });
        let mut write = usvg::WriteOptions { indent: usvg::Indent::None, attributes_indent: usvg::Indent::None, ..Default::default() };
        write.id_prefix = Some(format!("s{:016x}-", fnv1a(tree.to_string(&write).as_bytes())));
        let svg = tree.to_string(&write).trim_end().to_string();
        let body = Body::Pixels { width: pw, height: ph, pixels: pixels.collect() };
        Ok(Symbol { body, scale, anchor: [0.5, 0.5], kind, markup: Some(Markup { svg, size: [w, h] }) })
    }

    /// A vector symbol read from SVG `markup` through `usvg`, anchored at
    /// its centre: each path a part of path data in the root's units, its
    /// transform applied, the root's size its box, and `currentColor` the
    /// class's fill slot. An error naming what it holds that a vector
    /// symbol can't draw (a gradient, a clip path or mask, a filter, a
    /// group's opacity, a stroke not round or dashed, an image, text), which
    /// [`Symbol::from_svg`] draws as pixels instead; for markup `usvg`
    /// can't parse; or past [`vector::MAX_PARTS`] parts. A stroke's width
    /// scales with its transform, which may turn or scale it but not stretch
    /// or skew it, and its caps and joins are round. `currentColor` is found
    /// by reading the markup under two colours, so no colour an icon uses is
    /// mistaken for it, and painted translucent it is refused, the slot
    /// being opaque.
    #[cfg(feature = "symbols")]
    pub fn vector_from_svg(markup: &str) -> Result<Symbol, String> {
        vector_svg::read(markup).map(Symbol::from_vector).map_err(|e| e.to_string())
    }

    /// Its image's width in pixels; 0 for a vector symbol.
    pub fn width(&self) -> u32 {
        self.size()[0]
    }

    /// Its image's height in pixels; 0 for a vector symbol.
    pub fn height(&self) -> u32 {
        self.size()[1]
    }

    fn size(&self) -> [u32; 2] {
        match &self.body {
            Body::Pixels { width, height, .. } => [*width, *height],
            Body::Vector(_) => [0, 0],
        }
    }

    /// The pixels as handed in; none for a vector symbol.
    pub fn pixels(&self) -> &[u8] {
        match &self.body {
            Body::Pixels { pixels, .. } => pixels,
            Body::Vector(_) => &[],
        }
    }

    /// A vector symbol's shapes.
    pub fn vector(&self) -> Option<&Vector> {
        match &self.body {
            Body::Vector(v) => Some(v),
            Body::Pixels { .. } => None,
        }
    }

    /// Its image's width and height in pixels, or a vector symbol's box's in
    /// box units: what its aspect and anchor are measured in.
    pub(crate) fn extent(&self) -> [f64; 2] {
        match &self.body {
            Body::Pixels { width, height, .. } => [*width as f64, *height as f64],
            Body::Vector(v) => [v.view_box()[2], v.view_box()[3]],
        }
    }

    /// The largest size it is drawn at without blurring, in drawn pixels:
    /// its longest side divided by its scale, or without limit for a vector
    /// symbol.
    pub fn sharp_px(&self) -> f32 {
        match &self.body {
            Body::Pixels { width, height, .. } => *width.max(height) as f32 / self.scale,
            Body::Vector(_) => f32::INFINITY,
        }
    }

    /// The markup it was rasterized from, for the SVG writer: only one built
    /// by `Symbol::from_svg` has it.
    pub(crate) fn markup(&self) -> Option<&Markup> {
        self.markup.as_ref()
    }
}

/// FNV-1a, 64 bits: a hash fixed across Rust versions, as `std`'s is not, so
/// a symbol's ids are the same in every build.
#[cfg(feature = "symbols")]
fn fnv1a(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325, |h, &b| (h ^ b as u64).wrapping_mul(0x0100_0000_01b3))
}

/// Where an image lies in the atlas, in atlas pixels, padding not included.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Rect {
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
}

/// Symbols by id, the pixel symbols packed into one premultiplied RGBA8
/// atlas.
#[derive(Debug, Clone)]
pub struct Symbols {
    /// Each symbol and, for a pixel symbol, where it lies in the atlas.
    entries: BTreeMap<u16, (Symbol, Option<Rect>)>,
    /// The next id to give, up to 65,536 when none are left.
    next: u32,
    side: u32,
    atlas: Vec<u8>,
    shelves: Vec<Shelf>,
    /// How many times the atlas was packed again, moving its images.
    packs: u32,
}

/// A row of slots of at most `height`, filled left to right.
#[derive(Debug, Clone, Copy)]
struct Shelf {
    y: u32,
    height: u32,
    used: u32,
}

impl Default for Symbols {
    fn default() -> Symbols {
        Symbols { entries: BTreeMap::new(), next: 0, side: ATLAS_MIN, atlas: vec![0; (ATLAS_MIN * ATLAS_MIN * 4) as usize], shelves: Vec::new(), packs: 0 }
    }
}

impl Symbols {
    pub fn new() -> Symbols {
        Symbols::default()
    }

    /// Adds `symbol` and returns its id, repacking the atlas (and growing
    /// it, up to [`ATLAS_MAX`]) if there is no room for a pixel symbol. An
    /// error, with nothing changed, for a scale that isn't positive, an
    /// anchor that isn't finite, a kind that isn't [`Kind::Vector`] for a
    /// vector symbol or is for a pixel one, an image that can't fit the
    /// largest atlas with the symbols already held, or no ids left.
    pub fn add(&mut self, symbol: Symbol) -> Result<SymbolId, String> {
        let [w, h] = symbol.size();
        let what = if symbol.vector().is_some() { "a vector symbol".to_string() } else { format!("a symbol of {w} x {h} pixels") };
        if !(symbol.scale.is_finite() && symbol.scale > 0.0) {
            return Err(format!("{what} has scale {}, not a positive number", symbol.scale));
        }
        if !symbol.anchor.iter().all(|a| a.is_finite()) {
            return Err(format!("{what} has anchor {:?}, not finite", symbol.anchor));
        }
        if (symbol.kind == Kind::Vector) != symbol.vector().is_some() {
            return Err(format!("{what} has kind {:?}: Kind::Vector is a vector symbol's, and only its", symbol.kind));
        }
        let Ok(id) = u16::try_from(self.next) else {
            return Err("no symbol ids left: a Symbols gives 65,536, and never one twice".into());
        };
        if symbol.vector().is_some() {
            self.entries.insert(id, (symbol, None));
            self.next += 1;
            return Ok(SymbolId(id));
        }
        let (sw, sh) = slot(w, h);
        if sw > ATLAS_MAX || sh > ATLAS_MAX {
            return Err(format!("a symbol of {w} x {h} pixels can't fit an atlas of {ATLAS_MAX} x {ATLAS_MAX}"));
        }
        let rect = match place(&mut self.shelves, self.side, w, h) {
            Some(rect) => rect,
            None => {
                let pixel = self.entries.iter().filter(|(_, (s, _))| s.vector().is_none());
                let mut all: Vec<(u16, u32, u32)> = pixel.map(|(&id, (s, _))| (id, s.size()[0], s.size()[1])).collect();
                all.push((id, w, h));
                let Some((side, shelves, rects)) = pack(&all) else {
                    return Err(format!("a symbol of {w} x {h} pixels can't fit an atlas of {ATLAS_MAX} x {ATLAS_MAX} with the {} symbols held", self.entries.len()));
                };
                self.side = side;
                self.shelves = shelves;
                self.packs += 1;
                self.atlas = vec![0; (side * side * 4) as usize];
                for (id, entry) in self.entries.iter_mut() {
                    if let Some(&rect) = rects.get(id) {
                        entry.1 = Some(rect);
                        blit(&mut self.atlas, side, &entry.0, rect);
                    }
                }
                rects[&id]
            }
        };
        blit(&mut self.atlas, self.side, &symbol, rect);
        self.entries.insert(id, (symbol, Some(rect)));
        self.next += 1;
        Ok(SymbolId(id))
    }

    /// Removes a symbol, returning it. Its space is cleared and freed at the
    /// next repack; its id is not given again.
    pub fn remove(&mut self, id: SymbolId) -> Option<Symbol> {
        let (symbol, rect) = self.entries.remove(&id.0)?;
        if let Some(rect) = rect {
            let [width, height] = symbol.size();
            let blank = Symbol { body: Body::Pixels { width, height, pixels: vec![0; symbol.pixels().len()] }, ..symbol.clone() };
            blit(&mut self.atlas, self.side, &blank, rect);
        }
        Some(symbol)
    }

    pub fn get(&self, id: SymbolId) -> Option<&Symbol> {
        self.entries.get(&id.0).map(|e| &e.0)
    }

    /// Where `id`'s image lies in the atlas: `None` for a vector symbol,
    /// which has none.
    pub fn rect(&self, id: SymbolId) -> Option<Rect> {
        self.entries.get(&id.0).and_then(|e| e.1)
    }

    /// The symbols held, in id order, each with where its image lies in the
    /// atlas, or `None` for a vector symbol.
    pub fn iter(&self) -> impl Iterator<Item = (SymbolId, &Symbol, Option<Rect>)> {
        self.entries.iter().map(|(&id, (s, r))| (SymbolId(id), s, *r))
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// How many times an add packed the atlas again, moving the images
    /// already in it. Between two counts alike, adds only placed images
    /// where the atlas was blank. The GPU backend's looks read it.
    #[cfg_attr(not(feature = "gl"), allow(dead_code))]
    pub(crate) fn packs(&self) -> u32 {
        self.packs
    }

    /// The atlas's side in pixels: a power of two from 64 to [`ATLAS_MAX`].
    pub fn atlas_side(&self) -> u32 {
        self.side
    }

    /// The atlas, `atlas_side()` squared RGBA8 pixels, premultiplied, rows
    /// top first.
    pub fn atlas(&self) -> &[u8] {
        &self.atlas
    }
}

/// A slot's size: the image, its padding on every side, rounded up to the
/// alignment.
fn slot(w: u32, h: u32) -> (u32, u32) {
    let round = |n: u32| (n + 2 * PADDING).div_ceil(PADDING) * PADDING;
    (round(w), round(h))
}

/// Places a `w` x `h` image's slot on the shelf it wastes least height on,
/// or on a new shelf, returning the image's rectangle inside it.
fn place(shelves: &mut Vec<Shelf>, side: u32, w: u32, h: u32) -> Option<Rect> {
    let (sw, sh) = slot(w, h);
    let fits = shelves.iter_mut().filter(|s| s.height >= sh && s.used + sw <= side).min_by_key(|s| s.height);
    let shelf = match fits {
        Some(shelf) => shelf,
        None => {
            let y = shelves.last().map_or(0, |s| s.y + s.height);
            if y + sh > side || sw > side {
                return None;
            }
            shelves.push(Shelf { y, height: sh, used: 0 });
            shelves.last_mut()?
        }
    };
    let x = shelf.used;
    shelf.used += sw;
    Some(Rect { x: x + PADDING, y: shelf.y + PADDING, width: w, height: h })
}

/// Packs `(id, width, height)` images tallest first into the smallest square
/// atlas they fit, or `None` past [`ATLAS_MAX`].
#[allow(clippy::type_complexity)]
fn pack(images: &[(u16, u32, u32)]) -> Option<(u32, Vec<Shelf>, BTreeMap<u16, Rect>)> {
    let mut order = images.to_vec();
    order.sort_by_key(|&(id, w, h)| (std::cmp::Reverse(slot(w, h).1), id));
    let mut side = ATLAS_MIN;
    'sides: while side <= ATLAS_MAX {
        let mut shelves = Vec::new();
        let mut rects = BTreeMap::new();
        for &(id, w, h) in &order {
            let Some(r) = place(&mut shelves, side, w, h) else {
                side *= 2;
                continue 'sides;
            };
            rects.insert(id, r);
        }
        return Some((side, shelves, rects));
    }
    None
}

/// Writes `symbol`'s pixels into `rect` of the atlas, premultiplied.
fn blit(atlas: &mut [u8], side: u32, symbol: &Symbol, rect: Rect) {
    let premultiply = |c: u8, a: u8| ((c as u32 * a as u32 + 127) / 255) as u8;
    let [width, height] = symbol.size();
    for row in 0..height {
        let src = &symbol.pixels()[(row * width * 4) as usize..][..(width * 4) as usize];
        let start = (((rect.y + row) * side + rect.x) * 4) as usize;
        let dst = &mut atlas[start..][..src.len()];
        for (d, s) in dst.chunks_exact_mut(4).zip(src.chunks_exact(4)) {
            let a = s[3];
            d.copy_from_slice(&[premultiply(s[0], a), premultiply(s[1], a), premultiply(s[2], a), a]);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn image(w: u32, h: u32, rgba: [u8; 4]) -> Symbol {
        Symbol::new(w, h, rgba.repeat((w * h) as usize)).unwrap()
    }

    fn slot_of(r: Rect) -> (u32, u32, u32, u32) {
        let (sw, sh) = slot(r.width, r.height);
        (r.x - PADDING, r.y - PADDING, sw, sh)
    }

    fn check_layout(s: &Symbols) {
        let slots: Vec<_> = s.iter().filter_map(|(_, _, r)| r.map(slot_of)).collect();
        for &(x, y, w, h) in &slots {
            assert_eq!((x % PADDING, y % PADDING, w % PADDING, h % PADDING), (0, 0, 0, 0));
            assert!(x + w <= s.atlas_side() && y + h <= s.atlas_side());
        }
        for (i, a) in slots.iter().enumerate() {
            for b in &slots[i + 1..] {
                let apart = a.0 + a.2 <= b.0 || b.0 + b.2 <= a.0 || a.1 + a.3 <= b.1 || b.1 + b.3 <= a.1;
                assert!(apart, "slots {a:?} and {b:?} overlap");
            }
        }
    }

    #[test]
    fn symbols_must_be_whole_images() {
        assert!(Symbol::new(2, 2, vec![0; 16]).is_some());
        assert!(Symbol::new(2, 2, vec![0; 15]).is_none());
        assert!(Symbol::new(0, 2, vec![]).is_none());
        let mut s = Symbols::new();
        let mut bad = image(2, 2, [0; 4]);
        bad.scale = 0.0;
        assert!(s.add(bad).is_err());
        let mut bad = image(2, 2, [0; 4]);
        bad.anchor = [f32::NAN, 0.5];
        assert!(s.add(bad).is_err());
        assert_eq!(s.add(image(2, 2, [0; 4])), Ok(SymbolId(0)));
    }

    #[test]
    fn ids_stay_stable_across_a_repack() {
        let mut s = Symbols::new();
        let mut ids = Vec::new();
        // Enough 20-pixel images (28-pixel slots) to outgrow 64 and 128.
        for k in 0..30u8 {
            ids.push(s.add(image(20, 20 + (k % 3) as u32, [k, 0, 0, 255])).unwrap());
        }
        assert!(s.atlas_side() >= 256, "{}", s.atlas_side());
        check_layout(&s);
        for (k, &id) in ids.iter().enumerate() {
            assert_eq!(id, SymbolId(k as u16));
            let r = s.rect(id).unwrap();
            assert_eq!((r.width, r.height), (20, 20 + (k % 3) as u32));
            // Its pixels moved with it.
            let at = ((r.y * s.atlas_side() + r.x) * 4) as usize;
            assert_eq!(s.atlas()[at], k as u8);
        }
    }

    #[test]
    fn padding_is_transparent() {
        let mut s = Symbols::new();
        let a = s.add(image(5, 3, [255; 4])).unwrap();
        let b = s.add(image(7, 7, [255; 4])).unwrap();
        check_layout(&s);
        let side = s.atlas_side();
        let opaque = |x: u32, y: u32| s.atlas()[((y * side + x) * 4 + 3) as usize] != 0;
        for id in [a, b] {
            let r = s.rect(id).unwrap();
            let (sx, sy, sw, sh) = slot_of(r);
            for y in sy..sy + sh {
                for x in sx..sx + sw {
                    let inside = x >= r.x && x < r.x + r.width && y >= r.y && y < r.y + r.height;
                    assert_eq!(opaque(x, y), inside, "({x}, {y})");
                }
            }
        }
    }

    #[test]
    fn the_atlas_is_premultiplied_and_the_symbol_is_not() {
        let mut s = Symbols::new();
        let id = s.add(image(1, 1, [255, 100, 0, 128])).unwrap();
        let r = s.rect(id).unwrap();
        let at = ((r.y * s.atlas_side() + r.x) * 4) as usize;
        assert_eq!(&s.atlas()[at..at + 4], &[128, 50, 0, 128]);
        assert_eq!(s.get(id).unwrap().pixels(), &[255, 100, 0, 128]);
    }

    #[test]
    fn an_image_too_large_is_an_error() {
        let mut s = Symbols::new();
        let err = s.add(image(ATLAS_MAX, 1, [0; 4])).unwrap_err();
        assert!(err.contains("2048 x 1"), "{err}");
        // Room for one 1,000-pixel image a shelf, two shelves high, but not
        // a fifth.
        for _ in 0..4 {
            s.add(image(1000, 1000, [0; 4])).unwrap();
        }
        assert_eq!(s.atlas_side(), ATLAS_MAX);
        assert!(s.add(image(1000, 1000, [0; 4])).is_err());
        assert_eq!(s.len(), 4);
        check_layout(&s);
    }

    #[test]
    fn removing_frees_space_at_the_next_repack_but_never_an_id() {
        let mut s = Symbols::new();
        let first = s.add(image(1000, 1000, [0, 0, 0, 255])).unwrap();
        for _ in 0..3 {
            s.add(image(1000, 1000, [0; 4])).unwrap();
        }
        let r = s.rect(first).unwrap();
        assert!(s.remove(first).is_some());
        assert_eq!(s.atlas()[((r.y * s.atlas_side() + r.x) * 4 + 3) as usize], 0);
        assert!(s.remove(first).is_none());
        let again = s.add(image(1000, 1000, [0; 4])).unwrap();
        assert_eq!(again, SymbolId(4));
        assert_eq!(s.get(first), None);
        check_layout(&s);
    }

    #[cfg(feature = "symbols")]
    #[test]
    fn an_svg_symbol_is_its_pixels_and_usvgs_rewrite() {
        let red = r#"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 12"><rect width="24" height="12" fill="red"/></svg>"#;
        // Longest side 8 drawn pixels at 2 image pixels each.
        let s = Symbol::from_svg(red, 8.0, 2.0, Kind::Colour).unwrap();
        assert_eq!((s.width(), s.height(), s.scale, s.anchor), (16, 8, 2.0, [0.5, 0.5]));
        assert!(s.pixels().chunks_exact(4).all(|p| p == [255, 0, 0, 255]));
        let markup = s.markup().unwrap();
        assert_eq!(markup.size, [24.0, 12.0]);
        assert!(markup.svg.starts_with(r#"<svg width="24" height="12" xmlns="http://www.w3.org/2000/svg">"#), "{}", markup.svg);
        assert!(Symbol::new(1, 1, vec![0; 4]).unwrap().markup().is_none());
    }

    #[cfg(feature = "symbols")]
    #[test]
    fn an_svg_symbols_markup_keeps_only_what_it_draws() {
        let icon = r#"<?xml version="1.0"?><!DOCTYPE svg><svg xmlns="http://www.w3.org/2000/svg" width="10" height="10"><style>.c{opacity:0.5}</style><path class="c" fill="currentColor" d="M0 0H10V10Z"/><image href="icon.png" width="5" height="5"/><text x="1" y="9">hi</text><script>alert(1)</script></svg>"#;
        let colour = Symbol::from_svg(icon, 10.0, 1.0, Kind::Colour).unwrap();
        let svg = &colour.markup().unwrap().svg;
        for gone in ["<?xml", "DOCTYPE", "<style", "<image", "<text", "<script", "icon.png"] {
            assert!(!svg.contains(gone), "{gone} in {svg}");
        }
        // The style sheet applied, and currentColor black for a colour symbol,
        // white for a mask, in the markup and the pixels alike.
        assert!(svg.contains(r##"<g opacity="0.5"><path fill="#000000""##), "{svg}");
        let mask = Symbol::from_svg(icon, 10.0, 1.0, Kind::Mask).unwrap();
        assert!(mask.markup().unwrap().svg.contains(r##"fill="#ffffff""##), "{:?}", mask.markup());
        // Top right, inside the triangle.
        assert_eq!(&colour.pixels()[9 * 4 + 40..][..4], &[0, 0, 0, 128]);
        assert_eq!(&mask.pixels()[9 * 4 + 40..][..4], &[255, 255, 255, 128]);
    }

    #[cfg(feature = "symbols")]
    #[test]
    fn an_svg_symbol_can_be_refused() {
        let square = r#"<svg xmlns="http://www.w3.org/2000/svg" width="10" height="10"/>"#;
        for (size, scale) in [(0.0, 1.0), (10.0, -1.0), (f32::NAN, 1.0), (10.0, f32::INFINITY)] {
            assert!(Symbol::from_svg(square, size, scale, Kind::Colour).is_err(), "{size} {scale}");
        }
        assert!(Symbol::from_svg("<svg", 10.0, 1.0, Kind::Colour).is_err());
        let err = Symbol::from_svg(square, 1100.0, 2.0, Kind::Colour).unwrap_err();
        assert!(err.contains("2200 x 2200"), "{err}");
        // Rounding never leaves a side empty.
        let thin = r#"<svg xmlns="http://www.w3.org/2000/svg" width="100" height="1"/>"#;
        let s = Symbol::from_svg(thin, 10.0, 1.0, Kind::Colour).unwrap();
        assert_eq!((s.width(), s.height()), (10, 1));
    }

    #[test]
    fn vector_symbols_share_the_ids_and_take_no_atlas_space() {
        let vector = || {
            let v = Vector::new([0.0, 0.0, 24.0, 12.0], vec![Part::path("M0 0 H24 V12 Z").unwrap()]).unwrap();
            Symbol::from_vector(v)
        };
        let mut s = Symbols::new();
        let a = s.add(image(5, 5, [255; 4])).unwrap();
        let v = s.add(vector()).unwrap();
        let b = s.add(image(5, 5, [255; 4])).unwrap();
        assert_eq!((a, v, b), (SymbolId(0), SymbolId(1), SymbolId(2)));
        assert_eq!(s.rect(v), None);
        assert_eq!(s.iter().map(|(_, _, r)| r.is_some()).collect::<Vec<_>>(), [true, false, true]);
        let held = s.get(v).unwrap();
        assert_eq!((held.kind, held.width(), held.pixels().len(), held.sharp_px()), (Kind::Vector, 0, 0, f32::INFINITY));
        assert_eq!(held.extent(), [24.0, 12.0]);
        // A repack moves the pixel symbols and leaves the vector one be.
        for _ in 0..30 {
            s.add(image(20, 20, [255; 4])).unwrap();
        }
        assert!(s.atlas_side() > ATLAS_MIN);
        check_layout(&s);
        assert_eq!(s.rect(v), None);
        assert!(s.remove(v).unwrap().vector().is_some());
        // Kind::Vector is a vector symbol's, and only its.
        let mut wrong = vector();
        wrong.kind = Kind::Mask;
        assert!(s.add(wrong).unwrap_err().contains("Kind::Vector"));
        let mut wrong = image(1, 1, [0; 4]);
        wrong.kind = Kind::Vector;
        assert!(s.add(wrong).unwrap_err().contains("1 x 1 pixels"));
    }

    #[test]
    fn ids_run_out_after_65536_adds() {
        let mut s = Symbols::new();
        for k in 0..=u16::MAX {
            let id = s.add(image(1, 1, [0; 4])).unwrap();
            assert_eq!(id, SymbolId(k));
            s.remove(id);
        }
        let err = s.add(image(1, 1, [0; 4])).unwrap_err();
        assert!(err.contains("65,536"), "{err}");
    }
}
