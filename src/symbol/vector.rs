//! Vector symbols' shapes (`../../plans/custom-symbols.org` § Later: vector
//! symbols). Standard library only.
//!
//! A [`Vector`] is a box, as an SVG `viewBox` (Y down), and [`Part`]s drawn
//! first to last, each a shape and its paint. A part's shape comes one of two
//! ways:
//!
//! - *Path data*, an SVG `d` attribute, through [`Part::path`]: absolute and
//!   relative `M L H V C S Q T A Z`, arcs converted to cubics. Nothing else
//!   of SVG: markup that needs groups, transforms, styles, gradients or text
//!   stays a pixel symbol. Parsed strictly, so data an SVG viewer would draw
//!   up to its first error is refused here, and what is accepted holds only
//!   numbers, command letters and separators, safe to write back out as it
//!   was handed in.
//! - *Geometry* through a [`Sink`], in box units, through [`Geometry`] and
//!   [`Part::geometry`]: polygons, lines and points fed as tiles are, so a
//!   symbol built from an embedder's data goes through nazca's own WKB
//!   reader, its curves already flattened. Kept with every vertex it was
//!   handed.
//!
//! Strokes have round ends and joins, so a point, or a subpath of no length
//! (`M x y Z`, `M x y h0`), is a dot the stroke's width across in its paint,
//! as SVG strokes one with round ends. With no stroke it draws nothing.
//!
//! A part's [`Paint`] is none, a literal colour, or a slot: the class's
//! `fill` or `line` colour, so one pin serves every class's colour while its
//! glyph stays white. The fill's alpha doesn't paint its slot: drawn as a
//! marker, it fades the whole symbol, as a colour marker's does.
//!
//! *Limits an embedder can rely on*: a symbol holds at most [`MAX_PARTS`]
//! parts, and a part at most [`MAX_VERTICES`] vertices, its curves flattened
//! at the size it is drawn at. Each is an error naming the part, so a symbol
//! built from data can't grow without bound.

// A fill's polygons (`Part::flatten`, `structure`) were what a feathered
// outline would triangulate (`../../plans/custom-symbols.org` § OPEN
// QUESTIONS 7), which the atlas route settled against; tested here, and drawn
// from by nothing. The rasterizer reads `Part::outline`.
#![cfg_attr(not(test), allow(dead_code))]

use crate::sink::Sink;
use std::f64::consts::{FRAC_PI_2, PI};

/// The most parts a [`Vector`] holds.
pub const MAX_PARTS: usize = 64;
/// The most vertices a part holds: geometry as handed in, path data with its
/// curves flattened at the size it is drawn at.
pub const MAX_VERTICES: usize = 16_384;
/// How far, in pixels at the size drawn, a flattened curve may stray from
/// the curve, and a geometry part's segments from the curve they stand for
/// before [`Vector::facets`] names it. Facets show from about here.
pub const FACET_PX: f64 = 0.1;
/// The turn between two segments, in radians, below which they stand for a
/// curve rather than meet at a corner: 30°.
const CURVE_TURN: f64 = PI / 6.0;

/// What a part is painted with.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum Paint {
    /// Not painted.
    #[default]
    None,
    /// A colour of its own, RGBA with straight alpha, as a style's are.
    Colour([f32; 4]),
    /// The class's `fill` colour, opaque: as a marker, the fill's alpha
    /// fades the whole symbol instead.
    Fill,
    /// The class's `line` colour.
    Line,
}

/// Which areas of path data a fill covers where its subpaths nest, as SVG's
/// `fill-rule`. Geometry's polygons say which rings are holes themselves.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum FillRule {
    /// Covered where the subpaths around a point wind other than zero times:
    /// a nested subpath is a hole if it runs the other way. SVG's default.
    #[default]
    NonZero,
    /// Covered where an odd number of subpaths surround a point.
    EvenOdd,
}

/// One shape of a [`Vector`] and its paint. Starts filled in the class's
/// `fill` colour, unstroked: assign the fields to change that.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq)]
pub struct Part {
    shape: Shape,
    pub fill: Paint,
    pub stroke: Paint,
    /// The stroke's width in box units. Strokes have round ends and joins,
    /// and a point is a dot this wide.
    pub stroke_width: f32,
    /// Path data's fill rule; geometry ignores it.
    pub fill_rule: FillRule,
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) enum Shape {
    /// Parsed path data, and the data as it was handed in.
    Path { subpaths: Vec<Subpath>, d: String },
    /// Polygons (rings, the first the exterior), lines and points, without a
    /// ring's closing point.
    Geometry { polygons: Vec<Vec<Vec<[f64; 2]>>>, lines: Vec<Vec<[f64; 2]>>, points: Vec<[f64; 2]> },
}

/// One subpath of path data: where it starts, its segments, and whether a
/// `Z` closed it.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Subpath {
    pub(crate) start: [f64; 2],
    pub(crate) segs: Vec<Seg>,
    pub(crate) closed: bool,
}

/// A segment to its end point, its control points before it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum Seg {
    Line([f64; 2]),
    Quad([f64; 2], [f64; 2]),
    Cubic([f64; 2], [f64; 2], [f64; 2]),
}

impl Part {
    /// A part from SVG path data. An error, naming the byte it stopped at,
    /// for data that isn't path data, or for more than [`MAX_VERTICES`]
    /// segments.
    pub fn path(d: &str) -> Result<Part, String> {
        let subpaths = parse(d)?;
        let segs: usize = subpaths.iter().map(|s| s.segs.len()).sum();
        if segs > MAX_VERTICES {
            return Err(format!("path data of {segs} segments, past a part's {MAX_VERTICES} vertices"));
        }
        Ok(Part::of(Shape::Path { subpaths, d: d.to_string() }))
    }

    /// A part from the geometry fed to `geometry`. An error for a coordinate
    /// that isn't finite, or more than [`MAX_VERTICES`] vertices, a point
    /// counted as one.
    pub fn geometry(geometry: Geometry) -> Result<Part, String> {
        let Geometry { polygons, lines, points, finite, .. } = geometry;
        if !finite {
            return Err("geometry with a coordinate that isn't finite".into());
        }
        let n = polygons.iter().flatten().chain(&lines).map(Vec::len).sum::<usize>() + points.len();
        if n > MAX_VERTICES {
            return Err(format!("geometry of {n} vertices, past a part's {MAX_VERTICES}"));
        }
        Ok(Part::of(Shape::Geometry { polygons, lines, points }))
    }

    fn of(shape: Shape) -> Part {
        Part { shape, fill: Paint::Fill, stroke: Paint::None, stroke_width: 1.0, fill_rule: FillRule::NonZero }
    }

    /// The path data as it was handed in, for a part made from it.
    pub fn path_data(&self) -> Option<&str> {
        match &self.shape {
            Shape::Path { d, .. } => Some(d),
            Shape::Geometry { .. } => None,
        }
    }

    /// Its subpaths, or rings, lines and points, as polylines (a point, or a
    /// subpath of no length, as one point), curves flattened to
    /// `tolerance` box units, and its fill as polygons of them. An error for
    /// more than [`MAX_VERTICES`] vertices, or path data whose fill can't be
    /// split into polygons (§ OPEN QUESTIONS 7).
    pub(crate) fn flatten(&self, tolerance: f64) -> Result<Flat, String> {
        let mut flat = self.outline(tolerance)?;
        if self.is_path() && self.fill != Paint::None {
            flat.polygons = structure(&flat.paths, self.fill_rule).map_err(|Crossing(a, b)| crossing_message(a, b))?;
        }
        Ok(flat)
    }

    /// Whether it is path data, whose subpaths its fill rule fills, rather
    /// than geometry, whose polygons say which rings are holes.
    pub(crate) fn is_path(&self) -> bool {
        matches!(self.shape, Shape::Path { .. })
    }

    /// As [`Part::flatten`], but path data's fill left as its subpaths, for
    /// a rasterizer that fills them by the rule as they are.
    pub(crate) fn outline(&self, tolerance: f64) -> Result<Flat, String> {
        match &self.shape {
            Shape::Path { subpaths, .. } => {
                let mut flat = Flat::default();
                let mut left = MAX_VERTICES;
                for s in subpaths {
                    let pts = flatten_subpath(s, tolerance, &mut left)?;
                    flat.paths.push(pts);
                    flat.closed.push(s.closed);
                }
                Ok(flat)
            }
            Shape::Geometry { polygons, lines, points } => {
                let mut flat = Flat::default();
                for polygon in polygons {
                    flat.polygons.push((flat.paths.len()..flat.paths.len() + polygon.len()).collect());
                    flat.paths.extend(polygon.iter().cloned());
                    flat.closed.extend(polygon.iter().map(|_| true));
                }
                flat.paths.extend(lines.iter().cloned());
                flat.closed.extend(lines.iter().map(|_| false));
                flat.paths.extend(points.iter().map(|&p| vec![p]));
                flat.closed.extend(points.iter().map(|_| false));
                Ok(flat)
            }
        }
    }
}

fn crossing_message(a: usize, b: usize) -> String {
    if a == b {
        format!("path data whose subpath {a} crosses itself, which nazca can't fill yet")
    } else {
        format!("path data whose subpaths {a} and {b} cross, which nazca can't fill yet")
    }
}

/// A part flattened: each subpath, ring or line as points, whether it closes
/// back to its first, and the fill's polygons as indices into `paths`, the
/// exterior first.
#[derive(Debug, Clone, Default, PartialEq)]
pub(crate) struct Flat {
    pub(crate) paths: Vec<Vec<[f64; 2]>>,
    pub(crate) closed: Vec<bool>,
    pub(crate) polygons: Vec<Vec<usize>>,
}

/// A vector symbol: a box and the parts drawn in it.
#[derive(Debug, Clone, PartialEq)]
pub struct Vector {
    view_box: [f64; 4],
    parts: Vec<Part>,
}

impl Vector {
    /// `parts` drawn first to last in `view_box`: its left, top, width and
    /// height in box units, Y down, as SVG's `viewBox`. An error for a box
    /// that isn't finite or has no area, more than [`MAX_PARTS`] parts, or a
    /// part whose stroke width is negative or whose colour isn't finite.
    pub fn new(view_box: [f64; 4], parts: Vec<Part>) -> Result<Vector, String> {
        let [_, _, w, h] = view_box;
        if !(view_box.iter().all(|v| v.is_finite()) && w > 0.0 && h > 0.0) {
            return Err(format!("a vector symbol's box is {view_box:?}, not finite with an area"));
        }
        if parts.len() > MAX_PARTS {
            return Err(format!("a vector symbol of {} parts, past its {MAX_PARTS}", parts.len()));
        }
        for (i, part) in parts.iter().enumerate() {
            if !(part.stroke_width.is_finite() && part.stroke_width >= 0.0) {
                return Err(format!("part {i}'s stroke width is {}, not a finite width", part.stroke_width));
            }
            for paint in [part.fill, part.stroke] {
                if let Paint::Colour(c) = paint
                    && !c.iter().all(|v| v.is_finite())
                {
                    return Err(format!("part {i}'s colour is {c:?}, not finite"));
                }
            }
        }
        Ok(Vector { view_box, parts })
    }

    pub fn view_box(&self) -> [f64; 4] {
        self.view_box
    }

    pub fn parts(&self) -> &[Part] {
        &self.parts
    }

    /// Box units per pixel when the box's longest side is `size_px`, as a
    /// marker's `point_size` is.
    fn units_per_px(&self, size_px: f64) -> f64 {
        self.view_box[2].max(self.view_box[3]) / size_px
    }

    /// Every part flattened for drawing with the box's longest side
    /// `size_px`, curves within [`FACET_PX`]. An error naming the first part
    /// that can't be (§ [`Part::flatten`]).
    pub(crate) fn flatten(&self, size_px: f64) -> Result<Vec<Flat>, String> {
        let tolerance = FACET_PX * self.units_per_px(size_px);
        self.parts.iter().enumerate().map(|(i, p)| p.flatten(tolerance).map_err(|e| format!("part {i}: {e}"))).collect()
    }

    /// The geometry parts that show facets with the box's longest side
    /// `size_px`: where two segments turn by less than 30° they stand for a
    /// curve, and miss it by about L θ / 8 for segments of length L turning
    /// by θ, which here passes [`FACET_PX`]. An embedder calls it with the
    /// size and resolution of its largest output, to warn an author before a
    /// print shows them. Path data's curves are flattened to the size drawn,
    /// and written exactly, so never show facets.
    pub fn facets(&self, size_px: f64) -> Vec<usize> {
        let px = 1.0 / self.units_per_px(size_px);
        let faceted = |pts: &[[f64; 2]], closed: bool| {
            let n = pts.len();
            let turns = if closed { n } else { n.saturating_sub(2) };
            (0..turns).any(|i| {
                let [a, b, c] = [pts[i], pts[(i + 1) % n], pts[(i + 2) % n]];
                let (u, v) = ([b[0] - a[0], b[1] - a[1]], [c[0] - b[0], c[1] - b[1]]);
                let (lu, lv) = (u[0].hypot(u[1]), v[0].hypot(v[1]));
                if lu == 0.0 || lv == 0.0 {
                    return false;
                }
                let turn = (u[0] * v[1] - u[1] * v[0]).atan2(u[0] * v[0] + u[1] * v[1]).abs();
                turn < CURVE_TURN && lu.max(lv) * px * turn / 8.0 > FACET_PX
            })
        };
        (self.parts.iter().enumerate())
            .filter(|(_, part)| match &part.shape {
                Shape::Geometry { polygons, lines, .. } => {
                    polygons.iter().flatten().any(|r| r.len() >= 3 && faceted(r, true)) || lines.iter().any(|l| faceted(l, false))
                }
                Shape::Path { .. } => false,
            })
            .map(|(i, _)| i)
            .collect()
    }
}

/// Geometry for a [`Part`], fed as a [`Sink`] in box units (Y down). A
/// polygon's first ring is its exterior and later ones its holes; a ring's
/// closing point, if it repeats the first, is dropped. A ring of fewer than
/// three points is dropped, and its polygon with it if it is the exterior,
/// and a line of fewer than two. A point is a dot (§ the module docs).
#[derive(Debug, Clone, Default)]
pub struct Geometry {
    polygons: Vec<Vec<Vec<[f64; 2]>>>,
    lines: Vec<Vec<[f64; 2]>>,
    run: Vec<[f64; 2]>,
    /// Whether the polygon being fed has lost its exterior.
    lost: bool,
    points: Vec<[f64; 2]>,
    finite: bool,
}

impl Geometry {
    pub fn new() -> Geometry {
        Geometry { finite: true, ..Geometry::default() }
    }
}

impl Sink for Geometry {
    fn point(&mut self, xy: [f64; 2]) {
        self.finite &= xy.iter().all(|v| v.is_finite());
        self.points.push(xy);
    }

    fn points(&mut self, xy: &[[f64; 2]]) {
        self.finite &= xy.iter().flatten().all(|v| v.is_finite());
        self.run.extend_from_slice(xy);
    }

    fn begin_line(&mut self) {
        self.run.clear();
    }

    fn end_line(&mut self) {
        if self.run.len() >= 2 {
            self.lines.push(std::mem::take(&mut self.run));
        }
    }

    fn begin_polygon(&mut self) {
        self.polygons.push(Vec::new());
        self.lost = false;
    }

    fn end_polygon(&mut self) {
        if self.polygons.last().is_some_and(Vec::is_empty) {
            self.polygons.pop();
        }
    }

    fn begin_ring(&mut self) {
        self.run.clear();
    }

    fn end_ring(&mut self) {
        if self.run.len() >= 2 && self.run.first() == self.run.last() {
            self.run.pop();
        }
        let Some(polygon) = self.polygons.last_mut() else { return };
        if self.run.len() < 3 || self.lost {
            self.lost |= polygon.is_empty();
            return;
        }
        polygon.push(std::mem::take(&mut self.run));
    }
}

/// Reads path data, strictly: an error at the first byte that isn't.
pub(crate) fn parse(d: &str) -> Result<Vec<Subpath>, String> {
    let mut lx = Lexer { s: d.as_bytes(), i: 0 };
    let mut out: Vec<Subpath> = Vec::new();
    let (mut cur, mut start) = ([0.0; 2], [0.0; 2]);
    // The last segment's second control point and whether it was a cubic,
    // which `S` and `T` reflect.
    let mut prev: Option<(bool, [f64; 2])> = None;
    let mut first = true;
    loop {
        lx.ws();
        let Some(c) = lx.peek() else { break };
        let at = lx.i;
        lx.i += 1;
        let (cmd, rel) = (c.to_ascii_uppercase(), c.is_ascii_lowercase());
        if !b"MZLHVCSQTA".contains(&cmd) {
            return Err(format!("path data has {:?} at byte {at}, where a command belongs", c as char));
        }
        if first && cmd != b'M' {
            return Err(format!("path data starts with {:?}, not M or m", c as char));
        }
        first = false;
        if cmd == b'Z' {
            if let Some(s) = out.last_mut() {
                s.closed = true;
            }
            cur = start;
            prev = None;
            continue;
        }
        let mut set = 0;
        loop {
            let base = if rel { cur } else { [0.0; 2] };
            let at = |p: [f64; 2]| [base[0] + p[0], base[1] + p[1]];
            let reflect = |cubic: bool| match prev {
                Some((was, c)) if was == cubic => [2.0 * cur[0] - c[0], 2.0 * cur[1] - c[1]],
                _ => cur,
            };
            let (seg, ctrl) = match cmd {
                b'M' => {
                    let p = at(lx.pair()?);
                    if set == 0 {
                        out.push(Subpath { start: p, segs: Vec::new(), closed: false });
                        (start, cur) = (p, p);
                        (None, None)
                    } else {
                        (Some(Seg::Line(p)), None)
                    }
                }
                b'L' => (Some(Seg::Line(at(lx.pair()?))), None),
                b'H' => (Some(Seg::Line([base[0] + lx.number()?, cur[1]])), None),
                b'V' => (Some(Seg::Line([cur[0], base[1] + lx.number()?])), None),
                b'C' => {
                    let [c1, c2, p] = [at(lx.pair()?), at(lx.pair()?), at(lx.pair()?)];
                    (Some(Seg::Cubic(c1, c2, p)), Some((true, c2)))
                }
                b'S' => {
                    let (c1, c2, p) = (reflect(true), at(lx.pair()?), at(lx.pair()?));
                    (Some(Seg::Cubic(c1, c2, p)), Some((true, c2)))
                }
                b'Q' => {
                    let [c, p] = [at(lx.pair()?), at(lx.pair()?)];
                    (Some(Seg::Quad(c, p)), Some((false, c)))
                }
                b'T' => {
                    let (c, p) = (reflect(false), at(lx.pair()?));
                    (Some(Seg::Quad(c, p)), Some((false, c)))
                }
                _ => {
                    let (rx, ry, rotation) = (lx.number()?, lx.number()?, lx.number()?);
                    let (large, sweep) = (lx.flag()?, lx.flag()?);
                    let p = at(lx.pair()?);
                    let segs = subpath(&mut out, cur);
                    arc(segs, cur, [rx, ry], rotation, large, sweep, p);
                    cur = p;
                    (None, None)
                }
            };
            if let Some(seg) = seg {
                let p = match seg {
                    Seg::Line(p) | Seg::Quad(_, p) | Seg::Cubic(_, _, p) => p,
                };
                subpath(&mut out, cur).push(seg);
                cur = p;
            }
            prev = ctrl;
            set += 1;
            // Another set of arguments, or the next command.
            lx.ws();
            let comma = lx.peek() == Some(b',');
            if comma {
                lx.i += 1;
                lx.ws();
            }
            match lx.peek() {
                Some(b'0'..=b'9' | b'.' | b'+' | b'-') => continue,
                _ if comma => return Err(format!("path data has a comma at byte {} that no number follows", lx.i)),
                _ => break,
            }
        }
    }
    // A moveto alone draws nothing; closed, it is a dot.
    out.retain(|s| !s.segs.is_empty() || s.closed);
    Ok(out)
}

/// The segments a segment from `cur` joins: the open subpath, or a new one
/// starting at `cur` after a `Z`.
fn subpath(out: &mut Vec<Subpath>, cur: [f64; 2]) -> &mut Vec<Seg> {
    if out.last().is_none_or(|s| s.closed) {
        out.push(Subpath { start: cur, segs: Vec::new(), closed: false });
    }
    &mut out.last_mut().expect("pushed").segs
}

struct Lexer<'a> {
    s: &'a [u8],
    i: usize,
}

impl Lexer<'_> {
    fn peek(&self) -> Option<u8> {
        self.s.get(self.i).copied()
    }

    fn ws(&mut self) {
        while matches!(self.peek(), Some(b' ' | b'\t' | b'\n' | b'\r' | 0x0c)) {
            self.i += 1;
        }
    }

    /// Whitespace, and a comma if one is there, before an argument.
    fn sep(&mut self) {
        self.ws();
        if self.peek() == Some(b',') {
            self.i += 1;
            self.ws();
        }
    }

    fn digits(&mut self) -> usize {
        let from = self.i;
        while self.peek().is_some_and(|c| c.is_ascii_digit()) {
            self.i += 1;
        }
        self.i - from
    }

    /// A number, its sign, fraction and exponent optional: `-.5e3`.
    fn number(&mut self) -> Result<f64, String> {
        self.sep();
        let from = self.i;
        if matches!(self.peek(), Some(b'+' | b'-')) {
            self.i += 1;
        }
        let mut n = self.digits();
        if self.peek() == Some(b'.') {
            self.i += 1;
            n += self.digits();
        }
        if n == 0 {
            return Err(format!("path data has no number at byte {from}, where one belongs"));
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            self.i += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.i += 1;
            }
            if self.digits() == 0 {
                return Err(format!("path data's number at byte {from} has an exponent with no digits"));
            }
        }
        let text = std::str::from_utf8(&self.s[from..self.i]).expect("ASCII");
        match text.parse::<f64>() {
            Ok(v) if v.is_finite() => Ok(v),
            _ => Err(format!("path data's number {text} at byte {from} isn't finite")),
        }
    }

    fn pair(&mut self) -> Result<[f64; 2], String> {
        Ok([self.number()?, self.number()?])
    }

    /// An arc's flag: a lone `0` or `1`, which may run into what follows.
    fn flag(&mut self) -> Result<bool, String> {
        self.sep();
        let at = self.i;
        let flag = match self.peek() {
            Some(b'0') => false,
            Some(b'1') => true,
            _ => return Err(format!("path data has no arc flag at byte {at}, where a 0 or 1 belongs")),
        };
        self.i += 1;
        Ok(flag)
    }
}

/// An arc from `p0` to `p1` as cubics of at most a quarter turn each, as SVG
/// says to (its implementation notes, F.6.5 and F.6.6): no segment if the
/// ends meet, a line if a radius is 0, radii scaled up if too small to reach.
fn arc(segs: &mut Vec<Seg>, p0: [f64; 2], radii: [f64; 2], rotation: f64, large: bool, sweep: bool, p1: [f64; 2]) {
    if p0 == p1 {
        return;
    }
    let [mut rx, mut ry] = radii.map(f64::abs);
    if rx == 0.0 || ry == 0.0 {
        segs.push(Seg::Line(p1));
        return;
    }
    let (sin, cos) = rotation.to_radians().sin_cos();
    let (dx, dy) = ((p0[0] - p1[0]) / 2.0, (p0[1] - p1[1]) / 2.0);
    let (x1, y1) = (cos * dx + sin * dy, -sin * dx + cos * dy);
    let reach = (x1 / rx).powi(2) + (y1 / ry).powi(2);
    if reach > 1.0 {
        rx *= reach.sqrt();
        ry *= reach.sqrt();
    }
    let (rx2, ry2) = (rx * rx, ry * ry);
    let num = rx2 * ry2 - rx2 * y1 * y1 - ry2 * x1 * x1;
    let den = rx2 * y1 * y1 + ry2 * x1 * x1;
    let k = (num / den).max(0.0).sqrt() * if large == sweep { -1.0 } else { 1.0 };
    let (cx1, cy1) = (k * rx * y1 / ry, -k * ry * x1 / rx);
    let centre = [cos * cx1 - sin * cy1 + (p0[0] + p1[0]) / 2.0, sin * cx1 + cos * cy1 + (p0[1] + p1[1]) / 2.0];
    let angle = |u: [f64; 2], v: [f64; 2]| (u[0] * v[1] - u[1] * v[0]).atan2(u[0] * v[0] + u[1] * v[1]);
    let u = [(x1 - cx1) / rx, (y1 - cy1) / ry];
    let theta = angle([1.0, 0.0], u);
    let mut delta = angle(u, [(-x1 - cx1) / rx, (-y1 - cy1) / ry]);
    if !sweep && delta > 0.0 {
        delta -= 2.0 * PI;
    } else if sweep && delta < 0.0 {
        delta += 2.0 * PI;
    }
    let n = (delta.abs() / FRAC_PI_2 - 1e-9).ceil().max(1.0) as usize;
    let step = delta / n as f64;
    let handle = 4.0 / 3.0 * (step / 4.0).tan();
    let place = |[x, y]: [f64; 2]| [centre[0] + rx * cos * x - ry * sin * y, centre[1] + rx * sin * x + ry * cos * y];
    for i in 0..n {
        let (s1, c1) = (theta + step * i as f64).sin_cos();
        let (s2, c2) = (theta + step * (i + 1) as f64).sin_cos();
        let end = if i + 1 == n { p1 } else { place([c2, s2]) };
        segs.push(Seg::Cubic(place([c1 - handle * s1, s1 + handle * c1]), place([c2 + handle * s2, s2 - handle * c2]), end));
    }
}

/// A subpath's points, its curves cut into pieces by Wang's formula: n
/// pieces of equal parameter for a curve of degree d stay within `tolerance`
/// when n² ≥ d (d - 1) / 8 · M / tolerance, M the largest second difference
/// of its control points. A closed subpath's last point, if it is back at the
/// first, is dropped. An error once `left` vertices run out.
fn flatten_subpath(s: &Subpath, tolerance: f64, left: &mut usize) -> Result<Vec<[f64; 2]>, String> {
    let mut pts = vec![s.start];
    let mut cur = s.start;
    let lerp = |a: [f64; 2], b: [f64; 2], t: f64| [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t];
    let second = |a: [f64; 2], b: [f64; 2], c: [f64; 2]| (a[0] - 2.0 * b[0] + c[0]).hypot(a[1] - 2.0 * b[1] + c[1]);
    for &seg in &s.segs {
        let (n, end) = match seg {
            Seg::Line(p) => (1.0, p),
            Seg::Quad(c, p) => ((0.25 * second(cur, c, p) / tolerance).sqrt().ceil(), p),
            Seg::Cubic(c1, c2, p) => ((0.75 * second(cur, c1, c2).max(second(c1, c2, p)) / tolerance).sqrt().ceil(), p),
        };
        let n = n.max(1.0);
        if n > *left as f64 {
            return Err(format!("path data past a part's {MAX_VERTICES} vertices at the size drawn"));
        }
        let n = n as usize;
        *left -= n;
        for i in 1..=n {
            let t = i as f64 / n as f64;
            pts.push(match seg {
                _ if i == n => end,
                Seg::Line(_) => end,
                Seg::Quad(c, p) => lerp(lerp(cur, c, t), lerp(c, p, t), t),
                Seg::Cubic(c1, c2, p) => {
                    let (a, b, c) = (lerp(cur, c1, t), lerp(c1, c2, t), lerp(c2, p, t));
                    lerp(lerp(a, b, t), lerp(b, c, t), t)
                }
            });
        }
        cur = end;
    }
    if s.closed && pts.len() > 1 && pts.first() == pts.last() {
        pts.pop();
    }
    Ok(pts)
}

/// Two subpaths, or one with itself where both are the same, whose edges
/// cross.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Crossing(pub(crate) usize, pub(crate) usize);

/// Path data's fill as polygons for [`crate::earcut::Earcut`]: indices into
/// `paths`, each subpath read as closed, an exterior and then its holes. The
/// subpaths must not cross, so they nest as a tree; each is then the boundary
/// between the area around it and the area inside it if the fill rule covers
/// one and not the other, an exterior where the inside is covered and a hole
/// where it isn't. A subpath inside an area it doesn't change, as a nested
/// one running the same way under `NonZero`, bounds nothing. Subpaths of
/// fewer than three points or no area are left out.
pub(crate) fn structure(paths: &[Vec<[f64; 2]>], rule: FillRule) -> Result<Vec<Vec<usize>>, Crossing> {
    let rings: Vec<usize> = (0..paths.len()).filter(|&i| paths[i].len() >= 3).collect();
    if let Some(c) = crossing(paths, &rings) {
        return Err(c);
    }
    let rings: Vec<usize> = rings.into_iter().filter(|&i| area(&paths[i]) != 0.0).collect();
    // Each ring's parent: the smallest larger ring holding it.
    let areas: Vec<f64> = rings.iter().map(|&i| area(&paths[i])).collect();
    let mut parent: Vec<Option<usize>> = vec![None; rings.len()];
    for (a, &i) in rings.iter().enumerate() {
        for (b, &j) in rings.iter().enumerate() {
            let smaller = parent[a].is_none_or(|p| areas[b].abs() < areas[p].abs());
            if areas[b].abs() > areas[a].abs() && smaller && inside(&paths[i], &paths[j]) {
                parent[a] = Some(b);
            }
        }
    }
    // Largest first, so a parent comes before its children. Each ring's
    // winding and depth inside it, whether its inside is covered, and the
    // polygon its inside belongs to if it is.
    let mut order: Vec<usize> = (0..rings.len()).collect();
    order.sort_by(|&a, &b| areas[b].abs().total_cmp(&areas[a].abs()));
    let mut winding = vec![0i32; rings.len()];
    let mut depth = vec![0u32; rings.len()];
    let mut covered = vec![false; rings.len()];
    let mut owner: Vec<Option<usize>> = vec![None; rings.len()];
    let mut polygons: Vec<Vec<usize>> = Vec::new();
    for &a in &order {
        let (w, d, around, above) = parent[a].map_or((0, 0, false, None), |p| (winding[p], depth[p], covered[p], owner[p]));
        winding[a] = w + if areas[a] > 0.0 { 1 } else { -1 };
        depth[a] = d + 1;
        covered[a] = match rule {
            FillRule::NonZero => winding[a] != 0,
            FillRule::EvenOdd => depth[a] % 2 == 1,
        };
        owner[a] = match (covered[a], around) {
            (true, false) => {
                polygons.push(vec![rings[a]]);
                Some(polygons.len() - 1)
            }
            (false, true) => {
                polygons[above.expect("a covered area has an exterior")].push(rings[a]);
                None
            }
            _ => above,
        };
    }
    Ok(polygons)
}

/// Twice the signed area, positive where the ring runs clockwise on screen
/// (Y down).
fn area(ring: &[[f64; 2]]) -> f64 {
    let n = ring.len();
    (0..n).map(|i| ring[i][0] * ring[(i + 1) % n][1] - ring[(i + 1) % n][0] * ring[i][1]).sum()
}

/// Whether ring `a`, which crosses no edge of `b`, lies inside it: decided by
/// its first point off `b`'s edges, or the middle of its first edge off them
/// where every point is on one.
fn inside(a: &[[f64; 2]], b: &[[f64; 2]]) -> bool {
    let n = a.len();
    let mids = (0..n).map(|i| [(a[i][0] + a[(i + 1) % n][0]) / 2.0, (a[i][1] + a[(i + 1) % n][1]) / 2.0]);
    a.iter().copied().chain(mids).find_map(|p| contains(b, p)).unwrap_or(false)
}

/// Whether `ring` holds `p`, by the crossing count, or `None` for a point on
/// its edge.
fn contains(ring: &[[f64; 2]], p: [f64; 2]) -> Option<bool> {
    let n = ring.len();
    let mut odd = false;
    for i in 0..n {
        let (a, b) = (ring[i], ring[(i + 1) % n]);
        if orient(a, b, p) == 0.0 && p[0] >= a[0].min(b[0]) && p[0] <= a[0].max(b[0]) && p[1] >= a[1].min(b[1]) && p[1] <= a[1].max(b[1]) {
            return None;
        }
        if (a[1] > p[1]) != (b[1] > p[1]) && p[0] < a[0] + (p[1] - a[1]) * (b[0] - a[0]) / (b[1] - a[1]) {
            odd = !odd;
        }
    }
    Some(odd)
}

fn orient(a: [f64; 2], b: [f64; 2], c: [f64; 2]) -> f64 {
    (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
}

/// The first two rings found whose edges cross, a ring with itself included:
/// each passes through the other's line, not only touches it. Edges swept in
/// order of their least X, so only edges whose X ranges overlap are tested.
fn crossing(paths: &[Vec<[f64; 2]>], rings: &[usize]) -> Option<Crossing> {
    let mut edges: Vec<(f64, f64, usize, usize)> = Vec::new();
    for &r in rings {
        let n = paths[r].len();
        for i in 0..n {
            let (a, b) = (paths[r][i], paths[r][(i + 1) % n]);
            edges.push((a[0].min(b[0]), a[0].max(b[0]), r, i));
        }
    }
    edges.sort_by(|a, b| a.0.total_cmp(&b.0));
    let ends = |r: usize, i: usize| {
        let n = paths[r].len();
        (paths[r][i], paths[r][(i + 1) % n])
    };
    for (k, &(_, max, r, i)) in edges.iter().enumerate() {
        let (a, b) = ends(r, i);
        for &(min2, _, s, j) in &edges[k + 1..] {
            if min2 > max {
                break;
            }
            let (c, d) = ends(s, j);
            if r == s && (i.abs_diff(j) <= 1 || i.abs_diff(j) == paths[r].len() - 1) {
                continue;
            }
            let (o1, o2) = (orient(a, b, c), orient(a, b, d));
            let (o3, o4) = (orient(c, d, a), orient(c, d, b));
            if o1 * o2 < 0.0 && o3 * o4 < 0.0 {
                return Some(Crossing(r.min(s), r.max(s)));
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    fn segs(d: &str) -> Vec<Seg> {
        parse(d).unwrap().into_iter().flat_map(|s| s.segs).collect()
    }

    fn close(a: [f64; 2], b: [f64; 2]) -> bool {
        (a[0] - b[0]).abs() < 1e-9 && (a[1] - b[1]).abs() < 1e-9
    }

    #[test]
    fn every_command_absolute_and_relative() {
        use Seg::*;
        assert_eq!(segs("M1 2 L3 4 H5 V6"), [Line([3.0, 4.0]), Line([5.0, 4.0]), Line([5.0, 6.0])]);
        assert_eq!(segs("m1 2 l3 4 h5 v6"), [Line([4.0, 6.0]), Line([9.0, 6.0]), Line([9.0, 12.0])]);
        assert_eq!(segs("M0 0 C1 1 2 1 3 0"), [Cubic([1.0, 1.0], [2.0, 1.0], [3.0, 0.0])]);
        assert_eq!(segs("M1 1 c1 1 2 1 3 0"), [Cubic([2.0, 2.0], [3.0, 2.0], [4.0, 1.0])]);
        // S reflects the last cubic's second control point, and a lone S its
        // own start.
        assert_eq!(segs("M0 0 C1 1 2 1 3 0 S5 -1 6 0")[1], Cubic([4.0, -1.0], [5.0, -1.0], [6.0, 0.0]));
        assert_eq!(segs("M0 0 C1 1 2 1 3 0 s2 -1 3 0")[1], Cubic([4.0, -1.0], [5.0, -1.0], [6.0, 0.0]));
        assert_eq!(segs("M0 0 S1 1 2 0"), [Cubic([0.0, 0.0], [1.0, 1.0], [2.0, 0.0])]);
        assert_eq!(segs("M0 0 Q1 1 2 0 T4 0"), [Quad([1.0, 1.0], [2.0, 0.0]), Quad([3.0, -1.0], [4.0, 0.0])]);
        assert_eq!(segs("M0 0 q1 1 2 0 t2 0"), [Quad([1.0, 1.0], [2.0, 0.0]), Quad([3.0, -1.0], [4.0, 0.0])]);
        // T after a cubic reflects nothing.
        assert_eq!(segs("M0 0 C1 1 2 1 3 0 T5 0")[1], Quad([3.0, 0.0], [5.0, 0.0]));
        assert!(matches!(segs("M0 0 A1 1 0 0 1 2 0")[..], [Cubic(..), Cubic(..)]));
        assert!(matches!(segs("M0 0 a1 1 0 0 1 2 0")[..], [Cubic(..), Cubic(..)]));
    }

    #[test]
    fn numbers_and_separators_as_svg_writes_them() {
        use Seg::*;
        // Signs and points end a number; commas sit anywhere between them.
        assert_eq!(segs("M0,0L1-2.5.5,1e1-1-1E-1"), [Line([1.0, -2.5]), Line([0.5, 10.0]), Line([-1.0, -0.1])]);
        // Repeated arguments repeat the command, and a moveto's are linetos.
        assert_eq!(segs("M0 0 1 1 2 2,3 3"), [Line([1.0, 1.0]), Line([2.0, 2.0]), Line([3.0, 3.0])]);
        assert_eq!(segs("m1 1 1 1"), [Line([2.0, 2.0])]);
        // Arc flags run into what follows.
        assert_eq!(segs("M0 0a1 1 0 012 0"), segs("M0 0 a1 1 0 0 1 2 0"));
        assert_eq!(segs(" \n\tM 0 0 L 1 1 \n"), [Line([1.0, 1.0])]);
        assert!(parse("").unwrap().is_empty());
    }

    #[test]
    fn subpaths_close_and_start_again() {
        let p = parse("M0 0 L1 0 L1 1 Z L5 5 M10 10 l1 0 z m1 1 l1 0").unwrap();
        assert_eq!(p.len(), 4);
        assert!(p[0].closed && !p[1].closed && p[2].closed && !p[3].closed);
        // A command after Z starts at the subpath's start; m after z is from
        // there too.
        assert_eq!(p[1].start, [0.0, 0.0]);
        assert_eq!(p[3].start, [11.0, 11.0]);
        // A moveto alone draws nothing; closed, or to where it is, it is a
        // dot.
        assert!(parse("M1 1 M2 2").unwrap().is_empty());
        let dots: Vec<_> = ["M1 1 Z", "M1 1 h0"].iter().map(|d| Part::path(d).unwrap().flatten(0.1).unwrap().paths).collect();
        assert_eq!(dots, [vec![vec![[1.0, 1.0]]], vec![vec![[1.0, 1.0], [1.0, 1.0]]]]);
    }

    #[test]
    fn path_data_is_read_strictly() {
        for (d, says) in [
            ("L1 1", "starts with 'L'"),
            ("M1", "no number"),
            ("M1 1 L", "no number"),
            ("M1 1 X2 2", "'X' at byte 5"),
            ("M1 1,", "comma"),
            ("M1e 1", "exponent"),
            ("M1 1 A1 1 0 2 0 3 3", "arc flag"),
            ("M1 1 L1e400 0", "isn't finite"),
            ("M1 1 Z 2 2", "'2' at byte 7"),
        ] {
            let err = parse(d).unwrap_err();
            assert!(err.contains(says), "{d}: {err}");
        }
    }

    #[test]
    fn arcs_lie_on_their_ellipse() {
        // A half circle of radius 10 about (10, 0), each way, and with radii
        // too small, which are scaled up to reach.
        for (d, sweep) in [("M0 0 A10 10 0 0 1 20 0", 1.0), ("M0 0 A10 10 0 0 0 20 0", -1.0), ("M0 0 A1 1 0 0 1 20 0", 1.0)] {
            let s = &parse(d).unwrap()[0];
            assert_eq!(s.segs.len(), 2, "{d}");
            let pts = flatten_subpath(s, 1e-4, &mut { MAX_VERTICES }).unwrap();
            for p in &pts {
                assert!(((p[0] - 10.0).hypot(p[1]) - 10.0).abs() < 0.01, "{d}: {p:?}");
            }
            // Clockwise on screen is through negative Y.
            assert!(pts[pts.len() / 2][1] * sweep < -9.9, "{d}: {:?}", pts[pts.len() / 2]);
            assert!(close(*pts.last().unwrap(), [20.0, 0.0]));
        }
        // Rotated, an ellipse of radii 10 and 5 turned 90° is 5 wide.
        let s = &parse("M0 0 A10 5 90 1 1 0 20").unwrap()[0];
        let pts = flatten_subpath(s, 1e-4, &mut { MAX_VERTICES }).unwrap();
        let widest = pts.iter().map(|p| p[0].abs()).fold(0.0, f64::max);
        assert!((widest - 5.0).abs() < 1e-3, "{widest}");
        // A full turn of four quarters, a zero radius a line, equal ends
        // nothing.
        assert_eq!(segs("M0 0 A5 5 0 1 1 0 0.0001").len(), 4);
        assert_eq!(segs("M0 0 A0 5 0 0 1 3 4"), [Seg::Line([3.0, 4.0])]);
        assert!(segs("M3 4 A5 5 0 0 1 3 4").is_empty());
    }

    #[test]
    fn flattening_stays_within_tolerance() {
        // A circle of radius 100 in four arcs, flattened to 0.1: every
        // segment's middle is within 0.1 of the circle, and not far inside.
        let s = &parse("M100 0 A100 100 0 0 1 0 100 A100 100 0 0 1 -100 0 A100 100 0 0 1 0 -100 A100 100 0 0 1 100 0 Z").unwrap()[0];
        for tolerance in [1.0, 0.1, 0.01] {
            let pts = flatten_subpath(s, tolerance, &mut { MAX_VERTICES }).unwrap();
            let worst = (0..pts.len())
                .map(|i| {
                    let (a, b) = (pts[i], pts[(i + 1) % pts.len()]);
                    100.0 - ((a[0] + b[0]) / 2.0).hypot((a[1] + b[1]) / 2.0)
                })
                .fold(0.0, f64::max);
            assert!(worst <= tolerance, "{tolerance}: {worst}");
            assert!(worst > tolerance / 8.0, "{tolerance}: {worst}, more pieces than needed");
            assert_ne!(pts.first(), pts.last());
        }
        let mut left = 10;
        assert!(flatten_subpath(s, 0.01, &mut left).is_err());
    }

    fn square(x: f64, y: f64, side: f64, clockwise: bool) -> String {
        if clockwise {
            format!("M{x} {y} h{side} v{side} h-{side} Z")
        } else {
            format!("M{x} {y} v{side} h{side} v-{side} Z")
        }
    }

    fn polygons(d: &str, rule: FillRule) -> Result<Vec<Vec<usize>>, Crossing> {
        let paths: Vec<_> = parse(d).unwrap().iter().map(|s| flatten_subpath(s, 0.1, &mut { MAX_VERTICES }).unwrap()).collect();
        structure(&paths, rule)
    }

    #[test]
    fn nested_subpaths_follow_the_fill_rule() {
        use FillRule::*;
        let opposite = square(0.0, 0.0, 10.0, true) + &square(2.0, 2.0, 6.0, false);
        let same = square(0.0, 0.0, 10.0, true) + &square(2.0, 2.0, 6.0, true);
        // A hole under both rules when it runs the other way; under NonZero
        // only an inner square running the same way covers what's covered.
        assert_eq!(polygons(&opposite, NonZero), Ok(vec![vec![0, 1]]));
        assert_eq!(polygons(&opposite, EvenOdd), Ok(vec![vec![0, 1]]));
        assert_eq!(polygons(&same, NonZero), Ok(vec![vec![0]]));
        assert_eq!(polygons(&same, EvenOdd), Ok(vec![vec![0, 1]]));
        // An island in the hole is a polygon of its own, and two side by
        // side are two.
        let island = opposite.clone() + &square(4.0, 4.0, 2.0, true);
        assert_eq!(polygons(&island, NonZero), Ok(vec![vec![0, 1], vec![2]]));
        let apart = square(0.0, 0.0, 1.0, true) + &square(5.0, 0.0, 1.0, false);
        assert_eq!(polygons(&apart, NonZero), Ok(vec![vec![0], vec![1]]));
        // Listed inside first, the same.
        let inner_first = square(2.0, 2.0, 6.0, false) + &square(0.0, 0.0, 10.0, true);
        assert_eq!(polygons(&inner_first, EvenOdd), Ok(vec![vec![1, 0]]));
        // A hole touching its exterior's edge is still inside it.
        let touching = square(0.0, 0.0, 10.0, true) + &square(0.0, 2.0, 6.0, false);
        assert_eq!(polygons(&touching, NonZero), Ok(vec![vec![0, 1]]));
    }

    #[test]
    fn crossing_subpaths_are_found() {
        let overlap = square(0.0, 0.0, 10.0, true) + &square(5.0, 5.0, 10.0, true);
        assert_eq!(polygons(&overlap, FillRule::NonZero), Err(Crossing(0, 1)));
        assert_eq!(polygons("M0 0 L10 10 L10 0 L0 20 Z", FillRule::NonZero), Err(Crossing(0, 0)));
        // Sharing an edge, or a corner, is not crossing.
        let sharing = square(0.0, 0.0, 10.0, true) + &square(10.0, 0.0, 10.0, true) + &square(20.0, 10.0, 1.0, true);
        assert_eq!(polygons(&sharing, FillRule::NonZero), Ok(vec![vec![0], vec![1], vec![2]]));
        let part = Part::path(&overlap).unwrap();
        assert!(part.flatten(0.1).unwrap_err().contains("subpaths 0 and 1 cross"));
        let mut unfilled = part.clone();
        unfilled.fill = Paint::None;
        assert!(unfilled.flatten(0.1).unwrap().polygons.is_empty());
    }

    /// Little-endian WKB for a polygon of `rings`, each closed.
    fn wkb_polygon(rings: &[&[[f64; 2]]]) -> Vec<u8> {
        let mut b = vec![1];
        b.extend(3u32.to_le_bytes());
        b.extend((rings.len() as u32).to_le_bytes());
        for ring in rings {
            b.extend((ring.len() as u32 + 1).to_le_bytes());
            for p in ring.iter().chain(&ring[..1]) {
                b.extend(p[0].to_le_bytes());
                b.extend(p[1].to_le_bytes());
            }
        }
        b
    }

    fn wkb_point(p: [f64; 2]) -> Vec<u8> {
        let mut b = vec![1];
        b.extend(1u32.to_le_bytes());
        b.extend(p[0].to_le_bytes());
        b.extend(p[1].to_le_bytes());
        b
    }

    fn disc(cx: f64, cy: f64, r: f64, n: usize) -> Vec<[f64; 2]> {
        (0..n).map(|i| (i as f64 * 2.0 * PI / n as f64).sin_cos()).map(|(s, c)| [cx + r * c, cy + r * s]).collect()
    }

    #[test]
    fn geometry_parts_come_through_the_wkb_reader() {
        let outer = disc(12.0, 12.0, 10.0, 64);
        let hole = disc(12.0, 12.0, 4.0, 32);
        let mut g = Geometry::new();
        crate::wkb::read(&wkb_polygon(&[&outer, &hole]), &mut g).unwrap();
        g.begin_line();
        g.points(&[[0.0, 0.0], [24.0, 24.0]]);
        g.end_line();
        crate::wkb::read(&wkb_point([12.0, 9.0]), &mut g).unwrap();
        let part = Part::geometry(g).unwrap();
        assert_eq!(part.path_data(), None);
        let flat = part.flatten(0.1).unwrap();
        // The closing point dropped, every other vertex kept, and the point
        // a dot.
        assert_eq!(flat.paths.iter().map(Vec::len).collect::<Vec<_>>(), [64, 32, 2, 1]);
        assert_eq!(flat.paths[3], [[12.0, 9.0]]);
        assert_eq!(flat.closed, [true, true, false, false]);
        assert_eq!(flat.polygons, [vec![0, 1]]);
    }

    #[test]
    fn geometry_a_symbol_cant_draw_is_refused() {
        let mut g = Geometry::new();
        g.begin_line();
        g.points(&[[0.0, 0.0], [f64::NAN, 1.0]]);
        g.end_line();
        assert!(Part::geometry(g).unwrap_err().contains("finite"));
        let mut g = Geometry::new();
        g.point([f64::INFINITY, 1.0]);
        assert!(Part::geometry(g).unwrap_err().contains("finite"));
        let mut g = Geometry::new();
        g.begin_line();
        g.points(&vec![[0.0, 0.0]; MAX_VERTICES]);
        g.end_line();
        g.point([0.0, 0.0]);
        assert!(Part::geometry(g).unwrap_err().contains("16385 vertices, past a part's 16384"));
        // An exterior too small to be one takes its holes with it.
        let mut g = Geometry::new();
        crate::wkb::read(&wkb_polygon(&[&[[0.0, 0.0], [1.0, 1.0]], &disc(0.0, 0.0, 1.0, 8)]), &mut g).unwrap();
        let Shape::Geometry { polygons, .. } = Part::geometry(g).unwrap().shape else { panic!() };
        assert!(polygons.is_empty());
    }

    #[test]
    fn facets_are_named_at_the_size_drawn() {
        // A disc of radius 30 pixels in a box drawn 60 pixels across: in 32
        // segments its gap is about 0.14 pixels, in 128 under 0.01.
        let part = |n: usize| {
            let mut g = Geometry::new();
            crate::wkb::read(&wkb_polygon(&[&disc(30.0, 30.0, 30.0, n)]), &mut g).unwrap();
            Part::geometry(g).unwrap()
        };
        let v = Vector::new([0.0, 0.0, 60.0, 60.0], vec![part(32), part(128), Part::path("M0 0 A30 30 0 0 1 60 0").unwrap()]).unwrap();
        assert_eq!(v.facets(60.0), [0]);
        // Printed twenty times larger, the finer disc shows them too; drawn
        // a quarter the size, neither.
        assert_eq!(v.facets(1200.0), [0, 1]);
        assert!(v.facets(15.0).is_empty());
        // A square's corners turn by 90°, and are corners.
        let mut g = Geometry::new();
        crate::wkb::read(&wkb_polygon(&[&[[0.0, 0.0], [60.0, 0.0], [60.0, 60.0], [0.0, 60.0]]]), &mut g).unwrap();
        assert!(Vector::new([0.0, 0.0, 60.0, 60.0], vec![Part::geometry(g).unwrap()]).unwrap().facets(1e4).is_empty());
    }

    #[test]
    fn a_vector_symbol_checks_its_box_and_parts() {
        let dot = || Part::path("M0 0 h1 v1 h-1 Z").unwrap();
        assert!(Vector::new([0.0, 0.0, 0.0, 1.0], vec![dot()]).is_err());
        assert!(Vector::new([f64::NAN, 0.0, 1.0, 1.0], vec![dot()]).is_err());
        assert!(Vector::new([0.0, 0.0, 1.0, 1.0], vec![dot(); MAX_PARTS + 1]).unwrap_err().contains("65 parts"));
        let mut bad = dot();
        bad.stroke_width = -1.0;
        assert!(Vector::new([0.0, 0.0, 1.0, 1.0], vec![dot(), bad]).unwrap_err().contains("part 1"));
        let mut bad = dot();
        bad.stroke = Paint::Colour([f32::NAN, 0.0, 0.0, 1.0]);
        assert!(Vector::new([0.0, 0.0, 1.0, 1.0], vec![bad]).is_err());
        let v = Vector::new([0.0, 0.0, 1.0, 1.0], vec![dot(); MAX_PARTS]).unwrap();
        assert_eq!(v.flatten(24.0).unwrap().len(), MAX_PARTS);
        assert_eq!(Part::path("M0 0 h1").unwrap().path_data(), Some("M0 0 h1"));
    }

    /// § CHECKS, /Vector symbols, from data and SVG/: over public icon
    /// sets, how many icons hold only what `Symbol::vector_from_svg` would
    /// accept, how many fill subpaths that cross (§ OPEN QUESTIONS 7), and
    /// the parts and vertices the caps must allow, flattened at 256 pixels.
    /// `NAZCA_ICONS` names a file of lines `set<TAB>directory`; run with
    /// `cargo test --release --features symbols -- --ignored icon_sets`.
    #[cfg(feature = "symbols")]
    #[test]
    #[ignore]
    fn icon_sets() {
        use std::collections::BTreeMap;
        use usvg::tiny_skia_path::PathSegment;
        let list = std::fs::read_to_string(std::env::var("NAZCA_ICONS").expect("NAZCA_ICONS")).unwrap();
        let mut sets: BTreeMap<String, Vec<std::path::PathBuf>> = BTreeMap::new();
        for line in list.lines().filter(|l| !l.trim().is_empty()) {
            let (set, dir) = line.split_once('\t').unwrap();
            for entry in std::fs::read_dir(dir).unwrap() {
                let path = entry.unwrap().path();
                if path.extension().is_some_and(|e| e == "svg") {
                    sets.entry(set.to_string()).or_default().push(path);
                }
            }
        }
        let mut options = usvg::Options::default();
        options.image_href_resolver.resolve_string = Box::new(|_, _| None);
        println!("set\ticons\taccepted\tcrossing\tself\tat 1/100\trules differ\tparts p99/max\tvertices p99/max\trefused by");
        for (set, files) in &sets {
            let (mut accepted, mut crossing, mut selfx, mut rules, mut still) = (0, 0, 0, 0, 0);
            let mut examples = Vec::new();
            let (mut parts, mut vertices) = (Vec::new(), Vec::new());
            let mut refused: BTreeMap<&str, usize> = BTreeMap::new();
            for file in files {
                let Ok(tree) = usvg::Tree::from_str(&std::fs::read_to_string(file).unwrap(), &options) else {
                    *refused.entry("unreadable").or_default() += 1;
                    continue;
                };
                let tolerance = FACET_PX * tree.size().width().max(tree.size().height()) as f64 / 256.0;
                let mut why: Vec<&str> = Vec::new();
                let mut paths = Vec::new();
                let mut stack = vec![tree.root()];
                while let Some(g) = stack.pop() {
                    if g.clip_path().is_some() {
                        why.push("clip path");
                    }
                    if g.mask().is_some() {
                        why.push("mask");
                    }
                    if !g.filters().is_empty() {
                        why.push("filter");
                    }
                    if g.opacity().get() < 1.0 {
                        why.push("group opacity");
                    }
                    for node in g.children() {
                        match node {
                            usvg::Node::Group(g) => stack.push(g),
                            usvg::Node::Path(p) => paths.push(p.clone()),
                            usvg::Node::Image(_) => why.push("image"),
                            usvg::Node::Text(_) => why.push("text"),
                        }
                    }
                }
                let (mut crosses, mut crosses_self, mut differ, mut fine) = (false, false, false, false);
                let mut most = 0;
                for p in &paths {
                    let solid = |paint: &usvg::Paint| matches!(paint, usvg::Paint::Color(_));
                    if p.fill().is_some_and(|f| !solid(f.paint())) || p.stroke().is_some_and(|s| !solid(s.paint())) {
                        why.push("gradient or pattern");
                    }
                    if let Some(s) = p.stroke() {
                        if s.dasharray().is_some() {
                            why.push("dashed stroke");
                        }
                        if s.linecap() != usvg::LineCap::Round || s.linejoin() != usvg::LineJoin::Round {
                            why.push("stroke not round");
                        }
                    }
                    let Some(data) = p.data().clone().transform(p.abs_transform()) else { continue };
                    let mut subpaths: Vec<Subpath> = Vec::new();
                    let mut cur = [0.0; 2];
                    let xy = |p: usvg::tiny_skia_path::Point| [p.x as f64, p.y as f64];
                    for seg in data.segments() {
                        let seg = match seg {
                            PathSegment::MoveTo(p) => {
                                cur = xy(p);
                                subpaths.push(Subpath { start: cur, segs: Vec::new(), closed: false });
                                continue;
                            }
                            PathSegment::Close => {
                                if let Some(s) = subpaths.last_mut() {
                                    s.closed = true;
                                }
                                continue;
                            }
                            PathSegment::LineTo(p) => Seg::Line(xy(p)),
                            PathSegment::QuadTo(c, p) => Seg::Quad(xy(c), xy(p)),
                            PathSegment::CubicTo(c1, c2, p) => Seg::Cubic(xy(c1), xy(c2), xy(p)),
                        };
                        subpath(&mut subpaths, cur).push(seg);
                        cur = match seg {
                            Seg::Line(p) | Seg::Quad(_, p) | Seg::Cubic(_, _, p) => p,
                        };
                    }
                    subpaths.retain(|s| !s.segs.is_empty());
                    let mut left = usize::MAX;
                    let flat: Vec<_> = subpaths.iter().map(|s| flatten_subpath(s, tolerance, &mut left).unwrap()).collect();
                    most = most.max(flat.iter().map(Vec::len).sum::<usize>());
                    if p.fill().is_some() {
                        let finer = || {
                            let mut left = usize::MAX;
                            let flat: Vec<_> = subpaths.iter().map(|s| flatten_subpath(s, tolerance / 100.0, &mut left).unwrap()).collect();
                            structure(&flat, FillRule::NonZero).is_err()
                        };
                        match structure(&flat, FillRule::NonZero) {
                            Err(Crossing(a, b)) => {
                                *if a == b { &mut crosses_self } else { &mut crosses } = true;
                                fine |= finer();
                            }
                            Ok(nonzero) => differ |= structure(&flat, FillRule::EvenOdd) != Ok(nonzero),
                        }
                    }
                }
                why.sort();
                why.dedup();
                for w in &why {
                    *refused.entry(w).or_default() += 1;
                }
                if why.is_empty() {
                    accepted += 1;
                    crossing += crosses as usize;
                    still += fine as usize;
                    if (crosses || crosses_self) && examples.len() < 4 {
                        examples.push(file.file_stem().unwrap().to_string_lossy().into_owned());
                    }
                    selfx += crosses_self as usize;
                    rules += differ as usize;
                    parts.push(paths.len());
                    vertices.push(most);
                }
            }
            parts.sort();
            vertices.sort();
            let p99 = |v: &[usize]| v.get(v.len() * 99 / 100).copied().unwrap_or(0);
            println!(
                "{set}\t{}\t{accepted}\t{crossing}\t{selfx}\t{still}\t{rules}\t{}/{}\t{}/{}\t{refused:?}\t{examples:?}",
                files.len(),
                p99(&parts),
                parts.last().unwrap_or(&0),
                p99(&vertices),
                vertices.last().unwrap_or(&0)
            );
        }
    }
}
