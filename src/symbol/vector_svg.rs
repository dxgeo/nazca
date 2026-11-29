//! Vector symbols read from SVG markup through `usvg`, with the `symbols`
//! feature (`../../plans/custom-symbols.org` § Later: vector symbols).
//!
//! `usvg` resolves the markup's shapes, transforms, `<use>`s and styles to
//! paths, so any SVG made only of paths with solid fills and strokes reads
//! as one: each path a [`Part`] of path data in the root's units, its
//! transform applied, and the root's size the box. What it holds besides is
//! refused by name, and drawn as pixels by `Symbol::from_svg` instead:
//!
//! - *Paint other than a solid colour*: a gradient or a pattern.
//! - *Strokes other than round*: a cap or a join not round, or a dash, since
//!   a part's stroke has round ends and joins. And a stroke under a
//!   transform that stretches or skews it, which no width describes.
//! - *Groups that composite*: a clip path, a mask, a filter, an opacity of
//!   their own or a blend mode, which parts laid in order can't.
//! - *Images and text.*
//!
//! `currentColor` is the class's `fill` slot ([`Paint::Fill`]), as a mask's
//! `currentColor` takes the class's fill through `Symbol::from_svg`, so one
//! icon serves every class's colour; other colours stay as they are. It is
//! found by reading the markup twice under two `color`s and seeing which
//! paints change, so no colour an icon uses can be mistaken for it. One
//! painted translucent is refused, since the slot is opaque.

use super::vector::{FillRule, Paint, Part, Vector};
use std::fmt::Write;
use usvg::tiny_skia_path::PathSegment;

/// Why markup isn't read as a vector symbol: what it holds that a vector
/// symbol can't draw, each named once, or an error.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum Unread {
    Refused(Vec<&'static str>),
    Error(String),
}

impl std::fmt::Display for Unread {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        match self {
            Unread::Refused(why) => write!(f, "SVG a vector symbol can't draw, for its {}: `Symbol::from_svg` draws it as pixels", why.join(", ")),
            Unread::Error(e) => f.write_str(e),
        }
    }
}

/// `markup` as a vector symbol's box and parts (see the module docs).
pub(crate) fn read(markup: &str) -> Result<Vector, Unread> {
    let parse = |colour: &str| {
        let mut options = usvg::Options::default();
        // Nazca reads no files.
        options.image_href_resolver.resolve_string = Box::new(|_, _| None);
        options.style_sheet = Some(format!("* {{ color: {colour} }}"));
        usvg::Tree::from_str(markup, &options).map_err(|e| Unread::Error(format!("SVG markup nazca can't read: {e}")))
    };
    let (black, white) = (parse("black")?, parse("white")?);
    let mut why = Vec::new();
    let (mut paths, mut others) = (Vec::new(), Vec::new());
    walk(black.root(), &mut paths, &mut why);
    walk(white.root(), &mut others, &mut Vec::new());
    if paths.len() != others.len() {
        return Err(Unread::Error("SVG markup read differently under two colours".into()));
    }
    let mut parts = Vec::new();
    for (p, other) in paths.iter().zip(&others) {
        if !p.is_visible() {
            continue;
        }
        let ts = p.abs_transform();
        let Some(data) = p.data().clone().transform(ts) else { continue };
        let d = path_data(&data);
        if d.is_empty() {
            continue;
        }
        let fill = match (p.fill(), other.fill()) {
            (Some(f), Some(o)) => paint(f.paint(), o.paint(), f.opacity().get(), &mut why).map(|paint| (paint, f.rule())),
            _ => None,
        };
        let stroke = match (p.stroke(), other.stroke()) {
            (Some(s), Some(o)) => {
                if s.dasharray().is_some() {
                    why.push("dashed stroke");
                }
                if s.linecap() != usvg::LineCap::Round || s.linejoin() != usvg::LineJoin::Round {
                    why.push("stroke not round");
                }
                // Its width scales with a transform that keeps shapes:
                // columns alike in length and square to each other.
                let (a, b) = ((ts.sx as f64).hypot(ts.ky as f64), (ts.kx as f64).hypot(ts.sy as f64));
                let dot = ts.sx as f64 * ts.kx as f64 + ts.ky as f64 * ts.sy as f64;
                if (a - b).abs() > 1e-4 * a.max(b) || dot.abs() > 1e-4 * a * b {
                    why.push("stroke stretched or skewed");
                }
                paint(s.paint(), o.paint(), s.opacity().get(), &mut why).map(|paint| (paint, (s.width().get() as f64 * a) as f32))
            }
            _ => None,
        };
        let part = |fill: Option<(Paint, usvg::FillRule)>, stroke: Option<(Paint, f32)>| {
            let mut part = Part::path(&d).map_err(|e| Unread::Error(format!("a path usvg wrote that nazca can't read: {e}")))?;
            part.fill = fill.map_or(Paint::None, |f| f.0);
            if let Some((_, usvg::FillRule::EvenOdd)) = fill {
                part.fill_rule = FillRule::EvenOdd;
            }
            if let Some((paint, width)) = stroke {
                (part.stroke, part.stroke_width) = (paint, width);
            }
            Ok(part)
        };
        match (fill, stroke) {
            (None, None) => {}
            (Some(_), Some(_)) if p.paint_order() == usvg::PaintOrder::StrokeAndFill => {
                parts.push(part(None, stroke)?);
                parts.push(part(fill, None)?);
            }
            _ => parts.push(part(fill, stroke)?),
        }
    }
    if !why.is_empty() {
        why.sort();
        why.dedup();
        return Err(Unread::Refused(why));
    }
    let size = black.size();
    Vector::new([0.0, 0.0, size.width() as f64, size.height() as f64], parts).map_err(Unread::Error)
}

/// A path's paint, read under two `color`s as `paint` and `other`: its
/// colour at `opacity`, or the fill slot where it is `currentColor`, which
/// changes between them; `None`, naming why in `why`, for any other paint.
fn paint(paint: &usvg::Paint, other: &usvg::Paint, opacity: f32, why: &mut Vec<&'static str>) -> Option<Paint> {
    match (paint, other) {
        (usvg::Paint::Color(c), usvg::Paint::Color(o)) if c == o => Some(Paint::Colour([c.red as f32 / 255.0, c.green as f32 / 255.0, c.blue as f32 / 255.0, opacity])),
        (usvg::Paint::Color(_), usvg::Paint::Color(_)) if opacity < 1.0 => {
            why.push("translucent currentColor");
            None
        }
        (usvg::Paint::Color(_), usvg::Paint::Color(_)) => Some(Paint::Fill),
        _ => {
            why.push("gradient or pattern");
            None
        }
    }
}

/// The paths under `group` in the order they are drawn, naming in `why`
/// what else it holds that a vector symbol can't draw.
fn walk(group: &usvg::Group, paths: &mut Vec<usvg::Path>, why: &mut Vec<&'static str>) {
    if group.clip_path().is_some() {
        why.push("clip path");
    }
    if group.mask().is_some() {
        why.push("mask");
    }
    if !group.filters().is_empty() {
        why.push("filter");
    }
    if group.opacity().get() < 1.0 {
        why.push("group opacity");
    }
    if group.blend_mode() != usvg::BlendMode::Normal {
        why.push("blend mode");
    }
    for node in group.children() {
        match node {
            usvg::Node::Group(g) => walk(g, paths, why),
            usvg::Node::Path(p) => paths.push(p.as_ref().clone()),
            usvg::Node::Image(_) => why.push("image"),
            usvg::Node::Text(_) => why.push("text"),
        }
    }
}

/// Path data for `path`, in its own coordinates, as [`Part::path`] reads it.
fn path_data(path: &usvg::tiny_skia_path::Path) -> String {
    let mut d = String::new();
    for seg in path.segments() {
        let _ = match seg {
            PathSegment::MoveTo(p) => write!(d, "M{} {}", p.x, p.y),
            PathSegment::LineTo(p) => write!(d, "L{} {}", p.x, p.y),
            PathSegment::QuadTo(c, p) => write!(d, "Q{} {} {} {}", c.x, c.y, p.x, p.y),
            PathSegment::CubicTo(c1, c2, p) => write!(d, "C{} {} {} {} {} {}", c1.x, c1.y, c2.x, c2.y, p.x, p.y),
            PathSegment::Close => write!(d, "Z"),
        };
    }
    d
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::symbol::{Kind, Symbol};

    fn svg(body: &str) -> String {
        format!(r#"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" width="48" height="48">{body}</svg>"#)
    }

    #[test]
    fn paths_are_parts_in_the_roots_units() {
        let markup = svg(concat!(
            r#"<g transform="translate(2 2)"><path d="M0 0h4v4h-4z" fill="currentColor" fill-rule="evenodd"/></g>"#,
            r##"<circle cx="12" cy="12" r="4" fill="none" stroke="#ff0000" stroke-opacity="0.5" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round"/>"##,
            r##"<rect x="16" y="16" width="4" height="4" fill="#00f" stroke="currentColor" stroke-linecap="round" stroke-linejoin="round" paint-order="stroke"/>"##,
            r#"<path d="M0 0h1" stroke="red" visibility="hidden"/>"#
        ));
        let v = read(&markup).unwrap();
        // The root's size is the box: the view box scaled by 2 into it.
        assert_eq!(v.view_box(), [0.0, 0.0, 48.0, 48.0]);
        let parts = v.parts();
        assert_eq!(parts.len(), 4);
        assert_eq!(parts[0].path_data(), Some("M4 4L12 4L12 12L4 12Z"));
        assert_eq!((parts[0].fill, parts[0].stroke, parts[0].fill_rule), (Paint::Fill, Paint::None, FillRule::EvenOdd));
        assert_eq!((parts[1].fill, parts[1].stroke, parts[1].stroke_width), (Paint::None, Paint::Colour([1.0, 0.0, 0.0, 0.5]), 3.0));
        // Stroked before it is filled: two parts, the stroke first.
        assert_eq!((parts[2].fill, parts[2].stroke), (Paint::None, Paint::Fill));
        assert_eq!((parts[3].fill, parts[3].stroke), (Paint::Colour([0.0, 0.0, 1.0, 1.0]), Paint::None));
        let symbol = Symbol::vector_from_svg(&markup).unwrap();
        assert_eq!((symbol.kind, symbol.anchor), (Kind::Vector, [0.5, 0.5]));
    }

    #[test]
    fn what_a_vector_symbol_cant_draw_is_refused_by_name() {
        let refused = |body: &str| match read(&svg(body)) {
            Err(Unread::Refused(why)) => why,
            other => panic!("{body}: {other:?}"),
        };
        let round = r#"stroke-linecap="round" stroke-linejoin="round""#;
        assert_eq!(refused(r##"<defs><linearGradient id="a"><stop offset="0" stop-color="red"/><stop offset="1" stop-color="blue"/></linearGradient></defs><rect width="9" height="9" fill="url(#a)"/>"##), ["gradient or pattern"]);
        assert_eq!(refused(r##"<defs><clipPath id="c"><rect width="4" height="4"/></clipPath></defs><rect width="9" height="9" clip-path="url(#c)"/>"##), ["clip path"]);
        assert_eq!(refused(r#"<g opacity="0.5"><rect width="9" height="9"/><rect x="5" width="9" height="9"/></g>"#), ["group opacity"]);
        assert_eq!(refused(&format!(r#"<path d="M0 0h9" stroke="red" stroke-dasharray="2 1" {round}/>"#)), ["dashed stroke"]);
        assert_eq!(refused(r#"<path d="M0 0h9" stroke="red"/>"#), ["stroke not round"]);
        assert_eq!(refused(&format!(r#"<path d="M0 0h9" stroke="red" transform="scale(1 2)" {round}/>"#)), ["stroke stretched or skewed"]);
        assert_eq!(refused(r#"<rect width="9" height="9" fill="currentColor" fill-opacity="0.5"/>"#), ["translucent currentColor"]);
        assert_eq!(refused(r#"<image width="9" height="9" href="data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR4nGNgYGD4DwABBAEAwS2OUAAAAABJRU5ErkJggg=="/>"#), ["image"]);
        // Each named once, sorted, and the message says what draws it.
        let message = Symbol::vector_from_svg(&svg(r#"<g opacity="0.5"><rect width="9" height="9"/><path d="M0 0h9" stroke="red"/><path d="M0 9h9" stroke="red"/></g>"#)).unwrap_err();
        assert_eq!(message, "SVG a vector symbol can't draw, for its group opacity, stroke not round: `Symbol::from_svg` draws it as pixels");
        assert!(Symbol::vector_from_svg("<svg").unwrap_err().starts_with("SVG markup nazca can't read"));
        // A turn and a uniform scale keep a stroke's shape.
        let turned = read(&svg(&format!(r#"<path d="M0 0h9" stroke="red" transform="rotate(30) scale(3)" {round}/>"#))).unwrap();
        assert!((turned.parts()[0].stroke_width - 6.0).abs() < 1e-4);
    }

    #[test]
    fn drawn_it_agrees_with_resvg() {
        // A filled pin with a hole, a stroked icon in currentColor, and a
        // turned, scaled group with an evenodd star over a translucent disc.
        let icons = [
            r#"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 32 48"><path fill="currentColor" fill-rule="evenodd" d="M16 46.5 3.243 22.893A14.5 14.5 0 1 1 28.757 22.893ZM16 10.5a5.5 5.5 0 1 0 0 11 5.5 5.5 0 1 0 0-11Z"/></svg>"#.to_string(),
            svg(r#"<path d="M3 12h18M12 3v18M5 5l14 14" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>"#),
            svg(r##"<circle cx="12" cy="12" r="10" fill="#3a6" fill-opacity="0.6"/><g transform="rotate(20 12 12) scale(0.9)"><path d="M12 2 18 21 2 9H22L6 21Z" fill="#c22" fill-rule="evenodd"/></g>"##),
        ];
        for markup in &icons {
            for size in [24.0, 64.0] {
                let vector = Symbol::vector_from_svg(markup).unwrap().rasterize(size, 1.0, [0.0, 0.0, 0.0, 1.0], [0.0; 4]).unwrap();
                let pixels = Symbol::from_svg(markup, size, 1.0, Kind::Colour).unwrap();
                assert_eq!((vector.width(), vector.height()), (pixels.width(), pixels.height()));
                // Premultiplied, so a transparent pixel's colour counts for
                // nothing.
                let pm = |p: &[u8]| -> Vec<f64> { p.chunks_exact(4).flat_map(|c| [0, 1, 2, 3].map(|i| if i == 3 { c[3] as f64 } else { c[i] as f64 * c[3] as f64 / 255.0 })).collect() };
                let (a, b) = (pm(vector.pixels()), pm(pixels.pixels()));
                let mean = a.iter().zip(&b).map(|(a, b)| (a - b).abs()).sum::<f64>() / a.len() as f64;
                assert!(mean < 2.0, "{markup} at {size}: on average {mean:.2} of 255 apart");
            }
        }
    }
}
