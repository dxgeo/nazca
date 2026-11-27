//! Vector symbols as triangles and segments, for the GPU's feathered route
//! (`../../plans/custom-symbols.org` § OPEN QUESTIONS 7), standard library
//! only. Built beside the atlas route for the spike to compare the two; one
//! goes when the question settles.
//!
//! - *A fill is triangles*, its polygons from [`super::vector::structure`]
//!   through `earcut`, so path data whose subpaths cross is refused, naming
//!   them: the union that would split them isn't built.
//! - *Its edges are its rings' segments*, drawn a pixel wide outside the
//!   fill to smooth it, as the fill's triangles leave it jagged.
//! - *A stroke is segments*, round ended, a point one of no length: a dot.
//!
//! Coordinates are fractions of the box, Y down, as a marker's corners are
//! fractions of its image; a stroke's half width is a fraction of the box's
//! longest side, as the point size is its length in pixels.

// Drawn from by the `gl` backend alone.
#![cfg_attr(not(feature = "gl"), allow(dead_code))]

use super::vector::{Paint, Vector};
use crate::earcut::Earcut;

/// A vector symbol's parts, ready to draw first to last.
#[derive(Debug, Clone, Default, PartialEq)]
pub(crate) struct Feathered {
    pub(crate) parts: Vec<FeatheredPart>,
}

/// One part: its fill's triangles and edges, and its stroke's segments.
#[derive(Debug, Clone, Default, PartialEq)]
pub(crate) struct FeatheredPart {
    pub(crate) fill: Paint,
    /// Three corners a triangle.
    pub(crate) triangles: Vec<[f32; 2]>,
    /// The fill's rings, a segment an edge, as (x0, y0, x1, y1).
    pub(crate) edges: Vec<[f32; 4]>,
    pub(crate) stroke: Paint,
    /// Half the stroke's width, 0 for none.
    pub(crate) half: f32,
    pub(crate) strokes: Vec<[f32; 4]>,
}

/// `vector`'s parts as triangles and segments, its curves flattened for its
/// longest side drawn at `size_px`. An error naming the first part that
/// can't be: past [`super::vector::MAX_VERTICES`], or path data whose
/// subpaths cross.
pub(crate) fn feather(vector: &Vector, size_px: f64) -> Result<Feathered, String> {
    let [x0, y0, bw, bh] = vector.view_box();
    let longest = bw.max(bh);
    let at = |p: [f64; 2]| [((p[0] - x0) / bw) as f32, ((p[1] - y0) / bh) as f32];
    let segment = |a: [f64; 2], b: [f64; 2]| {
        let (a, b) = (at(a), at(b));
        [a[0], a[1], b[0], b[1]]
    };
    let mut earcut = Earcut::new();
    let mut parts = Vec::new();
    for (part, flat) in vector.parts().iter().zip(vector.flatten(size_px)?) {
        let mut out = FeatheredPart { fill: part.fill, stroke: part.stroke, ..FeatheredPart::default() };
        if part.fill != Paint::None {
            for polygon in &flat.polygons {
                let mut pts = Vec::new();
                let mut rings = Vec::new();
                for &r in polygon {
                    let ring = &flat.paths[r];
                    rings.push(pts.len()..pts.len() + ring.len());
                    pts.extend_from_slice(ring);
                    let n = ring.len();
                    out.edges.extend((0..n).map(|i| segment(ring[i], ring[(i + 1) % n])));
                }
                let mut indices = Vec::new();
                earcut.triangulate(&pts, &rings, &mut indices);
                out.triangles.extend(indices.iter().map(|&i| at(pts[i as usize])));
            }
        }
        if part.stroke != Paint::None && part.stroke_width > 0.0 {
            out.half = (part.stroke_width as f64 / 2.0 / longest) as f32;
            for (path, &closed) in flat.paths.iter().zip(&flat.closed) {
                match path[..] {
                    [] => {}
                    [p] => out.strokes.push(segment(p, p)),
                    _ => {
                        out.strokes.extend(path.windows(2).map(|w| segment(w[0], w[1])));
                        if closed && path.len() > 2 {
                            out.strokes.push(segment(path[path.len() - 1], path[0]));
                        }
                    }
                }
            }
        }
        parts.push(out);
    }
    Ok(Feathered { parts })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Sink;
    use crate::symbol::{Geometry, Part};

    /// Twice the triangles' area, in the box's fractions.
    fn area(triangles: &[[f32; 2]]) -> f64 {
        triangles
            .chunks_exact(3)
            .map(|t| {
                let [a, b, c] = [t[0], t[1], t[2]].map(|p| p.map(f64::from));
                ((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])).abs()
            })
            .sum()
    }

    #[test]
    fn a_fill_is_its_area_in_triangles_and_its_rings_in_edges() {
        // A square of 8 with a hole of 4, in a box of 10 by 20.
        let mut d = Part::path("M1 1 H9 V9 H1 Z M3 3 V7 H7 V3 Z").unwrap();
        d.fill = Paint::Line;
        let v = Vector::new([0.0, 0.0, 10.0, 20.0], vec![d]).unwrap();
        let f = feather(&v, 24.0).unwrap();
        let p = &f.parts[0];
        assert_eq!((p.fill, p.edges.len(), p.strokes.len(), p.half), (Paint::Line, 8, 0, 0.0));
        // (64 - 16) box units squared, over the box's 200.
        assert!((area(&p.triangles) / 2.0 - 48.0 / 200.0).abs() < 1e-6, "{}", area(&p.triangles));
        assert_eq!(p.edges[0], [0.1, 0.05, 0.9, 0.05]);
    }

    #[test]
    fn a_stroke_is_its_segments_and_a_point_a_dot() {
        let mut g = Geometry::new();
        g.begin_line();
        g.points(&[[0.0, 0.0], [10.0, 0.0], [10.0, 10.0]]);
        g.end_line();
        g.point([5.0, 5.0]);
        let mut line = Part::geometry(g).unwrap();
        (line.stroke, line.stroke_width) = (Paint::Colour([1.0; 4]), 2.0);
        let mut ring = Part::path("M0 0 H10 V10 Z").unwrap();
        (ring.fill, ring.stroke) = (Paint::None, Paint::Fill);
        let v = Vector::new([0.0, 0.0, 10.0, 10.0], vec![line, ring]).unwrap();
        let f = feather(&v, 24.0).unwrap();
        assert_eq!(f.parts[0].strokes, [[0.0, 0.0, 1.0, 0.0], [1.0, 0.0, 1.0, 1.0], [0.5, 0.5, 0.5, 0.5]]);
        assert_eq!((f.parts[0].half, f.parts[0].triangles.len()), (0.1, 0));
        // A closed subpath strokes back to its start; an unfilled one has no
        // triangles or edges.
        assert_eq!(f.parts[1].strokes.len(), 3);
        assert!(f.parts[1].triangles.is_empty() && f.parts[1].edges.is_empty());
    }

    #[test]
    fn crossing_subpaths_are_refused() {
        let star = Part::path("M12 2 L18 21 L2 9 H22 L6 21 Z").unwrap();
        let v = Vector::new([0.0, 0.0, 24.0, 24.0], vec![star]).unwrap();
        let err = feather(&v, 24.0).unwrap_err();
        assert!(err.contains("part 0") && err.contains("crosses itself"), "{err}");
    }
}
