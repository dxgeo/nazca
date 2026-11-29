//! Vector symbols drawn into pixels (`../../plans/custom-symbols.org` §
//! OPEN QUESTIONS 7), standard library only: the GPU's looks, which it
//! draws vector markers from, what a pattern will sample from the atlas,
//! and what [`crate::Symbol::rasterize`] hands an embedder.
//!
//! - *A fill's coverage is exact area*: each edge adds, to every pixel of
//!   each row it crosses, the share of the pixel to its right, signed by
//!   which way it runs, and a running sum along the row then holds how many
//!   times the shape winds around each pixel, fractions at its edges. The
//!   fill rule reads that sum: `NonZero` covers where it is 1 or more,
//!   `EvenOdd` where it is odd. So subpaths that cross fill as SVG fills
//!   them, under either rule; only a pixel where two edges cross is off,
//!   by its share of the crossing. Geometry's rings are turned so holes
//!   wind against their exterior, and fill under `NonZero`.
//! - *A stroke's coverage is distance*: round ends and joins make a stroke
//!   every point within half its width of its lines, so a pixel is covered
//!   by how far its centre lies inside that, over one pixel. A point is a
//!   dot.
//! - *Parts are laid over each other in order*, a fill and then its stroke,
//!   as SVG paints them, in premultiplied colour.

use super::vector::{FACET_PX, FillRule, Paint, Vector};

/// `vector`'s box drawn into `width` x `height` pixels, RGBA8 with straight
/// alpha, rows top first, its slots painted `fill` and `line`. An error
/// naming a part that can't be flattened.
pub(crate) fn rasterize(vector: &Vector, width: u32, height: u32, fill: [f32; 4], line: [f32; 4]) -> Result<Vec<u8>, String> {
    let (w, h) = (width as usize, height as usize);
    let [x0, y0, bw, bh] = vector.view_box();
    let (kx, ky) = (width as f64 / bw, height as f64 / bh);
    let tolerance = FACET_PX / kx.max(ky);
    let mut canvas = vec![[0.0f64; 4]; w * h];
    let mut coverage = vec![0.0f64; w * h];
    for (i, part) in vector.parts().iter().enumerate() {
        let flat = part.flatten(tolerance).map_err(|e| format!("part {i}: {e}"))?;
        let paths: Vec<Vec<[f64; 2]>> = flat.paths.iter().map(|p| p.iter().map(|q| [(q[0] - x0) * kx, (q[1] - y0) * ky]).collect()).collect();
        let colour = |paint: Paint| match paint {
            Paint::Colour(c) => Some(c),
            Paint::Fill => Some(fill),
            Paint::Line => Some(line),
            _ => None,
        };
        if let Some(c) = colour(part.fill) {
            if part.is_path() {
                let rings: Vec<&[[f64; 2]]> = paths.iter().map(Vec::as_slice).collect();
                fill_coverage(&mut coverage, w, h, &rings, part.fill_rule);
            } else {
                let mut rings: Vec<Vec<[f64; 2]>> = Vec::new();
                for polygon in &flat.polygons {
                    for (k, &r) in polygon.iter().enumerate() {
                        // Exterior one way, holes the other.
                        let mut ring = paths[r].clone();
                        if (area(&ring) > 0.0) != (k == 0) {
                            ring.reverse();
                        }
                        rings.push(ring);
                    }
                }
                let rings: Vec<&[[f64; 2]]> = rings.iter().map(Vec::as_slice).collect();
                fill_coverage(&mut coverage, w, h, &rings, FillRule::NonZero);
            }
            lay(&mut canvas, &coverage, c);
        }
        if let Some(c) = colour(part.stroke)
            && part.stroke_width > 0.0
        {
            let half = part.stroke_width as f64 * (kx + ky) / 4.0;
            stroke_coverage(&mut coverage, w, h, &paths, &flat.closed, half);
            lay(&mut canvas, &coverage, c);
        }
    }
    let byte = |v: f64| (v.clamp(0.0, 1.0) * 255.0).round() as u8;
    Ok(canvas
        .iter()
        .flat_map(|&[r, g, b, a]| if a > 0.0 { [byte(r / a), byte(g / a), byte(b / a), byte(a)] } else { [0; 4] })
        .collect())
}

/// Twice the signed area, positive where the ring runs clockwise on screen.
fn area(ring: &[[f64; 2]]) -> f64 {
    let n = ring.len();
    (0..n).map(|i| ring[i][0] * ring[(i + 1) % n][1] - ring[(i + 1) % n][0] * ring[i][1]).sum()
}

/// Lays `colour`, straight alpha, over `canvas`, premultiplied, where
/// `coverage` covers it.
fn lay(canvas: &mut [[f64; 4]], coverage: &[f64], colour: [f32; 4]) {
    let [r, g, b, a] = colour.map(|v| (v as f64).clamp(0.0, 1.0));
    for (px, &c) in canvas.iter_mut().zip(coverage) {
        let s = a * c;
        if s > 0.0 {
            *px = [r * s + px[0] * (1.0 - s), g * s + px[1] * (1.0 - s), b * s + px[2] * (1.0 - s), s + px[3] * (1.0 - s)];
        }
    }
}

/// How much of each pixel `rings` cover, each closed back to its start,
/// under `rule` (see the module docs).
fn fill_coverage(coverage: &mut [f64], w: usize, h: usize, rings: &[&[[f64; 2]]], rule: FillRule) {
    // A row's deltas, and one more column for an edge at the right side.
    let stride = w + 1;
    let mut acc = vec![0.0f64; stride * h];
    for ring in rings {
        let n = ring.len();
        for i in 0..n {
            edge(&mut acc, stride, w, h, ring[i], ring[(i + 1) % n]);
        }
    }
    for (row, out) in acc.chunks_exact(stride).zip(coverage.chunks_exact_mut(w)) {
        let mut winding = 0.0;
        for (c, &d) in out.iter_mut().zip(row) {
            winding += d;
            *c = match rule {
                FillRule::EvenOdd => {
                    let a = winding.abs() % 2.0;
                    if a > 1.0 { 2.0 - a } else { a }
                }
                _ => winding.abs().min(1.0),
            };
        }
    }
}

/// Adds the edge from `p` to `q` to each row's deltas. Where it lies left
/// or right of the image it is moved onto that side, which winds the pixels
/// inside as it did.
fn edge(acc: &mut [f64], stride: usize, w: usize, h: usize, p: [f64; 2], q: [f64; 2]) {
    if p[1] == q[1] {
        return;
    }
    // Cut where it crosses either side, so each piece is inside or out.
    let (mut ts, mut n) = ([0.0, 1.0, 1.0, 1.0], 2);
    for side in [0.0, w as f64] {
        let t = (side - p[0]) / (q[0] - p[0]);
        if t > 0.0 && t < 1.0 {
            ts[n] = t;
            n += 1;
        }
    }
    let ts = &mut ts[..n];
    ts.sort_by(f64::total_cmp);
    let at = |t: f64| [p[0] + (q[0] - p[0]) * t, p[1] + (q[1] - p[1]) * t];
    for k in 1..ts.len() {
        let (mut a, mut b) = (at(ts[k - 1]), at(ts[k]));
        let mid = (a[0] + b[0]) / 2.0;
        if mid <= 0.0 || mid >= w as f64 {
            let side = mid.clamp(0.0, w as f64);
            (a[0], b[0]) = (side, side);
        }
        piece(acc, stride, h, a, b);
    }
}

/// An edge piece within the image's columns, row by row: in each row it
/// covers a band of height `dy` from `x0` to `x1`, and the share of a pixel
/// right of it is G(c + 1) - G(c), G the integral of how much of the band
/// the edge is left of.
fn piece(acc: &mut [f64], stride: usize, h: usize, p: [f64; 2], q: [f64; 2]) {
    let (dir, a, b) = if p[1] < q[1] { (1.0, p, q) } else { (-1.0, q, p) };
    let (top, bottom) = (a[1].max(0.0), b[1].min(h as f64));
    if top >= bottom {
        return;
    }
    let dxdy = (b[0] - a[0]) / (b[1] - a[1]);
    let mut y = top;
    let mut row = top.floor() as usize;
    while y < bottom {
        let next = ((row + 1) as f64).min(bottom);
        let (xa, xb) = (a[0] + (y - a[1]) * dxdy, a[0] + (next - a[1]) * dxdy);
        let (x0, x1) = (xa.min(xb), xa.max(xb));
        let length = x1 - x0;
        let g = |x: f64| {
            if x <= x0 {
                0.0
            } else if x >= x1 {
                length / 2.0 + x - x1
            } else {
                (x - x0) * (x - x0) / (2.0 * length)
            }
        };
        let d = dir * (next - y);
        let line = &mut acc[row * stride..][..stride];
        let mut before = 0.0;
        let first = x0.floor() as usize;
        for (c, delta) in line.iter_mut().enumerate().take(x1.ceil() as usize + 1).skip(first) {
            let share = g(c as f64 + 1.0) - g(c as f64);
            *delta += d * (share - before);
            before = share;
        }
        y = next;
        row += 1;
    }
}

/// How much of each pixel lies within `half` of `paths`' segments, each
/// closed one back to its start, a lone point a dot. The nearest is found by
/// squared distance, one square root a pixel.
fn stroke_coverage(coverage: &mut [f64], w: usize, h: usize, paths: &[Vec<[f64; 2]>], closed: &[bool], half: f64) {
    let mut near = vec![f64::INFINITY; w * h];
    let reach = half + 1.0;
    for (path, &closed) in paths.iter().zip(closed) {
        let n = path.len();
        let segments = match n {
            0 => 0,
            1 => 1,
            _ if closed => n,
            _ => n - 1,
        };
        for i in 0..segments {
            let (a, b) = (path[i], path[(i + 1) % n]);
            let span = |lo: f64, hi: f64, max: usize| ((lo - reach).floor().max(0.0) as usize, ((hi + reach).ceil().max(0.0) as usize).min(max));
            let (xs, xe) = span(a[0].min(b[0]), a[0].max(b[0]), w);
            let (ys, ye) = span(a[1].min(b[1]), a[1].max(b[1]), h);
            let (ux, uy) = (b[0] - a[0], b[1] - a[1]);
            let length2 = ux * ux + uy * uy;
            for y in ys..ye {
                for x in xs..xe {
                    let (px, py) = (x as f64 + 0.5 - a[0], y as f64 + 0.5 - a[1]);
                    let t = if length2 > 0.0 { ((px * ux + py * uy) / length2).clamp(0.0, 1.0) } else { 0.0 };
                    let (dx, dy) = (px - t * ux, py - t * uy);
                    let cell = &mut near[y * w + x];
                    *cell = cell.min(dx * dx + dy * dy);
                }
            }
        }
    }
    for (c, d) in coverage.iter_mut().zip(near) {
        *c = (half + 0.5 - d.sqrt()).clamp(0.0, 1.0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::symbol::{Geometry, Part};

    const BLACK: [f32; 4] = [0.0, 0.0, 0.0, 1.0];

    fn alpha(d: &str, rule: FillRule, side: u32) -> Vec<u8> {
        let mut part = Part::path(d).unwrap();
        part.fill_rule = rule;
        let v = Vector::new([0.0, 0.0, side as f64, side as f64], vec![part]).unwrap();
        rasterize(&v, side, side, BLACK, BLACK).unwrap().chunks_exact(4).map(|p| p[3]).collect()
    }

    #[test]
    fn a_fill_covers_its_exact_area() {
        // Whole pixels, a column half covered, and a diamond's area.
        let square = alpha("M1 1 H3 V3 H1 Z", FillRule::NonZero, 4);
        assert_eq!(square, [0, 0, 0, 0, 0, 255, 255, 0, 0, 255, 255, 0, 0, 0, 0, 0]);
        let half = alpha("M0.5 0 H4 V4 H0.5 Z", FillRule::NonZero, 4);
        assert_eq!(&half[..4], &[128, 255, 255, 255]);
        let sum = |px: Vec<u8>| px.iter().map(|&a| a as f64 / 255.0).sum::<f64>();
        let diamond = sum(alpha("M24 4.3 L43.7 24 L24 43.7 L4.3 24 Z", FillRule::NonZero, 48));
        assert!((diamond - 2.0 * 19.7 * 19.7).abs() < 0.5, "{diamond}");
        // A circle of radius 20, flattened within 0.1 pixels inside it, so
        // short of 400π by less than its perimeter's tenth.
        let circle = sum(alpha("M44 24 A20 20 0 0 1 4 24 A20 20 0 0 1 44 24 Z", FillRule::NonZero, 48));
        let exact = 400.0 * std::f64::consts::PI;
        assert!(circle < exact && circle > exact - 4.0 * std::f64::consts::PI, "{circle}");
        // Either way round, and past the image's sides.
        assert_eq!(alpha("M1 1 V3 H3 V1 Z", FillRule::NonZero, 4), square);
        assert!(alpha("M-4 -4 H8 V8 H-4 Z", FillRule::NonZero, 4).iter().all(|&a| a == 255));
    }

    #[test]
    fn crossings_fill_by_the_rule() {
        // A pentagram: its centre winds twice, its points once.
        let star = "M50 0 L79 90 L2 35 H98 L21 90 Z";
        let centre = 50 * 100 + 50;
        let point = 10 * 100 + 50;
        let nonzero = alpha(star, FillRule::NonZero, 100);
        let evenodd = alpha(star, FillRule::EvenOdd, 100);
        assert_eq!((nonzero[centre], nonzero[point]), (255, 255));
        assert_eq!((evenodd[centre], evenodd[point]), (0, 255));
        // Squares nested running the same way.
        let nested = "M0 0 H10 V10 H0 Z M2 2 H8 V8 H2 Z";
        assert_eq!(alpha(nested, FillRule::NonZero, 10)[55], 255);
        assert_eq!(alpha(nested, FillRule::EvenOdd, 10)[55], 0);
    }

    #[test]
    fn strokes_are_round_and_points_are_dots() {
        let stroked = |part: Part, side: u32| {
            let v = Vector::new([0.0, 0.0, side as f64, side as f64], vec![part]).unwrap();
            rasterize(&v, side, side, BLACK, BLACK).unwrap().chunks_exact(4).map(|p| p[3] as f64 / 255.0).sum::<f64>()
        };
        let mut line = Part::path("M10 20 H30").unwrap();
        (line.fill, line.stroke, line.stroke_width) = (Paint::None, Paint::Line, 4.0);
        // 20 by 4, and a round end of radius 2 at each.
        let expected = 80.0 + 4.0 * std::f64::consts::PI;
        assert!((stroked(line, 40) - expected).abs() < 1.0, "{expected}");
        let mut g = Geometry::new();
        crate::sink::Sink::point(&mut g, [20.0, 20.0]);
        let mut dot = Part::geometry(g).unwrap();
        (dot.stroke, dot.stroke_width) = (Paint::Fill, 10.0);
        assert!((stroked(dot, 40) - 25.0 * std::f64::consts::PI).abs() < 1.0);
    }

    #[test]
    fn parts_are_laid_in_order_in_their_paint() {
        let red = [1.0, 0.0, 0.0, 1.0];
        let blue = [0.0, 0.0, 1.0, 0.5];
        let body = Part::path("M0 0 H4 V4 H0 Z").unwrap();
        let mut glyph = Part::path("M1 1 H3 V3 H1 Z").unwrap();
        glyph.fill = Paint::Colour([1.0, 1.0, 1.0, 1.0]);
        let mut rim = Part::path("M0 0 H4 V4 H0 Z").unwrap();
        (rim.fill, rim.stroke, rim.stroke_width) = (Paint::None, Paint::Line, 0.5);
        let v = Vector::new([0.0, 0.0, 4.0, 4.0], vec![body, glyph, rim]).unwrap();
        let px = rasterize(&v, 4, 4, red, blue).unwrap();
        let at = |x: usize, y: usize| &px[(y * 4 + x) * 4..][..4];
        // The body in the class's fill, the glyph white over it, and the rim
        // half blue over the body's edge.
        assert_eq!(at(1, 1), [255, 255, 255, 255]);
        let edge = at(0, 2);
        assert_eq!(edge[3], 255);
        assert!(edge[2] > 0 && edge[0] > edge[2], "{edge:?}");
    }

    #[test]
    fn holes_in_geometry_open_whichever_way_they_run() {
        let ring = |r: f64, n: usize, reverse: bool| {
            let mut pts: Vec<[f64; 2]> = (0..n).map(|i| (i as f64 * 2.0 * std::f64::consts::PI / n as f64).sin_cos()).map(|(s, c)| [20.0 + r * c, 20.0 + r * s]).collect();
            if reverse {
                pts.reverse();
            }
            pts
        };
        for reverse in [false, true] {
            let mut g = Geometry::new();
            crate::sink::Sink::begin_polygon(&mut g);
            for pts in [ring(18.0, 64, false), ring(8.0, 64, reverse)] {
                crate::sink::Sink::begin_ring(&mut g);
                crate::sink::Sink::points(&mut g, &pts);
                crate::sink::Sink::end_ring(&mut g);
            }
            crate::sink::Sink::end_polygon(&mut g);
            let v = Vector::new([0.0, 0.0, 40.0, 40.0], vec![Part::geometry(g).unwrap()]).unwrap();
            let px = rasterize(&v, 40, 40, BLACK, BLACK).unwrap();
            assert_eq!(px[(20 * 40 + 20) * 4 + 3], 0, "{reverse}");
            assert_eq!(px[(20 * 40 + 5) * 4 + 3], 255, "{reverse}");
        }
    }

    /// The same shapes drawn by `resvg`, which `Symbol::from_svg` uses, agree
    /// on average to under 4 of 255 a pixel and in area to 2%. Single edge
    /// pixels differ by up to 99: `tiny-skia` samples an edge at a few
    /// levels, where this takes its area. Measured 2026-11-25 against the
    /// pentagram's exact areas, sampled finely, this was within 2 pixels at
    /// 16 to 256 pixels across, `resvg` within 21.
    #[cfg(feature = "symbols")]
    #[test]
    fn agrees_with_resvg() {
        use crate::symbol::{Kind, Symbol};
        let shapes = [
            (r#"<path d="M50 0 L79 90 L2 35 H98 L21 90 Z"/>"#, Part::path("M50 0 L79 90 L2 35 H98 L21 90 Z").unwrap()),
            (r#"<path fill-rule="evenodd" d="M50 0 L79 90 L2 35 H98 L21 90 Z"/>"#, {
                let mut p = Part::path("M50 0 L79 90 L2 35 H98 L21 90 Z").unwrap();
                p.fill_rule = FillRule::EvenOdd;
                p
            }),
            (r#"<path fill="none" stroke="black" stroke-width="9" stroke-linecap="round" stroke-linejoin="round" d="M10 80 Q50 -20 90 80 L50 60"/>"#, {
                let mut p = Part::path("M10 80 Q50 -20 90 80 L50 60").unwrap();
                (p.fill, p.stroke, p.stroke_width) = (Paint::None, Paint::Fill, 9.0);
                p
            }),
            (r#"<path d="M50 5 C80 5 95 30 95 50 S70 95 50 95 A45 45 0 0 1 5 50 Q5 5 50 5 Z M50 30 A20 20 0 0 0 50 70 A20 20 0 0 0 50 30 Z"/>"#, {
                Part::path("M50 5 C80 5 95 30 95 50 S70 95 50 95 A45 45 0 0 1 5 50 Q5 5 50 5 Z M50 30 A20 20 0 0 0 50 70 A20 20 0 0 0 50 30 Z").unwrap()
            }),
        ];
        for (markup, part) in shapes {
            let svg = format!(r#"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100">{markup}</svg>"#);
            let v = Vector::new([0.0, 0.0, 100.0, 100.0], vec![part]).unwrap();
            for side in [16, 24, 64, 256] {
                let theirs = Symbol::from_svg(&svg, side as f32, 1.0, Kind::Colour).unwrap();
                let ours = rasterize(&v, side, side, BLACK, BLACK).unwrap();
                let diffs: Vec<i32> = ours.chunks_exact(4).zip(theirs.pixels().chunks_exact(4)).map(|(a, b)| (a[3] as i32 - b[3] as i32).abs()).collect();
                let mean = diffs.iter().sum::<i32>() as f64 / diffs.len() as f64;
                let worst = *diffs.iter().max().unwrap();
                let area = |px: &[u8]| px.chunks_exact(4).map(|p| p[3] as f64 / 255.0).sum::<f64>();
                let (a, b) = (area(&ours), area(theirs.pixels()));
                assert!(mean < 4.0 && (a - b).abs() < 0.02 * b + 1.0, "{side}: mean {mean:.2}, worst {worst}, areas {a:.2} and {b:.2}: {markup}");
            }
        }
    }
}
