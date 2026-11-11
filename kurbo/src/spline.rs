// Copyright 2026 the Kurbo Authors
// SPDX-License-Identifier: Apache-2.0 OR MIT
//
// The S9 solver internals (the `curve`, `solve`, `tridiag` and `gauss`
// submodules) are a Rust port of MIT-licensed work
// Copyright (c) Aurimas Gasiulis — <https://github.com/aurimasg/splines>.

//! An S9 interpolating spline: a smooth curve through a list of knots.
//!
//! The curve and solver are a Rust port of Aurimas Gasiulis's S9 spline
//! (MIT license): <https://github.com/aurimasg/splines>, described at
//! <https://gasiulis.name/new-spline/>. S9 is a G2-continuous interpolating
//! spline built from Cesàro-equation curves: smooth curvature variation,
//! at most one inflection per segment, and smooth response to knot edits.
//!
//! This complements [`QuadSpline`](crate::QuadSpline), which is
//! control-point based, and [`fit_to_bezpath`](crate::fit_to_bezpath),
//! which approximates an existing curve. Here the input is a knot list
//! and the output passes through every knot.
//!
//! ```
//! use kurbo::{Point, Spline};
//!
//! let spline = Spline::solve(
//!     &[Point::new(0.0, 0.0), Point::new(50.0, 40.0), Point::new(100.0, 0.0)],
//!     false,
//! )
//! .unwrap();
//! assert!(spline.len() > 100.0);
//! ```

mod curve;
mod gauss;
mod solve;
mod tridiag;

use alloc::vec::Vec;

#[cfg(not(feature = "std"))]
use crate::common::FloatFuncs;
use crate::{BezPath, CubicBez, ParamCurve, Point, Vec2};

/// Explicit end tangents for an open spline: the line from the first knot
/// to `start` aims the start, and from `end` to the last knot aims the
/// end. Either end left `None` solves naturally.
#[derive(Clone, Copy, Debug, Default)]
pub struct EndControls {
    /// A point the start tangent aims at, from the first knot.
    pub start: Option<Point>,
    /// A point the end tangent aims from, toward the last knot.
    pub end: Option<Point>,
}

/// One internal cubic piece on `Vec2` coordinates — the solver's `Pt`
/// math makes no point/vector distinction; conversion to [`CubicBez`]
/// happens at the public boundary.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Cubic {
    pub(crate) p0: Vec2,
    pub(crate) p1: Vec2,
    pub(crate) p2: Vec2,
    pub(crate) p3: Vec2,
}

impl Cubic {
    fn to_cubic_bez(self) -> CubicBez {
        CubicBez::new(
            self.p0.to_point(),
            self.p1.to_point(),
            self.p2.to_point(),
            self.p3.to_point(),
        )
    }
}

/// A growing sequence of cubic curves behind one `move_to` — the port's
/// `CurveArray<CubicCurve>`. The spline solver and the curve
/// approximation append through it.
#[derive(Default)]
pub(crate) struct CurveSink {
    /// The `move_to` point the curves run from.
    pub(crate) start: Vec2,
    /// Appended cubic pieces; `p0` of each is the previous `p3`.
    pub(crate) cubics: Vec<Cubic>,
}

impl CurveSink {
    /// Replaces all points with one start point. The resulting curve
    /// count is zero — `Restart` in the C++ `CurveArray`, not a second
    /// `move_to`.
    pub(crate) fn restart(&mut self, start: Vec2) {
        self.start = start;
        self.cubics.clear();
    }

    /// Appends a cubic from the current end to `p3`.
    pub(crate) fn curve_to(&mut self, p1: Vec2, p2: Vec2, p3: Vec2) {
        let p0 = self.cubics.last().map(|c| c.p3).unwrap_or(self.start);

        self.cubics.push(Cubic { p0, p1, p2, p3 });
    }

    /// Removes the last cubic.
    pub(crate) fn erase(&mut self) {
        self.cubics.pop();
    }

    /// Appended cubic count.
    pub(crate) fn curve_count(&self) -> usize {
        self.cubics.len()
    }

    /// `start` plus every cubic's three trailing points.
    pub(crate) fn point_count(&self) -> usize {
        1 + self.cubics.len() * 3
    }

    /// Flattened point `index` — the start at 0, then each cubic's `p1`,
    /// `p2`, `p3` in order.
    pub(crate) fn point_at_index(&self, index: usize) -> Vec2 {
        if index == 0 {
            return self.start;
        }

        let cubic = &self.cubics[(index - 1) / 3];

        match (index - 1) % 3 {
            0 => cubic.p1,
            1 => cubic.p2,
            _ => cubic.p3,
        }
    }

    /// Replaces flattened point `index`.
    pub(crate) fn set_point_at_index(&mut self, index: usize, point: Vec2) {
        if index == 0 {
            self.start = point;
            return;
        }

        let cubic = &mut self.cubics[(index - 1) / 3];

        match (index - 1) % 3 {
            0 => cubic.p1 = point,
            1 => cubic.p2 = point,
            _ => cubic.p3 = point,
        }
    }

    /// The cubic at `index`.
    pub(crate) fn curve_at_index(&self, index: usize) -> Cubic {
        self.cubics[index]
    }
}

/// A solved S9 spline with its query tables: the cubic pieces (a
/// [`BezPath`] away from drawing) plus a uniformly-sampled polyline for
/// arc-length and geometric queries.
pub struct Spline {
    /// Knots the spline interpolates.
    pub knots: Vec<Point>,
    /// True for a closed spline — the last segment ends at knot zero.
    pub closed: bool,
    /// Cubic pieces of the solved curve.
    pub cubics: Vec<CubicBez>,
    /// Polyline sampled uniformly in curve parameter, for arc-length
    /// queries and geometric tests (closest point, crossings).
    samples: Vec<Point>,
    /// Cumulative arc length at each sample, parallel to `samples`.
    arcs: Vec<f64>,
}

/// Solves an open or closed S9 spline through `knots`. Needs at least
/// two knots (three for a closed loop) and no two consecutive knots
/// ~coincident in the same units; returns `None` when a segment cannot
/// be solved or approximated.
pub fn solve_spline(knots: &[Point], closed: bool) -> Option<Vec<CubicBez>> {
    if !valid_knots(knots, closed) {
        return None;
    }

    let knots: Vec<Vec2> = knots.iter().map(|p| p.to_vec2()).collect();
    let cubics = if closed {
        solve::solve_cyclic(&knots)
    } else {
        solve::solve_acyclic(&knots)
    }?;

    Some(cubics.iter().map(|c| c.to_cubic_bez()).collect())
}

/// Solves an open S9 spline with explicit end tangents (see
/// [`EndControls`]).
pub fn solve_spline_with_ends(knots: &[Point], controls: &EndControls) -> Option<Vec<CubicBez>> {
    if !valid_knots(knots, false) {
        return None;
    }

    let knots: Vec<Vec2> = knots.iter().map(|p| p.to_vec2()).collect();
    let controls = solve::EndControls {
        start: controls.start.map(Point::to_vec2),
        end: controls.end.map(Point::to_vec2),
    };
    let cubics = solve::solve_acyclic_explicit(&knots, &controls)?;

    Some(cubics.iter().map(|c| c.to_cubic_bez()).collect())
}

/// The solver's knot-list precondition, checked once at the public
/// boundary: enough knots, and every segment chord longer than ~1e-9
/// (the closed loop's last segment ends at knot zero).
fn valid_knots(knots: &[Point], closed: bool) -> bool {
    if knots.len() < if closed { 3 } else { 2 } {
        return false;
    }
    for i in 0..knots.len() {
        let j = if i + 1 == knots.len() {
            if closed {
                0
            } else {
                break;
            }
        } else {
            i + 1
        };
        let d = (knots[j] - knots[i]).length();
        if !d.is_finite() || d <= 1e-9 {
            return false;
        }
    }
    true
}

/// Default polyline density for queries: samples per cubic piece.
const SAMPLES_PER_CUBIC: usize = 24;

impl Spline {
    /// Solves an S9 spline through `knots` and builds its query tables.
    /// Returns `None` when the solve fails (see [`solve_spline`]).
    pub fn solve(knots: &[Point], closed: bool) -> Option<Spline> {
        let cubics = solve_spline(knots, closed)?;

        Some(Self::from_cubics(knots, closed, cubics))
    }

    /// Solves with explicit end tangents, see [`solve_spline_with_ends`].
    pub fn solve_with_ends(knots: &[Point], controls: &EndControls) -> Option<Spline> {
        let cubics = solve_spline_with_ends(knots, controls)?;

        Some(Self::from_cubics(knots, false, cubics))
    }

    /// Builds a queryable spline from already-solved cubics (e.g. a
    /// spline restored from a document). The cubics must chain: each
    /// `p0` is the previous `p3`, and `cubics[0].p0` is `knots[0]`.
    pub fn from_cubics(knots: &[Point], closed: bool, cubics: Vec<CubicBez>) -> Spline {
        let mut samples = Vec::with_capacity(cubics.len() * SAMPLES_PER_CUBIC + 1);
        let mut arcs = Vec::with_capacity(cubics.len() * SAMPLES_PER_CUBIC + 1);
        let mut length = 0.0;
        let mut previous = knots.first().copied().unwrap_or(Point::ZERO);

        samples.push(previous);
        arcs.push(0.0);

        for cubic in &cubics {
            for i in 1..=SAMPLES_PER_CUBIC {
                let p = cubic.eval(i as f64 / SAMPLES_PER_CUBIC as f64);

                length += p.distance(previous);
                samples.push(p);
                arcs.push(length);
                previous = p;
            }
        }

        Spline {
            knots: knots.to_vec(),
            closed,
            cubics,
            samples,
            arcs,
        }
    }

    /// The spline as a path: one `move_to`, the cubic pieces, and
    /// `close_path` when closed — ready for `stroke`/`fill`.
    pub fn to_bezpath(&self) -> BezPath {
        let mut path = BezPath::new();
        let Some(first) = self.knots.first() else {
            return path;
        };

        path.move_to(*first);
        for cubic in &self.cubics {
            path.curve_to(cubic.p1, cubic.p2, cubic.p3);
        }
        if self.closed {
            path.close_path();
        }

        path
    }

    /// Total arc length of the spline.
    pub fn len(&self) -> f64 {
        *self.arcs.last().unwrap_or(&0.0)
    }

    /// True when the spline has no length.
    pub fn is_empty(&self) -> bool {
        self.len() <= f64::EPSILON
    }

    /// Point at normalized arc length `t` in [0, 1] — `at(0)` is the
    /// first knot, `at(1)` the last (closed splines return knot zero).
    pub fn at(&self, t: f64) -> Point {
        let (point, _) = self.sample_at(t);

        point
    }

    /// Unit tangent at normalized arc length `t`.
    pub fn tangent(&self, t: f64) -> Vec2 {
        let (_, seg) = self.sample_at(t);

        seg
    }

    /// Signed curvature at normalized arc length `t`, estimated from the
    /// sample table: the turn rate per unit arc length at the sample.
    pub fn curvature(&self, t: f64) -> f64 {
        if self.samples.len() < 3 {
            return 0.0;
        }

        let s = (t.clamp(0.0, 1.0)) * self.len();
        let index = self.sample_index(s);
        let prev = (index.max(1)) - 1;
        let next = (index + 1).min(self.samples.len() - 1);
        let t0 = (self.samples[index] - self.samples[prev]).normalized_or_x();
        let t1 = (self.samples[next] - self.samples[index]).normalized_or_x();
        let turn = signed_turn(t0, t1);
        let width = self.arcs[next] - self.arcs[prev];

        if width > f64::EPSILON {
            turn / width
        } else {
            0.0
        }
    }

    /// Closest point on the spline to `p`: `(point, arc_length_fraction,
    /// distance)`. For a closed spline the wrap samples are included.
    pub fn closest(&self, p: Point) -> (Point, f64, f64) {
        if self.samples.len() < 2 {
            return (self.knots.first().copied().unwrap_or(Point::ZERO), 0.0, 0.0);
        }

        let mut best = (self.samples[0], 0.0f64, f64::MAX);
        let total = self.len();
        let n = if self.closed {
            self.samples.len()
        } else {
            self.samples.len() - 1
        };

        for i in 0..n {
            let a = self.samples[i];
            let b = self.samples[(i + 1) % self.samples.len()];
            let ab = b - a;
            let seg_len2 = ab.x * ab.x + ab.y * ab.y;
            let u = if seg_len2 > f64::EPSILON {
                (((p - a).x * ab.x + (p - a).y * ab.y) / seg_len2).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let q = a + ab * u;
            let d = p.distance(q);

            if d < best.2 {
                let arc = if i + 1 < self.arcs.len() {
                    self.arcs[i] + u * (self.arcs[i + 1] - self.arcs[i])
                } else {
                    self.arcs[i] + u * (total - self.arcs[i])
                };

                best = (
                    q,
                    if total > f64::EPSILON {
                        arc / total
                    } else {
                        0.0
                    },
                    d,
                );
            }
        }

        best
    }

    /// True when the open segment `a → b` crosses the spline's polyline
    /// — a wall test for keeping a stroke on one side of the spline.
    /// Cheap O(n) over the sample segments.
    pub fn crosses(&self, a: Point, b: Point) -> bool {
        let n = if self.closed {
            self.samples.len()
        } else {
            self.samples.len().saturating_sub(1)
        };

        for i in 0..n {
            let c = self.samples[i];
            let d = self.samples[(i + 1) % self.samples.len()];

            if segments_cross(a, b, c, d) {
                return true;
            }
        }

        false
    }

    /// The first crossing point of `a → b` with the spline's polyline,
    /// if any — where a clamped pen tip should be stopped.
    pub fn crossing(&self, a: Point, b: Point) -> Option<(Point, f64)> {
        let n = if self.closed {
            self.samples.len()
        } else {
            self.samples.len().saturating_sub(1)
        };
        let total = self.len();

        for i in 0..n {
            let c = self.samples[i];
            let d = self.samples[(i + 1) % self.samples.len()];

            if let Some((q, u)) = segment_intersection(a, b, c, d) {
                let arc = if i + 1 < self.arcs.len() {
                    self.arcs[i] + u * (self.arcs[i + 1] - self.arcs[i])
                } else {
                    self.arcs[i] + u * (total - self.arcs[i])
                };
                let t = if total > f64::EPSILON {
                    arc / total
                } else {
                    0.0
                };

                return Some((q, t));
            }
        }

        None
    }

    /// The flat sample polyline — the spline as a point cloud for
    /// rasterization or inspection.
    pub fn samples(&self) -> &[Point] {
        &self.samples
    }

    /// Index of the sample at arc length `s` (binary search).
    fn sample_index(&self, s: f64) -> usize {
        match self
            .arcs
            .binary_search_by(|a| a.partial_cmp(&s).unwrap_or(core::cmp::Ordering::Equal))
        {
            Ok(i) => i.min(self.samples.len() - 1),
            Err(i) => i.saturating_sub(1).min(self.samples.len() - 1),
        }
    }

    /// Point and unit tangent at normalized arc length `t`.
    fn sample_at(&self, t: f64) -> (Point, Vec2) {
        if self.samples.len() < 2 {
            let p = self.knots.first().copied().unwrap_or(Point::ZERO);

            return (p, Vec2::new(1.0, 0.0));
        }

        let total = self.len();
        let s = t.clamp(0.0, 1.0) * total;
        let i = self.sample_index(s);
        let a = self.samples[i];
        let b = self.samples[(i + 1).min(self.samples.len() - 1)];
        let width = if i + 1 < self.arcs.len() {
            self.arcs[i + 1] - self.arcs[i]
        } else {
            0.0
        };
        let u = if width > f64::EPSILON {
            ((s - self.arcs[i]) / width).clamp(0.0, 1.0)
        } else {
            0.0
        };

        (a + (b - a) * u, (b - a).normalized_or_x())
    }
}

trait NormalizeOrX {
    fn normalized_or_x(self) -> Vec2;
}

impl NormalizeOrX for Vec2 {
    fn normalized_or_x(self) -> Vec2 {
        let len = self.length();

        if len > f64::EPSILON {
            self * (1.0 / len)
        } else {
            Vec2::new(1.0, 0.0)
        }
    }
}

/// Signed turn from tangent `a` to tangent `b`, in (-π, π].
fn signed_turn(a: Vec2, b: Vec2) -> f64 {
    let cross = a.x * b.y - a.y * b.x;
    let dot = a.x * b.x + a.y * b.y;

    cross.atan2(dot)
}

/// Whether segments `a→b` and `c→d` properly intersect (touching an
/// endpoint counts — a pen resting on the spline must not tunnel
/// through).
fn segments_cross(a: Point, b: Point, c: Point, d: Point) -> bool {
    let d1 = cross_d(b - a, c - a);
    let d2 = cross_d(b - a, d - a);
    let d3 = cross_d(d - c, a - c);
    let d4 = cross_d(d - c, b - c);

    ((d1 > 0.0) != (d2 > 0.0)) && ((d3 > 0.0) != (d4 > 0.0))
}

fn cross_d(u: Vec2, v: Vec2) -> f64 {
    u.x * v.y - u.y * v.x
}

/// Intersection point of `a→b` with `c→d` and `u` — the fraction along
/// `c→d` where it lands, for arc-length lookup.
fn segment_intersection(a: Point, b: Point, c: Point, d: Point) -> Option<(Point, f64)> {
    let r = b - a;
    let s = d - c;
    let denom = cross_d(r, s);

    if denom.abs() < f64::EPSILON {
        return None;
    }

    let ca = c - a;
    let t = cross_d(ca, s) / denom;
    let u = cross_d(ca, r) / denom;

    if (0.0..=1.0).contains(&t) && (0.0..=1.0).contains(&u) {
        Some((a + r * t, u))
    } else {
        None
    }
}
