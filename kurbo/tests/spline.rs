// Copyright 2026 the Kurbo Authors
// SPDX-License-Identifier: Apache-2.0 OR MIT

//! Verification of the S9 spline port against the reference C++
//! implementation (Aurimas Gasiulis's splines, MIT). The golden values
//! were produced by compiling `Splines/S9Curve.cpp` + `SplineS9.cpp` at
//! -O2 and solving the same knot sets; they matched this port to 8e-14
//! on every point.

use kurbo::{CubicBez, EndControls, Point, Spline, solve_spline, solve_spline_with_ends};

const TOL: f64 = 1e-9;

fn pt(x: f64, y: f64) -> Point {
    Point::new(x, y)
}

fn near(a: Point, x: f64, y: f64) {
    assert!(
        (a.x - x).abs() < TOL && (a.y - y).abs() < TOL,
        "({a:?}) != ({x}, {y})"
    );
}

fn open_knots() -> Vec<Point> {
    vec![
        pt(0.0, 0.0),
        pt(30.0, 60.0),
        pt(80.0, 20.0),
        pt(130.0, 90.0),
        pt(180.0, 10.0),
    ]
}

fn closed_knots() -> Vec<Point> {
    vec![
        pt(0.0, 0.0),
        pt(40.0, -30.0),
        pt(100.0, 10.0),
        pt(60.0, 80.0),
        pt(10.0, 50.0),
    ]
}

#[test]
fn open_spline_matches_reference_piecewise() {
    let cubics = solve_spline(&open_knots(), false).expect("solve");
    assert_eq!(cubics.len(), 60);

    // Golden first-cubic controls from the C++ reference run.
    near(cubics[0].p0, 0.0, 0.0);
    near(cubics[0].p1, 0.26517505023520493, 3.0466899424665908);
    near(cubics[0].p2, 0.51593793641480346, 6.094650161159838);
    near(cubics[0].p3, 0.79399431262883458, 9.1401915029316161);
}

#[test]
fn closed_spline_matches_reference_piecewise() {
    let cubics = solve_spline(&closed_knots(), true).expect("solve");
    assert_eq!(cubics.len(), 38);

    near(cubics[0].p1, 0.70607420921762598, -2.0855250640793006);
    near(cubics[0].p2, 1.583514097527825, -4.1127558987956343);
    near(cubics[0].p3, 2.6155807480834854, -6.0576965175899682);
}

#[test]
fn end_controls_match_reference() {
    let knots = vec![pt(0.0, 0.0), pt(50.0, 50.0), pt(100.0, 0.0)];
    let controls = EndControls {
        start: Some(pt(-30.0, 10.0)),
        end: Some(pt(140.0, 40.0)),
    };
    let cubics = solve_spline_with_ends(&knots, &controls).expect("solve");
    assert_eq!(cubics.len(), 35);

    near(cubics[0].p1, 0.04496035276465557, -0.014986784254885192);
    near(cubics[0].p2, 0.091088302715802719, -0.02642248532718364);
    near(cubics[0].p3, 0.13777946042767134, -0.034544850410714284);
}

#[test]
fn two_knot_open_spline_is_one_cubic() {
    let cubics = solve_spline(&[pt(0.0, 0.0), pt(100.0, 0.0)], false).expect("solve");
    assert_eq!(cubics.len(), 1);
    near(cubics[0].p3, 100.0, 0.0);
}

fn cubic_chain_interpolates(knots: &[Point], closed: bool, cubics: &[CubicBez]) {
    // The chain is continuous: each p0 is the previous p3.
    for w in cubics.windows(2) {
        near(w[1].p0, w[0].p3.x, w[0].p3.y);
    }

    // And it interpolates every knot: knot i is the p3 of some cubic
    // (exactly — the solver pins end points to the knots).
    for knot in &knots[1..] {
        let hit = cubics
            .iter()
            .any(|c| (c.p3.x - knot.x).abs() < TOL && (c.p3.y - knot.y).abs() < TOL);
        assert!(hit, "no cubic ends at knot {knot:?}");
    }

    if closed {
        let last = cubics.last().unwrap();
        near(last.p3, knots[0].x, knots[0].y);
    }
}

#[test]
fn open_spline_interpolates_its_knots() {
    let knots = open_knots();
    let cubics = solve_spline(&knots, false).expect("solve");
    cubic_chain_interpolates(&knots, false, &cubics);
}

#[test]
fn closed_spline_interpolates_its_knots() {
    let knots = closed_knots();
    let cubics = solve_spline(&knots, true).expect("solve");
    cubic_chain_interpolates(&knots, true, &cubics);
}

#[test]
fn sharp_corners_still_solve() {
    // Rectilinear zig-zag: corners and near-degenerate chords.
    let knots = vec![
        pt(0.0, 0.0),
        pt(10.0, 0.0),
        pt(10.0, 10.0),
        pt(20.0, 10.0),
        pt(20.0, 0.0),
        pt(30.0, 0.0),
        pt(30.0, -20.0),
    ];
    let cubics = solve_spline(&knots, false).expect("solve");
    assert_eq!(cubics.len(), 75); // reference count
    cubic_chain_interpolates(&knots, false, &cubics);
}

#[test]
fn cubics_are_tangent_continuous() {
    // G1: adjacent cubics share their join tangent direction.
    let cubics = solve_spline(&open_knots(), false).expect("solve");

    for w in cubics.windows(2) {
        let d1 = w[0].p3 - w[0].p2;
        let d2 = w[1].p1 - w[1].p0;
        let l1 = d1.length();
        let l2 = d2.length();

        if l1 > 1e-6 && l2 > 1e-6 {
            let cross = d1.x * d2.y - d1.y * d2.x;
            assert!(
                cross.abs() / (l1 * l2) < 1e-6,
                "tangent discontinuity at {w:?}"
            );
        }
    }
}

#[test]
fn spline_is_a_path() {
    let spline = Spline::solve(&open_knots(), false).expect("solve");
    let path = spline.to_bezpath();
    let els: Vec<_> = path.elements().to_vec();

    assert!(matches!(els[0], kurbo::PathEl::MoveTo(p) if p == Point::ZERO));
    assert!(
        els.iter()
            .all(|e| matches!(e, kurbo::PathEl::MoveTo(_) | kurbo::PathEl::CurveTo(..)))
    );

    let closed = Spline::solve(&closed_knots(), true).expect("solve");
    let els: Vec<_> = closed.to_bezpath().elements().to_vec();
    assert!(matches!(els.last(), Some(kurbo::PathEl::ClosePath)));
}

#[test]
fn spline_query_api() {
    let knots = open_knots();
    let spline = Spline::solve(&knots, false).expect("solve");

    // Arc-length endpoints.
    near(spline.at(0.0), 0.0, 0.0);
    near(spline.at(1.0), 180.0, 10.0);
    assert!(spline.len() > 180.0);
    assert!(spline.len() < 400.0);

    // Closest point on the curve to an on-curve point is itself.
    let on = spline.at(0.5);
    let (q, _t, d) = spline.closest(on);
    assert!(d < 1e-6, "closest to on-curve point: {q:?} d={d}");

    // A nearby point projects onto the curve — no farther than its own
    // offset, and not onto itself.
    let off = pt(on.x, on.y + 5.0);
    let (q, _t, d) = spline.closest(off);
    assert!(d > 0.1 && d <= 5.0, "projection distance: {d}");
    let (_, _, dq) = spline.closest(q);
    assert!(dq < 1e-6, "the projection lies on the curve");

    // Crossing detection: a segment through the curve crosses it.
    assert!(spline.crosses(pt(30.0, 0.0), pt(30.0, 120.0)));
    // A segment that stays far away does not.
    assert!(!spline.crosses(pt(-100.0, -100.0), pt(-50.0, -100.0)));

    // The crossing point lies on the curve.
    let (q, t) = spline
        .crossing(pt(30.0, 0.0), pt(30.0, 120.0))
        .expect("crossing");
    let (_, _, d) = spline.closest(q);
    assert!(d < 1e-6);
    assert!((0.0..=1.0).contains(&t));

    // Tangent at the start points roughly +x/+y (toward the second knot).
    let tan = spline.tangent(0.0);
    assert!(tan.y > 0.0, "start tangent: {tan:?}");
}

/// Degenerate knot lists refuse to solve rather than tripping the
/// solver's internal preconditions: too few knots, and coincident
/// neighbours (a zero-length chord divides curvatures by ~0 inside).
#[test]
fn degenerate_knot_lists_solve_none() {
    assert!(solve_spline(&[], false).is_none());
    assert!(solve_spline(&[pt(0.0, 0.0)], false).is_none());
    assert!(solve_spline(&[pt(0.0, 0.0), pt(1.0, 1.0)], true).is_none());
    assert!(solve_spline(&[pt(0.0, 0.0), pt(0.0, 0.0)], false).is_none());
    // The wrap segment of a closed loop counts too.
    assert!(
        solve_spline(
            &[pt(0.0, 0.0), pt(10.0, 0.0), pt(10.0, 10.0), pt(0.0, 0.0)],
            true
        )
        .is_none()
    );
    assert!(solve_spline_with_ends(&[pt(0.0, 0.0)], &EndControls::default()).is_none());
}
