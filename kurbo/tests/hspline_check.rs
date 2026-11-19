#[test]
fn hspline_interpolates() {
    let knots = vec![
        kurbo::Point::new(0.0, 0.0),
        kurbo::Point::new(100.0, 80.0),
        kurbo::Point::new(200.0, -40.0),
        kurbo::Point::new(300.0, 60.0),
    ];
    let s = kurbo::HSpline::solve(&knots, false).expect("solve");
    assert!(s.len() > 300.0);
    let p0 = s.at(0.0);
    assert!((p0 - knots[0]).hypot() < 1e-3, "at(0) not on first knot: {p0:?}");
    let p1 = s.at(1.0);
    assert!((p1 - knots[3]).hypot() < 1e-3, "at(1) not on last knot: {p1:?}");
    // curvature varies continuously — a G2 curve's comb shouldn't jump
    let k0 = s.curvature(0.5);
    assert!(k0.is_finite());
    let tan = s.tangent(0.5);
    assert!((tan.hypot() - 1.0).abs() < 1e-3, "tangent not unit: {tan:?}");
    let (cp, t) = s.closest(kurbo::Point::new(150.0, 0.0));
    assert!((0.0..=1.0).contains(&t));
    assert!((cp - kurbo::Point::new(150.0, 0.0)).hypot() < 80.0);
}
#[test]
fn hspline_closed() {
    let knots = vec![
        kurbo::Point::new(0.0, 0.0),
        kurbo::Point::new(100.0, 0.0),
        kurbo::Point::new(100.0, 100.0),
        kurbo::Point::new(0.0, 100.0),
    ];
    let s = kurbo::HSpline::solve(&knots, true).expect("solve closed");
    assert!(s.len() > 300.0);
    let p0 = s.at(0.0);
    assert!((p0 - knots[0]).hypot() < 1e-3);
}
