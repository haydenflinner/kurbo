//! One S9 curve for an implicit unit chord: the scalar solver.
//!
//! Rust port of Aurimas Gasiulis's `Splines/S9Curve.cpp` and `S9Curve.h`
//! (MIT license): <https://github.com/aurimasg/splines>, the curve of
//! <https://gasiulis.name/new-spline/>. The port is line-for-line where
//! numerics matter; allocation (`CurveArray`, fixed grids) became `Vec`s.

use crate::spline::gauss::{GL_SCALE_8, GL_SCALE_16, GL_X_8, GL_X_16};
use alloc::vec;
use alloc::vec::Vec;

use crate::Vec2;
#[cfg(not(feature = "std"))]
use crate::common::FloatFuncs;
use crate::spline::CurveSink;

pub(crate) const PI: f64 = core::f64::consts::PI;
const FULL_TURN: f64 = 2.0 * PI;

/// Rounding `λ_c` of the curvature law of a Curve. The corner λ at
/// which the rounding term has half of its full weight.
const ROUNDING_LAMBDA: f64 = 0.5;

/// Default η of the rounding term.
pub(crate) const ROUNDING_ETA: f64 = 1.5;

fn corner_rounding(lambda: f64) -> f64 {
    lambda / (lambda + ROUNDING_LAMBDA)
}

/// The inputs of one S9 curve.
#[derive(Clone, Copy, Debug)]
pub(crate) struct CurveParameters {
    /// Angle alpha of the start in radians, counter-clockwise from the chord.
    pub(crate) alpha: f64,
    /// Angle beta of the end in radians, clockwise from the chord.
    pub(crate) beta: f64,
    /// Signed weight of the start, from minus one to one. Magnitude sets the
    /// corner λ of the start, one for an end without a corner. Negative
    /// value reverses the start.
    pub(crate) start_weight: f64,
    /// Signed weight of the end, in the same range and with the same meaning.
    pub(crate) end_weight: f64,
    /// η of the rounding term of the start corner, at least zero.
    pub(crate) start_eta: f64,
    /// η of the rounding term of the end corner, at least zero.
    pub(crate) end_eta: f64,
}

impl Default for CurveParameters {
    fn default() -> Self {
        CurveParameters {
            alpha: 0.0,
            beta: 0.0,
            start_weight: 1.0,
            end_weight: 1.0,
            start_eta: ROUNDING_ETA,
            end_eta: ROUNDING_ETA,
        }
    }
}

/// One S9 curve for an implicit unit chord.
///
/// The chord runs from (0, 0) to (1, 0) with an upward positive Y axis,
/// and a positive curvature turns counter-clockwise. The turn rate per unit
/// of normalized arc length t, from zero through one, is
///
/// ```text
/// f(t) = StartLine * g0(t) + EndLine * g1(t)
/// g0(t) = (1 - t) + c0(t)
/// g1(t) = t + c1(1 - t)
/// x = λ r
/// c(r) = Q (p(x) + φ q(x))
/// p(x) = 1 / (1 + x)^1.5
/// q(x) = η x / (1 + x)^3
/// φ = λ / (λ + λ_c)
/// ```
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Curve {
    /// Forward tangent angle in radians at normalized arc length zero,
    /// measured counter-clockwise from the chord. It is the angle alpha of
    /// the start, turned by PI for a reversed start.
    pub(crate) start_angle: f64,
    /// Forward tangent angle in radians at normalized arc length one,
    /// measured counter-clockwise from the chord. It is minus the angle
    /// beta of the end, turned by PI for a reversed end.
    pub(crate) end_angle: f64,
    /// λ of the start corner.
    pub(crate) start_lambda: f64,
    /// λ of the end corner.
    pub(crate) end_lambda: f64,
    /// η of the rounding term of the start corner, the factor of q in the
    /// curvature law.
    pub(crate) start_eta: f64,
    /// η of the rounding term of the end corner.
    pub(crate) end_eta: f64,
    /// Net turn of the curve in radians. It is the difference of the two
    /// angles, possibly plus or minus a full turn.
    pub(crate) turn: f64,
    /// Turn rate of the line part at the start.
    pub(crate) start_line: f64,
    /// Turn rate of the line part at the end.
    pub(crate) end_line: f64,
    /// Length of the curve for a chord of length one.
    pub(crate) length: f64,
}

/*
 * The corner law has closed form integrals, thus the scalar solver uses
 * exact tangent angle. The unit corner term at the normalized arc length r
 * from its end is
 *
 *     x = λ r
 *     c(r) = Q (p(x) + φ q(x))
 *     p(x) = 1 / (1 + x)^1.5
 *     q(x) = η x / (1 + x)^3
 *     φ = λ / (λ + λ_c)
 *
 * Scale Q makes the integral over the curve equal to λ. Both terms
 * and their integrals are polynomials in u = 1 / sqrt(1 + x), therefore the
 * angle law needs no quadrature. The term decreases from its end when
 * η φ is at most 1.5.
 */

/// Mean of the unit corner integrand, corner term without its scale Q, over
/// an interval of scaled distances:
///
/// ```text
/// u1 = 1 / sqrt(1 + x1), u2 = 1 / sqrt(1 + x2)
/// mean = u1^2 u2^2 (2 / (u1 + u2) + η φ / 2 (x1 u1^2 + x2 u2^2))
/// ```
fn unit_corner_mean(near_distance: f64, far_distance: f64, rounding: f64, eta: f64) -> f64 {
    debug_assert!(near_distance >= 0.0);
    debug_assert!(far_distance >= near_distance);
    debug_assert!((0.0..=1.0).contains(&rounding));
    debug_assert!(eta >= 0.0);

    let near_root = 1.0 / (1.0 + near_distance).sqrt();
    let far_root = 1.0 / (1.0 + far_distance).sqrt();
    let product = near_root * far_root;
    let near_square = near_root * near_root;
    let far_square = far_root * far_root;
    let square_product = product * product;
    let pole_mean = 2.0 / (near_root + far_root);
    let rounding_mean =
        0.5 * eta * rounding * (near_distance * near_square + far_distance * far_square);
    let mean = square_product * (pole_mean + rounding_mean);
    debug_assert!(mean > 0.0);

    mean
}

/// Scale Q of the unit corner term for one corner λ. Zero λ gives zero, an
/// end without a corner.
fn unit_corner_scale(lambda: f64, eta: f64) -> f64 {
    debug_assert!(lambda >= 0.0);
    debug_assert!(eta >= 0.0);

    let rounding = corner_rounding(lambda);
    let mean = unit_corner_mean(0.0, lambda, rounding, eta);

    lambda / mean
}

/// Unit corner term at one distance from its end, for a scale that the
/// caller computed once with [`unit_corner_scale`].
fn unit_corner_value_with_scale(lambda: f64, eta: f64, scale: f64, distance: f64) -> f64 {
    debug_assert!(lambda >= 0.0);
    debug_assert!(eta >= 0.0);
    debug_assert!(scale >= 0.0);
    debug_assert!((0.0..=1.0).contains(&distance));

    let scaled = distance * lambda;
    let rounding = corner_rounding(lambda);
    let unit_root = 1.0 / (1.0 + scaled).sqrt();
    let pole = unit_root * unit_root * unit_root;
    let rounding_term = eta * rounding * scaled * pole * pole;

    scale * (pole + rounding_term)
}

/// Unit corner term at one distance from its end, see
/// [`unit_corner_value_with_scale`].
fn unit_corner_value(lambda: f64, eta: f64, distance: f64) -> f64 {
    let scale = unit_corner_scale(lambda, eta);

    unit_corner_value_with_scale(lambda, eta, scale, distance)
}

fn unit_corner_turn_from_end_with_scale(lambda: f64, eta: f64, scale: f64, distance: f64) -> f64 {
    debug_assert!(lambda >= 0.0);
    debug_assert!(eta >= 0.0);
    debug_assert!(scale >= 0.0);
    debug_assert!((0.0..=1.0).contains(&distance));

    let scaled_distance = distance * lambda;
    let rounding = corner_rounding(lambda);
    let mean = unit_corner_mean(0.0, scaled_distance, rounding, eta);

    scale * distance * mean
}

fn unit_corner_turn_from_end(lambda: f64, eta: f64, distance: f64) -> f64 {
    let scale = unit_corner_scale(lambda, eta);

    unit_corner_turn_from_end_with_scale(lambda, eta, scale, distance)
}

fn unit_corner_turn_to_far_end_with_scale(lambda: f64, eta: f64, scale: f64, width: f64) -> f64 {
    debug_assert!(lambda >= 0.0);
    debug_assert!(eta >= 0.0);
    debug_assert!(scale >= 0.0);
    debug_assert!((0.0..=1.0).contains(&width));

    let near_distance = (1.0 - width) * lambda;
    let rounding = corner_rounding(lambda);
    let mean = unit_corner_mean(near_distance, lambda, rounding, eta);

    scale * width * mean
}

fn unit_corner_turn_to_far_end(lambda: f64, eta: f64, width: f64) -> f64 {
    let scale = unit_corner_scale(lambda, eta);

    unit_corner_turn_to_far_end_with_scale(lambda, eta, scale, width)
}

impl Curve {
    /// Turn J0 = 1/2 + λ0 that the start basis makes over the whole curve.
    pub(crate) fn start_basis_turn(&self) -> f64 {
        0.5 + self.start_lambda
    }

    /// Turn J1 = 1/2 + λ1 that the end basis makes over the whole curve.
    pub(crate) fn end_basis_turn(&self) -> f64 {
        0.5 + self.end_lambda
    }

    /// Start basis curvature g0(t) = (1 - t) + c0(t) at one normalized arc
    /// length.
    pub(crate) fn start_basis(&self, t: f64) -> f64 {
        debug_assert!((0.0..=1.0).contains(&t));

        let corner = unit_corner_value(self.start_lambda, self.start_eta, t);

        (1.0 - t) + corner
    }

    /// End basis curvature g1(t) = t + c1(1 - t) at one normalized arc
    /// length.
    pub(crate) fn end_basis(&self, t: f64) -> f64 {
        debug_assert!((0.0..=1.0).contains(&t));

        let corner = unit_corner_value(self.end_lambda, self.end_eta, 1.0 - t);

        t + corner
    }

    /// Integral of the start basis curvature from zero to t: G0(t) =
    /// t - t^2 / 2 plus the turn of the start corner term over the
    /// distance t.
    pub(crate) fn start_basis_integral(&self, t: f64) -> f64 {
        debug_assert!((0.0..=1.0).contains(&t));

        let corner = unit_corner_turn_from_end(self.start_lambda, self.start_eta, t);

        t - 0.5 * t * t + corner
    }

    /// Integral of the end basis curvature from zero to t: G1(t) = t^2 / 2
    /// plus the turn of the end corner term over the width t from the
    /// start.
    pub(crate) fn end_basis_integral(&self, t: f64) -> f64 {
        debug_assert!((0.0..=1.0).contains(&t));

        let corner = unit_corner_turn_to_far_end(self.end_lambda, self.end_eta, t);

        0.5 * t * t + corner
    }

    /// Turn rate f(t) of the curve at one normalized arc length.
    pub(crate) fn turn_rate(&self, t: f64) -> f64 {
        self.start_line * self.start_basis(t) + self.end_line * self.end_basis(t)
    }

    /// Signed curvature of the curve for a chord of length one.
    pub(crate) fn curvature(&self, t: f64) -> f64 {
        debug_assert!(self.length > 0.0);

        self.turn_rate(t) / self.length
    }

    /// Change of the tangent angle in radians from the start to t:
    /// `start_line` * G0(t) + `end_line` * G1(t) in closed form.
    pub(crate) fn turn_from_start(&self, t: f64) -> f64 {
        self.start_line * self.start_basis_integral(t) + self.end_line * self.end_basis_integral(t)
    }

    /// Tangent angle at one normalized arc length, measured from the
    /// chord. Needs a solved curve.
    pub(crate) fn tangent_angle(&self, t: f64) -> f64 {
        self.start_angle + self.turn_from_start(t)
    }
}

/*
 * Smallest magnitude of a weight. A smaller magnitude is raised to it, and
 * the corner is then numerically infinite with a pole distance of about
 * 1e-8.
 */
const SMALLEST_WEIGHT: f64 = 1e-8;

/*
 * Limits of the quadrature grid.
 */
const BASE_PANEL_COUNT: usize = 8;
const COARSE_BASE_PANEL_COUNT: usize = 4;
const GREATEST_GRADED_EDGE_COUNT: usize = 30;
const GREATEST_EDGE_COUNT: usize = BASE_PANEL_COUNT + 1 + 2 * GREATEST_GRADED_EDGE_COUNT;
const GREATEST_NODE_COUNT: usize = (GREATEST_EDGE_COUNT - 1) * 16;
const GREATEST_COARSE_NODE_COUNT: usize =
    (COARSE_BASE_PANEL_COUNT + 2 * GREATEST_GRADED_EDGE_COUNT) * 8;

/*
 * Limits of the root search.
 */
const SCAN_SAMPLE_COUNT: usize = 1440;
const SCAN_REACH: f64 = 6.0 * PI;
const ROOT_TOLERANCE: f64 = 1e-12;
const REFINE_COUNT: usize = 64;
const SAME_TURN_TOLERANCE: f64 = 1e-9;
const SMALLEST_CHORD_LENGTH: f64 = 1e-9;

const SCAN_RESTART_INTERVAL: usize = 32;

/*
 * Limits of cubic approximation.
 */
const GREATEST_PANEL_TURN: f64 = 0.25;
const INTEGRATION_ALLOWANCE: f64 = 1e-12;
const GREATEST_DEPTH: u32 = 34;
const GREATEST_CUBIC_COUNT: usize = 2048;
const GREATEST_PANEL_COUNT: usize = 60000;

const GREATEST_NEAR_STEP_COUNT: usize = 12;
const NEAR_REACH: f64 = 2.0;
const GREATEST_NEAR_ANGLE_CHANGE: f64 = 0.5;

fn reduce_angle(angle: f64) -> f64 {
    debug_assert!(angle.is_finite());

    // C `remainder`: IEEE remainder, in (-π, π] for a full-turn modulus.
    angle - (angle / FULL_TURN).round_ties_even() * FULL_TURN
}

fn heading(forward_angle: f64, weight: f64) -> f64 {
    debug_assert!(forward_angle.is_finite());
    debug_assert!(weight.is_finite());

    let mut heading = forward_angle;

    if weight < 0.0 {
        heading += PI;
    }

    reduce_angle(heading)
}

fn weight_lambda(weight: f64) -> f64 {
    debug_assert!(weight.is_finite());

    let magnitude = weight.abs();
    let limited = magnitude.clamp(SMALLEST_WEIGHT, 1.0);
    let lambda = (1.0 - limited) / limited;
    debug_assert!(lambda >= 0.0);
    debug_assert!(lambda.is_finite());

    lambda
}

/// Sets the angles, the corner λ, the rounding η and the net turn
/// of a shape from its parameters.
fn prepare_shape(parameters: &CurveParameters, shape: &mut Curve) {
    debug_assert!(parameters.alpha.is_finite());
    debug_assert!(parameters.beta.is_finite());
    debug_assert!((-1.0..=1.0).contains(&parameters.start_weight));
    debug_assert!((-1.0..=1.0).contains(&parameters.end_weight));
    debug_assert!(parameters.start_eta.is_finite());
    debug_assert!(parameters.end_eta.is_finite());
    debug_assert!(parameters.start_eta >= 0.0);
    debug_assert!(parameters.end_eta >= 0.0);

    shape.start_angle = heading(parameters.alpha, parameters.start_weight);
    shape.end_angle = heading(-parameters.beta, parameters.end_weight);
    shape.start_lambda = weight_lambda(parameters.start_weight);
    shape.end_lambda = weight_lambda(parameters.end_weight);
    shape.start_eta = parameters.start_eta;
    shape.end_eta = parameters.end_eta;
    shape.turn = reduce_angle(shape.end_angle - shape.start_angle);
}

/// Raw net turn of a shape.
fn raw_turn(shape: &Curve) -> f64 {
    shape.end_angle - shape.start_angle
}

fn set_lines(share: f64, shape: &mut Curve) {
    debug_assert!(share.is_finite());
    debug_assert!(shape.turn.is_finite());
    debug_assert!(shape.start_lambda >= 0.0);
    debug_assert!(shape.end_lambda >= 0.0);

    let start_basis_turn = shape.start_basis_turn();
    let end_basis_turn = shape.end_basis_turn();

    shape.start_line = share / start_basis_turn;
    shape.end_line = (shape.turn - share) / end_basis_turn;
}

/// Start share of the net turn of a solved shape.
fn start_share(shape: &Curve) -> f64 {
    shape.start_line * shape.start_basis_turn()
}

/// Quadrature grid of one shape.
#[derive(Default)]
struct Grid {
    /// Number of valid nodes.
    count: usize,
    /// True when `start_rate` and `end_rate` are valid.
    has_rates: bool,
    /// Quadrature weight of each node.
    weight: Vec<f64>,
    /// Start basis integral G0 at each node.
    start_integral: Vec<f64>,
    /// End basis integral G1 at each node.
    end_integral: Vec<f64>,
    /// Rate of change of the tangent angle at each node with the start
    /// share: `start_integral` / J0 - `end_integral` / J1.
    share_rate: Vec<f64>,
    /// Start basis curvature g0 at each node. Valid when `has_rates` is true.
    start_rate: Vec<f64>,
    /// End basis curvature g1 at each node. Valid when `has_rates` is true.
    end_rate: Vec<f64>,
}

fn add_graded_edges(lambda: f64, from_end: bool, edges: &mut Vec<f64>) {
    debug_assert!(lambda >= 0.0);
    debug_assert!(edges.len() <= GREATEST_EDGE_COUNT);

    if lambda <= 0.0 {
        return;
    }

    let mut distance = 0.125 / lambda;
    let mut added = 0;

    while distance < 0.5 && added < GREATEST_GRADED_EDGE_COUNT && edges.len() < GREATEST_EDGE_COUNT
    {
        let edge = if from_end { 1.0 - distance } else { distance };

        edges.push(edge);
        added += 1;
        distance *= 2.0;
    }
}

fn build_grid(
    shape: &Curve,
    base_panel_count: usize,
    nodes_per_panel: usize,
    with_rates: bool,
) -> Grid {
    debug_assert!((1..=BASE_PANEL_COUNT).contains(&base_panel_count));
    debug_assert!(nodes_per_panel == 8 || nodes_per_panel == 16);
    debug_assert!(shape.start_lambda >= 0.0);
    debug_assert!(shape.end_lambda >= 0.0);
    debug_assert!(shape.start_eta >= 0.0);
    debug_assert!(shape.end_eta >= 0.0);

    let mut edges: Vec<f64> = Vec::with_capacity(GREATEST_EDGE_COUNT);

    for index in 0..=base_panel_count {
        edges.push(index as f64 / base_panel_count as f64);
    }

    add_graded_edges(shape.start_lambda, false, &mut edges);
    add_graded_edges(shape.end_lambda, true, &mut edges);

    // Insertion sort. The list has at most GREATEST_EDGE_COUNT edges.
    for index in 1..edges.len() {
        let edge = edges[index];
        let mut position = index;

        while position > 0 && edges[position - 1] > edge {
            edges[position] = edges[position - 1];
            position -= 1;
        }

        edges[position] = edge;
    }

    let (node_x, node_scale): (&[f64], &[f64]) = if nodes_per_panel == 8 {
        (&GL_X_8, &GL_SCALE_8)
    } else {
        (&GL_X_16, &GL_SCALE_16)
    };

    let start_lambda = shape.start_lambda;
    let end_lambda = shape.end_lambda;
    let start_eta = shape.start_eta;
    let end_eta = shape.end_eta;
    let start_scale = unit_corner_scale(start_lambda, start_eta);
    let end_scale = unit_corner_scale(end_lambda, end_eta);
    let start_basis_turn = shape.start_basis_turn();
    let end_basis_turn = shape.end_basis_turn();

    let mut grid = Grid {
        weight: Vec::with_capacity(GREATEST_NODE_COUNT),
        start_integral: Vec::with_capacity(GREATEST_NODE_COUNT),
        end_integral: Vec::with_capacity(GREATEST_NODE_COUNT),
        share_rate: Vec::with_capacity(GREATEST_NODE_COUNT),
        start_rate: if with_rates {
            Vec::with_capacity(GREATEST_NODE_COUNT)
        } else {
            Vec::new()
        },
        end_rate: if with_rates {
            Vec::with_capacity(GREATEST_NODE_COUNT)
        } else {
            Vec::new()
        },
        ..Default::default()
    };

    // First pass: weights, integrals, share rates.
    let mut panel_starts: Vec<(f64, f64)> = Vec::with_capacity(GREATEST_EDGE_COUNT);

    for index in 1..edges.len() {
        let begin = edges[index - 1];
        let end = edges[index];
        let width = end - begin;

        // A duplicate edge gives an empty panel, which adds nothing.
        if width <= 0.0 {
            continue;
        }

        panel_starts.push((begin, width));

        for (&nx, &nw) in node_x.iter().zip(node_scale.iter()).take(nodes_per_panel) {
            debug_assert!(grid.weight.len() < GREATEST_NODE_COUNT);

            let t = begin + width * nx;
            let start_corner =
                unit_corner_turn_from_end_with_scale(start_lambda, start_eta, start_scale, t);
            let end_corner =
                unit_corner_turn_to_far_end_with_scale(end_lambda, end_eta, end_scale, t);
            let start_integral = t - 0.5 * t * t + start_corner;
            let end_integral = 0.5 * t * t + end_corner;

            grid.weight.push(width * nw);
            grid.start_integral.push(start_integral);
            grid.end_integral.push(end_integral);
            grid.share_rate
                .push(start_integral / start_basis_turn - end_integral / end_basis_turn);
        }
    }

    debug_assert!(!grid.weight.is_empty());

    grid.count = grid.weight.len();
    grid.has_rates = with_rates;

    if !with_rates {
        return grid;
    }

    // Second pass for the basis curvatures, with the same nodes.
    for &(begin, width) in &panel_starts {
        for &nx in node_x.iter().take(nodes_per_panel) {
            let t = begin + width * nx;
            let start_corner =
                unit_corner_value_with_scale(start_lambda, start_eta, start_scale, t);
            let end_corner = unit_corner_value_with_scale(end_lambda, end_eta, end_scale, 1.0 - t);

            grid.start_rate.push((1.0 - t) + start_corner);
            grid.end_rate.push(t + end_corner);
        }
    }

    debug_assert!(grid.start_rate.len() == grid.count);

    grid
}

/// End point of the curve in units of the curve length, and the derivative
/// of that end point with respect to the start share.
#[derive(Clone, Copy)]
struct EndPoint {
    point: Vec2,
    slope: Vec2,
}

fn measure_end_point(grid: &Grid, shape: &mut Curve, share: f64) -> EndPoint {
    debug_assert!(share.is_finite());
    debug_assert!(grid.count > 0);

    set_lines(share, shape);

    let start_angle = shape.start_angle;
    let start_line = shape.start_line;
    let end_line = shape.end_line;
    let mut horizontal = 0.0;
    let mut vertical = 0.0;
    let mut horizontal_slope = 0.0;
    let mut vertical_slope = 0.0;

    for index in 0..grid.count {
        let start_integral = grid.start_integral[index];
        let end_integral = grid.end_integral[index];
        let angle = start_angle + start_line * start_integral + end_line * end_integral;

        // Tangent angle changes with the share at this rate.
        let rate = grid.share_rate[index];
        let weight = grid.weight[index];
        let cosine = angle.cos();
        let sine = angle.sin();

        horizontal += weight * cosine;
        vertical += weight * sine;
        horizontal_slope -= weight * sine * rate;
        vertical_slope += weight * cosine * rate;
    }

    EndPoint {
        point: Vec2::new(horizontal, vertical),
        slope: Vec2::new(horizontal_slope, vertical_slope),
    }
}

fn measure_turning(grid: &Grid, shape: &mut Curve, share: f64) -> f64 {
    debug_assert!(share.is_finite());
    debug_assert!(grid.count > 0);
    debug_assert!(grid.has_rates);

    set_lines(share, shape);

    let start_line = shape.start_line;
    let end_line = shape.end_line;
    let mut turning = 0.0;

    for index in 0..grid.count {
        let turn_rate = start_line * grid.start_rate[index] + end_line * grid.end_rate[index];

        turning += grid.weight[index] * turn_rate.abs();
    }

    debug_assert!(turning >= 0.0);

    turning
}

/// Sets the length of a shape from the end point of its solved share, whose
/// distance from the origin must be greater than `SMALLEST_CHORD_LENGTH`.
fn complete_shape(end_point: Vec2, shape: &mut Curve) {
    let distance = end_point.hypot();

    debug_assert!(distance > SMALLEST_CHORD_LENGTH);

    shape.length = 1.0 / distance;

    debug_assert!(shape.length > 0.0);
    debug_assert!(shape.length.is_finite());
}

/// Whether two finite vertical end point parts bracket a root.
fn parts_bracket_root(first: f64, second: f64) -> bool {
    debug_assert!(first.is_finite());
    debug_assert!(second.is_finite());

    (first < 0.0) != (second < 0.0)
}

/// Whether a measured end point is a root.
fn end_point_is_root(end_point: Vec2) -> bool {
    end_point.y.is_finite() && end_point.y.abs() <= ROOT_TOLERANCE && end_point.x > 0.0
}

/// The best root of a scan so far — the one with the least total turning.
#[derive(Default)]
struct RootChoice {
    share: f64,
    distance: f64,
    turning: f64,
    end_point: Vec2,
    found: bool,
}

fn offer_root(
    fine: &Grid,
    shape: &mut Curve,
    share: f64,
    end_point: Vec2,
    choice: &mut RootChoice,
) {
    debug_assert!(fine.count > 0);
    debug_assert!(share.is_finite());

    if end_point.x.partial_cmp(&0.0) != Some(core::cmp::Ordering::Greater) {
        return;
    }

    let turning = measure_turning(fine, shape, share);

    if !choice.found || turning < choice.turning {
        choice.share = share;
        choice.distance = end_point.hypot();
        choice.turning = turning;
        choice.end_point = end_point;
        choice.found = true;
    }
}

#[allow(unused_assignments)] // high_value is written for symmetry with the
// low side, as in the C++ original; only low_value drives the secant guess.
fn try_refine_root(
    grid: &Grid,
    shape: &mut Curve,
    low: f64,
    high: f64,
    low_part: f64,
    high_part: f64,
    root: &mut f64,
    end_point: &mut Vec2,
) -> bool {
    debug_assert!(grid.count > 0);
    debug_assert!(low.is_finite());
    debug_assert!(high.is_finite());
    debug_assert!(parts_bracket_root(low_part, high_part));

    if low_part.abs() <= ROOT_TOLERANCE {
        let measured = measure_end_point(grid, shape, low);

        *root = low;
        *end_point = measured.point;

        return true;
    }

    if high_part.abs() <= ROOT_TOLERANCE {
        let measured = measure_end_point(grid, shape, high);

        *root = high;
        *end_point = measured.point;

        return true;
    }

    let mut low_share = low;
    let mut high_share = high;
    let mut low_value = low_part;
    let mut high_value = high_part;
    let mut guess = low_share + 0.5 * (high_share - low_share);
    let value_span = low_value - high_value;

    if value_span != 0.0 {
        let fraction = low_value / value_span;

        if fraction > 0.02 && fraction < 0.98 {
            guess = low_share + (high_share - low_share) * fraction;
        }
    }

    for _ in 0..REFINE_COUNT {
        if guess == low_share || guess == high_share {
            break;
        }

        let measured = measure_end_point(grid, shape, guess);
        let value = measured.point.y;

        if !value.is_finite() {
            break;
        }

        if value.abs() <= ROOT_TOLERANCE {
            *root = guess;
            *end_point = measured.point;

            return true;
        }

        let same_side_as_low = (value < 0.0) == (low_value < 0.0);

        if same_side_as_low {
            low_share = guess;
            low_value = value;
        } else {
            high_share = guess;
            high_value = value;
        }

        // Newton step from this measurement, kept inside the bracket.
        let slope = measured.slope.y;
        let mut next = low_share + 0.5 * (high_share - low_share);

        if slope != 0.0 && slope.is_finite() {
            let newton = guess - value / slope;

            if newton > low_share && newton < high_share {
                next = newton;
            }
        }

        guess = next;
    }

    false
}

fn refine_bracket(
    fine: &Grid,
    shape: &mut Curve,
    low: f64,
    high: f64,
    low_point: Vec2,
    high_point: Vec2,
    choice: &mut RootChoice,
) {
    debug_assert!(fine.count > 0);
    debug_assert!(low.is_finite());
    debug_assert!(high.is_finite());

    if !(low_point.y.is_finite() && high_point.y.is_finite()) {
        return;
    }

    if !parts_bracket_root(low_point.y, high_point.y) {
        return;
    }

    let mut root = 0.0;
    let mut end_point = Vec2::ZERO;

    if try_refine_root(
        fine,
        shape,
        low,
        high,
        low_point.y,
        high_point.y,
        &mut root,
        &mut end_point,
    ) {
        offer_root(fine, shape, root, end_point, choice);
    }
}

fn examine_bracket(
    fine: &Grid,
    shape: &mut Curve,
    low: f64,
    high: f64,
    step: f64,
    choice: &mut RootChoice,
) {
    debug_assert!(fine.count > 0);
    debug_assert!(low.is_finite());
    debug_assert!(high.is_finite());
    debug_assert!(high > low);
    debug_assert!(step > 0.0);

    let fine_low = measure_end_point(fine, shape, low);
    let fine_high = measure_end_point(fine, shape, high);
    let low_is_root = end_point_is_root(fine_low.point);
    let high_is_root = end_point_is_root(fine_high.point);

    if low_is_root {
        offer_root(fine, shape, low, fine_low.point, choice);
    }

    if high_is_root {
        offer_root(fine, shape, high, fine_high.point, choice);
    }

    if low_is_root || high_is_root {
        return;
    }

    if !(fine_low.point.y.is_finite() && fine_high.point.y.is_finite()) {
        return;
    }

    if parts_bracket_root(fine_low.point.y, fine_high.point.y) {
        refine_bracket(
            fine,
            shape,
            low,
            high,
            fine_low.point,
            fine_high.point,
            choice,
        );

        return;
    }

    // The root is near one end. It is in the interval on the other side
    // of that end, which the coarse grid did not see as a bracket.
    let lower_low = low - step;
    let fine_lower_low = measure_end_point(fine, shape, lower_low);
    let lower_brackets = fine_lower_low.point.y.is_finite()
        && parts_bracket_root(fine_lower_low.point.y, fine_high.point.y);

    if lower_brackets {
        refine_bracket(
            fine,
            shape,
            lower_low,
            high,
            fine_lower_low.point,
            fine_high.point,
            choice,
        );

        return;
    }

    let upper_high = high + step;
    let fine_upper_high = measure_end_point(fine, shape, upper_high);

    refine_bracket(
        fine,
        shape,
        low,
        upper_high,
        fine_low.point,
        fine_upper_high.point,
        choice,
    );
}

fn sample_share_scan(grid: &Grid, shape: &mut Curve, points: &mut [Vec2]) {
    debug_assert!(grid.count > 0);
    debug_assert!(grid.count <= GREATEST_COARSE_NODE_COUNT);
    debug_assert!(shape.start_angle.is_finite());
    debug_assert!(shape.turn.is_finite());

    let start_basis_turn = shape.start_basis_turn();
    let end_basis_turn = shape.end_basis_turn();
    let first_share = 0.5 * shape.turn - SCAN_REACH;
    let step = 2.0 * SCAN_REACH / (SCAN_SAMPLE_COUNT - 1) as f64;

    // The angle of a node is linear in the share, therefore a share step adds a
    // fixed delta per node. Angle addition identities update the sin
    // and cos of each node with the sin and cos of its
    // delta, instead of calling sin() and cos() for every share.
    let mut cosines = vec![0.0; grid.count];
    let mut sines = vec![0.0; grid.count];
    let mut step_cosines = vec![0.0; grid.count];
    let mut step_sines = vec![0.0; grid.count];
    let mut weight_magnitude = 0.0;
    let mut greatest_integral_magnitude = 0.0f64;

    for index in 0..grid.count {
        let start_integral = grid.start_integral[index] / start_basis_turn;
        let end_integral = grid.end_integral[index] / end_basis_turn;
        let rate = start_integral - end_integral;
        let increment = step * rate;
        let integral_magnitude = start_integral.abs() + end_integral.abs();
        let absolute_weight = grid.weight[index].abs();

        step_cosines[index] = increment.cos();
        step_sines[index] = increment.sin();
        weight_magnitude += absolute_weight;
        greatest_integral_magnitude = greatest_integral_magnitude.max(integral_magnitude);
    }

    let last_share = first_share + step * (SCAN_SAMPLE_COUNT - 1) as f64;
    let greatest_share = first_share.abs().max(last_share.abs());
    let phase_scale = 1.0
        + shape.start_angle.abs()
        + (shape.turn.abs() + 2.0 * greatest_share) * greatest_integral_magnitude;
    let weight_scale = weight_magnitude.max(1.0);
    let sign_allowance = 64.0
        * f64::EPSILON
        * (grid.count + SCAN_RESTART_INTERVAL + 8) as f64
        * phase_scale
        * weight_scale;

    for (sample, point) in points.iter_mut().enumerate() {
        let share = first_share + step * sample as f64;
        let mut horizontal = 0.0;
        let mut vertical = 0.0;

        if sample % SCAN_RESTART_INTERVAL == 0 {
            set_lines(share, shape);

            for index in 0..grid.count {
                let angle = shape.start_angle
                    + shape.start_line * grid.start_integral[index]
                    + shape.end_line * grid.end_integral[index];
                let cosine = angle.cos();
                let sine = angle.sin();
                let weight = grid.weight[index];

                cosines[index] = cosine;
                sines[index] = sine;
                horizontal += weight * cosine;
                vertical += weight * sine;
            }
        } else {
            for index in 0..grid.count {
                let cosine =
                    cosines[index] * step_cosines[index] - sines[index] * step_sines[index];
                let sine = sines[index] * step_cosines[index] + cosines[index] * step_sines[index];
                let weight = grid.weight[index];

                cosines[index] = cosine;
                sines[index] = sine;
                horizontal += weight * cosine;
                vertical += weight * sine;
            }
        }

        if !sign_allowance.is_finite()
            || !horizontal.is_finite()
            || !vertical.is_finite()
            || horizontal.abs() <= sign_allowance
            || vertical.abs() <= sign_allowance
        {
            let direct = measure_end_point(grid, shape, share);

            *point = direct.point;
        } else {
            *point = Vec2::new(horizontal, vertical);
        }
    }
}

fn scan_share(coarse: &Grid, fine: &Grid, shape: &mut Curve, choice: &mut RootChoice) {
    debug_assert!(coarse.count > 0);
    debug_assert!(fine.count > 0);
    debug_assert!(shape.turn.is_finite());

    let center = 0.5 * shape.turn;
    let step = 2.0 * SCAN_REACH / (SCAN_SAMPLE_COUNT - 1) as f64;
    let mut points = vec![Vec2::ZERO; SCAN_SAMPLE_COUNT];

    sample_share_scan(coarse, shape, &mut points);

    for (sample, w) in points.windows(2).enumerate() {
        let share = center - SCAN_REACH + step * (sample + 1) as f64;
        let previous = w[0];
        let current = w[1];
        let brackets = previous.y.is_finite()
            && current.y.is_finite()
            && parts_bracket_root(previous.y, current.y);

        if brackets {
            // A bracket of the rotated samples is checked with direct
            // measurements.
            let direct_previous = measure_end_point(coarse, shape, share - step);
            let direct_current = measure_end_point(coarse, shape, share);
            let faces_forward = direct_previous.point.x > 0.0 || direct_current.point.x > 0.0;
            let direct_brackets = direct_previous.point.y.is_finite()
                && direct_current.point.y.is_finite()
                && parts_bracket_root(direct_previous.point.y, direct_current.point.y);

            if faces_forward && direct_brackets {
                examine_bracket(fine, shape, share - step, share, step, choice);
            }
        }
    }
}

/*
 * Limits of the predicted root.
 */
const PREDICTED_ANGLE_LIMIT: f64 = 2.1;
const PREDICTED_REACH: f64 = 3.0;
const PREDICTED_STEP_COUNT: usize = 16;

fn try_predicted_root(
    fine: &Grid,
    shape: &mut Curve,
    share: &mut f64,
    end_point: &mut Vec2,
) -> bool {
    debug_assert!(fine.count > 0);
    debug_assert!(shape.turn.is_finite());

    let start_basis_turn = shape.start_basis_turn();
    let end_basis_turn = shape.end_basis_turn();
    let mut start_sum = 0.0;
    let mut end_sum = 0.0;

    for index in 0..fine.count {
        start_sum += fine.weight[index] * fine.start_integral[index];
        end_sum += fine.weight[index] * fine.end_integral[index];
    }

    let rate = start_sum / start_basis_turn - end_sum / end_basis_turn;
    let mut predicted = 0.5 * shape.turn;

    if rate != 0.0 {
        predicted = -(shape.start_angle + shape.turn * end_sum / end_basis_turn) / rate;
    }

    if !predicted.is_finite() {
        return false;
    }

    let mut current = predicted;

    for _ in 0..PREDICTED_STEP_COUNT {
        let measured = measure_end_point(fine, shape, current);
        let value = measured.point.y;

        if !value.is_finite() {
            return false;
        }

        if value.abs() <= ROOT_TOLERANCE {
            let distance = measured.point.hypot();
            let is_ahead = measured.point.x > 0.0 && distance > SMALLEST_CHORD_LENGTH;
            let is_central = (current - 0.5 * shape.turn).abs() <= PREDICTED_REACH;

            if is_ahead && is_central {
                *share = current;
                *end_point = measured.point;

                return true;
            }

            return false;
        }

        let slope = measured.slope.y;

        if slope == 0.0 || !slope.is_finite() {
            return false;
        }

        let next = current - value / slope;
        let travel = (next - predicted).abs();

        if !next.is_finite() || travel > PREDICTED_REACH {
            return false;
        }

        current = next;
    }

    false
}

impl Curve {
    /// Solves the curve for given weights. Both angles must be finite, both
    /// weights from minus one to one, and both η at least zero.
    ///
    /// Returns true when a curve that meets both tangent angles was found.
    pub(crate) fn try_solve_with_weights(&mut self, parameters: &CurveParameters) -> bool {
        debug_assert!(parameters.alpha.is_finite());
        debug_assert!(parameters.beta.is_finite());
        debug_assert!((-1.0..=1.0).contains(&parameters.start_weight));
        debug_assert!((-1.0..=1.0).contains(&parameters.end_weight));
        debug_assert!(parameters.start_eta >= 0.0);
        debug_assert!(parameters.end_eta >= 0.0);

        let mut candidate = Curve::default();

        prepare_shape(parameters, &mut candidate);

        let coarse = build_grid(&candidate, COARSE_BASE_PANEL_COUNT, 8, false);
        let fine = build_grid(&candidate, BASE_PANEL_COUNT, 16, true);

        let principal_turn = candidate.turn;
        let raw = raw_turn(&candidate);

        let headings_are_moderate = candidate.start_angle.abs() <= PREDICTED_ANGLE_LIMIT
            && candidate.end_angle.abs() <= PREDICTED_ANGLE_LIMIT;

        if headings_are_moderate {
            candidate.turn = raw;

            let mut predicted_share = 0.0;
            let mut predicted_end = Vec2::ZERO;

            if try_predicted_root(
                &fine,
                &mut candidate,
                &mut predicted_share,
                &mut predicted_end,
            ) {
                set_lines(predicted_share, &mut candidate);
                complete_shape(predicted_end, &mut candidate);
                *self = candidate;

                return true;
            }

            candidate.turn = principal_turn;
        }

        let turns = [
            raw,
            principal_turn,
            principal_turn - FULL_TURN,
            principal_turn + FULL_TURN,
        ];

        let mut choice = RootChoice::default();
        let mut best_turn = raw;

        for (index, &turn) in turns.iter().enumerate() {
            if choice.found {
                break;
            }

            let difference = (turn - raw).abs();

            if index > 0 && difference <= SAME_TURN_TOLERANCE {
                continue;
            }

            candidate.turn = turn;
            scan_share(&coarse, &fine, &mut candidate, &mut choice);
            best_turn = turn;
        }

        if !choice.found || choice.distance <= SMALLEST_CHORD_LENGTH {
            return false;
        }

        candidate.turn = best_turn;
        set_lines(choice.share, &mut candidate);
        complete_shape(choice.end_point, &mut candidate);
        *self = candidate;

        true
    }

    /// Solves the curve for given weights from a nearby solved curve. The
    /// nearby curve is only read; it can be this curve.
    pub(crate) fn try_solve_with_weights_near(
        &mut self,
        parameters: &CurveParameters,
        nearby: &Curve,
    ) -> bool {
        debug_assert!(parameters.alpha.is_finite());
        debug_assert!(parameters.beta.is_finite());
        debug_assert!((-1.0..=1.0).contains(&parameters.start_weight));
        debug_assert!((-1.0..=1.0).contains(&parameters.end_weight));
        debug_assert!(parameters.start_eta >= 0.0);
        debug_assert!(parameters.end_eta >= 0.0);
        debug_assert!(nearby.length > 0.0);

        let mut candidate = Curve::default();

        prepare_shape(parameters, &mut candidate);

        let start_change = candidate.start_angle - nearby.start_angle;
        let end_change = candidate.end_angle - nearby.end_angle;
        let raw = raw_turn(&candidate);
        let principal_difference = (nearby.turn - candidate.turn).abs();
        let raw_difference = (nearby.turn - raw).abs();
        let mut branch_turn = candidate.turn;
        let mut branch_difference = principal_difference;

        if raw_difference < principal_difference {
            branch_turn = raw;
            branch_difference = raw_difference;
        }

        let angles_are_near = start_change.abs() <= GREATEST_NEAR_ANGLE_CHANGE
            && end_change.abs() <= GREATEST_NEAR_ANGLE_CHANGE
            && branch_difference < PI;
        let nearby_share = start_share(nearby);
        let mut is_solved = false;

        if angles_are_near && nearby_share.is_finite() {
            let fine = build_grid(&candidate, BASE_PANEL_COUNT, 16, false);
            candidate.turn = branch_turn;

            let mut share = nearby_share;

            for _ in 0..GREATEST_NEAR_STEP_COUNT {
                let measured = measure_end_point(&fine, &mut candidate, share);
                let value = measured.point.y;

                if !value.is_finite() {
                    break;
                }

                if value.abs() <= ROOT_TOLERANCE {
                    let distance = measured.point.hypot();

                    if measured.point.x > 0.0 && distance > SMALLEST_CHORD_LENGTH {
                        complete_shape(measured.point, &mut candidate);
                        is_solved = true;
                    }

                    break;
                }

                let slope = measured.slope.y;

                if slope == 0.0 || !slope.is_finite() {
                    break;
                }

                let next = share - value / slope;
                let distance = (next - nearby_share).abs();

                if !next.is_finite() || distance > NEAR_REACH {
                    break;
                }

                share = next;
            }
        }

        if is_solved {
            *self = candidate;

            return true;
        }

        self.try_solve_with_weights(parameters)
    }

    /// Approximates the solved curve with cubic curves from (0, 0) to
    /// (1, 0) with an upward positive Y axis.
    ///
    /// Failure clears `sink` and restarts it at (0, 0). The causes are a
    /// curve that was not solved, an exhausted measurement limit, and an
    /// exhausted cubic curve limit.
    ///
    /// `maximum_error` is a positive limit for the distance between the
    /// exact curve and the cubic curves, in unit chord coordinates.
    pub(crate) fn try_approximate_with_cubics(
        &self,
        maximum_error: f64,
        sink: &mut CurveSink,
    ) -> bool {
        debug_assert!(maximum_error > 0.0);

        let start_point = Vec2::ZERO;
        let is_solved = self.length > 0.0;

        debug_assert!(is_solved);
        if !is_solved {
            sink.erase();
            sink.restart(start_point);

            return false;
        }

        try_approximate_solved_shape(self, maximum_error, sink)
    }
}

struct Approximation<'a> {
    shape: &'a Curve,
    curves: &'a mut CurveSink,
    maximum_error: f64,
    remaining_measurements: usize,
    remaining_cubics: usize,
    failed: bool,
}

fn measure_panel(shape: &Curve, begin: f64, width: f64) -> Vec2 {
    debug_assert!(begin >= 0.0);
    debug_assert!(width > 0.0);
    debug_assert!(begin + width <= 1.0 + f64::EPSILON);

    let mut horizontal = 0.0;
    let mut vertical = 0.0;

    for index in 0..16 {
        let t = (begin + width * GL_X_16[index]).min(1.0);
        let angle = shape.tangent_angle(t);
        let weight = width * GL_SCALE_16[index];

        horizontal += weight * angle.cos();
        vertical += weight * angle.sin();
    }

    Vec2::new(horizontal * shape.length, vertical * shape.length)
}

fn add_cubic(
    approximation: &mut Approximation,
    start_point: Vec2,
    end_point: Vec2,
    start_angle: f64,
    end_angle: f64,
    arc_length: f64,
) {
    debug_assert!(approximation.remaining_cubics > 0);
    debug_assert!(arc_length > 0.0);

    let handle = arc_length / 3.0;
    let start_direction = Vec2::new(start_angle.cos(), start_angle.sin());
    let end_direction = Vec2::new(end_angle.cos(), end_angle.sin());
    let first_control = start_point + start_direction * handle;
    let second_control = end_point - end_direction * handle;

    approximation
        .curves
        .curve_to(first_control, second_control, end_point);
    approximation.remaining_cubics -= 1;
}

fn approximate_range(
    approximation: &mut Approximation,
    begin: f64,
    end: f64,
    depth: u32,
    start_point: Vec2,
    end_point: &mut Vec2,
) {
    debug_assert!(begin >= 0.0);
    debug_assert!(end > begin);
    debug_assert!(end <= 1.0 + f64::EPSILON);
    debug_assert!(depth <= GREATEST_DEPTH);

    let shape = approximation.shape;
    let width = end - begin;
    let middle = begin + 0.5 * width;
    let quarter_width = 0.25 * width;
    let start_angle = shape.tangent_angle(begin);

    let mut piece_point = start_point;
    let mut sample_points = [start_point; 3];
    let mut sample_angles = [start_angle; 3];
    let mut variation = 0.0;
    let mut piece_angle = start_angle;

    for index in 0..4 {
        let piece_begin = begin + quarter_width * index as f64;
        let piece_end = (piece_begin + quarter_width).min(1.0);
        let displacement = measure_panel(shape, piece_begin, quarter_width);
        let next_angle = shape.tangent_angle(piece_end);

        piece_point += displacement;
        variation += (next_angle - piece_angle).abs();
        piece_angle = next_angle;

        if index < 3 {
            sample_points[index] = piece_point;
            sample_angles[index] = piece_angle;
        }
    }

    let end_angle = piece_angle;
    let split_turn = end_angle - start_angle;
    let split_displacement = piece_point - start_point;
    let turn_magnitude = variation.max(split_turn.abs());
    let mut needs_split = turn_magnitude > GREATEST_PANEL_TURN;

    if !needs_split {
        let whole_displacement = measure_panel(shape, begin, width);
        let difference = whole_displacement - split_displacement;
        let error = difference.hypot();
        let share = INTEGRATION_ALLOWANCE * width;
        let scale = width
            + start_point.x.abs()
            + start_point.y.abs()
            + piece_point.x.abs()
            + piece_point.y.abs();
        let floor = 32.0 * f64::EPSILON * scale;
        let panel_allowance = share.max(floor);

        if error > panel_allowance {
            needs_split = true;
        }
    }

    // The cubic curve is compared at three interior points, because it can
    // pass through the middle point and still leave the curve.
    if !needs_split {
        let arc_length = width * shape.length;
        let handle = arc_length / 3.0;
        let start_direction = Vec2::new(start_angle.cos(), start_angle.sin());
        let end_direction = Vec2::new(end_angle.cos(), end_angle.sin());
        let first_control = start_point + start_direction * handle;
        let second_control = piece_point - end_direction * handle;
        let parameters = [0.25, 0.5, 0.75];

        for index in 0..3 {
            let t = parameters[index];
            let s = 1.0 - t;
            let start_share = s * s * s;
            let first_share = 3.0 * s * s * t;
            let second_share = 3.0 * s * t * t;
            let end_share = t * t * t;
            let on_cubic = start_share * start_point
                + first_share * first_control
                + second_share * second_control
                + end_share * piece_point;
            let sample_angle = sample_angles[index];
            let across = Vec2::new(-sample_angle.sin(), sample_angle.cos());
            let cubic_error = on_cubic - sample_points[index];
            let cross_distance = cubic_error.x * across.x + cubic_error.y * across.y;

            if cross_distance.abs() > approximation.maximum_error {
                needs_split = true;
            }
        }
    }

    const SPENT: usize = 5;

    if approximation.remaining_measurements > SPENT {
        approximation.remaining_measurements -= SPENT;
    } else {
        approximation.remaining_measurements = 0;
        approximation.failed = true;
    }

    if needs_split && depth < GREATEST_DEPTH && !approximation.failed {
        let mut inner_point = Vec2::ZERO;

        approximate_range(
            approximation,
            begin,
            middle,
            depth + 1,
            start_point,
            &mut inner_point,
        );
        approximate_range(
            approximation,
            middle,
            end,
            depth + 1,
            inner_point,
            end_point,
        );

        return;
    }

    *end_point = piece_point;

    if approximation.failed {
        return;
    }

    if approximation.remaining_cubics == 0 {
        approximation.failed = true;

        return;
    }

    let arc_length = width * shape.length;

    add_cubic(
        approximation,
        start_point,
        *end_point,
        start_angle,
        end_angle,
        arc_length,
    );
}

fn try_approximate_solved_shape(
    solved: &Curve,
    maximum_error: f64,
    curves: &mut CurveSink,
) -> bool {
    debug_assert!(maximum_error > 0.0);
    debug_assert!(solved.length > 0.0);

    let start_point = Vec2::ZERO;

    curves.restart(start_point);

    let mut final_point = Vec2::ZERO;
    let failed;

    {
        let mut approximation = Approximation {
            shape: solved,
            curves: &mut *curves,
            maximum_error,
            remaining_measurements: GREATEST_PANEL_COUNT,
            remaining_cubics: GREATEST_CUBIC_COUNT,
            failed: false,
        };

        approximate_range(
            &mut approximation,
            0.0,
            1.0,
            0,
            start_point,
            &mut final_point,
        );
        failed = approximation.failed;
    }

    let curve_count = curves.curve_count();

    if failed || curve_count == 0 {
        curves.erase();
        curves.restart(start_point);

        return false;
    }

    debug_assert!(curve_count > 0);

    let point_count = curves.point_count();
    let last_index = point_count - 1;
    let last_point = Vec2::new(1.0, 0.0);
    let first_control = curves.point_at_index(1);
    let second_control = curves.point_at_index(last_index - 1);
    let first_edge = first_control - start_point;
    let second_edge = second_control - last_point;
    let first_handle = first_edge.hypot();
    let second_handle = second_edge.hypot();
    let start_direction = Vec2::new(solved.start_angle.cos(), solved.start_angle.sin());
    let end_direction = Vec2::new(solved.end_angle.cos(), solved.end_angle.sin());

    let corrected_first_control = start_point + start_direction * first_handle;
    let corrected_second_control = last_point - end_direction * second_handle;
    curves.set_point_at_index(1, corrected_first_control);
    curves.set_point_at_index(last_index - 1, corrected_second_control);
    curves.set_point_at_index(last_index, last_point);

    true
}
