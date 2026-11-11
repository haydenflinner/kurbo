//! The S9 spline solver: knot angles that equalize curvature across joins.
//!
//! Rust port of Aurimas Gasiulis's `Splines/SplineS9.cpp` (MIT license):
//! <https://github.com/aurimasg/splines>, <https://gasiulis.name/new-spline/>.
//! Conceptually similar to a global G2 cubic solver, but uses non-polynomial
//! curves as building blocks. Angle signs follow the source: `vector_angle`
//! is `atan2(-y, x)`, i.e. Y grows downward in the input coordinates.

use crate::spline::curve::{Curve, CurveParameters};
use alloc::vec;
use alloc::vec::Vec;

use crate::Vec2;
#[cfg(not(feature = "std"))]
use crate::common::FloatFuncs;
use crate::spline::tridiag::{solve_tridiagonal, solve_tridiagonal_cyclic};
use crate::spline::{Cubic, CurveSink};
use core::f64::consts::PI;

/// Angle of a vector, in radians. Positive angle is counter-clock-wise.
/// Input vector does not have to be normalized.
fn vector_angle(v: Vec2) -> f64 {
    (-v.y).atan2(v.x)
}

/// Normalizes an angle in radians to -PI..PI range.
fn normalize_angle(radians: f64) -> f64 {
    let pi2 = PI + PI;
    let r = radians / pi2;

    pi2 * (r - r.round())
}

/// Converts absolute knot angle to alpha angle relative to segment.
fn absolute_to_alpha(knot_angle: f64, segment_angle: f64) -> f64 {
    debug_assert!((-PI..=PI).contains(&segment_angle));

    knot_angle - segment_angle
}

/// Converts alpha knot angle relative to segment to absolute angle.
fn alpha_to_absolute(knot_angle: f64, segment_angle: f64) -> f64 {
    debug_assert!((-PI..=PI).contains(&segment_angle));

    knot_angle + segment_angle
}

/// Converts absolute knot angle to beta angle relative to segment.
fn absolute_to_beta(knot_angle: f64, segment_angle: f64) -> f64 {
    debug_assert!((-PI..=PI).contains(&segment_angle));

    segment_angle - knot_angle
}

/// Converts beta knot angle relative to segment to absolute angle.
fn beta_to_absolute(knot_angle: f64, segment_angle: f64) -> f64 {
    debug_assert!((-PI..=PI).contains(&segment_angle));

    -knot_angle + segment_angle
}

/// Rotates a point around the coordinate system origin.
fn rotate_point_around_origin(v: Vec2, radians: f64) -> Vec2 {
    let s = radians.sin();
    let c = radians.cos();

    Vec2::new(v.x * c + v.y * s, -v.x * s + v.y * c)
}

fn pole_axis(beta: f64) -> f64 {
    const K: f64 = 0.3;

    let beta2 = beta * 2.0;

    let v = ((1.0 + K) / (2.0 * K) * (K * beta2.sin() / (1.0 + K * beta2.cos())).atan()).sinh();

    v / 2.0
}

#[derive(Clone, Copy)]
struct AngleRange {
    min_angle: f64,
    max_angle: f64,
}

/// Rotation range of a knot: absolute angles between the curvature pole of
/// the segment before it and the pole of the segment after it, see
/// [`pole_axis`].
fn rotation_range_for_segment_pair(
    prev_knot_angle: f64,
    next_knot_angle: f64,
    prev_segment_angle: f64,
    next_segment_angle: f64,
) -> AngleRange {
    // Rotation limit axis for beta angle of the previous segment.
    let beta_limit = beta_to_absolute(
        pole_axis(absolute_to_alpha(prev_knot_angle, prev_segment_angle)),
        prev_segment_angle,
    );

    // Rotation limit axis for alpha angle of the next segment.
    let alpha_limit = alpha_to_absolute(
        pole_axis(absolute_to_beta(next_knot_angle, next_segment_angle)),
        next_segment_angle,
    );

    let axis = (beta_limit + alpha_limit) / 2.0;
    let range = (PI - normalize_angle(beta_limit - alpha_limit).abs()) / 2.0;

    AngleRange {
        min_angle: axis - range,
        max_angle: axis + range,
    }
}

/// The last solved S9 curve of one segment. The next solve of the segment
/// continues it, which is much faster, see `try_solve_curve_near`.
#[derive(Clone, Copy, Default)]
struct SegmentCurve {
    /// Last solved shape. Valid only when `is_known` is true.
    shape: Curve,
    /// True after the first successful solve of the segment.
    is_known: bool,
}

impl SegmentCurve {
    fn known_shape(&self) -> Option<&Curve> {
        if self.is_known {
            Some(&self.shape)
        } else {
            None
        }
    }

    fn keep_shape(&mut self, shape: Curve) {
        self.shape = shape;
        self.is_known = true;
    }
}

/// Signed alignment of one endpoint.
fn end_alignment(alpha: f64, beta: f64) -> f64 {
    debug_assert!(alpha.is_finite());
    debug_assert!(beta.is_finite());

    const T: f64 = 0.9;

    let axis = pole_axis(beta);
    let phase = alpha - axis;

    (T * phase.cos()).tanh() / T.tanh()
}

/// End weight of one signed alignment, minus one through one.
fn alignment_weight(alignment: f64) -> f64 {
    debug_assert!(alignment.is_finite());
    debug_assert!(alignment.abs() <= 1.0);

    alignment.abs().powf(2.8).max(1.7e-10)
}

fn weight_eta(weight: f64) -> f64 {
    debug_assert!(weight.is_finite());
    debug_assert!(weight.abs() <= 1.0);

    let ww = weight * weight;
    let t = PI * 5.0f64.sqrt() * weight / (1.0 + 4.0 * ww).sqrt();
    let s = t.sin();

    s * s + 1.5
}

fn parameters_from_angles(alpha: f64, beta: f64) -> CurveParameters {
    debug_assert!(alpha.is_finite());
    debug_assert!(beta.is_finite());

    let start_alignment = end_alignment(alpha, beta);
    let end_alignment = end_alignment(beta, alpha);
    let start_alignment_weight = alignment_weight(start_alignment);
    let end_alignment_weight = alignment_weight(end_alignment);

    // One for two flat ends, near two when either end is a corner.
    let middle = 2.0 - start_alignment_weight * end_alignment_weight;

    debug_assert!((1.0..=2.0).contains(&middle));

    let mut parameters = CurveParameters {
        alpha,
        beta,
        start_weight: start_alignment_weight / middle,
        end_weight: end_alignment_weight / middle,
        ..Default::default()
    };

    parameters.start_eta = weight_eta(parameters.start_weight);
    parameters.end_eta = weight_eta(parameters.end_weight);

    debug_assert!(parameters.start_weight > 0.0);
    debug_assert!(parameters.start_weight <= 1.0);
    debug_assert!(parameters.end_weight > 0.0);
    debug_assert!(parameters.end_weight <= 1.0);

    if start_alignment < 0.0 {
        parameters.start_weight = -parameters.start_weight;
    }

    if end_alignment < 0.0 {
        parameters.end_weight = -parameters.end_weight;
    }

    parameters
}

fn try_solve_curve(alpha: f64, beta: f64, curve: &mut Curve) -> bool {
    debug_assert!(alpha.is_finite());
    debug_assert!(beta.is_finite());

    let parameters = parameters_from_angles(alpha, beta);

    curve.try_solve_with_weights(&parameters)
}

fn try_solve_curve_near(alpha: f64, beta: f64, nearby: &Curve, curve: &mut Curve) -> bool {
    debug_assert!(alpha.is_finite());
    debug_assert!(beta.is_finite());
    debug_assert!(nearby.length > 0.0);

    let parameters = parameters_from_angles(alpha, beta);

    curve.try_solve_with_weights_near(&parameters, nearby)
}

/// Solves a curve for the given end angles and returns its two end
/// curvatures for a chord of length one.
fn try_calculate_end_curvatures(
    alpha: f64,
    beta: f64,
    nearby: Option<&Curve>,
) -> Option<(Curve, f64, f64)> {
    debug_assert!(alpha.is_finite());
    debug_assert!(beta.is_finite());

    let mut solved = Curve::default();
    let is_solved = match nearby {
        Some(nearby) => try_solve_curve_near(alpha, beta, nearby, &mut solved),
        None => try_solve_curve(alpha, beta, &mut solved),
    };

    if !is_solved {
        return None;
    }

    Some((solved, solved.curvature(0.0), solved.curvature(1.0)))
}

/// Curvature delta at the center knot of two neighbouring segments:
/// curvature at the start of the next segment minus curvature at the end of
/// the previous segment, each for its own chord length. The angles x, y, z
/// are the absolute angles of the previous, center and next knots, a0 and
/// a1 those of the two segments, and h0 and h1 the two chord lengths,
/// greater than `f64::EPSILON`. Returns NaN when a segment cannot be solved.
fn calculate_curvature_delta(
    x: f64,
    y: f64,
    z: f64,
    a0: f64,
    a1: f64,
    h0: f64,
    h1: f64,
    prev_curve: Option<&mut SegmentCurve>,
    next_curve: Option<&mut SegmentCurve>,
) -> f64 {
    debug_assert!(h0 > f64::EPSILON);
    debug_assert!(h1 > f64::EPSILON);

    let alpha0 = absolute_to_alpha(x, a0);
    let beta0 = absolute_to_beta(y, a0);
    let alpha1 = absolute_to_alpha(y, a1);
    let beta1 = absolute_to_beta(z, a1);

    let nearby_shape0 = prev_curve.as_deref().and_then(|c| c.known_shape()).copied();
    let nearby_shape1 = next_curve.as_deref().and_then(|c| c.known_shape()).copied();

    let Some((shape0, _start0, unit_curvature0)) =
        try_calculate_end_curvatures(alpha0, beta0, nearby_shape0.as_ref())
    else {
        return f64::NAN;
    };

    let Some((shape1, unit_curvature1, _end1)) =
        try_calculate_end_curvatures(alpha1, beta1, nearby_shape1.as_ref())
    else {
        return f64::NAN;
    };

    if let Some(cache) = prev_curve {
        cache.keep_shape(shape0);
    }
    if let Some(cache) = next_curve {
        cache.keep_shape(shape1);
    }

    // Curvature is inversely proportional to the chord length.
    unit_curvature1 / h1 - unit_curvature0 / h0
}

/// The middle of the rotation range of a knot, which is the start angle of
/// the solver for it.
fn clamp_knot_angle(
    prev_knot_angle: f64,
    _current_knot_angle: f64,
    next_knot_angle: f64,
    prev_segment_angle: f64,
    next_segment_angle: f64,
) -> f64 {
    let range = rotation_range_for_segment_pair(
        prev_knot_angle,
        next_knot_angle,
        prev_segment_angle,
        next_segment_angle,
    );

    (range.min_angle + range.max_angle) * 0.5
}

/*
 * Distance, in radians, from an end of rotation range at which the solver
 * reads the sign of curvature delta. At the end itself the weight is zero,
 * and rounding can make it negative, which reverses that end and can
 * change sign. The step is at most a quarter of the range.
 */
const SIGN_PROBE_STEP: f64 = 1e-4;

/// Finds the knot angle that makes the curvature delta zero with 32
/// bisection steps over the complete rotation range. Fallback of
/// [`solve_knot_angle`].
fn bisection_angle(
    prev_knot_angle: f64,
    next_knot_angle: f64,
    prev_segment_angle: f64,
    next_segment_angle: f64,
    prev_segment_length: f64,
    next_segment_length: f64,
    mut prev_curve: Option<&mut SegmentCurve>,
    mut next_curve: Option<&mut SegmentCurve>,
) -> f64 {
    let range = rotation_range_for_segment_pair(
        prev_knot_angle,
        next_knot_angle,
        prev_segment_angle,
        next_segment_angle,
    );

    let mut min = range.min_angle;
    let mut max = range.max_angle;
    let mut angle = (min + max) / 2.0;

    // Sign is read a small step inside the range, see SIGN_PROBE_STEP.
    let width = max - min;
    let probe_step = SIGN_PROBE_STEP.min(0.25 * width);
    let probe = min + probe_step;
    let v = calculate_curvature_delta(
        prev_knot_angle,
        probe,
        next_knot_angle,
        prev_segment_angle,
        next_segment_angle,
        prev_segment_length,
        next_segment_length,
        None,
        None,
    );

    let sa = if v.is_sign_negative() { -1 } else { 1 };

    for _ in 0..32 {
        let y = calculate_curvature_delta(
            prev_knot_angle,
            angle,
            next_knot_angle,
            prev_segment_angle,
            next_segment_angle,
            prev_segment_length,
            next_segment_length,
            prev_curve.as_deref_mut(),
            next_curve.as_deref_mut(),
        );

        let s = if y.is_sign_negative() { -1 } else { 1 };

        if sa == s {
            min = angle;
        } else {
            max = angle;
        }

        angle = (min + max) / 2.0;
    }

    angle
}

/*
 * Limits of solve_knot_angle. Tolerance is the bracket width at which the
 * root is found. It is at the noise floor of the knot angles - with smaller
 * width angles still move by up to 3e-13 radians from sweep to sweep because
 * of rounding in the S9 solves. The first step starts the search for a
 * bracket when the knot did not move in the previous sweep, and the smallest
 * step is its least value when it did.
 */
const KNOT_ANGLE_TOLERANCE: f64 = 1e-13;
const GREATEST_ROOT_ITERATION_COUNT: usize = 64;
const FIRST_BRACKET_STEP: f64 = 1e-3;
const SMALLEST_BRACKET_STEP: f64 = 1e-9;
const BRACKET_STEP_GROWTH: f64 = 4.0;

/// True if a finite curvature delta is on the low side of the root of a
/// knot, for the sign of the deltas near the start of the rotation range.
fn delta_is_below_root(value: f64, low_is_negative: bool) -> bool {
    value.is_sign_negative() == low_is_negative
}

/// Finds the knot angle that makes curvature delta zero, starting at the
/// current angle of the knot.
///
/// Needs the sign of delta near the start of the rotation range. The first
/// call for a knot reads it with solves from nothing and keeps it in
/// `low_sign`; later calls use the stored sign. It then searches for a
/// bracket of the root with steps that start at twice the previous update
/// of the knot and grow 4 times each step, and refines the bracket with the
/// Illinois form of the false position method, with the middle of the
/// bracket every 4th step. All deltas after the sign continue the last
/// curves of the two segments.
fn solve_knot_angle(
    prev_knot_angle: f64,
    current_knot_angle: f64,
    next_knot_angle: f64,
    prev_segment_angle: f64,
    next_segment_angle: f64,
    prev_segment_length: f64,
    next_segment_length: f64,
    previous_update: f64,
    prev_curve: &mut SegmentCurve,
    next_curve: &mut SegmentCurve,
    low_sign: &mut i8,
) -> f64 {
    debug_assert!(current_knot_angle.is_finite());
    debug_assert!(previous_update.is_finite());
    debug_assert!(prev_segment_length > f64::EPSILON);
    debug_assert!(next_segment_length > f64::EPSILON);
    debug_assert!((-1..=1).contains(low_sign));

    let range = rotation_range_for_segment_pair(
        prev_knot_angle,
        next_knot_angle,
        prev_segment_angle,
        next_segment_angle,
    );

    let min = range.min_angle;
    let max = range.max_angle;
    let width = max - min;
    let probe_step = SIGN_PROBE_STEP.min(0.25 * width);
    let low = min + probe_step;
    let high = max - probe_step;

    macro_rules! bisect {
        () => {
            bisection_angle(
                prev_knot_angle,
                next_knot_angle,
                prev_segment_angle,
                next_segment_angle,
                prev_segment_length,
                next_segment_length,
                Some(&mut *prev_curve),
                Some(&mut *next_curve),
            )
        };
    }

    if high.partial_cmp(&low) != Some(core::cmp::Ordering::Greater) {
        *low_sign = 0;

        return bisect!();
    }

    // Solves from nothing - the last curves are no good start at a pole.
    if *low_sign == 0 {
        let low_value = calculate_curvature_delta(
            prev_knot_angle,
            low,
            next_knot_angle,
            prev_segment_angle,
            next_segment_angle,
            prev_segment_length,
            next_segment_length,
            None,
            None,
        );

        if !low_value.is_finite() {
            return bisect!();
        }

        *low_sign = if low_value.is_sign_negative() { -1 } else { 1 };
    }

    let low_is_negative = *low_sign < 0;
    let guess = current_knot_angle.clamp(low, high);
    let guess_value = calculate_curvature_delta(
        prev_knot_angle,
        guess,
        next_knot_angle,
        prev_segment_angle,
        next_segment_angle,
        prev_segment_length,
        next_segment_length,
        Some(&mut *prev_curve),
        Some(&mut *next_curve),
    );

    if !guess_value.is_finite() {
        *low_sign = 0;

        return bisect!();
    }

    // Search for a bracket - lower is below the root and upper above it.
    let mut first_step = FIRST_BRACKET_STEP;

    if previous_update != 0.0 {
        let double_update = 2.0 * previous_update.abs();

        first_step = double_update.max(SMALLEST_BRACKET_STEP);
    }

    let mut step = first_step.min(0.25 * width);
    let mut lower = guess;
    let mut lower_value = guess_value;
    let mut upper = guess;
    let mut upper_value = guess_value;
    let guess_is_below = delta_is_below_root(guess_value, low_is_negative);
    let mut has_bracket = false;

    for _ in 0..GREATEST_ROOT_ITERATION_COUNT {
        let candidate = if guess_is_below {
            (lower + step).min(high)
        } else {
            (upper - step).max(low)
        };

        let candidate_value = calculate_curvature_delta(
            prev_knot_angle,
            candidate,
            next_knot_angle,
            prev_segment_angle,
            next_segment_angle,
            prev_segment_length,
            next_segment_length,
            Some(&mut *prev_curve),
            Some(&mut *next_curve),
        );

        if !candidate_value.is_finite() {
            break;
        }

        let is_below = delta_is_below_root(candidate_value, low_is_negative);

        if is_below {
            lower = candidate;
            lower_value = candidate_value;
        } else {
            upper = candidate;
            upper_value = candidate_value;
        }

        if is_below != guess_is_below {
            has_bracket = true;
            break;
        }

        if candidate <= low || candidate >= high {
            break;
        }

        step *= BRACKET_STEP_GROWTH;
    }

    if !has_bracket {
        *low_sign = 0;

        return bisect!();
    }

    // Illinois steps. Value at an end that holds for two steps is halved.
    let mut last_side = 0i8;

    for index in 0..GREATEST_ROOT_ITERATION_COUNT {
        let width = upper - lower;

        if width <= KNOT_ANGLE_TOLERANCE {
            break;
        }

        let middle = lower + 0.5 * width;
        let mut candidate = middle;
        let takes_middle = (index % 4) == 3;
        let value_span = upper_value - lower_value;

        if !takes_middle && value_span != 0.0 {
            let share = -lower_value / value_span;
            let linear = lower + share * width;

            if linear > lower && linear < upper {
                candidate = linear;
            }
        }

        let candidate_value = calculate_curvature_delta(
            prev_knot_angle,
            candidate,
            next_knot_angle,
            prev_segment_angle,
            next_segment_angle,
            prev_segment_length,
            next_segment_length,
            Some(&mut *prev_curve),
            Some(&mut *next_curve),
        );

        if !candidate_value.is_finite() {
            *low_sign = 0;

            return bisect!();
        }

        if candidate_value == 0.0 {
            return candidate;
        }

        let is_below = delta_is_below_root(candidate_value, low_is_negative);

        if is_below {
            lower = candidate;
            lower_value = candidate_value;

            if last_side < 0 {
                upper_value *= 0.5;
            }

            last_side = -1;
        } else {
            upper = candidate;
            upper_value = candidate_value;

            if last_side > 0 {
                lower_value *= 0.5;
            }

            last_side = 1;
        }
    }

    lower + 0.5 * (upper - lower)
}

fn acyclic_start_angle(first_segment_angle: f64, second_knot_angle: f64) -> f64 {
    let beta = absolute_to_beta(second_knot_angle, first_segment_angle);
    let alpha = 0.5 * (2.0 * beta).sin();

    alpha_to_absolute(alpha, first_segment_angle)
}

fn acyclic_end_angle(final_segment_angle: f64, first_knot_angle: f64) -> f64 {
    let alpha = absolute_to_alpha(first_knot_angle, final_segment_angle);
    let beta = 0.5 * (2.0 * alpha).sin();

    beta_to_absolute(beta, final_segment_angle)
}

const MAXIMUM_CENTERING_ITERATION_COUNT: usize = 3;
const MAXIMUM_ITP_ITERATION_COUNT: usize = 20;

/*
 * Sweeps stop when no knot angle moves more than this many radians. Near the
 * solution each sweep makes the largest update only three to four times
 * smaller.
 */
const MAXIMUM_ITP_ERROR: f64 = 1e-11;

/*
 * Fraction of a knot angle update that the solver keeps when the update
 * goes in the opposite direction to the previous update of the same knot.
 */
const OSCILLATION_DAMPING: f64 = 0.7;

/*
 * Distance between the S9 curve of a segment and its cubic curves, as a
 * fraction of the chord length. The conversion checks three points per
 * cubic curve, thus the distance can be a little larger.
 */
const MAXIMUM_CUBIC_ERROR: f64 = 1e-5;

/// The next angle of a knot from the angle that `solve_knot_angle` found.
/// When the update goes in the opposite direction to the previous update of
/// the same knot, only `OSCILLATION_DAMPING` of it is stored, so that a knot
/// does not move back and forth between two angles. An update of half a
/// turn or more is kept complete - a knot angle and the same angle plus PI
/// give the same curves, because `parameters_from_angles` changes the sign of
/// the weight and the S9 curve then turns the heading back by PI.
fn calculate_damped_knot_angle(
    current_angle: f64,
    solved_angle: f64,
    previous_update: &mut f64,
) -> f64 {
    let update = solved_angle - current_angle;
    let turns_back = update * *previous_update < 0.0;
    let is_small = update.abs() < 0.5 * PI;
    let mut applied_update = update;

    if turns_back && is_small {
        applied_update = update * OSCILLATION_DAMPING;
    }

    *previous_update = applied_update;

    current_angle + applied_update
}

fn try_create_curve(
    alpha: f64,
    beta: f64,
    maximum_error: f64,
    curves: &mut CurveSink,
) -> Option<Curve> {
    debug_assert!(alpha.is_finite());
    debug_assert!(beta.is_finite());
    debug_assert!(maximum_error > 0.0);

    let mut solved = Curve::default();

    if !try_solve_curve(alpha, beta, &mut solved) {
        curves.erase();
        curves.restart(Vec2::ZERO);

        return None;
    }

    if !solved.try_approximate_with_cubics(maximum_error, curves) {
        return None;
    }

    Some(solved)
}

fn try_create_curve_near(
    alpha: f64,
    beta: f64,
    maximum_error: f64,
    nearby: &Curve,
    curves: &mut CurveSink,
) -> Option<Curve> {
    debug_assert!(alpha.is_finite());
    debug_assert!(beta.is_finite());
    debug_assert!(maximum_error > 0.0);
    debug_assert!(nearby.length > 0.0);

    let mut solved = Curve::default();

    if !try_solve_curve_near(alpha, beta, nearby, &mut solved) {
        curves.erase();
        curves.restart(Vec2::ZERO);

        return None;
    }

    if !solved.try_approximate_with_cubics(maximum_error, curves) {
        return None;
    }

    Some(solved)
}

fn append_cubics(
    alpha: f64,
    beta: f64,
    start_point: Vec2,
    end_point: Vec2,
    segment_angle: f64,
    segment_length: f64,
    cache: &SegmentCurve,
    pieces: &mut CurveSink,
    curves: &mut CurveSink,
) -> bool {
    debug_assert!(segment_length > f64::EPSILON);

    let solved = match cache.known_shape() {
        Some(nearby) => {
            match try_create_curve_near(alpha, beta, MAXIMUM_CUBIC_ERROR, nearby, pieces) {
                Some(s) => s,
                None => return false,
            }
        }
        None => match try_create_curve(alpha, beta, MAXIMUM_CUBIC_ERROR, pieces) {
            Some(s) => s,
            None => return false,
        },
    };
    let _ = solved;

    let curve_count = pieces.curve_count();
    debug_assert!(curve_count > 0);

    let point_count = pieces.point_count();
    let last_index = point_count - 1;

    for index in 1..last_index {
        let point = pieces.point_at_index(index);
        let mirrored = Vec2::new(point.x * segment_length, -point.y * segment_length);
        let rotated = rotate_point_around_origin(mirrored, segment_angle);

        pieces.set_point_at_index(index, start_point + rotated);
    }

    // The spline must go through its knots exactly.
    pieces.set_point_at_index(last_index, end_point);

    for index in 0..curve_count {
        let cubic = pieces.curve_at_index(index);

        curves.curve_to(cubic.p1, cubic.p2, cubic.p3);
    }

    true
}

/// All knots and segments of one spline, for `solve_knot_system`. Knot
/// angles are caller-owned and passed to each method as `angles`.
struct KnotSystem {
    /// Number of knots.
    count: usize,
    /// Number of segments. One less than the knot count for an open spline,
    /// the knot count for a closed spline.
    segment_count: usize,
    /// True for a closed spline. Then the last segment ends at knot zero.
    is_cyclic: bool,
    /// True when an end control point gives the angle of the first knot of
    /// an open spline. Then `start_angle` holds it.
    has_start_angle: bool,
    /// True when an end control point gives the angle of the last knot of
    /// an open spline. Then `end_angle` holds it.
    has_end_angle: bool,
    /// Absolute angle of the first knot in radians. Valid only when
    /// `has_start_angle` is true.
    start_angle: f64,
    /// Absolute angle of the last knot in radians. Valid only when
    /// `has_end_angle` is true.
    end_angle: f64,
    /// Absolute angle of each segment in radians.
    segment_angles: Vec<f64>,
    /// Chord length of each segment, greater than `f64::EPSILON`.
    segment_lengths: Vec<f64>,
    /// Last solved curve of each segment. The solver updates them.
    segment_curves: Vec<SegmentCurve>,
    /// True for each knot that is pinned to the middle of its rotation
    /// range, see `classify_knots`.
    pinned: Vec<bool>,
}

/*
 * Limits of solve_knot_system. Sweeps continue while the greatest update is
 * at least the start error of the coupled Newton steps. Step is accepted when
 * the greatest curvature delta goes down by at least the decrease fraction,
 * and no knot moves more than the range fraction of its distance to an end of
 * its rotation range. When that cap scales a step below the stall factor for
 * the stall count of steps in a row, root is very near a pole and the
 * iteration gives up.
 */
const KNOT_SWEEP_COUNT: usize = 12;
const COUPLED_START_ERROR: f64 = 3e-4;
const COUPLED_GREATEST_ITERATION_COUNT: usize = 40;
const COUPLED_GREATEST_HALVING_COUNT: usize = 5;
const COUPLED_DIFFERENCE_STEP: f64 = 1e-6;
const COUPLED_DECREASE: f64 = 1e-4;
const COUPLED_RANGE_FRACTION: f64 = 0.25;
const COUPLED_STALL_FACTOR: f64 = 0.2;
const COUPLED_GREATEST_STALL_COUNT: usize = 3;

/*
 * Width of the rotation range, in radians, under which a knot is pinned to
 * the middle of its range, see classify_knots. Both ends of such a knot
 * are within 0.3 degrees of their curvature poles.
 */
const PINNED_RANGE_WIDTH: f64 = 1e-2;

/*
 * Width of the rotation range, in radians, at which a pinned knot becomes
 * free again. It is wider than PINNED_RANGE_WIDTH so that a knot whose
 * range moves about the pinning width does not change its mark at every
 * iteration.
 */
const UNPIN_RANGE_WIDTH: f64 = 2e-2;

/*
 * Passes of centre_pinned_knots. Each pass settles a chain of pinned
 * knots by about a factor of five.
 */
const CENTRING_PASS_COUNT: usize = 3;

impl KnotSystem {
    fn unknown_count(&self) -> usize {
        debug_assert!(self.count >= 2);

        if self.is_cyclic {
            self.count
        } else {
            self.count - 2
        }
    }

    /// The knot of an unknown. The index must be less than `unknown_count`.
    fn knot_of_unknown(&self, unknown: usize) -> usize {
        if self.is_cyclic { unknown } else { unknown + 1 }
    }

    /// The segment that ends at a knot. For an open spline the knot must
    /// not be zero.
    fn segment_before_knot(&self, knot: usize) -> usize {
        if knot == 0 {
            debug_assert!(self.is_cyclic);

            return self.count - 1;
        }

        knot - 1
    }

    /// The knot at which a segment ends.
    fn end_knot_of_segment(&self, segment: usize) -> usize {
        debug_assert!(segment < self.segment_count);

        let next = segment + 1;

        if self.is_cyclic && next == self.count {
            return 0;
        }

        next
    }

    /// The angle of the first knot of an open spline: the angle of its end
    /// control point, or the end rule from its neighbour.
    fn start_knot_angle(&self, angles: &[f64]) -> f64 {
        debug_assert!(!self.is_cyclic);

        if self.has_start_angle {
            return self.start_angle;
        }

        acyclic_start_angle(self.segment_angles[0], angles[1])
    }

    /// The angle of the last knot of an open spline: the angle of its end
    /// control point, or the end rule from its neighbour.
    fn end_knot_angle(&self, angles: &[f64]) -> f64 {
        debug_assert!(!self.is_cyclic);

        if self.has_end_angle {
            return self.end_angle;
        }

        let last = self.count - 1;

        acyclic_end_angle(self.segment_angles[last - 1], angles[last - 1])
    }

    /// Sets the angles of the two end knots of an open spline from their
    /// end control points or the end rules. Does nothing for a closed
    /// spline.
    fn apply_end_rules(&self, angles: &mut [f64]) {
        if self.is_cyclic {
            return;
        }

        let last = self.count - 1;

        angles[0] = self.start_knot_angle(angles);
        angles[last] = self.end_knot_angle(angles);
    }

    /// Control points of the two ends of an open spline.
    fn apply_end_controls(&mut self, controls: &EndControls, knots: &[Vec2]) {
        debug_assert!(!self.is_cyclic);
        debug_assert!(self.count >= 2);

        let last = self.count - 1;
        let last_segment = self.segment_count - 1;

        if let Some(start_control) = controls.start {
            let handle = start_control - knots[0];
            let distance = handle.length();

            if distance.is_finite() && distance > f64::EPSILON {
                let segment_angle = self.segment_angles[0];
                let handle_angle = vector_angle(handle);
                let alpha = normalize_angle(handle_angle - segment_angle);

                self.has_start_angle = true;
                self.start_angle = alpha_to_absolute(alpha, segment_angle);
            }
        }

        if let Some(end_control) = controls.end {
            // Spline arrives at the last knot from its control point.
            let handle = knots[last] - end_control;
            let distance = handle.length();

            if distance.is_finite() && distance > f64::EPSILON {
                let segment_angle = self.segment_angles[last_segment];
                let handle_angle = vector_angle(handle);
                let beta = normalize_angle(segment_angle - handle_angle);

                self.has_end_angle = true;
                self.end_angle = beta_to_absolute(beta, segment_angle);
            }
        }
    }

    /// Solves one segment for a set of knot angles and returns its end
    /// curvatures for its chord length. `nearby` is the optional last shape
    /// to continue from.
    fn segment_curvatures(
        &self,
        angles: &[f64],
        segment: usize,
        nearby: Option<&Curve>,
    ) -> Option<(Curve, f64, f64)> {
        debug_assert!(segment < self.segment_count);

        let start_knot = segment;
        let end_knot = self.end_knot_of_segment(segment);
        let segment_angle = self.segment_angles[segment];
        let length = self.segment_lengths[segment];

        debug_assert!(length > f64::EPSILON);

        let alpha = absolute_to_alpha(angles[start_knot], segment_angle);
        let beta = absolute_to_beta(angles[end_knot], segment_angle);

        let (shape, unit_start, unit_end) = try_calculate_end_curvatures(alpha, beta, nearby)?;

        // Curvature is inversely proportional to the chord length.
        Some((shape, unit_start / length, unit_end / length))
    }

    /// Solves one segment for a set of knot angles and returns its end
    /// curvatures for its chord length, keeping the shape in the segment's
    /// cache when `keep` is set.
    fn solve_segment(&mut self, angles: &[f64], segment: usize, keep: bool) -> Option<(f64, f64)> {
        let nearby = self.segment_curves[segment].known_shape().copied();
        let (shape, start_curvature, end_curvature) =
            self.segment_curvatures(angles, segment, nearby.as_ref())?;

        if keep {
            self.segment_curves[segment].keep_shape(shape);
        }

        Some((start_curvature, end_curvature))
    }

    /// Solves every segment that has no stored curve yet, from nothing, and
    /// keeps the shapes. A failed solve leaves the segment unknown.
    fn solve_unknown_segments(&mut self, angles: &[f64]) {
        for segment in 0..self.segment_count {
            if self.segment_curves[segment].is_known {
                continue;
            }

            self.solve_segment(angles, segment, true);
        }
    }

    /// Solves all segments for a set of knot angles and calculates the
    /// curvature delta of every unknown knot.
    fn evaluate_knot_system(
        &mut self,
        angles: &[f64],
        keep: bool,
        start_curvatures: &mut [f64],
        end_curvatures: &mut [f64],
        deltas: &mut [f64],
    ) -> bool {
        for segment in 0..self.segment_count {
            let Some((start, end)) = self.solve_segment(angles, segment, keep) else {
                return false;
            };

            start_curvatures[segment] = start;
            end_curvatures[segment] = end;
        }

        let unknown_count = self.unknown_count();

        for (unknown, delta) in deltas.iter_mut().enumerate().take(unknown_count) {
            let knot = self.knot_of_unknown(unknown);
            let before = self.segment_before_knot(knot);

            *delta = start_curvatures[knot] - end_curvatures[before];
        }

        true
    }

    /// Rotation range of one unknown knot, a probe step inside its ends,
    /// see `SIGN_PROBE_STEP`. Returns None when the range is empty.
    fn knot_range(&self, angles: &[f64], knot: usize) -> Option<(f64, f64)> {
        let before = self.segment_before_knot(knot);
        let after = knot;
        let next_knot = self.end_knot_of_segment(after);
        let range = rotation_range_for_segment_pair(
            angles[before],
            angles[next_knot],
            self.segment_angles[before],
            self.segment_angles[after],
        );
        let width = range.max_angle - range.min_angle;
        let probe_step = SIGN_PROBE_STEP.min(0.25 * width);

        let low = range.min_angle + probe_step;
        let high = range.max_angle - probe_step;

        if high > low { Some((low, high)) } else { None }
    }

    /// The width of the rotation range of a knot in radians, see
    /// [`rotation_range_for_segment_pair`].
    fn knot_range_width(&self, angles: &[f64], knot: usize) -> f64 {
        debug_assert!(knot < self.count);

        let before = self.segment_before_knot(knot);
        let next_knot = self.end_knot_of_segment(knot);
        let range = rotation_range_for_segment_pair(
            angles[before],
            angles[next_knot],
            self.segment_angles[before],
            self.segment_angles[knot],
        );

        range.max_angle - range.min_angle
    }

    /// Marks every unknown knot whose rotation range is narrower than
    /// `PINNED_RANGE_WIDTH` as pinned, and every other unknown knot as free.
    /// Both ends of a pinned knot are so near their curvature poles that
    /// the end weights sit at their floor, where the curvature delta no
    /// longer changes with the knot angle and can have no root. Such a knot
    /// stays in the middle of its range and follows its neighbours. A
    /// pinned knot is freed only when its range is wider than
    /// `UNPIN_RANGE_WIDTH`.
    ///
    /// Returns true when the mark of a knot changed.
    fn classify_knots(&mut self, angles: &[f64]) -> bool {
        let unknown_count = self.unknown_count();
        let mut changed = false;

        for unknown in 0..unknown_count {
            let knot = self.knot_of_unknown(unknown);
            let width = self.knot_range_width(angles, knot);
            let mut is_pinned = width < PINNED_RANGE_WIDTH;

            // A pinned knot stays pinned until its range widens clearly.
            if self.pinned[knot] && width < UNPIN_RANGE_WIDTH {
                is_pinned = true;
            }

            if self.pinned[knot] != is_pinned {
                changed = true;
                self.pinned[knot] = is_pinned;
            }
        }

        changed
    }

    /// Moves every pinned knot to the middle of its rotation range, in knot
    /// order, with the end rules applied before each pass and after the
    /// last one. The middle of a pinned knot depends on the angles of its
    /// neighbours, which can be pinned too, thus `CENTRING_PASS_COUNT` passes
    /// settle chains of pinned knots.
    fn centre_pinned_knots(&self, angles: &mut [f64]) {
        let unknown_count = self.unknown_count();

        for _ in 0..CENTRING_PASS_COUNT {
            self.apply_end_rules(angles);

            for unknown in 0..unknown_count {
                let knot = self.knot_of_unknown(unknown);

                if !self.pinned[knot] {
                    continue;
                }

                let before = self.segment_before_knot(knot);
                let next_knot = self.end_knot_of_segment(knot);

                angles[knot] = clamp_knot_angle(
                    angles[before],
                    angles[knot],
                    angles[next_knot],
                    self.segment_angles[before],
                    self.segment_angles[knot],
                );
            }
        }

        self.apply_end_rules(angles);
    }

    /// Clamps every free knot into its rotation range and applies the end
    /// rules. A knot leaves its range when the ranges move with its
    /// neighbours.
    fn clamp_free_knots(&self, angles: &mut [f64]) {
        let unknown_count = self.unknown_count();

        for unknown in 0..unknown_count {
            let knot = self.knot_of_unknown(unknown);

            if self.pinned[knot] {
                continue;
            }

            if let Some((low, high)) = self.knot_range(angles, knot) {
                angles[knot] = angles[knot].clamp(low, high);
            }
        }

        self.apply_end_rules(angles);
    }

    /// The greatest magnitude of the curvature deltas of the free knots.
    /// Pinned knots have no root to reach and are left out.
    fn free_delta_norm(&self, unknown_count: usize, deltas: &[f64]) -> f64 {
        let mut greatest = 0.0f64;

        for (unknown, &delta) in deltas.iter().enumerate().take(unknown_count) {
            let knot = self.knot_of_unknown(unknown);

            if self.pinned[knot] {
                continue;
            }

            greatest = greatest.max(delta.abs());
        }

        greatest
    }

    /// Writes the row of a pinned knot into the Newton system: the
    /// linearized constraint that the knot angle equals the middle of its
    /// rotation range. The middle is differentiated by finite differences
    /// with respect to the unknowns before and after the knot and the knot
    /// itself, with the end rules applied, because the end knots of an open
    /// spline follow their neighbours.
    fn write_pinned_row(
        &self,
        unknown_count: usize,
        unknown: usize,
        angles: &[f64],
        trial_angles: &mut [f64],
        subdiagonal: &mut [f64],
        diagonal: &mut [f64],
        superdiagonal: &mut [f64],
        right_side: &mut [f64],
    ) {
        debug_assert!(unknown < unknown_count);

        let count = self.count;
        let knot = self.knot_of_unknown(unknown);
        let before = self.segment_before_knot(knot);
        let next_knot = self.end_knot_of_segment(knot);
        let middle = clamp_knot_angle(
            angles[before],
            angles[knot],
            angles[next_knot],
            self.segment_angles[before],
            self.segment_angles[knot],
        );
        let has_previous = unknown > 0 || self.is_cyclic;
        let has_next = unknown + 1 < unknown_count || self.is_cyclic;
        let previous = (unknown + unknown_count - 1) % unknown_count;
        let next = (unknown + 1) % unknown_count;
        let columns = [previous, unknown, next];
        let present = [has_previous, true, has_next];
        let mut slopes = [0.0; 3];

        for side in 0..3 {
            if !present[side] {
                continue;
            }

            let column_knot = self.knot_of_unknown(columns[side]);

            trial_angles[..count].copy_from_slice(&angles[..count]);
            trial_angles[column_knot] += COUPLED_DIFFERENCE_STEP;

            self.apply_end_rules(trial_angles);

            let moved = clamp_knot_angle(
                trial_angles[before],
                trial_angles[knot],
                trial_angles[next_knot],
                self.segment_angles[before],
                self.segment_angles[knot],
            );

            slopes[side] = (moved - middle) / COUPLED_DIFFERENCE_STEP;
        }

        diagonal[unknown] = 1.0 - slopes[1];
        right_side[unknown] = middle - angles[knot];

        if has_previous {
            subdiagonal[unknown] = -slopes[0];
        }

        if has_next {
            superdiagonal[unknown] = -slopes[2];
        }
    }

    /// Solves the two segments at a knot for a set of knot angles, without
    /// keeping the shapes. Returns (start, end) curvatures of the segment
    /// before the knot and of the segment after it, or None when a segment
    /// could not be solved.
    fn solve_segments_at_knot(&self, angles: &[f64], knot: usize) -> Option<(f64, f64, f64, f64)> {
        let before = self.segment_before_knot(knot);
        let after = knot;
        let before_nearby = self.segment_curves[before].known_shape().copied();
        let after_nearby = self.segment_curves[after].known_shape().copied();

        let (_, before_start, before_end) =
            self.segment_curvatures(angles, before, before_nearby.as_ref())?;
        let (_, after_start, after_end) =
            self.segment_curvatures(angles, after, after_nearby.as_ref())?;

        Some((before_start, before_end, after_start, after_end))
    }

    /// Makes one sweep over the knots in which each free knot takes one
    /// Newton step on its curvature delta, with the slope from finite
    /// difference. Pinned knots are moved to the middle of their ranges
    /// first. The step is limited to the range fraction of the rotation
    /// range of the knot and the angle is clamped into that range.
    ///
    /// Returns the greatest update of a knot angle in radians, or a
    /// negative value when a segment could not be solved or a slope was
    /// zero.
    fn sweep_knot_newton_steps(&mut self, angles: &mut [f64], trial: &mut [f64]) -> f64 {
        let count = self.count;
        let unknown_count = self.unknown_count();
        let mut greatest_update = 0.0f64;

        self.classify_knots(angles);
        self.centre_pinned_knots(angles);

        for unknown in 0..unknown_count {
            let knot = self.knot_of_unknown(unknown);

            // A pinned knot follows its neighbours.
            if self.pinned[knot] {
                continue;
            }

            let before = self.segment_before_knot(knot);
            let after = knot;
            let Some((low, high)) = self.knot_range(angles, knot) else {
                return -1.0;
            };

            let entering = angles[knot];
            let current = entering.clamp(low, high);

            angles[knot] = current;

            self.apply_end_rules(angles);

            let Some((_before_start, before_end)) = self.solve_segment(angles, before, true) else {
                return -1.0;
            };

            let Some((after_start, _after_end)) = self.solve_segment(angles, after, true) else {
                return -1.0;
            };

            let delta = after_start - before_end;

            // Finite difference goes towards the inside of the range.
            let mut difference = COUPLED_DIFFERENCE_STEP;

            if current + difference > high {
                difference = -difference;
            }

            trial[..count].copy_from_slice(&angles[..count]);
            trial[knot] = current + difference;

            self.apply_end_rules(trial);

            let Some((_tb_start, trial_before_end, trial_after_start, _ta_end)) =
                self.solve_segments_at_knot(trial, knot)
            else {
                return -1.0;
            };

            let trial_delta = trial_after_start - trial_before_end;
            let slope = (trial_delta - delta) / difference;

            if slope == 0.0 || !slope.is_finite() {
                return -1.0;
            }

            let cap = COUPLED_RANGE_FRACTION * (high - low);
            let update = (-delta / slope).clamp(-cap, cap);
            let next = (current + update).clamp(low, high);
            let wanted = update.abs();
            let moved = (next - current).abs();

            // The update includes the clamp into the range.
            let mut magnitude = (next - entering).abs();

            // A knot held at an end of its range by an outward step counts
            // the step it wanted as its update, so it does not look
            // converged.
            if moved == 0.0 {
                magnitude = magnitude.max(wanted);
            }

            greatest_update = greatest_update.max(magnitude);
            angles[knot] = next;

            self.apply_end_rules(angles);
        }

        greatest_update
    }

    /// Makes Newton steps on all knot angles at once until the angles do
    /// not move more than `MAXIMUM_ITP_ERROR`. Curvature delta of a knot
    /// depends only on the angles of the knot and its two neighbours, thus
    /// the Jacobian is tridiagonal, cyclic for a closed spline. Its columns
    /// come from finite differences. Each step is scaled so that no knot
    /// moves more than the range fraction of its distance to an end of its
    /// rotation range, then halved until the greatest curvature delta goes
    /// down.
    ///
    /// Iteration gives up when a segment cannot be solved, when the step
    /// cannot be found, when no halving makes deltas go down, or when the
    /// range cap scales the steps down for several iterations in a row. The
    /// knot angles then keep the last accepted iterate and the segment
    /// curves match them. Convergence is judged on the Newton step before
    /// the cap and the clamp, thus a knot that cannot move does not look
    /// converged. All segment curves must be known.
    ///
    /// Knots pinned by `classify_knots` are not unknowns of the curvature
    /// equations. They stay in the middle of their ranges through the rows
    /// of `write_pinned_row`, and the norm, the cap and the convergence test
    /// take only the free knots.
    ///
    /// Returns true when iteration converged.
    fn solve_knot_system_coupled(&mut self, angles: &mut [f64]) -> bool {
        let count = self.count;
        let segment_count = self.segment_count;
        let unknown_count = self.unknown_count();

        if unknown_count == 0 {
            return true;
        }

        let mut start_curvatures = vec![0.0; segment_count];
        let mut end_curvatures = vec![0.0; segment_count];
        let mut trial_start_curvatures = vec![0.0; segment_count];
        let mut trial_end_curvatures = vec![0.0; segment_count];
        let mut deltas = vec![0.0; unknown_count];
        let mut trial_deltas = vec![0.0; unknown_count];
        let mut subdiagonal = vec![0.0; unknown_count];
        let mut diagonal = vec![0.0; unknown_count];
        let mut superdiagonal = vec![0.0; unknown_count];
        let mut right_side = vec![0.0; unknown_count];
        let mut step = vec![0.0; unknown_count];
        let mut lows = vec![0.0; unknown_count];
        let mut highs = vec![0.0; unknown_count];
        let mut trial_angles = vec![0.0; count];
        let mut is_complete = false;
        let mut stall_count = 0usize;

        self.classify_knots(angles);
        self.clamp_free_knots(angles);
        self.centre_pinned_knots(angles);

        let mut is_evaluated = self.evaluate_knot_system(
            angles,
            true,
            &mut start_curvatures,
            &mut end_curvatures,
            &mut deltas,
        );
        let mut iteration = 0usize;

        while is_evaluated && iteration < COUPLED_GREATEST_ITERATION_COUNT {
            iteration += 1;

            // The ranges move with the knots, thus the marks are refreshed.
            if iteration > 1 {
                let changed = self.classify_knots(angles);

                if changed {
                    self.clamp_free_knots(angles);
                    self.centre_pinned_knots(angles);

                    is_evaluated = self.evaluate_knot_system(
                        angles,
                        true,
                        &mut start_curvatures,
                        &mut end_curvatures,
                        &mut deltas,
                    );

                    if !is_evaluated {
                        break;
                    }
                }
            }

            let delta_norm = self.free_delta_norm(unknown_count, &deltas);

            subdiagonal.fill(0.0);
            diagonal.fill(0.0);
            superdiagonal.fill(0.0);

            // Finite difference columns, one unknown at a time.
            let mut columns_are_valid = true;

            for unknown in 0..unknown_count {
                let knot = self.knot_of_unknown(unknown);
                let before = self.segment_before_knot(knot);
                let after = knot;
                let Some((low, high)) = self.knot_range(angles, knot) else {
                    columns_are_valid = false;
                    break;
                };

                lows[unknown] = low;
                highs[unknown] = high;

                trial_angles[..count].copy_from_slice(&angles[..count]);

                let mut difference = COUPLED_DIFFERENCE_STEP;

                if angles[knot] + difference > highs[unknown] {
                    difference = -difference;
                }

                trial_angles[knot] = angles[knot] + difference;

                self.apply_end_rules(&mut trial_angles);

                let Some((before_start, before_end, after_start, after_end)) =
                    self.solve_segments_at_knot(&trial_angles, knot)
                else {
                    columns_are_valid = false;
                    break;
                };

                let scale = 1.0 / difference;
                let before_start_slope = (before_start - start_curvatures[before]) * scale;
                let before_end_slope = (before_end - end_curvatures[before]) * scale;
                let after_start_slope = (after_start - start_curvatures[after]) * scale;
                let after_end_slope = (after_end - end_curvatures[after]) * scale;

                // Delta of this knot: start of the segment after it minus
                // end of the segment before it.
                diagonal[unknown] = after_start_slope - before_end_slope;

                // Delta of the previous knot: the start of the segment
                // before this knot changes.
                if unknown > 0 {
                    superdiagonal[unknown - 1] = before_start_slope;
                } else if self.is_cyclic {
                    superdiagonal[unknown_count - 1] = before_start_slope;
                }

                // Delta of the next knot: the end of the segment after
                // this knot changes.
                if unknown + 1 < unknown_count {
                    subdiagonal[unknown + 1] = -after_end_slope;
                } else if self.is_cyclic {
                    subdiagonal[0] = -after_end_slope;
                }
            }

            if !columns_are_valid {
                break;
            }

            right_side.copy_from_slice(&deltas);
            for v in right_side.iter_mut() {
                *v = -*v;
            }

            // A pinned knot has no delta to zero. Its row keeps it in the
            // middle of its range as the neighbours move.
            for unknown in 0..unknown_count {
                let knot = self.knot_of_unknown(unknown);

                if self.pinned[knot] {
                    self.write_pinned_row(
                        unknown_count,
                        unknown,
                        angles,
                        &mut trial_angles,
                        &mut subdiagonal,
                        &mut diagonal,
                        &mut superdiagonal,
                        &mut right_side,
                    );
                }
            }

            if unknown_count == 1 {
                if diagonal[0] == 0.0 {
                    break;
                }

                step[0] = right_side[0] / diagonal[0];
            } else if self.is_cyclic {
                solve_tridiagonal_cyclic(
                    &subdiagonal,
                    &diagonal,
                    &superdiagonal,
                    &right_side,
                    &mut step,
                );
            } else {
                solve_tridiagonal(
                    &subdiagonal,
                    &diagonal,
                    &superdiagonal,
                    &right_side,
                    &mut step,
                );
            }

            // Cap the step of the free knots. The whole step is scaled,
            // thus its direction is stored.
            let mut scale_factor = 1.0f64;
            let mut greatest_step = 0.0f64;
            let mut step_is_finite = true;

            for unknown in 0..unknown_count {
                let knot = self.knot_of_unknown(unknown);
                let value = step[unknown];

                if !value.is_finite() {
                    step_is_finite = false;
                    break;
                }

                // A pinned knot follows, thus its step is not capped.
                if self.pinned[knot] {
                    continue;
                }

                let step_magnitude = value.abs();

                greatest_step = greatest_step.max(step_magnitude);

                let room = if value < 0.0 {
                    angles[knot] - lows[unknown]
                } else {
                    highs[unknown] - angles[knot]
                };

                let positive_room = room.max(0.0);
                let allowed = COUPLED_RANGE_FRACTION * positive_room + MAXIMUM_ITP_ERROR;
                let magnitude = value.abs();

                if magnitude > allowed {
                    scale_factor = scale_factor.min(allowed / magnitude);
                }
            }

            if !step_is_finite {
                break;
            }

            if scale_factor < COUPLED_STALL_FACTOR {
                stall_count += 1;
            } else {
                stall_count = 0;
            }

            if stall_count >= COUPLED_GREATEST_STALL_COUNT {
                break;
            }

            // Line search on the greatest delta.
            let mut factor = scale_factor;
            let mut is_accepted = false;
            let mut greatest_update;

            for _halving in 0..=COUPLED_GREATEST_HALVING_COUNT {
                trial_angles[..count].copy_from_slice(&angles[..count]);

                for unknown in 0..unknown_count {
                    let knot = self.knot_of_unknown(unknown);
                    let moved = angles[knot] + factor * step[unknown];

                    trial_angles[knot] = if self.pinned[knot] {
                        moved
                    } else {
                        moved.clamp(lows[unknown], highs[unknown])
                    };
                }

                // Pinned knots take their exact middles, not the linear
                // ones.
                self.centre_pinned_knots(&mut trial_angles);

                greatest_update = 0.0f64;

                for index in 0..count {
                    greatest_update =
                        greatest_update.max((trial_angles[index] - angles[index]).abs());
                }

                let trial_evaluated = self.evaluate_knot_system(
                    &trial_angles,
                    true,
                    &mut trial_start_curvatures,
                    &mut trial_end_curvatures,
                    &mut trial_deltas,
                );

                if trial_evaluated {
                    let trial_norm = self.free_delta_norm(unknown_count, &trial_deltas);
                    let decreases = trial_norm <= delta_norm * (1.0 - COUPLED_DECREASE * factor);

                    // The Newton step itself must be tiny, not the
                    // movement after the cap and the clamp, or a held knot
                    // looks converged.
                    let is_tiny = greatest_step < MAXIMUM_ITP_ERROR;

                    if decreases || is_tiny {
                        is_accepted = true;
                        break;
                    }
                }

                factor *= 0.5;
            }

            if !is_accepted {
                break;
            }

            angles[..count].copy_from_slice(&trial_angles[..count]);
            start_curvatures.copy_from_slice(&trial_start_curvatures);
            end_curvatures.copy_from_slice(&trial_end_curvatures);
            deltas.copy_from_slice(&trial_deltas);

            if greatest_step < MAXIMUM_ITP_ERROR {
                is_complete = true;
                break;
            }
        }

        // The segment curves can hold a rejected trial. Match them to the
        // accepted angles.
        if is_evaluated {
            self.evaluate_knot_system(
                angles,
                true,
                &mut start_curvatures,
                &mut end_curvatures,
                &mut deltas,
            );
        }

        is_complete
    }

    /// Solves the knot angles of a spline so that the curvature is the same
    /// on both sides of every knot. Solves every unknown segment, makes
    /// sweeps of `sweep_knot_newton_steps` until the greatest update of a
    /// sweep is less than `COUPLED_START_ERROR`, and then calls
    /// `solve_knot_system_coupled`.
    ///
    /// Returns true when the knot angles converged. False when a step
    /// failed — knot angles then hold the last accepted iterate, which is
    /// a better start for the sweeps of `solve_knot_angle` than the initial
    /// angles.
    fn solve_knot_system(&mut self, angles: &mut [f64]) -> bool {
        debug_assert!(self.count >= 2);

        self.solve_unknown_segments(angles);

        let mut trial = vec![0.0; self.count];
        let mut greatest_update = 1e300;
        let mut sweep = 0;
        let mut is_complete = false;
        let mut is_failed = false;

        while sweep < KNOT_SWEEP_COUNT && greatest_update >= COUPLED_START_ERROR {
            greatest_update = self.sweep_knot_newton_steps(angles, &mut trial);
            sweep += 1;

            if greatest_update < 0.0 {
                is_failed = true;
                break;
            }

            if greatest_update < MAXIMUM_ITP_ERROR {
                is_complete = true;
                break;
            }
        }

        if is_failed {
            return false;
        }

        if is_complete {
            return true;
        }

        self.solve_knot_system_coupled(angles)
    }
}

/// Control points of the two ends of an open S9 spline.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct EndControls {
    pub(crate) start: Option<Vec2>,
    pub(crate) end: Option<Vec2>,
}

fn append_segment(
    system: &KnotSystem,
    knot_angles: &[f64],
    i: usize,
    p0: Vec2,
    p1: Vec2,
    pieces: &mut CurveSink,
    curves: &mut CurveSink,
) -> bool {
    let segment_angle = system.segment_angles[i];

    let a0 = absolute_to_alpha(knot_angles[i], segment_angle);
    let a1 = absolute_to_beta(knot_angles[(i + 1) % system.count], segment_angle);
    let segment_length = system.segment_lengths[i];

    append_cubics(
        a0,
        a1,
        p0,
        p1,
        segment_angle,
        segment_length,
        &system.segment_curves[i],
        pieces,
        curves,
    )
}

/// Solves an open S9 spline through `knots`, honoring `controls` end
/// tangents when given. Returns the cubic pieces (each a p1/p2/p3 `curveTo`
/// starting from knots[0]), or None when a segment could not be completed.
pub(crate) fn solve_acyclic_explicit(knots: &[Vec2], controls: &EndControls) -> Option<Vec<Cubic>> {
    let count = knots.len();
    debug_assert!(count >= 2);

    let segment_count = count - 1;
    let mut segment_lengths = vec![0.0; segment_count];
    let mut segment_angles = vec![0.0; segment_count];

    for i in 0..segment_count {
        let d = knots[i + 1] - knots[i];

        segment_lengths[i] = d.length();
        segment_angles[i] = vector_angle(d);
    }

    let n = count - 1;
    let mut knot_angles = vec![0.0; count];

    let mut system = KnotSystem {
        count,
        segment_count,
        is_cyclic: false,
        has_start_angle: false,
        has_end_angle: false,
        start_angle: 0.0,
        end_angle: 0.0,
        segment_angles,
        segment_lengths,
        segment_curves: vec![SegmentCurve::default(); segment_count],
        pinned: vec![false; count],
    };

    system.apply_end_controls(controls, knots);

    for i in 1..n {
        let prev_to_current = knots[i] - knots[i - 1];
        let current_to_next = knots[i + 1] - knots[i];

        let a0 = vector_angle(prev_to_current);
        let a1 = vector_angle(current_to_next);
        let l0 = prev_to_current.length();
        let l1 = current_to_next.length();
        let combined_lengths = l0 + l1;

        debug_assert!(combined_lengths > f64::EPSILON);

        let bend = a1 - a0;

        knot_angles[i] = a0 + ((bend * l0) / combined_lengths);
    }

    knot_angles[0] = alpha_to_absolute(0.0, system.segment_angles[0]);
    knot_angles[n] = beta_to_absolute(0.0, system.segment_angles[segment_count - 1]);

    for _ in 0..MAXIMUM_CENTERING_ITERATION_COUNT {
        knot_angles[0] = system.start_knot_angle(&knot_angles);

        for j in 1..n {
            knot_angles[j] = clamp_knot_angle(
                knot_angles[j - 1],
                knot_angles[j],
                knot_angles[j + 1],
                system.segment_angles[j - 1],
                system.segment_angles[j],
            );
        }

        knot_angles[n] = system.end_knot_angle(&knot_angles);
    }

    // Updates of the previous sweep, for oscillation damping.
    let mut previous_updates = vec![0.0; count];

    // The stored sign of the delta near the start of the rotation range of
    // each knot.
    let mut low_signs = vec![0i8; count];

    let is_converged = system.solve_knot_system(&mut knot_angles);

    // Sweeps of solve_knot_angle when the Newton steps did not converge.
    for _ in 0..MAXIMUM_ITP_ITERATION_COUNT {
        if is_converged {
            break;
        }

        system.classify_knots(&knot_angles);

        let angle0 = system.start_knot_angle(&knot_angles);

        let mut max_error = (knot_angles[0] - angle0).abs();

        knot_angles[0] = angle0;

        for j in 1..n {
            let solved_angle = if system.pinned[j] {
                clamp_knot_angle(
                    knot_angles[j - 1],
                    knot_angles[j],
                    knot_angles[j + 1],
                    system.segment_angles[j - 1],
                    system.segment_angles[j],
                )
            } else {
                // Split the borrow: previous and current segment caches are
                // disjoint slots of the same vec.
                let (prev_curve, next_curve) = {
                    let (head, tail) = system.segment_curves.split_at_mut(j);
                    (&mut head[j - 1], &mut tail[0])
                };

                solve_knot_angle(
                    knot_angles[j - 1],
                    knot_angles[j],
                    knot_angles[j + 1],
                    system.segment_angles[j - 1],
                    system.segment_angles[j],
                    system.segment_lengths[j - 1],
                    system.segment_lengths[j],
                    previous_updates[j],
                    prev_curve,
                    next_curve,
                    &mut low_signs[j],
                )
            };

            let angle =
                calculate_damped_knot_angle(knot_angles[j], solved_angle, &mut previous_updates[j]);

            max_error = max_error.max((knot_angles[j] - angle).abs());
            knot_angles[j] = angle;
        }

        let angle1 = system.end_knot_angle(&knot_angles);

        max_error = max_error.max((knot_angles[n] - angle1).abs());
        knot_angles[n] = angle1;

        if max_error < MAXIMUM_ITP_ERROR {
            break;
        }
    }

    let mut curves = CurveSink::default();
    curves.restart(knots[0]);

    let mut pieces = CurveSink::default();
    let mut spline_is_complete = true;

    for i in 0..n {
        if !append_segment(
            &system,
            &knot_angles,
            i,
            knots[i],
            knots[i + 1],
            &mut pieces,
            &mut curves,
        ) {
            spline_is_complete = false;
            break;
        }
    }

    // A spline with a missing segment is not usable.
    if !spline_is_complete {
        return None;
    }

    Some(curves.cubics)
}

/// Solves an open S9 spline through `knots`.
pub(crate) fn solve_acyclic(knots: &[Vec2]) -> Option<Vec<Cubic>> {
    solve_acyclic_explicit(knots, &EndControls::default())
}

/// Solves a closed S9 spline through `knots`; the last segment ends at
/// knot zero.
pub(crate) fn solve_cyclic(knots: &[Vec2]) -> Option<Vec<Cubic>> {
    let count = knots.len();
    debug_assert!(count >= 2);

    let mut segment_lengths = vec![0.0; count];
    let mut segment_angles = vec![0.0; count];

    for i in 0..count {
        let d = knots[(i + 1) % count] - knots[i];

        segment_lengths[i] = d.length();
        segment_angles[i] = vector_angle(d);
    }

    let first_knot_index = 0;
    let first_segment_index = 0;
    let final_knot_index = count - 1;
    let final_segment_index = count - 1;

    let mut knot_angles = vec![0.0; count];

    for i in 1..count - 1 {
        let prev_to_current = knots[i] - knots[i - 1];
        let current_to_next = knots[i + 1] - knots[i];

        let a0 = vector_angle(prev_to_current);
        let a1 = vector_angle(current_to_next);
        let l0 = prev_to_current.length();
        let l1 = current_to_next.length();
        let combined_lengths = l0 + l1;

        debug_assert!(combined_lengths > f64::EPSILON);

        let bend = a1 - a0;

        knot_angles[i] = a0 + ((bend * l0) / combined_lengths);
    }

    knot_angles[first_knot_index] = alpha_to_absolute(0.0, segment_angles[first_segment_index]);
    knot_angles[final_knot_index] = beta_to_absolute(0.0, segment_angles[final_segment_index]);

    for _ in 0..MAXIMUM_CENTERING_ITERATION_COUNT {
        knot_angles[first_knot_index] = clamp_knot_angle(
            knot_angles[final_knot_index],
            knot_angles[first_knot_index],
            knot_angles[1],
            segment_angles[final_segment_index],
            segment_angles[first_segment_index],
        );

        for j in 1..count - 1 {
            knot_angles[j] = clamp_knot_angle(
                knot_angles[j - 1],
                knot_angles[j],
                knot_angles[j + 1],
                segment_angles[j - 1],
                segment_angles[j],
            );
        }

        knot_angles[final_knot_index] = clamp_knot_angle(
            knot_angles[final_knot_index - 1],
            knot_angles[final_knot_index],
            knot_angles[first_knot_index],
            segment_angles[final_segment_index - 1],
            segment_angles[final_segment_index],
        );
    }

    let mut previous_updates = vec![0.0; count];
    let mut low_signs = vec![0i8; count];

    let mut system = KnotSystem {
        count,
        segment_count: count,
        is_cyclic: true,
        has_start_angle: false,
        has_end_angle: false,
        start_angle: 0.0,
        end_angle: 0.0,
        segment_angles,
        segment_lengths,
        segment_curves: vec![SegmentCurve::default(); count],
        pinned: vec![false; count],
    };

    let is_converged = system.solve_knot_system(&mut knot_angles);

    // Sweeps of solve_knot_angle when the Newton steps did not converge.
    for _ in 0..MAXIMUM_ITP_ITERATION_COUNT {
        if is_converged {
            break;
        }

        system.classify_knots(&knot_angles);

        let solved_angle0 = {
            // Segments before and after knot 0 are the last and the first.
            let (prev_curve, next_curve) = {
                let (head, tail) = system.segment_curves.split_at_mut(1);
                (&mut tail[count - 2], &mut head[0])
            };

            solve_knot_angle(
                knot_angles[final_knot_index],
                knot_angles[first_knot_index],
                knot_angles[1],
                system.segment_angles[final_segment_index],
                system.segment_angles[first_segment_index],
                system.segment_lengths[final_segment_index],
                system.segment_lengths[first_segment_index],
                previous_updates[first_knot_index],
                prev_curve,
                next_curve,
                &mut low_signs[first_knot_index],
            )
        };

        let angle0 = calculate_damped_knot_angle(
            knot_angles[first_knot_index],
            solved_angle0,
            &mut previous_updates[first_knot_index],
        );

        let mut max_error = (knot_angles[first_knot_index] - angle0).abs();

        knot_angles[0] = angle0;

        for j in 1..count - 1 {
            let solved_angle = if system.pinned[j] {
                clamp_knot_angle(
                    knot_angles[j - 1],
                    knot_angles[j],
                    knot_angles[j + 1],
                    system.segment_angles[j - 1],
                    system.segment_angles[j],
                )
            } else {
                let (prev_curve, next_curve) = {
                    let (head, tail) = system.segment_curves.split_at_mut(j);
                    (&mut head[j - 1], &mut tail[0])
                };

                solve_knot_angle(
                    knot_angles[j - 1],
                    knot_angles[j],
                    knot_angles[j + 1],
                    system.segment_angles[j - 1],
                    system.segment_angles[j],
                    system.segment_lengths[j - 1],
                    system.segment_lengths[j],
                    previous_updates[j],
                    prev_curve,
                    next_curve,
                    &mut low_signs[j],
                )
            };

            let angle =
                calculate_damped_knot_angle(knot_angles[j], solved_angle, &mut previous_updates[j]);

            max_error = max_error.max((knot_angles[j] - angle).abs());
            knot_angles[j] = angle;
        }

        let solved_angle1 = {
            // Segments before and after the last knot are the two last ones.
            let (prev_curve, next_curve) = {
                let (head, tail) = system.segment_curves.split_at_mut(count - 1);
                (&mut head[count - 2], &mut tail[0])
            };

            solve_knot_angle(
                knot_angles[final_knot_index - 1],
                knot_angles[final_knot_index],
                knot_angles[first_knot_index],
                system.segment_angles[final_segment_index - 1],
                system.segment_angles[final_segment_index],
                system.segment_lengths[final_segment_index - 1],
                system.segment_lengths[final_segment_index],
                previous_updates[final_knot_index],
                prev_curve,
                next_curve,
                &mut low_signs[final_knot_index],
            )
        };

        let angle1 = calculate_damped_knot_angle(
            knot_angles[final_knot_index],
            solved_angle1,
            &mut previous_updates[final_knot_index],
        );

        max_error = max_error.max((knot_angles[final_knot_index] - angle1).abs());
        knot_angles[final_knot_index] = angle1;

        if max_error < MAXIMUM_ITP_ERROR {
            break;
        }
    }

    let mut curves = CurveSink::default();
    curves.restart(knots[first_knot_index]);

    let mut pieces = CurveSink::default();
    let mut spline_is_complete = true;

    for i in 0..count - 1 {
        if !append_segment(
            &system,
            &knot_angles,
            i,
            knots[i],
            knots[i + 1],
            &mut pieces,
            &mut curves,
        ) {
            spline_is_complete = false;
            break;
        }
    }

    // Close.
    if spline_is_complete {
        spline_is_complete = append_segment(
            &system,
            &knot_angles,
            final_segment_index,
            knots[final_knot_index],
            knots[first_knot_index],
            &mut pieces,
            &mut curves,
        );
    }

    // A spline with a missing segment is not usable.
    if !spline_is_complete {
        return None;
    }

    Some(curves.cubics)
}
