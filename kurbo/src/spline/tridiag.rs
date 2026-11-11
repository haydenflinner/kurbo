//! Tridiagonal linear solvers.
//!
//! Ported from Aurimas Gasiulis's splines repository (MIT license):
//! <https://github.com/aurimasg/splines> — `Splines/TridiagonalSolver.cpp`.
//! `solve_tridiagonal` is the Thomas algorithm; `solve_tridiagonal_cyclic`
//! folds the two cyclic links into a rank-one Sherman–Morrison update.

use alloc::vec;

/// Solve a tridiagonal system `a` (sub), `b` (diagonal), `c` (super) with
/// right side `d`; writes the solution into `x`. `count >= 2`.
pub(crate) fn solve_tridiagonal(a: &[f64], b: &[f64], c: &[f64], d: &[f64], x: &mut [f64]) {
    let count = b.len();
    debug_assert!(count >= 2);

    // Forward sweep. Writes the superdiagonal and the right side of the
    // eliminated system to their own arrays, so x can be written only after.
    let mut superdiagonal = vec![0.0; count];
    let mut right_side = vec![0.0; count];

    let mut previous_superdiagonal = c[0] / b[0];
    let mut previous_right_side = d[0] / b[0];

    superdiagonal[0] = previous_superdiagonal;
    right_side[0] = previous_right_side;

    for index in 1..count {
        let denominator = b[index] - a[index] * previous_superdiagonal;

        previous_superdiagonal = c[index] / denominator;
        previous_right_side = (d[index] - a[index] * previous_right_side) / denominator;

        superdiagonal[index] = previous_superdiagonal;
        right_side[index] = previous_right_side;
    }

    // Back substitution from the last equation.
    let mut previous_solution = previous_right_side;

    x[count - 1] = previous_solution;

    for index in (1..count).rev() {
        let previous = index - 1;

        previous_solution = right_side[previous] - superdiagonal[previous] * previous_solution;

        x[previous] = previous_solution;
    }
}

/// Solve a cyclically-tridiagonal system: same diagonals plus the wrap links
/// `a[0]` (top-right) and `c[last]` (bottom-left).
pub(crate) fn solve_tridiagonal_cyclic(a: &[f64], b: &[f64], c: &[f64], d: &[f64], x: &mut [f64]) {
    let count = b.len();
    debug_assert!(count >= 2);

    let last = count - 1;

    // With two equations each cyclic link joins the same two unknowns as the
    // diagonal next to it, so the links fold into the sub- and superdiagonal.
    if count == 2 {
        let subdiagonal = [0.0, a[1] + c[1]];
        let superdiagonal = [a[0] + c[0], 0.0];

        solve_tridiagonal(&subdiagonal, b, &superdiagonal, d, x);

        return;
    }

    let first_subdiagonal = a[0];
    let last_superdiagonal = c[last];

    // Without cyclic links the system is plain tridiagonal.
    if fuzzy_is_zero(first_subdiagonal) && fuzzy_is_zero(last_superdiagonal) {
        solve_tridiagonal(a, b, c, d, x);

        return;
    }

    // Sherman–Morrison: the cyclic links are a rank-one update of a
    // tridiagonal matrix with a modified diagonal. The update vector is
    // solved in place of a right side, and the two solutions combine.
    let mut diagonal = b.to_vec();
    let mut update = vec![0.0; count];

    diagonal[0] -= first_subdiagonal;
    diagonal[last] -= last_superdiagonal;
    update[0] = first_subdiagonal;
    update[last] = last_superdiagonal;

    solve_tridiagonal(a, &diagonal, c, &update.clone(), &mut update);
    solve_tridiagonal(a, &diagonal, c, d, x);

    let factor = (x[0] + x[last]) / (1.0 + update[0] + update[last]);

    for index in 0..count {
        x[index] -= factor * update[index];
    }
}

fn fuzzy_is_zero(d: f64) -> bool {
    d.abs() < f64::EPSILON
}
