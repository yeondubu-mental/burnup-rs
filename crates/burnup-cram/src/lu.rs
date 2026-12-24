//! Sparse complex LU factorization of shifted depletion matrices.
//!
//! Left-looking Gilbert-Peierls algorithm with threshold partial pivoting, following
//! T. A. Davis, *Direct Methods for Sparse Linear Systems* (SIAM, 2006), chapter 6. The
//! diagonal entry is the pivot unless it is smaller than a tenth of the largest candidate.

use std::fmt;

use crate::complex::Complex64;
use crate::sparse::CscMatrix;

/// Marks a row that has not been chosen as a pivot yet.
const UNPIVOTED: usize = usize::MAX;

/// Errors reported by the sparse LU and CRAM solvers.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SolverError {
    /// A matrix is not square, or a vector length does not match the matrix.
    DimensionMismatch,
    /// No usable pivot exists at elimination step `col` (counted in permuted column order).
    SingularMatrix { col: usize },
    /// An argument is outside its valid domain.
    InvalidInput(String),
}

impl fmt::Display for SolverError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::DimensionMismatch => write!(f, "matrix or vector dimensions do not match"),
            Self::SingularMatrix { col } => {
                write!(
                    f,
                    "matrix is singular: no usable pivot at elimination step {col}"
                )
            }
            Self::InvalidInput(message) => write!(f, "invalid input: {message}"),
        }
    }
}

impl std::error::Error for SolverError {}

/// Complex matrix columns in CSC layout, grown one column at a time.
#[derive(Debug, Clone)]
struct Columns {
    ptr: Vec<usize>,
    rows: Vec<usize>,
    values: Vec<Complex64>,
}

impl Columns {
    fn with_capacity(ncols: usize, nnz: usize) -> Self {
        let mut ptr = Vec::with_capacity(ncols + 1);
        ptr.push(0);
        Self {
            ptr,
            rows: Vec::with_capacity(nnz),
            values: Vec::with_capacity(nnz),
        }
    }

    #[inline]
    fn push(&mut self, row: usize, value: Complex64) {
        self.rows.push(row);
        self.values.push(value);
    }

    #[inline]
    fn close_col(&mut self) {
        self.ptr.push(self.rows.len());
    }

    #[inline]
    fn col_rows(&self, col: usize) -> &[usize] {
        &self.rows[self.ptr[col]..self.ptr[col + 1]]
    }

    /// `x -= self[:, col] * factor`
    #[inline]
    fn subtract_scaled(&self, col: usize, factor: Complex64, x: &mut [Complex64]) {
        let range = self.ptr[col]..self.ptr[col + 1];
        for (&row, &value) in self.rows[range.clone()].iter().zip(&self.values[range]) {
            x[row] -= value * factor;
        }
    }

    /// Sorts every column by ascending row index.
    fn sort_columns(&mut self) {
        let mut buffer: Vec<(usize, Complex64)> = Vec::new();
        for bounds in self.ptr.windows(2) {
            let range = bounds[0]..bounds[1];
            let rows = &mut self.rows[range.clone()];
            let values = &mut self.values[range];
            buffer.clear();
            buffer.extend(rows.iter().copied().zip(values.iter().copied()));
            buffer.sort_unstable_by_key(|&(row, _)| row);
            for ((row, value), &(r, v)) in rows.iter_mut().zip(values.iter_mut()).zip(&buffer) {
                *row = r;
                *value = v;
            }
        }
    }
}

/// Factorization `P B Q = L U` of `B = dt * A - shift * I`.
///
/// `L` has an implicit unit diagonal and the diagonal of `U` is stored separately. Row indices
/// of both factors are in final pivot order.
#[derive(Debug, Clone)]
pub struct ComplexSparseLu {
    n: usize,
    /// Strictly lower triangular part of `L`.
    l: Columns,
    /// Strictly upper triangular part of `U`.
    u: Columns,
    u_diag: Vec<Complex64>,
    /// `p[k]` is the row of `B` used as the k-th pivot.
    p: Vec<usize>,
    /// `q[k]` is the column of `B` eliminated at step k.
    q: Vec<usize>,
}

impl ComplexSparseLu {
    /// Factorizes `dt * a - shift * I`.
    pub fn factorize_shifted(
        a: &CscMatrix,
        dt: f64,
        shift: Complex64,
    ) -> Result<Self, SolverError> {
        let b = build_shifted(a, dt, shift)?;
        let n = a.ncols;

        // Ascending column count; the index breaks ties deterministically.
        let mut q: Vec<usize> = (0..n).collect();
        q.sort_unstable_by_key(|&col| (b.col_rows(col).len(), col));

        let mut l = Columns::with_capacity(n, b.rows.len());
        let mut u = Columns::with_capacity(n, b.rows.len());
        let mut u_diag = Vec::with_capacity(n);
        let mut p = Vec::with_capacity(n);
        let mut pinv = vec![UNPIVOTED; n];

        // Dense accumulator; all zero between columns.
        let mut x = vec![Complex64::ZERO; n];
        let mut reach = Reach::new(n);

        for (k, &col) in q.iter().enumerate() {
            reach.compute(k, b.col_rows(col), &l, &pinv);
            for entry in b.ptr[col]..b.ptr[col + 1] {
                x[b.rows[entry]] += b.values[entry];
            }

            // Sparse solve L x = B[:, col]. Until the final remap, L holds original row indices.
            for &row in reach.topological() {
                let step = pinv[row];
                if step != UNPIVOTED && x[row] != Complex64::ZERO {
                    l.subtract_scaled(step, x[row], &mut x);
                }
            }

            // Threshold partial pivoting: prefer the diagonal when it is within
            // `DIAG_PIVOT_THRESH` of the largest unpivoted entry in the column.
            // This preserves the causal DAG structure of depletion chains (preventing
            // large daughter concentrations from leaking roundoff into decayed parents
            // when Re(theta) < 0) while bounding pivot growth and limiting fill-in.
            const DIAG_PIVOT_THRESH: f64 = 0.1;
            let mut max_row = UNPIVOTED;
            let mut max_norm = 0.0;
            let mut diag_norm = 0.0;
            for &row in reach.topological() {
                // Rows that are already pivoted go into U and must be finite as well.
                if !x[row].is_finite() {
                    return Err(overflow_at(k));
                }
                if pinv[row] != UNPIVOTED {
                    continue;
                }
                let norm = x[row].norm();
                if !norm.is_finite() {
                    return Err(overflow_at(k));
                }
                if row == col {
                    diag_norm = norm;
                }
                if norm > max_norm || (norm == max_norm && row == col) {
                    max_norm = norm;
                    max_row = row;
                }
            }
            if max_row == UNPIVOTED || max_norm == 0.0 {
                return Err(SolverError::SingularMatrix { col: k });
            }
            // The threshold rounds to zero for the smallest subnormals; a zero is never a pivot.
            let pivot_row = if diag_norm > 0.0 && diag_norm >= DIAG_PIVOT_THRESH * max_norm {
                col
            } else {
                max_row
            };
            let pivot = x[pivot_row];
            pinv[pivot_row] = k;
            p.push(pivot_row);
            u_diag.push(pivot);

            for &row in reach.topological() {
                let value = std::mem::take(&mut x[row]);
                if row == pivot_row || value == Complex64::ZERO {
                    continue;
                }
                match pinv[row] {
                    UNPIVOTED => l.push(row, value / pivot),
                    step => u.push(step, value),
                }
            }
            l.close_col();
            u.close_col();
        }

        for row in &mut l.rows {
            *row = pinv[*row];
        }
        l.sort_columns();
        u.sort_columns();

        Ok(Self {
            n,
            l,
            u,
            u_diag,
            p,
            q,
        })
    }

    /// Solves `B x = rhs`.
    pub fn solve(&self, rhs: &[Complex64]) -> Result<Vec<Complex64>, SolverError> {
        if rhs.len() != self.n {
            return Err(SolverError::DimensionMismatch);
        }
        Ok(self.solve_permuted(self.p.iter().map(|&row| rhs[row]).collect()))
    }

    /// Solves `B x = rhs` for a real right-hand side.
    pub fn solve_real_rhs(&self, rhs: &[f64]) -> Result<Vec<Complex64>, SolverError> {
        if rhs.len() != self.n {
            return Err(SolverError::DimensionMismatch);
        }
        let permuted = self.p.iter().map(|&row| Complex64::from_real(rhs[row]));
        Ok(self.solve_permuted(permuted.collect()))
    }

    /// Solves `L U z = y` in place, then undoes the column permutation.
    fn solve_permuted(&self, mut y: Vec<Complex64>) -> Vec<Complex64> {
        for k in 0..self.n {
            let factor = y[k];
            if factor != Complex64::ZERO {
                self.l.subtract_scaled(k, factor, &mut y);
            }
        }
        for k in (0..self.n).rev() {
            if y[k] != Complex64::ZERO {
                y[k] /= self.u_diag[k];
                let factor = y[k];
                self.u.subtract_scaled(k, factor, &mut y);
            }
        }
        let mut x = vec![Complex64::ZERO; self.n];
        for (&col, &value) in self.q.iter().zip(&y) {
            x[col] = value;
        }
        x
    }

    /// Order of the factorized matrix.
    pub fn dim(&self) -> usize {
        self.n
    }

    /// Stored entries of `L`, excluding its implicit unit diagonal.
    pub fn nnz_l(&self) -> usize {
        self.l.rows.len()
    }

    /// Stored entries of `U`, including its diagonal.
    pub fn nnz_u(&self) -> usize {
        self.u.rows.len() + self.n
    }
}

fn overflow_at(step: usize) -> SolverError {
    SolverError::InvalidInput(format!(
        "matrix entries overflow at elimination step {step}"
    ))
}

/// Validates `a` and builds `dt * a - shift * I` without storing exact zeros.
fn build_shifted(a: &CscMatrix, dt: f64, shift: Complex64) -> Result<Columns, SolverError> {
    if a.nrows != a.ncols {
        return Err(SolverError::DimensionMismatch);
    }
    if !dt.is_finite() || !shift.re.is_finite() || !shift.im.is_finite() {
        return Err(SolverError::InvalidInput(
            "time step and shift must be finite".to_string(),
        ));
    }
    let n = a.ncols;
    // The fields of `CscMatrix` are public, so its structure cannot be taken for granted.
    let well_formed = a.col_ptr.len() == n + 1
        && a.col_ptr[0] == 0
        && a.col_ptr[n] == a.row_idx.len()
        && a.row_idx.len() == a.values.len()
        && a.col_ptr.windows(2).all(|w| w[0] <= w[1])
        && a.row_idx.iter().all(|&row| row < n);
    if !well_formed {
        return Err(SolverError::InvalidInput(
            "malformed CSC matrix structure".to_string(),
        ));
    }

    let mut b = Columns::with_capacity(n, a.nnz() + n);
    for col in 0..n {
        let mut diagonal = -shift;
        for (row, value) in a.iter_col(col) {
            let scaled = dt * value;
            if !scaled.is_finite() {
                return Err(SolverError::InvalidInput(format!(
                    "scaled matrix entry ({row}, {col}) is not finite"
                )));
            }
            if row == col {
                diagonal.re += scaled;
            } else if scaled != 0.0 {
                b.push(row, Complex64::from_real(scaled));
            }
        }
        if diagonal != Complex64::ZERO {
            b.push(col, diagonal);
        }
        b.close_col();
    }
    Ok(b)
}

/// Workspace computing which rows become nonzero in `L x = b` for a sparse `b`.
struct Reach {
    /// `mark[row] == k` when `row` was visited while processing column k.
    mark: Vec<usize>,
    /// Pending `(row, next entry of L to inspect)` pairs of the iterative DFS.
    stack: Vec<(usize, usize)>,
    /// Visited rows in DFS postorder.
    postorder: Vec<usize>,
}

impl Reach {
    fn new(n: usize) -> Self {
        Self {
            mark: vec![usize::MAX; n],
            stack: Vec::with_capacity(n),
            postorder: Vec::with_capacity(n),
        }
    }

    fn compute(&mut self, k: usize, roots: &[usize], l: &Columns, pinv: &[usize]) {
        let first_entry = |row: usize| match pinv[row] {
            UNPIVOTED => 0,
            step => l.ptr[step],
        };
        self.postorder.clear();
        for &root in roots {
            if self.mark[root] == k {
                continue;
            }
            self.mark[root] = k;
            self.stack.push((root, first_entry(root)));
            while let Some((row, next)) = self.stack.last_mut() {
                // Rows that are not pivots yet have no column in L, hence no successors.
                let end = match pinv[*row] {
                    UNPIVOTED => 0,
                    step => l.ptr[step + 1],
                };
                if *next < end {
                    let child = l.rows[*next];
                    *next += 1;
                    if self.mark[child] != k {
                        self.mark[child] = k;
                        self.stack.push((child, first_entry(child)));
                    }
                } else {
                    self.postorder.push(*row);
                    self.stack.pop();
                }
            }
        }
    }

    /// Reached rows, each preceding every row it updates.
    fn topological(&self) -> impl Iterator<Item = &usize> {
        self.postorder.iter().rev()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Deterministic xorshift generator returning values in `[0, 1)`.
    struct Rng(u64);

    impl Rng {
        fn next(&mut self) -> f64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            (self.0 >> 11) as f64 / (1u64 << 53) as f64
        }

        fn index(&mut self, n: usize) -> usize {
            (self.next() * n as f64) as usize
        }
    }

    /// Normwise backward error `|Bx - b| / (|B| |x| + |b|)` in the infinity norm.
    fn backward_error(
        a: &CscMatrix,
        dt: f64,
        shift: Complex64,
        x: &[Complex64],
        b: &[Complex64],
    ) -> f64 {
        let n = a.ncols;
        let mut residual: Vec<Complex64> = b.iter().map(|&v| -v).collect();
        let mut row_sum = vec![0.0; n];
        for col in 0..n {
            residual[col] -= shift * x[col];
            row_sum[col] += shift.norm();
            for (row, value) in a.iter_col(col) {
                residual[row] += x[col] * (dt * value);
                row_sum[row] += (dt * value).abs();
            }
        }
        let max = |v: &[Complex64]| v.iter().map(|z| z.norm()).fold(0.0, f64::max);
        let norm_b = row_sum.iter().copied().fold(0.0, f64::max);
        max(&residual) / (norm_b * max(x) + max(b))
    }

    fn check(a: &CscMatrix, dt: f64, shift: Complex64) -> ComplexSparseLu {
        let lu = ComplexSparseLu::factorize_shifted(a, dt, shift).unwrap();
        assert_eq!(lu.dim(), a.ncols);
        let real: Vec<f64> = (0..a.ncols).map(|i| 1.0 + (i % 7) as f64).collect();
        let promoted: Vec<Complex64> = real.iter().map(|&v| Complex64::from_real(v)).collect();
        let x = lu.solve_real_rhs(&real).unwrap();
        assert!(backward_error(a, dt, shift, &x, &promoted) < 1e-13);
        assert_eq!(x, lu.solve(&promoted).unwrap());

        let rhs: Vec<Complex64> = (0..a.ncols)
            .map(|i| Complex64::new((i as f64).cos(), (i as f64).sin()))
            .collect();
        let x = lu.solve(&rhs).unwrap();
        assert!(backward_error(a, dt, shift, &x, &rhs) < 1e-13);
        lu
    }

    #[test]
    fn nonsymmetric_matrix() {
        let a = CscMatrix::from_triplets(
            4,
            4,
            &[
                (0, 0, 4.0),
                (2, 0, -1.0),
                (0, 1, 2.0),
                (1, 1, -3.0),
                (3, 1, 0.5),
                (1, 2, 1.0),
                (2, 2, 5.0),
                (0, 3, 7.0),
                (3, 3, 1.5),
            ],
        );
        check(&a, 0.5, Complex64::new(1.0, 2.0));
    }

    #[test]
    fn random_sparse_matrices() {
        let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
        for n in [1, 2, 5, 20, 80, 150] {
            let mut triplets = Vec::new();
            for _ in 0..4 * n {
                triplets.push((rng.index(n), rng.index(n), 2.0 * rng.next() - 1.0));
            }
            let a = CscMatrix::from_triplets(n, n, &triplets);
            check(&a, 1.7, Complex64::new(-0.3, 0.8));
        }
    }

    #[test]
    fn zero_diagonal_requires_pivoting() {
        // Cyclic permutation matrix: without a shift every diagonal entry is zero.
        let a = CscMatrix::from_triplets(3, 3, &[(1, 0, 2.0), (2, 1, 3.0), (0, 2, 4.0)]);
        let lu = check(&a, 1.0, Complex64::ZERO);
        let x = lu.solve_real_rhs(&[4.0, 2.0, 3.0]).unwrap();
        assert_eq!(x, [Complex64::ONE; 3]);

        // Structurally full, but the leading entry is zero.
        let a = CscMatrix::from_triplets(2, 2, &[(1, 0, 1.0), (0, 1, 1.0), (1, 1, 1.0)]);
        check(&a, 1.0, Complex64::ZERO);
    }

    #[test]
    fn tiny_diagonal_requires_pivoting() {
        let a = CscMatrix::from_triplets(
            2,
            2,
            &[(0, 0, 1e-20), (1, 0, 1.0), (0, 1, 1.0), (1, 1, 1.0)],
        );
        let lu = check(&a, 1.0, Complex64::ZERO);
        let x = lu.solve_real_rhs(&[1.0, 2.0]).unwrap();
        assert!((x[0] - Complex64::ONE).norm() < 1e-15);
        assert!((x[1] - Complex64::ONE).norm() < 1e-15);
    }

    #[test]
    fn stiff_matrix() {
        // Decay chain with rates from 1e-18 to 1e12 plus a weak feedback path.
        let n = 31;
        let mut triplets = Vec::new();
        for i in 0..n {
            let rate = 10f64.powi(((i * 11) % 31) as i32 - 18);
            triplets.push((i, i, -rate));
            if i + 1 < n {
                triplets.push((i + 1, i, rate));
            }
            if i >= 3 {
                triplets.push((i - 3, i, 1e-3 * rate));
            }
        }
        let a = CscMatrix::from_triplets(n, n, &triplets);
        for shift in [
            Complex64::new(-10.843_917, 19.277_446),
            Complex64::new(6.416_177, 1.194_122),
        ] {
            check(&a, 1.0, shift);
        }
    }

    #[test]
    fn triangular_chain_has_no_fill_in() {
        let n = 2000;
        let mut triplets = Vec::new();
        for i in 0..n {
            triplets.push((i, i, -1.0));
            if i + 1 < n {
                triplets.push((i + 1, i, 1.0));
            }
        }
        let a = CscMatrix::from_triplets(n, n, &triplets);
        let lu = check(&a, 1.0, Complex64::new(3.0, 1.0));
        assert_eq!(lu.nnz_l() + lu.nnz_u(), 2 * n - 1);
    }

    #[test]
    fn deep_reach_does_not_overflow_the_stack() {
        // Eliminating the final, densest column walks the whole chain depth-first.
        let n = 200_000;
        let mut triplets = Vec::new();
        for i in 0..n {
            triplets.push((i, i, 1.0));
            if i + 1 < n {
                triplets.push((i + 1, i, 0.5));
            }
        }
        triplets.push((0, n - 1, 1.0));
        triplets.push((1, n - 1, 1.0));
        let a = CscMatrix::from_triplets(n, n, &triplets);
        check(&a, 1.0, Complex64::new(-1.0, 0.0));
    }

    #[test]
    fn singular_matrices_are_reported() {
        let zero = CscMatrix::zeros(2, 2);
        assert_eq!(
            ComplexSparseLu::factorize_shifted(&zero, 1.0, Complex64::ZERO).unwrap_err(),
            SolverError::SingularMatrix { col: 0 }
        );
        let rank_one =
            CscMatrix::from_triplets(2, 2, &[(0, 0, 1.0), (1, 0, 2.0), (0, 1, 2.0), (1, 1, 4.0)]);
        assert_eq!(
            ComplexSparseLu::factorize_shifted(&rank_one, 1.0, Complex64::ZERO).unwrap_err(),
            SolverError::SingularMatrix { col: 1 }
        );
        // The shift is an exact eigenvalue.
        let diagonal = CscMatrix::from_triplets(2, 2, &[(0, 0, 1.0), (1, 1, 2.0)]);
        assert!(matches!(
            ComplexSparseLu::factorize_shifted(&diagonal, 1.0, Complex64::new(2.0, 0.0)),
            Err(SolverError::SingularMatrix { .. })
        ));
    }

    #[test]
    fn invalid_arguments_are_rejected() {
        let shift = Complex64::new(1.0, 1.0);
        let factorize = |a: &CscMatrix, dt| ComplexSparseLu::factorize_shifted(a, dt, shift);
        assert_eq!(
            factorize(&CscMatrix::zeros(2, 3), 1.0).unwrap_err(),
            SolverError::DimensionMismatch
        );
        assert!(matches!(
            factorize(&CscMatrix::zeros(2, 2), f64::NAN),
            Err(SolverError::InvalidInput(_))
        ));
        let nan = CscMatrix::from_triplets(1, 1, &[(0, 0, f64::NAN)]);
        assert!(matches!(
            factorize(&nan, 1.0),
            Err(SolverError::InvalidInput(_))
        ));
        let mut malformed = CscMatrix::from_triplets(2, 2, &[(0, 0, 1.0)]);
        malformed.row_idx[0] = 5;
        assert!(matches!(
            factorize(&malformed, 1.0),
            Err(SolverError::InvalidInput(_))
        ));
        let lu = factorize(&CscMatrix::zeros(2, 2), 1.0).unwrap();
        assert_eq!(
            lu.solve_real_rhs(&[1.0]).unwrap_err(),
            SolverError::DimensionMismatch
        );
        assert_eq!(
            lu.solve(&[Complex64::ONE; 3]).unwrap_err(),
            SolverError::DimensionMismatch
        );
    }

    #[test]
    fn empty_matrix() {
        let lu = ComplexSparseLu::factorize_shifted(&CscMatrix::zeros(0, 0), 1.0, Complex64::ONE)
            .unwrap();
        assert!(lu.solve(&[]).unwrap().is_empty());
        assert_eq!((lu.nnz_l(), lu.nnz_u()), (0, 0));
    }

    #[test]
    fn threshold_diagonal_pivoting_prevents_daughter_leakage() {
        // Parent (0) decays rapidly into daughter (1), which has a huge inventory.
        // For a CRAM pole with Re(theta) < 0, |-dt*lambda - theta| < |dt*lambda|,
        // so strict max-norm pivoting swaps rows 0 and 1 and leaks roundoff from
        // daughter into decayed parent. Threshold diagonal pivoting keeps row 0
        // decoupled from daughter's magnitude.
        let lambda = 121.0;
        let a = CscMatrix::from_triplets(
            3,
            3,
            &[(0, 0, -lambda), (1, 0, lambda), (1, 1, -1e-6), (2, 1, 1e-6)],
        );
        let shift = Complex64::new(-44.657_319_341_657_02, 62.332_251_906_954_37);
        let lu = ComplexSparseLu::factorize_shifted(&a, 1.0, shift).unwrap();
        let rhs = [0.0, 1.0e20, 0.0];
        let x = lu.solve_real_rhs(&rhs).unwrap();
        assert_eq!(x[0], Complex64::ZERO);
    }

    #[test]
    fn error_messages() {
        let error: Box<dyn std::error::Error> = Box::new(SolverError::SingularMatrix { col: 3 });
        assert!(error.to_string().contains("step 3"));
        assert_eq!(
            SolverError::InvalidInput("bad".into()).to_string(),
            "invalid input: bad"
        );
    }

    #[test]
    fn cancelled_diagonal_is_not_a_pivot() {
        // Eliminating column 0 cancels the diagonal of column 1 exactly. The only other
        // candidate is so small that a tenth of it rounds to zero.
        let tiny = f64::from_bits(1);
        let a = CscMatrix::from_triplets(
            3,
            3,
            &[
                (0, 0, 1.0),
                (1, 0, 1.0),
                (0, 1, 1.0),
                (1, 1, 1.0),
                (2, 1, tiny),
                (0, 2, 1.0),
                (1, 2, 2.0),
                (2, 2, 1.0),
            ],
        );
        let lu = ComplexSparseLu::factorize_shifted(&a, 1.0, Complex64::ZERO).unwrap();
        let x = lu.solve_real_rhs(&[2.0, 2.0, tiny]).unwrap();
        assert_eq!(x, [Complex64::ONE, Complex64::ONE, Complex64::ZERO]);
    }

    #[test]
    fn overflow_during_factorization_is_reported() {
        // Eliminating the last column overflows only in row 1, which is already pivoted; the
        // remaining candidate in row 2 stays finite.
        let big = 1.7e308;
        let a = CscMatrix::from_triplets(
            3,
            3,
            &[
                (0, 0, 1.0),
                (1, 0, 1.0),
                (0, 1, 0.5),
                (1, 1, 1.0),
                (0, 2, big),
                (1, 2, -big),
                (2, 2, 1.0),
            ],
        );
        assert!(matches!(
            ComplexSparseLu::factorize_shifted(&a, 1.0, Complex64::ZERO),
            Err(SolverError::InvalidInput(msg)) if msg.contains("step 2")
        ));
    }
}
