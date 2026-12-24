//! Real compressed-sparse-column (CSC) matrices.

/// Real sparse matrix in compressed-sparse-column format.
///
/// Every constructor and operation in this module keeps row indices strictly ascending within
/// each column and stores no exact zeros. Code that fills the public fields directly must
/// preserve the ordering, because [`CscMatrix::get`] and [`CscMatrix::add`] rely on it.
#[derive(Clone, Debug, PartialEq)]
pub struct CscMatrix {
    pub nrows: usize,
    pub ncols: usize,
    /// Column offsets into `row_idx` and `values`; length `ncols + 1`.
    pub col_ptr: Vec<usize>,
    pub row_idx: Vec<usize>,
    pub values: Vec<f64>,
}

impl CscMatrix {
    /// Matrix with no stored entries.
    pub fn zeros(nrows: usize, ncols: usize) -> Self {
        Self::with_capacity(nrows, ncols, 0).finish_empty()
    }

    fn with_capacity(nrows: usize, ncols: usize, nnz: usize) -> Self {
        let mut col_ptr = Vec::with_capacity(ncols + 1);
        col_ptr.push(0);
        Self {
            nrows,
            ncols,
            col_ptr,
            row_idx: Vec::with_capacity(nnz),
            values: Vec::with_capacity(nnz),
        }
    }

    fn finish_empty(mut self) -> Self {
        self.col_ptr.resize(self.ncols + 1, 0);
        self
    }

    #[inline]
    fn push_nonzero(&mut self, row: usize, value: f64) {
        if value != 0.0 {
            self.row_idx.push(row);
            self.values.push(value);
        }
    }

    #[inline]
    fn close_col(&mut self) {
        self.col_ptr.push(self.row_idx.len());
    }

    /// Builds a matrix from `(row, col, value)` triplets in any order.
    ///
    /// Duplicates are summed in input order, and entries summing to exactly zero are dropped.
    ///
    /// # Panics
    /// If any index is out of bounds.
    pub fn from_triplets(nrows: usize, ncols: usize, triplets: &[(usize, usize, f64)]) -> Self {
        // Counting sort by column, preserving input order within each column.
        let mut start = vec![0usize; ncols + 1];
        for &(row, col, _) in triplets {
            assert!(
                row < nrows && col < ncols,
                "triplet ({row}, {col}) is out of bounds for a {nrows}x{ncols} matrix"
            );
            start[col + 1] += 1;
        }
        for col in 0..ncols {
            start[col + 1] += start[col];
        }
        let mut next = start.clone();
        let mut entries = vec![(0usize, 0.0f64); triplets.len()];
        for &(row, col, value) in triplets {
            entries[next[col]] = (row, value);
            next[col] += 1;
        }

        let mut out = Self::with_capacity(nrows, ncols, triplets.len());
        for col in 0..ncols {
            let column = &mut entries[start[col]..start[col + 1]];
            // Stable, so duplicates are still summed in input order.
            column.sort_by_key(|&(row, _)| row);
            for group in column.chunk_by(|a, b| a.0 == b.0) {
                let sum = group[1..].iter().fold(group[0].1, |acc, &(_, v)| acc + v);
                out.push_nonzero(group[0].0, sum);
            }
            out.close_col();
        }
        out
    }

    /// Number of stored entries.
    pub fn nnz(&self) -> usize {
        self.values.len()
    }

    /// Iterates over the stored `(row, value)` pairs of a column in ascending row order.
    pub fn iter_col(&self, col: usize) -> impl Iterator<Item = (usize, f64)> + '_ {
        let range = self.col_ptr[col]..self.col_ptr[col + 1];
        self.row_idx[range.clone()]
            .iter()
            .copied()
            .zip(self.values[range].iter().copied())
    }

    /// Value at `(row, col)`, or `0.0` when no entry is stored.
    ///
    /// # Panics
    /// If the position is out of bounds.
    pub fn get(&self, row: usize, col: usize) -> f64 {
        assert!(
            row < self.nrows && col < self.ncols,
            "index ({row}, {col}) is out of bounds for a {}x{} matrix",
            self.nrows,
            self.ncols
        );
        let start = self.col_ptr[col];
        match self.row_idx[start..self.col_ptr[col + 1]].binary_search(&row) {
            Ok(offset) => self.values[start + offset],
            Err(_) => 0.0,
        }
    }

    /// Entrywise sum, dropping entries that cancel exactly.
    ///
    /// # Panics
    /// If the dimensions differ.
    pub fn add(&self, other: &CscMatrix) -> CscMatrix {
        assert_eq!(
            (self.nrows, self.ncols),
            (other.nrows, other.ncols),
            "matrix dimensions differ"
        );
        let mut out = Self::with_capacity(self.nrows, self.ncols, self.nnz() + other.nnz());
        for col in 0..self.ncols {
            let mut lhs = self.iter_col(col).peekable();
            let mut rhs = other.iter_col(col).peekable();
            loop {
                match (lhs.peek().copied(), rhs.peek().copied()) {
                    (Some((i, a)), Some((j, b))) if i == j => {
                        out.push_nonzero(i, a + b);
                        lhs.next();
                        rhs.next();
                    }
                    (Some((i, _)), Some((j, b))) if j < i => {
                        out.push_nonzero(j, b);
                        rhs.next();
                    }
                    (Some((i, a)), _) => {
                        out.push_nonzero(i, a);
                        lhs.next();
                    }
                    (None, Some((j, b))) => {
                        out.push_nonzero(j, b);
                        rhs.next();
                    }
                    (None, None) => break,
                }
            }
            out.close_col();
        }
        out
    }

    /// Returns `alpha * self`, dropping products that are exactly zero.
    pub fn scale(&self, alpha: f64) -> CscMatrix {
        let mut out = Self::with_capacity(self.nrows, self.ncols, self.nnz());
        for col in 0..self.ncols {
            for (row, value) in self.iter_col(col) {
                out.push_nonzero(row, alpha * value);
            }
            out.close_col();
        }
        out
    }

    /// Matrix-vector product `self * x`.
    ///
    /// # Panics
    /// If `x.len() != self.ncols`.
    pub fn matvec(&self, x: &[f64]) -> Vec<f64> {
        assert_eq!(x.len(), self.ncols, "vector length differs from ncols");
        let mut y = vec![0.0; self.nrows];
        for (col, &xj) in x.iter().enumerate() {
            for (row, value) in self.iter_col(col) {
                y[row] += value * xj;
            }
        }
        y
    }

    /// Dense copy as a vector of rows.
    pub fn to_dense(&self) -> Vec<Vec<f64>> {
        let mut dense = vec![vec![0.0; self.ncols]; self.nrows];
        #[allow(clippy::needless_range_loop)] // `row` is only known inside the inner loop.
        for col in 0..self.ncols {
            for (row, value) in self.iter_col(col) {
                dense[row][col] = value;
            }
        }
        dense
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample() -> CscMatrix {
        // [1 0 2]
        // [0 3 0]
        // [4 0 5]
        CscMatrix::from_triplets(
            3,
            3,
            &[
                (2, 2, 5.0),
                (2, 0, 4.0),
                (0, 0, 1.0),
                (1, 1, 3.0),
                (0, 2, 2.0),
            ],
        )
    }

    #[test]
    fn triplets_are_sorted_into_csc() {
        let m = sample();
        assert_eq!(m.col_ptr, [0, 2, 3, 5]);
        assert_eq!(m.row_idx, [0, 2, 1, 0, 2]);
        assert_eq!(m.values, [1.0, 4.0, 3.0, 2.0, 5.0]);
        assert_eq!(m.nnz(), 5);
        assert_eq!(m.iter_col(2).collect::<Vec<_>>(), [(0, 2.0), (2, 5.0)]);
    }

    #[test]
    fn duplicates_are_summed_and_zeros_dropped() {
        let m = CscMatrix::from_triplets(
            2,
            2,
            &[
                (1, 0, 1.0),
                (0, 0, 2.0),
                (1, 0, 2.5),
                (0, 1, 7.0),
                (0, 1, -7.0),
                (1, 1, 0.0),
            ],
        );
        assert_eq!(m.col_ptr, [0, 2, 2]);
        assert_eq!(m.row_idx, [0, 1]);
        assert_eq!(m.values, [2.0, 3.5]);
    }

    #[test]
    fn get_finds_stored_and_missing_entries() {
        let m = sample();
        assert_eq!(m.get(2, 0), 4.0);
        assert_eq!(m.get(1, 0), 0.0);
        assert_eq!(m.get(1, 1), 3.0);
    }

    #[test]
    fn add_merges_and_drops_cancellation() {
        let other =
            CscMatrix::from_triplets(3, 3, &[(1, 0, 9.0), (2, 0, -4.0), (0, 1, 1.0), (2, 2, 1.0)]);
        let sum = sample().add(&other);
        assert_eq!(
            sum.to_dense(),
            [[1.0, 1.0, 2.0], [9.0, 3.0, 0.0], [0.0, 0.0, 6.0]]
        );
        assert_eq!(sum.nnz(), 6);
        assert_eq!(sum, other.add(&sample()));
        assert_eq!(sample().add(&CscMatrix::zeros(3, 3)), sample());
        assert_eq!(sample().add(&sample().scale(-1.0)), CscMatrix::zeros(3, 3));
    }

    #[test]
    fn scale_and_matvec() {
        let m = sample();
        assert_eq!(m.scale(2.0).values, [2.0, 8.0, 6.0, 4.0, 10.0]);
        assert_eq!(m.scale(0.0), CscMatrix::zeros(3, 3));
        assert_eq!(m.matvec(&[1.0, 2.0, 3.0]), [7.0, 6.0, 19.0]);
    }

    #[test]
    fn rectangular_and_empty_matrices() {
        let m = CscMatrix::from_triplets(2, 3, &[(1, 2, 4.0)]);
        assert_eq!(m.matvec(&[1.0, 1.0, 0.5]), [0.0, 2.0]);
        assert_eq!(m.to_dense(), [[0.0, 0.0, 0.0], [0.0, 0.0, 4.0]]);
        assert_eq!(CscMatrix::from_triplets(0, 0, &[]), CscMatrix::zeros(0, 0));
        assert_eq!(CscMatrix::zeros(2, 3).col_ptr, [0; 4]);
    }

    #[test]
    #[should_panic(expected = "out of bounds")]
    fn out_of_bounds_triplet_panics() {
        CscMatrix::from_triplets(2, 2, &[(2, 0, 1.0)]);
    }

    #[test]
    #[should_panic(expected = "dimensions differ")]
    fn add_rejects_mismatched_dimensions() {
        sample().add(&CscMatrix::zeros(3, 2));
    }
}
