//! Minimal double-precision complex arithmetic.

use std::fmt;
use std::ops::{Add, AddAssign, Div, DivAssign, Mul, MulAssign, Neg, Sub, SubAssign};

/// Complex number with `f64` real and imaginary parts.
#[derive(Copy, Clone, Debug, Default, PartialEq)]
pub struct Complex64 {
    pub re: f64,
    pub im: f64,
}

impl Complex64 {
    pub const ZERO: Self = Self::new(0.0, 0.0);
    pub const ONE: Self = Self::new(1.0, 0.0);

    #[inline]
    pub const fn new(re: f64, im: f64) -> Self {
        Self { re, im }
    }

    #[inline]
    pub const fn from_real(re: f64) -> Self {
        Self { re, im: 0.0 }
    }

    /// Complex conjugate.
    #[inline]
    pub const fn conj(self) -> Self {
        Self {
            re: self.re,
            im: -self.im,
        }
    }

    /// Squared modulus. May overflow or underflow for extreme magnitudes; see [`Self::norm`].
    #[inline]
    pub fn norm_sqr(self) -> f64 {
        self.re * self.re + self.im * self.im
    }

    /// Modulus, computed without intermediate overflow.
    #[inline]
    pub fn norm(self) -> f64 {
        self.re.hypot(self.im)
    }

    /// Reciprocal, with the scaling of the division. The reciprocal of zero is not finite.
    #[inline]
    pub fn inv(self) -> Self {
        Self::ONE / self
    }

    /// Whether both parts are finite.
    #[inline]
    pub fn is_finite(self) -> bool {
        self.re.is_finite() && self.im.is_finite()
    }

    /// Power of two that moves an operand of a division away from the limits of the `f64`
    /// range, where sums overflow or lose digits as subnormals; 1 for ordinary magnitudes.
    #[inline]
    fn prescale(self) -> f64 {
        // The ratio of any two factors is also representable.
        const DOWN: f64 = 1.0 / (1u64 << 60) as f64;
        const UP: f64 = (1u128 << 110) as f64;
        let max = self.re.abs().max(self.im.abs());
        if max > 1e300 {
            DOWN
        } else if max < 1e-290 {
            UP
        } else {
            1.0
        }
    }

    /// Smith's formula without scaling.
    #[inline]
    fn div_smith(self, rhs: Self) -> Self {
        let (a, b) = (self.re, self.im);
        let (c, d) = (rhs.re, rhs.im);
        if c.abs() >= d.abs() {
            let r = d / c;
            let den = c + d * r;
            Self::new((a + b * r) / den, (b - a * r) / den)
        } else {
            let r = c / d;
            let den = c * r + d;
            Self::new((a * r + b) / den, (b * r - a) / den)
        }
    }
}

impl Add for Complex64 {
    type Output = Self;
    #[inline]
    fn add(self, rhs: Self) -> Self {
        Self::new(self.re + rhs.re, self.im + rhs.im)
    }
}

impl Sub for Complex64 {
    type Output = Self;
    #[inline]
    fn sub(self, rhs: Self) -> Self {
        Self::new(self.re - rhs.re, self.im - rhs.im)
    }
}

impl Mul for Complex64 {
    type Output = Self;
    #[inline]
    fn mul(self, rhs: Self) -> Self {
        Self::new(
            self.re * rhs.re - self.im * rhs.im,
            self.re * rhs.im + self.im * rhs.re,
        )
    }
}

impl Div for Complex64 {
    type Output = Self;
    /// Smith's division: `|rhs|^2` is never formed. Operands of extreme magnitude are scaled by
    /// powers of two first, each by its own, because a common factor that rescues one operand
    /// can push the other out of range.
    #[inline]
    fn div(self, rhs: Self) -> Self {
        let (m, n) = (self.prescale(), rhs.prescale());
        if m == 1.0 && n == 1.0 {
            self.div_smith(rhs)
        } else {
            (self * m).div_smith(rhs * n) * (n / m)
        }
    }
}

impl Mul<f64> for Complex64 {
    type Output = Self;
    #[inline]
    fn mul(self, rhs: f64) -> Self {
        Self::new(self.re * rhs, self.im * rhs)
    }
}

impl Mul<Complex64> for f64 {
    type Output = Complex64;
    #[inline]
    fn mul(self, rhs: Complex64) -> Complex64 {
        rhs * self
    }
}

impl Neg for Complex64 {
    type Output = Self;
    #[inline]
    fn neg(self) -> Self {
        Self::new(-self.re, -self.im)
    }
}

impl AddAssign for Complex64 {
    #[inline]
    fn add_assign(&mut self, rhs: Self) {
        *self = *self + rhs;
    }
}

impl SubAssign for Complex64 {
    #[inline]
    fn sub_assign(&mut self, rhs: Self) {
        *self = *self - rhs;
    }
}

impl MulAssign for Complex64 {
    #[inline]
    fn mul_assign(&mut self, rhs: Self) {
        *self = *self * rhs;
    }
}

impl DivAssign for Complex64 {
    #[inline]
    fn div_assign(&mut self, rhs: Self) {
        *self = *self / rhs;
    }
}

impl fmt::Display for Complex64 {
    /// Formats as `re+imi`, honouring a requested precision (e.g. `{:.3}`).
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match f.precision() {
            Some(p) => write!(f, "{:.*}{:+.*}i", p, self.re, p, self.im),
            None => write!(f, "{}{:+}i", self.re, self.im),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_close(a: Complex64, b: Complex64, rel: f64) {
        assert!((a - b).norm() <= rel * b.norm(), "{a} != {b}");
    }

    #[test]
    fn basic_arithmetic() {
        let a = Complex64::new(1.0, 2.0);
        let b = Complex64::new(3.0, -4.0);
        assert_eq!(a + b, Complex64::new(4.0, -2.0));
        assert_eq!(a - b, Complex64::new(-2.0, 6.0));
        assert_eq!(a * b, Complex64::new(11.0, 2.0));
        assert_close(a / b, Complex64::new(-0.2, 0.4), 1e-15);
        assert_eq!(-a, Complex64::new(-1.0, -2.0));
        assert_eq!(a * 2.0, Complex64::new(2.0, 4.0));
        assert_eq!(2.0 * a, a * 2.0);
        assert_eq!(a.conj(), Complex64::new(1.0, -2.0));
        assert_eq!(b.norm_sqr(), 25.0);
        assert_eq!(b.norm(), 5.0);
        assert_eq!(Complex64::from_real(1.0), Complex64::ONE);
        assert_eq!(Complex64::default(), Complex64::ZERO);
    }

    #[test]
    fn assign_operators_match_binary_operators() {
        let a = Complex64::new(1.5, -2.5);
        let b = Complex64::new(-0.5, 3.0);
        let mut x = a;
        x += b;
        assert_eq!(x, a + b);
        x = a;
        x -= b;
        assert_eq!(x, a - b);
        x = a;
        x *= b;
        assert_eq!(x, a * b);
        x = a;
        x /= b;
        assert_eq!(x, a / b);
    }

    #[test]
    fn division_covers_both_smith_branches() {
        let a = Complex64::new(0.7, -1.3);
        for b in [
            Complex64::new(5.0, 0.25),
            Complex64::new(0.25, -5.0),
            Complex64::new(-3.0, 3.0),
            Complex64::new(0.0, 2.0),
            Complex64::new(-2.0, 0.0),
        ] {
            assert_close(a / b * b, a, 1e-15);
            assert_close(b.inv() * b, Complex64::ONE, 1e-15);
            assert_close(a * b.inv(), a / b, 1e-15);
        }
    }

    #[test]
    fn division_and_norm_survive_extreme_magnitudes() {
        for s in [1e200, 1e-200, 1e300, 1e-300] {
            // norm_sqr would overflow or underflow at these scales.
            for z in [
                Complex64::new(3.0 * s, 4.0 * s),
                Complex64::new(4.0 * s, 3.0 * s),
            ] {
                assert!((z.norm() / (5.0 * s) - 1.0).abs() < 1e-15);
                assert_close(z / z, Complex64::ONE, 1e-15);
                assert_close(z.inv() * z, Complex64::ONE, 1e-15);
            }
        }
        let q = Complex64::new(1e-18, 1e12) / Complex64::new(1e12, 1e-18);
        assert_close(q, Complex64::new(2e-30, 1.0), 1e-15);
    }

    #[test]
    fn reciprocal_of_zero_is_not_finite() {
        assert!(!Complex64::ZERO.inv().norm().is_finite());
    }

    #[test]
    fn display() {
        assert_eq!(Complex64::new(1.5, -2.0).to_string(), "1.5-2i");
        assert_eq!(format!("{:.2}", Complex64::new(1.0, 2.0)), "1.00+2.00i");
    }

    #[test]
    fn division_at_the_limits_of_the_range() {
        let z = Complex64::new(1e308, 1e308);
        assert_close(z / z, Complex64::ONE, 1e-15);
        assert_close(
            z / Complex64::new(2.0, 2.0),
            Complex64::new(5e307, 0.0),
            1e-15,
        );
        assert_close(z.inv() * z, Complex64::ONE, 1e-14); // the reciprocal is subnormal

        // Subnormal operands: 1, 2, 3 and 4 units of 2^-1074.
        let ulp = f64::from_bits(1);
        let z = Complex64::new(3.0 * ulp, ulp);
        assert_close(z / z, Complex64::ONE, 1e-15);
        let q = Complex64::new(ulp, 2.0 * ulp) / Complex64::new(3.0 * ulp, 4.0 * ulp);
        assert_close(q, Complex64::new(0.44, 0.08), 1e-15);

        // Finite quotient of a large numerator and a small divisor.
        let q = Complex64::new(1e155, 1e155) / Complex64::new(1e-151, 1e-151);
        assert_close(q, Complex64::new(1e306, 0.0), 1e-15);

        // Only the numerator is subnormal: (3 + i) / (1 + 2i) = 1 - i.
        let s = 1.0 / (1u64 << 60) as f64;
        let q = Complex64::new(3.0 * ulp, ulp) / Complex64::new(s, 2.0 * s);
        assert_close(q, Complex64::new(ulp / s, -ulp / s), 1e-15);
    }
}
