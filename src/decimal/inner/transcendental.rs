//! Implementations of transcendental functions.

use crate::{
    SciNum,
    scicast::{SciCast, SciCastFrom},
};

use super::Dec128;

/// Transcendental functions.
#[expect(unused_variables)] // TODO Remove once all methods are implemented
impl<const UNCERTAIN: bool> Dec128<UNCERTAIN> {
    pub(crate) fn exp(self) -> Self {
        let exact = Dec128::E_PRECISE.powf(self.number());
        if !UNCERTAIN | self.is_exact() {
            exact.into_generic()
        } else {
            // For C = a e^bA, σ_c = |C|×|b × σ_A|
            // If a = b = 1,   σ_c = |C|×|σ_A|
            let uncertainty = exact.number().abs() * self.uncertainty();
            exact.with_uncertainty(uncertainty).into_generic()
        }
    }

    pub(crate) fn exp2(self) -> Self {
        let exact = Dec128::TWO.powf(self.number());
        if !UNCERTAIN | self.is_exact() {
            exact.into_generic()
        } else {
            // For C = a^bA,    σ_c = |C|×|b × ln(a) × σ_A|
            // If a = 2, b = 1, σ_c = |C|×|ln(2) × σ_A|
            let uncertainty = exact.number().abs() * Dec128::LN_2_PRECISE * self.uncertainty();
            exact.with_uncertainty(uncertainty).into_generic()
        }
    }

    // For logarithms, take advantage of logₐx = log₂x/log₂a = log₁₀x/log₁₀a
    // as for the binary integer significand, log₂ will be efficient, but for
    // the base 10 exponent log₁₀ is ideal, and for the common bases we have
    // precomputed values for the divisors as associated constants
    // Thus, as log(xy) = log(x) + log(y),
    // we can calculate the result with base a as:
    //       logₐ(m⋅10^n) = log₂(m⋅10^n) / log₂(a)
    // and since
    //       log₂(m⋅10^n) = log₂(m) + log₂(10^n)
    //                    = log₂(m) + (n⋅log₂(10))
    // then
    //       logₐ(m⋅10^n) = (log₂(m)/log₂(a)) + ((n⋅log₂(10)) / log₂(a))
    //
    // Increase the precision of m by multiplying it by 2^k (where k is the number
    // of trailing zeros):
    //            log₂(m) = log₂(m⋅2^k/2^k)
    //                    = log₂(m⋅2^k) - log₂(2^k)
    //                    = log₂(m⋅2^k) - k
    // therefore
    //       logₐ(m⋅10^n) = ((log₂(m⋅2^k) - k)/log₂(a)) + ((n⋅log₂(10))/log₂(a))
    // But that doesn't improve the precision of log(m) because the fractional
    // part remains identical...

    pub(crate) fn log(self, base: Self) -> Self {
        todo!()
    }

    pub(crate) fn log2(self) -> Self {
        todo!()
    }

    pub(crate) fn ln(self) -> Self {
        if !self.is_finite() {
            todo!("Special values are not yet handled correctly by this method!")
        }
        let number =
            rust_decimal::MathematicalOps::ln(&rust_decimal::Decimal::cast_from(self.number()));
        if !UNCERTAIN | self.is_exact() {
            number.cast()
        } else {
            let uncertainty = self.relative_uncertainty().abs();
            <rust_decimal::Decimal as SciCast<Dec128<true>>>::cast(number)
                .with_uncertainty(uncertainty)
                .into_generic()
        }
    }

    pub(crate) fn log10(self) -> Self {
        if !self.is_finite() {
            todo!("Special values are not yet handled correctly by this method!")
        }
        let number =
            rust_decimal::MathematicalOps::log10(&rust_decimal::Decimal::cast_from(self.number()));
        if !UNCERTAIN | self.is_exact() {
            number.cast()
        } else {
            let uncertainty = (rust_decimal::Decimal::cast_from(self.uncertainty())
                / (rust_decimal::MathematicalOps::ln(&rust_decimal::Decimal::TEN)
                    * rust_decimal::Decimal::cast_from(self.number())))
            .abs();
            <rust_decimal::Decimal as SciCast<Dec128<true>>>::cast(number)
                .with_uncertainty(uncertainty.cast())
                .into_generic()
        }
    }

    pub(crate) fn hypot(self, other: Self) -> Self {
        todo!()
    }

    pub(crate) fn sin(self) -> Self {
        todo!()
    }

    pub(crate) fn cos(self) -> Self {
        todo!()
    }

    pub(crate) fn tan(self) -> Self {
        todo!()
    }

    pub(crate) fn asin(self) -> Self {
        todo!()
    }

    pub(crate) fn acos(self) -> Self {
        todo!()
    }

    pub(crate) fn atan(self) -> Self {
        todo!()
    }

    pub(crate) fn atan2(self, other: Self) -> Self {
        todo!()
    }

    pub(crate) fn sin_cos(self) -> (Self, Self) {
        todo!()
    }

    pub(crate) fn exp_m1(self) -> Self {
        todo!()
    }

    pub(crate) fn ln_1p(self) -> Self {
        todo!()
    }

    pub(crate) fn sinh(self) -> Self {
        todo!()
    }

    pub(crate) fn cosh(self) -> Self {
        todo!()
    }

    pub(crate) fn tanh(self) -> Self {
        todo!()
    }

    pub(crate) fn asinh(self) -> Self {
        todo!()
    }

    pub(crate) fn acosh(self) -> Self {
        todo!()
    }

    pub(crate) fn atanh(self) -> Self {
        todo!()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    //#[test]
    //fn is_nan() {
    //    // As much as anything it's important to test that the method precedence rules
    //    // work as expected and we don't just get recursion
    //    // See https://doc.rust-lang.org/stable/book/ch20-02-advanced-traits.html#disambiguating-between-identically-named-methods
    //    let n = Dec128::NAN;
    //    assert!(n.is_nan()); // Should invoke the direct implementation
    //    assert!(Float::is_nan(n)); // Shouldn't encounter recursion
    //}
}
/*

    #[test]
    fn natural_log() {
        let n1 = SciDecimal::new_with_uncertainty(20, 2, 0);
        let n2 = SciDecimal::new_with_uncertainty(30, 5, 0);
        let ratio = n1 / n2;
        let result = ratio.ln();
        assert_eq!(
            rust_decimal::Decimal::cast_from(result.uncertainty()).round_dp(5),
            rust_decimal_macros::dec!(0.194365063161).round_dp(5)
        );
    }

    #[test]
    fn log_base10() {
        let n1 = SciDecimal::new_with_uncertainty(20, 2, 0);
        let n2 = SciDecimal::new_with_uncertainty(30, 5, 0);
        let ratio = n1 / n2;
        let result = ratio.log10();
        assert_eq!(
            rust_decimal::Decimal::cast_from(result.uncertainty()).round_dp(5),
            rust_decimal_macros::dec!(0.08441167440582).round_dp(5)
        );
    }

    #[test]
    fn exponential() {
        let n1 = SciDecimal::new_with_uncertainty(20, 2, 0);
        let n2 = SciDecimal::new_with_uncertainty(30, 5, 0);
        let ratio = n1 / n2;
        let result = ratio.exp();
        assert_eq!(
            rust_decimal::Decimal::cast_from(result.uncertainty()).round_dp(5),
            rust_decimal_macros::dec!(0.25238096660761).round_dp(5)
        );
    }
}
*/
