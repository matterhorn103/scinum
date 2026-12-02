//! Casting methods and trait implementations for [`SciDecimal`].

use std::cmp::Ordering;

use bigdecimal::BigDecimal;
use num_traits::{FromPrimitive, NumCast, ToPrimitive};
use rust_decimal::Decimal;

use crate::{
    RoundingMode,
    scicast::{CheckedSciCast, SciCast},
};

use super::Dec128;

#[cfg(feature = "float")]
use crate::{SciFloat, SciNum};

// No-op casting from integers

macro_rules! impl_from_int {
    ($T:ty) => {
        impl<const UNCERTAIN: bool> From<$T> for Dec128<UNCERTAIN> {
            fn from(t: $T) -> Self {
                Self::new_exact(t.into(), 0)
            }
        }
    };
}

impl_from_int!(i8);
impl_from_int!(i16);
impl_from_int!(i32);
impl_from_int!(u8);
impl_from_int!(u16);
impl_from_int!(u32);

// Casting to SciDecimal from other types with SciCast

impl<const UNCERTAIN: bool> SciCast<Dec128<UNCERTAIN>> for f64 {
    fn cast(self) -> Dec128<UNCERTAIN> {
        lexical::to_string(self)
            .parse()
            .expect("All possible f64 values are representable as a SciDecimal")
    }
}

#[cfg(feature = "float")]
impl SciCast<Dec128<true>> for SciFloat {
    fn cast(self) -> Dec128<true> {
        let exact: Dec128<true> = self.number().cast();
        exact.with_uncertainty(self.uncertainty().cast())
    }
}

impl<const UNCERTAIN: bool> SciCast<Dec128<UNCERTAIN>> for BigDecimal {
    // BigDecimal has:
    // - up to 2^63 digits of precision (more than SciDecimal)
    // - i64 exponent and corresponding range (bigger than SciDecimal)
    // - no -0, no inf, no NaN

    fn cast(self) -> Dec128<UNCERTAIN> {
        self.to_scientific_notation()
            .parse()
            .expect("We can assume BigDecimal formats numbers correctly")
    }
}

impl<const UNCERTAIN: bool> SciCast<Dec128<UNCERTAIN>> for Decimal {
    // Decimal has:
    // - up to 28 digits of precision (more than SciDecimal)
    // - an exponent range of 28 (much smaller than SciDecimal)
    // - no -0, no inf, no NaN

    fn cast(self) -> Dec128<UNCERTAIN> {
        let mut exponent = -(self.scale() as i16);
        let signed_significand = self.mantissa();
        let negative = signed_significand.is_negative();
        let significand = signed_significand.unsigned_abs();
        let narrowed_significand: u64 = match significand.try_into() {
            Ok(narrowed) => narrowed,
            Err(_) => {
                let excess_places = 64 - significand.leading_zeros();
                exponent += excess_places as i16;
                (significand >> excess_places) as u64
            }
        };
        let unrounded = Dec128 {
            uncertainty: 0,
            uncertainty_scale: 0,
            flags: negative as u8,
            exponent,
            significand: narrowed_significand,
        };
        if unrounded.sf() > 16 {
            unrounded.round_sf(16, RoundingMode::HalfEven)
        } else {
            unrounded
        }
    }
}

// Casting to other types from SciDecimal with SciCast

impl<const UNCERTAIN: bool> SciCast<f64> for Dec128<UNCERTAIN> {
    fn cast(self) -> f64 {
        if self.is_nan() {
            f64::NAN
        } else if self.nonfinite_bit() {
            if self.sign_bit() {
                f64::NEG_INFINITY
            } else {
                f64::INFINITY
            }
        } else if self > f64::MAX.cast() {
            f64::INFINITY
        } else if self < f64::MIN.cast() {
            f64::NEG_INFINITY
        } else if self.abs() < f64::MIN_POSITIVE.cast() {
            if self.sign_bit() { -0.0 } else { 0.0 }
        } else {
            // As long as we don't write any uncertainties, string output is according to
            // the IEEE 754 spec and should therefore be correctly understood
            lexical::parse(self.number().to_string())
                .expect("All other possible values should parse correctly to a f64")
        }
    }
}

impl<const UNCERTAIN: bool> CheckedSciCast<BigDecimal> for Dec128<UNCERTAIN> {
    // Can't implement SciCast at all because the max/min values of BigDecimal
    // that +inf/-inf would have to cast to are ridiculous
    //
    // BigDecimal has:
    // - up to 2^63 digits of precision (more than SciDecimal)
    // - i64 exponent and corresponding range (bigger than SciDecimal)
    // - no -0, no inf, no NaN

    fn checked_cast(self) -> Option<BigDecimal> {
        if self.is_nan() {
            None
        } else if self.nonfinite_bit() {
            None
        } else {
            Some(
                self.to_string()
                    .parse()
                    .expect("All other values should be representable by BigDecimal"),
            )
        }
    }
}

impl<const UNCERTAIN: bool> SciCast<Decimal> for Dec128<UNCERTAIN> {
    // Decimal has:
    // - up to 28 digits of precision (more than SciDecimal)
    // - an exponent range of 28 (much smaller than SciDecimal)
    // - no -0, no inf, no NaN

    fn cast(self) -> Decimal {
        if self.is_nan() {
            Decimal::ZERO
        } else if self > Decimal::MAX.cast() {
            // Includes inf
            // Saturate to highest possible value
            Decimal::MAX
        } else if self < Decimal::MIN.cast() {
            // Includes -inf
            // Saturate to lowest possible value
            Decimal::MIN
        } else {
            Decimal::from_scientific_lossy(&self.number().to_scientific_string())
                .expect("All other values should be representable by rust_decimal::Decimal")
        }
    }
}

impl<const UNCERTAIN: bool> CheckedSciCast<Decimal> for Dec128<UNCERTAIN> {
    fn checked_cast(self) -> Option<Decimal> {
        if self.is_nan() {
            None
        } else if self > Decimal::MAX.cast() {
            // Includes inf
            None
        } else if self < Decimal::MIN.cast() {
            // Includes -inf
            None
        } else {
            Some(
                Decimal::from_scientific_lossy(&self.number().to_scientific_string())
                    .expect("All other values should be representable by rust_decimal::Decimal"),
            )
        }
    }
}

// num_traits casting traits

impl<const UNCERTAIN: bool> FromPrimitive for Dec128<UNCERTAIN> {
    #[inline]
    fn from_i64(n: i64) -> Option<Self> {
        if n > Self::MAX_SIGNIFICAND_SIGNED {
            None
        } else {
            Some(Self::new_exact(n, 0))
        }
    }

    #[inline]
    fn from_u64(n: u64) -> Option<Self> {
        if n > Self::MAX_SIGNIFICAND {
            None
        } else {
            Some(Self::new_exact(n as i64, 0))
        }
    }

    fn from_f64(n: f64) -> Option<Self> {
        Some(n.cast())
    }
}

impl<const UNCERTAIN: bool> ToPrimitive for Dec128<UNCERTAIN> {
    fn to_i64(&self) -> Option<i64> {
        if self.is_infinite() {
            return None;
        }
        match self.precision().cmp(&0) {
            Ordering::Less => {
                // Significand is guaranteed to not be larger than 10^16 - 1 and
                // therefore so is the resulting number
                Some(
                    self.round_precision(0, RoundingMode::HalfUp)
                        .signed_significand(),
                )
            }
            Ordering::Equal => Some(self.signed_significand()),
            Ordering::Greater => self
                .signed_significand()
                .checked_mul(10_i64.pow(self.exponent() as u32)),
        }
    }

    #[inline]
    fn to_u64(&self) -> Option<u64> {
        if self.sign_bit() {
            if self.is_zero() {
                return Some(0);
            } else {
                return None;
            }
        }
        self.to_i64().map(|n| n as u64)
    }
}

impl<const UNCERTAIN: bool> NumCast for Dec128<UNCERTAIN> {
    fn from<T: ToPrimitive>(n: T) -> Option<Self> {
        if let Some(f) = n.to_f64() {
            Self::from_f64(f)
        } else if let Some(i) = n.to_i64() {
            Self::from_i64(i)
        } else {
            Self::from_u64(n.to_u64()?)
        }
    }
}

#[cfg(test)]
mod tests {
    use std::str::FromStr;

    use rust_decimal_macros::dec;

    use crate::scicast::SciCastFrom;

    use super::*;

    type Dec = Dec128<true>;

    #[test]
    fn cast_f64() {
        // Special values first
        assert_eq!(f64::cast_from(Dec::ZERO), 0_f64);
        assert_eq!(f64::cast_from(Dec::NEG_ZERO), -0_f64);
        assert_eq!(f64::cast_from(Dec::INFINITY), f64::INFINITY);
        assert_eq!(f64::cast_from(Dec::NEG_INFINITY), f64::NEG_INFINITY);
        assert!(f64::cast_from(Dec::NAN).is_nan());
        // Binary floats may not always have the same string representation as
        // the original due to its inherent limitations as a format, but the
        // result of the cast should be identical to the f64 obtained either via
        // a literal or via string parsing in any case
        let test_cases = [
            ("2.5e5", 2.5e5_f64),
            ("-2.5e5", -2.5e5_f64),
            ("4", 4_f64),
            ("-3", -3_f64),
            ("30e3", 30e3_f64),
            ("30000", 30000_f64),
            ("0.456", 0.456_f64),
            ("-0.456", -0.456_f64),
            ("12.3456", 12.3456_f64),
            ("-12.3456", -12.3456_f64),
        ];
        for (s, f) in test_cases {
            assert_eq!(
                f64::cast_from(Dec::from_str(s).unwrap()),
                f64::from_str(s).unwrap()
            );
            assert_eq!(f64::cast_from(Dec::from_str(s).unwrap()), f);
        }
        // Check that uncertainty doesn't hinder casting
        let d = Dec::new_uncertain(123456, 789, -4);
        assert_eq!(f64::cast_from(d), 12.3456_f64);
    }

    #[test]
    fn cast_from_f64() {
        assert_eq!(Dec::cast_from(2.5e5_f64), Dec::new_exact(25, 4));
        assert_eq!(
            Dec::cast_from(f64::MIN_POSITIVE),
            Dec::from_str("2.225073858507201e-308").unwrap()
        )
    }
}
/*

    #[test]
    fn cast_decimal() {
        let n1 = SciDecimal::new_with_uncertainty(20, 2, 0);
        assert_eq!(Decimal::cast_from(n1), dec!(20));
        let n2 = sci!(2.5e5);
        assert_eq!(Decimal::cast_from(n2), dec!(2.5e5));
    }

    #[test]
    fn checked_cast_decimal_fails() {
        let n = SciDecimal::new_with_uncertainty(20, 2, 40);
        assert!(Decimal::checked_cast_from(n).is_none());
    }

    #[test]
    fn cast_from_decimal() {
        let n = sci!(20);
        assert_eq!(n.number(), SciDecimal::new(20, 0));
        assert_eq!(n.number(), sci!(20));
        assert_eq!(n.uncertainty(), SciDecimal::new(0, 0));
        assert_eq!(n.uncertainty(), SciDecimal::ZERO);
    }
}
*/
