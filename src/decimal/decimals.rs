use num_traits::Zero;

use crate::decimal::Dec128;

/// A decimal floating point number.
///
/// Represents a number of the form _m_ × 10<sup><i>n</i></sup>.
///
/// The design is intended to allow excellent compatibility with other numeric
/// types and provide the precision of 64-bit formats while also propagating
/// uncertainties across arithmetic operations.
/// `Decimal` uses a 64-bit significand in binary integer format (providing
/// 16 decimal digits of precision) and a 16-bit signed exponent with the same
/// range as `i16` (but represented as a 16-bit biased unsigned integer).
/// As such, all values covered by the IEEE 754-2008 `binary64` (i.e. `f64`)
/// and `decimal64` formats are representable.
///
/// Rounding, formatting, and parsing methods are provided with a view to
/// enabling typical scientific calculations.
pub struct Decimal(pub(super) Dec128<false>);

/// Identity-related constants.
impl Decimal {
    /// The maximum supported (unsigned) significand.
    ///
    /// `Decimal` supports up to 16 decimal digits, matching the precision of the
    /// IEEE 754 `decimal64` interchange format.
    pub const MAX_SIGNIFICAND: u64 = Dec128::<false>::MAX_SIGNIFICAND;

    /// The lowest supported signed significand.
    pub const MIN_SIGNIFICAND_SIGNED: i64 = Dec128::<false>::MIN_SIGNIFICAND_SIGNED;

    /// The highest supported signed significand.
    pub const MAX_SIGNIFICAND_SIGNED: i64 = Dec128::<false>::MAX_SIGNIFICAND_SIGNED;

    /// The lowest supported number.
    pub const MIN: Self = Self(Dec128::MIN);

    /// The smallest supported positive number.
    pub const MIN_POSITIVE: Self = Self(Dec128::MIN_POSITIVE);

    /// The highest supported number.
    pub const MAX: Self = Self(Dec128::MAX);

    /// The representation of `NaN`, "not a number".
    pub const NAN: Self = Self(Dec128::NAN);

    /// The representation of positive infinity.
    pub const INFINITY: Self = Self(Dec128::INFINITY);

    /// The representation of negative infinity.
    pub const NEG_INFINITY: Self = Self(Dec128::NEG_INFINITY);

    /// The representation of (positive) zero.
    pub const ZERO: Self = Self(Dec128::ZERO);

    /// The representation of negative zero.
    pub const NEG_ZERO: Self = Self(Dec128::NEG_ZERO);

    /// The representation of one.
    pub const ONE: Self = Self(Dec128::ONE);

    /// The representation of minus one.
    pub const NEG_ONE: Self = Self(Dec128::NEG_ONE);
}

//impl Zero for Decimal {
//    #[inline]
//    fn zero() -> Self {
//        Self::ZERO
//    }
//
//    /// Returns true if the `SciDecimal` is equal to zero, regardless of any
//    /// uncertainty.
//    #[inline]
//    fn is_zero(&self) -> bool {
//        if !self.is_finite() {
//            false
//        } else {
//            self.significand == 0
//        }
//    }
//}

/// A decimal floating point number with an associated uncertainty.
///
/// Represents a number of the form (_m_ ± _u_) × 10<sup><i>n</i></sup>.
///
/// The design is intended to allow excellent compatibility with other numeric
/// types and provide the precision of 64-bit formats while also propagating
/// uncertainties across arithmetic operations.
/// `SciDecimal` uses a 64-bit significand in binary integer format (providing
/// 16 decimal digits of precision) and a 16-bit signed exponent with the same
/// range as `i16` (but represented as a 16-bit biased unsigned integer).
/// As such, all values covered by the IEEE 754-2008 `binary64` (i.e. `f64`)
/// and `decimal64` formats are representable.
///
/// Rounding, formatting, and parsing methods are provided with a view to
/// enabling typical scientific calculations.
pub struct SciDecimal(pub(super) Dec128<true>);

/// Identity-related constants.
impl SciDecimal {
    /// The maximum supported (unsigned) significand.
    ///
    /// `SciDecimal` supports up to 16 decimal digits, matching the precision of the
    /// IEEE 754 `decimal64` interchange format.
    pub const MAX_SIGNIFICAND: u64 = Dec128::<true>::MAX_SIGNIFICAND;

    /// The lowest supported signed significand.
    pub const MIN_SIGNIFICAND_SIGNED: i64 = Dec128::<true>::MIN_SIGNIFICAND_SIGNED;

    /// The highest supported signed significand.
    pub const MAX_SIGNIFICAND_SIGNED: i64 = Dec128::<true>::MAX_SIGNIFICAND_SIGNED;

    /// The lowest supported number.
    pub const MIN: Self = Self(Dec128::MIN);

    /// The smallest supported positive number.
    pub const MIN_POSITIVE: Self = Self(Dec128::MIN_POSITIVE);

    /// The highest supported number.
    pub const MAX: Self = Self(Dec128::MAX);

    /// The representation of `NaN`, "not a number".
    pub const NAN: Self = Self(Dec128::NAN);

    /// The representation of positive infinity.
    pub const INFINITY: Self = Self(Dec128::INFINITY);

    /// The representation of negative infinity.
    pub const NEG_INFINITY: Self = Self(Dec128::NEG_INFINITY);

    /// The representation of (positive) zero.
    pub const ZERO: Self = Self(Dec128::ZERO);

    /// The representation of negative zero.
    pub const NEG_ZERO: Self = Self(Dec128::NEG_ZERO);

    /// The representation of one.
    pub const ONE: Self = Self(Dec128::ONE);

    /// The representation of minus one.
    pub const NEG_ONE: Self = Self(Dec128::NEG_ONE);
}
