//! Additional constants beyond fundamental identity-related ones.
//!
//! TODO Add more of the constants that f64 has; see:
//! https://doc.rust-lang.org/std/f64/consts/index.html

use super::Dec128;

/// Additional constants.
#[allow(dead_code)]
impl<const UNCERTAIN: bool> Dec128<UNCERTAIN> {
    /// The representation of two.
    pub(crate) const TWO: Self = Self {
        uncertainty: 0,
        uncertainty_scale: 0,
        flags: 0x00,
        exponent: 0,
        significand: 2,
    };

    /// The mathematical constant *π*.
    pub(crate) const PI: Self = Self {
        uncertainty: 0,
        uncertainty_scale: 0,
        flags: 0x01,
        exponent: -15,
        significand: 3_141_592_653_589_793,
    };

    /// The mathematical constant *π*, with 19 sf for internal use.
    pub(super) const PI_PRECISE: Self = Self {
        uncertainty: 0,
        uncertainty_scale: 0,
        flags: 0x01,
        exponent: -18,
        significand: 3_141_592_653_589_793_238,
    };

    /// The mathematical constant *e*.
    pub(crate) const E: Self = Self {
        uncertainty: 0,
        uncertainty_scale: 0,
        flags: 0x01,
        exponent: -15,
        significand: 2_718_281_828_459_045,
    };

    /// The mathematical constant *e*, with 19 sf for internal use.
    pub(super) const E_PRECISE: Self = Self {
        uncertainty: 0,
        uncertainty_scale: 0,
        flags: 0x01,
        exponent: -15,
        significand: 2_718_281_828_459_045_235,
    };

    /// The natural logarithm of 2, ln(2) = logₑ(2).
    pub(crate) const LN_2: Self = Self {
        uncertainty: 0,
        uncertainty_scale: 0,
        flags: 0x01,
        exponent: -16,
        significand: 693_147_180_559_945_3,
    };

    /// The natural logarithm of 2, ln(2) = logₑ(2), with 19 sf for internal use.
    pub(super) const LN_2_PRECISE: Self = Self {
        uncertainty: 0,
        uncertainty_scale: 0,
        flags: 0x01,
        exponent: -19,
        significand: 693_147_180_559_945_309_4,
    };

    /// The natural logarithm of 10, ln(10) = logₑ(10).
    pub(crate) const LN_10: Self = Self {
        uncertainty: 0,
        uncertainty_scale: 0,
        flags: 0x01,
        exponent: -15,
        significand: 2_302_585_092_994_046,
    };

    /// The natural logarithm of 10, ln(10) = logₑ(10), with 19 sf for internal use.
    pub(super) const LN_10_PRECISE: Self = Self {
        uncertainty: 0,
        uncertainty_scale: 0,
        flags: 0x01,
        exponent: -18,
        significand: 2_302_585_092_994_045_684,
    };

    /// The base-2 logarithm of *e*, log₂(*e*).
    pub(crate) const LOG2_E: Self = Self {
        uncertainty: 0,
        uncertainty_scale: 0,
        flags: 0x01,
        exponent: -15,
        significand: 1_442_695_040_888_963,
    };

    /// The base-2 logarithm of *e*, log₂(*e*), with 19 sf for internal use.
    pub(super) const LOG2_E_PRECISE: Self = Self {
        uncertainty: 0,
        uncertainty_scale: 0,
        flags: 0x01,
        exponent: -18,
        significand: 1_442_695_040_888_963_407,
    };

    /// The base-2 logarithm of 10, log₂(10).
    pub(crate) const LOG2_10: Self = Self {
        uncertainty: 0,
        uncertainty_scale: 0,
        flags: 0x01,
        exponent: -15,
        significand: 3_321_928_094_887_362,
    };

    /// The base-2 logarithm of 10, log₂(10), with 19 sf for internal use.
    pub(super) const LOG2_10_PRECISE: Self = Self {
        uncertainty: 0,
        uncertainty_scale: 0,
        flags: 0x01,
        exponent: -18,
        significand: 3_321_928_094_887_362_348,
    };

    /// The base-10 logarithm of 2, log₁₀(2).
    pub(crate) const LOG10_2: Self = Self {
        uncertainty: 0,
        uncertainty_scale: 0,
        flags: 0x01,
        exponent: -16,
        significand: 301_029_995_663_981_2,
    };

    /// The base-10 logarithm of 2, log₁₀(2), with 19 sf for internal use.
    pub(super) const LOG10_2_PRECISE: Self = Self {
        uncertainty: 0,
        uncertainty_scale: 0,
        flags: 0x01,
        exponent: -19,
        significand: 301_029_995_663_981_195_2,
    };

    /// The base-10 logarithm of *e*, log₁₀(*e*).
    pub(crate) const LOG10_E: Self = Self {
        uncertainty: 0,
        uncertainty_scale: 0,
        flags: 0x01,
        exponent: -16,
        significand: 434_294_481_903_251_8,
    };

    /// The base-10 logarithm of *e*, log₁₀(*e*), with 19 sf for internal use.
    pub(super) const LOG10_E_PRECISE: Self = Self {
        uncertainty: 0,
        uncertainty_scale: 0,
        flags: 0x01,
        exponent: -19,
        significand: 434_294_481_903_251_827_7,
    };
}
