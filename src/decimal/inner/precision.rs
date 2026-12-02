//! Methods for precision, figures, and rounding.

use std::{cmp::Ordering, ops::Neg};

use crate::{RoundingMode, rounding::cmp_tie};

use super::Dec128;

impl<const UNCERTAIN: bool> Dec128<UNCERTAIN> {
    /// Returns the scale of the least significant place.
    ///
    /// For example:
    /// - 0.02 returns -2
    /// - 0.020 returns -3
    /// - 2 returns 0
    /// - 200 returns 2 or 1 or 0, depending on the precision of the number
    #[inline]
    pub(crate) fn precision(&self) -> i16 {
        if !self.is_normal() {
            todo!("Special values are not yet handled correctly by this method!")
        }
        self.exponent
    }

    /// Returns the scale of the most significant place.
    ///
    /// This is equivalent to the exponent _n_ of the number when represented with
    /// normalized notation i.e. with 10 > _m_ >= 1.
    ///
    /// For example:
    /// - 0.02 returns -2
    /// - 0.025 returns -2
    /// - 0.020 returns -2
    /// - 2 returns 0
    /// - 321 returns 2
    #[inline]
    pub(crate) fn precision_most_significant_fig(&self) -> i16 {
        if !self.is_normal() {
            todo!("Special values are not yet handled correctly by this method!")
        }
        self.exponent + (i16::from(self.sf()) - 1)
    }

    /// Increases the precision of the number by adding `sf` additional
    /// significant zeros to the significand.
    ///
    /// This is equivalent to decreasing the exponent by `sf`.
    ///
    /// The uncertainty is left unchanged.
    ///
    /// # Panics
    ///
    /// This function panics if the increase would result in `significand`,
    /// `exponent`, or `uncertainty_scale` exceeding their maximum values.
    /// The arithmetic operations used are the strict ones i.e. they panic on
    /// overflow, regardless of whether overflow checks are enabled.
    pub(crate) fn increase_precision(mut self, sf: u8) -> Self {
        if !self.is_finite() {
            todo!("Special values are not yet handled correctly by this method!")
        }
        for _ in 0..sf {
            self.significand = self.significand.strict_mul(10);
            // Check that it's not larger than allowed (16 sf)
            if self.significand > Self::MAX_SIGNIFICAND {
                panic!("Maximum precision (16 sf) exceeded!")
            }
            // Exponent is now too large
            self.exponent = self.exponent.strict_sub(1);
            // Uncertainty is now too small
            if UNCERTAIN {
                if !self.is_exact() {
                    self.uncertainty_scale = self.uncertainty_scale.strict_add(1);
                };
            }
        }
        self
    }

    /// Increases the precision of the number by adding `sf` additional
    /// significant zeros to the significand, without panicking.
    ///
    /// This is equivalent to decreasing the exponent by `sf`.
    ///
    /// The uncertainty is left unchanged.
    pub(crate) fn increase_precision_checked(mut self, sf: u8) -> Option<Self> {
        if !self.is_normal() {
            todo!("Special values are not yet handled correctly by this method!")
        }
        for _ in 0..sf {
            self.significand = self.significand.checked_mul(10)?;
            // Also check that it's not larger than allowed (16 sf)
            if self.significand > Self::MAX_SIGNIFICAND {
                return None;
            }
            // Exponent is now too large
            self.exponent = self.exponent.checked_sub(1)?;
            // Uncertainty is now too small
            if UNCERTAIN {
                if !self.is_exact() {
                    match self.uncertainty_scale.checked_add(1) {
                        Some(s) => self.uncertainty_scale = s,
                        None => {
                            // In the rare case that we can't increase the uncertainty
                            // scale we increase the uncertainty significand instead
                            self.uncertainty = self.uncertainty.checked_mul(10)?;
                        }
                    }
                };
            }
        }
        Some(self)
    }

    /// Increases the precision of the number by adding `sf` additional
    /// significant zeros to the significand, permitting values for the
    /// significand greater than `Self::MAX_SIGNIFICAND` and up to `u64::MAX`.
    ///
    /// This is equivalent to decreasing the exponent by `sf`.
    ///
    /// The uncertainty is left unchanged.
    ///
    /// # Panics
    ///
    /// This function panics if the increase would result in `significand`
    /// exceeding `u64::MAX` or in `exponent` or `uncertainty_scale` exceeding
    /// their maximum values.
    /// The arithmetic operations used are the strict ones i.e. they panic on
    /// overflow, regardless of whether overflow checks are enabled.
    #[allow(unused)]
    pub(crate) fn increase_precision_unbounded(mut self, sf: u8) -> Self {
        if !self.is_normal() {
            todo!("Special values are not yet handled correctly by this method!")
        }
        for _ in 0..sf {
            self.significand = self.significand.strict_mul(10);
            // But explicitly *don't* check if it exceeds 16 sf!
            // Exponent is now too large
            self.exponent = self.exponent.strict_sub(1);
            // Uncertainty is now too small
            if UNCERTAIN {
                if !self.is_exact() {
                    self.uncertainty_scale = self.uncertainty_scale.strict_add(1);
                };
            }
        }
        self
    }

    /// Increases the precision of the number by adding `sf` additional
    /// significant zeros to the significand, without panicking, permitting
    /// values for the significand greater than `Self::MAX_SIGNIFICAND`
    /// and up to `u64::MAX`.
    ///
    /// This is equivalent to decreasing the exponent by `sf`.
    ///
    /// The uncertainty is left unchanged.
    pub(crate) fn increase_precision_unbounded_checked(mut self, sf: u8) -> Option<Self> {
        if !self.is_normal() {
            todo!("Special values are not yet handled correctly by this method!")
        }
        for _ in 0..sf {
            self.significand = self.significand.checked_mul(10)?;
            // But explicitly *don't* check if it exceeds 16 sf!
            // Exponent is now too large
            self.exponent = self.exponent.checked_sub(1)?;
            // Uncertainty is now too small
            if UNCERTAIN {
                if !self.is_exact() {
                    match self.uncertainty_scale.checked_add(1) {
                        Some(s) => self.uncertainty_scale = s,
                        None => {
                            // In the rare case that we can't increase the uncertainty
                            // scale we increase the uncertainty significand instead
                            self.uncertainty = self.uncertainty.checked_mul(10)?;
                        }
                    }
                };
            }
        }
        Some(self)
    }

    #[inline]
    pub(crate) fn dp(&self) -> u16 {
        if !self.is_normal() {
            todo!("Special values are not yet handled correctly by this method!")
        }
        if self.precision() >= 0 {
            0
        } else {
            self.precision().unsigned_abs()
        }
    }

    #[inline]
    pub(crate) fn sf(&self) -> u8 {
        if !self.is_finite() {
            todo!("Special values are not yet handled correctly by this method!")
        }
        if let Some(log) = self.significand.checked_ilog10() {
            log as u8 + 1
        } else {
            0
        }
    }

    #[inline]
    pub(crate) fn round(self) -> Self {
        self.round_precision(0, RoundingMode::HalfUp)
    }

    pub(crate) fn round_precision(self, prec: i16, mode: RoundingMode) -> Self {
        if !self.is_normal() {
            todo!("Special values are not yet handled correctly by this method!")
        }
        if self.exponent == prec {
            return self;
        }
        let mut new = self;
        let current_prec = new.exponent;
        if prec < current_prec {
            // Simply add zeros to fulfil request
            new = new.increase_precision(
                (current_prec - prec)
                    .try_into()
                    .expect("Requested change in precision must be less than 256 places/figures!"),
            );
        } else {
            // Decrease precision while following the specified rounding mode
            let shifted = prec - current_prec; // Places to remove, will be a positive number
            let divisor = 10_u64.pow(shifted as u32);
            let mut new_sig = self.significand / divisor;
            let removed_digits = self.significand % divisor;
            if removed_digits == 0 {
                // No rounding to be done, we only removed significant zeros
            } else {
                match mode {
                    RoundingMode::HalfUp => match cmp_tie(removed_digits) {
                        Ordering::Less => {}
                        Ordering::Equal => new_sig += 1,
                        Ordering::Greater => new_sig += 1,
                    },
                    RoundingMode::HalfDown => match cmp_tie(removed_digits) {
                        Ordering::Less => {}
                        Ordering::Equal => {}
                        Ordering::Greater => new_sig += 1,
                    },
                    RoundingMode::HalfEven => match cmp_tie(removed_digits) {
                        Ordering::Less => {}
                        Ordering::Equal => {
                            if !new_sig.is_multiple_of(2) {
                                new_sig += 1;
                            }
                        }
                        Ordering::Greater => new_sig += 1,
                    },
                    RoundingMode::Up => new_sig += 1,
                    RoundingMode::Down => {}
                    RoundingMode::Ceiling => {
                        if !new.sign_bit() {
                            new_sig += 1
                        }
                    }
                    RoundingMode::Floor => {
                        if new.sign_bit() {
                            new_sig += 1
                        }
                    }
                }
            }
            new.significand = new_sig;
            new.exponent = prec;
            if UNCERTAIN {
                if !new.is_exact() {
                    new.uncertainty_scale -= shifted as i8;
                }
            }
        }
        new
    }

    #[inline]
    pub(crate) fn round_dp(self, dp: u16, mode: RoundingMode) -> Self {
        let desired_prec = (dp as i16).neg();
        self.round_precision(desired_prec, mode)
    }

    #[inline]
    pub(crate) fn round_sf(self, sf: u8, mode: RoundingMode) -> Self {
        let current_sf = self.sf(); // e.g. 3
        let prec_change = (current_sf as i16) - (sf as i16); // 3 - 1 = 2
        let desired_prec = self.precision() + prec_change;
        self.round_precision(desired_prec, mode)
    }

    #[inline]
    pub(crate) fn trunc(self) -> Self {
        self.round_precision(0, RoundingMode::Down)
    }

    pub(crate) fn trunc_sf(mut self, sf: u8) -> Self {
        if !self.is_normal() {
            todo!("Special values are not yet handled correctly by this method!")
        }
        if self.sf() < sf {
            panic!()
        };
        while self.sf() > sf {
            self.significand /= 10;
            // Exponent is now too small
            self.exponent += 1;
            // Uncertainty is now too large
            if !self.is_exact() {
                self.uncertainty_scale -= 1;
            };
        }
        self
    }

    #[inline]
    pub(crate) fn floor(self) -> Self {
        self.round_precision(0, RoundingMode::Floor)
    }

    #[inline]
    pub(crate) fn ceil(self) -> Self {
        self.round_precision(0, RoundingMode::Ceiling)
    }

    #[inline]
    pub(crate) fn fract(self) -> Self {
        self - self.trunc()
    }
}

impl Dec128<true> {
    /// Returns the scale of the least significant place of the uncertainty.
    pub(crate) fn precision_uncertainty(&self) -> Option<i16> {
        if !self.is_normal() {
            todo!("Special values are not yet handled correctly by this method!")
        }
        if self.is_exact() {
            None
        } else {
            Some(self.exponent + self.uncertainty_scale as i16)
        }
    }

    #[inline]
    pub(crate) fn sf_uncertainty(&self) -> u8 {
        if !self.is_normal() {
            todo!("Special values are not yet handled correctly by this method!")
        }
        if let Some(log) = self.uncertainty.checked_ilog10() {
            log as u8 + 1
        } else {
            0
        }
    }

    #[inline]
    pub(crate) fn round_match_uncertainty(self, mode: RoundingMode) -> Self {
        if self.is_exact() {
            self
        } else {
            self.round_precision(self.precision_uncertainty().unwrap(), mode)
        }
    }

    #[inline]
    pub(crate) fn round_match_uncertainty_sf(self, sf: u8, mode: RoundingMode) -> Self {
        if self.is_exact() {
            self
        } else {
            self.with_uncertainty(self.uncertainty().round_sf(sf, mode))
                .round_match_uncertainty(mode)
        }
    }

    #[inline]
    pub(crate) fn round_uncertainty_precision(self, prec: i16, mode: RoundingMode) -> Self {
        if self.is_exact() {
            self
        } else {
            self.with_uncertainty(self.uncertainty().round_precision(prec, mode))
        }
    }

    #[inline]
    pub(crate) fn round_uncertainty_dp(self, dp: u16, mode: RoundingMode) -> Self {
        if self.is_exact() {
            self
        } else {
            self.with_uncertainty(self.uncertainty().round_dp(dp, mode))
        }
    }

    #[inline]
    pub(crate) fn round_uncertainty_sf(self, sf: u8, mode: RoundingMode) -> Self {
        if self.is_exact() {
            self
        } else {
            self.with_uncertainty(self.uncertainty().round_sf(sf, mode))
        }
    }

    #[inline]
    pub(crate) fn round_uncertainty_match_number(self, mode: RoundingMode) -> Self {
        if self.is_exact() {
            self
        } else {
            self.with_uncertainty(self.uncertainty().round_precision(self.precision(), mode))
        }
    }
}
