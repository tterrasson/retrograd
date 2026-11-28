//! The declared hyperparameters: typed values, their valid ranges, one
//! definition per knob, and the filled-in vector a run carries.

use std::fmt;

use crate::error::{Error, Result};

use super::OptimizerKind;

/// One hyperparameter value, typed by what it is. `f32` for scalars: these
/// are the numbers the update kernel reads, and matching widths keep a
/// recorded value equal to a declared default bit for bit.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum HyperparameterValue {
    /// A rate, a decay, an epsilon.
    Scalar(f32),
    /// A block size, an iteration count, a codebook width.
    Structural(i64),
    /// A binary choice, e.g. Nesterov momentum.
    Toggle(bool),
}

impl HyperparameterValue {
    /// The variant name, for errors that say what was expected.
    pub fn type_name(self) -> &'static str {
        match self {
            Self::Scalar(_) => "scalar",
            Self::Structural(_) => "structural",
            Self::Toggle(_) => "toggle",
        }
    }

    /// Canonical rendering, the same way for the same value. This is what a
    /// checkpoint stores and a resume compares.
    pub fn render(self) -> String {
        match self {
            Self::Scalar(value) => format!("{value:?}"),
            Self::Structural(value) => value.to_string(),
            Self::Toggle(value) => value.to_string(),
        }
    }
}

impl fmt::Display for HyperparameterValue {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.render())
    }
}

/// The valid range of one hyperparameter. Checked when the value is set, not
/// when the step runs: an out of range beta aborts inside ggml instead of
/// surfacing as an error.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HyperparameterBound {
    /// No range check; the type is the whole constraint (toggles).
    Free,
    /// Finite and strictly greater than zero.
    Positive,
    /// Finite and not negative.
    NonNegative,
    /// `0 <= x <= 1`.
    UnitInterval,
    /// `0 <= x < 1`: an EMA coefficient. At one the average never leaves its
    /// zero initializer, and a bias correction `1/(1 - beta^t)` is infinite.
    EmaCoefficient,
    /// A positive power of two.
    PowerOfTwo,
    /// An integer of at least this value.
    AtLeast(i64),
    /// An integer in `least..=most`.
    Within(i64, i64),
}

impl HyperparameterBound {
    fn check(self, name: &str, value: HyperparameterValue) -> Result<()> {
        let refuse = |requirement: &str| {
            Err(Error::invalid(format!(
                "optimizer hyperparameter '{name}' must be {requirement}; got {value}"
            )))
        };
        match (self, value) {
            (Self::Free, _) => Ok(()),
            (Self::Positive, HyperparameterValue::Scalar(scalar)) => {
                if scalar.is_finite() && scalar > 0.0 {
                    Ok(())
                } else {
                    refuse("finite and greater than zero")
                }
            }
            (Self::NonNegative, HyperparameterValue::Scalar(scalar)) => {
                if scalar.is_finite() && scalar >= 0.0 {
                    Ok(())
                } else {
                    refuse("finite and not negative")
                }
            }
            (Self::UnitInterval, HyperparameterValue::Scalar(scalar)) => {
                if scalar.is_finite() && (0.0..=1.0).contains(&scalar) {
                    Ok(())
                } else {
                    refuse("between zero and one")
                }
            }
            (Self::EmaCoefficient, HyperparameterValue::Scalar(scalar)) => {
                if scalar.is_finite() && (0.0..1.0).contains(&scalar) {
                    Ok(())
                } else {
                    refuse("at least zero and below one")
                }
            }
            (Self::PowerOfTwo, HyperparameterValue::Structural(integer)) => {
                if integer > 0 && integer.count_ones() == 1 {
                    Ok(())
                } else {
                    refuse("a positive power of two")
                }
            }
            (Self::AtLeast(least), HyperparameterValue::Structural(integer)) => {
                if integer >= least {
                    Ok(())
                } else {
                    refuse(&format!("at least {least}"))
                }
            }
            (Self::Within(least, most), HyperparameterValue::Structural(integer)) => {
                if (least..=most).contains(&integer) {
                    Ok(())
                } else {
                    refuse(&format!("between {least} and {most}"))
                }
            }
            // A bound and a value of different shapes: the definition is wrong.
            (bound, value) => Err(Error::invalid(format!(
                "optimizer hyperparameter '{name}' is declared {bound:?} and cannot hold a {} value",
                value.type_name()
            ))),
        }
    }
}

/// One declared hyperparameter: its name, its default and its valid range.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HyperparameterDefinition {
    pub name: &'static str,
    pub default: HyperparameterValue,
    pub bound: HyperparameterBound,
}

impl HyperparameterDefinition {
    pub(super) const fn new(
        name: &'static str,
        default: HyperparameterValue,
        bound: HyperparameterBound,
    ) -> Self {
        Self {
            name,
            default,
            bound,
        }
    }

    pub(super) const fn toggle(name: &'static str, default: bool) -> Self {
        Self {
            name,
            default: HyperparameterValue::Toggle(default),
            bound: HyperparameterBound::Free,
        }
    }
}

/// One optimizer's hyperparameters, filled in for one run. Built from the
/// declaration and overwritten with the run's values; a name the optimizer
/// does not declare is refused. Order is the declaration's, which makes
/// [`Self::lines`] canonical.
#[derive(Clone, Debug, PartialEq)]
pub struct HyperparameterVector {
    pub(super) optimizer: OptimizerKind,
    pub(super) values: Vec<(&'static str, HyperparameterValue)>,
}

impl HyperparameterVector {
    pub fn optimizer(&self) -> OptimizerKind {
        self.optimizer
    }

    /// Set one declared value. Refuses an unknown name, a value of the wrong
    /// shape and a value outside its bound.
    pub fn set(&mut self, name: &str, value: HyperparameterValue) -> Result<()> {
        let declared = self
            .optimizer
            .hyperparameters()
            .iter()
            .find(|declared| declared.name == name)
            .ok_or_else(|| {
                Error::invalid(format!(
                    "optimizer {} has no hyperparameter '{name}'",
                    self.optimizer
                ))
            })?;
        if declared.default.type_name() != value.type_name() {
            return Err(Error::invalid(format!(
                "optimizer hyperparameter '{name}' is a {} and was given a {} value",
                declared.default.type_name(),
                value.type_name()
            )));
        }
        declared.bound.check(name, value)?;
        for entry in &mut self.values {
            if entry.0 == name {
                entry.1 = value;
                return Ok(());
            }
        }
        self.values.push((declared.name, value));
        Ok(())
    }

    /// Convenience for setting a scalar value.
    pub fn set_scalar(&mut self, name: &str, value: f32) -> Result<()> {
        self.set(name, HyperparameterValue::Scalar(value))
    }

    pub fn get(&self, name: &str) -> Option<HyperparameterValue> {
        self.values
            .iter()
            .find(|(declared, _)| *declared == name)
            .map(|(_, value)| *value)
    }

    /// Name and rendering pairs, in declaration order.
    pub fn rows(&self) -> impl Iterator<Item = (&'static str, String)> + '_ {
        self.values
            .iter()
            .map(|(name, value)| (*name, value.render()))
    }

    /// The canonical `name=value` lines a checkpoint stores.
    pub fn lines(&self) -> Vec<String> {
        self.rows()
            .map(|(name, value)| format!("{name}={value}"))
            .collect()
    }
}

impl fmt::Display for HyperparameterVector {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.lines().join(" "))
    }
}
