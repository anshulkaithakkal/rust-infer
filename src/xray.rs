//! Compares every stage of the model with values saved from PyTorch.
//!
//! When a transformer is wrong, the output is just bad text. This finds the
//! first stage where the numbers part ways, which is where the bug is.

use std::io::Result;
use std::path::Path;

use crate::model::Gpt2;
use crate::safetensors::SafeTensors;

/// How far a token's numbers may be from PyTorch's, relative to their size.
/// Relative, because some GPT-2 activations are thousands of times larger than
/// others.
pub const STAGE_TOLERANCE: f32 = 1e-4;

/// How far any single final score may be from PyTorch's.
pub const LOGIT_TOLERANCE: f32 = 1e-3;

pub struct Stage {
    pub name: String,
    pub error: f32,
    pub tolerance: f32,
}

impl Stage {
    pub fn passes(&self) -> bool {
        // False for NaN as well.
        self.error <= self.tolerance
    }
}

/// Runs the tokens stored in a reference file and compares each stage.
/// Create one with `python tools/make_reference.py`.
pub fn compare(model: &Gpt2, reference: impl AsRef<Path>) -> Result<Vec<Stage>> {
    let reference = SafeTensors::open(reference)?;
    let tokens = token_ids(&reference, "tokens")?;
    let width = model.config.width;

    let mut stages = Vec::new();
    let mut failure = None;
    let x = model.forward(&tokens, |name, actual| match reference.tensor(name) {
        Ok(expected) => stages.push(Stage {
            name: name.to_owned(),
            error: worst_relative_error(actual, &expected.data, width),
            tolerance: STAGE_TOLERANCE,
        }),
        Err(e) => failure = Some(e),
    });
    if let Some(e) = failure {
        return Err(e);
    }

    let expected = reference.tensor("logits")?;
    stages.push(Stage {
        name: "logits".to_owned(),
        error: worst_absolute_error(&model.logits(&x), &expected.data),
        tolerance: LOGIT_TOLERANCE,
    });
    Ok(stages)
}

/// Reads token IDs. They are stored as floats, which hold them exactly.
pub fn token_ids(file: &SafeTensors, name: &str) -> Result<Vec<u32>> {
    Ok(file.tensor(name)?.data.iter().map(|&t| t as u32).collect())
}

/// The largest `|actual - expected| / |expected|` of any row, where `|v|` is the
/// length of the vector.
fn worst_relative_error(actual: &[f32], expected: &[f32], width: usize) -> f32 {
    assert_eq!(actual.len(), expected.len(), "reference shape");
    let rows = actual.chunks_exact(width).zip(expected.chunks_exact(width));
    rows.map(|(a, e)| {
        let difference: f32 = a.iter().zip(e).map(|(a, e)| (a - e) * (a - e)).sum();
        let size: f32 = e.iter().map(|e| e * e).sum();
        (difference / size).sqrt()
    })
    .fold(0.0, nan_max)
}

pub fn worst_absolute_error(actual: &[f32], expected: &[f32]) -> f32 {
    assert_eq!(actual.len(), expected.len(), "reference shape");
    let errors = actual.iter().zip(expected).map(|(a, e)| (a - e).abs());
    errors.fold(0.0, nan_max)
}

/// Like `f32::max`, but keeps NaN instead of dropping it. A NaN must fail the
/// comparison, not vanish from it.
fn nan_max(a: f32, b: f32) -> f32 {
    if a.is_nan() || a > b { a } else { b }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nan_is_never_hidden() {
        let error = worst_absolute_error(&[f32::NAN, 1.0], &[1.0, 1.0]);
        assert!(error.is_nan());
        let error = worst_absolute_error(&[1.0, f32::NAN, 2.0], &[1.0, 1.0, 1.0]);
        assert!(error.is_nan());
    }

    #[test]
    fn finds_the_worst_row() {
        // The first row is exact, the second is off by 10%.
        let error = worst_relative_error(&[5.0, 0.0, 11.0, 0.0], &[5.0, 0.0, 10.0, 0.0], 2);
        assert!((error - 0.1).abs() < 1e-6);
    }
}
