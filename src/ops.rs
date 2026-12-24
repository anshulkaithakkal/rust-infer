//! The arithmetic a transformer is made of.
//!
//! A tensor here is a flat `[f32]` slice read row by row, so row `r` of a
//! matrix with `cols` columns is `data[r * cols..(r + 1) * cols]`.

/// Multiplies two equal-length vectors element by element and sums the result.
///
/// Nearly all inference time is spent here.
pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len(), "dot needs equal lengths");
    let mut total = 0.0;
    for i in 0..a.len() {
        total += a[i] * b[i];
    }
    total
}

/// Turns raw scores into probabilities, in place: `e^x[i] / sum(e^x)`.
///
/// `e^89` already overflows an `f32`, so subtract the largest score from every
/// score before exponentiating. The result is mathematically unchanged. A score
/// of negative infinity must come out as exactly 0, which is how attention
/// hides future tokens.
pub fn softmax(x: &mut [f32]) {
    let mut largest = f32::NEG_INFINITY;
    let mut sum = 0.0;
    for i in 0..x.len() {
        if x[i] > largest {
            largest = x[i];
        }
    }
    for i in 0..x.len() {
        x[i] = (x[i] - largest).exp();
        sum += x[i];
    }
    for i in 0..x.len() {
        x[i] /= sum;
    }
}

/// Multiplies each row of `x` by a matrix: `out[t][i] = x[t] . w[i]`.
///
/// `w` holds one row per output (`outputs x inputs`), so every output is a dot
/// product over memory that sits side by side.
pub fn matmul(out: &mut [f32], x: &[f32], w: &[f32], inputs: usize) {
    let outputs = w.len() / inputs;
    assert_eq!(w.len(), outputs * inputs, "weight shape");
    assert_eq!(x.len() % inputs, 0, "input shape");
    assert_eq!(out.len(), x.len() / inputs * outputs, "output shape");

    for (out_row, x_row) in out.chunks_exact_mut(outputs).zip(x.chunks_exact(inputs)) {
        for (o, w_row) in out_row.iter_mut().zip(w.chunks_exact(inputs)) {
            *o = dot(x_row, w_row);
        }
    }
}

/// A linear layer: `matmul`, then add one bias per output.
pub fn linear(out: &mut [f32], x: &[f32], w: &[f32], b: &[f32]) {
    matmul(out, x, w, w.len() / b.len());
    for row in out.chunks_exact_mut(b.len()) {
        for (o, bias) in row.iter_mut().zip(b) {
            *o += bias;
        }
    }
}

/// Rescales one row to mean 0 and variance 1, then applies a learned scale and
/// shift. The variance divides by `n`, not `n - 1`, to match PyTorch.
pub fn layer_norm(x: &mut [f32], scale: &[f32], shift: &[f32], eps: f32) {
    assert_eq!(x.len(), scale.len(), "scale shape");
    assert_eq!(x.len(), shift.len(), "shift shape");
    let n = x.len() as f32;
    let mean = x.iter().sum::<f32>() / n;
    let variance = x.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / n;
    let inv_std = 1.0 / (variance + eps).sqrt();
    for ((v, scale), shift) in x.iter_mut().zip(scale).zip(shift) {
        *v = (*v - mean) * inv_std * scale + shift;
    }
}

/// The GELU activation in the `tanh` form GPT-2 was trained with. The exact
/// form uses `erf` and gives slightly different numbers.
pub fn gelu(x: &mut [f32]) {
    use std::f32::consts::{FRAC_1_SQRT_2, FRAC_2_SQRT_PI};
    const SQRT_2_OVER_PI: f32 = FRAC_2_SQRT_PI * FRAC_1_SQRT_2;
    for v in x {
        let inner = SQRT_2_OVER_PI * (*v + 0.044715 * *v * *v * *v);
        *v = 0.5 * *v * (1.0 + inner.tanh());
    }
}

/// Swaps the rows and columns of a `rows x cols` matrix.
pub fn transpose(x: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    assert_eq!(x.len(), rows * cols, "matrix shape");
    let mut out = vec![0.0; x.len()];
    for (r, row) in x.chunks_exact(cols).enumerate() {
        for (c, v) in row.iter().enumerate() {
            out[c * rows + r] = *v;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dot_by_hand() {
        // 1*4 + 2*5 + 3*6
        assert_eq!(dot(&[1.0, 2.0, 3.0], &[4.0, 5.0, 6.0]), 32.0);
        assert_eq!(dot(&[1.0, -1.0], &[1.0, 1.0]), 0.0);
        assert_eq!(dot(&[], &[]), 0.0);
    }

    #[test]
    #[should_panic(expected = "equal lengths")]
    fn dot_rejects_different_lengths() {
        dot(&[1.0, 2.0], &[1.0]);
    }

    #[test]
    fn softmax_of_equal_scores_is_uniform() {
        let mut x = [3.0; 4];
        softmax(&mut x);
        assert_eq!(x, [0.25; 4]);
    }

    #[test]
    fn softmax_survives_large_scores() {
        let mut small = [0.0, 1.0, 2.0];
        let mut large = [1000.0, 1001.0, 1002.0];
        softmax(&mut small);
        softmax(&mut large);
        assert_eq!(small, large);
        assert!((large.iter().sum::<f32>() - 1.0).abs() < 1e-6);
    }

    #[test]
    fn softmax_gives_masked_scores_zero() {
        let mut x = [-5.0, f32::NEG_INFINITY, -5.0];
        softmax(&mut x);
        assert_eq!(x, [0.5, 0.0, 0.5]);
    }

    #[test]
    fn transpose_swaps_rows_and_columns() {
        let x = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        assert_eq!(transpose(&x, 2, 3), [1.0, 4.0, 2.0, 5.0, 3.0, 6.0]);
    }
}
