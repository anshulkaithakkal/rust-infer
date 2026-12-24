//! How much each token looks at the tokens before it.

use crate::ops::{dot, softmax};

/// Fills `weights` with how much the token at `position` attends to each token.
/// The results are percentages that add up to 1.
///
/// `query` is what this token is looking for. `keys` holds what every token
/// offers, one after another, so token `j` owns the slice
/// `keys[j * size..(j + 1) * size]` where `size` is `query.len()`.
///
/// Token `j` scores `dot(query, its key) / sqrt(size)`. Tokens after `position`
/// have not been written yet, so they score negative infinity, which softmax
/// turns into exactly 0.
pub fn attention_weights(weights: &mut [f32], query: &[f32], keys: &[f32], position: usize) {
    let size = query.len();
    assert_eq!(keys.len(), weights.len() * size, "one key per weight");
    for j in 0..weights.len() {
        if j <= position {
            let key = &keys[j * size..(j + 1) * size];
            weights[j] = dot(query, key) / (size as f32).sqrt();
        } else {
            weights[j] = f32::NEG_INFINITY;
        }
    }
    softmax(weights);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn identical_keys_share_attention_equally() {
        let mut weights = [0.0; 2];
        attention_weights(&mut weights, &[1.0, 2.0], &[3.0, 1.0, 3.0, 1.0], 1);
        assert_eq!(weights, [0.5, 0.5]);
    }

    #[test]
    fn future_tokens_get_nothing() {
        // Token 2 matches the query best, but token 1 must not see it.
        let keys = [1.0, 0.0, 1.0, 0.0, 100.0, 0.0];
        let mut weights = [0.0; 3];
        attention_weights(&mut weights, &[1.0, 0.0], &keys, 1);
        assert_eq!(weights, [0.5, 0.5, 0.0]);
    }

    #[test]
    fn the_first_token_only_sees_itself() {
        let mut weights = [0.0; 3];
        attention_weights(&mut weights, &[1.0], &[1.0, 2.0, 3.0], 0);
        assert_eq!(weights, [1.0, 0.0, 0.0]);
    }

    #[test]
    fn scores_are_divided_by_the_square_root_of_the_size() {
        // Scores are 4 and 0. Divided by sqrt(4), that is 2 and 0.
        let keys = [1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0];
        let mut weights = [0.0; 2];
        attention_weights(&mut weights, &[1.0; 4], &keys, 1);
        let expected = 2f32.exp() / (2f32.exp() + 1.0);
        assert!((weights[0] - expected).abs() < 1e-6, "got {}", weights[0]);
    }
}
