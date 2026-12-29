//! Reads a text piece by piece, without starting over for each new token.
//!
//! In every layer, a token makes a key and a value that later tokens look back
//! at. A token cannot see what comes after it, so its key and value never
//! change. They can be computed once and kept, which is called a KV cache.

use crate::attention::attention_weights;
use crate::model::Gpt2;

/// The keys and values one attention head has made, one token after another.
struct Head {
    keys: Vec<f32>,
    values: Vec<f32>,
}

/// One text in progress. It borrows its model, so what it remembers can never
/// be used with another one.
pub struct Session<'a> {
    model: &'a Gpt2,
    /// The heads of each layer.
    layers: Vec<Vec<Head>>,
    position: usize,
}

impl<'a> Session<'a> {
    /// Starts an empty text.
    pub fn new(model: &'a Gpt2) -> Self {
        let config = &model.config;
        // Reserve room for a full text, so that growing never has to copy.
        let room = config.context * (config.width / config.heads);
        let head = |_| Head {
            keys: Vec::with_capacity(room),
            values: Vec::with_capacity(room),
        };
        Self {
            model,
            layers: (0..config.layers)
                .map(|_| (0..config.heads).map(head).collect())
                .collect(),
            position: 0,
        }
    }

    /// How many tokens it has read, which is also the position of the next one.
    pub fn position(&self) -> usize {
        self.position
    }

    /// Reads `tokens` after everything it has read before, and scores every
    /// word as the one that comes next. Gives exactly the same scores as
    /// `Gpt2::next_logits` on the whole text.
    ///
    /// Panics if there are no tokens, the text no longer fits the model, or a
    /// token is not in the vocabulary.
    pub fn next_logits(&mut self, tokens: &[u32]) -> Vec<f32> {
        let (model, layers) = (self.model, &mut self.layers);
        let size = model.config.width / model.config.heads;
        let attention = |layer: usize, qkv: &[f32]| attend(&mut layers[layer], qkv, size);
        let x = model.run(tokens, self.position, attention, |_, _| {});
        self.position += tokens.len();
        model.logits(&x[x.len() - model.config.width..])
    }
}

/// Lets each new token look at itself and at every token before it. `qkv` holds
/// the query, key and value of each new token, and `size` is their length in
/// one head.
fn attend(heads: &mut [Head], qkv: &[f32], size: usize) -> Vec<f32> {
    let d = heads.len() * size;
    let mut out = vec![0.0; qkv.len() / 3];
    let mut weights = Vec::new();
    for (h, head) in heads.iter_mut().enumerate() {
        let rows = qkv.chunks_exact(3 * d).zip(out.chunks_exact_mut(d));
        for (row, out_row) in rows {
            // One token's query, key and value for this head.
            let [query, key, value] = [0, d, 2 * d].map(|part| &row[part + h * size..][..size]);
            head.keys.extend_from_slice(key);
            head.values.extend_from_slice(value);

            // Later tokens are not stored yet, so there is nothing to hide.
            let seen = head.keys.len() / size;
            weights.resize(seen, 0.0);
            attention_weights(&mut weights, query, &head.keys, seen - 1);

            // Blend the values, using the attention weights as percentages.
            let blended = &mut out_row[h * size..][..size];
            for (weight, value) in weights.iter().zip(head.values.chunks_exact(size)) {
                for (o, v) in blended.iter_mut().zip(value) {
                    *o += weight * v;
                }
            }
        }
        weights.clear();
    }
    out
}
