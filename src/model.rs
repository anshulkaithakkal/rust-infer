//! GPT-2 itself: loading the weights and running them.

use std::io::{Error, ErrorKind, Result};
use std::path::Path;

use serde_json::Value;

use crate::attention::attention_weights;
use crate::ops;
use crate::safetensors::SafeTensors;

#[derive(Debug, Clone, PartialEq)]
pub struct Config {
    pub vocab_size: usize,
    /// The most tokens the model can look at.
    pub context: usize,
    /// Numbers per token.
    pub width: usize,
    pub heads: usize,
    pub layers: usize,
    pub norm_eps: f32,
}

struct Linear {
    /// One row per output.
    w: Vec<f32>,
    b: Vec<f32>,
}

struct Norm {
    scale: Vec<f32>,
    shift: Vec<f32>,
}

struct Block {
    attention_norm: Norm,
    /// Makes the query, key and value of each token in one go.
    to_qkv: Linear,
    attention_out: Linear,
    mlp_norm: Norm,
    mlp_up: Linear,
    mlp_down: Linear,
}

pub struct Gpt2 {
    pub config: Config,
    token_embedding: Vec<f32>,
    position_embedding: Vec<f32>,
    blocks: Vec<Block>,
    final_norm: Norm,
}

fn invalid(message: impl Into<String>) -> Error {
    Error::new(ErrorKind::InvalidData, message.into())
}

impl Config {
    fn load(path: &Path) -> Result<Self> {
        let json: Value = serde_json::from_slice(&std::fs::read(path)?)
            .map_err(|e| invalid(format!("bad config: {e}")))?;
        let size = |name: &str| match json[name].as_u64() {
            Some(n) if n > 0 => Ok(n as usize),
            _ => Err(invalid(format!("config needs a positive '{name}'"))),
        };
        let config = Self {
            vocab_size: size("vocab_size")?,
            context: size("n_positions")?,
            width: size("n_embd")?,
            heads: size("n_head")?,
            layers: size("n_layer")?,
            norm_eps: json["layer_norm_epsilon"].as_f64().unwrap_or(1e-5) as f32,
        };
        if !config.width.is_multiple_of(config.heads) {
            return Err(invalid("n_embd must be a multiple of n_head"));
        }
        Ok(config)
    }
}

/// Loads tensors and checks that each has the shape the config implies.
struct Loader {
    file: SafeTensors,
    width: usize,
}

impl Loader {
    fn tensor(&self, name: &str, shape: &[usize]) -> Result<Vec<f32>> {
        let tensor = self.file.tensor(name)?;
        if tensor.shape != shape {
            return Err(invalid(format!(
                "'{name}' has shape {:?}, expected {shape:?}",
                tensor.shape
            )));
        }
        Ok(tensor.data)
    }

    fn linear(&self, name: &str, inputs: usize, outputs: usize) -> Result<Linear> {
        // GPT-2 stores weights as inputs x outputs. Flip them, so that each
        // output reads one unbroken row.
        let w = self.tensor(&format!("{name}.weight"), &[inputs, outputs])?;
        Ok(Linear {
            w: ops::transpose(&w, inputs, outputs),
            b: self.tensor(&format!("{name}.bias"), &[outputs])?,
        })
    }

    fn norm(&self, name: &str) -> Result<Norm> {
        Ok(Norm {
            scale: self.tensor(&format!("{name}.weight"), &[self.width])?,
            shift: self.tensor(&format!("{name}.bias"), &[self.width])?,
        })
    }
}

impl Linear {
    fn apply(&self, x: &[f32]) -> Vec<f32> {
        let inputs = self.w.len() / self.b.len();
        let mut out = vec![0.0; x.len() / inputs * self.b.len()];
        ops::linear(&mut out, x, &self.w, &self.b);
        out
    }
}

impl Gpt2 {
    /// Loads `config.json` and `model.safetensors` from a folder.
    pub fn load(folder: impl AsRef<Path>) -> Result<Self> {
        let folder = folder.as_ref();
        let config = Config::load(&folder.join("config.json"))?;
        let d = config.width;
        let load = Loader {
            file: SafeTensors::open(folder.join("model.safetensors"))?,
            width: d,
        };

        let blocks = (0..config.layers)
            .map(|i| {
                Ok(Block {
                    attention_norm: load.norm(&format!("h.{i}.ln_1"))?,
                    to_qkv: load.linear(&format!("h.{i}.attn.c_attn"), d, 3 * d)?,
                    attention_out: load.linear(&format!("h.{i}.attn.c_proj"), d, d)?,
                    mlp_norm: load.norm(&format!("h.{i}.ln_2"))?,
                    mlp_up: load.linear(&format!("h.{i}.mlp.c_fc"), d, 4 * d)?,
                    mlp_down: load.linear(&format!("h.{i}.mlp.c_proj"), 4 * d, d)?,
                })
            })
            .collect::<Result<_>>()?;

        Ok(Self {
            token_embedding: load.tensor("wte.weight", &[config.vocab_size, d])?,
            position_embedding: load.tensor("wpe.weight", &[config.context, d])?,
            blocks,
            final_norm: load.norm("ln_f")?,
            config,
        })
    }

    /// Runs the model and returns one row of `width` numbers per token.
    ///
    /// `observe` is called with the name and output of each stage, which is how
    /// the X-ray sees inside. Pass `|_, _| {}` to ignore it.
    ///
    /// Panics if there are no tokens, too many, or one is not in the vocabulary.
    pub fn forward(&self, tokens: &[u32], observe: impl FnMut(&str, &[f32])) -> Vec<f32> {
        self.run(tokens, 0, |_, qkv| self.attention(qkv), observe)
    }

    /// Everything `forward` and `Session` have in common. They differ only in
    /// the position of the first token and in how tokens look at each other:
    /// `attention` gets the layer's number and the query, key and value of each
    /// token, and returns one row of `width` numbers per token.
    pub(crate) fn run(
        &self,
        tokens: &[u32],
        start: usize,
        mut attention: impl FnMut(usize, &[f32]) -> Vec<f32>,
        mut observe: impl FnMut(&str, &[f32]),
    ) -> Vec<f32> {
        let d = self.config.width;
        assert!(!tokens.is_empty(), "no tokens");
        assert!(
            tokens.len() <= self.config.context - start,
            "too many tokens"
        );

        // Each token starts as "what it is" plus "where it is".
        let positions = self.position_embedding.chunks_exact(d).skip(start);
        let mut x = Vec::with_capacity(tokens.len() * d);
        for (&token, position) in tokens.iter().zip(positions) {
            let start = token as usize * d;
            let embedding = &self.token_embedding[start..start + d];
            x.extend(embedding.iter().zip(position).map(|(e, p)| e + p));
        }
        observe("embedding", &x);

        for (i, block) in self.blocks.iter().enumerate() {
            // Each step adds to `x` instead of replacing it, so information
            // from earlier layers always has a direct path through.
            let normed = self.normalise(&x, &block.attention_norm);
            let mixed = attention(i, &block.to_qkv.apply(&normed));
            let attended = block.attention_out.apply(&mixed);
            observe(&format!("block {i} attention"), &attended);
            add(&mut x, &attended);

            let normed = self.normalise(&x, &block.mlp_norm);
            let mut hidden = block.mlp_up.apply(&normed);
            ops::gelu(&mut hidden);
            let mlp = block.mlp_down.apply(&hidden);
            observe(&format!("block {i} mlp"), &mlp);
            add(&mut x, &mlp);
            observe(&format!("block {i}"), &x);
        }

        let x = self.normalise(&x, &self.final_norm);
        observe("final norm", &x);
        x
    }

    /// Scores every word in the vocabulary for each row of `forward`'s output.
    ///
    /// GPT-2 reuses the token embedding here: a word scores highly when the
    /// output points in the same direction as that word's own vector.
    pub fn logits(&self, x: &[f32]) -> Vec<f32> {
        let d = self.config.width;
        let mut out = vec![0.0; x.len() / d * self.config.vocab_size];
        ops::matmul(&mut out, x, &self.token_embedding, d);
        out
    }

    /// Scores every word as the one that comes after `tokens`.
    pub fn next_logits(&self, tokens: &[u32]) -> Vec<f32> {
        let x = self.forward(tokens, |_, _| {});
        self.logits(&x[x.len() - self.config.width..])
    }

    fn normalise(&self, x: &[f32], norm: &Norm) -> Vec<f32> {
        let mut out = x.to_vec();
        for row in out.chunks_exact_mut(self.config.width) {
            ops::layer_norm(row, &norm.scale, &norm.shift, self.config.norm_eps);
        }
        out
    }

    /// Recomputes attention for the whole text. This is the reference that
    /// `Session` is tested against.
    fn attention(&self, qkv: &[f32]) -> Vec<f32> {
        let d = self.config.width;
        let size = d / self.config.heads;
        let count = qkv.len() / (3 * d);

        // Copies one head's part (0 = query, 1 = key, 2 = value) of every token
        // into one block, so token `t` owns `part[t * size..(t + 1) * size]`.
        let part = |which: usize, head: usize| -> Vec<f32> {
            let start = which * d + head * size;
            qkv.chunks_exact(3 * d)
                .flat_map(|row| &row[start..start + size])
                .copied()
                .collect()
        };

        let mut out = vec![0.0; count * d];
        let mut weights = vec![0.0; count];
        for head in 0..self.config.heads {
            let (queries, keys, values) = (part(0, head), part(1, head), part(2, head));
            for t in 0..count {
                let query = &queries[t * size..(t + 1) * size];
                attention_weights(&mut weights, query, &keys, t);

                // Blend the values, using the attention weights as percentages.
                let blended = &mut out[t * d + head * size..][..size];
                for (weight, value) in weights.iter().zip(values.chunks_exact(size)) {
                    for (o, v) in blended.iter_mut().zip(value) {
                        *o += weight * v;
                    }
                }
            }
        }
        out
    }
}

fn add(x: &mut [f32], y: &[f32]) {
    for (x, y) in x.iter_mut().zip(y) {
        *x += y;
    }
}
