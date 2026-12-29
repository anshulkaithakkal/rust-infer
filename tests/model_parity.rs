//! Compares the whole model with PyTorch.
//! Regenerate the fixtures with `python tools/make_reference.py`.

use std::path::{Path, PathBuf};

use rust_infer::model::Gpt2;
use rust_infer::safetensors::SafeTensors;
use rust_infer::sampler::argmax;
use rust_infer::session::Session;
use rust_infer::xray;

fn fixture(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(name)
}

/// A 2-layer GPT-2 with random weights: every line of the real model, no
/// download.
#[test]
fn every_stage_of_a_tiny_model_matches() {
    let model = Gpt2::load(fixture("tiny")).unwrap();
    let stages = xray::compare(&model, fixture("tiny/reference.safetensors")).unwrap();
    // Embedding, 3 per block, final norm, logits.
    assert_eq!(stages.len(), 1 + 3 * model.config.layers + 2);
    for stage in stages {
        assert!(stage.passes(), "{} is off by {}", stage.name, stage.error);
    }
}

/// Later tokens must not change what the model says about earlier ones.
#[test]
fn the_model_cannot_see_the_future() {
    let model = Gpt2::load(fixture("tiny")).unwrap();
    let short = model.forward(&[1, 2, 3], |_, _| {});
    let long = model.forward(&[1, 2, 3, 200, 100], |_, _| {});
    assert_eq!(short, long[..short.len()]);
}

/// Real GPT-2 small. Set GPT2_DIR to a folder with its config.json and
/// model.safetensors, then run `cargo test --release -- --ignored`.
#[test]
#[ignore = "needs the 548 MB GPT-2 weights"]
fn gpt2_small_matches() {
    let folder = std::env::var("GPT2_DIR").expect("set GPT2_DIR");
    let model = Gpt2::load(folder).unwrap();
    for n in 0..3 {
        let reference = SafeTensors::open(fixture(&format!("gpt2/{n}.safetensors"))).unwrap();
        // The prompt, then the 50 tokens PyTorch picked by always taking the
        // best score.
        let tokens = xray::token_ids(&reference, "tokens").unwrap();
        let prompt = reference.tensor("prompt_length").unwrap().data[0] as usize;
        assert_eq!(tokens.len(), prompt + 50);

        // One pass scores every position at once. If each best score is the next
        // token, generating them one by one would give the same text.
        let x = model.forward(&tokens[..tokens.len() - 1], |_, _| {});
        let rows: Vec<&[f32]> = x.chunks_exact(model.config.width).collect();
        let mut session = Session::new(&model);
        for (i, row) in rows.iter().enumerate().skip(prompt - 1) {
            let scores = model.logits(row);
            assert_eq!(argmax(&scores), tokens[i + 1], "prompt {n}, token {i}");

            // The session reads the prompt, then one token at a time, and must
            // give the same scores bit for bit.
            let cached = session.next_logits(&tokens[session.position()..=i]);
            let same = cached.iter().map(|v| v.to_bits());
            assert!(
                same.eq(scores.iter().map(|v| v.to_bits())),
                "the cache changed the scores of prompt {n}, token {i}"
            );
        }

        let logits = model.logits(rows[prompt - 1]);
        let expected = reference.tensor("logits").unwrap().data;
        let error = xray::worst_absolute_error(&logits, &expected);
        println!("prompt {n}: worst logit error {error:e}");
        assert!(error <= xray::LOGIT_TOLERANCE, "logits are off by {error}");
    }
}
