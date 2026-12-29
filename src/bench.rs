//! Times the engine on a fixed job, so that speeds can be compared.
//!
//! Reading the prompt and writing new tokens are timed separately, because they
//! are limited by different things: arithmetic for one, memory for the other.
//! `tools/bench.py` runs the same job in PyTorch.

use std::time::Instant;

use serde_json::{Value, json};

use crate::model::Gpt2;
use crate::sampler::argmax;
use crate::session::Session;

/// Every benchmark starts from the first tokens of this text (the opening of
/// Alice's Adventures in Wonderland, which is in the public domain).
pub const PROMPT: &str = include_str!("../assets/bench_prompt.txt");

pub struct Report {
    pub prompt_tokens: usize,
    pub new_tokens: usize,
    /// Seconds from the start until the first new token is known, for each run.
    pub prompt_seconds: Vec<f64>,
    /// Seconds to write `new_tokens` more after that first one, for each run.
    pub generate_seconds: Vec<f64>,
    /// What the model wrote. Engines doing the same work write the same tokens.
    pub output: Vec<u32>,
}

/// Runs the job `runs` times, after a short warm-up that is not counted.
///
/// Always takes the best score and never stops early, so that every run does
/// the same work. Panics if `runs` is 0 or the text would not fit the model.
pub fn run(model: &Gpt2, prompt: &[u32], new_tokens: usize, runs: usize) -> Report {
    assert!(runs > 0, "no runs");
    once(model, prompt, 1);

    let mut report = Report {
        prompt_tokens: prompt.len(),
        new_tokens,
        prompt_seconds: Vec::new(),
        generate_seconds: Vec::new(),
        output: Vec::new(),
    };
    for i in 0..runs {
        let (prompt_seconds, generate_seconds, output) = once(model, prompt, new_tokens);
        assert!(i == 0 || output == report.output, "runs wrote other tokens");
        report.prompt_seconds.push(prompt_seconds);
        report.generate_seconds.push(generate_seconds);
        report.output = output;
    }
    report
}

fn once(model: &Gpt2, prompt: &[u32], new_tokens: usize) -> (f64, f64, Vec<u32>) {
    // Setting up the session counts too, as it does for PyTorch's cache.
    let start = Instant::now();
    let mut session = Session::new(model);
    let mut last = argmax(&session.next_logits(prompt));
    let prompt_seconds = start.elapsed().as_secs_f64();
    let mut output = vec![last];

    let start = Instant::now();
    for _ in 0..new_tokens {
        last = argmax(&session.next_logits(&[last]));
        output.push(last);
    }
    (prompt_seconds, start.elapsed().as_secs_f64(), output)
}

impl Report {
    /// Every raw timing, in the layout `tools/bench.py` also uses for PyTorch.
    pub fn to_json(&self) -> Value {
        json!({
            "engine": "rust-infer",
            "version": env!("CARGO_PKG_VERSION"),
            "threads": 1,
            "prompt_tokens": self.prompt_tokens,
            "new_tokens": self.new_tokens,
            "prompt_seconds": self.prompt_seconds,
            "generate_seconds": self.generate_seconds,
            "output": self.output,
        })
    }
}

/// The middle value, or the average of the middle two. One slow run, caused by
/// something else on the computer, barely moves it.
pub fn median(values: &[f64]) -> f64 {
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    let middle = sorted.len() / 2;
    if sorted.len().is_multiple_of(2) {
        (sorted[middle - 1] + sorted[middle]) / 2.0
    } else {
        sorted[middle]
    }
}

/// How far apart the fastest and slowest runs are, relative to the median.
pub fn spread(values: &[f64]) -> f64 {
    let slowest = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let fastest = values.iter().copied().fold(f64::INFINITY, f64::min);
    (slowest - fastest) / median(values)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tokenizer::Tokenizer;

    #[test]
    fn median_ignores_order_and_outliers() {
        assert_eq!(median(&[9.0, 1.0, 2.0]), 2.0);
        assert_eq!(median(&[4.0, 1.0, 2.0, 100.0]), 3.0);
        assert_eq!(median(&[5.0]), 5.0);
    }

    #[test]
    fn spread_is_relative_to_the_median() {
        assert_eq!(spread(&[2.0, 1.5, 2.5]), 0.5);
        assert_eq!(spread(&[2.0, 2.0]), 0.0);
    }

    #[test]
    fn the_prompt_is_long_enough_for_later_benchmarks() {
        assert!(Tokenizer::gpt2().encode(PROMPT).len() >= 128);
    }

    #[test]
    fn every_run_is_recorded_and_the_warm_up_is_not() {
        let tiny = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/tiny");
        let model = Gpt2::load(tiny).unwrap();
        let report = run(&model, &[1, 2, 3], 4, 3);
        assert_eq!(report.prompt_seconds.len(), 3);
        assert_eq!(report.generate_seconds.len(), 3);

        // The first new token ends the prompt step, then 4 more are written.
        let mut expected = vec![1, 2, 3];
        for _ in 0..5 {
            expected.push(argmax(&model.next_logits(&expected)));
        }
        assert_eq!(report.output, expected[3..]);
    }

    #[test]
    fn each_step_gets_its_own_time() {
        let tiny = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/tiny");
        let model = Gpt2::load(tiny).unwrap();
        // Reading 3 tokens against 50 more, one by one: the order is certain,
        // whatever the speed of the computer.
        let report = run(&model, &[1, 2, 3], 50, 5);
        assert!(median(&report.prompt_seconds) > 0.0);
        assert!(median(&report.generate_seconds) > median(&report.prompt_seconds));
    }

    #[test]
    fn saved_timings_are_not_mixed_up() {
        let report = Report {
            prompt_tokens: 3,
            new_tokens: 1,
            prompt_seconds: vec![0.5],
            generate_seconds: vec![0.25],
            output: vec![7, 8],
        };
        let saved = report.to_json();
        assert_eq!(saved["prompt_tokens"], 3);
        assert_eq!(saved["new_tokens"], 1);
        assert_eq!(saved["prompt_seconds"], json!([0.5]));
        assert_eq!(saved["generate_seconds"], json!([0.25]));
        assert_eq!(saved["output"], json!([7, 8]));
    }
}
