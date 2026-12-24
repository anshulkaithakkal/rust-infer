//! Picks the next token from the model's scores.

use crate::ops::softmax;

pub struct Sampler {
    /// 0 always takes the best score. Higher values take more risks.
    pub temperature: f32,
    /// Only the `top_k` best scores can be picked. 0 means no limit.
    pub top_k: usize,
    state: u64,
}

impl Sampler {
    /// The same seed always gives the same choices.
    pub fn new(temperature: f32, top_k: usize, seed: u64) -> Self {
        // Mix the seed (SplitMix64), so that nearby seeds behave differently.
        // The generator below cannot start from 0.
        let mut z = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        Self {
            temperature,
            top_k,
            state: (z ^ (z >> 31)).max(1),
        }
    }

    pub fn sample(&mut self, logits: &[f32]) -> u32 {
        if self.temperature == 0.0 {
            return argmax(logits);
        }
        let mut order: Vec<u32> = (0..logits.len() as u32).collect();
        let score = |i: &u32| logits[*i as usize];
        if self.top_k > 0 && self.top_k < order.len() {
            order.select_nth_unstable_by(self.top_k, |a, b| score(b).total_cmp(&score(a)));
            order.truncate(self.top_k);
        }
        let mut chances: Vec<f32> = order.iter().map(|i| score(i) / self.temperature).collect();
        softmax(&mut chances);

        // Lay the chances end to end from 0 to 1 and see where a dart lands.
        let mut dart = self.random();
        for (token, chance) in order.iter().zip(&chances) {
            dart -= chance;
            if dart < 0.0 {
                return *token;
            }
        }
        order[order.len() - 1] // rounding left the dart just past the end
    }

    /// A number from 0 up to but not including 1 (xorshift64*).
    fn random(&mut self) -> f32 {
        self.state ^= self.state >> 12;
        self.state ^= self.state << 25;
        self.state ^= self.state >> 27;
        let bits = self.state.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 40;
        bits as f32 / (1u32 << 24) as f32
    }
}

/// The position of the largest score. The first one wins a tie, as in PyTorch.
pub fn argmax(logits: &[f32]) -> u32 {
    let mut best = 0;
    for i in 1..logits.len() {
        if logits[i] > logits[best] {
            best = i;
        }
    }
    best as u32
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zero_temperature_takes_the_best() {
        let mut sampler = Sampler::new(0.0, 0, 7);
        assert_eq!(sampler.sample(&[0.1, 3.0, 2.9]), 1);
    }

    #[test]
    fn top_k_excludes_the_rest() {
        let mut sampler = Sampler::new(1.0, 2, 7);
        for _ in 0..1000 {
            assert!([1, 3].contains(&sampler.sample(&[0.0, 2.0, 1.0, 3.0])));
        }
    }

    #[test]
    fn choices_follow_the_probabilities() {
        // Scores ln(1) and ln(3) mean chances of 25% and 75%.
        let mut sampler = Sampler::new(1.0, 0, 7);
        let ones: u32 = (0..20_000).map(|_| sampler.sample(&[0.0, 3f32.ln()])).sum();
        let share = ones as f32 / 20_000.0;
        assert!((share - 0.75).abs() < 0.02, "got {share}");
    }

    #[test]
    fn the_seed_decides_everything() {
        let run = |seed| {
            let mut sampler = Sampler::new(1.0, 0, seed);
            (0..20)
                .map(|_| sampler.sample(&[0.0; 50]))
                .collect::<Vec<_>>()
        };
        assert_eq!(run(1), run(1));
        assert_ne!(run(1), run(2));
    }
}
