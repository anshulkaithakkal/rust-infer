//! Turns text into GPT-2 token IDs and back, using byte-pair encoding.
//!
//! Text is first split into word-like pieces. Each piece starts as single
//! bytes, then the most important adjacent pair is merged again and again until
//! no known pair is left. Starting from bytes means any input can be encoded:
//! there is no "unknown" token.

use std::collections::HashMap;

use fancy_regex::Regex;

const VOCAB: &str = include_str!("../assets/gpt2/vocab.json");
const MERGES: &str = include_str!("../assets/gpt2/merges.txt");

/// OpenAI's own pattern. A leading space belongs to the word after it, which is
/// why " cat" and "cat" are different tokens.
const PIECES: &str = r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+";

/// Marks the end of a document. `encode` never produces it from text.
pub const END_OF_TEXT: u32 = 50256;

struct Merge {
    /// Position in the merge list. Lower merges first.
    rank: usize,
    id: u32,
}

pub struct Tokenizer {
    pieces: Regex,
    byte_ids: [u32; 256],
    merges: HashMap<(u32, u32), Merge>,
    /// The bytes each token stands for, indexed by ID.
    tokens: Vec<Vec<u8>>,
}

impl Tokenizer {
    /// Builds the GPT-2 tokenizer from the files compiled into the binary.
    pub fn gpt2() -> Self {
        // Only a broken build could make these fail, so they are not errors a
        // caller could handle.
        let vocab: HashMap<String, u32> =
            serde_json::from_str(VOCAB).expect("vocab.json is valid JSON");

        let byte_of = printable_bytes();
        let mut byte_ids = [0; 256];
        for (c, byte) in &byte_of {
            byte_ids[*byte as usize] = vocab[&c.to_string()];
        }

        let mut tokens = vec![Vec::new(); vocab.len()];
        for (token, id) in &vocab {
            tokens[*id as usize] = token.chars().map(|c| byte_of[&c]).collect();
        }

        let merges = MERGES
            .lines()
            .skip(1) // version line
            .filter_map(|line| line.split_once(' '))
            .enumerate()
            .map(|(rank, (a, b))| {
                let id = vocab[&format!("{a}{b}")];
                ((vocab[a], vocab[b]), Merge { rank, id })
            })
            .collect();

        Self {
            pieces: Regex::new(PIECES).expect("the pattern is valid"),
            byte_ids,
            merges,
            tokens,
        }
    }

    pub fn vocab_size(&self) -> usize {
        self.tokens.len()
    }

    pub fn encode(&self, text: &str) -> Vec<u32> {
        let mut ids = Vec::new();
        for piece in self.pieces.find_iter(text) {
            let piece = piece.expect("the pattern does not backtrack deeply");
            ids.extend(self.merge(piece.as_str().as_bytes()));
        }
        ids
    }

    /// Returns the bytes behind some tokens. They are not always valid UTF-8 on
    /// their own, because one character can be split across several tokens.
    ///
    /// Panics if an ID is not in the vocabulary.
    pub fn decode(&self, ids: &[u32]) -> Vec<u8> {
        ids.iter()
            .flat_map(|&id| &self.tokens[id as usize])
            .copied()
            .collect()
    }

    fn merge(&self, piece: &[u8]) -> Vec<u32> {
        let mut ids: Vec<u32> = piece.iter().map(|&b| self.byte_ids[b as usize]).collect();
        loop {
            let best = ids
                .windows(2)
                .filter_map(|w| self.merges.get(&(w[0], w[1])).map(|m| (m, (w[0], w[1]))))
                .min_by_key(|(m, _)| m.rank);
            let Some((merge, pair)) = best else {
                return ids;
            };
            // Replace every occurrence of the pair, left to right.
            let mut merged = Vec::with_capacity(ids.len());
            let mut i = 0;
            while i < ids.len() {
                if i + 1 < ids.len() && (ids[i], ids[i + 1]) == pair {
                    merged.push(merge.id);
                    i += 2;
                } else {
                    merged.push(ids[i]);
                    i += 1;
                }
            }
            ids = merged;
        }
    }
}

/// The vocabulary files write every byte as a visible character: printable
/// bytes as themselves, and the rest (spaces, control codes) as the characters
/// from U+0100 up. This maps those characters back to bytes.
fn printable_bytes() -> HashMap<char, u8> {
    let mut hidden = 0x100..;
    (0..=255)
        .map(|byte: u8| {
            let c = match byte {
                b'!'..=b'~' | 0xA1..=0xAC | 0xAE..=0xFF => char::from(byte),
                _ => hidden.next().and_then(char::from_u32).expect("in range"),
            };
            (c, byte)
        })
        .collect()
}

/// Joins decoded tokens into text as they arrive, holding back the start of a
/// character until the token with the rest of it comes in.
#[derive(Default)]
pub struct TextStream {
    waiting: Vec<u8>,
}

impl TextStream {
    /// Adds bytes and returns the text that is complete so far. Bytes that can
    /// never become a character turn into the replacement character.
    pub fn push(&mut self, bytes: &[u8]) -> String {
        self.waiting.extend(bytes);
        let mut text = String::new();
        loop {
            match std::str::from_utf8(&self.waiting) {
                Ok(valid) => {
                    text.push_str(valid);
                    self.waiting.clear();
                    return text;
                }
                Err(e) => {
                    let valid = e.valid_up_to();
                    text.push_str(&String::from_utf8_lossy(&self.waiting[..valid]));
                    let Some(bad) = e.error_len() else {
                        // Cut off mid-character: wait for more.
                        self.waiting.drain(..valid);
                        return text;
                    };
                    text.push(char::REPLACEMENT_CHARACTER);
                    self.waiting.drain(..valid + bad);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::TextStream;

    #[test]
    fn split_characters_are_held_until_complete() {
        let mut stream = TextStream::default();
        let globe = "\u{1F30D}".as_bytes();
        assert_eq!(stream.push(&globe[..2]), "");
        assert_eq!(stream.push(&globe[2..]), "\u{1F30D}");
    }

    #[test]
    fn impossible_bytes_do_not_block_what_follows() {
        let mut stream = TextStream::default();
        assert_eq!(stream.push(b"a\xFFb"), "a\u{FFFD}b");
    }
}
