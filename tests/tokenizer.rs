//! Compares token IDs with the reference GPT-2 tokenizer.
//! Regenerate the fixture with `python tools/make_tokenizer_fixture.py`.

use rust_infer::tokenizer::{END_OF_TEXT, Tokenizer};

fn cases() -> Vec<(String, Vec<u32>)> {
    let cases: Vec<serde_json::Value> =
        serde_json::from_str(include_str!("fixtures/tokenizer.json")).unwrap();
    cases
        .iter()
        .map(|case| {
            let ids = case["ids"].as_array().unwrap();
            (
                case["text"].as_str().unwrap().to_owned(),
                ids.iter().map(|id| id.as_u64().unwrap() as u32).collect(),
            )
        })
        .collect()
}

#[test]
fn ids_match_the_reference() {
    let tokenizer = Tokenizer::gpt2();
    let cases = cases();
    assert!(cases.len() > 20);
    for (text, ids) in cases {
        assert_eq!(tokenizer.encode(&text), ids, "for {text:?}");
    }
}

#[test]
fn decoding_restores_the_text() {
    let tokenizer = Tokenizer::gpt2();
    for (text, ids) in cases() {
        assert_eq!(tokenizer.decode(&ids), text.as_bytes(), "for {text:?}");
    }
}

#[test]
fn text_cannot_forge_the_end_marker() {
    let tokenizer = Tokenizer::gpt2();
    let ids = tokenizer.encode("<|endoftext|>");
    assert!(!ids.contains(&END_OF_TEXT));
    assert_eq!(tokenizer.decode(&ids), b"<|endoftext|>");
}

#[test]
fn long_whitespace_is_handled() {
    let tokenizer = Tokenizer::gpt2();
    let text = " ".repeat(20_000) + "x";
    assert_eq!(tokenizer.decode(&tokenizer.encode(&text)), text.as_bytes());
}
