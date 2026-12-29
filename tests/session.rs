//! Checks that remembering what was read never changes a score. Scores are
//! compared bit for bit with the path that recomputes the whole text.

use std::panic::{AssertUnwindSafe, catch_unwind};

use rust_infer::model::Gpt2;
use rust_infer::session::Session;

/// The number of tokens the tiny model can read.
const CONTEXT: usize = 64;

fn tiny() -> Gpt2 {
    let model = Gpt2::load(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/tiny")).unwrap();
    assert_eq!(model.config.context, CONTEXT);
    model
}

/// A text without a pattern. Another `seed` gives another text.
fn text(seed: u32) -> Vec<u32> {
    (0..CONTEXT as u32)
        .map(|i| (i * i * 7 + i * 31 + seed) % 256)
        .collect()
}

/// `==` treats 0.0 and -0.0 as equal. Their bits differ.
fn bits(scores: &[f32]) -> Vec<u32> {
    scores.iter().map(|v| v.to_bits()).collect()
}

#[test]
fn any_way_of_cutting_the_text_gives_the_same_scores() {
    let model = tiny();
    let tokens = text(1);
    for pieces in [
        vec![CONTEXT],
        vec![1; CONTEXT],
        vec![CONTEXT - 1, 1],
        vec![1, CONTEXT - 1],
        vec![5, 1, 1, 20, 1, 36],
    ] {
        assert_eq!(pieces.iter().sum::<usize>(), CONTEXT, "fills the context");
        let mut session = Session::new(&model);
        for piece in &pieces {
            let start = session.position();
            let end = start + piece;
            let scores = session.next_logits(&tokens[start..end]);
            assert_eq!(session.position(), end);
            assert_eq!(
                bits(&scores),
                bits(&model.next_logits(&tokens[..end])),
                "after {end} tokens in pieces of {pieces:?}"
            );
        }
    }
}

#[test]
fn sessions_do_not_affect_each_other() {
    let model = tiny();
    let (a, b) = (text(1), text(2));
    let (mut session_a, mut session_b) = (Session::new(&model), Session::new(&model));
    for i in 0..CONTEXT {
        let scores = session_a.next_logits(&a[i..=i]);
        assert_eq!(bits(&scores), bits(&model.next_logits(&a[..=i])));
        let scores = session_b.next_logits(&b[i..=i]);
        assert_eq!(bits(&scores), bits(&model.next_logits(&b[..=i])));
    }

    // A new session remembers nothing of the full ones before it.
    drop((session_a, session_b));
    let scores = Session::new(&model).next_logits(&b[..3]);
    assert_eq!(bits(&scores), bits(&model.next_logits(&b[..3])));
}

#[test]
fn refused_tokens_leave_the_session_as_it_was() {
    let model = tiny();
    let tokens = text(1);
    let mut session = Session::new(&model);
    let refuses = |session: &mut Session, tokens: &[u32]| {
        let position = session.position();
        let result = catch_unwind(AssertUnwindSafe(|| session.next_logits(tokens)));
        assert!(result.is_err(), "{tokens:?} was accepted at {position}");
        assert_eq!(session.position(), position);
    };

    session.next_logits(&tokens[..CONTEXT - 1]);
    refuses(&mut session, &[]);
    refuses(&mut session, &[256]); // not in the vocabulary
    refuses(&mut session, &[1, 2]); // room for one more, not two

    let scores = session.next_logits(&tokens[CONTEXT - 1..]);
    assert_eq!(bits(&scores), bits(&model.next_logits(&tokens)));
    refuses(&mut session, &[1]);
}
