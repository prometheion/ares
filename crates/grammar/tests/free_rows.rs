//! The rows of a window a structure leaves free ([`ares_grammar::Guide::free_rows`]):
//! what lets a reply ask the model for drafts. The count must be what the masks
//! say, row for row: a row is free when it has no mask, or the mask of every
//! token but the end of a reply (in the reasoning of a structure without an
//! interrupt, or with a trigger).

mod common;

use ares_api::{Interrupt, Shape, Start, Structure};
use common::*;

const YES_NO: &str = r#"root ::= "yes" | "no""#;

/// One token for each byte.
fn bytes(text: &str) -> Vec<u32> {
    text.bytes().map(u32::from).collect()
}

fn structure(open: Option<&str>, close: Option<&str>, trigger: Option<&str>) -> Structure {
    interrupted(open, close, trigger, None)
}

/// A structure whose reasoning also ends at `interrupt`, which the same
/// grammar follows.
fn interrupted(
    open: Option<&str>,
    close: Option<&str>,
    trigger: Option<&str>,
    interrupt: Option<&str>,
) -> Structure {
    Structure {
        shape: Shape::Gbnf(YES_NO.into()),
        start: match close {
            Some(close) => {
                Start::AfterReasoning { open: open.map(str::to_owned), close: close.to_owned() }
            }
            None => Start::Reply,
        },
        trigger: trigger.map(str::to_owned),
        interrupt: interrupt
            .map(|text| Interrupt { text: text.to_owned(), shape: Shape::Gbnf(YES_NO.into()) }),
    }
}

/// Whether `mask` allows every token but the end of a reply.
fn unending(toy: &Toy, mask: &[u32]) -> bool {
    let allowed = allowed_tokens(mask);
    allowed.len() as u32 == toy.vocab.len() - 1 && !allowed.contains(&toy.eos)
}

/// Checks `free_rows` against the masks for every way to cut `text` into a
/// reply and the tokens of a window after it: the free rows are the rows from
/// the first on for which there is no mask, or the mask of every token but the
/// end where the structure leaves its reasoning free (no interrupt, or a
/// trigger). `text` is text the structure allows, so such a row is a row the
/// structure does not bind.
/// Returns the count for the cut after `reply` tokens.
fn check(toy: &Toy, structure: &Structure, text: &str, reply: usize) -> usize {
    let path = bytes(text);
    let mut counted = toy.compiler.guide(structure).expect("a guide");
    let free_thinking = structure.interrupt.is_none() || structure.trigger.is_some();
    let mut at_reply = None;
    for cut in 0..=path.len() {
        let (before, tokens) = path.split_at(cut);
        // A guide of its own for the masks: the one that counts is asked as
        // the conductor asks it, for a reply that grows.
        let mut masks = toy.compiler.guide(structure).expect("a guide");
        let want = (0..=tokens.len())
            .take_while(|&k| {
                masks
                    .mask(before, &tokens[..k])
                    .unwrap()
                    .is_none_or(|mask| free_thinking && unending(toy, &mask))
            })
            .count();
        let got = counted.free_rows(before, tokens).unwrap();
        assert_eq!(got, want, "{text:?} cut after {cut} tokens");
        // Fewer tokens of the same window: the same rows, as far as they go.
        for shorter in 0..tokens.len() {
            let got = counted.free_rows(before, &tokens[..shorter]).unwrap();
            assert_eq!(got, want.min(shorter + 1), "{text:?} cut after {cut}, {shorter} tokens");
        }
        if cut == reply {
            at_reply = Some(got);
        }
    }
    at_reply.expect("the cut is inside the text")
}

#[test]
fn the_rows_of_the_reasoning_are_free_up_to_the_one_after_its_closing_tag() {
    let toy = toy();
    let text = "hm, 1? </think>yes";
    let s = structure(None, Some("</think>"), None);
    // From the first token: every row up to the one that follows the tag's
    // last token, which is the first the grammar binds. The token that ends
    // the tag is itself picked by a free row.
    let tag_ends = text.find("</think>").unwrap() + "</think>".len();
    assert_eq!(check(&toy, &s, text, 0), tag_ends);
    // In the middle of the tag.
    assert_eq!(check(&toy, &s, text, tag_ends - 3), 3);
    // After it nothing is free, whatever follows.
    assert_eq!(check(&toy, &s, text, tag_ends), 0);
    assert_eq!(check(&toy, &s, text, tag_ends + 1), 0);
}

#[test]
fn the_rows_before_a_trigger_are_free_and_the_ones_after_it_are_not() {
    let toy = toy();
    let s = structure(None, None, Some("<call>"));
    let text = "let me <c see <call>no";
    let trigger_ends = text.find("<call>").unwrap() + "<call>".len();
    assert_eq!(check(&toy, &s, text, 0), trigger_ends);
    assert_eq!(check(&toy, &s, text, trigger_ends - 1), 1);
    assert_eq!(check(&toy, &s, text, trigger_ends), 0);
    // After the reasoning the answer waits for the trigger: both are free.
    let s = structure(None, Some("</think>"), Some("<call>"));
    let text = "think <call> </think>then <call>yes";
    assert_eq!(check(&toy, &s, text, 0), text.len() - "yes".len());
}

#[test]
fn a_reply_that_may_open_its_reasoning_is_free_only_if_it_waits_for_a_trigger() {
    let toy = toy();
    // Without a trigger the first tokens are held to the tag or the grammar.
    let s = structure(Some("<think>"), Some("</think>"), None);
    let text = "<think>so </think>no";
    assert_eq!(check(&toy, &s, text, 0), 0);
    assert_eq!(check(&toy, &s, text, "<thi".len()), 0);
    // Once the tag is whole the reasoning is free.
    let tag_ends = text.find("</think>").unwrap() + "</think>".len();
    assert_eq!(check(&toy, &s, text, "<think>".len()), tag_ends - "<think>".len());
    assert_eq!(check(&toy, &s, "yes", 0), 0);
    // With a trigger the reply is free from its first token, as reasoning or
    // as an answer.
    let s = structure(Some("<think>"), Some("</think>"), Some("<call>"));
    let text = "<think>so </think>well <call>no";
    assert_eq!(check(&toy, &s, text, 0), text.len() - "no".len());
    let text = "<thin air <call>yes";
    assert_eq!(check(&toy, &s, text, 0), text.len() - "yes".len());
}

#[test]
fn a_structure_that_binds_from_the_first_token_has_no_free_row() {
    let toy = toy();
    let s = structure(None, None, None);
    assert_eq!(check(&toy, &s, "yes", 0), 0);
    assert_eq!(check(&toy, &s, "no", 1), 0);
}

#[test]
fn an_interrupt_ends_the_free_rows_of_the_reasoning_where_it_stands() {
    let toy = toy();
    // With a trigger the reasoning is free, and the interrupt inside it binds
    // what follows like the closing tag and the trigger after it would.
    let s = interrupted(None, Some("</think>"), Some("<call>"), Some("<call>"));
    let text = "think <ca no <call>yes";
    let marker_ends = text.find("<call>").unwrap() + "<call>".len();
    assert_eq!(check(&toy, &s, text, 0), marker_ends);
    assert_eq!(check(&toy, &s, text, marker_ends - 2), 2);
    assert_eq!(check(&toy, &s, text, marker_ends), 0);
    let text = "think </think>then <call>no";
    assert_eq!(check(&toy, &s, text, 0), text.len() - "no".len());
}

#[test]
fn a_reply_that_has_to_reach_a_rule_may_not_end_while_it_thinks() {
    let toy = toy();
    // Without a trigger, with an interrupt or without, the reply may not end
    // in its thinking: every row of it carries the mask that keeps the end
    // tokens out.
    let text = "hm, 1? </think>yes";
    let tag_ends = text.find("</think>").unwrap() + "</think>".len();
    for (s, free) in [
        // With an interrupt (required or named tools) the rows stay bound,
        // as before the end was kept out: no row of the thinking is free.
        (interrupted(None, Some("</think>"), None, Some("<call>")), 0),
        // Without one (a schema or a grammar) they are free, as before.
        (structure(None, Some("</think>"), None), tag_ends),
    ] {
        let mut g = toy.compiler.guide(&s).expect("a guide");
        let thinking = bytes("hm, 1? ");
        let mask = g.mask(&thinking, &[]).unwrap().expect("a mask while it thinks");
        assert!(unending(&toy, &mask), "{s:?}");
        assert_eq!(g.admitted(&thinking, &[u32::from(b'a'), toy.eos]).unwrap(), 1);
        assert_eq!(check(&toy, &s, text, 0), free, "{s:?}");
    }
    let s = interrupted(None, Some("</think>"), None, Some("<call>"));
    for text in ["hm, 1? </think>yes", "hm <call>no"] {
        for reply in 0..text.len() {
            assert_eq!(check(&toy, &s, text, reply), 0, "{text:?} after {reply}");
        }
    }
    // With a trigger the reply need not reach the rule, and may end there.
    let s = structure(None, Some("</think>"), Some("<call>"));
    assert!(toy.compiler.guide(&s).unwrap().mask(&bytes("hm"), &[]).unwrap().is_none());
}
