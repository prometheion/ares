//! The texts of the self-check's scenarios: made up here, the same on every
//! machine and in every build, so that two reports read the same prompts.
//!
//! A text is a report of numbered sections whose sentences are drawn from
//! word lists by a seeded generator. It reads as English to a tokenizer and a
//! model, and it repeats no passage, so that neither the prompt cache nor the
//! n-gram drafter finds more in it than in a real document. How fast a step
//! runs does not depend on what the text says; how often drafts are accepted
//! does, which is why the scenarios ask for essays on fixed subjects, a new one
//! for each request, rather than a continuation of this text.

/// A xorshift generator: the same seed gives the same text.
struct Draw(u64);

impl Draw {
    fn new(seed: u64) -> Self {
        // Zero is the one state xorshift never leaves.
        Self(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1)
    }

    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    fn below(&mut self, n: usize) -> usize {
        ((self.next() >> 16) % n as u64) as usize
    }

    fn pick<'a>(&mut self, words: &[&'a str]) -> &'a str {
        words[self.below(words.len())]
    }
}

const NAMES: &[&str] = &[
    "Amara", "Bruno", "Chen", "Dalia", "Emil", "Farah", "Goran", "Hana", "Ivo", "Jonas", "Keiko",
    "Lars", "Mira", "Nadia", "Oskar", "Priya", "Quentin", "Rosa", "Stefan", "Tamar", "Ulla",
    "Viktor", "Wen", "Yusuf", "Zora",
];

const PLACES: &[&str] = &[
    "the northern depot",
    "Lisbon",
    "the river valley",
    "the old harbour",
    "Tampere",
    "the coastal plant",
    "Graz",
    "the test field",
    "the eastern quarry",
    "Valparaiso",
    "the hill station",
    "Bergen",
    "the main workshop",
    "Kraków",
    "the delta farms",
    "Osaka",
    "the second laboratory",
    "Nairobi",
    "the mountain pass",
    "Ghent",
];

const ADJECTIVES: &[&str] = &[
    "narrow", "heavy", "early", "quiet", "steady", "worn", "careful", "broad", "uneven", "fresh",
    "costly", "simple", "fragile", "sturdy", "slow", "bright", "damp", "dense", "hollow", "plain",
];

const NOUNS: &[&str] = &[
    "valve", "pump", "beam", "cable", "survey", "schedule", "sample", "ledger", "furnace",
    "turbine", "bearing", "channel", "frame", "gauge", "pipeline", "roof", "sensor", "mould",
    "lever", "spindle", "boiler", "crane", "filter", "hinge",
];

const MATERIALS: &[&str] = &[
    "steel",
    "granite",
    "copper",
    "clay",
    "oak",
    "concrete",
    "glass",
    "brass",
    "limestone",
    "cast iron",
    "basalt",
    "hemp rope",
    "zinc",
    "slate",
];

const VERBS_PAST: &[&str] = &[
    "inspected",
    "replaced",
    "measured",
    "repaired",
    "recorded",
    "tested",
    "moved",
    "cleaned",
    "rebuilt",
    "weighed",
    "sealed",
    "adjusted",
    "painted",
    "loaded",
    "examined",
    "reinforced",
];

const VERBS_PRESENT: &[&str] = &[
    "holds", "bends", "cools", "wears", "drifts", "settles", "rattles", "leaks", "warms", "shifts",
    "stiffens", "sags",
];

const COMPARATIVES: &[&str] = &[
    "faster",
    "slower",
    "more evenly",
    "less often",
    "more sharply",
    "more quietly",
    "more than twice as fast",
    "a little later",
];

const UNITS: &[&str] = &["kilograms", "metres", "litres", "tonnes", "hours", "millimetres"];

const TOPICS: &[&str] = &[
    "Maintenance of the pumps",
    "The spring survey",
    "Costs and deliveries",
    "Repairs after the storm",
    "Measurements at the river",
    "The new furnace",
    "Training of the crews",
    "Stores and tools",
    "Notes on the foundations",
    "The winter schedule",
    "Water supply",
    "Load tests of the beams",
];

const CONNECTIVES: &[&str] = &[
    "Afterwards",
    "Meanwhile",
    "In the same week",
    "By contrast",
    "As a result",
    "Later",
    "On the following day",
    "At first",
    "For this reason",
    "Despite the weather",
];

fn capitalise(text: &str) -> String {
    let mut chars = text.chars();
    match chars.next() {
        Some(first) => first.to_uppercase().chain(chars).collect(),
        None => String::new(),
    }
}

fn sentence(draw: &mut Draw) -> String {
    match draw.below(6) {
        0 => format!(
            "The {} {} at {} {} {}.",
            draw.pick(ADJECTIVES),
            draw.pick(NOUNS),
            draw.pick(PLACES),
            draw.pick(VERBS_PRESENT),
            draw.pick(COMPARATIVES),
        ),
        1 => format!(
            "In {}, {} {} {} {} of {} near {}.",
            1890 + draw.below(130),
            draw.pick(NAMES),
            draw.pick(VERBS_PAST),
            12 + draw.below(980),
            draw.pick(UNITS),
            draw.pick(MATERIALS),
            draw.pick(PLACES),
        ),
        2 => format!(
            "{}'s crew {} the {} and found that it {} {} than the {} one.",
            draw.pick(NAMES),
            draw.pick(VERBS_PAST),
            draw.pick(NOUNS),
            draw.pick(VERBS_PRESENT),
            draw.pick(COMPARATIVES),
            draw.pick(ADJECTIVES),
        ),
        3 => format!(
            "{}, {} {} the {} {} with {} parts of {}.",
            draw.pick(CONNECTIVES),
            draw.pick(NAMES),
            draw.pick(VERBS_PAST),
            draw.pick(ADJECTIVES),
            draw.pick(NOUNS),
            2 + draw.below(40),
            draw.pick(MATERIALS),
        ),
        4 => format!(
            "{} of {} were {} at {}, {} {}.",
            capitalise(&format!("{} {}", 3 + draw.below(300), draw.pick(UNITS))),
            draw.pick(MATERIALS),
            draw.pick(VERBS_PAST),
            draw.pick(PLACES),
            draw.pick(&["which was", "though it was", "and that was"]),
            draw.pick(&["expected", "unusual", "too much", "barely enough", "a record"]),
        ),
        _ => format!(
            "A {} {} of {} {} the {} {}.",
            draw.pick(ADJECTIVES),
            draw.pick(NOUNS),
            draw.pick(MATERIALS),
            draw.pick(&["replaced", "now supports", "rests on", "was tied to", "lies under"]),
            draw.pick(NOUNS),
            draw.pick(&["by the gate", "in the cellar", "on the east side", "behind the shed"]),
        ),
    }
}

/// A made-up report of at least `chars` characters, the same for the same
/// `seed`.
pub(crate) fn document(seed: u64, chars: usize) -> String {
    let mut draw = Draw::new(seed);
    let mut text = String::with_capacity(chars + 1024);
    let mut section = 1;
    while text.len() < chars {
        text.push_str(&format!("Section {section}: {}\n\n", draw.pick(TOPICS)));
        for _ in 0..2 + draw.below(3) {
            for i in 0..4 + draw.below(4) {
                if i > 0 {
                    text.push(' ');
                }
                text.push_str(&sentence(&mut draw));
            }
            text.push_str("\n\n");
        }
        section += 1;
    }
    text
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_seed_gives_the_same_text_and_another_a_different_one() {
        let a = document(1, 20_000);
        assert_eq!(a, document(1, 20_000));
        assert_ne!(a, document(2, 20_000));
        assert!(a.len() >= 20_000);
        assert!(a.starts_with("Section 1: "));
    }

    #[test]
    fn the_text_repeats_no_long_passage() {
        // No sentence of a long text stands in it twice: the prompt cache and
        // the n-gram drafter would otherwise find in it what a real document
        // does not give them.
        let text = document(7, 200_000);
        let sentences: Vec<&str> =
            text.split(". ").filter(|s| s.split_whitespace().count() >= 8).collect();
        let distinct: std::collections::HashSet<&str> = sentences.iter().copied().collect();
        let repeated = sentences.len() - distinct.len();
        assert!(
            repeated * 100 <= sentences.len(),
            "{repeated} of {} sentences stand twice",
            sentences.len()
        );
    }

    #[test]
    fn a_longer_text_starts_as_the_shorter_one() {
        // A prompt of 8k tokens is the one of 2k and more: their prefill
        // reads the same text.
        let short = document(3, 10_000);
        let long = document(3, 50_000);
        assert!(long.starts_with(&short));
    }
}
