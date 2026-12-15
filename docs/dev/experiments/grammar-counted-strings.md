# Counted strings in the grammar of calls (#141)

2026-12-14, `mask_cost` of `ares-grammar` (the 0.8B's 248,320 tokens), one core (`taskset -c 3`),
under other lanes' load (load 16 to 25, so the numbers are a few times those of an idle machine;
the ratios hold), release build. A step's mask along random walks through the grammar, 1000 steps.

| Grammar | Median mask | Slicer | Trie nodes walked |
| --- | --- | --- | --- |
| a string argument, no rules | 0.003 ms | | |
| `minLength: 20` | 0.002 ms | | |
| `minLength: 1`, `maxLength: 4000` | 1.84 ms | none applied | 591,499 (the whole trie) |
| the same string as a quoted JSON string (`json_schema`) | 0.047 ms | 1 applied | 9,285 |

## Why a bound on the maximum costs what it does

The engine (llguidance) computes the mask of a state by walking the vocabulary's trie. It caches
the mask of the last state only, which is why a string with no bound (the same lexer state at every
character) costs 3 µs. A counted repeat is a different state at every character (`.{0,3999}`,
`.{0,3998}`, ...), so every step is a walk. The engine's slicer avoids the walk where the state's
language contains one of a few precomputed token sets (`[^"\\\x00-\x1F\x7F]{1,30}` among them, for
the strings of JSON): the tokens of the set are taken from a table and only the rest is walked. That
is what makes a quoted JSON string with `maxLength: 4000` cost 0.05 ms.

The raw string of a call is that counted lexeme joined by `&` to the negations that keep the closing
tag out of the text (`strings::before`). The engine checks containment only for a lexeme of a
counted repeat that has no negation in it, so the slicer never applies and the whole trie is
walked: 1.84 ms.

Tried and measured, no use:

- Extra slices for the engine's slicer (`[^<]{1,10}` and `[^<]{1,30}`, contained in the string's
  language wherever the closing tag has a `<`): the engine's statistics say no slice was applied to the
  state with the negations (1.8 ms either way). Applied to a counted lexeme without negations they work
  (`[^<]{1,4000}`: 10 ms without them, 0.036 ms with them), but a raw string has the negations.
- The same lexeme as a token (`S: ... & ~...`) in place of the lazy `suffix` lexeme: the same cost.

## What brings it to a plain string's cost (built, 2026-12-15)

The count has to leave the engine's state. The grammar of calls is compiled twice (`Compiler::compile`):
the exact grammar, and a twin with the upper bound taken away from every string that may be longer than
twice the longest token (`strings::unbounded`; `(?s:.{1,4000})` becomes `(?s:.{1,})`, nothing else
changes). The twin is one lexer state for all the characters of a long string, so the engine caches its
mask. A `Cursor` takes both grammars the same tokens (the twin accepts every text the exact grammar
does) and follows the reply's text for where it stands in such a string (`Scan`: the opening text of
the value, the bytes since, its closing text). While the string is at least as many bytes from its bound
as the longest token has (128 in the 0.8B's vocabulary), no token can reach the bound, the two masks are
equal, and the twin's is used; in the last 128 characters, and in a string with a bound under 256, the
exact grammar's. The masks are compared along texts through the bound in
`a_counted_string_has_the_masks_of_its_bounds_far_from_them_and_near_them` (`crates/grammar/tests/calls.rs`).

An earlier version probed the exact matcher with a run of letter tokens instead of following the text.
It gave the same masks but exhausted the exact matcher's lexer fuel: the engine sets the fuel (200,000)
only when it works a mask out, a matcher that only takes tokens lives on what the compilation left (a
few thousand points), and a counted string costs it about 6 points a byte, so the exact matcher failed
with "too many expressions constructed" after about 1,100 characters, for good. The cursor now gives the
exact matcher a mask of its own (`Cursor::refuel`) at its start and after every 4,096 bytes it took.

Measured (`mask_cost`, one core, under load, 2,000 steps over 5 random walks, the 0.8B's vocabulary):

| Grammar | Mask, median | p90 | Taking the token | Compile |
| --- | --- | --- | --- | --- |
| a string, `minLength: 1`, `maxLength: 4000`, exact grammar only (before) | 2.16 ms | 4.2 ms | 0.008 ms | 3.2 ms |
| the same with the twin | 0.009 ms | 0.012 ms | 0.052 ms | 8.4 ms |
| a string, no bound | 0.005 ms | 0.008 ms | 0.005 ms | 1.1 ms |
| `maxLength: 300`, exact only | 1.98 ms | 2.07 ms | 0.002 ms | 2.0 ms |
| the same with the twin | 0.005 ms (60 % of the masks) | 2.05 ms | 0.005 ms | 2.1 ms |

The mask is 240 times cheaper and within 2 times of a string with no bound. Taking the token costs the
twin more than the plain string (the exact matcher walks the counted states without a mask having built
them: about 0.05 ms a token), so a step with a 4000-character bound costs about 0.06 ms against 0.01 for
a plain string and 2.2 before. The compile takes up to twice as long, only for a grammar with such a
string. A string within 128 characters of its bound, and one with a bound under 256, keep the exact
masks (a step of about 2 ms).
