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

## What would bring it to a plain string's cost

The count has to leave the engine's state, or the negation has to leave the lexeme:

1. **Two grammars in step.** One with the bound (exact), one without its maximum (cheap, cached). At
   a row where the exact grammar still takes a run of letters as long as the longest token, the
   masks are the same (no token can pass the bound), so the cheap grammar's mask is used; near the
   bound the exact grammar's is. The probe costs one trial consumption of the run per row.
2. A change in llguidance so that containment holds for a state with negations (upstream).

Neither is built. The cost is paid only by a string argument of a tool with a `maxLength`
(a `minLength` alone costs nothing, and a quoted JSON string with either is served by the slicer).
