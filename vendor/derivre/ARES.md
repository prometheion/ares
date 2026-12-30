# derivre 0.3.13 in Ares

Version: crates.io derivre 0.3.13, .crate sha256 `2a4fbc4bbc70b71fbf8f4d9270006e8b238b91c6179f8aad06b6d25589494347`.
Why: llguidance's lexer and JSON schema compiler are built on derivre, and one `And` derivative of its relevance check can multiply the branches of all merged patterns and take gigabytes.
Files: `src/`, `Cargo.toml`, `LICENSE` and `README.md` are crates.io's, unchanged; top-level tests and other files are left out.
Patch: `// Ares:` marks the changes in `src/relevance.rs` and `src/regex.rs`: a named bound (`ARES_MOST_BRANCHES`) on the branches of one derivative, returned as an error from the non-emptiness check, with `sym_deriv` cleared and no false containment entry left in the caches; a high-level `Regex` enters and stays in its error state.
New version: copy the new crate's files here, port the `// Ares:` hunks, update the checksum here and `Cargo.lock`, and update `THIRD-PARTY-NOTICES`.
