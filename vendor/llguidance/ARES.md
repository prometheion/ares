# llguidance 1.9.1 in Ares

Version: crates.io llguidance 1.9.1, .crate sha256 `04ede1356c8ee73a0d29ef573dbeb2123a1667cfc3ebfc7e2c41346a6e92c3c8`.
Why: a few KB of schema can make the engine clone schemas into gigabytes; a walk beside it could not know what it copies, so the limit lives where the copies are made.
Files: `src/`, `build.rs`, `llguidance.h` (build.rs copies it), `Cargo.toml`, `LICENSE`, `README.md` are crates.io's, unchanged; top-level tests, benches and other files are left out.
Patch: `// Ares:` marks the changes in `src/json/schema.rs`, `src/json/shared_context.rs` and `src/json/compiler.rs`: copied schema bytes are counted and bounded before every copy; two plain schemas of different kinds answer `incompatible types` without a copy (`plainly_apart`); `patternProperties` comparisons cost the cube of their count over one schema (at most 32 << 20, `ARES_MOST_COMPARED`); an object with more than 21,845 required members is refused before ordering; `ordered_sequence` is keyed by the rest length (one cache per list); schema pattern errors keep derivre's reason. Merged patterns are bounded in `vendor/derivre`, not in `compiler.rs`.
New version: copy the new crate's files here, port the `// Ares:` hunks, update the checksum here and `Cargo.lock`, and update `THIRD-PARTY-NOTICES`.
