#!/usr/bin/env python3
"""Checks that the DSpark tests catch each mutation of reference.rs.

Run from the repository root: python3 tools/deepseek41-reference/mutate-dspark.py
Optional arguments name mutations to run; MUTATE_TEST_CMD overrides the test
command (default: cargo test -p ares-model --test deepseek41_dspark).
"""
import os
import shlex
import subprocess
import sys
from pathlib import Path

root = Path(
    subprocess.run(
        ["git", "rev-parse", "--show-toplevel"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
)
file = root / "crates/model/src/deepseek41/dspark/reference.rs"
original = file.read_text()
mutations = {
    "ring_window_minus1": (
        "+ self.window as u64 >= u64::from(p0))",
        "+ self.window as u64 > u64::from(p0))",
    ),
    "ring_window_plus1": (
        "+ self.window as u64 >= u64::from(p0))",
        "+ self.window as u64 + 1 >= u64::from(p0))",
    ),
    "ring_includes_p0": ("*pos < p0 &&", "*pos <= p0 &&"),
    "markov_prev_anchor_always": ("prev = best;", "prev = anchor;"),
    "conf_normed_hidden": (
        "for (d, &v) in hidden.iter().enumerate() {\n                logit",
        "for (d, &v) in normed.iter().enumerate() {\n                logit",
    ),
    "noise_token_plus1": (
        "std::iter::repeat_n(c.noise_token, c.block - 1)",
        "std::iter::repeat_n((c.noise_token + 1) % c.n_vocab as u32, c.block - 1)",
    ),
    "tie_higher_id": ("if *out > best_value {", "if *out >= best_value {"),
    "conf_without_markov": (
        "logit += f64::from(v) * f64::from(self.weights.conf_proj[n + d]);",
        "logit += 0.0 * f64::from(v);",
    ),
    "seed_no_enc_norm": (
        "let main_x = self.rms(&z, &self.weights.enc_output_norm);",
        "let main_x = z.clone();",
    ),
    "rope_pos_off_by_one_seed": (
        "rope_apply(&mut kv[c.head_dim - c.rope_dim..], &self.freqs, pos as usize, false);\n"
        "                if self.rounding",
        "rope_apply(&mut kv[c.head_dim - c.rope_dim..], &self.freqs, pos as usize + 1, false);\n"
        "                if self.rounding",
    ),
}

only = sys.argv[1:] or list(mutations)
command = shlex.split(
    os.environ.get(
        "MUTATE_TEST_CMD", "cargo test -p ares-model --test deepseek41_dspark"
    )
)
try:
    for name in only:
        before, after = mutations[name]
        if original.count(before) != 1:
            print(name, "PATTERN COUNT", original.count(before))
            continue
        file.write_text(original.replace(before, after))
        result = subprocess.run(command, capture_output=True, text=True, cwd=root)
        output = result.stdout + result.stderr
        failures = [
            line for line in output.splitlines() if line.startswith("test ") and "FAILED" in line
        ]
        if result.returncode == 0:
            print(name, "SURVIVED (tests pass)", flush=True)
        elif failures:
            caught = "; ".join(line[5:60] for line in failures)
            print(name, "caught by: " + caught, flush=True)
        else:
            print(name, "BUILD?", flush=True)
finally:
    file.write_text(original)
