//! `ares setup` as a script would run it: without a terminal it is refused before it looks at
//! anything, and says how to do without it.

use std::process::Stdio;

mod common;

#[test]
fn setup_without_a_terminal_is_refused_and_says_how_to_do_without() {
    let dir = common::scratch("setup-no-terminal");
    let output = common::process::ares()
        .arg("setup")
        .current_dir(&dir)
        .stdin(Stdio::null())
        .output()
        .unwrap();
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert_eq!(output.status.code(), Some(2), "{stderr}");
    assert!(
        stderr.starts_with("error: ares setup asks questions and needs a terminal"),
        "{stderr}"
    );
    assert!(stderr.contains("model = qwen3.8-27b and quant = UD-Q4_K_XL"), "{stderr}");
    assert!(output.stdout.is_empty());
    // Not even its log.
    assert_eq!(std::fs::read_dir(&dir).unwrap().count(), 0);
}
