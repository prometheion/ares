//! The real Qwen3.8-27B and what llama.cpp computed for it. These tests need
//! files that are not in the repository and say so when they skip:
//!
//! - `ARES_TEST_QWEN38_27B`: Qwen3.8-27B-UD-Q4_K_S.gguf (configuration and
//!   table only; the reference is not run on it).

use ares_gguf::Gguf;
use ares_model::qwen35::{Config, Weights};
use common::helpers::env_path;

mod common;

#[test]
fn the_large_model_is_configured_as_its_file_says() {
    let Some(path) = env_path("ARES_TEST_QWEN38_27B") else { return };
    let gguf = Gguf::open(path).unwrap();
    let c = Config::from_gguf(&gguf).unwrap();
    assert_eq!((c.n_layer, c.n_embd, c.n_ff, c.n_vocab), (64, 5120, 17408, 248_320));
    assert_eq!((c.attention.n_head, c.attention.n_head_kv, c.attention.head_dim), (24, 4, 256));
    assert_eq!(
        (c.recurrent.n_k_heads, c.recurrent.n_v_heads, c.recurrent.conv_dim()),
        (16, 48, 10240)
    );
    assert_eq!(c.n_nextn, 1);
    assert_eq!(c.n_attention_layers(), 16);
    let w = Weights::load(&gguf, &c).unwrap();
    assert!(w.output.is_some());
    let nextn = w.nextn.expect("the file carries the next-token block");
    assert_eq!(nextn.eh_proj.cols(), 2 * 5120);
    assert!(nextn.shared_head_norm.is_some());
    assert!(nextn.embed_tokens.is_none() && nextn.shared_head_head.is_none());
}
