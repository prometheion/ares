//! DeepSeek-V4.1-Flash's DSpark drafter: its description, tensors by role and
//! made-up file.

use std::path::PathBuf;

use ares_gguf::Gguf;
use ares_model::deepseek41::Config as MainConfig;
use ares_model::deepseek41::Error;
use ares_model::deepseek41::dspark::{Config, Synthetic, Weights};
use ares_model::deepseek41::synthetic::{Shape as MainShape, Synthetic as MainSynthetic};
use ares_model::files::FileError;

fn open(name: &str, bytes: Vec<u8>) -> Gguf {
    let path = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join(format!("dspark-{name}.gguf"));
    std::fs::write(&path, bytes).expect("the test directory is writable");
    Gguf::open(&path).expect("the writer makes a valid file")
}

#[test]
fn the_description_reads_its_own_file_and_the_main_file() {
    let main_gguf = open("main", MainSynthetic::tiny(1).bytes());
    let main = MainConfig::from_gguf(&main_gguf).expect("the main model's description");
    let drafter = Synthetic::tiny(1);
    let gguf = open("drafter", drafter.bytes());
    let c = Config::from_gguf(&gguf).expect("the drafter's description");
    assert_eq!(c.n_layer, 3);
    assert_eq!((c.n_embd, c.n_ff, c.n_vocab), (64, 18, 97));
    assert_eq!((c.n_head, c.n_head_kv, c.head_dim, c.rope_dim), (12, 1, 40, 16));
    assert_eq!((c.rope_base, c.eps), (10_000.0, 1e-5));
    assert_eq!((c.q_lora_rank, c.output_groups, c.output_lora_rank), (20, 4, 14));
    assert_eq!((c.window, c.block), (11, 15));
    assert_eq!(c.target_layers, vec![6, 7]);
    assert_eq!((c.noise_token, c.markov_rank), (71, 30));
    assert_eq!((c.experts.count, c.experts.used, c.experts.ff), (25, 19, 18));
    assert_eq!(c.experts.shared, 1);
    assert_eq!(c.experts.weights_scale, 1.5);
    assert!(c.experts.weights_norm && c.experts.gating_func == 4);
    assert_eq!((c.hc.count, c.hc.sinkhorn_iterations), (9, 21));
    assert_eq!(c.hc.epsilon, 1e-6);
    assert!(c.hc.single_pass && c.sample_from_anchor && c.has_confidence_head);
    assert_eq!(c.clamp_exp.len(), 3);
    assert_eq!(c.clamp_shexp.len(), 3);
    c.check_main(&main).expect("the made-up drafter matches the made-up main model");

    // The main file's own DSpark description is checked.
    let mut bad_shape = MainShape::tiny();
    bad_shape.dspark.as_mut().expect("dspark").markov_rank = 31;
    let bad_gguf = open("main-markov", MainSynthetic { shape: bad_shape, seed: 1 }.bytes());
    let bad = MainConfig::from_gguf(&bad_gguf).expect("the changed main description");
    let err = c.check_main(&bad).expect_err("the Markov ranks differ");
    assert!(err.to_string().contains("Markov rank"), "{err}");

    let mut none_shape = MainShape::tiny();
    none_shape.dspark = None;
    let none_gguf = open("main-none", MainSynthetic { shape: none_shape, seed: 1 }.bytes());
    let none = MainConfig::from_gguf(&none_gguf).expect("a main model without DSpark");
    let err = c.check_main(&none).expect_err("the main model says nothing of DSpark");
    assert!(err.to_string().contains("no deepseek41.dspark"), "{err}");
}

#[test]
fn the_tensors_load_by_role_and_a_wrong_shape_is_refused_by_name() {
    let drafter = Synthetic::tiny(1);
    let gguf = open("weights", drafter.bytes());
    let c = Config::from_gguf(&gguf).expect("the description");
    let w = Weights::load(&gguf, &c).expect("every tensor loads by its role");
    assert_eq!((w.fc.cols(), w.fc.rows()), (c.target_layers.len() * c.n_embd, c.n_embd));
    assert_eq!(w.enc_output_norm.len(), c.n_embd);
    assert_eq!(w.output_norm.len(), c.n_embd);
    assert_eq!((w.markov_w1.cols(), w.markov_w1.rows()), (c.markov_rank, c.n_vocab));
    assert_eq!((w.markov_w2.cols(), w.markov_w2.rows()), (c.markov_rank, c.n_vocab));
    assert_eq!(w.conf_proj.len(), c.n_embd + c.markov_rank);
    assert_eq!(w.layers.len(), c.n_layer);
    let q_dim = c.n_head * c.head_dim;
    let group_cols = q_dim / c.output_groups;
    let o_lora = c.output_groups * c.output_lora_rank;
    for layer in &w.layers {
        assert_eq!((layer.q_a.cols(), layer.q_a.rows()), (c.n_embd, c.q_lora_rank));
        assert_eq!((layer.q_b.cols(), layer.q_b.rows()), (c.q_lora_rank, q_dim));
        assert_eq!((layer.kv.cols(), layer.kv.rows()), (c.n_embd, c.head_dim));
        assert_eq!((layer.output_a.cols(), layer.output_a.rows()), (group_cols, o_lora));
        assert_eq!((layer.output_b.cols(), layer.output_b.rows()), (o_lora, c.n_embd));
        assert_eq!(layer.attn_sinks.len(), c.n_head);
        assert_eq!(layer.q_a_norm.len(), c.q_lora_rank);
        assert_eq!(layer.kv_a_norm.len(), c.head_dim);
        assert_eq!(layer.moe.router_bias.len(), c.experts.count);
        assert_eq!(layer.moe.gate_exps.n_expert(), c.experts.count);
        let expert = layer.moe.gate_exps.expert(0);
        assert_eq!((expert.cols(), expert.rows()), (c.n_embd, c.experts.ff));
    }

    // A file with fewer layers lacks the tensor the description names.
    let mut two = drafter.config.clone();
    two.n_layer = 2;
    two.clamp_exp.truncate(2);
    two.clamp_shexp.truncate(2);
    let two_gguf = open("two-layers", Synthetic { config: two, seed: 1 }.bytes());
    let err = Weights::load(&two_gguf, &c).expect_err("layer 2 is missing");
    assert!(
        matches!(&err, Error::File(FileError::MissingTensor { name })
            if name.starts_with("blk.2.")),
        "{err}"
    );

    // A description with another Markov rank refuses the tensors by shape.
    let mut wrong = c.clone();
    wrong.markov_rank += 1;
    let err = Weights::load(&gguf, &wrong).expect_err("the rank is wrong");
    assert!(
        matches!(&err, Error::File(FileError::TensorShape { name, .. })
            if name == "markov_w1.weight"),
        "{err}"
    );
}
