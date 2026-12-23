//! DSpark, a DFlash-family block drafter for DeepSeek-V4.1: its file, its
//! weights and the CPU reference of its forward pass.
//!
//! DSpark keeps three full DeepSeek-V4 blocks with hyper-connections, a
//! sliding-window attention over a shared 512-value K/V row, a 128-expert MoE
//! and, after the block pass, a Markov head and a confidence head. It reads
//! the target model's token embedding, output head and the mean of the four
//! hyper-connection streams entering layers 37, 38 and 39.

pub mod config;
pub mod reference;
pub mod weights;

pub use config::{ARCHITECTURE, Config, Experts, HyperConnection};
pub use reference::{Draft, Reference, State};
pub use weights::{ExpertStack, LayerWeights, Weights};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_real_file_when_named_parses_and_loads_its_tensors() {
        let Ok(path) = std::env::var("ARES_TEST_DSPARK_FILE") else { return };
        let gguf = ares_gguf::Gguf::open(std::path::Path::new(&path)).unwrap();
        let c = Config::from_gguf(&gguf).unwrap();
        assert_eq!(c.n_layer, 3);
        assert_eq!(c.block, 5);
        assert_eq!(c.target_layers, vec![37, 38, 39]);
        assert_eq!(c.noise_token, 128799);
        let w = Weights::load(&gguf, &c).unwrap();
        assert_eq!(w.layers.len(), 3);
        assert_eq!(w.markov_w1.rows(), 129280);
        assert_eq!(w.markov_w2.rows(), 129280);
        assert_eq!(w.conf_proj.len(), 5120 + 256);
        assert!(w.bytes() > 4_000_000_000);
    }
}
