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

/// Whether `gguf` is a DSpark drafter file: the `dflash` architecture with the
/// hyper-connection metadata or table that only DSpark carries.
pub fn is_dspark(gguf: &ares_gguf::Gguf) -> bool {
    gguf.architecture() == Some(ARCHITECTURE)
        && (gguf.get("dflash.hyper_connection.count").is_some()
            || gguf.tensor("markov_w1.weight").is_some()
            || gguf.tensor("fc.weight").is_some())
}

/// A DSpark drafter file, opened and its shape read: what a model is given to
/// draft with. The weights are read from the mapped file when a device part opens.
pub struct File {
    pub gguf: ares_gguf::Gguf,
    pub config: Config,
    pub bytes: u64,
}

impl File {
    /// Opens `path`, reads its shape and checks its tensors. A variant the
    /// DSpark path does not run is refused by its name.
    pub fn open(path: &std::path::Path) -> Result<Self, String> {
        let gguf = ares_gguf::Gguf::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let config = Config::from_gguf(&gguf).map_err(|e| format!("{}: {e}", path.display()))?;
        let weights =
            Weights::load(&gguf, &config).map_err(|e| format!("{}: {e}", path.display()))?;
        let bytes = weights.bytes_aligned(256);
        Ok(Self { gguf, config, bytes })
    }

    /// The tensors, borrowed from the mapped file.
    pub fn weights(&self) -> Result<Weights<'_>, crate::dflash::Error> {
        Weights::load(&self.gguf, &self.config)
    }
}

impl std::fmt::Debug for File {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("dspark::File")
            .field("path", &self.gguf.path(0))
            .field("config", &self.config)
            .field("bytes", &self.bytes)
            .finish()
    }
}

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
        let file = File::open(std::path::Path::new(&path)).unwrap();
        assert_eq!(file.config, c);
        assert_eq!(file.bytes, w.bytes_aligned(256));
        assert!(is_dspark(&gguf));
    }
}
