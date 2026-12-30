//! The `pixtral` projector: Mistral 5 Nano's image tower (a vision transformer
//! over patches of the image, with RMS norms, SiLU-gated MLPs and a 2D
//! rotation) and the adapter that turns each 2 x 2 patches into a row of the
//! language model's width. Its file is a GGUF of `general.architecture = "clip"`
//! and `clip.projector_type = "pixtral"` beside the language model's.
//!
//! The graph follows llama.cpp's `mtmd` for this projector
//! (`tools/mtmd/models/pixtral.cpp` and `build_vit` in `tools/mtmd/mtmd-graph.cpp`
//! at 50283ac, MIT; see the headers of the files here for the lines).
//!
//! What is here is the configuration, the weight table, the pixel work (size
//! rule, resize, normalisation, patch rows, positions, merged rows and the
//! row breaks), a CPU reference of the pass and a writer of made-up projectors.

pub mod config;
pub mod device;
pub mod image;
pub mod kernels;
pub mod plan;
pub mod projector;
pub mod reference;
pub mod synthetic;
pub mod weights;

pub use config::Config;
pub use device::{DeviceTower, Inputs, Scratch};
pub use image::{Order, Row, target_size, target_size_with_limit};
pub use plan::{MatrixTypes, Plan, ScratchPlan, Unit, UnitKind};
pub use projector::{DEFAULT_MAX_CELLS, Projector, TowerAt};
pub use reference::{Arithmetic, Reference, Rows, Stage};
pub use weights::Weights;
