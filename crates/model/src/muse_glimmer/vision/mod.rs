//! The `muse-glimmer-1.5` projector: Muse Glimmer 1.5's image tower (a vision transformer over
//! patches of the image, attending in windows) and the adapter that turns each 2 x 2 patches
//! into a row of the language model's width. Its file is a GGUF of
//! `general.architecture = "clip"` beside the language model's.
//!
//! What is here is the configuration, the weight table, the pixel work (size rule, Lanczos
//! stretch, normalisation, the order of the patches), a CPU reference of the pass, the pass on
//! a device ([`DeviceTower`], CUDA or Vulkan, its weights in VRAM or in page-locked RAM) and
//! the projector as a model serves it. The graph is llama.cpp's (`tools/mtmd/models/
//! muse-glimmer.cpp` at 50283ac0, MIT), with `pw` x `ph` patches of 14 x 14 pixels:
//!
//! 1. each patch, as `3 * 14 * 14` values (channel, row, column), times the sum of the two
//!    patch kernels (a still image is both frames of the temporal kernel), no bias;
//! 2. plus the learned position table of 32 x 32 cells, resized bilinearly (at half cells) to
//!    `pw` x `ph`;
//! 3. the patches put in the order of the windows of 32 x 32 patches ([`Order`]), and a layer
//!    norm whose output is the residual (`v.pre_ln`);
//! 4. 50 blocks: layer norm, query, key and value (three products with their biases), the 2D
//!    rotation (pairs of neighbours, the first half of a head by the column + 1, the second by
//!    the row + 1, base 10000), softmax attention inside each window, over the whole image in
//!    every fourth block and the last, the output product, then layer norm and an MLP with
//!    the exact GELU, both added to the residual;
//! 5. a last layer norm, the patches back in the grid, each 2 x 2 patches one row of
//!    `4 * 1536` values (interleaved channel by channel), and the adapter: three products
//!    without biases with the exact GELU between them, `pw / 2 * ph / 2` rows of 6656.

pub mod config;
pub mod device;
pub mod image;
pub mod plan;
pub mod projector;
pub mod reference;
pub mod synthetic;
pub mod weights;

pub use config::Config;
pub use device::{DeviceTower, Inputs, Scratch};
pub use image::{Order, half_around, normalize, patch_rows, position_at, target_size};
pub use projector::{Projector, TowerAt};
pub use reference::{Arithmetic, Reference, Rows, Stage, gelu_erf};
pub use weights::Weights;
