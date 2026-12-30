//! Mistral 5 Nano's projector as a language model serves it, as Muse Glimmer's
//! (`crate::muse_glimmer::vision::projector`): the file, its configuration and its limit of
//! rows, where its weights live, the name it gives an image, and the tower on the device that
//! runs it. An image's name is the SHA-256 of the file's identity, the resized image's size and
//! its pixels, as for the other kinds, with the projector's kind in front, so that the same
//! pixels through two kinds are two images.

use ares_gguf::Gguf;
use ares_runtime::{ImageInput, ImagePositions};
use sha2::{Digest, Sha256};

use crate::nemochonk::vision::config::Config;
use crate::nemochonk::vision::image::{resize, target_size_with_limit};
use crate::nemochonk::vision::plan::{MatrixTypes, Plan, ScratchPlan};
use crate::nemochonk::vision::weights::Weights;
use crate::qwen3vl::Home;
use crate::qwen3vl::device::Layout;
use crate::qwen3vl::error::{Error, Result};

/// The most merged cells an image becomes unless the operator says otherwise: llama.cpp's
/// default for pixtral (`hparams.set_limit_image_tokens(0, 55 * 55)`, 3025 cells of 28 pixels a
/// side, where the longest side of 1540 pixels gives 55 x 55).
pub const DEFAULT_MAX_CELLS: usize = 55 * 55;

/// A projector file opened for serving.
pub struct Projector {
    gguf: Gguf,
    config: Config,
    /// The most merged cells an image becomes (`--image-max-tokens`), capped by the longest
    /// side's cells squared.
    max_cells: usize,
    /// The most rows an image gives, break rows included: the tower's scratch holds this many.
    max_prompt_rows: usize,
    home: Home,
    layout: Layout,
    plan: Plan,
    identity: Vec<u8>,
}

impl std::fmt::Debug for Projector {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Projector")
            .field("path", &self.gguf.path(0))
            .field("max_cells", &self.max_cells)
            .field("max_prompt_rows", &self.max_prompt_rows)
            .field("home", &self.home)
            .field("backend", &self.layout.backend)
            .finish_non_exhaustive()
    }
}

/// The most rows an image of at most `max_cells` cells gives, break rows included, for a
/// longest side of `n_side` cells: every line but the last has a break row, so the rows are at
/// most `max_cells + min(n_side, max_cells) - 1`.
pub fn max_prompt_rows(max_cells: usize, n_side: usize) -> usize {
    max_cells + n_side.min(max_cells).saturating_sub(1)
}

impl Projector {
    /// Opens a projector: its configuration and weights are read strictly
    /// ([`Config::from_gguf`]) and the layout of its weights is planned for the backend of
    /// `layout`. An image becomes at most `max_cells` merged cells; `home` is where the weights
    /// stay between images.
    pub fn open(gguf: Gguf, max_cells: usize, home: Home, layout: Layout) -> Result<Self> {
        let config = Config::from_gguf(&gguf)?;
        if max_cells == 0 {
            return Err(Error::Image {
                width: 0,
                height: 0,
                problem: "a limit of 0 cells per image".to_owned(),
            });
        }
        let n_side = config.longest_edge.div_ceil(config.align());
        let max_cells = max_cells.min(n_side.saturating_mul(n_side));
        let max_prompt_rows = max_prompt_rows(max_cells, n_side);
        let plan = {
            let weights = Weights::load(&gguf, &config)?;
            Plan::new(&config, &MatrixTypes::of(&weights), &layout)?
        };
        let mut identity = b"pixtral projector\0".to_vec();
        for part in 0..gguf.n_parts() {
            crate::files::identity(gguf.path(part as u16), &mut identity);
        }
        Ok(Self { gguf, config, max_cells, max_prompt_rows, home, layout, plan, identity })
    }

    pub fn config(&self) -> &Config {
        &self.config
    }

    /// The most merged cells an image becomes (`--image-max-tokens`).
    pub fn max_cells(&self) -> usize {
        self.max_cells
    }

    /// The most rows an image becomes, break rows included.
    pub fn max_rows(&self) -> usize {
        self.max_prompt_rows
    }

    pub fn home(&self) -> Home {
        self.home
    }

    /// The backend it was planned for.
    pub fn backend(&self) -> &'static str {
        self.layout.backend
    }

    /// The width of a row it gives, which must be the language model's.
    pub fn n_out(&self) -> u32 {
        self.config.n_out as u32
    }

    /// The units of a pass ([`Plan::units`]).
    pub fn units(&self) -> u32 {
        self.plan.units().len() as u32
    }

    /// The layout of the weights.
    pub fn plan(&self) -> &Plan {
        &self.plan
    }

    /// The scratch of an image of the most cells, on the device.
    pub fn scratch_plan(&self) -> ScratchPlan {
        ScratchPlan::new(
            &self.config,
            &self.plan,
            &self.layout,
            self.max_cells as u32,
            self.max_prompt_rows as u32,
        )
    }

    /// The VRAM the tower holds on its device: its weights (or their two slots) and the
    /// scratch of the largest image.
    pub fn vram_bytes(&self) -> u64 {
        let weights = match self.home {
            Home::Vram => self.plan.image_bytes(),
            Home::Ram => 2 * self.plan.slot_bytes(),
        };
        weights + self.scratch_plan().bytes
    }

    /// The page-locked RAM the tower holds: its weights in the RAM home.
    pub fn pinned_bytes(&self) -> u64 {
        match self.home {
            Home::Vram => 0,
            Home::Ram => self.plan.image_bytes(),
        }
    }

    /// The rows an image of `width` x `height` pixels becomes: `(nx, ny)` merged cells.
    pub fn grid(&self, width: u32, height: u32) -> Result<(u32, u32)> {
        let (w, h) =
            target_size_with_limit(&self.config, self.max_cells, width as usize, height as usize)?;
        let align = self.config.align();
        Ok(((w / align) as u32, (h / align) as u32))
    }

    /// An image of `width` x `height` RGB pixels as the tower takes it: resized by the size rule
    /// with llama.cpp's OpenCV bicubic filter and named. Its rows take consecutive positions in
    /// the sequence ([`ImagePositions::Sequential`]), and a break row stands between its lines.
    pub fn prepare(&self, rgb: &[u8], width: u32, height: u32) -> Result<ImageInput> {
        let (w, h) = (width as usize, height as usize);
        if rgb.len() != w * h * 3 {
            return Err(Error::Image {
                width: w,
                height: h,
                problem: format!("{} bytes are not its pixels of three bytes", rgb.len()),
            });
        }
        let (tw, th) = target_size_with_limit(&self.config, self.max_cells, w, h)?;
        let pixels: Vec<u8> = if (tw, th) == (w, h) {
            rgb.to_vec()
        } else {
            resize(rgb, w, h, tw, th)
                .iter()
                .map(|v| (v * 255.0).round().clamp(0.0, 255.0) as u8)
                .collect()
        };
        let align = self.config.align();
        let mut digest = Sha256::new();
        digest.update(b"ares image 1\0");
        digest.update(&self.identity);
        digest.update((tw as u64).to_le_bytes());
        digest.update((th as u64).to_le_bytes());
        digest.update(&pixels);
        Ok(ImageInput {
            name: digest.finalize().into(),
            width: tw as u32,
            height: th as u32,
            pixels,
            nx: (tw / align) as u32,
            ny: (th / align) as u32,
            breaks: true,
            positions: ImagePositions::Sequential,
        })
    }
}
