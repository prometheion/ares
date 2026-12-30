//! Mistral 5 Nano's projector as a language model serves it, as Muse Glimmer's
//! (`crate::muse_glimmer::vision::projector`): the file, its configuration and its limit of
//! rows, where its weights live, the name it gives an image, and the tower on the device that
//! runs it. An image's name is the SHA-256 of the file's identity, the resized image's size and
//! its pixels, as for the other kinds, with the projector's kind in front, so that the same
//! pixels through two kinds are two images.

use std::borrow::Cow;
use std::sync::Arc;

use ares_gguf::Gguf;
use ares_gpu::{DeviceBuffer as _, Gpu, Stream as _};
use ares_runtime::{ImageInput, ImagePositions, ModelError, Pixels, TowerJob};
use sha2::{Digest, Sha256};

use crate::nemochonk::vision::config::Config;
use crate::nemochonk::vision::device::{DeviceTower, Inputs, Scratch};
use crate::nemochonk::vision::image::{normalize, patch_rows, resize, target_size_with_limit};
use crate::nemochonk::vision::plan::{MatrixTypes, Plan, ScratchPlan};
use crate::nemochonk::vision::weights::Weights;
use crate::qwen3vl::Home;
use crate::qwen3vl::device::Layout;
use crate::qwen3vl::error::{Error, Result};

/// The most merged cells an image becomes unless the operator says otherwise: 55 x 55 of 28 pixels
/// a side, which the longest side the model was made for, 1540 pixels, gives. llama.cpp stops at
/// 2116 (`tools/mtmd/mtmd-model.h:297-300` at 50283ac).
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

    /// The tower on `device`, with the scratch of the largest image. `B` must be the backend
    /// the projector was planned for.
    pub fn load<B: Gpu>(&self, device: &B::Device, kernels: &B::Kernels) -> Result<TowerAt<B>> {
        let weights = Weights::load(&self.gguf, &self.config)?;
        let tower =
            DeviceTower::load(device, kernels, &self.config, &weights, self.home, self.layout)?;
        let scratch = tower.scratch(self.max_cells as u32, self.max_prompt_rows as u32)?;
        Ok(TowerAt { tower, scratch, units: self.units() })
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
    /// with llama.cpp's OpenCV bicubic filter and named. The resized pixels stay `f32`, neither
    /// rounded to bytes nor cut to their range, as llama.cpp keeps them for this projector: the
    /// tower is sensitive to it (`docs/dev/architecture/images.md`). They are four times the
    /// bytes of the image as it came, which this projector hardly enlarges, so the image is kept
    /// as it came and the tower's job resizes it, unless the resized one is smaller. Its rows
    /// take consecutive positions in the sequence ([`ImagePositions::Sequential`]), and a break
    /// row stands between its lines.
    pub fn prepare(&self, rgb: &Arc<Vec<u8>>, width: u32, height: u32) -> Result<ImageInput> {
        let (w, h) = (width as usize, height as usize);
        if rgb.len() != w * h * 3 {
            return Err(Error::Image {
                width: w,
                height: h,
                problem: format!("{} bytes are not its pixels of three bytes", rgb.len()),
            });
        }
        let (tw, th) = target_size_with_limit(&self.config, self.max_cells, w, h)?;
        let align = self.config.align();
        // Named by the image as it came and the size it is given.
        let mut digest = Sha256::new();
        digest.update(b"ares image 1\0");
        digest.update(&self.identity);
        for side in [w, h, tw, th] {
            digest.update((side as u64).to_le_bytes());
        }
        digest.update(rgb.as_slice());
        let pixels = if rgb.len() <= tw * th * 3 * 4 {
            Pixels::Source { width, height, rgb: rgb.clone() }
        } else {
            Pixels::Floats(resize(rgb, w, h, tw, th))
        };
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

/// The resized pixels of an image [`Projector::prepare`] made, in `0..=1` but for the filter's
/// overshoot; why not for an image of another projector.
pub fn resized(image: &ImageInput) -> std::result::Result<Cow<'_, [f32]>, String> {
    match &image.pixels {
        Pixels::Floats(values) => Ok(values.into()),
        Pixels::Source { width, height, rgb } => {
            let (w, h) = (*width as usize, *height as usize);
            Ok(resize(rgb, w, h, image.width as usize, image.height as usize).into())
        }
        Pixels::Bytes(_) => Err("an image of another projector".to_owned()),
    }
}

/// The tower of a projector on the device part that runs it, with its scratch.
#[derive(Debug)]
pub struct TowerAt<B: Gpu> {
    tower: DeviceTower<B>,
    scratch: Scratch<B>,
    units: u32,
}

impl<B: Gpu> TowerAt<B> {
    /// The VRAM it holds: its weights or their slots, and the scratch.
    pub fn vram_bytes(&self) -> u64 {
        self.tower.vram_bytes() + self.scratch.bytes()
    }

    /// The page-locked RAM it holds.
    pub fn pinned_bytes(&self) -> u64 {
        self.tower.pinned_bytes()
    }

    /// What the tower's attention runs on, for the load log of the device.
    pub fn attention_note(&self) -> String {
        self.tower.attention_note()
    }

    /// Runs a job of the conductor on `stream` and waits for it, as the other kinds
    /// (`crate::muse_glimmer::vision::TowerAt::run`): the image's inputs into the scratch
    /// before its first unit, the rows read back after its last.
    pub fn run(
        &mut self,
        stream: &B::Stream,
        job: &mut TowerJob,
    ) -> std::result::Result<(), ModelError> {
        let failed = |e: Error| ModelError::Invalid(e.to_string());
        let image: &Arc<ImageInput> = &job.image;
        let config = self.tower.config().clone();
        let grid = (2 * image.nx, 2 * image.ny);
        if job.units.start == 0 {
            let pixels = normalize(&config, &resized(image).map_err(ModelError::Invalid)?);
            let (rows, order) =
                patch_rows(&config, &pixels, image.width as usize, image.height as usize)
                    .map_err(failed)?;
            if (order.pw as u32, order.ph as u32) != grid {
                return Err(ModelError::Invalid(format!(
                    "an image of {} x {} pixels has {} x {} rows, not the {} x {} it came with",
                    image.width,
                    image.height,
                    order.pw / 2,
                    order.ph / 2,
                    image.nx,
                    image.ny
                )));
            }
            let n_in = self.tower.plan().patch_inputs() as usize;
            let inputs = Inputs::new(&rows, config.patch_len(), n_in, &order);
            // The device has run everything before this job: the conductor waits for each
            // step and each job.
            stream.synchronize()?;
            self.scratch.write_inputs(&inputs).map_err(failed)?;
        }
        let range = job.units.start as usize..job.units.end as usize;
        // SAFETY: the output lies in the scratch, which this value owns and keeps; the passes
        // of this tower run on this one stream.
        unsafe {
            self.tower
                .enqueue_range(stream, &self.scratch, grid, self.scratch.output(), range)
                .map_err(failed)?;
        }
        if job.units.end >= self.units {
            stream.synchronize()?;
            let values = image.rows() as usize * config.n_out;
            if image.rows() > self.scratch.max_prompt_rows()
                || image.nx.saturating_mul(image.ny) > self.scratch.max_cells()
            {
                return Err(ModelError::Invalid(format!(
                    "an image of {} rows does not fit the tower's scratch ({} cells, {} rows)",
                    image.rows(),
                    self.scratch.max_cells(),
                    self.scratch.max_prompt_rows()
                )));
            }
            let mut bytes = vec![0u8; values * 4];
            self.scratch.buffer().read(self.scratch.output_offset(), &mut bytes)?;
            job.rows.clear();
            job.rows.extend(bytes.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)));
        }
        Ok(())
    }
}
