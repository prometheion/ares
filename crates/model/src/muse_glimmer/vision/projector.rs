//! Muse Glimmer's projector as a language model serves it, as Qwen's
//! (`crate::qwen3vl::projector`): the file, its configuration and its limit of rows, where its
//! weights live, the name it gives an image, and the tower on the device that runs it. An
//! image's name is the SHA-256 of the file's identity, the resized image's size and its pixels,
//! as for Qwen's, with the projector's kind in front, so that the same pixels through the two
//! kinds are two images.

use std::sync::Arc;

use ares_gguf::Gguf;
use ares_gpu::{DeviceBuffer as _, Gpu, Stream as _};
use ares_runtime::{ImageInput, ImagePositions, ModelError, Pixels, TowerJob};
use sha2::{Digest, Sha256};

use crate::muse_glimmer::vision::config::Config;
use crate::muse_glimmer::vision::device::{DeviceTower, Inputs, Scratch};
use crate::muse_glimmer::vision::image::{normalize, patch_rows, target_size};
use crate::muse_glimmer::vision::plan::{MatrixTypes, Plan, ScratchPlan};
use crate::muse_glimmer::vision::weights::Weights;
use crate::qwen3vl::device::Layout;
use crate::qwen3vl::error::{Error, Result};
use crate::qwen3vl::{Home, Resample, resize};

/// A projector file opened for serving.
pub struct Projector {
    gguf: Gguf,
    config: Config,
    max_rows: usize,
    home: Home,
    layout: Layout,
    plan: Plan,
    identity: Vec<u8>,
}

impl std::fmt::Debug for Projector {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Projector")
            .field("path", &self.gguf.path(0))
            .field("max_rows", &self.max_rows)
            .field("home", &self.home)
            .field("backend", &self.layout.backend)
            .finish_non_exhaustive()
    }
}

impl Projector {
    /// Opens a projector: its configuration and weights are read strictly
    /// ([`Config::from_gguf`]) and the layout of its weights is planned for the backend of
    /// `layout`. An image becomes at most `max_rows` rows; `home` is where the weights stay
    /// between images.
    pub fn open(gguf: Gguf, max_rows: usize, home: Home, layout: Layout) -> Result<Self> {
        let config = Config::from_gguf(&gguf)?;
        if max_rows == 0 {
            return Err(Error::Image {
                width: 0,
                height: 0,
                problem: "a limit of 0 rows per image".to_owned(),
            });
        }
        let plan = {
            let weights = Weights::load(&gguf, &config)?;
            Plan::new(&config, &MatrixTypes::of(&weights), &layout)?
        };
        let mut identity = b"muse-glimmer projector\0".to_vec();
        for part in 0..gguf.n_parts() {
            crate::files::identity(gguf.path(part as u16), &mut identity);
        }
        Ok(Self { gguf, config, max_rows, home, layout, plan, identity })
    }

    pub fn config(&self) -> &Config {
        &self.config
    }

    /// The most rows an image becomes.
    pub fn max_rows(&self) -> usize {
        self.max_rows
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

    /// The scratch of an image of the most rows, on the device.
    pub fn scratch_plan(&self) -> ScratchPlan {
        ScratchPlan::new(&self.config, &self.plan, &self.layout, self.max_rows as u32)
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

    /// The rows an image of `width` x `height` pixels becomes: `(nx, ny)`.
    pub fn grid(&self, width: u32, height: u32) -> Result<(u32, u32)> {
        let (w, h) = target_size(&self.config, self.max_rows, width as usize, height as usize)?;
        let align = self.config.align();
        Ok(((w / align) as u32, (h / align) as u32))
    }

    /// An image of `width` x `height` RGB pixels as the tower takes it: stretched by the size
    /// rule with the Lanczos filter (copied when it has the size already) and named. Its rows
    /// take consecutive positions in the sequence ([`ImagePositions::Sequential`]), as
    /// llama.cpp's `mtmd` gives them for this projector.
    pub fn prepare(&self, rgb: &[u8], width: u32, height: u32) -> Result<ImageInput> {
        let (w, h) = (width as usize, height as usize);
        if rgb.len() != w * h * 3 {
            return Err(Error::Image {
                width: w,
                height: h,
                problem: format!("{} bytes are not its pixels of three bytes", rgb.len()),
            });
        }
        let (tw, th) = target_size(&self.config, self.max_rows, w, h)?;
        let pixels = if (tw, th) == (w, h) {
            rgb.to_vec()
        } else {
            resize(rgb, w, h, tw, th, Resample::Lanczos)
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
            pixels: Pixels::Bytes(pixels),
            nx: (tw / align) as u32,
            ny: (th / align) as u32,
            breaks: false,
            positions: ImagePositions::Sequential,
        })
    }

    /// The tower on `device`, with the scratch of the largest image. `B` must be the backend
    /// the projector was planned for.
    pub fn load<B: Gpu>(&self, device: &B::Device, kernels: &B::Kernels) -> Result<TowerAt<B>> {
        let weights = Weights::load(&self.gguf, &self.config)?;
        let tower =
            DeviceTower::load(device, kernels, &self.config, &weights, self.home, self.layout)?;
        let scratch = tower.scratch(self.max_rows as u32)?;
        Ok(TowerAt { tower, scratch, units: self.units() })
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

    /// Runs a job of the conductor on `stream` and waits for it, as Qwen's
    /// (`crate::qwen3vl::TowerAt::run`): the image's inputs into the scratch before its first
    /// unit, the rows read back after its last.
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
            let Pixels::Bytes(bytes) = &image.pixels else {
                return Err(ModelError::Invalid("an image of another projector".to_owned()));
            };
            let pixels = normalize(&config, bytes);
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
            let mut bytes = vec![0u8; values * 4];
            self.scratch.buffer().read(self.scratch.output_offset(), &mut bytes)?;
            job.rows.clear();
            job.rows.extend(bytes.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)));
        }
        Ok(())
    }
}
