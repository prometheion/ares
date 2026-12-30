//! The projector a language model reads images through, of whichever kind its file is, and the
//! tower of it on a device: what the models, the chat and the server use, the same for every
//! kind.
//!
//! Three kinds are implemented, told apart by the file's metadata:
//!
//! - `qwen3vl_merger` (`clip.projector_type`): Qwen3.8's tower, [`crate::qwen3vl`];
//! - `muse-glimmer-1.5` (`clip.vision.projector_type`): Muse Glimmer 1.5's tower and adapter,
//!   [`crate::muse_glimmer::vision`];
//! - `pixtral` (`clip.projector_type`): Mistral 5 Nano's tower and adapter,
//!   [`crate::nemochonk::vision`].
//!
//! A kind decides the size rule and the resize of an image, the pass, the text a chat writes
//! around an image's rows ([`Markers`]) and how the rows take rotary positions
//! ([`ares_runtime::ImagePositions`]). The rest is shared: an image's name (the SHA-256 of the
//! file's identity, the resized image's size and pixels), the homes of the weights ([`Home`],
//! `placed`) and the jobs the conductor plans ([`ares_runtime::TowerJob`]).

pub(crate) mod placed;
pub(crate) mod reference;

use std::sync::Arc;

use ares_gguf::Gguf;
use ares_gpu::Gpu;
use ares_runtime::{ImageInput, ModelError, TowerJob};

use crate::muse_glimmer::vision as glimmer;
use crate::nemochonk::vision as pixtral;
pub use crate::qwen3vl::{Error, Home, Layout, Result};

/// The text llama.cpp's `mtmd` writes around an image's rows for a kind of projector, and the
/// token every row's cell holds (a placeholder: the rows take the place of its embedding).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Markers {
    /// The text before the rows, empty when the kind has no opening marker.
    pub start: &'static str,
    pub pad: &'static str,
    pub end: &'static str,
    /// The token of a row between two lines of cells, when the kind's rows include them.
    pub break_row: Option<&'static str>,
}

/// Qwen3-VL's markers.
pub const QWEN3VL_MARKERS: Markers = Markers {
    start: "<|vision_start|>",
    pad: "<|image_pad|>",
    end: "<|vision_end|>",
    break_row: None,
};

/// Muse Glimmer's: `mtmd` writes `<|image_start|>` and `<|image_end|>` around the rows of an
/// image; `<|patch|>`, the token its chat template writes for an image part, holds each row's
/// cell.
pub const MUSE_GLIMMER_MARKERS: Markers =
    Markers { start: "<|image_start|>", pad: "<|patch|>", end: "<|image_end|>", break_row: None };

/// Pixtral's: no opening marker; one `[IMG]` token per cell row, `[IMG_BREAK]` between two
/// lines of cells (the projector writes those rows' values from `v.token_embd.img_break`), and
/// `[IMG_END]` after the image.
pub const PIXTRAL_MARKERS: Markers =
    Markers { start: "", pad: "[IMG]", end: "[IMG_END]", break_row: Some("[IMG_BREAK]") };

/// The kind of a projector file, from its metadata; why not for a file of no kind implemented
/// here.
pub fn kind_of(gguf: &Gguf) -> std::result::Result<Kind, String> {
    let read = |key: &str| gguf.get(key).and_then(|v| v.as_str().map(str::to_owned));
    match (read("clip.projector_type"), read("clip.vision.projector_type")) {
        (Some(ty), None) if ty == crate::qwen3vl::config::PROJECTOR_TYPE => Ok(Kind::Qwen3vl),
        (Some(ty), None) if ty == pixtral::config::PROJECTOR_TYPE => Ok(Kind::Pixtral),
        (None, Some(ty)) if ty == glimmer::config::PROJECTOR_TYPE => Ok(Kind::MuseGlimmer),
        (Some(general), Some(vision)) => Err(format!(
            "it declares two projector types, '{general}' (clip.projector_type) and '{vision}' \
             (clip.vision.projector_type)"
        )),
        (Some(ty), None) | (None, Some(ty)) => Err(format!(
            "its projector type is '{ty}'; the kinds implemented are '{}', '{}' and '{}'",
            crate::qwen3vl::config::PROJECTOR_TYPE,
            glimmer::config::PROJECTOR_TYPE,
            pixtral::config::PROJECTOR_TYPE
        )),
        (None, None) => Err("it declares no projector type (clip.projector_type)".to_owned()),
    }
}

/// A kind of projector.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Qwen3vl,
    MuseGlimmer,
    Pixtral,
}

impl Kind {
    /// The most rows an image becomes when the operator does not say: llama.cpp's default for
    /// the kind (4096 for Qwen's, 1024 for Muse Glimmer's), and 3025 merged cells for Pixtral's,
    /// the most the model was made for, where llama.cpp stops at 2116.
    pub fn default_max_rows(self) -> usize {
        match self {
            Kind::Qwen3vl => crate::qwen3vl::Limits::default().max_rows,
            Kind::MuseGlimmer => glimmer::config::DEFAULT_MAX_ROWS,
            Kind::Pixtral => pixtral::projector::DEFAULT_MAX_CELLS,
        }
    }

    /// The fewest rows an image becomes, which a smaller one is enlarged to (Muse Glimmer's
    /// size rule enlarges none; Pixtral's raises each side to a cell).
    pub fn min_rows(self) -> usize {
        match self {
            Kind::Qwen3vl => crate::qwen3vl::Limits::default().min_rows,
            Kind::MuseGlimmer => 1,
            Kind::Pixtral => 1,
        }
    }

    /// The name of the kind, as its files declare it.
    pub fn name(self) -> &'static str {
        match self {
            Kind::Qwen3vl => crate::qwen3vl::config::PROJECTOR_TYPE,
            Kind::MuseGlimmer => glimmer::config::PROJECTOR_TYPE,
            Kind::Pixtral => pixtral::config::PROJECTOR_TYPE,
        }
    }
}

/// A projector file opened for serving.
#[derive(Debug)]
pub enum Projector {
    Qwen3vl(crate::qwen3vl::Projector),
    MuseGlimmer(glimmer::Projector),
    Pixtral(pixtral::Projector),
}

macro_rules! each {
    ($self:expr, $p:ident => $body:expr) => {
        match $self {
            Projector::Qwen3vl($p) => $body,
            Projector::MuseGlimmer($p) => $body,
            Projector::Pixtral($p) => $body,
        }
    };
}

impl Projector {
    /// Opens a projector of either kind ([`kind_of`]): images of at most `max_rows` rows (the
    /// kind's default when `None`), its weights in `home` between images, its layout planned
    /// for the backend of `layout`.
    pub fn open(gguf: Gguf, max_rows: Option<usize>, home: Home, layout: Layout) -> Result<Self> {
        let kind = kind_of(&gguf).map_err(|what| Error::Inconsistent { what })?;
        let max_rows = max_rows.unwrap_or(kind.default_max_rows());
        Ok(match kind {
            Kind::Qwen3vl => {
                let limits = crate::qwen3vl::Limits { min_rows: kind.min_rows(), max_rows };
                Projector::Qwen3vl(crate::qwen3vl::Projector::open(gguf, limits, home, layout)?)
            }
            Kind::MuseGlimmer => {
                Projector::MuseGlimmer(glimmer::Projector::open(gguf, max_rows, home, layout)?)
            }
            Kind::Pixtral => {
                Projector::Pixtral(pixtral::Projector::open(gguf, max_rows, home, layout)?)
            }
        })
    }

    pub fn kind(&self) -> Kind {
        match self {
            Projector::Qwen3vl(_) => Kind::Qwen3vl,
            Projector::MuseGlimmer(_) => Kind::MuseGlimmer,
            Projector::Pixtral(_) => Kind::Pixtral,
        }
    }

    /// The text around an image's rows.
    pub fn markers(&self) -> Markers {
        match self {
            Projector::Qwen3vl(_) => QWEN3VL_MARKERS,
            Projector::MuseGlimmer(_) => MUSE_GLIMMER_MARKERS,
            Projector::Pixtral(_) => PIXTRAL_MARKERS,
        }
    }

    /// The rows an image of `nx` x `ny` merged cells becomes: breaks included for Pixtral.
    pub fn rows_of_grid(&self, nx: u32, ny: u32) -> u32 {
        match self {
            Projector::Pixtral(_) => nx * ny + ny.saturating_sub(1),
            _ => nx * ny,
        }
    }

    /// The fewest and the most rows an image becomes.
    pub fn rows(&self) -> (usize, usize) {
        match self {
            Projector::Qwen3vl(p) => (p.limits().min_rows, p.limits().max_rows),
            Projector::MuseGlimmer(p) => (1, p.max_rows()),
            Projector::Pixtral(p) => (1, p.max_rows()),
        }
    }

    /// The tower's blocks.
    pub fn n_layer(&self) -> usize {
        each!(self, p => p.config().n_layer)
    }

    pub fn home(&self) -> Home {
        each!(self, p => p.home())
    }

    /// The backend it was planned for.
    pub fn backend(&self) -> &'static str {
        each!(self, p => p.backend())
    }

    /// The width of a row it gives, which must be the language model's.
    pub fn n_out(&self) -> u32 {
        each!(self, p => p.n_out())
    }

    /// The units of a pass, which a job runs ranges of.
    pub fn units(&self) -> u32 {
        each!(self, p => p.units())
    }

    /// The VRAM the tower holds on its device.
    pub fn vram_bytes(&self) -> u64 {
        each!(self, p => p.vram_bytes())
    }

    /// The page-locked RAM the tower holds.
    pub fn pinned_bytes(&self) -> u64 {
        each!(self, p => p.pinned_bytes())
    }

    /// The rows an image of `width` x `height` pixels becomes: `(nx, ny)`.
    pub fn grid(&self, width: u32, height: u32) -> Result<(u32, u32)> {
        each!(self, p => p.grid(width, height))
    }

    /// An image of RGB pixels as the tower takes it: resized and named.
    pub fn prepare(&self, rgb: &Arc<Vec<u8>>, width: u32, height: u32) -> Result<ImageInput> {
        each!(self, p => p.prepare(rgb, width, height))
    }

    /// The tower on `device`, with the scratch of the largest image.
    pub fn load<B: Gpu>(&self, device: &B::Device, kernels: &B::Kernels) -> Result<TowerAt<B>> {
        Ok(match self {
            Projector::Qwen3vl(p) => TowerAt::Qwen3vl(p.load(device, kernels)?),
            Projector::MuseGlimmer(p) => TowerAt::MuseGlimmer(p.load(device, kernels)?),
            Projector::Pixtral(p) => TowerAt::Pixtral(p.load(device, kernels)?),
        })
    }
}

/// The tower of a projector on the device part that runs it.
#[derive(Debug)]
pub enum TowerAt<B: Gpu> {
    Qwen3vl(crate::qwen3vl::TowerAt<B>),
    MuseGlimmer(glimmer::TowerAt<B>),
    Pixtral(pixtral::TowerAt<B>),
}

impl<B: Gpu> TowerAt<B> {
    /// The VRAM it holds: its weights or their slots, and the scratch.
    pub fn vram_bytes(&self) -> u64 {
        match self {
            TowerAt::Qwen3vl(t) => t.vram_bytes(),
            TowerAt::MuseGlimmer(t) => t.vram_bytes(),
            TowerAt::Pixtral(t) => t.vram_bytes(),
        }
    }

    /// The page-locked RAM it holds.
    pub fn pinned_bytes(&self) -> u64 {
        match self {
            TowerAt::Qwen3vl(t) => t.pinned_bytes(),
            TowerAt::MuseGlimmer(t) => t.pinned_bytes(),
            TowerAt::Pixtral(t) => t.pinned_bytes(),
        }
    }

    /// What the tower's attention runs on, for the load log of the device.
    pub fn attention_note(&self) -> String {
        match self {
            TowerAt::Qwen3vl(t) => t.attention_note(),
            TowerAt::MuseGlimmer(t) => t.attention_note(),
            TowerAt::Pixtral(t) => t.attention_note(),
        }
    }

    /// Runs a job of the conductor on `stream` and waits for it.
    pub fn run(
        &mut self,
        stream: &B::Stream,
        job: &mut TowerJob,
    ) -> std::result::Result<(), ModelError> {
        match self {
            TowerAt::Qwen3vl(t) => t.run(stream, job),
            TowerAt::MuseGlimmer(t) => t.run(stream, job),
            TowerAt::Pixtral(t) => t.run(stream, job),
        }
    }
}
