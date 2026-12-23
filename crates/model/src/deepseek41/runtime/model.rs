//! `DeepSeek41<B>` as the runtime drives it: the model metadata, its text
//! half, the layout plan and the opening of the one CUDA device part.

use std::marker::PhantomData;
use std::sync::Arc;

use ares_gguf::Gguf;
use ares_gpu::{Cuda, Gpu, MAX_BATCH};
use ares_runtime::{
    DeviceContext, Durable, FarPages, LinkSpec, Model, ModelError, PrefixCache, Split,
};
use ares_state::PageLayout;
use ares_tokenizer::Tokenizer;

use crate::blocks::rows::{HostTable, TOKEN_EMBD};
use crate::chat::ModelText;
use crate::deepseek41::config::Config;
use crate::deepseek41::runtime::device::DeepSeek41Device;
use crate::deepseek41::runtime::engram;
use crate::deepseek41::runtime::frame::LAYER_STAGE_BYTES;
use crate::deepseek41::runtime::load::{LayoutPlan, plan_layout};
use crate::deepseek41::runtime::part::Part;
use crate::deepseek41::weights::Weights;
use crate::pipeline::model::text_half;

/// What the caller sets when opening a minimal `deepseek41` model.
#[derive(Clone, Debug)]
pub struct DeepSeek41Options {
    /// The most rows of a step (at most [`MAX_BATCH`]; rows run one after the
    /// other on the stream).
    pub max_rows: u32,
    /// The most sequence slots the part reserves state for.
    pub max_slots: u32,
    /// Bytes of the Engram row cache.
    pub row_cache: usize,
    /// Reserved for the page planner; the minimal runtime keeps all pages in
    /// VRAM and ignores a far split.
    pub near_pages: Option<u32>,
    /// The most wanted rows; 0 takes [`DeepSeek41Options::max_rows`].
    pub logit_rows: u32,
}

impl Default for DeepSeek41Options {
    fn default() -> Self {
        Self {
            max_rows: MAX_BATCH,
            max_slots: 1,
            row_cache: 16 << 20,
            near_pages: None,
            logit_rows: 0,
        }
    }
}

/// Why a `deepseek41` model could not be prepared.
#[derive(Debug, thiserror::Error)]
pub enum OpenError {
    #[error(transparent)]
    File(#[from] crate::deepseek41::Error),
    #[error(transparent)]
    Model(#[from] ModelError),
    #[error("{0}")]
    Choice(String),
}

/// A `deepseek41` model, before its device part is opened.
pub struct DeepSeek41<B: Gpu = Cuda> {
    gguf: Arc<Gguf>,
    config: Config,
    opts: DeepSeek41Options,
    context: u32,
    layout: LayoutPlan,
    text: ModelText,
    rows: Arc<HostTable>,
    pinned_ram: u64,
    marker: PhantomData<B>,
}

impl<B: Gpu> std::fmt::Debug for DeepSeek41<B> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DeepSeek41")
            .field("layers", &self.config.n_layer)
            .field("context", &self.context)
            .field("max_rows", &self.opts.max_rows)
            .field("max_slots", &self.opts.max_slots)
            .finish_non_exhaustive()
    }
}

impl<B: Gpu> DeepSeek41<B> {
    /// Reads `gguf`, checks the options and plans the device layout. No device
    /// is touched until [`Model::open`].
    pub fn new(
        gguf: Gguf,
        tokenizer: Tokenizer,
        name: impl Into<String>,
        opts: DeepSeek41Options,
        context: u32,
    ) -> Result<Self, OpenError> {
        let gguf = Arc::new(gguf);
        let config = Config::from_gguf(&gguf)?;
        if opts.max_rows == 0 || opts.max_rows > MAX_BATCH {
            return Err(OpenError::Choice(format!(
                "max_rows {} is outside 1..={MAX_BATCH} (the decode expert kernels take at most {MAX_BATCH} rows)",
                opts.max_rows
            )));
        }
        if opts.max_slots == 0 {
            return Err(OpenError::Choice("max_slots is 0".into()));
        }
        let longest = u32::try_from(config.n_ctx)
            .ok()
            .filter(|&n| n > 0)
            .ok_or_else(|| OpenError::Choice("the model has no context length".into()))?;
        let context = context.clamp(1, longest);
        let weights = Weights::load(&gguf, &config)?;
        let layout = plan_layout(&config, &weights)?;
        drop(weights);
        let rows = Arc::new(HostTable::mapped(gguf.clone(), TOKEN_EMBD).map_err(OpenError::Model)?);
        let max_rows = opts.max_rows;
        let max_slots = opts.max_slots;
        let table_stride = context.div_ceil(ares_gpu::ENTRY_CELLS).max(1);
        let key_bytes = (max_slots as u64 * table_stride as u64 * 4).max(16);
        let engram_row_bytes = config.engram.as_ref().map_or(0u64, |e| {
            e.layers.len() as u64 * (e.cols() as u64 * engram::row_bytes(e).unwrap_or(0) as u64)
        });
        let staging = max_rows as u64 * config.n_embd as u64 * 4
            + max_rows as u64 * config.n_layer as u64 * LAYER_STAGE_BYTES as u64
            + max_rows as u64 * engram_row_bytes
            + key_bytes
            + max_rows as u64 * 4 * 2;
        let pinned_ram =
            staging + engram::most_bytes(config.engram.as_ref(), opts.row_cache, max_rows);
        let text = ModelText::new(name.into(), context, tokenizer, config.n_embd as u32);
        Ok(Self {
            gguf,
            config,
            opts,
            context,
            layout,
            text,
            rows,
            pinned_ram,
            marker: PhantomData,
        })
    }

    /// The planned layout (also used by tests and the server plan).
    pub fn layout(&self) -> &LayoutPlan {
        &self.layout
    }

    /// The configuration read from the file.
    pub fn config(&self) -> &Config {
        &self.config
    }
}

impl Model for DeepSeek41<Cuda> {
    text_half!();

    fn vocab(&self) -> u32 {
        self.config.n_vocab as u32
    }

    fn split(&self) -> Split {
        Split::Single
    }

    fn devices(&self) -> usize {
        1
    }

    fn links(&self) -> LinkSpec {
        LinkSpec::default()
    }

    fn steps_wait_for_fetches(&self) -> bool {
        true
    }

    fn max_rows(&self) -> u32 {
        self.opts.max_rows
    }

    fn own_rows(&self) -> u32 {
        self.opts.max_rows
    }

    fn prompt_rows(&self) -> u32 {
        self.opts.max_rows
    }

    fn logit_rows(&self) -> u32 {
        if self.opts.logit_rows == 0 {
            self.opts.max_rows
        } else {
            self.opts.logit_rows.min(self.opts.max_rows).max(1)
        }
    }

    fn draft_rows(&self) -> u32 {
        0
    }

    fn attention_span(&self) -> u32 {
        let a = &self.config.attention;
        (a.indexer.top_k + a.sliding_window).min(u32::MAX as usize) as u32
    }

    fn attention_tree_rows(&self) -> Option<u32> {
        None
    }

    fn draft_trees(&self) -> bool {
        false
    }

    fn pinned_ram(&self) -> u64 {
        self.pinned_ram
    }

    fn prefix_cache(&self) -> Option<PrefixCache> {
        None
    }

    fn durable(&self, _cells_per_page: u32) -> Option<Durable> {
        None
    }

    fn far_pages(&self) -> Option<FarPages> {
        None
    }

    fn page_layout(&self, cells_per_page: u32) -> PageLayout {
        let sources = self.layout.sources as u64;
        PageLayout::new(1, cells_per_page)
            .per_page(0, "compressed K/V", sources * self.layout.kv_entry_bytes)
            .per_page(0, "indexer keys", sources * self.layout.key_slot_bytes)
    }

    fn open(
        &self,
        cx: DeviceContext<'_>,
    ) -> Result<Box<dyn ares_runtime::DeviceModel>, ModelError> {
        let mut cx = cx;
        let part = Part::<Cuda>::open(
            &self.gguf,
            &self.config,
            &self.layout,
            &self.opts,
            self.context,
            &self.rows,
            &mut cx,
        )?;
        Ok(Box::new(DeepSeek41Device::new(part, self.config.n_vocab as u32)))
    }

    fn abandon(&self, _part: usize) {}
}
