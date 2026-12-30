//! Mistral 5 Nano's image prompt on the made-up mixture model: a prompt with an image whose
//! rows come from the projector's CPU reference (`nemochonk::vision::Reference`): the device tower
//! has kernels for the real head size only, and `nemochonk_vision_device` tests it. The runtime stages those rows, the part splices them
//! over the placeholder token's rows before the first layer (and before its early routers
//! read the streams), and the model answers from them. A second request for the same image
//! takes the rows from the image store and does not run the tower again.
//!
//! Needs `ARES_TEST_CUDA=1`.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, mpsc};
use std::time::Duration;

use ares_api::{
    Engine, EngineError, Event, EventSink, GenerateRequest, Prompt, RequestId, Sampling,
};
use ares_cuda::{CacheFormat, Device, Wait};
use ares_gguf::Gguf;
use ares_model::mixture::{Mixture, ModelOptions, Options, Spread};
use ares_model::nemochonk::Config;
use ares_model::nemochonk::synthetic::{Holds, Synthetic};
use ares_model::nemochonk::vision::config::Config as VisionConfig;
use ares_model::nemochonk::vision::reference::Reference as VisionReference;
use ares_model::nemochonk::vision::synthetic::{
    Shape as VisionShape, Synthetic as VisionSynthetic,
};
use ares_model::nemochonk::vision::weights::Weights as VisionWeights;
use ares_runtime::expert_store::Serve;
use ares_runtime::{
    DeviceModel, DeviceTransfer, EncodedPrompt, GpuConfig, GraphCounts, ImageInput, ImagePositions,
    ImageSpan, Logits, Model, ModelDrafts, ModelError, Pick, Runtime, RuntimeConfig, StepContext,
    TowerJob, TransferContext, Vision,
};
use common::model::{Wrapped, byte_tokenizer, words};

mod common;

const PAD: u32 = 9;
const CELLS: u32 = 512;
const PAGES: u32 = 16;
const IMAGE_PIXELS: usize = 12;

fn image() -> Arc<ImageInput> {
    // The synthetic projector's 12 x 12 pixels become 2 x 2 cells of 6 pixels: five rows with
    // the break row between the two lines.
    Arc::new(ImageInput {
        name: [7; 32],
        width: IMAGE_PIXELS as u32,
        height: IMAGE_PIXELS as u32,
        pixels: ares_runtime::Pixels::Bytes(Vec::new()),
        nx: 2,
        ny: 2,
        breaks: true,
        positions: ImagePositions::Sequential,
    })
}

/// The rows of the picture from the projector's CPU reference: two cells a line, two lines,
/// one `[IMG_BREAK]` row between them, of the model's width.
fn picture_rows(width: usize) -> Vec<f32> {
    let shape = VisionShape { n_out: width, ..VisionShape::small() };
    let dir = common::TempDir::new("nemochonk-image-rows");
    let path = dir.file("mmproj.gguf", &VisionSynthetic::new(shape).bytes());
    let gguf = Gguf::open(&path).unwrap();
    let c = VisionConfig::from_gguf(&gguf).unwrap();
    let w = VisionWeights::load(&gguf, &c).unwrap();
    let rgb: Vec<u8> = (0..IMAGE_PIXELS * IMAGE_PIXELS * 3).map(|i| (i * 11 % 251) as u8).collect();
    let rows = VisionReference::new(&c, &w).encode_rgb(&rgb, IMAGE_PIXELS, IMAGE_PIXELS).unwrap();
    assert_eq!((rows.nx, rows.ny, rows.n_rows(), rows.width), (2, 2, 5, width));
    rows.data
}

/// A device part of the made-up model whose image tower gives `rows` from the CPU reference.
struct Watched {
    part: Box<dyn DeviceModel>,
    rows: Arc<Vec<f32>>,
    calls: Arc<AtomicUsize>,
}

impl DeviceModel for Watched {
    fn logits_per_row(&self) -> u32 {
        self.part.logits_per_row()
    }
    fn enqueue(&mut self, step: &StepContext<'_>) -> Result<Option<Logits>, ModelError> {
        self.part.enqueue(step)
    }
    fn wait(&mut self, end: &ares_cuda::Event) -> Result<(), ModelError> {
        self.part.wait(end)
    }
    fn picked(&mut self, picks: &[Pick]) {
        self.part.picked(picks)
    }
    fn logit_tokens(&self) -> ares_cuda::DevicePtr {
        self.part.logit_tokens()
    }
    fn model_drafts(&self) -> Option<ModelDrafts> {
        self.part.model_drafts()
    }
    fn transfer(
        &mut self,
        cx: &TransferContext<'_>,
        item: &mut DeviceTransfer,
    ) -> Result<(), ModelError> {
        self.part.transfer(cx, item)
    }
    fn tower(&mut self, stream: &ares_cuda::Stream, job: &mut TowerJob) -> Result<(), ModelError> {
        self.calls.fetch_add(1, Ordering::Relaxed);
        let _ = stream;
        job.rows = self.rows.to_vec();
        job.ms = 0.1;
        Ok(())
    }
    fn graph_counts(&self) -> GraphCounts {
        self.part.graph_counts()
    }
    fn model_draft_ms(&mut self) -> f64 {
        self.part.model_draft_ms()
    }
    fn model_draft_probs(&mut self, out: &mut Vec<f32>) {
        self.part.model_draft_probs(out)
    }
    fn rows_not_exact(&mut self, out: &mut Vec<u32>) {
        self.part.rows_not_exact(out)
    }
    fn paused(&self) -> bool {
        self.part.paused()
    }
    fn step_failed(&mut self, stream: &ares_cuda::Stream) {
        self.part.step_failed(stream)
    }
}

/// A model with `rows` as the tower's rows and a counter of tower calls.
fn pictured(inner: &Arc<Mixture>, width: u32, rows: Vec<f32>, calls: Arc<AtomicUsize>) -> Wrapped {
    let part = inner.clone();
    let rows = Arc::new(rows);
    Wrapped::new(inner.clone())
        .words()
        .cache(true)
        .encode(|prompt| {
            let Prompt::Text(text) = prompt else {
                return Err(EngineError::Unsupported(
                    "the made-up model has no chat template".into(),
                ));
            };
            let mut out = EncodedPrompt::default();
            for word in text.split_whitespace() {
                if word == "img" {
                    let first = out.tokens.len() as u32;
                    let image = image();
                    let rows = image.rows() as usize;
                    out.images.push(ImageSpan { first, image });
                    out.tokens.extend(std::iter::repeat_n(PAD, rows));
                } else {
                    out.tokens.extend(words(&Prompt::Text(word.into()))?);
                }
            }
            Ok(out)
        })
        .vision(Vision { width, max_rows: 64, device: 0, units: 1 })
        .open(move |cx| {
            let rows = rows.clone();
            let calls = calls.clone();
            Ok(Box::new(Watched { part: part.open(cx)?, rows, calls }))
        })
}

/// The greedy tokens after `prompt` (`t5 t9 ...`, `img` for the image).
fn ask(runtime: &Runtime, id: u64, prompt: String, max_tokens: u32) -> Vec<u32> {
    let (tx, rx) = mpsc::channel();
    let text = Arc::new(Mutex::new(String::new()));
    let sink = EventSink::new(move |event| {
        match event {
            Event::Text(piece) => text.lock().unwrap().push_str(&piece),
            Event::Done { .. } => {
                let tokens = text
                    .lock()
                    .unwrap()
                    .split_whitespace()
                    .map(|w| w[1..].parse().unwrap())
                    .collect();
                let _ = tx.send(Ok(tokens));
            }
            Event::Error(error) => {
                let _ = tx.send(Err(error.to_string()));
            }
            _ => {}
        }
        true
    });
    runtime
        .submit(
            GenerateRequest {
                lora: None,
                model: "made".into(),
                prompt: Prompt::Text(prompt),
                sampling: Sampling { temperature: Some(0.0), ..Sampling::default() },
                max_tokens: Some(max_tokens),
                stop: Vec::new(),
                draft: false,
                cache: true,
                structure: None,
                priority: 0,
                id: RequestId(id),
            },
            sink,
        )
        .unwrap();
    rx.recv_timeout(Duration::from_secs(120)).expect("an answer in time").unwrap()
}

/// Runs the made-up model with `rows`, asking `text` twice: the image's rows reach the model
/// (they differ from the placeholder token's embedding), and the second request takes them
/// from the image store.
#[test]
fn the_made_up_model_reads_an_images_rows_and_keeps_them() {
    if !common::gpu::enabled() {
        return;
    }
    let made = Synthetic::tiny(1);
    let width = made.shape.n_embd;
    let dir = common::TempDir::new("nemochonk-images-model");
    let model_path = dir.file("model.gguf", &made.bytes(Holds::Model));
    let gguf = Gguf::open(&model_path).unwrap();
    let _ = Config::from_gguf(&gguf).unwrap();
    let device = (0..ares_cuda::device_count().expect("the CUDA driver"))
        .filter_map(|i| Device::open(i, Wait::Spin).ok())
        .max_by_key(|d| d.mem_info().map_or(0, |memory| memory.free))
        .expect("a CUDA device");
    let opts = ModelOptions {
        part: Options {
            kv: (CacheFormat::Q8, CacheFormat::Q8),
            max_rows: 4,
            own_rows: 4,
            logit_rows: 4,
            window_rows: 4,
            max_slots: 2,
            cells: CELLS,
            pool_pages: PAGES,
            ..Options::default()
        },
        headroom: 512 << 20,
        spread: Spread::Layers,
        reserve: Some(0),
        cpu_workers: Some(2),
        pass_rows: 0,
        serve: Serve::Stream,
        ..ModelOptions::default()
    };
    let inner = Arc::new(
        Mixture::new(
            gguf,
            byte_tokenizer(None),
            "made",
            std::slice::from_ref(&device),
            opts,
            CELLS,
        )
        .unwrap(),
    );
    let rows = picture_rows(width);

    // The prompt: two tokens, the image, three tokens; one token to write.
    let tokens = made.shape.tokens(8, 5);
    let text =
        format!("t{} t{} img t{} t{} t{}", tokens[0], tokens[1], tokens[2], tokens[3], tokens[4]);

    let calls = Arc::new(AtomicUsize::new(0));
    let model: Arc<dyn Model> = Arc::new(pictured(&inner, width as u32, rows, calls.clone()));
    let config = RuntimeConfig {
        pages: PAGES,
        cells_per_page: 128,
        max_slots: 2,
        window_rows: 4,
        warm_up: false,
        ..RuntimeConfig::default()
    };
    let mut gpu = GpuConfig::new(&config, &*model);
    gpu.ram_limit += 512 << 20;
    gpu.vram_headroom = 512 << 20;
    let runtime = Runtime::start_gpu(model, vec![device], config, gpu).expect("the runtime starts");
    let all = made.shape.n_expert as u32;
    inner.fill(&mut |_| (0..all).collect()).expect("the parts are open").expect("the tiers fill");

    let first = ask(&runtime, 1, text.clone(), 4);
    let second = ask(&runtime, 2, text.clone(), 4);
    assert_eq!(first, second, "the second request takes the image's rows from the store");
    assert_eq!(calls.load(Ordering::Relaxed), 1, "the tower ran once for the image");
    // The same tokens without the image: the cells gather the placeholder token's rows.
    let plain = format!(
        "t{} t{} t{} t{} t{} t{} t{} t{} t{} t{}",
        tokens[0], tokens[1], PAD, PAD, PAD, PAD, PAD, tokens[2], tokens[3], tokens[4]
    );
    let placeholder = ask(&runtime, 3, plain, 4);
    assert_ne!(first, placeholder, "the image's rows take the place of the pad token's");
    runtime.shutdown();
}
