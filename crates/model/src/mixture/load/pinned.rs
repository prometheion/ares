//! What a mixture takes and where, in numbers: `tests/golden/mixture-plans.txt` holds what the
//! plans of made-up mixtures and of the real files' headers said when they were taken (dev/0.2 at
//! dcea5c64, 2026-12-25), and a change that is to move nothing leaves every line as it is. A change
//! that moves something on purpose writes the lines this test prints into the file.
//!
//! Of each file: every device's plan with CUDA's planner and Vulkan's (one device, two by layers, two
//! on every layer), a page's bytes, the rows of a step, the floors of the slots, what the tier in
//! RAM wants, the drafters' bytes, where the experts are in the file, the key of the usage
//! profile, and the arena of every part, tensor by tensor.

use ares_core::GgmlType;
use ares_gguf::Gguf;
use ares_gpu::{CacheFormat, PlanConfig, Route};
use ares_io::ExpertMap;
use sha2::{Digest, Sha256};

use super::super::feed::{self, MtpExperts};
use super::super::mtp::{block_options, block_shape};
use super::super::part::{Frame, Options, PartShape};
use super::super::placement::{DeviceMemory, Placement, TensorChoice};
use super::super::runtime::{drafter_bytes, page_parts_for, slot_floors, step_rows_for, tier_want};
use super::super::usage::profile_key;
use super::{LayerShare, Layout, Role};
use crate::architectures::Architecture;
use crate::blocks::arena::hash_source;
use crate::mixture::describe;
use crate::nemochonk::synthetic::{Holds, Shape as NanoShape, Synthetic as Nano, Types};
use crate::pipeline::shape::{FeedForward, StreamMix};
use crate::pipeline::weights::Arena;
use crate::pipeline::{BlockResidual, DraftBlock, Shape, StreamsBlockTensors, Tensors};
use crate::qwen4exp::synthetic::Synthetic;

const MIB: u64 = 1 << 20;
const GIB: u64 = 1 << 30;

/// The lines as they were taken.
const BEFORE: &str = include_str!("../../../tests/golden/mixture-plans.txt");

/// The made-up Mistral 5 Nano without its MTP block and with it.
const NANO: [&str; 2] = ["Mistral 5 Nano, made up", "Mistral 5 Nano, made up, with its block"];

/// A model file, the file of its MTP block (the model's own, or another), and the memory of two
/// devices it is placed on.
struct File {
    name: &'static str,
    model: Gguf,
    block: Option<Gguf>,
    in_model: bool,
    memory: [u64; 2],
    cells: u32,
}

impl File {
    fn mtp(&self) -> Option<&Gguf> {
        if self.in_model { Some(&self.model) } else { self.block.as_ref() }
    }
}

/// The made-up mixtures and the headers of the real files.
fn files() -> Vec<File> {
    let dir = ares_testing::temp::TempDir::new("mixture-plans");
    let open = |name: &str, bytes: Vec<u8>| Gguf::open(dir.file(name, &bytes)).unwrap();
    let small = Synthetic::small_kernels(1);
    let mut plain = small.clone();
    plain.shape.ngram = None;
    let types = (GgmlType::Q4_0, GgmlType::Q8_0);
    let experts = Some(types);
    let made = |name, model, block, in_model| File {
        name,
        model,
        block,
        in_model,
        memory: [136 * MIB, 120 * MIB],
        cells: 4096,
    };
    let bytes = |s: &Synthetic| s.bytes_with_experts(GgmlType::Q4_0, GgmlType::Q8_0);
    let mut files = vec![
        made("small", open("small.gguf", bytes(&small)), None, false),
        made("small, no n-gram table", open("plain.gguf", bytes(&plain)), None, false),
        made(
            "small, its block packed",
            open("a.gguf", bytes(&small)),
            Some(open("packed.gguf", small.draft_bytes(experts))),
            false,
        ),
        made(
            "small, its block under the fork's names",
            open("b.gguf", bytes(&small)),
            Some(open("named.gguf", small.draft_bytes_named(experts, true))),
            false,
        ),
        made(
            "small, its block packed in the file",
            open("c.gguf", small.bytes_with_mtp(types)),
            None,
            true,
        ),
        made(
            "small, merged, with its block",
            open("d.gguf", small.bytes_merged(experts, true)),
            None,
            true,
        ),
    ];
    // Mistral 5 Nano with its MTP block in the file and without it, for a load that does not draft.
    let nano =
        |holds| Nano { shape: NanoShape::kernels(), seed: 8, types: Types::Shipped }.bytes(holds);
    let alone = open("nano.gguf", nano(Holds::Model));
    files.push(made(NANO[0], alone, None, false));
    let whole = open("nano-block.gguf", nano(Holds::ModelAndBlock));
    files.push(made(NANO[1], whole, None, false));
    for (name, quant, in_model) in [
        ("qwen4-35b-a3b", "UD-IQ3_XXS", true),
        ("qwen4-35b-a3b", "Q8_0", true),
        ("qwen3.8-flash-next", "UD-IQ2_XS", false),
        ("mistral-5-nano", "UD-Q4_K_XL", false),
    ] {
        let named = ares_hub::table::named(name).unwrap();
        let (header, bytes) = named.header(named.quant(quant).unwrap(), false);
        files.push(File {
            name: match quant {
                "UD-Q4_K_XL" => "Mistral 5 Nano in Q4_K_XL",
                "Q8_0" => "the 35B in Q8_0",
                "UD-IQ3_XXS" => "the 35B in IQ3_XXS",
                _ => "Flash-Next in IQ2_XS",
            },
            model: Gguf::hollow(&header, bytes).unwrap(),
            block: None,
            in_model,
            memory: [11 * GIB, 11 * GIB + GIB / 2],
            cells: 65_536,
        });
    }
    files
}

fn hex(hash: Sha256) -> String {
    hash.finalize().iter().take(8).map(|byte| format!("{byte:02x}")).collect()
}

/// Where the experts of the first `layers` layers of a store lie.
fn describe_map(map: &ExpertMap, layers: usize) -> String {
    let mut hash = Sha256::new();
    for layer in 0..layers {
        let experts = map.n_experts(layer).unwrap();
        hash.update(format!("\n{layer} {experts}"));
        for expert in 0..experts {
            hash.update(format!(" {:?}", map.ranges(layer, expert).unwrap().collect::<Vec<_>>()));
        }
    }
    hex(hash)
}

/// The tensors of an arena, their offsets and where their bytes come from, with the tables that
/// name them, but for the factors of matrices that have none, which the tables name since the
/// digests were taken.
fn describe_arena(arena: &Arena<'_>, tables: &str, base: usize) -> String {
    // What an indexer can have since, and Qwen4's has not.
    let tables = &tables.replace(", weights: None, query_norm: Heads", "");
    let mut hash = Sha256::new();
    for item in &arena.items {
        hash.update(format!("\n{} {} ", item.at, item.source.len()));
        hash_source(&mut hash, &item.source, base);
    }
    let tables = tables.replace(", factor: 1.0", "").replace(", factors: None", "");
    hash.update(tables);
    format!("{} tensors, {} bytes, {}", arena.items.len(), arena.len, hex(hash))
}

/// `tables` as they were written when the plans were pinned: without the forms of routers and
/// experts and the optional roles that came later, each of which must have its plain value in
/// these files. So the pinned lines say that nothing else in an arena moved.
fn as_pinned(mut tables: String) -> String {
    let form = format!(", form: {:?}", ares_gpu::ExpertForm::PLAIN);
    let activation = format!(" activation: {:?},", ares_gpu::Activation::PLAIN);
    for plain in [
        &form,
        &activation,
        ", router_bias: None",
        ", latent: None",
        ", early: None",
        ", head_v_dim: 128, updates: 1",
        ", norm_heads: 1",
    ] {
        tables = tables.replace(plain, "");
    }
    // The scalar gate and the gate matrix of a shared expert, and the mixer in front of the second
    // half, were no options, and every layer had experts.
    let options = [
        ("qkv: One(", "qkv: "),
        ("LowRank(", ""),
        ("inp: Some(", "inp: "),
        (", gate: Some(", ", gate: "),
        ("}, Some(StreamMixerW", "}, StreamMixerW"),
        ("ffn: Experts(", "moe: "),
    ];
    for (role, before) in options {
        while let Some(at) = tables.find(role) {
            let open = at + role.find('(').expect("a bracket") + 1;
            let mut depth = 1;
            let end = tables[open..].find(|c| {
                depth += i32::from(c == '(') - i32::from(c == ')');
                depth == 0
            });
            tables.remove(open + end.expect("a closing bracket"));
            tables.replace_range(at..at + role.len(), before);
        }
    }
    tables
}

/// The start of the mapping the tensors of `gguf` lie in.
fn base_of(gguf: &Gguf) -> usize {
    gguf.tensors().iter().map(|t| gguf.data(t).as_ptr() as usize).min().unwrap()
}

/// The lines of one file.
fn lines_of(file: &File) -> Vec<String> {
    let mut lines = vec![format!("== {}", file.name)];
    let gguf = &file.model;
    let (architecture, c) = describe(gguf).unwrap();
    let w = (architecture.tensors)(gguf).unwrap();
    let block = file.mtp().map(|mtp| (mtp, block_of(architecture, mtp, gguf)));
    let drafters = drafter_bytes(file.mtp(), None).min(GIB);
    let opts = Options {
        max_slots: 2,
        cells: file.cells,
        max_rows: 512,
        window_rows: 8,
        near_pages: Some(file.cells / 128 / 4),
        kv: (CacheFormat::Q8, CacheFormat::Q8),
        // The made-up devices are too small for the margins of a drafter.
        drafter_bytes: if file.cells > 4096 { drafters } else { 0 },
        ..Options::default()
    };
    lines.push(format!("drafter {}", drafter_bytes(file.mtp(), None)));
    // K and V of a page of a block of the model's kind.
    let one = c.draft_block(FeedForward::Experts(c.experts()), BlockResidual::Streams);
    let part = PartShape::whole(&one, 0..1, true);
    let frame = Frame::new(&one, &block_options(&opts), &part, 1).unwrap();
    lines.push(format!("mtp page {}", frame.page_parts().0));
    let rows = [64 * MIB, 256 * MIB, 4 * GIB, 12 * GIB].map(|total| {
        step_rows_for(&c, &[(total, u64::MAX), (12 * GIB, 4 * GIB - 4)], &opts).unwrap()
    });
    lines.push(format!("step rows {rows:?}"));
    // The key of a file that is not there is the key of its shape alone.
    if gguf.is_hollow() {
        lines.push(format!("profile {}", profile_key(gguf, &c).file_name()));
    }
    let cuda = |budget| DeviceMemory::cuda(budget, 46);
    let vulkan = |budget| DeviceMemory {
        budget,
        multiprocessors: 0,
        plan: ares_vulkan::PlanConfig::new(3 * 184, 16),
        share_basis: None,
    };
    let memory = file.memory;
    placements(&mut lines, file, (&c, &w, block.as_ref()), &opts, "cuda", &memory.map(cuda), 46);
    placements(&mut lines, file, (&c, &w, block.as_ref()), &opts, "vulkan", &memory.map(vulkan), 0);
    if let Some((mtp, block)) = &block {
        let one = block_shape(&c, block);
        let mut layout = Layout { arena: Arena::sizing(None) };
        let whole = LayerShare::whole(&one, 0);
        let layer = layout.layer(&one, 0, &block.layer, Role::Whole, &whole).unwrap();
        let mixer = layout.mixer(&block.output_mixer);
        let input = layout.mtp_in(&block.inbound).unwrap();
        let tables = format!("{layer:?} {mixer:?} {input:?}");
        let arena = describe_arena(&layout.arena, &as_pinned(tables), base_of(mtp));
        lines.push(format!("arena of the block: {arena}"));
    }
    lines
}

fn block_of<'g>(
    architecture: &Architecture,
    file: &'g Gguf,
    model: &Gguf,
) -> StreamsBlockTensors<'g> {
    match architecture.block_of(file, model).unwrap() {
        DraftBlock::Streams(block) => *block,
        DraftBlock::Layer(_) => panic!("a block of a layer of its own kind"),
    }
}

type Described<'a, 'g> =
    (&'a Shape, &'a Tensors<'g>, Option<&'a (&'g Gguf, StreamsBlockTensors<'g>)>);

/// The lines of the placements of `file` on one and two devices of `memory`, whose planner is
/// `planner`'s.
fn placements<C: PlanConfig>(
    lines: &mut Vec<String>,
    file: &File,
    (c, w, block): Described<'_, '_>,
    opts: &Options,
    planner: &str,
    memory: &[DeviceMemory<C>; 2],
    multiprocessors: u32,
) {
    let choice = |mixer, core_share, shared_on_mixer| TensorChoice {
        mixer,
        core_share,
        shared_on_mixer,
        worker_shares: Vec::new(),
    };
    let tensor = |choice: TensorChoice| {
        Placement::tensor(c, w, opts, memory, &choice, Route::Peer, &[]).unwrap()
    };
    let half = c.n_layer() / 2;
    let mut placements = vec![
        ("one device", Placement::plan(c, w, opts, &memory[..1]).unwrap()),
        ("two by layers", Placement::plan(c, w, opts, memory).unwrap()),
        ("two at the half", Placement::at(c, w, opts, memory, &[0, half, c.n_layer()]).unwrap()),
    ];
    if c.stream_mix != StreamMix::Fixed {
        placements.push(("two on every layer", tensor(choice(1, 0.625, false))));
        placements.push(("two, one of them experts alone", tensor(choice(0, 1.0, true))));
    }
    for (name, placement) in placements {
        let at = format!("{planner}, {name}");
        for (d, plan) in placement.devices.iter().enumerate() {
            lines.push(format!("{at}, device {d}: {plan:?}"));
        }
        if let Some(tensor) = &placement.tensor {
            let mut hash = Sha256::new();
            hash.update(placement.peer_owners(c));
            lines.push(format!("{at}: experts {:?}, owners {}", tensor.expert_share, hex(hash)));
        }
        let each = vec![multiprocessors.max(1); placement.n_devices()];
        let pages = page_parts_for(c, &each, opts, &placement).unwrap();
        lines.push(format!("{at}: pages {pages:?}, floors {:?}", slot_floors(c, &placement)));
        if planner != "cuda" {
            continue;
        }
        let device = placement.devices.iter().position(|d| d.head).unwrap();
        let experts = block.map(|(_, block)| MtpExperts { block, device });
        let (layout, map) =
            feed::Layout::new(&file.model, c, w, &placement, experts.as_ref()).unwrap();
        let room: Vec<u64> = placement.devices.iter().map(|d| d.slots).collect();
        let vram = layout.slot_vram(&placement, &room);
        lines.push(format!(
            "{at}: experts {} bytes, slots {vram:?}, tier {} and {} at least, map {}",
            layout.expert_bytes,
            layout.ram_wanted(&placement, &vram, 4096),
            layout.ram_floor(4096),
            describe_map(&map, layout.specs.len()),
        ));
        // The block a drive is read in counts there, which a header alone has none of.
        if file.model.is_hollow() {
            let want =
                tier_want(&file.model, file.mtp(), &Default::default(), &placement, &room).unwrap();
            lines.push(format!("{at}: {want:?}"));
        }
        for d in 0..placement.n_devices() {
            let part = placement.part(c, d);
            let mut arena = Layout { arena: Arena::sizing(None) };
            let mut tables = String::new();
            for (i, share) in part.shares.iter().enumerate() {
                let layer = part.first + i;
                let laid = arena.layer(c, layer, &w.layers[layer], part.role, share).unwrap();
                tables += &format!("{laid:?}");
            }
            if part.head {
                tables += &format!("{:?}", arena.head(w, None));
            }
            let arena = describe_arena(&arena.arena, &as_pinned(tables), base_of(&file.model));
            lines.push(format!("{at}, arena {d}: {arena}"));
        }
    }
}

#[test]
fn a_mixtures_plan_takes_the_bytes_it_took() {
    let lines: Vec<String> = files().iter().flat_map(lines_of).collect();
    let before: Vec<&str> = BEFORE.lines().collect();
    if lines != before {
        lines.iter().for_each(|line| println!("{line}"));
    }
    for (at, (line, before)) in lines.iter().zip(&before).enumerate() {
        assert_eq!(line, before, "line {} of tests/golden/mixture-plans.txt", at + 1);
    }
    assert_eq!(lines.len(), before.len());
    // A block that a load does not draft with takes nothing: the two plans are one, but for where
    // the experts lie in a file that has more behind them.
    let of = |name: &str| {
        let lines = lines.iter().skip_while(|line| **line != format!("== {name}")).skip(1);
        let lines = lines.take_while(|line| !line.starts_with("== "));
        lines.map(|line| line.split(", map ").next().unwrap()).collect::<Vec<_>>()
    };
    let alone = of(NANO[0]);
    assert!(alone.len() > 10, "{alone:?}");
    assert_eq!(alone, of(NANO[1]));
}
