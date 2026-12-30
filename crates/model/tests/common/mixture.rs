//! What the tests that open mixtures share: a mixture with its MTP block opened as a server opens
//! it, and the pages its parts took held to its plan.

use std::path::Path;
use std::sync::Arc;

use ares_gguf::Gguf;
use ares_gpu::GpuDevice;
use ares_model::mixture::{BlockPlan, Mixture, MixtureGpu, ModelOptions};

use super::model::byte_tokenizer;

/// The mixture of `gguf` on `devices` for `cells` tokens, with the MTP block of the file at
/// `block`, which the plan of the model knows before its parts take anything.
pub fn open<D: GpuDevice<Gpu: MixtureGpu>>(
    gguf: Gguf,
    block: Option<&Path>,
    devices: &[D],
    mut opts: ModelOptions,
    cells: u32,
) -> Mixture<D::Gpu> {
    let block = block.map(|path| Gguf::open(path).unwrap());
    if let Some(file) = &block {
        let plan = BlockPlan::of::<D::Gpu>(&gguf, file).expect("the block of the model");
        opts.part.mtp_block = Some(Arc::new(plan));
    }
    let model = Mixture::new(gguf, byte_tokenizer(None), "made", devices, opts, cells).unwrap();
    match block {
        Some(file) => model.with_mtp(file).expect("the MTP block fits"),
        None => model,
    }
}

/// Checks that the parts of a `model` that runs took the pages its plan counts on every device:
/// those of the model alone, for the block has a pool of its own. The runtime rounds what a page
/// takes up to a whole byte.
pub fn pages_are_planned<B: MixtureGpu>(model: &Mixture<B>) {
    const MOST_PAGES: u64 = 4096;
    let reports = model.reports();
    assert_eq!(reports.len(), model.placement().devices.len(), "a part on every device");
    for (plan, part) in model.placement().devices.iter().zip(reports) {
        let pages = part.ledger.iter().find(|(name, _)| name == "state pages");
        let pages = pages.map_or(0, |(_, bytes)| *bytes);
        assert!(
            (plan.pools..plan.pools + MOST_PAGES).contains(&pages),
            "device {} took {pages} bytes of pages, the plan counts {}",
            part.index,
            plan.pools
        );
    }
}
