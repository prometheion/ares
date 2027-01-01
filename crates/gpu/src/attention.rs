//! Attention over the stored K/V formats (`ares_cuda::AttentionKernels`) and its plan.
//!
//! The formats, geometry, rows and plan layout are the shared plain data of `ares-core`; the
//! buffers are `ares-cuda`'s, and the planner, its configuration and its plan are each backend's
//! own (their items have other shapes), behind the traits here.

use std::ops::Range;

use crate::{
    AttendBuffers, CacheFormat, CacheGeometry, DevicePtr, FarBlocks, Gpu, ListHandOver, Result,
};

/// The attention kernels of a device, with `ares_cuda::AttentionKernels`'s methods.
///
/// # Safety
///
/// Every launch is `unsafe` with the contract of the `ares-cuda` method of its name. A backend
/// without the far pool of K and V beyond VRAM refuses a far pool that is not null, and one
/// without copies of far blocks in VRAM ([`AttentionKernels::far_blocks`]) a far map or copies
/// that are not null.
#[allow(clippy::too_many_arguments, clippy::missing_safety_doc)]
pub trait AttentionKernels<B: Gpu>: Clone + Send + Sync + std::fmt::Debug + Sized {
    fn load(device: &B::Device) -> Result<Self>;
    fn device(&self) -> &B::Device;
    /// How the planner cuts a step on this device: for the workgroups it runs at once.
    fn plan_config(&self) -> B::PlanConfig;
    /// Refuses, when a model's attention opens, a geometry whose rows this device's kernels
    /// cannot attend for (`ares_cuda::AttentionKernels::check`: on Turing at a head size of
    /// 256, more than 16 query heads a KV head). A backend that refuses none keeps this.
    fn check(&self, geo: &CacheGeometry) -> Result<()> {
        let _ = geo;
        Ok(())
    }
    unsafe fn attend(
        &self,
        stream: &B::Stream,
        geo: &CacheGeometry,
        plan: &B::PlanBuffers,
        buffers: &AttendBuffers,
        scale: f32,
    ) -> Result<()>;
    /// Measures on this device when rows of `geo` gain by reading the cells they picked together
    /// (`ares_cuda::AttentionKernels::measure_together`), for a model whose prompts do. A backend
    /// without such kernels keeps this.
    fn measure_together(&mut self, geo: &CacheGeometry) -> Result<()> {
        let _ = geo;
        Ok(())
    }
    /// What [`AttentionKernels::measure_together`] found, for the load log: how many times the
    /// cells of one of its rows a tile's union may have, in 256ths of all its rows' cells
    /// (`ares_cuda::AttentionKernels::union_share`).
    fn union_share(&self) -> Option<u32> {
        None
    }
    /// The rows of the plan's tiles that gain by reading the cells they picked together
    /// ([`Plan::read_together`]), in front of [`AttentionKernels::attend`]; `room` is scratch for
    /// it, as many bytes as it says. A backend without such kernels makes no tiles and keeps
    /// this.
    unsafe fn attend_together(
        &self,
        stream: &B::Stream,
        geo: &CacheGeometry,
        plan: &B::PlanBuffers,
        buffers: &AttendBuffers,
        scale: f32,
        room: (DevicePtr, u64),
    ) -> Result<()> {
        let _ = (stream, geo, plan, buffers, scale, room);
        Ok(())
    }
    unsafe fn append(
        &self,
        stream: &B::Stream,
        geo: &CacheGeometry,
        rows: DevicePtr,
        n_rows: u32,
        k: DevicePtr,
        v: DevicePtr,
        tables: DevicePtr,
        exact_pool: DevicePtr,
        converted_pool: DevicePtr,
        far_pool: DevicePtr,
        far_map: DevicePtr,
        status: DevicePtr,
    ) -> Result<()>;
    unsafe fn convert(
        &self,
        stream: &B::Stream,
        geo: &CacheGeometry,
        jobs: DevicePtr,
        n_jobs: u32,
        exact_pool: DevicePtr,
        converted_pool: DevicePtr,
        far_pool: DevicePtr,
        far_map: DevicePtr,
        status: DevicePtr,
    ) -> Result<()>;
    unsafe fn encode_tile_f32(
        &self,
        stream: &B::Stream,
        src: DevicePtr,
        rows: u32,
        head_dim: u32,
        format: CacheFormat,
        use_mean: bool,
        mean_out: DevicePtr,
        rows_out: DevicePtr,
        status: DevicePtr,
    ) -> Result<()>;
    /// Whether the device keeps copies of far blocks in VRAM (`ares_cuda::FarBlocks`): a
    /// backend without them keeps this, and the methods below refuse.
    fn far_blocks(&self) -> bool {
        false
    }
    unsafe fn far_reset(&self, stream: &B::Stream, far: &FarBlocks) -> Result<()> {
        let _ = (stream, far);
        Err(no_far_blocks())
    }
    unsafe fn far_resolve(
        &self,
        stream: &B::Stream,
        geo: &CacheGeometry,
        far: &FarBlocks,
        far_pool: DevicePtr,
        rows: (DevicePtr, u32),
        lists: (DevicePtr, DevicePtr, u32),
        tables: DevicePtr,
    ) -> Result<()> {
        let _ = (stream, geo, far, far_pool, rows, lists, tables);
        Err(no_far_blocks())
    }
    unsafe fn far_forget(
        &self,
        stream: &B::Stream,
        far: &FarBlocks,
        slots: Range<u32>,
    ) -> Result<()> {
        let _ = (stream, far, slots);
        Err(no_far_blocks())
    }
}

fn no_far_blocks() -> crate::Error {
    ares_vulkan::Error::Invalid {
        what: "far blocks",
        detail: "this backend keeps no copies of far blocks in VRAM".into(),
    }
    .into()
}

/// How a planner cuts the work (`ares_cuda::PlanConfig`, `ares_vulkan::PlanConfig`), with the
/// bounds that size the room for its plans.
pub trait PlanConfig: Copy + Send + Sync + std::fmt::Debug {
    /// The work-groups (CUDA: blocks) a step aims for, which sizes the room for partial
    /// states.
    fn target_blocks(&self) -> u32;
    fn state_slots_bound(
        &self,
        kv_heads: u32,
        q_per_kv: u32,
        rows: u32,
        alone: u32,
        sequences: u32,
        mean: bool,
    ) -> u64;
    fn row_slots_bound(cells: u32) -> u64;
    fn plan_bytes_bound(
        &self,
        kv_heads: u32,
        q_per_kv: u32,
        rows: u32,
        alone: u32,
        sequences: u32,
        mean: bool,
    ) -> u64;
    /// The most items one item of the planner becomes when the device's shapes cut it by rows.
    fn cut_items_bound(&self, q_per_kv: u32) -> u64;
}

/// The planner of a step's attention (`ares_cuda::Planner`).
pub trait Planner<B: Gpu>: Sized {
    fn new(geo: CacheGeometry, cfg: B::PlanConfig, n_rows: u32) -> Self;
    fn dense(&mut self, table: u32, entries: &[u32], first_row: u32, n_rows: u32, pos0: u32);
    fn window(
        &mut self,
        table: u32,
        entries: &[u32],
        first_row: u32,
        n_rows: u32,
        pos0: u32,
        swap: Option<(u32, u32)>,
    );
    fn sparse(&mut self, table: u32, entries: &[u32], row: u32, pos: u32, ranges: &[Range<u32>]);
    /// As [`Planner::sparse`], for a row whose results must not depend on what else the step
    /// holds (a decode row, a row of a draft window; the rows of a link of an MTP block are not, a
    /// draft that differs by a bit costs no more than its acceptance): it gets the pieces and
    /// the kernel it has as the only row of a step. `swap` names one tile and the entry the row
    /// reads it from instead of the table's, as in [`Planner::window`].
    fn sparse_alone(
        &mut self,
        table: u32,
        entries: &[u32],
        row: u32,
        pos: u32,
        ranges: &[Range<u32>],
        swap: Option<(u32, u32)>,
    );
    /// A row of a draft tree that must have the bits it has alone in a step:
    /// planned like [`Planner::window`] for one row with `ranges` of cells and
    /// an optional swapped tile (`swap`).
    fn tree_row(
        &mut self,
        table: u32,
        entries: &[u32],
        row: u32,
        pos: u32,
        ranges: &[Range<u32>],
        swap: Option<(u32, u32)>,
    );
    /// Consecutive rows of a sliding-window layer: each sees its newest `window` cells up to its
    /// own position. A backend that can batch rows in the prompt kernel does; one that cannot
    /// plans them as sparse rows.
    fn sliding(
        &mut self,
        table: u32,
        entries: &[u32],
        first_row: u32,
        n_rows: u32,
        pos0: u32,
        window: u32,
    );
    fn finish(self) -> B::Plan;
}

/// A finished plan (`ares_cuda::Plan`).
pub trait Plan<B: Gpu>: Clone + Send + std::fmt::Debug {
    /// Bytes of state scratch the plan needs.
    fn state_bytes(&self, geo: &CacheGeometry) -> u64;
    /// The state slots it uses.
    fn state_slots(&self) -> u32;
    /// The bytes of its arrays as the kernels read them.
    fn bytes(&self) -> u64;
    /// The bytes of them the host writes and a step sends, from their start: all, or what lies
    /// in front of the ranges the device writes ([`Plan::listed`]).
    fn written(&self) -> u64;
    /// Writes the arrays into `dst` (at least [`Plan::written`]).
    fn write(&self, dst: &mut [u8]);
    /// Where the items and the ranges of cells lie: what a plan of device-made lists
    /// ([`Plan::listed`]) has the selection hand its lists over to and write them into, as
    /// offsets from where the arrays are.
    fn list_arrays(&self) -> (u64, u64);
    /// The arrays in a buffer of their own on `device`.
    fn upload(&self, device: &B::Device) -> Result<B::PlanBuffers>;
    /// The plan's buffers for arrays the caller wrote at `base` with [`Plan::write`].
    ///
    /// # Safety
    ///
    /// `base` must hold the bytes [`Plan::write`] wrote while the buffers are used.
    unsafe fn on_device(&self, base: DevicePtr) -> B::PlanBuffers;

    /// The plan of a step whose rows read the cells a device-made list gives them: the
    /// indexer's selection of rows past its dense limit (`IndexerKernels::select`), which writes
    /// each row's ranges at its [`ListHandOver::ranges_off`] (room for `cap` ranges a row) and
    /// hands its pieces over. Each of `rows` (in the step's order of sequences) reads in
    /// `converted` pieces over entries of stored formats and `exact` pieces over exact entries,
    /// one item per piece and KV head of the device's `kv_heads`; the rows of a step are
    /// `n_rows`, and `q_per_kv` query heads read a KV head.
    fn listed(
        n_rows: u32,
        rows: &[ListedRow],
        kv_heads: u32,
        q_per_kv: u32,
        cap: u32,
    ) -> (Self, Vec<ListHandOver>)
    where
        Self: Sized;

    /// Lets the rows of a listed plan that belong to prompts (`prompts`, ranges of the step's rows,
    /// each of one sequence) read the cells they picked together where the backend has kernels
    /// for it (`ares_cuda::Plan::read_together`): the device decides for each tile of rows. The
    /// plan then takes at most `most_slots` state slots, or as many as it did.
    fn read_together(
        &mut self,
        geo: &CacheGeometry,
        config: &B::PlanConfig,
        prompts: &[Range<u32>],
        most_slots: u64,
    ) {
        let _ = (geo, config, prompts, most_slots);
    }

    /// The plan of a step whose rows only write keys and values: each of `rows` (of the
    /// step's `n_rows`) with its table and position, and nothing to read (`converted` and
    /// `exact` are not read).
    fn keys_only(n_rows: u32, rows: &[ListedRow]) -> Self
    where
        Self: Sized;
}

/// A row of a step whose cells a list gives ([`Plan::listed`]): its number in the step, its
/// table and position, and its pieces over the two kinds of entries.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ListedRow {
    pub row: u32,
    pub table: u32,
    pub pos: u32,
    pub converted: u32,
    pub exact: u32,
}

/// [`Plan::listed`] over a backend's plan types (`ares_cuda`'s and `ares_vulkan`'s, which have
/// the same fields): one body for both.
macro_rules! listed_plan {
    ($backend:ident) => {
        fn listed(
            n_rows: u32,
            rows: &[$crate::ListedRow],
            kv_heads: u32,
            q_per_kv: u32,
            cap: u32,
        ) -> (Self, Vec<$crate::ListHandOver>) {
            use $backend::{AttnItem, AttnRow, AttnShape};
            let mut plan = $backend::Plan {
                rows: vec![AttnRow::default(); n_rows as usize],
                row_ids: (0..n_rows).collect(),
                device_ranges: (n_rows * cap * 3) as usize,
                needs_merge: true,
                ..$backend::Plan::default()
            };
            let mut slots = 0;
            for r in rows {
                let n_slots = r.converted + r.exact;
                plan.rows[r.row as usize] =
                    AttnRow { table: r.table, pos: r.pos, slot_base: slots, n_slots };
                slots += n_slots;
            }
            // The items of each kind of entry, all rows' together: a launch each.
            let mut hands = vec![$crate::ListHandOver::default(); n_rows as usize];
            for exact_list in [false, true] {
                let start = plan.items.len();
                for r in rows {
                    let hand = &mut hands[r.row as usize];
                    let (pieces, first) = if exact_list {
                        (hand.item_exact, hand.pieces_exact) = (plan.items.len() as u32, r.exact);
                        (r.exact, r.converted)
                    } else {
                        (hand.item_conv, hand.pieces_conv) = (plan.items.len() as u32, r.converted);
                        (r.converted, 0)
                    };
                    for piece in 0..pieces {
                        for kv_head in 0..kv_heads {
                            plan.items.push(AttnItem {
                                table: r.table,
                                row0: r.row,
                                n_rows: 1,
                                kv_head,
                                flags: u32::from(!exact_list),
                                slot: first + piece,
                                ..AttnItem::default()
                            });
                        }
                    }
                }
                if plan.items.len() > start {
                    plan.groups.push((AttnShape::for_vecs(q_per_kv), start..plan.items.len()));
                }
            }
            for (row, hand) in hands.iter_mut().enumerate() {
                (hand.ranges_off, hand.kv_heads) = (row as u32 * cap * 3, kv_heads);
            }
            plan.state_slots = slots;
            (plan, hands)
        }

        fn keys_only(n_rows: u32, rows: &[$crate::ListedRow]) -> Self {
            use $backend::AttnRow;
            let mut plan = $backend::Plan {
                rows: vec![AttnRow::default(); n_rows as usize],
                row_ids: (0..n_rows).collect(),
                ..$backend::Plan::default()
            };
            for r in rows {
                plan.rows[r.row as usize] =
                    AttnRow { table: r.table, pos: r.pos, slot_base: 0, n_slots: 0 };
            }
            plan
        }
    };
}
pub(crate) use listed_plan;

/// A plan on a device (`ares_cuda::PlanBuffers`).
pub trait PlanBuffers: Send + Sync + std::fmt::Debug {
    /// The rows' records (`AttnRow`), which the merge and the kernels after attention read.
    fn rows(&self) -> DevicePtr;
}

#[cfg(test)]
mod tests {
    use super::{ListedRow, Plan};
    use crate::{Cuda, Vulkan};

    /// Two sequences past the dense limit, one with a piece of exact entries: both backends'
    /// plans of the lists are the same, item for item, and say where each row's pieces are.
    #[test]
    fn a_listed_plan_is_the_same_on_both_backends_and_hands_each_row_its_items() {
        let rows = [
            ListedRow { row: 0, table: 0, pos: 4100, converted: 3, exact: 0 },
            ListedRow { row: 1, table: 0, pos: 4101, converted: 3, exact: 1 },
            ListedRow { row: 2, table: 64, pos: 9000, converted: 2, exact: 1 },
        ];
        let (cuda, hands) = <ares_cuda::Plan as Plan<Cuda>>::listed(3, &rows, 2, 8, 5);
        let (vulkan, vk_hands) = <ares_vulkan::Plan as Plan<Vulkan>>::listed(3, &rows, 2, 8, 5);
        assert_eq!(hands, vk_hands);
        assert_eq!(cuda.state_slots, 10);
        assert_eq!(cuda.state_slots, vulkan.state_slots);
        assert_eq!((cuda.ranges.len(), cuda.device_ranges, cuda.row_ids.len()), (0, 45, 3));
        // The ranges are the device's: behind all the host writes, and not in its bytes.
        let layout = cuda.layout();
        assert_eq!(layout.ranges, layout.written);
        assert_eq!(layout.bytes, layout.written + 45 * 4 + 12);
        assert_eq!(format!("{layout:?}"), format!("{:?}", vulkan.layout()));
        let mut bytes = vec![0xa5u8; layout.written as usize];
        cuda.write(&mut bytes);
        assert_eq!(bytes[layout.row_ids as usize + 8..][..4], 2u32.to_le_bytes());
        assert_eq!(format!("{:?}", cuda.items), format!("{:?}", vulkan.items));
        assert_eq!(format!("{:?}", cuda.rows), format!("{:?}", vulkan.rows));
        // Converted pieces first (one launch), then the exact ones (another), two KV heads each.
        assert_eq!(cuda.items.len(), (3 + 3 + 2 + 1 + 1) * 2);
        assert_eq!(cuda.groups.len(), 2);
        assert_eq!((cuda.groups[0].1.clone(), cuda.groups[1].1.clone()), (0..16, 16..20));
        assert_eq!((hands[1].item_conv, hands[1].pieces_conv), (6, 3));
        assert_eq!((hands[1].item_exact, hands[1].pieces_exact), (16, 1));
        assert_eq!((hands[2].ranges_off, hands[2].kv_heads), (30, 2));
        // A row's exact piece takes the slot after its converted ones.
        let exact = &cuda.items[18];
        assert_eq!((exact.row0, exact.slot, exact.flags), (2, 2, 0));
        assert_eq!((cuda.rows[2].slot_base, cuda.rows[2].n_slots), (7, 3));
    }
}
