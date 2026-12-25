//! The host-side layout and range encoding of the DeepSeek-V4.1 indexer
//! selection.
//!
//! The indexer's scores, candidate block mask and top-k cell list live on the
//! device. The sparse attention kernel takes its cells as lists of
//! `(start, end, before)` ranges instead of a cell-index list, so the host
//! turns the selected cell indices (ascending, as `select_cells` returns them)
//! into contiguous ranges. Everything here is pure host arithmetic and can be
//! tested without a device.

use crate::deepseek41::config::Config;

/// `AttnItem` flags of the converted entries the runtime reads.
pub(crate) const ITEM_CONVERTED: u32 = 1;

/// `AttnItem` flag of a compressed item whose source layer has ratio 2: its
/// page holds 64 cells rather than 128.
pub(crate) const ITEM_CELLS_64: u32 = 1 << 5;

/// Bytes of one `AttnItem` in the kernels' ABI.
pub(crate) const ATTN_ITEM_BYTES: usize = 48;

/// Bytes of one `(start, end, before)` range triple.
pub(crate) const RANGE_BYTES: usize = 12;

/// Cells one 128-token page holds for a source layer of `ratio`: 128 for
/// ratio 1 (and the window pool), 64 for ratio 2, whose 128 tokens complete
/// 64 compressed cells.
pub(crate) fn page_cells(ratio: usize) -> u32 {
    if ratio > 1 { 128 / ratio as u32 } else { 128 }
}

/// The cells of a source layer visible to a row at token position `pos`.
///
/// A row at `pos` has read the tokens `0..=pos`, and a source layer of
/// ratio `r` completes one compressed cell for every `r` tokens:
/// `floor((pos + 1) / r)` cells. For ratio 1 that is `pos + 1`; for ratio 2
/// the even positions wait in the compressor's pending input and only the
/// complete pairs are cells.
pub(crate) fn visible_cells(pos: u32, ratio: usize) -> u32 {
    if ratio == 0 {
        return 0;
    }
    let count = (u64::from(pos) + 1) / ratio as u64;
    u32::try_from(count).unwrap_or(u32::MAX)
}

/// One contiguous run of selected compressed cells.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct CellRange {
    pub start: u32,
    pub end: u32,
    /// Cells in the ranges before this one; the kernel's flat cell position
    /// maps `before .. before + (end - start)` to `start .. end`.
    pub before: u32,
}

/// Builds the contiguous ranges of `cells`, sorted ascending and without
/// duplicates. Returns the ranges and their total number of cells.
pub(crate) fn cell_ranges(cells: &[u32]) -> (Vec<CellRange>, u32) {
    let mut sorted = cells.to_vec();
    sorted.sort_unstable();
    sorted.dedup();
    let mut ranges = Vec::new();
    let mut total = 0u32;
    let mut index = 0usize;
    while index < sorted.len() {
        let start = sorted[index];
        let before = total;
        let mut end = start.saturating_add(1);
        index += 1;
        while index < sorted.len() && sorted[index] == end {
            end = end.saturating_add(1);
            index += 1;
        }
        let count = end.saturating_sub(start);
        total = total.saturating_add(count);
        ranges.push(CellRange { start, end, before });
    }
    (ranges, total)
}

/// Writes the ranges as the kernels' `(start, end, before)` u32 triples.
/// Returns the bytes written, or `None` when `out` is too small.
#[cfg(test)]
pub(crate) fn write_ranges(ranges: &[CellRange], out: &mut [u8]) -> Option<usize> {
    let needed = ranges.len().checked_mul(RANGE_BYTES)?;
    if out.len() < needed {
        return None;
    }
    for (index, range) in ranges.iter().enumerate() {
        let at = index * RANGE_BYTES;
        out[at..at + 4].copy_from_slice(&range.start.to_le_bytes());
        out[at + 4..at + 8].copy_from_slice(&range.end.to_le_bytes());
        out[at + 8..at + 12].copy_from_slice(&range.before.to_le_bytes());
    }
    Some(needed)
}

/// One sparse-attention item of a single row, in the kernels' ABI.
///
/// Every item covers exactly one row (`row0 = 0`, `n_rows = 1`) and one KV
/// head (`kv_head = 0`); the row it names in [`AttnRow`](ares_gpu::AttnRow)
/// has `n_slots >= 1`, and `slot` is one of its pieces (`slot < n_slots`).
/// The window item is piece 0 and the selected compressed cells are piece 1.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct AttnItemFields {
    pub table: u32,
    pub ranges_off: u32,
    pub n_ranges: u32,
    pub total: u32,
    pub flags: u32,
    pub slot: u32,
}

/// Writes one 48-byte `AttnItem` with the single-row contract described on
/// [`AttnItemFields`]. Returns `false` when `out` is shorter than 48 bytes.
pub(crate) fn write_attn_item(out: &mut [u8], fields: AttnItemFields) -> bool {
    if out.len() < ATTN_ITEM_BYTES {
        return false;
    }
    let values = [
        fields.table,
        0, // row0
        1, // n_rows: one item per row
        0, // kv_head
        fields.ranges_off,
        fields.n_ranges,
        fields.total,
        fields.flags,
        fields.slot,
        0, // swap_tile
        0, // swap_entry
        0, // window
    ];
    for (index, value) in values.into_iter().enumerate() {
        let at = index * 4;
        out[at..at + 4].copy_from_slice(&value.to_le_bytes());
    }
    true
}

/// The device buffers and strides of one row's indexer selection.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct CandidateLayout {
    /// Blocks of `candidate_block_size` cells in `score_stride` cells.
    pub max_blocks: u32,
    /// u32 words of the candidate block mask per row.
    pub mask_words: u32,
}

/// The sizes of a candidate-block mask over `max_cells` cells.
pub(crate) fn candidate_layout(max_cells: u32, block: u32) -> CandidateLayout {
    let block = block.max(1);
    let max_blocks = max_cells.div_ceil(block);
    CandidateLayout { max_blocks, mask_words: max_blocks.div_ceil(32) }
}

/// Buffer layout and byte counts of one row's selection scratch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct SelectionLayout {
    /// Scores per row: the most visible compressed cells of any source.
    pub score_stride: u32,
    /// Selected-cell slots per row: `top_k`, at least one for the buffer.
    pub cell_stride: u32,
    /// Candidate blocks per row.
    pub max_blocks: u32,
    /// Candidate mask u32 words per row.
    pub mask_words: u32,
    pub scores_bytes: u64,
    pub block_scores_bytes: u64,
    pub mask_bytes: u64,
    pub cells_bytes: u64,
    pub ranges_bytes: u64,
    /// Device selection scratch bytes (scores, blocks, mask, scalars, cells,
    /// item and ranges).
    pub device_bytes: u64,
    /// Pinned staging bytes for the scalars, counts, cells read-back, item and
    /// ranges.
    pub pinned_bytes: u64,
}

/// Plans the selection scratch of one row at `context`.
pub(crate) fn selection_layout(config: &Config, context: u32) -> SelectionLayout {
    let a = &config.attention;
    let max_cells = a
        .compress_ratios
        .iter()
        .filter(|&&ratio| ratio > 0)
        .map(|&ratio| (context as usize / ratio) as u32)
        .max()
        .unwrap_or(0)
        .max(1);
    let score_stride = max_cells;
    let cell_stride = u32::try_from(a.indexer.top_k).unwrap_or(u32::MAX).max(1);
    let block = u32::try_from(a.indexer.candidate_block_size).unwrap_or(0).max(1);
    let candidate = candidate_layout(score_stride, block);
    let max_blocks = candidate.max_blocks.max(1);
    let mask_words = candidate.mask_words.max(1);
    let scores_bytes = u64::from(score_stride) * 4;
    let block_scores_bytes = u64::from(max_blocks) * 4;
    let mask_bytes = u64::from(mask_words) * 4;
    let cells_bytes = (u64::from(cell_stride) * 4).max(16);
    let ranges_bytes = (u64::from(cell_stride) * RANGE_BYTES as u64).max(16);
    let device_bytes = scores_bytes
        + block_scores_bytes
        + mask_bytes
        + 16 // scalar upload (cell count, block count, output count)
        + cells_bytes
        + ATTN_ITEM_BYTES as u64
        + ranges_bytes;
    let pinned_bytes = 16 // scalar staging
        + 16 // counts read-back
        + cells_bytes
        + ATTN_ITEM_BYTES as u64
        + ranges_bytes;
    SelectionLayout {
        score_stride,
        cell_stride,
        max_blocks,
        mask_words,
        scores_bytes,
        block_scores_bytes,
        mask_bytes,
        cells_bytes,
        ranges_bytes,
        device_bytes,
        pinned_bytes,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn page_cells_follow_the_compression_ratio() {
        assert_eq!(page_cells(0), 128);
        assert_eq!(page_cells(1), 128);
        assert_eq!(page_cells(2), 64);
    }

    #[test]
    fn visible_cells_follow_token_pairs_and_ratio_one() {
        assert_eq!(visible_cells(0, 2), 0);
        assert_eq!(visible_cells(1, 2), 1);
        assert_eq!(visible_cells(2, 2), 1);
        assert_eq!(visible_cells(3, 2), 2);
        assert_eq!(visible_cells(127, 2), 64);
        assert_eq!(visible_cells(128, 2), 64);
        assert_eq!(visible_cells(129, 2), 65);
        assert_eq!(visible_cells(0, 1), 1);
        assert_eq!(visible_cells(10, 1), 11);
        assert_eq!(visible_cells(10, 0), 0);
    }

    #[test]
    fn cell_ranges_merge_contiguous_cells_and_count_before() {
        let (ranges, total) = cell_ranges(&[5, 7, 8, 9, 20]);
        assert_eq!(total, 5);
        assert_eq!(
            ranges,
            vec![
                CellRange { start: 5, end: 6, before: 0 },
                CellRange { start: 7, end: 10, before: 1 },
                CellRange { start: 20, end: 21, before: 4 },
            ]
        );
        let mut bytes = vec![0u8; ranges.len() * RANGE_BYTES];
        assert_eq!(write_ranges(&ranges, &mut bytes), Some(bytes.len()));
        let words: Vec<u32> =
            bytes.as_chunks::<4>().0.iter().map(|chunk| u32::from_le_bytes(*chunk)).collect();
        assert_eq!(words, vec![5, 6, 0, 7, 10, 1, 20, 21, 4]);

        // Unsorted and repeated cells still produce sorted distinct ranges.
        let (ranges, total) = cell_ranges(&[8, 5, 7, 8, 9, 5]);
        assert_eq!(total, 4);
        assert_eq!(
            ranges,
            vec![
                CellRange { start: 5, end: 6, before: 0 },
                CellRange { start: 7, end: 10, before: 1 },
            ]
        );
        assert_eq!(cell_ranges(&[]), (Vec::new(), 0));
        let mut too_small = [0u8; 11];
        assert_eq!(write_ranges(&ranges, &mut too_small), None);
    }

    #[test]
    fn candidate_layout_covers_blocks_and_mask_words() {
        assert_eq!(candidate_layout(1, 8), CandidateLayout { max_blocks: 1, mask_words: 1 });
        assert_eq!(candidate_layout(2048, 8), CandidateLayout { max_blocks: 256, mask_words: 8 });
        assert_eq!(
            candidate_layout(131_072, 8),
            CandidateLayout { max_blocks: 16_384, mask_words: 512 }
        );
        // The last partial block still needs a bit and a word.
        assert_eq!(candidate_layout(33, 8), CandidateLayout { max_blocks: 5, mask_words: 1 });
    }

    #[test]
    fn selection_layout_fits_scores_candidates_and_cells() {
        use crate::deepseek41::runtime::test_support::small_config;

        let config = small_config(4, true);
        let layout = selection_layout(&config, 8);
        assert_eq!(layout.score_stride, 8);
        assert_eq!(layout.cell_stride, 3);
        assert_eq!(layout.max_blocks, 4);
        assert_eq!(layout.mask_words, 1);
        assert_eq!(layout.scores_bytes, 32);
        assert_eq!(layout.block_scores_bytes, 16);
        assert_eq!(layout.mask_bytes, 4);
        assert_eq!(layout.cells_bytes, 16);
        assert_eq!(layout.ranges_bytes, 36);
        assert_eq!(layout.device_bytes, 32 + 16 + 4 + 16 + 16 + 48 + 36);
        assert_eq!(layout.pinned_bytes, 16 + 16 + 16 + 48 + 36);
    }

    #[test]
    fn attn_item_bytes_carry_the_single_row_contract() {
        let fields = AttnItemFields {
            table: 7,
            ranges_off: 2,
            n_ranges: 3,
            total: 11,
            flags: ITEM_CONVERTED,
            slot: 1,
        };
        let mut bytes = [0u8; ATTN_ITEM_BYTES];
        assert!(write_attn_item(&mut bytes, fields));
        let words: Vec<u32> =
            bytes.as_chunks::<4>().0.iter().map(|chunk| u32::from_le_bytes(*chunk)).collect();
        assert_eq!(words, vec![7, 0, 1, 0, 2, 3, 11, 1, 1, 0, 0, 0]);
        let mut short = [0u8; ATTN_ITEM_BYTES - 1];
        assert!(!write_attn_item(&mut short, fields));
    }
}
