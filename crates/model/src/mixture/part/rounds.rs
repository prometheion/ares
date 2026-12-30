//! The rounds of a pass's experts, planned on the host.
//!
//! The many-row kernels compute *items*: an expert and up to a tile of the rows that picked it
//! (`ares_cuda::ROWS_TILES`). In a pass the host has the picks of every row before the experts of
//! a layer run, and it alone knows which of them a round can compute: those that are in VRAM now. So
//! it writes the plan of each launch itself ([`ares_gpu::RowsPlanLayout::write`]): the experts of
//! this round and no others, for all rows of a chunk, in *batches*.
//!
//! - An expert is read once for each of its items, whatever micro-batches its rows come from, and
//!   the items are as full as its rows allow: whole tiles of 64, and the rest in the smallest tile that
//!   holds it.
//! - A batch has items of one tile and as many pairs as the buffer of the hidden values holds. A chunk
//!   can so have thousands of rows of experts with wide hidden values: before, the hidden values of all its
//!   pairs had to fit at once, which cut the chunks of Mistral 5 Nano at 1290 rows, and a prompt of 6000 read
//!   every expert's weights five times for 25 rows each.

use ares_gpu::{ROWS_TILES, RowsItem};

/// The picks of the rows of a chunk, sorted by expert.
#[derive(Debug, Default)]
pub(super) struct ChunkPicks {
    /// Where the pairs of each expert begin, and where those of the last one end.
    starts: Vec<u32>,
    /// The row (in the chunk) and the router weight of each pair, an expert's in the order of its rows.
    pairs: Vec<(u32, f32)>,
}

impl ChunkPicks {
    /// Sorts the picks of a chunk: `ids` and `weights`, `top_k` for each row, as the router's record has
    /// them. An id that is no expert's is left out.
    pub(super) fn sort(
        &mut self,
        n_experts: usize,
        top_k: usize,
        ids: &[[u8; 4]],
        weights: &[[u8; 4]],
    ) {
        self.starts.clear();
        self.starts.resize(n_experts + 1, 0);
        for id in ids {
            if let Some(count) = self.starts.get_mut(u32::from_le_bytes(*id) as usize + 1) {
                *count += 1;
            }
        }
        for e in 0..n_experts {
            self.starts[e + 1] += self.starts[e];
        }
        self.pairs.clear();
        self.pairs.resize(self.starts[n_experts] as usize, (0, 0.0));
        let mut next = self.starts.clone();
        for (p, (id, weight)) in ids.iter().zip(weights).enumerate() {
            let expert = u32::from_le_bytes(*id) as usize;
            if expert < n_experts {
                self.pairs[next[expert] as usize] =
                    ((p / top_k) as u32, f32::from_le_bytes(*weight));
                next[expert] += 1;
            }
        }
    }

    /// The pairs of `expert`.
    fn of(&self, expert: u32) -> &[(u32, f32)] {
        let at = expert as usize;
        &self.pairs[self.starts[at] as usize..self.starts[at + 1] as usize]
    }
}

/// The items of one launch, with the pairs they cover.
#[derive(Debug, Default, PartialEq)]
pub(super) struct Batch {
    pub(super) tile: u32,
    pub(super) items: Vec<RowsItem>,
    pub(super) pairs: Vec<(u32, f32)>,
}

/// Gives `launch` the batches that compute `experts` for the rows of `picks`, each of at most
/// `most` pairs (a tile of 64 at least).
pub(super) fn batches<E>(
    picks: &ChunkPicks,
    experts: &[u32],
    most: u32,
    mut launch: impl FnMut(&Batch) -> Result<(), E>,
) -> Result<(), E> {
    let largest = ROWS_TILES[ROWS_TILES.len() - 1];
    let most = most.max(largest) as usize;
    let mut batch = Batch::default();
    for (at, tile) in ROWS_TILES.into_iter().enumerate().rev() {
        batch.tile = tile;
        // An expert's rows beyond its whole tiles of the largest size: this tile's if they do not
        // fit the next smaller one.
        let below = at.checked_sub(1).map_or(0, |at| ROWS_TILES[at] as usize);
        for expert in experts {
            let pairs = picks.of(*expert);
            let whole = pairs.len() / largest as usize * largest as usize;
            let rest = pairs.len() - whole;
            let mine = match (tile == largest, rest > below && rest <= tile as usize) {
                (true, true) => pairs,
                (true, false) => &pairs[..whole],
                (false, true) => &pairs[whole..],
                (false, false) => continue,
            };
            for item in mine.chunks(tile as usize) {
                if batch.pairs.len() + item.len() > most {
                    launch(&batch)?;
                    batch.items.clear();
                    batch.pairs.clear();
                }
                let (first, count) = (batch.pairs.len() as u32, item.len() as u32);
                batch.items.push(RowsItem { expert: *expert, first, count });
                batch.pairs.extend_from_slice(item);
            }
        }
        if !batch.items.is_empty() {
            launch(&batch)?;
            batch.items.clear();
            batch.pairs.clear();
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::convert::Infallible;

    use ares_gpu::RowsPlanLayout;

    use super::*;

    /// Every pair of the experts asked for is in one item of one batch, items are full but for an
    /// expert's last, no batch is larger than asked, and its plan has room for its items.
    #[test]
    fn every_pair_of_the_experts_asked_for_is_computed_once() {
        let (n_experts, top_k, rows) = (40usize, 4usize, 700usize);
        // Expert 0 is every row's; the others get fewer the higher their number.
        let mut ids = Vec::new();
        let mut state = 9u64;
        for _ in 0..rows {
            let others = (1..top_k as u64).map(|_| {
                state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695);
                let r = (state >> 40) % 1000;
                (r * r / 26_000) as u32 + 1
            });
            ids.extend([0u32].into_iter().chain(others));
        }
        ids[4 * 17 + 2] = 77;
        let weights: Vec<[u8; 4]> = (0..ids.len()).map(|p| (p as f32).to_le_bytes()).collect();
        let bytes: Vec<[u8; 4]> = ids.iter().map(|id| id.to_le_bytes()).collect();
        let mut picks = ChunkPicks::default();
        picks.sort(n_experts, top_k, &bytes, &weights);
        let experts: Vec<u32> = (0..n_experts as u32).filter(|e| e % 3 != 1).collect();
        for most in [1, 64, 200, 100_000] {
            let mut seen = BTreeMap::new();
            let mut partial = BTreeMap::new();
            batches(&picks, &experts, most, |batch| {
                assert!(batch.pairs.len() <= most.max(64) as usize);
                let pairs = batch.pairs.len() as u32;
                let layout = RowsPlanLayout::new(n_experts as u32, pairs, batch.tile);
                let mut out = vec![0; layout.written_bytes() as usize];
                layout.write(&batch.items, &batch.pairs, &mut out).expect("a plan");
                for item in &batch.items {
                    assert!(item.count > 0 && item.count <= batch.tile);
                    if item.count < 64 {
                        assert!(item.count > batch.tile / 2 || batch.tile == 8, "{item:?}");
                        assert!(partial.insert(item.expert, ()).is_none(), "two rests");
                    }
                    for at in item.first..item.first + item.count {
                        let (row, weight) = batch.pairs[at as usize];
                        // The weight is the pick's number.
                        assert!(seen.insert(weight as usize, (item.expert, row)).is_none());
                    }
                }
                Ok::<_, Infallible>(())
            })
            .unwrap();
            let asked = ids.iter().enumerate().filter(|(_, e)| experts.contains(e));
            let want: BTreeMap<usize, (u32, u32)> =
                asked.map(|(p, e)| (p, (*e, (p / top_k) as u32))).collect();
            assert_eq!(want, seen, "{most}");
        }
    }
}
