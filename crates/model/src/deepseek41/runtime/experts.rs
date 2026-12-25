//! Host-side picks of a layer's routed experts for a batch of rows.
//!
//! The many-row expert kernels take a route record of `rows * top_k` pairs:
//! a header of 16 bytes, then the ids of every row's picks in the order of
//! the rows, then their weights ([`ares_gpu::ExpertShape::record_bytes`]
//! holds the decode kernel's wider form; the rows kernels read only the first
//! two parts). The runtime's router writes that record on the device; the host
//! reads it back once per layer to know which experts a chunk misses, groups
//! the pairs by expert through `plan_rows`, and brings each missing expert
//! once for all rows.

use std::collections::BTreeMap;

/// Sentinel expert id written into a rows-form route record to drop a pruned
/// pick (`expertrows_plan.cuh` drops any pair whose id is `>= n_experts`).
pub const SKIPPED_EXPERT: u32 = u32::MAX;

/// The picks of all rows of one layer, on the host.
#[derive(Clone, Debug)]
pub struct BatchPicks {
    rows: u32,
    top_k: u32,
    ids: Vec<u32>,
    weights: Vec<f32>,
    /// For every expert, the rows that picked it.
    counts: Vec<u32>,
    /// The distinct experts, ascending.
    distinct: Vec<u32>,
}

impl BatchPicks {
    /// Builds the picks of `rows` rows of `top_k` picks each.
    ///
    /// # Errors
    ///
    /// The number of ids or weights does not match the rows and `top_k`, an
    /// id is outside `n_experts`, or a weight is not finite.
    pub fn new(
        rows: u32,
        top_k: u32,
        n_experts: usize,
        ids: Vec<u32>,
        weights: Vec<f32>,
    ) -> Result<Self, String> {
        let cap = (rows as usize).saturating_mul(top_k as usize);
        if ids.len() != cap || weights.len() != cap {
            return Err(format!(
                "{} ids and {} weights for {rows} rows of {top_k} picks ({cap} pairs)",
                ids.len(),
                weights.len()
            ));
        }
        let mut counts = vec![0u32; n_experts];
        for (at, &id) in ids.iter().enumerate() {
            let e = id as usize;
            if e >= n_experts {
                return Err(format!("pick {at} names expert {id} of {n_experts}"));
            }
            counts[e] += 1;
        }
        if let Some((at, weight)) = weights.iter().enumerate().find(|(_, w)| !w.is_finite()) {
            return Err(format!("pick {at} has a non-finite weight {weight}"));
        }
        let distinct: Vec<u32> =
            counts.iter().enumerate().filter_map(|(e, &n)| (n > 0).then_some(e as u32)).collect();
        Ok(Self { rows, top_k, ids, weights, counts, distinct })
    }

    /// Builds picks like [`BatchPicks::new`], additionally permitting
    /// [`SKIPPED_EXPERT`] sentinel slots (dropped by expert pruning), which are
    /// excluded from `counts` and `distinct` and skipped by `expertrows_plan`.
    pub fn from_pruned(
        rows: u32,
        top_k: u32,
        n_experts: usize,
        ids: Vec<u32>,
        weights: Vec<f32>,
    ) -> Result<Self, String> {
        let cap = (rows as usize).saturating_mul(top_k as usize);
        if ids.len() != cap || weights.len() != cap {
            return Err(format!(
                "{} ids and {} weights for {rows} rows of {top_k} picks ({cap} pairs)",
                ids.len(),
                weights.len()
            ));
        }
        let mut counts = vec![0u32; n_experts];
        for (at, &id) in ids.iter().enumerate() {
            if id == SKIPPED_EXPERT {
                continue;
            }
            let e = id as usize;
            if e >= n_experts {
                return Err(format!("pick {at} names expert {id} of {n_experts}"));
            }
            counts[e] += 1;
        }
        if let Some((at, weight)) = weights.iter().enumerate().find(|(_, w)| !w.is_finite()) {
            return Err(format!("pick {at} has a non-finite weight {weight}"));
        }
        let distinct: Vec<u32> =
            counts.iter().enumerate().filter_map(|(e, &n)| (n > 0).then_some(e as u32)).collect();
        Ok(Self { rows, top_k, ids, weights, counts, distinct })
    }

    /// Reads the picks from the bytes of a rows-form route record: a header
    /// of 16 bytes, `rows * top_k` u32 ids and as many f32 weights.
    ///
    /// # Errors
    ///
    /// The bytes are short or name an expert outside `n_experts`.
    pub fn from_record(
        bytes: &[u8],
        top_k: u32,
        rows: u32,
        n_experts: usize,
    ) -> Result<Self, String> {
        let cap = (rows as usize).saturating_mul(top_k as usize);
        let need = 16usize.saturating_add(8 * cap);
        if bytes.len() < need {
            return Err(format!(
                "a route record of {} bytes for {rows} rows of {top_k} picks needs {need} bytes",
                bytes.len()
            ));
        }
        let ids: Vec<u32> = bytes[16..16 + 4 * cap]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|chunk| u32::from_le_bytes(*chunk))
            .collect();
        let weights: Vec<f32> = bytes[16 + 4 * cap..16 + 8 * cap]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|chunk| f32::from_le_bytes(*chunk))
            .collect();
        Self::new(rows, top_k, n_experts, ids, weights)
    }

    /// The bytes of the rows-form route record for these picks: a header of
    /// 16 bytes (the token, the number of distinct experts, zero missing and
    /// the number of pairs), the ids and the weights.
    pub fn record_bytes(&self, token: u32) -> Vec<u8> {
        let cap = self.ids.len();
        let mut out = vec![0u8; 16 + 8 * cap];
        out[0..4].copy_from_slice(&token.to_le_bytes());
        out[4..8].copy_from_slice(&(self.distinct.len() as u32).to_le_bytes());
        out[8..12].copy_from_slice(&0u32.to_le_bytes());
        out[12..16].copy_from_slice(&(cap as u32).to_le_bytes());
        for (at, &id) in self.ids.iter().enumerate() {
            out[16 + 4 * at..16 + 4 * at + 4].copy_from_slice(&id.to_le_bytes());
        }
        let base = 16 + 4 * cap;
        for (at, &weight) in self.weights.iter().enumerate() {
            out[base + 4 * at..base + 4 * at + 4].copy_from_slice(&weight.to_le_bytes());
        }
        out
    }

    pub fn rows(&self) -> u32 {
        self.rows
    }

    pub fn top_k(&self) -> u32 {
        self.top_k
    }

    pub fn ids(&self) -> &[u32] {
        &self.ids
    }

    pub fn weights(&self) -> &[f32] {
        &self.weights
    }

    /// For every expert, how many rows picked it.
    pub fn counts(&self) -> &[u32] {
        &self.counts
    }

    /// The distinct experts, ascending.
    pub fn distinct(&self) -> &[u32] {
        &self.distinct
    }

    /// How many rows picked `expert`.
    pub fn count_of(&self, expert: u32) -> u32 {
        self.counts.get(expert as usize).copied().unwrap_or(0)
    }

    /// The expert counts keyed by expert, for callers that join several
    /// layers' picks.
    pub fn by_expert(&self) -> BTreeMap<u32, u32> {
        self.distinct.iter().map(|&e| (e, self.counts[e as usize])).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn picks_roundtrip_through_the_rows_record() {
        let picks =
            BatchPicks::new(2, 3, 5, vec![4, 1, 3, 1, 0, 1], vec![0.5, 0.3, 0.2, 0.6, 0.3, 0.1])
                .unwrap();
        assert_eq!(picks.distinct(), &[0, 1, 3, 4]);
        assert_eq!(picks.counts(), &[1, 3, 0, 1, 1]);
        assert_eq!(picks.count_of(1), 3);
        let bytes = picks.record_bytes(17);
        assert_eq!(bytes.len(), 16 + 8 * 6);
        let back = BatchPicks::from_record(&bytes, 3, 2, 5).unwrap();
        assert_eq!(back.ids(), picks.ids());
        assert_eq!(back.weights(), picks.weights());
        assert_eq!(back.distinct(), picks.distinct());
        assert!(BatchPicks::from_record(&bytes, 3, 3, 5).is_err());
        assert!(BatchPicks::new(1, 1, 5, vec![5], vec![1.0]).is_err());
        assert!(BatchPicks::new(1, 1, 5, vec![1], vec![f32::NAN]).is_err());
    }
}
