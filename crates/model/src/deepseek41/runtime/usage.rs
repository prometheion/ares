//! The usage profile of the experts of a `deepseek41` model: the heat of
//! every layer and expert accumulated from the routers' picks, updated while
//! the model serves and written beside the other profiles of the model file.
//!
//! Unlike the mixture's `usage.rs`, which reads the store's heat, the
//! `deepseek41` runtime keeps its own [`ExpertProfile`] updated from every
//! row's router picks and weights. This is the profile the server seeds the
//! tiers and the placement from at the next start; a file that is there for
//! another model file or shape is refused by the placement before it is used.
//!
//! The profile is written atomically by [`ExpertProfile::write`]: when the
//! model is dropped (an unload or a clean stop) and, while rows run, at most
//! once every [`SAVE_EVERY`]. The accumulated heat decays by [`HEAT_DECAY`]
//! every [`DECAY_EVERY`] rows so the recent use of the experts weighs more,
//! as the store's own heat does. The profile is small (`layers * experts * 4`
//! bytes, 60 KiB for the real model) and is not page-locked: it does not
//! change what `--ram` holds.

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{Duration, Instant};

use ares_runtime::expert_store::{ExpertProfile, ProfileKey};

/// How often the profile is written while steps run.
pub const SAVE_EVERY: Duration = Duration::from_secs(60);

/// Rows after which the heat decays by [`HEAT_DECAY`].
pub const DECAY_EVERY: u64 = 32;

/// The factor the heat keeps every [`DECAY_EVERY`] rows.
pub const HEAT_DECAY: f32 = 0.9;

/// Writes log lines for the model's owner (the server logs them).
pub type Log = Arc<dyn Fn(&str) + Send + Sync>;

/// What the model records of the router picks: the profile in memory and
/// where it is written.
#[derive(Clone)]
pub struct Usage {
    inner: Arc<Inner>,
}

impl std::fmt::Debug for Usage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Usage")
            .field("dir", &self.inner.dir)
            .field("key", &self.inner.key)
            .finish_non_exhaustive()
    }
}

struct Inner {
    dir: Option<PathBuf>,
    key: ProfileKey,
    log: Log,
    state: Mutex<State>,
}

struct State {
    profile: ExpertProfile,
    rows: u64,
    dirty: bool,
    /// Warm-up and price-measuring steps run made-up text (token 0 at every
    /// position) and must not teach the profile.
    measuring: bool,
    saved_at: Instant,
    /// The path written last, and the error last logged, so a failing write
    /// is said once.
    saved: u64,
    error: Option<String>,
}

impl Usage {
    /// A profile for `key` seeded with `seed` when it is for the same key,
    /// kept in `dir` when one is named. Nothing is read or written here: the
    /// caller already read the seed from `dir` if it had one.
    pub fn open(
        dir: Option<PathBuf>,
        key: ProfileKey,
        seed: Option<&ExpertProfile>,
        log: Log,
    ) -> Self {
        let profile = seed
            .filter(|profile| profile.key() == &key)
            .cloned()
            .unwrap_or_else(|| ExpertProfile::new(key));
        Self {
            inner: Arc::new(Inner {
                dir,
                key,
                log,
                state: Mutex::new(State {
                    profile,
                    rows: 0,
                    dirty: false,
                    measuring: false,
                    saved_at: Instant::now(),
                    saved: 0,
                    error: None,
                }),
            }),
        }
    }

    fn lock(&self) -> MutexGuard<'_, State> {
        self.inner.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// The key of the profile.
    pub fn key(&self) -> ProfileKey {
        self.inner.key
    }

    /// Where the profile is written, if anywhere.
    pub fn dir(&self) -> Option<&Path> {
        self.inner.dir.as_deref()
    }

    /// Whether the model is running warm-up or price-measuring steps whose
    /// synthetic routes must not teach the profile.
    pub fn set_measuring(&self, on: bool) {
        self.lock().measuring = on;
    }

    /// Whether the model is running warm-up or price-measuring steps.
    pub fn is_measuring(&self) -> bool {
        self.lock().measuring
    }

    /// Adds the router picks `ids` with their `weights` of `layer` to the
    /// profile. A pick outside the layer or a weight that is not a finite
    /// positive number is ignored: the router already checked them, and the
    /// profile must stay a finite heat.
    pub fn record_routes(&self, layer: usize, ids: &[u32], weights: &[f32]) {
        if layer >= self.inner.key.layers as usize || ids.len() != weights.len() {
            return;
        }
        let mut state = self.lock();
        if state.measuring {
            return;
        }
        let experts = self.inner.key.experts as usize;
        let row = state.profile.layer_mut(layer);
        let mut changed = false;
        for (&id, &weight) in ids.iter().zip(weights) {
            if (id as usize) < experts && weight.is_finite() && weight > 0.0 {
                row[id as usize] += weight;
                changed = true;
            }
        }
        if changed {
            state.dirty = true;
        }
    }

    /// One row has been routed: ages the heat every [`DECAY_EVERY`] rows.
    pub fn end_row(&self) {
        self.end_rows(1);
    }

    /// `rows` rows have been routed: ages the heat for every [`DECAY_EVERY`]
    /// rows the count passes.
    pub fn end_rows(&self, rows: u64) {
        if rows == 0 {
            return;
        }
        let mut state = self.lock();
        if state.measuring {
            return;
        }
        let before = state.rows / DECAY_EVERY;
        state.rows = state.rows.saturating_add(rows);
        let after = state.rows / DECAY_EVERY;
        for _ in before..after {
            for layer in 0..self.inner.key.layers as usize {
                for heat in state.profile.layer_mut(layer) {
                    *heat *= HEAT_DECAY;
                }
            }
        }
    }

    /// Returns up to `limit` expert ids of `layer` for which `keep` returns
    /// true, ordered by descending heat and ascending id on ties.
    pub fn hottest_experts(
        &self,
        layer: usize,
        limit: usize,
        mut keep: impl FnMut(u32) -> bool,
    ) -> Vec<u32> {
        let layers = self.inner.key.layers as usize;
        if limit == 0 || layer >= layers {
            return Vec::new();
        }
        let heats = self.lock().profile.layer(layer).to_vec();
        let mut ranked: Vec<(u32, f32)> = heats
            .into_iter()
            .enumerate()
            .filter_map(|(expert, heat)| {
                let id = expert as u32;
                keep(id).then_some((id, heat))
            })
            .collect();
        ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        ranked.truncate(limit);
        ranked.into_iter().map(|(id, _)| id).collect()
    }

    /// A clone of the profile as it is now.
    pub fn profile(&self) -> ExpertProfile {
        self.lock().profile.clone()
    }

    /// How many rows were routed into the profile.
    pub fn rows(&self) -> u64 {
        self.lock().rows
    }

    /// How many times the profile was written.
    pub fn saved(&self) -> u64 {
        self.lock().saved
    }

    /// Writes the profile now if it has changes since the last write.
    /// Returns `None` when there is nothing to write, no directory, or a
    /// concurrent write already saved it; otherwise the write's result.
    pub fn save_now(&self) -> Option<Result<PathBuf, String>> {
        let dir = self.inner.dir.as_deref()?;
        let mut state = self.lock();
        if !state.dirty {
            return None;
        }
        let profile = state.profile.clone();
        let written = profile.write(dir).map_err(|e| e.to_string());
        match &written {
            Ok(_) => {
                state.dirty = false;
                state.saved_at = Instant::now();
                state.saved += 1;
                state.error = None;
            }
            Err(error) if state.error.as_ref() != Some(error) => {
                (self.inner.log)(&format!(
                    "expert profile {}: cannot be written: {error}",
                    self.inner.key.path(dir).display()
                ));
                state.error = Some(error.clone());
            }
            Err(_) => {}
        }
        Some(written)
    }

    /// Writes the profile when it has changes and [`SAVE_EVERY`] passed since
    /// the last write.
    pub fn save_if_due(&self) -> Option<Result<PathBuf, String>> {
        self.inner.dir.as_ref()?;
        {
            let state = self.lock();
            if !state.dirty || state.saved_at.elapsed() < SAVE_EVERY {
                return None;
            }
        }
        self.save_now()
    }
}

impl Default for Usage {
    fn default() -> Self {
        let key = ProfileKey::new(b"deepseek41 default profile", 0, 0);
        Self::open(None, key, None, Arc::new(|_| {}))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn key() -> ProfileKey {
        ProfileKey::new(b"deepseek41 usage test", 2, 4)
    }

    fn seed(key: ProfileKey) -> ExpertProfile {
        let mut profile = ExpertProfile::new(key);
        profile.layer_mut(0)[0] = 10.0;
        profile
    }

    #[test]
    fn routes_update_a_hot_profile_and_a_save_round_trips_it() {
        let dir = std::env::temp_dir().join(format!("ares-ds4-usage-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let key = key();
        let seed = seed(key);
        let usage = Usage::open(Some(dir.clone()), key, Some(&seed), Arc::new(|_| {}));
        assert_eq!(usage.profile(), seed);
        usage.record_routes(0, &[0, 2], &[0.5, 1.25]);
        usage.record_routes(1, &[3], &[0.75]);
        // An invalid pick or weight is ignored and keeps the heat finite.
        usage.record_routes(0, &[9], &[1.0]);
        usage.record_routes(0, &[1], &[f32::NAN]);
        usage.end_row();
        let profile = usage.profile();
        assert_eq!(profile.layer(0), &[10.5, 0.0, 1.25, 0.0]);
        assert_eq!(profile.layer(1), &[0.0, 0.0, 0.0, 0.75]);
        assert_eq!(profile.known(), 3);
        assert_eq!(usage.rows(), 1);
        let path = usage.save_now().unwrap().unwrap();
        assert_eq!(path, key.path(&dir));
        assert_eq!(ExpertProfile::read(&dir, &key).unwrap(), Some(profile));
        assert_eq!(usage.saved(), 1);
        // Nothing changed since: no second write.
        assert!(usage.save_now().is_none());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn heat_decays_every_decay_rows_and_a_save_is_due_only_after_the_interval() {
        let dir = std::env::temp_dir().join(format!("ares-ds4-usage-decay-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let usage = Usage::open(Some(dir.clone()), key(), None, Arc::new(|_| {}));
        usage.record_routes(0, &[1], &[1.0]);
        for _ in 0..DECAY_EVERY - 1 {
            usage.end_row();
        }
        assert_eq!(usage.profile().layer(0)[1], 1.0);
        usage.end_row();
        assert!((usage.profile().layer(0)[1] - HEAT_DECAY).abs() < 1e-6);
        // A save within SAVE_EVERY is not due; the explicit one is written.
        assert!(usage.save_if_due().is_none());
        assert!(usage.save_now().unwrap().is_ok());
        usage.record_routes(0, &[2], &[1.0]);
        assert!(usage.save_if_due().is_none());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn without_a_directory_the_profile_is_still_updated_and_nothing_is_written() {
        let usage = Usage::open(None, key(), Some(&seed(key())), Arc::new(|_| {}));
        usage.record_routes(0, &[1], &[2.0]);
        assert_eq!(usage.profile().layer(0)[1], 2.0);
        assert!(usage.save_now().is_none());
        assert_eq!(usage.saved(), 0);
    }

    #[test]
    fn measuring_rows_do_not_teach_the_profile() {
        let usage = Usage::open(None, key(), None, Arc::new(|_| {}));
        usage.record_routes(0, &[1], &[2.0]);
        usage.end_row();
        let before = usage.profile().layer(0)[1];
        usage.set_measuring(true);
        usage.record_routes(0, &[1], &[100.0]);
        usage.end_row();
        assert_eq!(usage.profile().layer(0)[1], before);
        usage.set_measuring(false);
        usage.record_routes(0, &[1], &[1.0]);
        usage.end_row();
        assert!(usage.profile().layer(0)[1] > before);
    }

    #[test]
    fn hottest_experts_orders_by_heat_breaks_ties_by_id_and_filters() {
        let usage = Usage::open(None, key(), None, Arc::new(|_| {}));
        usage.record_routes(0, &[0, 1, 2, 3], &[1.0, 2.5, 2.5, 4.0]);
        assert_eq!(usage.hottest_experts(0, 0, |_| true), Vec::<u32>::new());
        assert_eq!(usage.hottest_experts(2, 4, |_| true), Vec::<u32>::new());
        assert_eq!(usage.hottest_experts(0, 3, |_| true), vec![3, 1, 2]);
        assert_eq!(usage.hottest_experts(0, 4, |id| id != 3), vec![1, 2, 0]);
        assert_eq!(usage.hottest_experts(0, 2, |id| id % 2 == 0), vec![2, 0]);
    }
}
