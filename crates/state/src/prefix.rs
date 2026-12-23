//! Finding cached state for the start of a prompt.
//!
//! Every full page of a sequence can be named by a hash of everything that
//! determines its content: the context it was computed in and the names of
//! all cells up to its end. A cell's name is 64 bits: a text cell's is its
//! token, an image cell's has the top bit set and the rest from what the
//! image is and which of its rows the cell holds (the runtime makes them).
//! The "tokens" of this module are these names. The hashes form a chain (each page's hash extends the previous
//! one), so the longest cached prefix of a new prompt is found by walking its
//! pages from the start until the index has no entry.
//!
//! The index holds one reference to each page it knows, so cached pages
//! outlive the sequence that computed them and any number of sequences can
//! start from them.
//!
//! **A page enters the index when it fills**, not when its sequence ends
//! ([`PrefixIndex::publish`], called from the commit): two requests that
//! start with the same prompt at the same time share from the first full
//! page, as in vLLM and SGLang. A sequence that finds its page cached already
//! keeps its own copy, which reads the bits it computed (#140).
//!
//! **A prompt waits for a page that is being computed.** A sequence
//! announces the pages its prompt will fill ([`PrefixIndex::announce`]). A
//! second prompt whose first missing page is announced is told so
//! ([`PrefixMatch::computing`]) and is held back until the page is published
//! or the announcement is withdrawn, instead of computing the same rows next
//! to the first (LMDeploy's producer mark).
//!
//! **Tails** let a prompt resume at the real end of the cached text instead
//! of at the last page boundary (TokenSpeed's tail table). A tail is the
//! partly used last page of a sequence, published under the hash of the page
//! before it together with its tokens; up to [`MAX_TAILS`] are kept per page,
//! least recently used first. A prompt that continues a tail takes the tail's
//! page and copies it before its first write, which the page table does
//! anyway for a shared partly used page. See [`PrefixIndex::insert_tail`] for
//! what the cells of a tail must be.
//!
//! **Eviction.** Pages nobody else holds are given up from the ends of the
//! chains, so a chain shrinks from its tail and stays usable. Among the ends,
//! a lower [`Priority`] goes before a higher one whatever their age
//! (TensorRT-LLM), and within a class the least recently used goes first.
//!
//! State that is not addressable by position (recurrent layers) cannot be
//! resumed from pages alone. For models that have it, a checkpoint can be
//! attached to an entry or to a tail; where checkpoints go and which are
//! dropped is the [`CheckpointPolicy`](crate::CheckpointPolicy).

use std::collections::{BTreeSet, HashMap};
use std::ops::Range;

use crate::pool::{PageId, PagePool};
use crate::sequence::Sequence;

/// The name of a page's content: a 128-bit hash of the context and of every
/// token up to the end of the page.
///
/// The hash is not cryptographic. Two different prefixes that collide would
/// share state, so the width is chosen to make an accidental collision
/// implausible; a server that takes prompts from parties that must not see
/// each other's state needs a keyed hash here.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ChainHash(u128);

/// 64x64 -> 128-bit multiply, folded.
fn fold(a: u64, b: u64) -> u64 {
    let product = u128::from(a) * u128::from(b);
    (product as u64) ^ ((product >> 64) as u64)
}

const K: [u64; 6] = [
    0x9e37_79b9_7f4a_7c15,
    0xbf58_476d_1ce4_e5b9,
    0x94d0_49bb_1331_11eb,
    0x2545_f491_4f6c_dd1d,
    0xd6e8_feb8_6659_fd93,
    0xa076_1d64_78bd_642f,
];

impl ChainHash {
    /// The start of a chain. `context` must cover everything besides the
    /// tokens that changes the state: the model, its quantization, the state
    /// formats, and anything injected into the prompt that is not a token.
    pub fn root(context: &[u8]) -> Self {
        let (mut a, mut b) = (K[0], K[1]);
        for chunk in context.chunks(8) {
            let mut word = [0u8; 8];
            word[..chunk.len()].copy_from_slice(chunk);
            let word = u64::from_le_bytes(word);
            a = fold(a ^ word, K[2]);
            b = fold(b ^ word.rotate_left(29), K[3]);
        }
        let len = context.len() as u64;
        Self(u128::from(fold(a ^ len, K[4])) | u128::from(fold(b ^ len, K[5])) << 64)
    }

    /// The hash as 16 bytes, the form in which it names a page on disk.
    pub fn to_bytes(self) -> [u8; 16] {
        self.0.to_le_bytes()
    }

    /// The hash from its 16 bytes.
    pub fn from_bytes(bytes: [u8; 16]) -> Self {
        Self(u128::from_le_bytes(bytes))
    }

    /// The hash of the page that follows `self` and holds `tokens`.
    pub fn extend(self, tokens: &[u64]) -> Self {
        let (mut a, mut b) = (self.0 as u64 ^ K[0], (self.0 >> 64) as u64 ^ K[1]);
        for &token in tokens {
            a = fold(a ^ token ^ K[4], K[2]);
            b = fold(b ^ token.rotate_left(32) ^ K[5], K[3]);
        }
        let len = tokens.len() as u64;
        Self(u128::from(fold(a ^ len, K[4])) | u128::from(fold(b ^ len, K[5])) << 64)
    }

    /// The hashes of the pages that follow `self` and hold the first one, two,
    /// up to all of `tokens`: [`ChainHash::extend`] of every start of them, in
    /// one pass. What a lookup tries to find a tail that a text goes on from.
    pub fn extensions(self, tokens: &[u64]) -> impl Iterator<Item = Self> + '_ {
        let (mut a, mut b) = (self.0 as u64 ^ K[0], (self.0 >> 64) as u64 ^ K[1]);
        tokens.iter().enumerate().map(move |(i, &token)| {
            a = fold(a ^ token ^ K[4], K[2]);
            b = fold(b ^ token.rotate_left(32) ^ K[5], K[3]);
            let len = i as u64 + 1;
            Self(u128::from(fold(a ^ len, K[4])) | u128::from(fold(b ^ len, K[5])) << 64)
        })
    }
}

/// An opaque handle to a checkpoint of non-addressable state, owned by
/// whoever stores checkpoints.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct CheckpointId(pub u64);

/// Who computes a page: an opaque number of the caller's, one per sequence.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Owner(pub u64);

/// How much a cached page is worth keeping. When the pool runs short, every
/// chain end of a lower class is given up before any of a higher class; the
/// age of a page decides only within its class.
///
/// The class is also what a residency layer can read off an evicted page
/// ([`Evicted::class`]) to decide whether it is worth moving to a slower tier
/// or is dropped.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Priority(pub u8);

impl Priority {
    /// The class of pages nobody asked to keep or to drop.
    pub const NORMAL: Priority = Priority(128);
}

impl Default for Priority {
    fn default() -> Self {
        Self::NORMAL
    }
}

/// The most tails kept under one page (TokenSpeed keeps 8 as well). A tail
/// holds a page of the pool for less than a page of cells, so the number is
/// small; the least recently used one makes room.
pub const MAX_TAILS: usize = 8;

/// What the index knows about the page named by a hash.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PageState {
    /// It is cached.
    Cached,
    /// A sequence announced that it is computing it.
    Computing(Owner),
    /// Neither.
    Unknown,
}

pub(crate) struct Entry {
    pub(crate) page: PageId,
    pub(crate) parent: ChainHash,
    /// Cached pages and tails that follow this page.
    children: u32,
    /// The number of pages from the start of the chain to the end of this
    /// one. A page inserted under a hash the index does not know counts as
    /// the first.
    pub(crate) depth: u32,
    pub(crate) last_used: u64,
    class: Priority,
    pub(crate) checkpoint: Option<CheckpointId>,
    /// Who published the checkpoint, when that is known.
    pub(crate) checkpoint_by: Option<Owner>,
    /// The checkpoint is at a root: the end of a system prompt or a tool list.
    pub(crate) checkpoint_root: bool,
    /// Scratch for walks: the epoch of the walk that last marked the entry.
    mark: u64,
}

pub(crate) struct Tail {
    pub(crate) hash: ChainHash,
    pub(crate) tokens: Vec<u64>,
    page: PageId,
    pub(crate) last_used: u64,
    class: Priority,
    pub(crate) checkpoint: Option<CheckpointId>,
    pub(crate) checkpoint_by: Option<Owner>,
    /// Cached pages under the same page whose tokens begin with this tail's:
    /// the text went on past the tail.
    pub(crate) extended_by: Vec<ChainHash>,
}

/// The part of a tail a prompt can take.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TailMatch {
    /// The tail's page. The prompt takes it as its last page.
    pub page: PageId,
    /// How many of its cells the prompt shares, from the start of the page.
    pub cells: u32,
    /// The tail's own name, for [`PrefixIndex::set_checkpoint`].
    pub hash: ChainHash,
    /// The checkpoint at the end of the tail, when the prompt shares all of
    /// the tail's cells: the state is the one after `cells` cells then.
    pub checkpoint: Option<CheckpointId>,
}

/// The cached start of a prompt: one entry per matched page, in order, and
/// what follows the last matched page.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct PrefixMatch {
    /// The cached pages, the first page of the prompt first.
    pub pages: Vec<PageId>,
    /// The name of each of them.
    pub hashes: Vec<ChainHash>,
    /// The checkpoint at the end of each of them, where there is one.
    pub checkpoints: Vec<Option<CheckpointId>>,
    /// A tail under the last matched page that the prompt continues.
    pub tail: Option<TailMatch>,
    /// The deepest checkpoint at the end of a tail that one of the matched
    /// pages goes on from (a prompt's end in the middle of a page, which the
    /// page of the text that went on holds too), and its position in cells:
    /// a state inside the match, between the checkpoints of its pages.
    pub inside: Option<(u64, CheckpointId)>,
    /// The prompt's first page that is not cached is being computed by
    /// another sequence: its hash and who computes it. The prompt should
    /// wait for it ([`PrefixIndex::state`]) and look again.
    pub computing: Option<(ChainHash, Owner)>,
}

impl PrefixMatch {
    /// The number of matched pages that can be resumed from when the model
    /// needs a checkpoint to resume, and that checkpoint.
    pub fn last_checkpoint(&self) -> Option<(usize, CheckpointId)> {
        self.checkpoints.iter().enumerate().rev().find_map(|(i, c)| Some((i + 1, (*c)?)))
    }

    /// The number of cells the match covers: the pages and the tail.
    pub fn cells(&self, cells_per_page: u32) -> u64 {
        self.pages.len() as u64 * u64::from(cells_per_page)
            + self.tail.map_or(0, |tail| u64::from(tail.cells))
    }

    /// The page table of a sequence that starts from this match, for
    /// [`Sequence::from_shared`] with [`PrefixMatch::cells`] cells.
    pub fn table(&self) -> Vec<PageId> {
        self.pages.iter().copied().chain(self.tail.map(|tail| tail.page)).collect()
    }
}

/// What the index gave up, with its name, so that a slower level can keep it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Evicted {
    /// The page, which is free again unless a sequence still holds it.
    pub page: PageId,
    /// The checkpoint that was attached to the entry and is now unreferenced.
    pub checkpoint: Option<CheckpointId>,
    /// That checkpoint was at a root ([`PrefixIndex::mark_root`]).
    pub root: bool,
    /// The class the page had.
    pub class: Priority,
    /// The name of what went: a page's hash, or a tail's.
    pub hash: ChainHash,
    /// What it follows: the hash of the page before it (or the root). For a
    /// tail, the page it hangs under.
    pub parent: ChainHash,
    /// A page's number in its chain (1 for a first page). For a tail, the
    /// number of the page it hangs under (0 under the root).
    pub depth: u32,
    /// A tail's tokens; `None` for a full page.
    pub tail: Option<Vec<u64>>,
    /// The pages of the index that begin with a tail's tokens: the texts that
    /// went on past it. Empty for a page.
    pub extended_by: Vec<ChainHash>,
}

/// A cached page as [`PrefixIndex::cached_pages`] lists it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CachedPage {
    pub hash: ChainHash,
    pub page: PageId,
    /// The hash of the page before it, or the root.
    pub parent: ChainHash,
    /// Its number in its chain (1 for a first page).
    pub depth: u32,
    pub checkpoint: Option<CheckpointId>,
}

/// A tail of the index with the state at its end ([`PrefixIndex::cached_tails`]).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CachedTail {
    pub hash: ChainHash,
    pub page: PageId,
    /// The page it goes on from, or the root.
    pub prior: ChainHash,
    /// The number of that page in its chain (0 for the root).
    pub depth: u32,
    pub tokens: Vec<u64>,
    pub checkpoint: CheckpointId,
}

/// The names of a sequence's full pages, kept next to the sequence so that
/// pages can be published as they fill without hashing the text again.
#[derive(Clone, Debug)]
pub struct Chain {
    root: ChainHash,
    cells_per_page: u32,
    hashes: Vec<ChainHash>,
    /// How many of the named pages are in the index as this sequence's page.
    published: usize,
}

impl Chain {
    /// The chain of a sequence that starts from nothing in the context
    /// `root`.
    pub fn new(root: ChainHash, cells_per_page: u32) -> Self {
        assert!(cells_per_page > 0, "a page holds at least one cell");
        Self { root, cells_per_page, hashes: Vec::new(), published: 0 }
    }

    /// The chain of a sequence that starts from the pages of `found`.
    pub fn resumed(root: ChainHash, cells_per_page: u32, found: &PrefixMatch) -> Self {
        let mut chain = Self::new(root, cells_per_page);
        chain.hashes.extend_from_slice(&found.hashes);
        chain.published = found.hashes.len();
        chain
    }

    /// Names every full page of `tokens` that has no name yet. `tokens` is
    /// the sequence's text from its start and must begin with the text named
    /// so far. Naming the whole prompt ahead is what [`PrefixIndex::announce`]
    /// needs.
    pub fn name(&mut self, tokens: &[u64]) {
        let per_page = self.cells_per_page as usize;
        let mut hash = self.hashes.last().copied().unwrap_or(self.root);
        for page in tokens.chunks_exact(per_page).skip(self.hashes.len()) {
            hash = hash.extend(page);
            self.hashes.push(hash);
        }
    }

    /// The chain's root: the hash that page 0 extends, after the LoRA context
    /// when the chain is of a LoRA configuration.
    pub fn root(&self) -> ChainHash {
        self.root
    }

    /// The names of the full pages, in order.
    pub fn hashes(&self) -> &[ChainHash] {
        &self.hashes
    }

    /// The names of the pages that are named and not published: what the
    /// sequence will compute.
    pub fn unpublished(&self) -> &[ChainHash] {
        &self.hashes[self.published..]
    }

    /// The hash that page `page` extends: the previous page's, or the root.
    pub fn before(&self, page: usize) -> ChainHash {
        if page == 0 { self.root } else { self.hashes[page - 1] }
    }

    /// Forgets the names past the first `pages` pages, after the sequence was
    /// cut back or its text changed from there.
    pub fn truncate(&mut self, pages: usize) {
        self.hashes.truncate(pages);
        self.published = self.published.min(pages);
    }
}

/// The index of cached pages by content.
#[derive(Default)]
pub struct PrefixIndex {
    pub(crate) entries: HashMap<ChainHash, Entry>,
    /// The tails under each page (or root), in no order.
    pub(crate) tails: HashMap<ChainHash, Vec<Tail>>,
    /// For every tail, the hash it hangs under.
    pub(crate) tail_prior: HashMap<ChainHash, ChainHash>,
    /// Entries without children and all tails, by class and then oldest use
    /// first. Only these can be given up: an entry in the middle of a chain
    /// is what makes its successors reachable.
    leaves: BTreeSet<(Priority, u64, ChainHash)>,
    /// Pages that are being computed.
    computing: HashMap<ChainHash, Owner>,
    /// For a hash the index holds no page of, the entries and tails it holds under it: the
    /// first pages of texts under their roots, and pages that entered before the page they
    /// follow, which counts them as its children when it enters (#260).
    unattached: HashMap<ChainHash, u32>,
    /// How many entries and tails carry a checkpoint.
    pub(crate) checkpoints: usize,
    pub(crate) clock: u64,
    epoch: u64,
    /// The most tails the index keeps in all.
    tail_limit: usize,
}

impl std::fmt::Debug for PrefixIndex {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PrefixIndex")
            .field("entries", &self.entries.len())
            .field("tails", &self.tail_prior.len())
            .field("leaves", &self.leaves.len())
            .field("computing", &self.computing.len())
            .finish()
    }
}

/// Of `tails` (each named by a `T` and given by its tokens), the one that
/// shares the most leading tokens with `rest`, with how many it shares and
/// whether that is all of it; among equals the one that ends there, whose
/// checkpoint can be used. `None` when none shares a token. The index and the
/// level in RAM choose their tails by this.
pub fn best_tail<'a, T>(
    tails: impl Iterator<Item = (T, &'a [u64])>,
    rest: &[u64],
) -> Option<(T, usize, bool)> {
    tails
        .map(|(tail, tokens)| {
            let shared = tokens.iter().zip(rest).take_while(|(a, b)| a == b).count();
            (tail, shared, shared == tokens.len())
        })
        .filter(|(_, shared, _)| *shared > 0)
        .max_by_key(|(_, shared, whole)| (*shared, *whole))
}

impl PrefixIndex {
    /// An index that knows nothing.
    pub fn new() -> Self {
        Self { tail_limit: usize::MAX, ..Self::default() }
    }

    /// Limits the tails the index keeps in all (apart from the [`MAX_TAILS`]
    /// under one page) to `limit`: the least recently used goes when a new one
    /// would be the `limit + 1`-th. A device that keeps something per partly
    /// used page, such as exact K/V entries, sizes it for this.
    pub fn with_tail_limit(mut self, limit: usize) -> Self {
        self.tail_limit = limit;
        self
    }

    /// The number of pages the index holds: cached pages and tails.
    pub fn len(&self) -> usize {
        self.entries.len() + self.tail_prior.len()
    }

    /// Every cached page (the tails not), the least recently used first.
    pub fn cached_pages(&self) -> Vec<CachedPage> {
        let mut pages: Vec<(u64, CachedPage)> = self
            .entries
            .iter()
            .map(|(hash, entry)| {
                let page = CachedPage {
                    hash: *hash,
                    page: entry.page,
                    parent: entry.parent,
                    depth: entry.depth,
                    checkpoint: entry.checkpoint,
                };
                (entry.last_used, page)
            })
            .collect();
        pages.sort_unstable_by_key(|(used, page)| (*used, page.hash));
        pages.into_iter().map(|(_, page)| page).collect()
    }

    /// Every cached page (the tails not), in no order: [`PrefixIndex::cached_pages`] without
    /// the sort, for a caller that only counts or filters.
    pub fn each_page(&self) -> impl Iterator<Item = CachedPage> + '_ {
        self.entries.iter().map(|(hash, entry)| CachedPage {
            hash: *hash,
            page: entry.page,
            parent: entry.parent,
            depth: entry.depth,
            checkpoint: entry.checkpoint,
        })
    }

    /// Every tail the index holds, by its name and its page, in no order.
    pub fn each_tail(&self) -> impl Iterator<Item = (ChainHash, PageId)> + '_ {
        self.tails.values().flatten().map(|tail| (tail.hash, tail.page))
    }

    /// Every page and tail the index holds with what it follows (the page
    /// before it, or the root), in no order.
    pub fn each_name(&self) -> impl Iterator<Item = (ChainHash, ChainHash)> + '_ {
        let pages = self.entries.iter().map(|(hash, entry)| (*hash, entry.parent));
        pages.chain(self.tail_prior.iter().map(|(hash, prior)| (*hash, *prior)))
    }

    /// The text of the tail `hash`: the page it hangs under (or the root), its
    /// tokens, and the pages of the index that begin with them. `None` for a
    /// page and for a tail the index does not hold.
    pub fn tail_text(&self, hash: ChainHash) -> Option<(ChainHash, &[u64], &[ChainHash])> {
        let prior = *self.tail_prior.get(&hash)?;
        let tail = self.tails.get(&prior)?.iter().find(|tail| tail.hash == hash)?;
        Some((prior, &tail.tokens, &tail.extended_by))
    }

    /// Every tail the index holds that carries the state at its end, the
    /// least recently used first: what an engine that ends writes to the
    /// drive besides its pages.
    pub fn cached_tails(&self) -> Vec<CachedTail> {
        let mut tails: Vec<(u64, CachedTail)> = self
            .tails
            .iter()
            .flat_map(|(prior, tails)| tails.iter().map(move |tail| (*prior, tail)))
            .filter_map(|(prior, tail)| {
                let checkpoint = tail.checkpoint?;
                let depth = self.entries.get(&prior).map_or(0, |entry| entry.depth);
                let cached = CachedTail {
                    hash: tail.hash,
                    page: tail.page,
                    prior,
                    depth,
                    tokens: tail.tokens.clone(),
                    checkpoint,
                };
                Some((tail.last_used, cached))
            })
            .collect();
        tails.sort_unstable_by_key(|(used, tail)| (*used, tail.hash));
        tails.into_iter().map(|(_, tail)| tail).collect()
    }

    /// What the index is now, for a caller that keeps what it worked out from its pages: it
    /// changes whenever a page or tail is added, used or given up.
    pub fn version(&self) -> (u64, usize) {
        (self.clock, self.len())
    }

    /// The pages of the conversation used last: the chain that ends at the most recently used
    /// page or tail among those whose chain holds a page that `wanted` takes (a model that
    /// keeps some of its pages in slower memory asks for those: a conversation that lies
    /// wholly on the devices has none to keep). Its pages from its start to its end, wanted or
    /// not (but not the first ones where a chain walked before them held none wanted, which
    /// are the same pages); empty where no chain has a wanted page.
    pub fn newest_chain(&self, wanted: impl Fn(PageId) -> bool) -> Vec<PageId> {
        // Every end of a chain by use, newest first: the page or tail, and where it hangs.
        let ends: Vec<(u64, ChainHash, Option<PageId>)> = self
            .entries
            .iter()
            .map(|(hash, entry)| (entry.last_used, *hash, None))
            .chain(self.tails.iter().flat_map(|(prior, tails)| {
                tails.iter().map(move |tail| (tail.last_used, *prior, Some(tail.page)))
            }))
            .collect();
        // As a heap: the newest is nearly always the one (no sort of every page of the index).
        let mut ends = std::collections::BinaryHeap::from(ends);
        // Chains already walked without a wanted page: their pages lead nowhere new.
        let mut without: std::collections::HashSet<ChainHash> = std::collections::HashSet::new();
        while let Some((_, hash, tail)) = ends.pop() {
            if without.contains(&hash) && tail.is_none() {
                continue;
            }
            let mut pages: Vec<PageId> = tail.into_iter().collect();
            let mut walked = Vec::new();
            let mut at = hash;
            while let Some(entry) = self.entries.get(&at) {
                if !walked.is_empty() && without.contains(&at) {
                    break;
                }
                pages.push(entry.page);
                walked.push(at);
                at = entry.parent;
            }
            if pages.iter().any(|page| wanted(*page)) {
                pages.reverse();
                return pages;
            }
            without.extend(walked);
        }
        Vec::new()
    }

    /// Whether the index holds a page or a tail of this name.
    pub fn holds(&self, hash: ChainHash) -> bool {
        self.entries.contains_key(&hash) || self.tail_prior.contains_key(&hash)
    }

    /// Whether the index holds no page at all.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty() && self.tail_prior.is_empty()
    }

    /// The number of tails.
    pub fn tails(&self) -> usize {
        self.tail_prior.len()
    }

    fn touch(&mut self, hash: ChainHash) {
        self.clock += 1;
        let entry = self.entries.get_mut(&hash).expect("touched entries exist");
        if entry.children == 0 {
            self.leaves.remove(&(entry.class, entry.last_used, hash));
            self.leaves.insert((entry.class, self.clock, hash));
        }
        entry.last_used = self.clock;
    }

    fn tail_mut(&mut self, hash: ChainHash) -> Option<&mut Tail> {
        let prior = self.tail_prior.get(&hash)?;
        self.tails.get_mut(prior)?.iter_mut().find(|tail| tail.hash == hash)
    }

    fn touch_tail(&mut self, hash: ChainHash) {
        self.clock += 1;
        let clock = self.clock;
        let tail = self.tail_mut(hash).expect("touched tails exist");
        let old = (tail.class, tail.last_used, hash);
        tail.last_used = clock;
        let new = (tail.class, clock, hash);
        self.leaves.remove(&old);
        self.leaves.insert(new);
    }

    /// The longest cached prefix of `tokens`, starting from `root`: whole
    /// pages, then as much of a tail as the tokens share. The matched entries
    /// count as used now.
    ///
    /// The caller takes what it resumes from with
    /// [`Sequence::from_shared`](crate::Sequence::from_shared)
    /// ([`PrefixMatch::table`], [`PrefixMatch::cells`]).
    ///
    /// A request needs the logits after its last prompt token, so that row is
    /// always computed: look up the prompt without its last token, and the
    /// match can never cover it.
    pub fn lookup(&mut self, root: ChainHash, tokens: &[u64], cells_per_page: u32) -> PrefixMatch {
        let mut chain = Chain::new(root, cells_per_page);
        chain.name(tokens);
        self.lookup_chain(&chain, tokens)
    }

    /// [`PrefixIndex::lookup`] for a prompt whose pages are named already
    /// (`chain` was given the prompt with [`Chain::name`]), so that looking
    /// again costs no hashing. `tokens` is the same text as for `lookup`.
    pub fn lookup_chain(&mut self, chain: &Chain, tokens: &[u64]) -> PrefixMatch {
        let per_page = chain.cells_per_page as usize;
        let mut found = PrefixMatch::default();
        let mut hash = chain.root;
        for next in chain.hashes.iter().take(tokens.len() / per_page) {
            let Some((page, checkpoint)) = self.entries.get(next).map(|e| (e.page, e.checkpoint))
            else {
                found.computing = self.computing.get(next).map(|owner| (*next, *owner));
                break;
            };
            // A tail under the page before that this page goes on from, with
            // the state at its end.
            let start = found.pages.len() * per_page;
            let page_tokens = &tokens[start..start + per_page];
            let inside = self.tails.get(&hash).and_then(|tails| {
                tails
                    .iter()
                    .filter(|t| t.checkpoint.is_some() && page_tokens.starts_with(&t.tokens))
                    .max_by_key(|t| t.tokens.len())
                    .map(|t| (t.hash, (start + t.tokens.len()) as u64, t.checkpoint))
            });
            if let Some((tail, at, Some(id))) = inside {
                found.inside = Some((at, id));
                self.touch_tail(tail);
            }
            found.pages.push(page);
            found.hashes.push(*next);
            found.checkpoints.push(checkpoint);
            self.touch(*next);
            hash = *next;
        }
        found.tail = self.match_tail(hash, &tokens[found.pages.len() * per_page..]);
        found
    }

    /// The tail under `prior` that shares the most leading tokens with
    /// `rest`, if any shares one; but the longest tail that `rest` shares
    /// whole and that carries a checkpoint before any other. The state at its
    /// end needs no row run again, where a tail shared in part gives the
    /// state of a checkpoint before it, from which every row up to the end
    /// of the shared cells runs again (a prompt's end in the middle of a
    /// page, and the longer tail of the request's end beside it).
    fn match_tail(&mut self, prior: ChainHash, rest: &[u64]) -> Option<TailMatch> {
        let tails = self.tails.get(&prior)?;
        let with_state = tails
            .iter()
            .filter(|tail| tail.checkpoint.is_some() && rest.starts_with(&tail.tokens))
            .max_by_key(|tail| tail.tokens.len())
            .map(|tail| (tail, tail.tokens.len(), true));
        let (best, cells, _) = with_state
            .or_else(|| best_tail(tails.iter().map(|tail| (tail, &tail.tokens[..])), rest))?;
        let found = TailMatch {
            page: best.page,
            cells: cells as u32,
            hash: best.hash,
            checkpoint: if cells == best.tokens.len() { best.checkpoint } else { None },
        };
        self.touch_tail(found.hash);
        Some(found)
    }

    /// What the index knows about the page named `hash`.
    pub fn state(&self, hash: ChainHash) -> PageState {
        if self.entries.contains_key(&hash) {
            PageState::Cached
        } else if let Some(owner) = self.computing.get(&hash) {
            PageState::Computing(*owner)
        } else {
            PageState::Unknown
        }
    }

    /// Announces that `owner` is going to compute the pages named `hashes`
    /// (the pages of its prompt that are not cached, from
    /// [`Chain::unpublished`]). Pages that are cached or announced by someone
    /// else are left alone. An announcement ends when the page is published
    /// or with [`PrefixIndex::withdraw`].
    ///
    /// Only a sequence that is running announces, never one that waits, so
    /// two prompts cannot wait for each other.
    pub fn announce(&mut self, owner: Owner, hashes: &[ChainHash]) {
        for hash in hashes {
            if !self.entries.contains_key(hash) {
                self.computing.entry(*hash).or_insert(owner);
            }
        }
    }

    /// The number of pages that are announced and not published yet.
    pub fn announced(&self) -> usize {
        self.computing.len()
    }

    /// Ends every announcement of `owner`: its sequence ended, was cancelled
    /// or was suspended before it computed the pages. Prompts that waited for
    /// them find them [`PageState::Unknown`] and compute them themselves.
    pub fn withdraw(&mut self, owner: Owner) {
        self.computing.retain(|_, who| *who != owner);
    }

    fn attach(&mut self, parent: ChainHash) -> u32 {
        match self.entries.get_mut(&parent) {
            Some(entry) => {
                if entry.children == 0 {
                    self.leaves.remove(&(entry.class, entry.last_used, parent));
                }
                entry.children += 1;
                entry.depth
            }
            None => {
                *self.unattached.entry(parent).or_default() += 1;
                0
            }
        }
    }

    fn detach(&mut self, parent: ChainHash) {
        match self.entries.get_mut(&parent) {
            Some(entry) => {
                entry.children -= 1;
                if entry.children == 0 {
                    self.leaves.insert((entry.class, entry.last_used, parent));
                }
            }
            None => {
                if let Some(count) = self.unattached.get_mut(&parent) {
                    *count -= 1;
                    if *count == 0 {
                        self.unattached.remove(&parent);
                    }
                }
            }
        }
    }

    /// Panics before a page is taken into the index when the caller's `parent` chain already
    /// reaches `hash`: linking the new page to that parent would make a cycle. Chain hashes
    /// cannot collide, so only a caller that names the links itself can do this.
    ///
    /// A cycle needs a page that names `hash` its parent, or `parent` to be `hash` itself.
    /// While `hash` is not in the index such a page is counted in `unattached`, so only then
    /// does it walk the parent links: a walk on every insert would cost the depth of the
    /// chain each time, the square of it for a long prompt.
    fn refuse_cycle(&self, parent: ChainHash, hash: ChainHash) {
        if parent != hash && !self.unattached.contains_key(&hash) {
            return;
        }
        let mut at = parent;
        let mut seen = std::collections::HashSet::new();
        while at != hash {
            if !seen.insert(at) {
                return;
            }
            match self.entries.get(&at) {
                Some(entry) => at = entry.parent,
                None => return,
            }
        }
        panic!("a page cannot follow itself: {hash:?} lies under itself in the parent links");
    }

    /// The entry `hash`, which has just entered, takes the entries and tails that entered
    /// under it before it as its children, and the depths of the entries below it count from
    /// its own (#260). A run from the drive or from RAM enters in order and ends at a page
    /// whose parent has left the index; this keeps the index whole for any caller.
    fn adopt(&mut self, hash: ChainHash) {
        let Some(children) = self.unattached.remove(&hash) else { return };
        let entry = self.entries.get_mut(&hash).expect("the entry has just entered");
        entry.children = children;
        self.leaves.remove(&(entry.class, entry.last_used, hash));
        let depth = entry.depth;
        // Down the tree: rare, so one look at every entry, then at its descendants alone.
        let mut below: HashMap<ChainHash, Vec<ChainHash>> = HashMap::new();
        for (&child, entry) in &self.entries {
            below.entry(entry.parent).or_default().push(child);
        }
        let mut level = vec![(hash, depth)];
        let mut seen = std::collections::HashSet::from([hash]);
        while let Some((parent, depth)) = level.pop() {
            let Some(kids) = below.get(&parent) else { continue };
            for &child in kids {
                assert!(
                    seen.insert(child),
                    "a page cannot follow itself: {child:?} lies under itself in the parent links"
                );
                let entry = self.entries.get_mut(&child).expect("a child is in the entries");
                entry.depth = depth + 1;
                level.push((child, entry.depth));
            }
        }
    }

    /// Records that `page` holds the content named `hash`, which follows
    /// `parent` (the previous page's hash, or the root for the first page).
    /// The index takes a reference to the page.
    ///
    /// Returns `false` and changes nothing when that content is cached
    /// already.
    ///
    /// This is the plain form for a caller that names pages itself. A
    /// sequence that runs publishes through [`PrefixIndex::publish`], which
    /// also drops the sequence's own copy of a page that is cached already.
    ///
    /// # Panics
    ///
    /// Panics when the caller names a page its own ancestor (the new page's `parent`
    /// reaches `hash` through the pages that follow it): chain hashes cannot collide, so
    /// only a caller that makes the links itself can do that.
    pub fn insert(
        &mut self,
        pool: &mut PagePool,
        parent: ChainHash,
        hash: ChainHash,
        page: PageId,
    ) -> bool {
        self.insert_page(pool, parent, hash, page, Priority::NORMAL, &[]).is_none()
    }

    /// Inserts a page, or returns the page that is cached under `hash`
    /// already. `tokens` are the page's tokens when the caller has them.
    fn insert_page(
        &mut self,
        pool: &mut PagePool,
        parent: ChainHash,
        hash: ChainHash,
        page: PageId,
        class: Priority,
        tokens: &[u64],
    ) -> Option<PageId> {
        if let Some(entry) = self.entries.get_mut(&hash) {
            let known = entry.page;
            if class > entry.class {
                if entry.children == 0 {
                    self.leaves.remove(&(entry.class, entry.last_used, hash));
                    self.leaves.insert((class, entry.last_used, hash));
                }
                entry.class = class;
            }
            self.touch(hash);
            return Some(known);
        }
        self.refuse_cycle(parent, hash);
        pool.retain(page);
        pool.set_cached(page, true);
        self.computing.remove(&hash);
        let depth = self.attach(parent) + 1;
        self.clock += 1;
        self.entries.insert(
            hash,
            Entry {
                page,
                parent,
                children: 0,
                depth,
                last_used: self.clock,
                class,
                checkpoint: None,
                checkpoint_by: None,
                checkpoint_root: false,
                mark: 0,
            },
        );
        self.leaves.insert((class, self.clock, hash));
        self.adopt(hash);
        // The text went on past the tails that this page begins with.
        if let Some(tails) = self.tails.get_mut(&parent) {
            for tail in tails.iter_mut().filter(|tail| tokens.starts_with(&tail.tokens)) {
                tail.extended_by.push(hash);
            }
        }
        None
    }

    /// The entry `hash` holds `page` from now on, in place of the page it
    /// held, which nobody else holds and which is freed.
    fn swap_page(&mut self, pool: &mut PagePool, hash: ChainHash, page: PageId) {
        let entry = self.entries.get_mut(&hash).expect("the entry is there");
        let old = std::mem::replace(&mut entry.page, page);
        pool.retain(page);
        pool.set_cached(page, true);
        pool.set_cached(old, false);
        pool.release(old);
    }

    /// Publishes the pages of `seq` that are full and not in the index yet,
    /// up to `settled` cells (the cells that are committed: draft cells of a
    /// step in flight are not). `tokens` is the sequence's text from its
    /// start, at least `settled` long, and `chain` its chain, which is named
    /// further as needed. Called from the commit, this is what makes a page
    /// enter the index when it fills.
    ///
    /// Where a page is cached already (another sequence computed the same
    /// text, or an earlier request generated it), the sequence keeps its own
    /// page: it goes on computing from what it computed itself. The cached
    /// page may hold the same text in other bits, rounded by steps of other
    /// shapes (drafts, a prompt read in other pieces) or converted earlier,
    /// since the sequence that computed it went on (#140: the greedy text of
    /// a request depended on whether the cache had seen it before, when the
    /// sequence took the cached page in place of its own). When nobody but
    /// the index holds the cached page, the index takes the sequence's page in
    /// its place and frees the other; else the sequence holds the cached page
    /// too ([`Sequence::hold`]) until it ends, so that the chain it goes on
    /// from stays in the index. Either way the index holds every full page of
    /// the sequence under its name.
    ///
    /// Returns the range of page-table entries that were published, for
    /// whoever writes full pages to disk or attaches checkpoints.
    pub fn publish(
        &mut self,
        pool: &mut PagePool,
        seq: &mut Sequence,
        chain: &mut Chain,
        tokens: &[u64],
        settled: u64,
        class: Priority,
    ) -> Range<usize> {
        let per_page = chain.cells_per_page as usize;
        let settled = settled.min(seq.len()).min(tokens.len() as u64) as usize;
        let full = settled / per_page;
        chain.name(&tokens[..full * per_page]);
        let first = chain.published.min(full);
        for i in first..full {
            let page_tokens = &tokens[i * per_page..(i + 1) * per_page];
            let own = seq.pages()[i];
            let known =
                self.insert_page(pool, chain.before(i), chain.hashes[i], own, class, page_tokens);
            match known {
                Some(known) if known != own && pool.refcount(known) == 1 => {
                    self.swap_page(pool, chain.hashes[i], own)
                }
                Some(known) if known != own => seq.hold(pool, known),
                _ => {}
            }
        }
        chain.published = chain.published.max(full);
        first..full
    }

    /// Publishes a tail: the first `tokens.len()` cells of `page`, which hold
    /// the state of `tokens` after the page named `prior` (or after the root).
    /// The index takes a reference to the page, so a sequence that goes on
    /// writing copies it first and the tail stays as it is.
    ///
    /// **What a tail may contain.** A prompt may take any leading part of a
    /// tail and continues it in a copy, so every cell of a tail must be
    /// stored in a form that depends on no later cell:
    ///
    /// - With `f16` or `q8` for K and V every row is encoded by itself. Any
    ///   partly used page qualifies, at any time.
    /// - With `q7` to `q4` the rows of a tile of 128 cells are stored
    ///   relative to the tile's mean and depend on all of its cells; a tile
    ///   is converted only when it is full and has left the window of newest
    ///   cells, and until then its cells are exact `f16` cells. A tail may
    ///   hold exact cells only. A page is one tile, so the partly used last
    ///   page of a sequence is always an exact entry and qualifies; the tail
    ///   must be published while that is so, which it is at the commit that
    ///   ends there. A page that is full is never a tail: once converted, its
    ///   leading cells cannot be continued.
    ///
    /// At most [`MAX_TAILS`] tails are kept under one page, and at most the
    /// limit of [`PrefixIndex::with_tail_limit`] in all. Returns the tail that
    /// was dropped to make room, if any. Publishing a tail that is known
    /// changes nothing but its age.
    ///
    /// Nor does publishing a page that the index holds already: a sequence that
    /// shares the first cells of another text's tail and ends before it writes
    /// has nothing that one does not have. As a tail of its own the page had two
    /// holders, both of them the index; as only pages with one holder are given
    /// up, it stayed for good with every page before it, and a later request
    /// ended for want of pages.
    ///
    /// # Panics
    ///
    /// Panics when `tokens` is empty.
    pub fn insert_tail(
        &mut self,
        pool: &mut PagePool,
        prior: ChainHash,
        tokens: &[u64],
        page: PageId,
        class: Priority,
    ) -> Option<Evicted> {
        assert!(!tokens.is_empty(), "a tail holds at least one cell");
        let hash = prior.extend(tokens);
        if self.tail_prior.contains_key(&hash) {
            self.touch_tail(hash);
            return None;
        }
        if pool.is_cached(page) {
            return None;
        }
        pool.retain(page);
        pool.set_cached(page, true);
        self.attach(prior);
        self.clock += 1;
        let tails = self.tails.entry(prior).or_default();
        tails.push(Tail {
            hash,
            tokens: tokens.to_vec(),
            page,
            last_used: self.clock,
            class,
            checkpoint: None,
            checkpoint_by: None,
            extended_by: Vec::new(),
        });
        // One tail goes at most: a page with too many, or the index with too
        // many (a new tail is one more of either).
        let oldest = if tails.len() > MAX_TAILS {
            tails.iter().min_by_key(|tail| tail.last_used).map(|tail| tail.hash)
        } else if self.tail_prior.len() >= self.tail_limit {
            self.tails.values().flatten().min_by_key(|tail| tail.last_used).map(|tail| tail.hash)
        } else {
            None
        };
        self.tail_prior.insert(hash, prior);
        self.leaves.insert((class, self.clock, hash));
        oldest.map(|oldest| self.remove_tail(pool, oldest))
    }

    /// The name of the tail that holds `tokens` after `prior`.
    pub fn tail_hash(prior: ChainHash, tokens: &[u64]) -> ChainHash {
        prior.extend(tokens)
    }

    fn remove_tail(&mut self, pool: &mut PagePool, hash: ChainHash) -> Evicted {
        let prior = self.tail_prior.remove(&hash).expect("removed tails exist");
        let tails = self.tails.get_mut(&prior).expect("a tail hangs under its prior");
        let at = tails.iter().position(|tail| tail.hash == hash).expect("listed under its prior");
        let tail = tails.swap_remove(at);
        if tails.is_empty() {
            self.tails.remove(&prior);
        }
        self.leaves.remove(&(tail.class, tail.last_used, hash));
        pool.set_cached(tail.page, false);
        pool.release(tail.page);
        self.detach(prior);
        self.checkpoints -= usize::from(tail.checkpoint.is_some());
        Evicted {
            page: tail.page,
            checkpoint: tail.checkpoint,
            root: false,
            class: tail.class,
            hash,
            parent: prior,
            depth: self.entries.get(&prior).map_or(0, |entry| entry.depth),
            tail: Some(tail.tokens),
            extended_by: tail.extended_by,
        }
    }

    /// Sets the class of the cached page or tail named `hash`. Returns
    /// `false` when there is none.
    pub fn set_priority(&mut self, hash: ChainHash, class: Priority) -> bool {
        if let Some(entry) = self.entries.get_mut(&hash) {
            if entry.children == 0 {
                self.leaves.remove(&(entry.class, entry.last_used, hash));
                self.leaves.insert((class, entry.last_used, hash));
            }
            entry.class = class;
            return true;
        }
        let Some(tail) = self.tail_mut(hash) else { return false };
        let old = (tail.class, tail.last_used, hash);
        tail.class = class;
        let new = (class, tail.last_used, hash);
        self.leaves.remove(&old);
        self.leaves.insert(new);
        true
    }

    /// Attaches a checkpoint to the entry or tail `hash`, or removes it with
    /// `None`. Returns the checkpoint that was attached before, which the
    /// caller now owns again. `Err` gives the checkpoint back when there is
    /// no such entry.
    ///
    /// A checkpoint attached this way has no known publisher; a running
    /// sequence uses [`PrefixIndex::attach_checkpoint`].
    pub fn set_checkpoint(
        &mut self,
        hash: ChainHash,
        checkpoint: Option<CheckpointId>,
    ) -> Result<Option<CheckpointId>, Option<CheckpointId>> {
        self.replace_checkpoint(hash, checkpoint, None)
    }

    pub(crate) fn replace_checkpoint(
        &mut self,
        hash: ChainHash,
        checkpoint: Option<CheckpointId>,
        by: Option<Owner>,
    ) -> Result<Option<CheckpointId>, Option<CheckpointId>> {
        let (slot, slot_by) = if let Some(entry) = self.entries.get_mut(&hash) {
            entry.checkpoint_root = false;
            (&mut entry.checkpoint, &mut entry.checkpoint_by)
        } else {
            let Some(prior) = self.tail_prior.get(&hash) else { return Err(checkpoint) };
            let tails = self.tails.get_mut(prior).expect("a tail hangs under its prior");
            let tail = tails.iter_mut().find(|t| t.hash == hash).expect("listed under its prior");
            (&mut tail.checkpoint, &mut tail.checkpoint_by)
        };
        let before = std::mem::replace(slot, checkpoint);
        *slot_by = if checkpoint.is_some() { by } else { None };
        self.checkpoints =
            self.checkpoints + usize::from(checkpoint.is_some()) - usize::from(before.is_some());
        Ok(before)
    }

    /// Marks the checkpoint of the cached page `hash` as one at a root: the
    /// end of a system prompt or a tool list, which every conversation of an
    /// agent starts from. It is dropped after every other checkpoint and is
    /// never left behind. `false` when the page is not cached or has no
    /// checkpoint; a tail's checkpoint is never a root.
    pub fn mark_root(&mut self, hash: ChainHash) -> bool {
        match self.entries.get_mut(&hash) {
            Some(entry) if entry.checkpoint.is_some() => {
                entry.checkpoint_root = true;
                true
            }
            _ => false,
        }
    }

    /// Whether the checkpoint of the cached page `hash` is at a root.
    pub fn is_root(&self, hash: ChainHash) -> bool {
        self.entries.get(&hash).is_some_and(|entry| entry.checkpoint_root)
    }

    /// The cached page named `hash`: the page, the hash it follows and its
    /// number in its chain (1 for a first page). `None` for a tail and for a
    /// page the index does not hold.
    pub fn page(&self, hash: ChainHash) -> Option<(PageId, ChainHash, u32)> {
        self.entries.get(&hash).map(|entry| (entry.page, entry.parent, entry.depth))
    }

    /// The tail named `hash`: the page it goes on from (or the root), that
    /// page's number in its chain (0 for the root) and the tail's cells.
    /// `None` for a full page and for a tail the index does not hold.
    pub fn tail(&self, hash: ChainHash) -> Option<(ChainHash, u32, usize)> {
        let prior = *self.tail_prior.get(&hash)?;
        let tail = self.tails.get(&prior)?.iter().find(|tail| tail.hash == hash)?;
        let depth = self.entries.get(&prior).map_or(0, |entry| entry.depth);
        Some((prior, depth, tail.tokens.len()))
    }

    /// The checkpoint attached to the entry or tail `hash`.
    pub fn checkpoint(&self, hash: ChainHash) -> Option<CheckpointId> {
        if let Some(entry) = self.entries.get(&hash) {
            return entry.checkpoint;
        }
        let prior = self.tail_prior.get(&hash)?;
        self.tails.get(prior)?.iter().find(|tail| tail.hash == hash)?.checkpoint
    }

    /// Gives up one page that no sequence holds, from the end of a chain,
    /// and returns it to the pool: of the lowest class there is, and within
    /// it the least recently used. A leaf goes whole, with its checkpoint.
    /// `None` when every cached page is in use by a sequence.
    pub fn evict(&mut self, pool: &mut PagePool) -> Option<Evicted> {
        self.evict_where(pool, |_, _| true)
    }

    /// [`PrefixIndex::evict`] of the first page in that order whose number
    /// and name `which` takes: the pages of a model that keeps some of its
    /// pages in slower memory than the others, which go first when memory is
    /// short.
    pub fn evict_where(
        &mut self,
        pool: &mut PagePool,
        which: impl Fn(PageId, ChainHash) -> bool,
    ) -> Option<Evicted> {
        let key = *self.leaves.iter().find(|(_, _, hash)| match self.entries.get(hash) {
            Some(entry) => pool.refcount(entry.page) == 1 && which(entry.page, *hash),
            None => self
                .tail_page(*hash)
                .is_some_and(|page| pool.refcount(page) == 1 && which(page, *hash)),
        })?;
        let hash = key.2;
        let Some(entry) = self.entries.remove(&hash) else {
            return Some(self.remove_tail(pool, hash));
        };
        self.leaves.remove(&key);
        pool.set_cached(entry.page, false);
        pool.release(entry.page);
        if let Some(tails) = self.tails.get_mut(&entry.parent) {
            for tail in tails {
                tail.extended_by.retain(|page| *page != hash);
            }
        }
        self.detach(entry.parent);
        self.checkpoints -= usize::from(entry.checkpoint.is_some());
        Some(Evicted {
            page: entry.page,
            checkpoint: entry.checkpoint,
            root: entry.checkpoint_root,
            class: entry.class,
            hash,
            parent: entry.parent,
            depth: entry.depth,
            tail: None,
            extended_by: Vec::new(),
        })
    }

    /// The page of the tail `hash`, when the index holds it.
    pub fn tail_page(&self, hash: ChainHash) -> Option<PageId> {
        let prior = self.tail_prior.get(&hash)?;
        Some(self.tails.get(prior)?.iter().find(|tail| tail.hash == hash)?.page)
    }

    /// The pages [`PrefixIndex::evict_where`] would give up one after the other with `which`,
    /// as far as the first `limit` of them that `wanted` takes, without giving any up: the
    /// ends of chains first, a page once every page and tail after it would have gone. Tails
    /// go in that order too but are not returned. Every cached page is visited at most once, and
    /// a leaf `which` does not take is not looked at again: it stays, and so does every page
    /// before it.
    pub fn eviction_order(
        &self,
        pool: &PagePool,
        which: impl Fn(PageId, ChainHash) -> bool,
        wanted: impl Fn(&CachedPage) -> bool,
        limit: usize,
    ) -> Vec<CachedPage> {
        let mut leaves = self.leaves.clone();
        let mut gone: HashMap<ChainHash, u32> = HashMap::new();
        let mut order = Vec::new();
        while order.len() < limit {
            let Some(key) = leaves.pop_first() else { break };
            let hash = key.2;
            let taken = match self.entries.get(&hash) {
                Some(entry) => pool.refcount(entry.page) == 1 && which(entry.page, hash),
                None => self
                    .tail_page(hash)
                    .is_some_and(|page| pool.refcount(page) == 1 && which(page, hash)),
            };
            if !taken {
                continue;
            }
            let parent = match self.entries.get(&hash) {
                Some(entry) => {
                    let page = CachedPage {
                        hash,
                        page: entry.page,
                        parent: entry.parent,
                        depth: entry.depth,
                        checkpoint: entry.checkpoint,
                    };
                    if wanted(&page) {
                        order.push(page);
                    }
                    entry.parent
                }
                None => match self.tail_prior.get(&hash) {
                    Some(prior) => *prior,
                    None => continue,
                },
            };
            if let Some(entry) = self.entries.get(&parent) {
                let count = gone.entry(parent).or_default();
                *count += 1;
                if *count == entry.children {
                    leaves.insert((entry.class, entry.last_used, parent));
                }
            }
        }
        order
    }

    /// How many pages [`PrefixIndex::evict`] can give up, one after the
    /// other: the cached pages and tails that no sequence holds and that
    /// have nothing below them that a sequence holds.
    ///
    /// This walks the whole index. Admission asks for it only when a step's
    /// claims do not fit in the free pages.
    pub fn evictable(&mut self, pool: &PagePool) -> u32 {
        self.epoch += 1;
        let epoch = self.epoch;
        let mut held: Vec<ChainHash> = Vec::new();
        for (hash, entry) in &self.entries {
            if pool.refcount(entry.page) > 1 {
                held.push(*hash);
            }
        }
        let mut idle_tails = 0;
        for (prior, tails) in &self.tails {
            for tail in tails {
                if pool.refcount(tail.page) > 1 {
                    held.push(*prior);
                } else {
                    idle_tails += 1;
                }
            }
        }
        // Everything above a held page stays.
        let mut pinned = 0u32;
        for mut hash in held {
            while let Some(entry) = self.entries.get_mut(&hash) {
                if entry.mark == epoch {
                    break;
                }
                entry.mark = epoch;
                pinned += 1;
                hash = entry.parent;
            }
        }
        self.entries.len() as u32 - pinned + idle_tails
    }

    /// Gives up every cached page and returns the checkpoints that were
    /// attached. Announcements stay: they belong to running sequences.
    pub fn clear(&mut self, pool: &mut PagePool) -> Vec<CheckpointId> {
        self.leaves.clear();
        self.tail_prior.clear();
        self.unattached.clear();
        self.checkpoints = 0;
        let mut checkpoints = Vec::new();
        for (_, entry) in self.entries.drain() {
            pool.set_cached(entry.page, false);
            pool.release(entry.page);
            checkpoints.extend(entry.checkpoint);
        }
        for (_, tails) in self.tails.drain() {
            for tail in tails {
                pool.set_cached(tail.page, false);
                pool.release(tail.page);
                checkpoints.extend(tail.checkpoint);
            }
        }
        checkpoints
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Sequence;

    const PER_PAGE: u32 = 4;

    /// Appends `tokens` to `seq` and registers every page they complete.
    fn cache(
        pool: &mut PagePool,
        index: &mut PrefixIndex,
        root: ChainHash,
        seq: &mut Sequence,
        tokens: &[u64],
    ) {
        seq.append(pool, tokens.len() as u64).unwrap();
        let per_page = pool.cells_per_page() as usize;
        let mut hash = root;
        for (i, page_tokens) in tokens.chunks_exact(per_page).enumerate() {
            let parent = hash;
            hash = hash.extend(page_tokens);
            index.insert(pool, parent, hash, seq.pages()[i]);
        }
    }

    #[test]
    fn hashes_depend_on_context_order_and_page_boundaries() {
        let root = ChainHash::root(b"model-a");
        assert_ne!(root, ChainHash::root(b"model-b"));
        assert_ne!(ChainHash::root(b""), ChainHash::root(b"\0"));
        let ab = root.extend(&[1, 2]).extend(&[3, 4]);
        assert_eq!(ab, root.extend(&[1, 2]).extend(&[3, 4]));
        assert_ne!(ab, root.extend(&[3, 4]).extend(&[1, 2]));
        assert_ne!(ab, root.extend(&[1, 2, 3, 4]));
        assert_ne!(root.extend(&[0]), root.extend(&[0, 0]));
        assert_ne!(ab, ChainHash::root(b"model-b").extend(&[1, 2]).extend(&[3, 4]));
        // Every start of a text in one pass, as one call each names it.
        let tokens = [5, 1, 9, 9, 2];
        let starts: Vec<ChainHash> = ab.extensions(&tokens).collect();
        let each: Vec<ChainHash> = (1..=tokens.len()).map(|n| ab.extend(&tokens[..n])).collect();
        assert_eq!(starts, each);
    }

    #[test]
    fn a_second_prompt_starts_from_the_pages_of_the_first() {
        let mut pool = PagePool::new(16, PER_PAGE);
        let mut index = PrefixIndex::new();
        let root = ChainHash::root(b"m");
        let system: Vec<u64> = (100..110).collect();

        let mut first = Sequence::new();
        cache(&mut pool, &mut index, root, &mut first, &system);
        assert_eq!(index.len(), 2, "10 tokens complete 2 pages of 4");

        // Same 8 leading tokens, then a different continuation.
        let mut prompt = system[..8].to_vec();
        prompt.extend([7, 7, 7, 7, 7]);
        let found = index.lookup(root, &prompt, PER_PAGE);
        assert_eq!(found.pages, first.pages()[..2]);
        let mut second = Sequence::from_shared(&mut pool, &found.pages, 8);
        assert_eq!(pool.free_pages(), 13, "the second prompt allocated nothing yet");
        let grown = second.append(&mut pool, 5).unwrap();
        assert_eq!((grown.first_cell, grown.copy), (8, None));

        // Another context finds nothing, and so does a prompt that differs in
        // the first page.
        assert!(index.lookup(ChainHash::root(b"other"), &prompt, PER_PAGE).pages.is_empty());
        let mut other = prompt.clone();
        other[1] = 0;
        assert!(index.lookup(root, &other, PER_PAGE).pages.is_empty());

        first.release(&mut pool);
        second.release(&mut pool);
        assert_eq!(pool.free_pages(), 14, "the index still holds the 2 cached pages");
        assert!(index.clear(&mut pool).is_empty());
        assert_eq!(pool.free_pages(), 16);
    }

    #[test]
    fn eviction_takes_unused_chain_ends_oldest_first() {
        let mut pool = PagePool::new(16, PER_PAGE);
        let mut index = PrefixIndex::new();
        let root = ChainHash::root(b"m");

        let old: Vec<u64> = (0..8).collect();
        let new: Vec<u64> = (50..58).collect();
        let (mut a, mut b) = (Sequence::new(), Sequence::new());
        cache(&mut pool, &mut index, root, &mut a, &old);
        cache(&mut pool, &mut index, root, &mut b, &new);
        let (a_pages, b_pages) = (a.pages().to_vec(), b.pages().to_vec());

        // While the sequences hold their pages nothing can be evicted.
        assert_eq!(index.evict(&mut pool), None);
        a.release(&mut pool);
        b.release(&mut pool);
        assert_eq!(pool.free_pages(), 12);

        // Using the old chain makes the other one the oldest.
        assert_eq!(index.lookup(root, &old, PER_PAGE).pages.len(), 2);
        // Ends before starts: a chain shrinks from its tail and stays usable.
        assert_eq!(index.evict(&mut pool).map(|e| e.page), Some(b_pages[1]));
        assert_eq!(index.evict(&mut pool).map(|e| e.page), Some(b_pages[0]));
        assert_eq!(index.evict(&mut pool).map(|e| e.page), Some(a_pages[1]));
        assert_eq!(index.lookup(root, &old, PER_PAGE).pages, a_pages[..1]);
        assert_eq!(index.evict(&mut pool).map(|e| e.page), Some(a_pages[0]));
        assert_eq!(index.evict(&mut pool), None);
        assert_eq!(pool.free_pages(), 16);
    }

    #[test]
    fn the_eviction_order_is_the_order_evict_gives_pages_up_in() {
        let mut pool = PagePool::new(16, PER_PAGE);
        let mut index = PrefixIndex::new();
        let root = ChainHash::root(b"m");
        let (old, new): (Vec<u64>, Vec<u64>) = ((0..12).collect(), (50..58).collect());
        let (mut a, mut b) = (Sequence::new(), Sequence::new());
        cache(&mut pool, &mut index, root, &mut a, &old);
        cache(&mut pool, &mut index, root, &mut b, &new);
        let (a_pages, b_pages) = (a.pages().to_vec(), b.pages().to_vec());
        // Nothing while the sequences hold their pages.
        assert!(index.eviction_order(&pool, |_, _| true, |_| true, 8).is_empty());
        a.release(&mut pool);
        b.release(&mut pool);
        let pages = |order: Vec<CachedPage>| order.iter().map(|p| p.page).collect::<Vec<_>>();
        let all = pages(index.eviction_order(&pool, |_, _| true, |_| true, 8));
        assert_eq!(all, [a_pages[2], a_pages[1], a_pages[0], b_pages[1], b_pages[0]]);
        // As far as `limit` pages that `wanted` takes, past those it does not.
        let wanted = |p: &CachedPage| p.page != a_pages[2];
        assert_eq!(pages(index.eviction_order(&pool, |_, _| true, wanted, 2)), all[1..3]);
        // Pages `which` does not take stay, and so does every page before them in their chain.
        let which = |page: PageId, _| page != a_pages[1];
        let order = pages(index.eviction_order(&pool, which, |_| true, 8));
        assert_eq!(order, [a_pages[2], b_pages[1], b_pages[0]]);
        // A leaf it does not take is passed over, and what comes after it in the order goes.
        let which = |page: PageId, _| page != a_pages[2];
        let order = pages(index.eviction_order(&pool, which, |_| true, 8));
        assert_eq!(order, [b_pages[1], b_pages[0]]);
        // And it is what evict does.
        let given: Vec<PageId> =
            std::iter::from_fn(|| index.evict(&mut pool).map(|e| e.page)).collect();
        assert_eq!(given[..all.len()], all);
    }

    #[test]
    fn the_newest_chain_ends_at_the_page_used_last_that_has_a_wanted_page_on_it() {
        let mut pool = PagePool::new(16, PER_PAGE);
        let mut index = PrefixIndex::new();
        let root = ChainHash::root(b"m");
        let (old, new): (Vec<u64>, Vec<u64>) = ((0..12).collect(), (50..58).collect());
        let (mut a, mut b) = (Sequence::new(), Sequence::new());
        cache(&mut pool, &mut index, root, &mut a, &old);
        cache(&mut pool, &mut index, root, &mut b, &new);
        let (a_pages, b_pages) = (a.pages().to_vec(), b.pages().to_vec());
        assert_eq!(index.newest_chain(|_| true), b_pages);
        // Only the pages that a model keeps in slower memory count: the newest chain with one.
        assert_eq!(index.newest_chain(|page| a_pages.contains(&page)), a_pages);
        assert_eq!(index.newest_chain(|_| false), Vec::<PageId>::new());
        // Using the older chain makes it the newest, as far as the page it used.
        a.release(&mut pool);
        b.release(&mut pool);
        assert_eq!(index.lookup(root, &old[..8], PER_PAGE).pages.len(), 2);
        assert_eq!(index.newest_chain(|_| true), a_pages[..2]);
        // The version moves with every change.
        let version = index.version();
        index.evict(&mut pool).unwrap();
        assert_ne!(index.version(), version);
    }

    #[test]
    fn checkpoints_say_where_a_recurrent_model_can_resume() {
        let mut pool = PagePool::new(16, PER_PAGE);
        let mut index = PrefixIndex::new();
        let root = ChainHash::root(b"m");
        let tokens: Vec<u64> = (0..12).collect();
        let mut seq = Sequence::new();
        cache(&mut pool, &mut index, root, &mut seq, &tokens);

        let found = index.lookup(root, &tokens, PER_PAGE);
        assert_eq!(found.pages.len(), 3);
        assert_eq!(found.last_checkpoint(), None, "pages alone are not enough");

        // A checkpoint after the second page.
        assert_eq!(index.set_checkpoint(found.hashes[1], Some(CheckpointId(7))), Ok(None));
        let found = index.lookup(root, &tokens, PER_PAGE);
        assert_eq!(found.last_checkpoint(), Some((2, CheckpointId(7))));

        // Unknown entries hand the checkpoint back.
        let unknown = root.extend(&[9, 9, 9, 9]);
        assert_eq!(
            index.set_checkpoint(unknown, Some(CheckpointId(8))),
            Err(Some(CheckpointId(8)))
        );

        // Evicting an entry returns its checkpoint to the caller.
        seq.release(&mut pool);
        assert_eq!(index.evict(&mut pool).and_then(|e| e.checkpoint), None);
        assert_eq!(index.evict(&mut pool).and_then(|e| e.checkpoint), Some(CheckpointId(7)));
        assert!(index.clear(&mut pool).is_empty());
    }

    #[test]
    fn inserting_known_content_keeps_the_first_page() {
        let mut pool = PagePool::new(16, PER_PAGE);
        let mut index = PrefixIndex::new();
        let root = ChainHash::root(b"m");
        let tokens: Vec<u64> = (0..4).collect();
        let (mut a, mut b) = (Sequence::new(), Sequence::new());
        cache(&mut pool, &mut index, root, &mut a, &tokens);
        // A second sequence computed the same page on its own.
        cache(&mut pool, &mut index, root, &mut b, &tokens);
        assert_eq!(index.len(), 1);
        assert_eq!(index.lookup(root, &tokens, PER_PAGE).pages, a.pages());
        assert_eq!(pool.refcount(b.pages()[0]), 1, "the duplicate is not held by the index");
        a.release(&mut pool);
        b.release(&mut pool);
        index.clear(&mut pool);
        assert_eq!(pool.free_pages(), 16);
    }

    /// A running sequence with its text and chain, as the conductor keeps it.
    struct Running {
        tokens: Vec<u64>,
        seq: Sequence,
        chain: Chain,
    }

    impl Running {
        /// Starts a prompt from whatever the index has for it. The last
        /// token is never taken from the cache.
        fn start(
            pool: &mut PagePool,
            index: &mut PrefixIndex,
            root: ChainHash,
            prompt: &[u64],
        ) -> Self {
            let found = index.lookup(root, &prompt[..prompt.len() - 1], PER_PAGE);
            let cells = found.cells(PER_PAGE);
            let seq = Sequence::from_shared(pool, &found.table(), cells);
            let chain = Chain::resumed(root, PER_PAGE, &found);
            Self { tokens: prompt[..cells as usize].to_vec(), seq, chain }
        }

        /// Computes `tokens` and publishes the pages they fill.
        fn step(&mut self, pool: &mut PagePool, index: &mut PrefixIndex, tokens: &[u64]) -> Grown {
            let grown = self.seq.append(pool, tokens.len() as u64).unwrap();
            self.tokens.extend_from_slice(tokens);
            let settled = self.tokens.len() as u64;
            index.publish(
                pool,
                &mut self.seq,
                &mut self.chain,
                &self.tokens,
                settled,
                Priority::NORMAL,
            );
            grown
        }

        /// Publishes the partly used last page as a tail.
        fn publish_tail(&self, pool: &mut PagePool, index: &mut PrefixIndex) -> ChainHash {
            let full = self.tokens.len() / PER_PAGE as usize;
            let rest = &self.tokens[full * PER_PAGE as usize..];
            let prior = self.chain.before(full);
            index.insert_tail(pool, prior, rest, self.seq.pages()[full], Priority::NORMAL);
            PrefixIndex::tail_hash(prior, rest)
        }
    }

    use crate::sequence::Grown;

    #[test]
    fn a_page_enters_the_index_when_it_fills_and_a_second_request_shares_it_at_once() {
        let mut pool = PagePool::new(16, PER_PAGE);
        let mut index = PrefixIndex::new();
        let root = ChainHash::root(b"m");
        let prompt: Vec<u64> = (0..11).collect();

        // The first request has read 5 tokens of its prompt and is running.
        let mut first = Running::start(&mut pool, &mut index, root, &prompt);
        first.step(&mut pool, &mut index, &prompt[..3]);
        assert_eq!(index.len(), 0, "no page is full yet");
        first.step(&mut pool, &mut index, &prompt[3..5]);
        assert_eq!(index.len(), 1, "the first page filled and is in the index");

        // A second request with the same prompt arrives now and starts from
        // that page, while the first is still at work.
        let second = Running::start(&mut pool, &mut index, root, &prompt);
        assert_eq!(second.seq.pages(), &first.seq.pages()[..1]);
        assert_eq!(second.seq.len(), 4);

        // Cells of a step in flight (drafts) are not published: of 8 cells
        // only 7 are settled, so the second page stays out.
        first.seq.append(&mut pool, 3).unwrap();
        first.tokens.extend_from_slice(&prompt[5..8]);
        let published = index.publish(
            &mut pool,
            &mut first.seq,
            &mut first.chain,
            &first.tokens,
            7,
            Priority::NORMAL,
        );
        assert_eq!((published, index.len()), (1..1, 1));
        let published = index.publish(
            &mut pool,
            &mut first.seq,
            &mut first.chain,
            &first.tokens,
            8,
            Priority::NORMAL,
        );
        assert_eq!((published, index.len()), (1..2, 2));

        first.seq.release(&mut pool);
        second.seq.release(&mut pool);
        index.clear(&mut pool);
        assert_eq!(pool.free_pages(), 16);
    }

    #[test]
    fn a_sequence_keeps_its_own_page_where_the_index_has_one_already() {
        let mut pool = PagePool::new(16, PER_PAGE);
        let mut index = PrefixIndex::new();
        let root = ChainHash::root(b"m");
        let text: Vec<u64> = (0..9).collect();
        // Two requests started before either had filled a page, so both
        // compute the first two pages.
        let mut a = Running::start(&mut pool, &mut index, root, &text);
        let mut b = Running::start(&mut pool, &mut index, root, &text);
        b.seq.append(&mut pool, 9).unwrap();
        b.tokens.extend_from_slice(&text);
        a.step(&mut pool, &mut index, &text);
        assert_eq!(pool.free_pages(), 16 - 6);
        b.seq.take_dirty();
        let own = b.seq.pages().to_vec();

        // b goes on from what it computed: the index has a's pages under the
        // same names, which may hold the text in other bits (#140).
        let published =
            index.publish(&mut pool, &mut b.seq, &mut b.chain, &b.tokens, 9, Priority::NORMAL);
        assert_eq!(published, 0..2);
        assert_eq!(b.seq.pages(), own, "b reads its own pages");
        assert_eq!(b.seq.take_dirty(), 3..3, "and its table is as it was");
        assert_eq!(index.len(), 2);
        for i in 0..2 {
            let (page, _, _) = index.page(b.chain.hashes()[i]).expect("cached");
            assert_eq!(page, a.seq.pages()[i], "the index keeps a's page {i}");
        }
        assert!(!pool.is_cached(own[0]) && !pool.is_cached(own[1]));
        assert_eq!(pool.free_pages(), 16 - 6, "both copies are held while b runs");
        // a reads the cached copies: b holds them too, so that they stay in the
        // index when a ends before b.
        a.seq.release(&mut pool);
        assert_eq!(index.evictable(&pool), 0, "b's chain stays whole");

        // b's copies go with it; the index's stay.
        b.seq.release(&mut pool);
        assert_eq!(pool.free_pages(), 16 - 2);
        index.clear(&mut pool);
        assert_eq!(pool.free_pages(), 16);
    }

    #[test]
    fn the_index_takes_a_sequence_s_own_page_in_place_of_one_nobody_reads() {
        let mut pool = PagePool::new(16, PER_PAGE);
        let mut index = PrefixIndex::new();
        let root = ChainHash::root(b"m");
        let text: Vec<u64> = (0..9).collect();
        let mut a = Running::start(&mut pool, &mut index, root, &text);
        let mut b = Running::start(&mut pool, &mut index, root, &text);
        b.seq.append(&mut pool, 9).unwrap();
        b.tokens.extend_from_slice(&text);
        a.step(&mut pool, &mut index, &text);
        // a has ended: only the index holds its pages when b publishes the same
        // text (an earlier request generated what b generates now).
        let old = a.seq.pages()[..2].to_vec();
        a.seq.release(&mut pool);
        let own = b.seq.pages().to_vec();
        index.publish(&mut pool, &mut b.seq, &mut b.chain, &b.tokens, 9, Priority::NORMAL);
        assert_eq!(b.seq.pages(), own);
        for i in 0..2 {
            let (page, _, _) = index.page(b.chain.hashes()[i]).expect("cached");
            assert_eq!(page, own[i], "the index holds b's page {i}");
            assert!(pool.is_cached(own[i]) && !pool.is_cached(old[i]));
            assert_eq!(pool.refcount(old[i]), 0, "and a's copy is free");
        }
        assert_eq!(pool.free_pages(), 16 - 3);
        b.seq.release(&mut pool);
        index.clear(&mut pool);
        assert_eq!(pool.free_pages(), 16);
    }

    #[test]
    fn a_prompt_resumes_at_the_end_of_the_cached_text_through_a_tail() {
        let mut pool = PagePool::new(16, PER_PAGE);
        let mut index = PrefixIndex::new();
        let root = ChainHash::root(b"m");
        // A conversation's first turn: 6 tokens, so one full page and two
        // cells in the next.
        let turn: Vec<u64> = (0..6).collect();
        let mut first = Running::start(&mut pool, &mut index, root, &turn);
        first.step(&mut pool, &mut index, &turn);
        first.publish_tail(&mut pool, &mut index);
        let tail_page = first.seq.pages()[1];
        first.seq.release(&mut pool);
        assert_eq!((index.len(), index.tails()), (2, 1));
        assert_eq!(pool.free_pages(), 14, "the index holds the page and the tail");

        // The second turn continues the text. Without the tail it would
        // start at cell 4; with it, at cell 6.
        let mut prompt = turn.clone();
        prompt.extend([50, 51, 52]);
        let mut second = Running::start(&mut pool, &mut index, root, &prompt);
        assert_eq!(second.seq.len(), 6);
        assert_eq!(second.seq.pages()[1], tail_page);
        // Its first write copies the two cells out of the tail's page.
        let grown = second.step(&mut pool, &mut index, &prompt[6..]);
        let copy = grown.copy.expect("the tail's page is shared");
        assert_eq!((copy.from, copy.cells, grown.first_cell), (tail_page, 2, 6));
        assert_ne!(second.seq.pages()[1], tail_page);

        // A prompt that leaves the text inside the tail takes the cell it
        // shares; one that differs at once takes the full page only.
        let found = index.lookup(root, &[0, 1, 2, 3, 4, 99, 99], PER_PAGE);
        assert_eq!(found.tail.map(|t| (t.page, t.cells)), Some((tail_page, 1)));
        assert_eq!(found.cells(PER_PAGE), 5);
        let found = index.lookup(root, &[0, 1, 2, 3, 99, 99], PER_PAGE);
        assert_eq!((found.pages.len(), found.tail), (1, None));
        // The same text again: the last token is computed, so of the tail's
        // two cells one is taken.
        let again = Running::start(&mut pool, &mut index, root, &turn);
        assert_eq!(again.seq.len(), 5);

        again.seq.release(&mut pool);
        second.seq.release(&mut pool);
        index.clear(&mut pool);
        assert_eq!(pool.free_pages(), 16);
    }

    #[test]
    fn a_tail_stays_as_it_was_when_its_sequence_goes_on() {
        let mut pool = PagePool::new(16, PER_PAGE);
        let mut index = PrefixIndex::new();
        let root = ChainHash::root(b"m");
        let prompt: Vec<u64> = (0..6).collect();
        // A tail at the end of the prompt, then the request generates.
        let mut a = Running::start(&mut pool, &mut index, root, &prompt);
        a.step(&mut pool, &mut index, &prompt);
        let tail = a.publish_tail(&mut pool, &mut index);
        let tail_page = a.seq.pages()[1];
        let grown = a.step(&mut pool, &mut index, &[70, 71, 72]);
        // The sequence writes into a copy; the tail's page keeps the two
        // cells and nothing else.
        assert_eq!(grown.copy.map(|c| (c.from, c.cells)), Some((tail_page, 2)));
        assert_ne!(a.seq.pages()[1], tail_page);
        assert_eq!(pool.refcount(tail_page), 1);
        // The page the sequence filled is cached next to the tail, and the
        // tail still serves a prompt that branches after it.
        assert_eq!((index.len(), index.tails()), (3, 1));
        let found = index.lookup(root, &[0, 1, 2, 3, 4, 5, 9, 9], PER_PAGE);
        assert_eq!(found.tail.map(|t| (t.hash, t.cells)), Some((tail, 2)));
        // Publishing the same tail again changes nothing.
        assert_eq!(
            index.insert_tail(&mut pool, a.chain.before(1), &[4, 5], tail_page, Priority::NORMAL),
            None
        );
        assert_eq!(index.tails(), 1);
        a.seq.release(&mut pool);
        index.clear(&mut pool);
        assert_eq!(pool.free_pages(), 16);
    }

    /// Until #491 the page was the index's twice then, and stayed with the page before it for
    /// good (found by a made-up history of `ares-runtime`).
    #[test]
    fn a_sequence_that_ends_inside_the_tail_it_shares_leaves_no_second_tail_on_its_page() {
        let mut pool = PagePool::new(16, PER_PAGE);
        let mut index = PrefixIndex::new();
        let root = ChainHash::root(b"m");
        let text: Vec<u64> = (0..7).collect();
        let mut first = Running::start(&mut pool, &mut index, root, &text);
        first.step(&mut pool, &mut index, &text);
        first.publish_tail(&mut pool, &mut index);
        first.seq.release(&mut pool);
        // The second prompt shares one cell of the three, and is cancelled before it writes.
        let second = Running::start(&mut pool, &mut index, root, &[0, 1, 2, 3, 4, 99, 99]);
        assert_eq!(second.seq.len(), 5);
        let known = second.publish_tail(&mut pool, &mut index);
        second.seq.release(&mut pool);
        assert_eq!((index.tails(), index.tail(known)), (1, None));
        // The text is still there for a third, and everything goes when the memory is needed.
        let found = index.lookup(root, &[0, 1, 2, 3, 4, 5, 99], PER_PAGE);
        assert_eq!(found.tail.map(|tail| tail.cells), Some(2));
        assert_eq!(index.evictable(&pool), 2);
        while index.evict(&mut pool).is_some() {}
        assert_eq!(pool.free_pages(), 16);
    }

    #[test]
    fn at_most_eight_tails_are_kept_under_a_page_and_the_least_recently_used_goes() {
        let mut pool = PagePool::new(32, PER_PAGE);
        let mut index = PrefixIndex::new();
        let root = ChainHash::root(b"m");
        let mut pages = Vec::new();
        for i in 0..MAX_TAILS as u32 {
            // Nine answers to the same question, each ending inside the page.
            let mut seq = Sequence::new();
            seq.append(&mut pool, 2).unwrap();
            assert_eq!(
                index.insert_tail(
                    &mut pool,
                    root,
                    &[1, 100 + u64::from(i)],
                    seq.pages()[0],
                    Priority::NORMAL
                ),
                None
            );
            pages.push(seq.pages()[0]);
            seq.release(&mut pool);
        }
        let first = PrefixIndex::tail_hash(root, &[1, 100]);
        index.set_checkpoint(first, Some(CheckpointId(3))).unwrap();
        // The second tail is used; the first is now the least recently used.
        assert_eq!(index.lookup(root, &[1, 101, 7], PER_PAGE).tail.map(|t| t.cells), Some(2));
        let mut seq = Sequence::new();
        seq.append(&mut pool, 3).unwrap();
        let dropped =
            index.insert_tail(&mut pool, root, &[1, 200, 201], seq.pages()[0], Priority::NORMAL);
        assert_eq!(
            dropped,
            Some(Evicted {
                page: pages[0],
                checkpoint: Some(CheckpointId(3)),
                root: false,
                class: Priority::NORMAL,
                hash: first,
                parent: root,
                depth: 0,
                tail: Some(vec![1, 100]),
                extended_by: Vec::new(),
            })
        );
        seq.release(&mut pool);
        assert_eq!((index.tails(), index.checkpoints()), (MAX_TAILS, 0));
        assert_eq!(pool.free_pages(), 32 - MAX_TAILS as u32);
        // The longest shared start wins among tails.
        assert_eq!(index.lookup(root, &[1, 200, 201, 5], PER_PAGE).tail.map(|t| t.cells), Some(3));
        // Tails are chain ends: eviction takes them, oldest first.
        assert_eq!(index.evict(&mut pool).map(|e| e.page), Some(pages[2]));
        index.clear(&mut pool);
        assert_eq!(pool.free_pages(), 32);
    }

    #[test]
    fn the_index_keeps_no_more_tails_than_its_limit_whatever_pages_they_hang_under() {
        let mut pool = PagePool::new(32, PER_PAGE);
        let mut index = PrefixIndex::new().with_tail_limit(2);
        let mut pages = Vec::new();
        // Three tails under three different roots.
        for i in 0..3u32 {
            let root = ChainHash::root(&[i as u8]);
            let mut seq = Sequence::new();
            seq.append(&mut pool, 2).unwrap();
            let dropped =
                index.insert_tail(&mut pool, root, &[1, 2], seq.pages()[0], Priority::NORMAL);
            pages.push(seq.pages()[0]);
            seq.release(&mut pool);
            // The third one makes the first go.
            assert_eq!(dropped.map(|e| e.page), (i == 2).then_some(pages[0]), "tail {i}");
        }
        assert_eq!(index.tails(), 2);
        assert_eq!(pool.free_pages(), 32 - 2);
        // A tail that is used is not the one to go.
        let first = ChainHash::root(&[1]);
        assert_eq!(index.lookup(first, &[1, 2, 9], PER_PAGE).tail.map(|t| t.cells), Some(2));
        let root = ChainHash::root(&[3]);
        let mut seq = Sequence::new();
        seq.append(&mut pool, 2).unwrap();
        let dropped = index.insert_tail(&mut pool, root, &[7, 8], seq.pages()[0], Priority::NORMAL);
        seq.release(&mut pool);
        assert_eq!(dropped.map(|e| e.page), Some(pages[2]), "the tail unused longest");
        index.clear(&mut pool);
        assert_eq!(pool.free_pages(), 32);
    }

    #[test]
    fn a_prompt_is_told_when_the_page_it_misses_is_being_computed() {
        let mut pool = PagePool::new(16, PER_PAGE);
        let mut index = PrefixIndex::new();
        let root = ChainHash::root(b"m");
        let prompt: Vec<u64> = (0..13).collect();

        // The first request names its prompt's pages and announces them.
        let mut first = Running::start(&mut pool, &mut index, root, &prompt);
        first.chain.name(&prompt);
        assert_eq!(first.chain.unpublished().len(), 3);
        index.announce(Owner(1), first.chain.unpublished());

        // A second request with the same start misses the first page, which
        // is announced: it waits instead of computing the same rows.
        let mut other = prompt[..8].to_vec();
        other.extend([90, 91, 92, 93, 94]);
        let mut chain = Chain::new(root, PER_PAGE);
        chain.name(&other);
        let found = index.lookup_chain(&chain, &other[..other.len() - 1]);
        let (waits_for, owner) = found.computing.expect("the first page is announced");
        assert_eq!((found.pages.len(), owner), (0, Owner(1)));
        assert_eq!(index.state(waits_for), PageState::Computing(Owner(1)));
        // Its own announcement of the same pages changes nothing.
        index.announce(Owner(2), chain.unpublished());
        assert_eq!(index.state(waits_for), PageState::Computing(Owner(1)));

        // The page is published: the announcement ends and the wait with it.
        assert_eq!(index.announced(), 4, "three of the first, and the second's own third page");
        first.step(&mut pool, &mut index, &prompt[..5]);
        assert_eq!(index.state(waits_for), PageState::Cached);
        assert_eq!(index.announced(), 3);
        let found = index.lookup_chain(&chain, &other[..other.len() - 1]);
        // It has the first page now and waits for the second.
        assert_eq!(found.pages.len(), 1);
        assert_eq!(found.computing, Some((chain.hashes()[1], Owner(1))));

        // The first request is cancelled before it gets there. Its
        // announcements are withdrawn; the page that only the second request
        // announced (its own third) stays announced.
        index.withdraw(Owner(1));
        let found = index.lookup_chain(&chain, &other[..other.len() - 1]);
        assert_eq!((found.pages.len(), found.computing), (1, None));
        assert_eq!(index.state(chain.hashes()[1]), PageState::Unknown);
        assert_eq!(index.announced(), 1);
        index.withdraw(Owner(2));
        assert_eq!(index.announced(), 0);
        first.seq.release(&mut pool);
        index.clear(&mut pool);
        assert_eq!(pool.free_pages(), 16);
    }

    #[test]
    fn a_lower_class_is_given_up_before_a_higher_one_whatever_its_age() {
        let mut pool = PagePool::new(16, PER_PAGE);
        let mut index = PrefixIndex::new();
        let root = ChainHash::root(b"m");
        let keep = Priority(200);
        // An old system prompt that was asked to be kept, then two newer
        // prompts of the normal class.
        let system: Vec<u64> = (0..8).collect();
        let mut seq = Sequence::new();
        let mut chain = Chain::new(root, PER_PAGE);
        seq.append(&mut pool, 8).unwrap();
        index.publish(&mut pool, &mut seq, &mut chain, &system, 8, keep);
        let system_pages = seq.pages().to_vec();
        seq.release(&mut pool);
        let mut newer = Vec::new();
        for start in [100u64, 200] {
            let tokens: Vec<u64> = (start..start + 4).collect();
            let mut run = Running::start(&mut pool, &mut index, root, &tokens);
            run.step(&mut pool, &mut index, &tokens);
            newer.push(run.seq.pages()[0]);
            run.seq.release(&mut pool);
        }
        // The normal ones go first though they are newer; then the kept
        // chain, from its end.
        let order: Vec<PageId> =
            std::iter::from_fn(|| index.evict(&mut pool)).map(|e| e.page).collect();
        assert_eq!(order, [newer[0], newer[1], system_pages[1], system_pages[0]]);

        // A class can be set later, and publishing known content in a higher
        // class raises it.
        let mut a = Running::start(&mut pool, &mut index, root, &system);
        a.step(&mut pool, &mut index, &system);
        assert!(index.set_priority(a.chain.hashes()[1], Priority(1)));
        assert!(!index.set_priority(root, Priority(1)));
        let other: Vec<u64> = (300..304).collect();
        let mut b = Running::start(&mut pool, &mut index, root, &other);
        b.step(&mut pool, &mut index, &other);
        // A second sequence computed the same page and publishes it in the
        // higher class: the cached page is kept in that class from now on,
        // and the sequence keeps its own.
        let mut c = Sequence::new();
        c.append(&mut pool, 4).unwrap();
        index.publish(&mut pool, &mut c, &mut Chain::new(root, PER_PAGE), &other, 4, keep);
        assert_ne!(c.pages(), b.seq.pages());
        let (pages_of_a, page_of_b) = (a.seq.pages().to_vec(), b.seq.pages()[0]);
        a.seq.release(&mut pool);
        b.seq.release(&mut pool);
        c.release(&mut pool);
        let order: Vec<(PageId, Priority)> =
            std::iter::from_fn(|| index.evict(&mut pool)).map(|e| (e.page, e.class)).collect();
        assert_eq!(
            order,
            [(pages_of_a[1], Priority(1)), (pages_of_a[0], Priority::NORMAL), (page_of_b, keep)]
        );
        assert_eq!(pool.free_pages(), 16);
    }

    #[test]
    fn evictable_is_what_evict_can_give_up() {
        let mut pool = PagePool::new(32, PER_PAGE);
        let mut index = PrefixIndex::new();
        let root = ChainHash::root(b"m");
        let long: Vec<u64> = (0..18).collect();
        let mut a = Running::start(&mut pool, &mut index, root, &long);
        a.step(&mut pool, &mut index, &long);
        a.publish_tail(&mut pool, &mut index);
        assert_eq!(index.evictable(&pool), 0, "the sequence holds all of it");
        // A fork holds the first two pages.
        let fork = a.seq.fork_prefix(&mut pool, 8);
        a.seq.release(&mut pool);
        assert_eq!(index.evictable(&pool), 3, "two pages and the tail below what the fork holds");
        // A page inserted by hand under a page that a sequence does not hold:
        // the sequence holds the child and not the parent, and the parent is
        // still not evictable.
        let other: Vec<u64> = (500..508).collect();
        let (mut b, mut c) = (Sequence::new(), Sequence::new());
        b.append(&mut pool, 8).unwrap();
        c.append(&mut pool, 8).unwrap();
        let h0 = root.extend(&other[..4]);
        let h1 = h0.extend(&other[4..]);
        index.insert(&mut pool, root, h0, b.pages()[0]);
        index.insert(&mut pool, h0, h1, c.pages()[1]);
        b.release(&mut pool);
        assert_eq!(pool.refcount(index.lookup(root, &other[..4], PER_PAGE).pages[0]), 1);
        assert_eq!(index.evictable(&pool), 3);
        c.release(&mut pool);
        assert_eq!(index.evictable(&pool), 5);

        let mut given_up = 0;
        while index.evict(&mut pool).is_some() {
            given_up += 1;
        }
        assert_eq!(given_up, 5);
        assert_eq!(index.evictable(&pool), 0);
        fork.release(&mut pool);
        assert_eq!(index.evictable(&pool), 2);
        index.clear(&mut pool);
        assert_eq!(pool.free_pages(), 32);
    }

    /// #260: a page that enters the index after a page or a tail that follows it (a run from
    /// the drive or from RAM whose page before had left the index and came back later) counts
    /// them as its children, and the depths below it count from its own. Until 2026-12-16 it
    /// counted none: it was a leaf that could go while its followers lived, the follower that
    /// went first took its count below zero ("attempt to subtract with overflow" in `detach`,
    /// a wrap in a release build that kept the page for good), and the follower's depth stayed
    /// that of a first page, above its parent's (the subtraction of `checkpoint_nodes`).
    #[test]
    fn a_page_that_enters_after_its_followers_counts_them_and_their_depths() {
        let mut pool = PagePool::new(8, PER_PAGE);
        let mut index = PrefixIndex::new();
        let root = ChainHash::root(b"late");
        let first = root.extend(&[1, 2, 3, 4]);
        let second = first.extend(&[5, 6, 7, 8]);
        let third = second.extend(&[9, 10, 11, 12]);
        let fourth = third.extend(&[13, 14, 15, 16]);
        // The index holds each page alone, as one from the drive.
        let put = |index: &mut PrefixIndex, pool: &mut PagePool, parent, hash| {
            let page = pool.alloc().unwrap();
            assert!(index.insert(pool, parent, hash, page));
            pool.release(page);
        };
        // The third and fourth pages and a tail after the second come before the second.
        put(&mut index, &mut pool, second, third);
        put(&mut index, &mut pool, third, fourth);
        let tail = pool.alloc().unwrap();
        assert!(index.insert_tail(&mut pool, second, &[5, 6], tail, Priority::NORMAL).is_none());
        pool.release(tail);
        put(&mut index, &mut pool, root, first);
        put(&mut index, &mut pool, first, second);
        let depth = |index: &PrefixIndex, hash| index.page(hash).map(|(_, _, depth)| depth);
        assert_eq!(depth(&index, second), Some(2));
        assert_eq!(depth(&index, third), Some(3), "the third page counts from the second");
        assert_eq!(depth(&index, fourth), Some(4));
        // Only leaves go: the fourth page, the tail, then each page above them.
        let mut gone = Vec::new();
        while let Some(evicted) = index.evict(&mut pool) {
            gone.push(evicted.hash);
        }
        assert_eq!(gone.len(), 5, "every page and the tail went");
        let at = |hash| gone.iter().position(|h| *h == hash).unwrap();
        assert!(at(fourth) < at(third) && at(third) < at(second) && at(second) < at(first));
        assert!(at(PrefixIndex::tail_hash(second, &[5, 6])) < at(second));
        assert_eq!(pool.free_pages(), 8);
    }

    /// #260: a caller that names a page its own ancestor would make the walk of `adopt` go
    /// round for ever and overflow the depths; the visited set stops at the second visit.
    #[test]
    #[should_panic(expected = "a page cannot follow itself")]
    fn a_page_that_enters_under_one_of_its_followers_is_refused() {
        let mut pool = PagePool::new(4, PER_PAGE);
        let mut index = PrefixIndex::new();
        let root = ChainHash::root(b"cycle");
        let first = root.extend(&[1, 2, 3, 4]);
        let second = first.extend(&[5, 6, 7, 8]);
        let put = |index: &mut PrefixIndex, pool: &mut PagePool, parent, hash| {
            let page = pool.alloc().unwrap();
            assert!(index.insert(pool, parent, hash, page));
            pool.release(page);
        };
        // The first page enters before the second it follows; then the second names the
        // first as its parent, and the two make a loop through `adopt`.
        put(&mut index, &mut pool, second, first);
        put(&mut index, &mut pool, first, second);
    }

    /// A page named its own parent is refused too, though nothing waits under it yet, and
    /// before the index or the pool take it: the check runs on every insert only for that,
    /// and walks the parent links only when a page waits under the one that enters.
    #[test]
    fn a_page_named_its_own_parent_is_refused_before_it_enters() {
        let mut pool = PagePool::new(4, PER_PAGE);
        let mut index = PrefixIndex::new();
        let root = ChainHash::root(b"own parent");
        let first = root.extend(&[1, 2, 3, 4]);
        let page = pool.alloc().unwrap();
        let refused = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            index.insert(&mut pool, first, first, page)
        }));
        assert!(refused.is_err(), "a page that follows itself entered");
        assert_eq!(index.len(), 0);
        assert!(index.page(first).is_none());
        pool.release(page);
        assert_eq!(pool.free_pages(), 4, "the pool kept no reference for the refused page");
    }
}
