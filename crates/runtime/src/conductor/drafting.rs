//! What a round asks for: the pieces of prompt and the windows, with the
//! drafts each verifies (the policy is `ares_sched::Drafting`); the step that
//! only drafts, and the drafts of it that the round verifies.

use super::*;
use crate::DraftTreeNode;

impl Conductor {
    /// Decides how many drafts each generating sequence asks for, and
    /// fills `requests` for the planner. A round of generation asks for the
    /// windows (`prompts` false), a piece of prompt for the prompts and the
    /// newest token of each generating sequence, without drafts.
    ///
    /// The drafts of the windows are chosen together, by the rate of the
    /// whole step ([`ares_sched::choose`]): each sequence offers what the
    /// n-gram drafter proposes (with its confidence in each token) and
    /// what the model's MTP block is likely to get right at each
    /// position (measured for this sequence, from what the engine saw where it
    /// has none yet), and the step takes the rows that pay, from the drafter
    /// that pays, by the price of a step of that many rows.
    pub(super) fn want(&mut self, turn: Turn) {
        self.requests.clear();
        let round = turn == Turn::Round;
        let span = u64::from(self.span);
        let generating = self.generating_besides(None);
        // Every draft row needs its logits, like the one row every sequence
        // may need: drafts share what the model gives beyond those, and the
        // rows of a step that verifies drafts are bounded by the model.
        let spare_rows = self
            .model
            .logit_rows()
            .saturating_sub(self.active as u32)
            .min(self.model.draft_rows().saturating_sub(generating));
        let drafting = round && !self.drafters.is_empty() && self.config.window_rows > 1;
        // What the model's drafters read may be lent for a while: they offer nothing then.
        let model_paused = drafting && self.model.drafters_paused();
        let passes = self.drafting.passes();
        // The windows that offer nothing are rows of the step all the same:
        // the price of the step counts them in.
        let (mut quiet, mut quiet_cells) = (0u32, 0u64);
        let paused = self.paused.map(|p| p.slot as usize);
        let trees = self.model.draft_trees();
        let tree_capacity = self.model.tree_branch_slots();
        // The attention planner picks dense or sparse for the whole step: a
        // tree is only valid while every window of the step stays within the
        // model's tree rows.
        let tree_within = trees
            && self.model.attention_tree_rows().is_none_or(|limit| {
                let limit = u64::from(limit);
                self.slots.iter().enumerate().all(|(slot, a)| {
                    let Some(a) = a else { return true };
                    if Some(slot) == paused || !a.generating() {
                        return true;
                    }
                    a.cells.len() + u64::from(self.config.window_rows) <= limit
                })
            });
        for (slot, a) in self.slots.iter_mut().enumerate() {
            let Some(a) = a else { continue };
            // The paused step's sequence runs only that step, alone.
            if Some(slot) == paused {
                continue;
            }
            if !a.generating() {
                // Prompts wait for their piece, and for the rows of an image
                // the tower has not computed yet.
                let ready = a.ready_rows(a.state_pos(), a.prefill_left(), &self.images);
                if !round && ready > 0 {
                    self.requests.push(Request {
                        seq: SeqId(slot as u32),
                        want: Want::Prefill { tokens: ready },
                        waited_steps: a.waited_steps,
                        priority: a.priority,
                    });
                }
                continue;
            }
            a.draft.clear();
            a.model_drafter = None;
            a.draft_links = None;
            a.draft_cap = 0;
            a.tree_nodes.clear();
            a.tree_layout = None;
            a.ngram.clear();
            a.ngram_chances.clear();
            a.ngram_tree.clear();
            a.ngram_tree_chances.clear();
            a.ngram_tree_parents.clear();
            a.model_chances.clear();
            a.offered.iter_mut().for_each(Vec::clear);
            if drafting && a.draft_allowed {
                // A window never needs rows past the end of the request: the
                // tokens still wanted, and the room left in the context.
                let wanted = a.max_tokens.map_or(u32::MAX, |m| m - a.completion);
                let room = self.context_length.saturating_sub(a.tokens.len() as u32);
                let cap = self
                    .config
                    .window_rows
                    .saturating_sub(1)
                    .min(wanted.saturating_sub(1))
                    .min(room)
                    // A sequence whose next pick depends on the picks before
                    // it by a state only a pick can advance verifies no drafts.
                    .min(if a.sampler.allows_drafts() { u32::MAX } else { 0 })
                    as usize;
                // The window ends where a checkpoint is due, so that the
                // state is exactly there when all of it is accepted.
                let cap = match self.cache.as_ref().filter(|_| a.cache) {
                    Some(cache) => {
                        let from = a.cells.len();
                        let to = from + 1 + cap as u64;
                        match cache.capture(a.prompt_len, &a.boundaries, a.checkpoint_at, from, to)
                        {
                            Some(at) => cap.min((at - from - 1) as usize),
                            None => cap,
                        }
                    }
                    None => cap,
                };
                a.draft_cap = cap as u32;
                if cap > 0 {
                    // The n-gram drafter first: its proposal costs nothing, and it
                    // learns from what is right whether it is taken or not. While a
                    // drafter is measured it alone drafts.
                    if self.measured.is_none() {
                        a.drafter.draft(&self.corpus, cap, &mut a.ngram, &mut a.ngram_chances);
                        if tree_within {
                            a.ngram_tree = a
                                .drafter
                                .draft_tree(&self.corpus, cap)
                                .into_iter()
                                .map(|node| crate::DraftTreeNode {
                                    token: node.token,
                                    parent: node.parent,
                                    depth: node.depth,
                                    chance: node.chance as f32,
                                })
                                .collect();
                        }
                    }
                    // A draft that a rule of the request forbids cannot be
                    // picked: it and the ones after it are not offered.
                    a.sampler.cut_drafts(
                        &a.tokens,
                        a.prompt_len as usize,
                        &mut a.ngram,
                        &mut a.ngram_chances,
                    );
                    a.sampler.cut_tree(&a.tokens, a.prompt_len as usize, &mut a.ngram_tree);
                    a.ngram_tree_chances.clear();
                    a.ngram_tree_chances.extend(a.ngram_tree.iter().map(|node| {
                        let chance = f64::from(node.chance);
                        if chance.is_nan() { 0.0 } else { chance.clamp(0.0, 1.0) }
                    }));
                    a.ngram_tree_parents.clear();
                    a.ngram_tree_parents.extend(a.ngram_tree.iter().map(|node| node.parent));
                    // The model's drafters know no rule: a request with one
                    // asks for them while the rule leaves its next token
                    // free. The round verifies their drafts with their masks
                    // and corrections, as an n-gram draft's.
                    let free = a.sampler.allows_model_drafts(&a.tokens, a.prompt_len as usize)
                        && !model_paused;
                    let asked = |d: usize| self.measured.is_none_or(|(measured, _)| measured == d);
                    for (d, drafter) in self.drafters.iter().enumerate().filter(|(d, _)| asked(*d))
                    {
                        let own = if free { cap.min(drafter.drafts as usize) } else { 0 };
                        let chances = &mut a.offered[d];
                        a.model_acceptance[d].rates(
                            &self.drafting.engines[d],
                            self.config.draft_prior,
                            own,
                            chances,
                        );
                        // A draft counts when its link is made and it is right.
                        for (chance, (_, made)) in chances.iter_mut().zip(&passes[d]) {
                            *chance *= made;
                        }
                    }
                }
            }
            if a.ngram_chances.is_empty()
                && a.ngram_tree_chances.is_empty()
                && a.offered.iter().all(Vec::is_empty)
            {
                quiet += 1;
                quiet_cells += a.cells.len().min(span);
            }
            self.requests.push(Request {
                seq: SeqId(slot as u32),
                want: Want::Window { drafts: 0 },
                waited_steps: a.waited_steps,
                priority: a.priority,
            });
        }
        if !drafting {
            return;
        }
        // The offers of every generating sequence that has any: the n-gram drafter's,
        // then each model drafter's under its id.
        let mut offers: Vec<Vec<Offer<'_>>> = Vec::new();
        let mut asking: Vec<usize> = Vec::new();
        for (slot, a) in self.slots.iter().enumerate() {
            let Some(a) = a.as_ref().filter(|a| a.generating() && a.draft_allowed) else {
                continue;
            };
            let mut own: Vec<Offer<'_>> = Vec::new();
            if !a.ngram_chances.is_empty() {
                own.push(Offer::chain(ngram_chain_id(self.drafters.len()), &a.ngram_chances));
            }
            if !a.ngram_tree_chances.is_empty() {
                own.push(Offer::tree(NGRAM, &a.ngram_tree_chances, &a.ngram_tree_parents));
            }
            own.extend(
                a.offered.iter().enumerate().map(|(d, chances)| Offer::chain(d + 1, chances)),
            );
            if own.is_empty() {
                continue;
            }
            offers.push(own);
            asking.push(slot);
        }
        let together = reads_together(self.span);
        let wishes: Vec<Wish<'_>> = asking
            .iter()
            .zip(&offers)
            .map(|(slot, offers)| {
                let a = self.slots[*slot].as_ref().expect("asked");
                Wish { reads: a.cells.len().min(span), together, offers }
            })
            .collect();
        // The prices a window is tried at: a size that has not run for long
        // costs no more than the nearest smaller one that has, so it is taken
        // again when it could pay, and the step measures it.
        let step = |load: Load| {
            self.prices.trial_ms(Load { rows: load.rows + quiet, cells: load.cells + quiet_cells })
        };
        let (prior, window_rows) = (self.config.draft_prior, self.config.window_rows);
        let choices =
            self.drafting.choose_windows(&wishes, &step, spare_rows, &passes, prior, window_rows);
        drop(wishes);
        let choices = match self.measured {
            None => choices,
            Some((d, links)) => measured(&offers, d + 1, links, spare_rows),
        };
        let mut asked = vec![false; self.drafters.len()];
        // Each window's rows beyond its newest token, and whether its model
        // drafter can verify a tree beyond the links it asked for.
        let mut extras: Vec<(usize, usize, bool, usize)> = Vec::with_capacity(asking.len());
        for (slot, choice) in asking.iter().zip(choices) {
            let Choice { drafter, drafts } = choice;
            let source = match drafter {
                Some(id) if id == NGRAM || id == ngram_chain_id(self.drafters.len()) => 0,
                Some(id) => self.drafters[id - 1].kind.source(),
                None => 0,
            };
            let a = self.slots[*slot].as_mut().expect("asked");
            let drafts = drafts as usize;
            let mut extra_rows = drafts;
            let mut tree_room = false;
            match drafter {
                Some(id) if id == NGRAM && !a.ngram_tree.is_empty() => {
                    let taken = drafts.min(a.ngram_tree.len());
                    if taken == 0 {
                        extra_rows = 0;
                    } else if let Some((layout, fit)) =
                        TreeLayout::fit(&a.ngram_tree[..taken], taken as u32 + 1, tree_capacity)
                    {
                        let nodes = a.ngram_tree[..fit].to_vec();
                        extra_rows = layout.extra_rows() as usize;
                        a.tree_nodes.clear();
                        a.tree_nodes.extend(nodes);
                        a.tree_layout = Some(layout);
                    } else {
                        extra_rows = 0;
                    }
                    a.ngram_tree.clear();
                    a.ngram_tree_chances.clear();
                    a.ngram_tree_parents.clear();
                    a.draft.clear();
                    a.model_drafter = None;
                    a.draft_links = None;
                }
                Some(id) if id == NGRAM || id == ngram_chain_id(self.drafters.len()) => {
                    a.draft.extend_from_slice(&a.ngram[..drafts]);
                    a.ngram_tree.clear();
                    a.ngram_tree_chances.clear();
                    a.ngram_tree_parents.clear();
                    a.model_drafter = None;
                    a.draft_links = None;
                }
                Some(id) => {
                    let d = id - 1;
                    // A block drafter makes all the links of its block in one
                    // pass, whatever the round asks of it: ask it for every
                    // link the window could verify, and let `verify_lengths`
                    // keep what the drafts' chances say pays.
                    let links = if self.measured.is_none()
                        && !self.drafters[d].kind.ends_chains_by_bars()
                    {
                        a.offered[d].len()
                    } else {
                        drafts
                    };
                    extra_rows = links;
                    a.model_drafter = Some(d);
                    a.draft_links = Some(links as u32);
                    a.tree_nodes.clear();
                    a.tree_layout = None;
                    a.ngram_tree.clear();
                    a.ngram_tree_chances.clear();
                    a.ngram_tree_parents.clear();
                    asked[d] = true;
                    a.draft.resize(links, 0);
                    a.model_chances.clear();
                    a.model_chances.extend_from_slice(&a.offered[d]);
                    a.model_needs.clear();
                    if self.drafters[d].kind.ends_chains_by_bars() {
                        // The first link is the window's reason: it has no bar.
                        a.model_needs.push(0.0);
                        let needs = &self.drafting.needs[d];
                        // A chain that is measured ends at no bar.
                        let bar = |need: &f32| if self.measured.is_some() { 0.0 } else { *need };
                        a.model_needs.extend(needs.iter().take(links.saturating_sub(1)).map(bar));
                    }
                    tree_room = tree_within && self.drafters[d].kind == DrafterKind::Dflash;
                }
                None => {
                    a.tree_nodes.clear();
                    a.tree_layout = None;
                    a.ngram_tree.clear();
                    a.ngram_tree_chances.clear();
                    a.ngram_tree_parents.clear();
                    a.model_drafter = None;
                    a.draft_links = None;
                }
            }
            for (d, chances) in a.offered.iter().enumerate() {
                if a.model_drafter != Some(d) && !chances.is_empty() {
                    a.model_acceptance[d].fade(UNASKED_SEQUENCE);
                }
            }
            extras.push((*slot, extra_rows, tree_room, source));
        }
        // Room the step's draft rows did not take is lent to the model
        // drafters that can offer a tree: the grades of its branches cost
        // verification rows of their own, and the round after the draft pass
        // decides how many to verify once the tree is known.
        let used: usize = extras.iter().map(|(_, rows, _, _)| *rows).sum();
        let mut room = (spare_rows as usize).saturating_sub(used);
        for (slot, rows, tree_room, _) in extras.iter_mut() {
            let a = self.slots[*slot].as_ref().expect("asked");
            let d = a.model_drafter.filter(|_| *tree_room);
            if let Some(d) = d
                && room > 0
            {
                let most = self.drafters[d].drafts as usize;
                let cap = (a.draft_cap as usize).min(most);
                let grant = cap.saturating_sub(*rows).min(room);
                *rows += grant;
                room -= grant;
            }
            if let Some(d) = d
                && self.measured.is_none()
                && self.drafters[d].kind == DrafterKind::Dflash
                && *rows > 0
            {
                // The block computes its whole window in one pass; asking it
                // for every link its rows could verify costs no more draft
                // time, and the round after picks the tree or chain prefix
                // that pays.
                *rows = (*rows).min(self.drafters[d].drafts as usize);
                let a = self.slots[*slot].as_mut().expect("asked");
                a.draft_links = Some(*rows as u32);
                a.draft.resize(*rows, 0);
            }
        }
        for (slot, extra_rows, _, source) in extras {
            if extra_rows > 0
                && let Some(a) = self.slots[slot].as_mut()
            {
                a.drafts.count_requested(source, extra_rows);
            }
            if let Some(request) = self.requests.iter_mut().find(|r| r.seq.0 == slot as u32) {
                request.want = Want::Window { drafts: extra_rows as u32 };
            }
        }
        self.drafting.fade_unasked(&asked);
    }

    /// Whether `part` is a window whose drafts one of the model's drafters
    /// makes.
    pub(super) fn takes_model_drafts(&self, part: &StepPart) -> bool {
        self.slots[part.slot as usize].as_ref().and_then(|a| part.model_drafter(a)).is_some()
    }

    /// The step that only drafts: the model's drafters make the drafts of the
    /// windows that take them, as many as were asked (or as far as their bars
    /// let a chain go), and nothing else runs. The drafts come back with what
    /// the drafter said of each, and the round then verifies as many of each
    /// window as pay ([`Conductor::verify_lengths`]). Returns what the step
    /// took, in milliseconds: the price of the drafts.
    pub(super) fn chains_first(&mut self) -> Result<f64, String> {
        let used = self.write_record(RecordKind::DraftsOnly)?;
        let step_ms = self.run_on_devices(used).map_err(|error| error.to_string())?;
        let faulted = self.faulted();

        // The drafts of every chain, in the order of the windows: those of the
        // links that were made, and what the drafter said of them.
        let reports = self.output.draft_probs.len() == self.output.drafts.len();
        let within = self.model.draft_trees()
            && self.model.attention_tree_rows().is_none_or(|limit| {
                let limit = u64::from(limit);
                self.parts.iter().all(|p| p.from + u64::from(p.rows) <= limit)
            });
        let mut at = 0usize;
        let mut longest = vec![0usize; self.drafters.len()];
        for part in &self.parts {
            let a = self.slots[part.slot as usize].as_mut().expect("running");
            let Some(d) = part.model_drafter(a) else {
                continue;
            };
            let asked = a.draft_links.map_or(part.rows as usize - 1, |links| links as usize);
            let end = (at + asked).min(self.output.drafts.len());
            if faulted.iter().any(|f| f.slot == part.slot) {
                at = end;
                continue;
            }
            let drafts = &self.output.drafts[at..end];
            // A DFlash pass or an MTP block's candidates fill a best-first
            // tree; the n-gram drafter's tree was made on the host.
            let tree = within
                && matches!(self.drafters[d].kind, DrafterKind::Dflash | DrafterKind::Mtp)
                && self.output.draft_tree.len() >= end
                && self.output.draft_tree.get(at).is_some_and(|n| n.parent != -2);
            let chain_made = drafts.iter().take_while(|draft| **draft != u32::MAX).count();
            if tree {
                let mut nodes = Vec::new();
                let mut malformed = false;
                for &node in &self.output.draft_tree[at..end] {
                    if node.parent == -2 {
                        break;
                    }
                    if node.parent < -1 || (node.parent >= 0 && node.parent as usize >= nodes.len())
                    {
                        malformed = true;
                        break;
                    }
                    nodes.push(node);
                }
                if malformed {
                    nodes.clear();
                }
                if !nodes.is_empty() {
                    a.tree_nodes.clear();
                    a.tree_nodes.extend_from_slice(&nodes);
                    a.draft.clear();
                    a.draft.extend_from_slice(&drafts[..chain_made]);
                    a.model_probs.clear();
                    if reports {
                        a.model_probs
                            .extend_from_slice(&self.output.draft_probs[at..at + chain_made]);
                    }
                    at = end;
                    longest[d] = longest[d].max(chain_made);
                    let counters = &mut self.stats.counters;
                    counters.model_links_asked += asked as u64;
                    counters.model_links_cut += (asked.saturating_sub(chain_made)) as u64;
                    continue;
                }
                // A malformed or empty tree falls back to the chain of the
                // same pass rather than ending the engine.
            }
            a.tree_nodes.clear();
            let made = chain_made;
            a.draft.clear();
            a.draft.extend_from_slice(&drafts[..made]);
            a.model_probs.clear();
            if reports {
                a.model_probs.extend_from_slice(&self.output.draft_probs[at..at + made]);
            }
            at = end;
            longest[d] = longest[d].max(made);
            let counters = &mut self.stats.counters;
            counters.model_links_asked += asked as u64;
            counters.model_links_cut += (asked.saturating_sub(made)) as u64;
        }
        if longest.iter().any(|links| *links > 0) {
            let counters = &mut self.stats.counters;
            counters.model_draft_steps += 1;
            counters.model_draft_links += *longest.iter().max().expect("a drafter") as u64;
            counters.model_draft_us += (step_ms * 1e3) as u64;
        }
        // The step's time is each drafter's that ran in it: a step of two
        // drafters is rare (two sequences that chose differently) and prices
        // both a little high.
        for (chain, links) in self.drafting.chains.iter_mut().zip(longest) {
            if links > 0 {
                chain.observe(links as u32, step_ms);
            }
        }
        self.drop_faulted_parts(&faulted);
        self.verify_lengths();
        Ok(step_ms)
    }

    /// How many drafts of each window of the model's own drafters the round
    /// verifies, now that they are made: for a window whose drafter made a
    /// tree, the tree and the chain are both offered to the scheduler at their
    /// actual path chances and rows (one row per node), and the round takes
    /// whichever and however many raise its rate. The rows not taken leave the
    /// step, and their cells the table.
    pub(super) fn verify_lengths(&mut self) {
        struct Ask {
            index: usize,
            tree_id: Option<usize>,
            tree_chances: Vec<f64>,
            tree_parents: Vec<i32>,
            chain_id: Option<usize>,
            chain_chances: Vec<f64>,
        }
        let span = u64::from(self.span);
        let tree_capacity = self.model.tree_branch_slots();
        let (mut fixed, mut fixed_cells) = (0u32, 0u64);
        let mut asks: Vec<Ask> = Vec::new();
        let variants = self.drafters.len();
        let measured = self.measured.is_some();
        for (index, part) in self.parts.iter().enumerate() {
            let capacity = part.rows.saturating_sub(1) as usize;
            let a = self.slots[part.slot as usize].as_mut().expect("running");
            let Some(d) = part.model_drafter(a) else {
                fixed += part.rows;
                fixed_cells += window_load(self.span, part, a.tree_layout.is_some()).cells;
                continue;
            };
            let base_id = d + 1;
            let mut ask = Ask {
                index,
                tree_id: None,
                tree_chances: Vec::new(),
                tree_parents: Vec::new(),
                chain_id: None,
                chain_chances: Vec::new(),
            };
            // The tree the drafter filled: the request's rule drops forbidden
            // nodes and their children; a node is worth its whole path chance,
            // calibrated by the drafter's probabilities as a chain's links are.
            let calibrated = if !a.tree_nodes.is_empty() {
                a.sampler.cut_tree(&a.tokens, a.prompt_len as usize, &mut a.tree_nodes);
                tree_path_chances(&a.tree_nodes, &self.drafting.confidences[d])
            } else {
                Vec::new()
            };
            if let Some((_, fit)) = TreeLayout::fit(&a.tree_nodes, part.rows, tree_capacity) {
                ask.tree_chances = calibrated[..fit].to_vec();
                ask.tree_parents = a.tree_nodes[..fit].iter().map(|n| n.parent).collect();
                ask.tree_id = Some(base_id);
            }
            // The chain the same pass made: its conditional chances, one draft
            // after the other, up to the rows the window has room for. When the
            // pass also made a tree, the chain's path chances are the tree's
            // path chances along the same tokens, so both offers are compared
            // in one currency; a token the tree does not hold falls back to
            // the drafter's calibrated probability.
            if !a.draft.is_empty() {
                let mut own = Vec::with_capacity(a.draft.len());
                if a.model_probs.len() == a.draft.len() {
                    own.extend(
                        a.model_probs.iter().map(|p| self.drafting.confidences[d].chance(*p)),
                    );
                } else {
                    a.model_acceptance[d].rates(
                        &self.drafting.engines[d],
                        self.config.draft_prior,
                        a.draft.len(),
                        &mut own,
                    );
                }
                a.sampler.cut_drafts(&a.tokens, a.prompt_len as usize, &mut a.draft, &mut own);
                a.model_probs.truncate(a.draft.len());
                if !a.tree_nodes.is_empty() {
                    own = chain_path_chances(&a.tree_nodes, &calibrated, &a.draft, &own);
                }
                let take = own.len().min(capacity);
                own.truncate(take);
                a.draft.truncate(take);
                if !own.is_empty() {
                    ask.chain_chances = own;
                    ask.chain_id = Some(if measured { base_id } else { base_id + variants });
                }
            }
            // A window that keeps none of its drafts (the pass made none, or the request's rule
            // forbids them) offers nothing: it is cut to its newest token's row below.
            asks.push(ask);
        }
        let offers: Vec<Vec<Offer<'_>>> = asks
            .iter()
            .map(|ask| {
                let mut offers = Vec::with_capacity(2);
                // Chain first: on an equal rate the chain stays.
                if let Some(id) = ask.chain_id {
                    offers.push(Offer::chain(id, &ask.chain_chances));
                }
                if let Some(id) = ask.tree_id {
                    offers.push(Offer::tree(id, &ask.tree_chances, &ask.tree_parents));
                }
                offers
            })
            .collect();
        let together = reads_together(self.span);
        let wishes: Vec<Wish<'_>> = asks
            .iter()
            .zip(&offers)
            .map(|(ask, offers)| Wish {
                reads: self.parts[ask.index].from.min(span),
                together,
                offers,
            })
            .collect();
        let step = |load: Load| {
            self.prices.trial_ms(Load { rows: load.rows + fixed, cells: load.cells + fixed_cells })
        };
        let spare_rows = self.model.draft_rows().saturating_sub(self.parts.len() as u32);
        let choices = self.drafting.shorten(&wishes, &step, spare_rows);
        drop(wishes);
        drop(offers);
        // The branch state slots the step's trees share: the trees no model drafter made (the
        // n-gram's) hold theirs from `parts_of`, and each tree of a model drafter is fitted
        // against what the trees before it left, so that together they need no more than the
        // model has.
        let mut slots_left = tree_capacity.saturating_sub(
            self.parts
                .iter()
                .filter_map(|part| {
                    let a = self.slots[part.slot as usize].as_ref()?;
                    if part.model_drafter(a).is_some() {
                        return None;
                    }
                    a.tree_layout.as_ref().map(|layout| layout.slots)
                })
                .sum::<u32>(),
        );
        for (ask, choice) in asks.into_iter().zip(choices) {
            let part = &mut self.parts[ask.index];
            let old_rows = part.rows as usize;
            let a = self.slots[part.slot as usize].as_mut().expect("running");
            let (tree, requested) = if measured {
                if ask.tree_id.is_some() {
                    (true, ask.tree_chances.len().min(a.tree_nodes.len()))
                } else {
                    (false, ask.chain_chances.len().min(a.draft.len()))
                }
            } else {
                match choice.drafter {
                    Some(id) if Some(id) == ask.tree_id => (
                        true,
                        (choice.drafts as usize)
                            .min(ask.tree_chances.len())
                            .min(a.tree_nodes.len()),
                    ),
                    Some(id) if Some(id) == ask.chain_id => (
                        false,
                        (choice.drafts as usize).min(ask.chain_chances.len()).min(a.draft.len()),
                    ),
                    _ => (ask.tree_id.is_none() && ask.chain_id.is_some(), 0),
                }
            };
            if tree {
                let fitted = if requested == 0 {
                    None
                } else {
                    TreeLayout::fit(&a.tree_nodes[..requested], requested as u32 + 1, slots_left)
                };
                let Some((layout, taken)) = fitted else {
                    self.stats.counters.model_drafts_unverified += a.tree_nodes.len() as u64;
                    a.tree_nodes.clear();
                    a.tree_layout = None;
                    a.draft.clear();
                    part.rows = 1;
                    let keep = a.cells.len() - old_rows as u64 + 1;
                    a.cells.truncate(&mut self.pool, keep);
                    continue;
                };
                slots_left -= layout.slots;
                self.stats.counters.model_drafts_unverified +=
                    a.tree_nodes.len().saturating_sub(taken) as u64;
                a.model_chances.clear();
                a.model_chances.extend(ask.tree_chances.iter().take(taken).copied());
                a.model_probs.clear();
                a.tree_nodes.truncate(taken);
                a.draft.clear();
                part.rows = layout.total_rows;
                let keep = a.cells.len() - old_rows as u64 + layout.total_rows as u64;
                a.cells.truncate(&mut self.pool, keep);
                a.tree_layout = Some(layout);
                continue;
            }
            let taken = requested;
            self.stats.counters.model_drafts_unverified += (a.draft.len() - taken) as u64;
            a.model_chances.clear();
            a.model_chances.extend(ask.chain_chances.iter().take(taken).copied());
            a.tree_nodes.clear();
            a.tree_layout = None;
            if taken == 0 {
                a.draft.clear();
                a.model_probs.clear();
                part.rows = 1;
                let keep = a.cells.len() - old_rows as u64 + 1;
                a.cells.truncate(&mut self.pool, keep);
                continue;
            }
            a.draft.truncate(taken);
            a.model_probs.truncate(taken);
            part.rows = 1 + taken as u32;
            let keep = a.cells.len() - old_rows as u64 + part.rows as u64;
            a.cells.truncate(&mut self.pool, keep);
        }
    }
}

/// The drafter id of the n-gram chain when the n-gram tree is offered too.
fn ngram_chain_id(drafters: usize) -> usize {
    1 + 2 * drafters
}

/// The calibrated path chances of a draft tree's nodes, in best-first order.
fn tree_path_chances(nodes: &[DraftTreeNode], confidence: &ares_sched::Confidence) -> Vec<f64> {
    let raw = |chance: f32| {
        let chance = f64::from(chance);
        if chance.is_nan() { 0.0 } else { chance.clamp(0.0, 1.0) }
    };
    let mut out = Vec::with_capacity(nodes.len());
    for (i, node) in nodes.iter().enumerate() {
        let parent = node.parent;
        let (parent_raw, parent_cal) = if parent >= 0 && (parent as usize) < i {
            (raw(nodes[parent as usize].chance), out[parent as usize])
        } else {
            (1.0, 1.0)
        };
        let path = raw(node.chance);
        let cond = if parent_raw > 0.0 { (path / parent_raw).clamp(0.0, 1.0) } else { 0.0 };
        let cond_cal = if cond <= 0.0 { 0.0 } else { confidence.chance(cond as f32) };
        let mut chance = (parent_cal * cond_cal).clamp(0.0, 1.0);
        // Offers are best first; keep the order after calibration.
        if let Some(previous) = out.last() {
            chance = chance.min(*previous);
        }
        out.push(chance);
    }
    out
}

/// The conditional chances of `chain` along a tree's path, from its calibrated
/// path chances; `fallback` supplies the conditional chance where the tree
/// does not hold the chain's token.
fn chain_path_chances(
    nodes: &[DraftTreeNode],
    path_chances: &[f64],
    chain: &[u32],
    fallback: &[f64],
) -> Vec<f64> {
    let mut out = Vec::with_capacity(chain.len());
    let mut parent: Option<i32> = Some(-1);
    let mut parent_chance = 1.0f64;
    for (i, &token) in chain.iter().enumerate() {
        let found = parent.and_then(|p| {
            nodes
                .iter()
                .enumerate()
                .find(|(_, n)| n.parent == p && n.token == token)
                .and_then(|(j, _)| path_chances.get(j).copied().map(|chance| (j, chance)))
        });
        match found {
            Some((index, chance)) => {
                let cond = if parent_chance > 0.0 {
                    (chance / parent_chance).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                out.push(cond);
                parent = Some(index as i32);
                parent_chance = chance;
            }
            None => {
                let chance = fallback.get(i).copied().unwrap_or(0.0);
                let cond = if chance.is_nan() { 0.0 } else { chance.clamp(0.0, 1.0) };
                out.push(cond);
                parent = None;
                parent_chance *= cond;
            }
        }
    }
    out
}

/// The choices while a drafter is measured: `links` of the drafts of `drafter` for every sequence it
/// offers them to, as far as `spare_rows` go, the first sequences first.
fn measured(
    offers: &[Vec<Offer<'_>>],
    drafter: usize,
    links: u32,
    mut spare_rows: u32,
) -> Vec<Choice> {
    offers
        .iter()
        .map(|offers| {
            let offered = offers.iter().find(|offer| offer.drafter == drafter);
            let drafts = offered.map_or(0, |offer| offer.chances.len() as u32);
            let drafts = drafts.min(links).min(spare_rows);
            spare_rows -= drafts;
            Choice { drafter: (drafts > 0).then_some(drafter), drafts }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::DraftTreeNode;

    fn node(token: u32, parent: i32, chance: f32) -> DraftTreeNode {
        DraftTreeNode { token, parent, depth: 1, chance }
    }

    #[test]
    fn a_chain_offer_uses_the_tree_path_chances_where_it_has_the_tokens() {
        let nodes = [node(10, -1, 0.5), node(20, 0, 0.25), node(30, -1, 0.1)];
        let fallback = [0.9, 0.8, 0.7];
        let paths = [0.5, 0.25, 0.1];
        let chances = chain_path_chances(&nodes, &paths, &[10, 20], &fallback);
        assert_eq!(chances, [0.5, 0.5]);
        let mixed = chain_path_chances(&nodes, &paths, &[10, 99, 20], &fallback);
        assert_eq!(mixed, [0.5, 0.8, 0.7]);
    }

    #[test]
    fn the_ngram_chain_id_sits_after_the_model_tree_and_chain_ids() {
        assert_eq!(ngram_chain_id(0), 1);
        assert_eq!(ngram_chain_id(1), 3);
        assert_eq!(ngram_chain_id(2), 5);
    }

    #[test]
    fn tree_path_chances_calibrate_conditional_chances_and_stay_best_first() {
        let mut confidence = ares_sched::Confidence::new(1.0);
        for _ in 0..400 {
            confidence.observe(0.5, true);
        }
        let nodes = [node(10, -1, 0.5), node(20, 0, 0.25), node(30, -1, 0.1)];
        let chances = tree_path_chances(&nodes, &confidence);
        // The root child's conditional 0.5 is calibrated to nearly 1; the
        // child's path chance times its calibrated 0.5, and the second root
        // child's raw 0.1 stays at the belief for its own range.
        assert!(chances[0] > 0.95, "{chances:?}");
        assert!(chances[1] > 0.9 && chances[1] <= chances[0], "{chances:?}");
        assert!(chances[2] > 0.0 && chances[2] <= chances[1], "{chances:?}");
        // A value that is not a number is no chance, and the order holds.
        let bad = [node(10, -1, f32::NAN), node(20, -1, 0.5)];
        let chances = tree_path_chances(&bad, &confidence);
        assert_eq!(chances[0], 0.0);
        assert_eq!(chances[1], 0.0);
    }
}
