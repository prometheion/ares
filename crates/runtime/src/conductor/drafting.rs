//! What a round asks for: the pieces of prompt and the windows, with the
//! drafts each verifies (the policy is `ares_sched::Drafting`); the step that
//! only drafts, and the drafts of it that the round verifies.

use super::*;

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
            a.ngram_tree_costs.clear();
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
                    a.ngram_tree_chances.extend(
                        a.ngram_tree.iter().map(|node| f64::from(node.chance.clamp(0.0, 1.0))),
                    );
                    a.ngram_tree_parents.clear();
                    a.ngram_tree_parents.extend(a.ngram_tree.iter().map(|node| node.parent));
                    a.ngram_tree_costs.clear();
                    a.ngram_tree_costs.extend(super::tree::row_costs(&a.ngram_tree));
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
            let ngram_offer = if !a.ngram_tree_chances.is_empty() {
                Some(Offer::tree_with_costs(
                    NGRAM,
                    &a.ngram_tree_chances,
                    &a.ngram_tree_parents,
                    &a.ngram_tree_costs,
                ))
            } else if !a.ngram_chances.is_empty() {
                Some(Offer {
                    drafter: NGRAM,
                    chances: &a.ngram_chances,
                    parents: None,
                    costs: None,
                })
            } else {
                None
            };
            if ngram_offer.is_none() && a.offered.iter().all(Vec::is_empty) {
                continue;
            }
            offers.push(
                ngram_offer
                    .into_iter()
                    .chain(a.offered.iter().enumerate().map(|(d, chances)| Offer {
                        drafter: d + 1,
                        chances,
                        parents: None,
                        costs: None,
                    }))
                    .collect(),
            );
            asking.push(slot);
        }
        let wishes: Vec<Wish<'_>> = asking
            .iter()
            .zip(&offers)
            .map(|(slot, offers)| {
                let a = self.slots[*slot].as_ref().expect("asked");
                Wish { reads: a.cells.len().min(span), offers }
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
        let mut extras: Vec<(usize, usize, bool)> = Vec::with_capacity(asking.len());
        for (slot, choice) in asking.iter().zip(choices) {
            let a = self.slots[*slot].as_mut().expect("asked");
            let Choice { drafter, drafts } = choice;
            let drafts = drafts as usize;
            let mut extra_rows = drafts;
            let mut tree_room = false;
            match drafter {
                Some(NGRAM) if !a.ngram_tree.is_empty() => {
                    let taken = drafts.min(a.ngram_tree.len());
                    if taken == 0 {
                        extra_rows = 0;
                    } else if let Some(layout) = TreeLayout::build(&a.ngram_tree[..taken]) {
                        let nodes = a.ngram_tree[..taken].to_vec();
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
                    a.ngram_tree_costs.clear();
                    a.draft.clear();
                    a.model_drafter = None;
                    a.draft_links = None;
                }
                Some(NGRAM) => {
                    a.draft.extend_from_slice(&a.ngram[..drafts]);
                    a.ngram_tree.clear();
                    a.ngram_tree_chances.clear();
                    a.ngram_tree_parents.clear();
                    a.ngram_tree_costs.clear();
                    a.model_drafter = None;
                    a.draft_links = None;
                }
                Some(id) => {
                    let d = id - 1;
                    a.model_drafter = Some(d);
                    a.draft_links = Some(drafts as u32);
                    a.tree_nodes.clear();
                    a.tree_layout = None;
                    a.ngram_tree.clear();
                    a.ngram_tree_chances.clear();
                    a.ngram_tree_parents.clear();
                    a.ngram_tree_costs.clear();
                    asked[d] = true;
                    a.draft.resize(drafts, 0);
                    a.model_chances.clear();
                    a.model_chances.extend_from_slice(&a.offered[d]);
                    // The first link is the window's reason: it has no bar.
                    a.model_needs.clear();
                    a.model_needs.push(0.0);
                    let needs = &self.drafting.needs[d];
                    // A chain that is measured ends at no bar.
                    let bar = |need: &f32| if self.measured.is_some() { 0.0 } else { *need };
                    a.model_needs.extend(needs.iter().take(drafts.saturating_sub(1)).map(bar));
                    tree_room =
                        matches!(self.drafters[d].kind, DrafterKind::Dflash | DrafterKind::Mtp);
                }
                None => {
                    a.tree_nodes.clear();
                    a.tree_layout = None;
                    a.ngram_tree.clear();
                    a.ngram_tree_chances.clear();
                    a.ngram_tree_parents.clear();
                    a.ngram_tree_costs.clear();
                    a.model_drafter = None;
                    a.draft_links = None;
                }
            }
            for (d, chances) in a.offered.iter().enumerate() {
                if a.model_drafter != Some(d) && !chances.is_empty() {
                    a.model_acceptance[d].fade(UNASKED_SEQUENCE);
                }
            }
            extras.push((*slot, extra_rows, tree_room));
        }
        // Room the step's draft rows did not take is lent to the model
        // drafters that can offer a tree: the grades of its branches cost
        // verification rows of their own, and the round after the draft pass
        // decides how many to verify once the tree is known.
        let used: usize = extras.iter().map(|(_, rows, _)| *rows).sum();
        let mut room = (spare_rows as usize).saturating_sub(used);
        for (slot, rows, tree_room) in extras.iter_mut() {
            let a = self.slots[*slot].as_ref().expect("asked");
            if *tree_room && room > 0 {
                let grant = (a.draft_cap as usize).saturating_sub(*rows).min(room);
                *rows += grant;
                room -= grant;
            }
        }
        for (slot, extra_rows, _) in extras {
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
            let within = self
                .model
                .attention_tree_rows()
                .is_none_or(|limit| part.from + u64::from(part.rows) <= u64::from(limit));
            let tree = within
                && matches!(self.drafters[d].kind, DrafterKind::Dflash | DrafterKind::Mtp)
                && self.output.draft_tree.len() >= end
                && self.output.draft_tree.get(at).is_some_and(|n| n.parent != -2);
            let made = if tree {
                let mut nodes = Vec::new();
                for &node in &self.output.draft_tree[at..end] {
                    if node.parent == -2 {
                        break;
                    }
                    if node.parent < -1 || (node.parent >= 0 && node.parent as usize >= nodes.len())
                    {
                        break;
                    }
                    nodes.push(node);
                }
                if !nodes.is_empty() {
                    let made = nodes.len();
                    let chain_made = drafts.iter().take_while(|draft| **draft != u32::MAX).count();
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
                    longest[d] = longest[d].max(made);
                    let counters = &mut self.stats.counters;
                    counters.model_links_asked += asked as u64;
                    counters.model_links_cut += (asked - made) as u64;
                    continue;
                }
                return Err("the drafter made an empty tree".into());
            } else {
                a.tree_nodes.clear();
                drafts.iter().take_while(|draft| **draft != u32::MAX).count()
            };
            if !tree {
                a.draft.clear();
                a.draft.extend_from_slice(&drafts[..made]);
                a.model_probs.clear();
                if reports {
                    a.model_probs.extend_from_slice(&self.output.draft_probs[at..at + made]);
                }
            }
            at = end;
            longest[d] = longest[d].max(made);
            let counters = &mut self.stats.counters;
            counters.model_links_asked += asked as u64;
            counters.model_links_cut += (asked - made) as u64;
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

    /// How many drafts of each chain of the model's own drafter the round
    /// verifies, now that they are made: each draft is worth the chance that
    /// it and the ones before it are accepted, read from the probability the
    /// drafter gave it ([`ares_sched::Confidence`]; by its position where the
    /// drafter says nothing), and the round takes as many as raise its rate
    /// ([`ares_sched::choose`], with the chains paid for). The rows of the
    /// drafts it does not take leave the step, and their cells the table.
    pub(super) fn verify_lengths(&mut self) {
        let span = u64::from(self.span);
        // The rows of the round that are not such windows are its rows all
        // the same.
        let (mut fixed, mut fixed_cells) = (0u32, 0u64);
        let mut asking: Vec<usize> = Vec::new();
        let mut chances: Vec<Vec<f64>> = Vec::new();
        let mut parents: Vec<Option<Vec<i32>>> = Vec::new();
        let mut costs: Vec<Option<Vec<u32>>> = Vec::new();
        let mut drafters: Vec<usize> = Vec::new();
        for (index, part) in self.parts.iter().enumerate() {
            let a = self.slots[part.slot as usize].as_mut().expect("running");
            let Some(d) = part.model_drafter(a) else {
                fixed += part.rows;
                fixed_cells += load_of(self.span, part.from, part.rows).cells;
                continue;
            };
            if !a.tree_nodes.is_empty() {
                // A tree: the rule drops forbidden nodes and their children; a
                // node is worth its whole path's chance. Only the prefix whose
                // leaf paths fit the window's rows is offered.
                a.sampler.cut_tree(&a.tokens, a.prompt_len as usize, &mut a.tree_nodes);
                let fit = super::tree::fit_nodes(&a.tree_nodes, part.rows);
                let own: Vec<f64> = a
                    .tree_nodes
                    .iter()
                    .take(fit)
                    .map(|n| f64::from(n.chance).clamp(0.0, 1.0))
                    .collect();
                let ps: Vec<i32> = a.tree_nodes.iter().take(fit).map(|n| n.parent).collect();
                let cs: Vec<u32> = super::tree::row_costs(&a.tree_nodes[..fit]);
                parents.push(Some(ps));
                costs.push(Some(cs));
                asking.push(index);
                chances.push(own);
                drafters.push(d + 1);
                continue;
            }
            let mut own = Vec::with_capacity(a.draft.len());
            if a.model_probs.len() == a.draft.len() {
                own.extend(a.model_probs.iter().map(|p| self.drafting.confidences[d].chance(*p)));
            } else {
                a.model_acceptance[d].rates(
                    &self.drafting.engines[d],
                    self.config.draft_prior,
                    a.draft.len(),
                    &mut own,
                );
            }
            // A draft that a rule of the request forbids cannot be picked: it
            // and the ones after it are not verified.
            a.sampler.cut_drafts(&a.tokens, a.prompt_len as usize, &mut a.draft, &mut own);
            a.model_probs.truncate(a.draft.len());
            parents.push(None);
            costs.push(None);
            asking.push(index);
            chances.push(own);
            drafters.push(d + 1);
        }
        let offers: Vec<[Offer<'_>; 1]> = chances
            .iter()
            .zip(&drafters)
            .zip(&parents)
            .zip(&costs)
            .map(|(((own, drafter), parents), costs)| {
                [match (parents, costs) {
                    (Some(p), Some(c)) => Offer::tree_with_costs(*drafter, own, p, c),
                    _ => Offer { drafter: *drafter, chances: own, parents: None, costs: None },
                }]
            })
            .collect();
        let wishes: Vec<Wish<'_>> = asking
            .iter()
            .zip(&offers)
            .map(|(index, offers)| Wish { reads: self.parts[*index].from.min(span), offers })
            .collect();
        let step = |load: Load| {
            self.prices.trial_ms(Load { rows: load.rows + fixed, cells: load.cells + fixed_cells })
        };
        let spare_rows = self.model.draft_rows().saturating_sub(self.parts.len() as u32);
        let choices = self.drafting.shorten(&wishes, &step, spare_rows);
        drop(wishes);
        for (((index, choice), own), parents) in
            asking.into_iter().zip(choices).zip(chances.iter()).zip(parents)
        {
            let part = &mut self.parts[index];
            let a = self.slots[part.slot as usize].as_mut().expect("running");
            let pays = if self.measured.is_some() { usize::MAX } else { choice.drafts as usize };
            if parents.is_some() {
                let old_rows = part.rows as usize;
                let mut taken = pays.min(own.len()).min(a.tree_nodes.len());
                while taken > 0 {
                    if let Some(layout) = TreeLayout::build(&a.tree_nodes[..taken])
                        && layout.total_rows as usize <= old_rows
                    {
                        break;
                    }
                    taken -= 1;
                }
                self.stats.counters.model_drafts_unverified +=
                    a.tree_nodes.len().saturating_sub(taken) as u64;
                a.model_chances.clear();
                a.model_chances.extend(own.iter().take(taken).copied());
                a.model_probs.clear();
                if taken == 0 {
                    a.tree_nodes.clear();
                    a.tree_layout = None;
                    a.draft.clear();
                    part.rows = 1;
                    let keep = a.cells.len() - old_rows as u64 + 1;
                    a.cells.truncate(&mut self.pool, keep);
                    continue;
                }
                let Some(layout) = TreeLayout::build(&a.tree_nodes[..taken]) else {
                    continue;
                };
                a.tree_nodes.truncate(taken);
                a.draft.truncate(taken);
                part.rows = layout.total_rows;
                let keep = a.cells.len() - old_rows as u64 + layout.total_rows as u64;
                a.cells.truncate(&mut self.pool, keep);
                a.tree_layout = Some(layout);
                continue;
            }
            let taken = pays.min(a.draft.len());
            // The chance of each draft the round verifies, for what its row
            // is worth.
            a.model_chances.clear();
            a.model_chances.extend(own.iter().take(taken).copied());
            let old_rows = part.rows as usize;
            let dropped = old_rows - 1 - taken;
            self.stats.counters.model_drafts_unverified += (a.draft.len() - taken) as u64;
            a.draft.truncate(taken);
            a.model_probs.truncate(taken);
            part.rows = 1 + taken as u32;
            let keep = a.cells.len() - dropped as u64;
            a.cells.truncate(&mut self.pool, keep);
        }
    }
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
