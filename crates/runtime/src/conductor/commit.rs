//! What a step came to: the picks of every row taken, the drafts that were
//! accepted, the prompt cache told, and the text sent.

use super::*;

impl Conductor {
    /// Gives every sequence of the step that is back what the model's expert counts grew by
    /// over the step, from `before` (read before it, or before its drafters' step): the step's
    /// experts serve all of its rows, so each of its requests counts them all (#310). Read
    /// around the step, not from the step before: what runs between steps (a warm-up, a
    /// measurement of prices, the tiers' fill, which drops what the store counted) is no
    /// request's. Before the commit, which ends the requests whose last step this was.
    pub(super) fn count_experts(&mut self, before: Option<ares_api::ExpertCounts>) {
        let (Some(before), Some(now)) = (before, self.model.expert_counts()) else { return };
        let step = now.since(&before);
        for (i, part) in self.parts.iter().enumerate() {
            if self.parts[..i].iter().any(|p| p.slot == part.slot) {
                continue;
            }
            if let Some(a) = self.slots[part.slot as usize].as_mut() {
                *a.experts.get_or_insert_default() += step;
            }
        }
    }

    /// Accepts or rejects what the devices brought back, sequence by
    /// sequence. The picks of a sequence in `faulted` are passed over: its
    /// request ends after the commit ([`Conductor::end_faulted`]).
    pub(super) fn commit(&mut self, faulted: &[SequenceFault]) {
        let mut cursor = 0usize;
        // The scores of the step, in the order the record named them: the
        // labels of the forks whose last row ran.
        let mut score_at = 0usize;
        let mut reads: Vec<(RequestId, usize, Vec<f32>)> = Vec::new();
        let mut row0 = 0u32;
        self.commits.clear();
        self.round_tokens = 0;
        for part in &self.parts {
            let first_row = row0;
            row0 += part.rows;
            let a = self.slots[part.slot as usize].as_mut().expect("running");
            if faulted.iter().any(|f| f.slot == part.slot) {
                // Its picks are passed over, and nothing of it goes into the cache. A window
                // with drafts is committed with its newest token's row alone: the devices
                // expect an outcome for every such window of the step before.
                match part.kind {
                    PartKind::Prefill { completes: true } => {
                        cursor += 1;
                        if let Role::Fork { labels, .. } = &a.role {
                            score_at += labels.len();
                        }
                    }
                    PartKind::Prefill { completes: false } => {}
                    PartKind::Window => {
                        cursor += part.rows as usize;
                        if let Some(layout) = a.tree_layout.clone() {
                            self.commits.push(Commit {
                                row0: first_row,
                                rows: layout.total_rows,
                                slot: part.slot,
                                accepted: 1,
                                position: part.from as u32,
                                tree: true,
                                path: layout.path_rows(&[], first_row),
                            });
                        } else if part.rows > 1 {
                            let commit = Commit {
                                row0: first_row,
                                rows: part.rows,
                                slot: part.slot,
                                accepted: 1,
                                position: part.from as u32,
                                tree: false,
                                path: Vec::new(),
                            };
                            self.commits.push(commit);
                        }
                    }
                }
                continue;
            }
            let before = a.completion;
            // Where the recurrent state is after the rows.
            let mut reached = part.from + u64::from(part.rows);
            match part.kind {
                PartKind::Prefill { completes } => {
                    if part.replay {
                        a.replay_left -= part.rows;
                        a.replayed += part.rows;
                    } else {
                        a.computed += part.rows;
                    }
                    // The rows that ran are certain: their tokens are text
                    // now, for every sequence to draft from. A request that
                    // came back computes rows whose tokens are there already.
                    for at in a.drafter.len()..a.cells.len() as usize {
                        a.drafter.push(&mut self.corpus, a.tokens[at]);
                    }
                    if completes {
                        match &a.role {
                            // A part of a decision reads its prompt and ends:
                            // the parent with its state in the cache, a fork
                            // with the logits of its labels.
                            Role::Parent { .. } => {
                                cursor += 1;
                                a.finished = Some(FinishReason::Stop);
                            }
                            Role::Fork { decision, question, labels } => {
                                cursor += 1;
                                let end = (score_at + labels.len()).min(self.output.scores.len());
                                reads.push((
                                    *decision,
                                    *question,
                                    self.output.scores[score_at.min(end)..end].to_vec(),
                                ));
                                score_at += labels.len();
                                a.finished = Some(FinishReason::Stop);
                            }
                            Role::Request => {
                                let pick = self.output.picks[cursor];
                                let probs =
                                    self.output.logprobs.get(cursor..=cursor).unwrap_or(&[]);
                                a.sampler.picked(&[pick], probs);
                                cursor += 1;
                                a.accept(
                                    &*self.model,
                                    &self.spec,
                                    self.context_length,
                                    &mut self.corpus,
                                    &[pick.token],
                                );
                            }
                        }
                    }
                }
                PartKind::Window => {
                    let picks = &self.output.picks[cursor..cursor + part.rows as usize];
                    let probs_at = cursor;
                    cursor += part.rows as usize;
                    if let Some(layout) = a.tree_layout.clone() {
                        let nodes = a.tree_nodes.clone();
                        let n = nodes.len();
                        let root_id = n;
                        // A row the model left without what it would have
                        // waited for, and every row of the segment after it,
                        // has no pick that counts: the rows before it stay
                        // exact. No child below such a row is accepted.
                        let exact = self
                            .output
                            .inexact
                            .iter()
                            .find(|row| (first_row..first_row + part.rows).contains(row))
                            .map_or(part.rows, |row| row - first_row)
                            as usize;
                        if exact < part.rows as usize {
                            self.stats.counters.windows_left += 1;
                        }
                        self.stats.counters.tree_windows += 1;
                        let mut pick_of: Vec<Option<crate::exec::Pick>> = vec![None; n + 1];
                        let mut row_of = vec![0u32; n + 1];
                        for (r, node) in layout.row_node.iter().enumerate() {
                            if r >= picks.len() {
                                break;
                            }
                            let key = node.unwrap_or(root_id);
                            if pick_of[key].is_none() {
                                pick_of[key] = Some(picks[r]);
                                row_of[key] = r as u32;
                            }
                        }
                        let mut accepted_nodes: Vec<usize> = Vec::new();
                        let mut cur = root_id;
                        while let Some(pick) = pick_of[cur] {
                            let child = (0..n).find(|&i| {
                                let parent = nodes[i].parent;
                                let parent = if parent < 0 { root_id } else { parent as usize };
                                parent == cur
                                    && nodes[i].token == pick.token
                                    && (row_of[i] as usize) < exact
                            });
                            let Some(child) = child else { break };
                            accepted_nodes.push(child);
                            cur = child;
                            if accepted_nodes.len() > n {
                                break;
                            }
                        }
                        let mut path_picks: Vec<crate::exec::Pick> =
                            Vec::with_capacity(accepted_nodes.len() + 1);
                        let mut path_probs: Vec<ares_sampler::LogprobOut> =
                            Vec::with_capacity(accepted_nodes.len() + 1);
                        let mut parent_slot = root_id;
                        for &child in &accepted_nodes {
                            if let Some(pick) = pick_of[parent_slot] {
                                path_picks.push(pick);
                                if let Some(lp) = self
                                    .output
                                    .logprobs
                                    .get(probs_at + row_of[parent_slot] as usize)
                                {
                                    path_probs.push(*lp);
                                }
                            }
                            parent_slot = child;
                        }
                        if let Some(pick) = pick_of[parent_slot] {
                            path_picks.push(pick);
                            if let Some(lp) =
                                self.output.logprobs.get(probs_at + row_of[parent_slot] as usize)
                            {
                                path_probs.push(*lp);
                            }
                        }
                        self.scratch_tokens.clear();
                        self.scratch_tokens.extend(path_picks.iter().map(|p| p.token));
                        a.sampler.picked(&path_picks, &path_probs);
                        a.accept(
                            &*self.model,
                            &self.spec,
                            self.context_length,
                            &mut self.corpus,
                            &self.scratch_tokens,
                        );
                        let consumed = (a.completion - before) as usize;
                        let prefix_len = consumed.saturating_sub(1).min(accepted_nodes.len());
                        let accepted_path = &accepted_nodes[..prefix_len];
                        if accepted_path.iter().enumerate().any(|(t, &node)| node != t) {
                            self.stats.counters.tree_branches += 1;
                        }
                        let path = layout.path_rows(accepted_path, first_row);
                        self.commits.push(Commit {
                            row0: first_row,
                            rows: layout.total_rows,
                            slot: part.slot,
                            accepted: consumed as u32,
                            position: part.from as u32,
                            tree: true,
                            path,
                        });
                        // The depths the window tested, as the account of the drafter's
                        // positions counts them: no rejection where no draft was tested.
                        let tested = layout.tested_depths(accepted_path, exact);
                        if let Some(d) = a.model_drafter {
                            let tested = tested.min(self.config.window_rows as usize);
                            a.model_acceptance[d].observe(tested, prefix_len.min(tested));
                            self.drafting.engines[d].observe(tested, prefix_len.min(tested));
                            // Each verified child of an accepted path node is
                            // a draft tested at its conditional probability,
                            // as a chain's link is: count it and teach the
                            // drafter's calibrated chance.
                            let on_path: Vec<bool> = {
                                let mut mark = vec![false; n];
                                for &node in &accepted_nodes {
                                    if let Some(slot) = mark.get_mut(node) {
                                        *slot = true;
                                    }
                                }
                                mark
                            };
                            let counters = &mut self.stats.counters;
                            for (i, node) in nodes.iter().enumerate() {
                                let parent = node.parent;
                                let parent_on_path =
                                    parent < 0 || (parent as usize) < n && on_path[parent as usize];
                                let parent_path = if parent >= 0 && (parent as usize) < n {
                                    sanitize_chance(nodes[parent as usize].chance)
                                } else {
                                    1.0
                                };
                                let path = sanitize_chance(node.chance);
                                let cond = if parent_path > 0.0 {
                                    (path / parent_path).clamp(0.0, 1.0)
                                } else {
                                    0.0
                                };
                                if !parent_on_path || row_of[i] as usize >= exact {
                                    continue;
                                }
                                let hit = on_path[i];
                                self.drafting.confidences[d].observe(cond as f32, hit);
                                let bin = ares_sched::Confidence::bin(cond as f32);
                                counters.model_tested_by_p[bin] += 1;
                                counters.model_accepted_by_p[bin] += u64::from(hit);
                            }
                        }
                        let source = a.model_drafter.map_or(0, |d| self.drafters[d].kind.source());
                        a.drafts.proposed += n as u32;
                        a.drafts.accepted += prefix_len as u32;
                        a.drafts.windows += 1;
                        let counters = &mut self.stats.counters;
                        counters.draft_lengths[source][n.min(DRAFT_POSITIONS)] += 1;
                        counters.drafts_accepted += prefix_len as u64;
                        counters.drafts_rejected += (n.saturating_sub(prefix_len)) as u64;
                        a.drafts.count_window(source, tested, prefix_len);
                        for i in 0..tested {
                            let at = i.min(counters.drafts_tested_at[source].len() - 1);
                            counters.drafts_tested_at[source][at] += 1;
                            counters.drafts_accepted_at[source][at] += u64::from(i < prefix_len);
                        }
                        if !a.ngram.is_empty() {
                            let known = a.ngram.len().min(self.scratch_tokens.len());
                            let right = (0..known)
                                .take_while(|&i| self.scratch_tokens[i] == a.ngram[i])
                                .count();
                            a.drafter.observe(&mut self.corpus, known, right);
                        }
                        let keep = a.cells.len() - u64::from(part.rows) + consumed as u64;
                        a.cells.truncate(&mut self.pool, keep);
                        reached = part.from + consumed as u64;
                    } else {
                        // Draft `i` is accepted when it equals what the model
                        // picked after the row before it, and only if all the
                        // drafts before it were.
                        // Every draft of the window is known: an n-gram draft's, and of
                        // the model's own those its chain made that the round
                        // took. Their rows carry the masks the drafts before them
                        // make, so every pick is the request's.
                        let drafts = part.rows as usize - 1;
                        // A row the model left without what it would have waited
                        // for, and every row of the window after it, has no pick
                        // that counts: the rows before it test the drafts, and the
                        // last of them gives the token after the accepted ones.
                        let exact = self
                            .output
                            .inexact
                            .iter()
                            .find(|row| (first_row + 1..first_row + part.rows).contains(row))
                            .map_or(part.rows, |row| row - first_row)
                            as usize;
                        if exact < part.rows as usize {
                            self.stats.counters.windows_left += 1;
                        }
                        let made = drafts.min(a.draft.len()).min(exact);
                        let probs: &[f32] =
                            if a.model_drafter.is_some() { &a.model_probs } else { &[] };
                        let right = (0..made).take_while(|&i| picks[i].token == a.draft[i]).count();
                        let accepted = right.min(exact - 1);
                        if drafts > 0 {
                            let source =
                                a.model_drafter.map_or(0, |d| self.drafters[d].kind.source());
                            if let Some(d) = a.model_drafter {
                                // A draft after the first rejected one was not
                                // tested.
                                let tested = made.min(right + 1);
                                a.model_acceptance[d].observe(tested, right.min(tested));
                                self.drafting.engines[d].observe(tested, right.min(tested));
                                // What its probability said of each draft that
                                // was tested.
                                let counters = &mut self.stats.counters;
                                for (i, p) in probs.iter().enumerate().take(tested) {
                                    if i > right {
                                        break;
                                    }
                                    self.drafting.confidences[d].observe(*p, i < right);
                                    let bin = ares_sched::Confidence::bin(*p);
                                    counters.model_tested_by_p[bin] += 1;
                                    counters.model_accepted_by_p[bin] += u64::from(i < right);
                                }
                            } else {
                                // The corpus learns what matches like this one
                                // are worth.
                                a.drafter.observe(&mut self.corpus, made, right);
                            }
                            // The request's own, counted as the engine's totals are:
                            // the rows of drafts its windows carried.
                            a.drafts.proposed += drafts as u32;
                            a.drafts.accepted += accepted as u32;
                            a.drafts.windows += 1;
                            let counters = &mut self.stats.counters;
                            counters.draft_lengths[source][made.min(DRAFT_POSITIONS)] += 1;
                            counters.drafts_accepted += accepted as u64;
                            counters.drafts_rejected += (made - accepted) as u64;
                            // Positions up to the first rejected one were tested;
                            // a draft no exact row tested was no draft.
                            a.drafts.count_window(source, made.min(right + 1), right);
                            for i in 0..made.min(right + 1) {
                                let at = i.min(counters.drafts_tested_at[source].len() - 1);
                                counters.drafts_tested_at[source][at] += 1;
                                counters.drafts_accepted_at[source][at] += u64::from(i < right);
                            }
                        }
                        // A proposal of the n-gram drafter that was not taken (the model's
                        // drafts were, or none) learns from the tokens that are now
                        // known: the first of them is known in every window.
                        if (a.model_drafter.is_some() || drafts == 0) && !a.ngram.is_empty() {
                            let known = a.ngram.len().min(accepted + 1);
                            let right =
                                (0..known).take_while(|&i| picks[i].token == a.ngram[i]).count();
                            a.drafter.observe(&mut self.corpus, known, right);
                        }
                        self.scratch_tokens.clear();
                        self.scratch_tokens.extend(picks[..=accepted].iter().map(|p| p.token));
                        let probs = self
                            .output
                            .logprobs
                            .get(probs_at..probs_at + accepted + 1)
                            .unwrap_or(&[]);
                        a.sampler.picked(&picks[..=accepted], probs);
                        a.accept(
                            &*self.model,
                            &self.spec,
                            self.context_length,
                            &mut self.corpus,
                            &self.scratch_tokens,
                        );
                        // A request that ends inside the accepted rows keeps
                        // those that came before its end: its state and its cells
                        // stop there.
                        let consumed = (a.completion - before) as usize;
                        // The devices commit the newest token's row and the
                        // accepted drafts to recurrent state with the next step.
                        if drafts > 0 {
                            self.commits.push(Commit {
                                row0: first_row,
                                rows: part.rows,
                                slot: part.slot,
                                accepted: consumed as u32,
                                position: part.from as u32,
                                tree: false,
                                path: Vec::new(),
                            });
                        }
                        // The newest token's row and the accepted drafts keep
                        // their cells; the rejected rows are cut from the table.
                        let keep = a.cells.len() - u64::from(part.rows) + consumed as u64;
                        a.cells.truncate(&mut self.pool, keep);
                        reached = part.from + consumed as u64;
                    }
                }
            }
            let produced = a.completion - before;
            if let PartKind::Window = part.kind {
                self.round_tokens += produced;
            }
            if produced > 0 {
                self.stats.counters.tokens += u64::from(produced);
                self.admission.generated(a.seq, produced);
            }
            // The cache: the pages that are full now enter the index, and a
            // checkpoint is taken where the rows ended on a position that is
            // due one (the rows were cut to end there).
            if let Some(cache) = self.cache.as_mut().filter(|_| a.enters_cache()) {
                let settled = a.cells.len();
                cache.index.publish(
                    &mut self.pool,
                    &mut a.cells,
                    &mut a.chain,
                    &a.names,
                    settled,
                    Priority::NORMAL,
                );
                cache.note(a.owner, &a.chain, settled, false);
                // The checkpoints the model saved inside the rows, in the order of their
                // positions, then the one at their end. A save inside that was due and
                // found no place is passed over (the later ones are named all the same).
                let cells = u64::from(self.pool.cells_per_page());
                for &(slot, at) in &self.inner_due {
                    let found = |save: &crate::InnerSave| {
                        save.slot == slot && u64::from(save.position) == at
                    };
                    if slot == part.slot && at < reached && !self.inner.iter().any(found) {
                        cache.no_place(a.chain.hashes()[(at / cells) as usize - 1]);
                    }
                }
                let mut k = 0;
                while k < self.inner.len() {
                    let save = self.inner[k];
                    let at = u64::from(save.position);
                    if save.slot != part.slot || at <= part.from || at >= reached {
                        k += 1;
                        continue;
                    }
                    self.inner.remove(k);
                    let page = (at / cells) as usize;
                    let root = cache.at_root(&a.boundaries, at);
                    let hash = a.chain.hashes()[page - 1];
                    let incoming = cache.incoming(a.owner, a.prompt_len, &a.boundaries, at);
                    let saved = cache.attach(save.place, hash, a.owner, root, incoming);
                    self.stats.counters.checkpoints_saved += u64::from(saved.taken);
                    self.stats.counters.checkpoints_dropped += u64::from(saved.dropped);
                    a.checkpoint_at = at;
                }
                let (mut last, mut from) = (a.checkpoint_at, part.from.max(a.checkpoint_at));
                while let Some(at) = cache.capture(a.prompt_len, &a.boundaries, last, from, reached)
                {
                    if at < reached {
                        // Due inside the rows: a save planned there that found no place is
                        // passed over, and what is due after it counts from it, as in the
                        // plan; anything else ends the search, as a step that was not
                        // cut there takes no checkpoint at its end.
                        if !self.inner_due.contains(&(part.slot, at)) {
                            break;
                        }
                        (last, from) = (at, at);
                        continue;
                    }
                    let page = (at / cells) as usize;
                    let root = cache.at_root(&a.boundaries, at);
                    let hash = if at.is_multiple_of(cells) {
                        a.chain.hashes()[page - 1]
                    } else if self.pool.is_cached(a.cells.pages()[page]) {
                        // The cells come from a page the index holds (a longer text's,
                        // replayed): one page is one entry or one tail of the index,
                        // so the state is not kept here.
                        break;
                    } else {
                        // The anchor inside a page (the end of the last message): the
                        // cells after the page boundary become a tail, which the state
                        // hangs on (as at the request's end, `keep`). The sequence
                        // writes on in a copy of the page; a lookup that goes on
                        // through that page finds the state (`PrefixMatch::inside`).
                        let prior = a.chain.before(page);
                        let rest = &a.names[page * cells as usize..at as usize];
                        let shared = a.cells.pages()[page];
                        if let Some(evicted) = cache.index.insert_tail(
                            &mut self.pool,
                            prior,
                            rest,
                            shared,
                            Priority::NORMAL,
                        ) {
                            let gone = cache.forget(evicted);
                            self.stats.counters.checkpoints_dropped += u64::from(gone);
                        }
                        PrefixIndex::tail_hash(prior, rest)
                    };
                    let incoming = cache.incoming(a.owner, a.prompt_len, &a.boundaries, at);
                    let saved = cache.save_as(part.slot, hash, a.owner, root, incoming);
                    self.stats.counters.checkpoints_saved += u64::from(saved.taken);
                    self.stats.counters.checkpoints_dropped += u64::from(saved.dropped);
                    // The spacing of later checkpoints counts from the page
                    // boundary at or before it, as from an anchor on a page.
                    a.checkpoint_at = at / cells * cells;
                    break;
                }
            }
        }
        // A place taken for a checkpoint inside the rows that the commit did not name.
        let left = std::mem::take(&mut self.inner);
        self.release_inner(left);
        for (decision, question, logits) in reads {
            self.fork_read(decision, question, &logits);
        }
    }

    /// Sends the text of the step to the sinks, ends the requests that are
    /// done and the ones whose sink gave up.
    pub(super) fn deliver(&mut self) {
        let limit = self.request_limit();
        for i in 0..self.parts.len() {
            let (slot, seq) = (self.parts[i].slot, self.parts[i].seq);
            // A part of a decision that ended with its decision, earlier in
            // this loop, has left its slot.
            let Some(a) = self.slots[slot as usize].as_mut().filter(|a| a.seq == seq) else {
                continue;
            };
            // A rule that failed in the middle of the reply: the picks of
            // this step were made without it, and the text is not sent.
            if let Some(message) = a.sampler.failure() {
                a.emitted.clear();
                let _ = a.sink.send(Event::Error(EngineError::Internal(message)));
                self.retire(slot, FinishReason::Cancelled);
                continue;
            }
            // How far the prompt has got comes first: the step that ends it
            // reports it whole before its first text.
            let mut listening = match self.parts[i].kind {
                PartKind::Prefill { .. } => a.report_progress(0.0),
                _ => true,
            };
            // Then how many tokens the reply has, before its text.
            listening = listening && a.report_generated();
            // The probabilities of the tokens whose text goes out now go out
            // first (a token that prints nothing goes out with the text
            // before it).
            if listening && a.sampler.wants_probs() {
                let probs = a.sampler.text_sent(a.emitted.len());
                if !probs.is_empty() {
                    listening = a.sink.send(Event::Logprobs(probs));
                }
            }
            if listening && !a.emitted.is_empty() {
                listening = a.sink.send(Event::Text(std::mem::take(&mut a.emitted)));
            }
            match a.finished {
                Some(finish) => {
                    if listening {
                        a.sink.send(Event::Done { finish, usage: a.usage(limit) });
                    }
                    self.retire(slot, finish);
                }
                // The sink refused: nobody wants the rest.
                None if !listening => self.retire(slot, FinishReason::Cancelled),
                None => {}
            }
        }
    }
}

/// A chance clamped to [0, 1]; an undefined one is no chance.
fn sanitize_chance(chance: f32) -> f64 {
    let chance = f64::from(chance);
    if chance.is_nan() { 0.0 } else { chance.clamp(0.0, 1.0) }
}
