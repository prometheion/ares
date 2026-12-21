//! The selected drafts of a tree window as one segment of the step record:
//! the newest token's row first, then one row per selected node in best-first
//! order, with each row's parent and the traversal step word for the
//! recurrent kernels.

use crate::DraftTreeNode;

/// The rows of a selected draft tree, and the tables the kernels read for it.
#[derive(Clone, Debug, Default)]
pub(super) struct TreeLayout {
    /// Per row of the part: the draft node at that row, `None` for the
    /// newest token's row.
    pub row_node: Vec<Option<usize>>,
    /// Per row: the parent row in the segment (`-1` for the newest token).
    pub parents: Vec<i32>,
    /// Per traversal position: `node | restore_slot << 16 | save_slot << 24`
    /// (the traversal order of a depth-first walk over the tree).
    pub steps: Vec<u32>,
    pub total_rows: u32,
    /// Branch state slots this tree traversal needs.
    pub slots: u32,
}

impl TreeLayout {
    /// The rows and tables of `nodes`, best-first and parent before children,
    /// needing at most `capacity` branch state slots. `None` for an empty
    /// tree, bad parents, or a tree needing more slots.
    pub(super) fn build(nodes: &[DraftTreeNode], capacity: u32) -> Option<Self> {
        if nodes.is_empty() {
            return None;
        }
        let mut parents = Vec::with_capacity(nodes.len() + 1);
        parents.push(-1);
        for (i, node) in nodes.iter().enumerate() {
            let parent = node.parent;
            let row = if parent == -1 {
                0
            } else if parent >= 0 && (parent as usize) < i {
                parent + 1
            } else {
                return None;
            };
            parents.push(row);
        }
        let (steps, slots) = tree_schedule(&parents, capacity)?;
        let mut row_node = Vec::with_capacity(nodes.len() + 1);
        row_node.push(None);
        row_node.extend((0..nodes.len()).map(Some));
        let total_rows = row_node.len() as u32;
        Some(Self { row_node, parents, steps, total_rows, slots })
    }

    /// The largest best-first prefix of `nodes` that fits in `max_rows` rows
    /// (the newest token's row included) and `capacity` branch state slots.
    pub(super) fn fit(
        nodes: &[DraftTreeNode],
        max_rows: u32,
        capacity: u32,
    ) -> Option<(Self, usize)> {
        let most = nodes.len().min(max_rows.saturating_sub(1) as usize);
        for taken in (1..=most).rev() {
            if let Some(layout) = Self::build(&nodes[..taken], capacity)
                && layout.total_rows <= max_rows
            {
                return Some((layout, taken));
            }
        }
        None
    }

    /// Rows beyond the window's own newest token row.
    pub(super) fn extra_rows(&self) -> u32 {
        self.total_rows.saturating_sub(1)
    }

    /// The depths of the tree that the model's picks tested when they led down the nodes
    /// `accepted` (indexes into the tree's nodes, each the child of the one before, the first
    /// a child of the newest token's row): the depths of the accepted path, and one more where
    /// its last node (the newest token's row for an empty path) has a child on a row before
    /// `exact` for the model's pick to match or miss. A path that ends at a node with no such
    /// child tested nothing deeper, so the account of the drafter's positions counts no
    /// rejection there (counting the tree's rows instead would, for a tree wider than deep).
    pub(super) fn tested_depths(&self, accepted: &[usize], exact: usize) -> usize {
        let last = accepted.last().map_or(0, |&node| node + 1);
        let child_tested = self
            .parents
            .iter()
            .enumerate()
            .any(|(row, &parent)| row > 0 && row < exact && parent == last as i32);
        accepted.len() + usize::from(child_tested)
    }

    /// The accepted path as the rows of this layout: the newest token's row
    /// first, then each accepted node's row.
    pub(super) fn path_rows(&self, accepted: &[usize], first_row: u32) -> Vec<u32> {
        let mut path = Vec::with_capacity(accepted.len() + 1);
        path.push(first_row);
        path.extend(accepted.iter().map(|&i| first_row + i as u32 + 1));
        path
    }
}

/// The depth-first traversal of a parent array (root row 0, parents before
/// children), with one step word per traversal position and the number of
/// branch state slots the walk needs. `None` for invalid parents or a walk
/// needing more than `capacity` slots.
fn tree_schedule(parents: &[i32], capacity: u32) -> Option<(Vec<u32>, u32)> {
    let n = parents.len();
    if n == 0 || parents[0] != -1 || n > u32::MAX as usize {
        return None;
    }
    let mut children = vec![Vec::new(); n];
    for (i, &p) in parents.iter().enumerate().skip(1) {
        if p < 0 || p as usize >= i {
            return None;
        }
        children[p as usize].push(i as u32);
    }
    struct Frame {
        node: u32,
        restore: u32,
        free_after: bool,
    }
    let mut stack = vec![Frame { node: 0, restore: 0, free_after: false }];
    let mut used = vec![false; capacity as usize];
    let mut max_slots = 0u32;
    let mut out = Vec::with_capacity(n);
    while let Some(frame) = stack.pop() {
        if frame.free_after && frame.restore > 0 {
            used[(frame.restore - 1) as usize] = false;
        }
        let mut save = 0u32;
        let kids = &children[frame.node as usize];
        if kids.len() > 1 {
            let slot = used.iter().position(|used| !used)?;
            used[slot] = true;
            save = slot as u32 + 1;
            max_slots = max_slots.max(save);
        }
        out.push(frame.node | (frame.restore << 16) | (save << 24));
        if kids.is_empty() {
            continue;
        }
        for (k, &child) in kids.iter().enumerate().rev() {
            let first = k == 0;
            let last = k + 1 == kids.len();
            stack.push(Frame {
                node: child,
                restore: if first { 0 } else { save },
                free_after: !first && last,
            });
        }
    }
    Some((out, max_slots))
}

/// The traversal step words of `parents`, for tests and the record writer.
#[cfg(test)]
pub(super) fn steps_of(parents: &[i32]) -> Option<Vec<u32>> {
    tree_schedule(parents, crate::MAX_TREE_BRANCH_SLOTS).map(|(steps, _)| steps)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn node(token: u32, parent: i32, depth: u32) -> DraftTreeNode {
        DraftTreeNode { token, parent, depth, chance: 0.5 }
    }

    #[test]
    fn a_tree_is_one_segment_with_the_newest_token_first_and_parent_rows() {
        // root children A and B, A's child A1 and A1's child A2: rows 0 root,
        // 1 A, 2 A1, 3 B, 4 A2.
        let nodes = [node(10, -1, 1), node(20, 0, 2), node(30, -1, 1), node(40, 1, 3)];
        let layout = TreeLayout::build(&nodes, 8).expect("a tree");
        assert_eq!(layout.total_rows, 5);
        assert_eq!(layout.row_node, [None, Some(0), Some(1), Some(2), Some(3)]);
        assert_eq!(layout.parents, [-1, 0, 1, 0, 2]);
        assert_eq!(layout.path_rows(&[0, 1, 3], 100), vec![100, 101, 102, 104]);
        // DFS visits root, A, A1, A2, B, so B restores the root's saved state.
        let steps = steps_of(&layout.parents).unwrap();
        let nodes_of = |steps: &[u32]| -> Vec<u32> { steps.iter().map(|s| s & 0xffff).collect() };
        assert_eq!(nodes_of(&steps), vec![0, 1, 2, 4, 3]);
        assert!(steps[0] & (0xff << 24) != 0, "root saves its state for B");
        assert!(steps[4] & (0xff << 16) != 0, "B restores the root's state");
        assert_eq!(layout.extra_rows(), 4);
    }

    #[test]
    fn a_chain_has_one_step_per_row_and_a_bad_parent_refuses_the_tree() {
        let chain = [node(1, -1, 1), node(2, 0, 2), node(3, 1, 3)];
        let layout = TreeLayout::build(&chain, 8).expect("a chain");
        assert_eq!(layout.total_rows, 4);
        assert_eq!(layout.parents, [-1, 0, 1, 2]);
        assert_eq!(steps_of(&layout.parents).unwrap(), vec![0, 1, 2, 3]);
        assert_eq!(layout.path_rows(&[0, 1, 2], 0), vec![0, 1, 2, 3]);
        assert!(TreeLayout::build(&[], 8).is_none());
        assert!(TreeLayout::build(&[node(1, -1, 1), node(2, 5, 2)], 8).is_none());
        assert!(TreeLayout::build(&[node(1, -2, 1)], 8).is_none());
    }

    #[test]
    fn a_tree_with_two_branching_levels_keeps_and_restores_its_slots() {
        // root children 1, 2, 3; 1's children 4, 5; 2's child 6.
        let parents = [-1, 0, 0, 0, 1, 1, 2];
        let steps = steps_of(&parents).unwrap();
        let nodes: Vec<u32> = steps.iter().map(|s| s & 0xffff).collect();
        assert_eq!(nodes, vec![0, 1, 4, 5, 2, 6, 3]);
        let restore: Vec<u32> = steps.iter().map(|s| (s >> 16) & 0xff).collect();
        let save: Vec<u32> = steps.iter().map(|s| (s >> 24) & 0xff).collect();
        // Root saves slot 1; node 1 saves slot 2 for its second child; the
        // root's other children restore slot 1.
        assert_eq!(restore, vec![0, 0, 0, 2, 1, 0, 1]);
        assert_eq!(save, vec![1, 2, 0, 0, 0, 0, 0]);
    }

    #[test]
    fn a_path_tests_the_depths_it_reached_and_one_more_only_below_a_node_with_children() {
        // Four depth-1 siblings A, B, C, D (rows 1 to 4); only A has a child (row 5).
        let nodes = [node(1, -1, 1), node(2, -1, 1), node(3, -1, 1), node(4, -1, 1), node(5, 0, 2)];
        let layout = TreeLayout::build(&nodes, 8).expect("a tree");
        assert_eq!(layout.total_rows, 6);
        let all = layout.total_rows as usize;
        // The model picks none of the siblings: depth 1 was tested and missed.
        assert_eq!(layout.tested_depths(&[], all), 1);
        // It picks A, which has a child: depth 2 was tested too.
        assert_eq!(layout.tested_depths(&[0], all), 2);
        // It picks B, which has none: nothing at depth 2 was drafted, so none was tested
        // (counting the five nodes of the tree would say two).
        assert_eq!(layout.tested_depths(&[1], all), 1);
        // A and then its child: the path is the whole depth of the tree.
        assert_eq!(layout.tested_depths(&[0, 4], all), 2);
        // Rows from `exact` on carry no pick that counts: A's child sits on row 5, so a path
        // that ends at A tested nothing below it, and the siblings (rows 1 to 4) tested depth 1.
        assert_eq!(layout.tested_depths(&[0], 5), 1);
        assert_eq!(layout.tested_depths(&[], 5), 1);
        // No row after the newest token's is exact: nothing was tested.
        assert_eq!(layout.tested_depths(&[], 1), 0);
    }

    #[test]
    fn a_tree_finds_the_largest_prefix_that_fits_its_rows_and_slots() {
        // root's children 10, 20, 30; 10's children 40, 50. Two branching
        // levels, and a prefix of the first two needs one slot.
        let nodes =
            [node(10, -1, 1), node(20, -1, 1), node(30, -1, 1), node(40, 0, 2), node(50, 0, 2)];
        assert_eq!(TreeLayout::fit(&nodes, 4, 8).map(|(l, n)| (l.total_rows, n)), Some((4, 3)));
        assert_eq!(TreeLayout::fit(&nodes, 6, 8).map(|(l, n)| (l.total_rows, n)), Some((6, 5)));
        // With one branch slot the tree keeps one child of 10 but not the
        // second branching level.
        assert_eq!(TreeLayout::fit(&nodes, 6, 1).map(|(l, n)| (l.total_rows, n)), Some((5, 4)));
        assert!(TreeLayout::fit(&nodes, 1, 8).is_none());
        // A tree with no branching needs no slot.
        let chain = [node(1, -1, 1), node(2, 0, 2), node(3, 1, 3)];
        assert_eq!(TreeLayout::fit(&chain, 4, 0).map(|(l, n)| (l.total_rows, n)), Some((4, 3)));
    }
}
