//! The selected drafts of a tree window as one segment of the step record:
//! the newest token's row first, then one row per selected node in best-first
//! order, with each row's parent and the traversal step word for the
//! recurrent kernels.

use crate::DraftTreeNode;

/// The most branch state slots a tree traversal can save.
pub(super) const MAX_BRANCH_SLOTS: u32 = 8;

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
}

impl TreeLayout {
    /// The rows and tables of `nodes`, best-first and parent before children.
    /// `None` for an empty tree, bad parents, or a tree needing more than
    /// [`MAX_BRANCH_SLOTS`] saved branch states.
    pub(super) fn build(nodes: &[DraftTreeNode]) -> Option<Self> {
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
        let (steps, slots) = tree_schedule(&parents)?;
        if slots > MAX_BRANCH_SLOTS {
            return None;
        }
        let mut row_node = Vec::with_capacity(nodes.len() + 1);
        row_node.push(None);
        row_node.extend((0..nodes.len()).map(Some));
        let total_rows = row_node.len() as u32;
        Some(Self { row_node, parents, steps, total_rows })
    }

    /// Rows beyond the window's own newest token row.
    pub(super) fn extra_rows(&self) -> u32 {
        self.total_rows.saturating_sub(1)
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
/// branch state slots the walk needs. `None` for invalid parents or more than
/// `MAX_BRANCH_SLOTS` slots.
fn tree_schedule(parents: &[i32]) -> Option<(Vec<u32>, u32)> {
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
    let mut used = [false; MAX_BRANCH_SLOTS as usize];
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

/// Per node of `nodes`, the extra rows needed to verify it with its parents:
/// one row per node, in best-first order.
pub(super) fn row_costs(nodes: &[DraftTreeNode]) -> Vec<u32> {
    (1..=nodes.len() as u32).collect()
}

/// The longest best-first prefix of `nodes` whose rows fit in `rows` rows
/// (the base newest token row included).
pub(super) fn fit_nodes(nodes: &[DraftTreeNode], rows: u32) -> usize {
    nodes.len().min(rows.saturating_sub(1) as usize)
}

/// The traversal step words of `parents`, for tests and the record writer.
#[cfg(test)]
pub(super) fn steps_of(parents: &[i32]) -> Option<Vec<u32>> {
    tree_schedule(parents).map(|(steps, _)| steps)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn node(token: u32, parent: i32, depth: u32) -> DraftTreeNode {
        DraftTreeNode { token, parent, depth, chance: 0.5 }
    }

    #[test]
    fn a_tree_is_one_segment_with_the_newest_token_first_and_parent_rows() {
        // root children A and B, A's child A1: rows 0 root, 1 A, 2 B, 3 A1.
        let nodes = [node(10, -1, 1), node(20, 0, 2), node(30, -1, 1), node(40, 1, 3)];
        let layout = TreeLayout::build(&nodes).expect("a tree");
        assert_eq!(layout.total_rows, 5);
        assert_eq!(layout.row_node, [None, Some(0), Some(1), Some(2), Some(3)]);
        assert_eq!(layout.parents, [-1, 0, 1, 0, 2]);
        assert_eq!(layout.path_rows(&[0, 1, 3], 100), vec![100, 101, 102, 104]);
        // The rows are root, A, A1, B, A1's child; DFS visits root, A, A1,
        // A1's child, B, so B restores the root's saved state.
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
        let layout = TreeLayout::build(&chain).expect("a chain");
        assert_eq!(layout.total_rows, 4);
        assert_eq!(layout.parents, [-1, 0, 1, 2]);
        assert_eq!(steps_of(&layout.parents).unwrap(), vec![0, 1, 2, 3]);
        assert_eq!(layout.path_rows(&[0, 1, 2], 0), vec![0, 1, 2, 3]);
        assert!(TreeLayout::build(&[]).is_none());
        assert!(TreeLayout::build(&[node(1, -1, 1), node(2, 5, 2)]).is_none());
        assert!(TreeLayout::build(&[node(1, -2, 1)]).is_none());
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
    fn a_tree_row_costs_one_row_per_node() {
        let nodes = [node(10, -1, 1), node(20, 0, 2), node(30, -1, 1)];
        assert_eq!(row_costs(&nodes), vec![1, 2, 3]);
        assert_eq!(fit_nodes(&nodes, 1), 0);
        assert_eq!(fit_nodes(&nodes, 3), 2);
        assert_eq!(fit_nodes(&nodes, 4), 3);
    }
}
