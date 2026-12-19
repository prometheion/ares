//! The selected drafts of a tree window as leaf path segments of the step
//! record: one path per leaf, root newest token first, at consecutive
//! temporary cells.

use crate::DraftTreeNode;

/// One root-to-leaf path of a tree window, as rows of its segment.
#[derive(Clone, Debug, Default)]
pub(super) struct TreePath {
    /// The row of the part's first row.
    pub row_offset: u32,
    /// Rows of the path: the newest token and the path's nodes.
    pub rows: u32,
    /// The draft nodes of the path, from the first after the newest token to
    /// the leaf.
    pub nodes: Vec<usize>,
}

/// The leaf path segments of a selected draft tree.
#[derive(Clone, Debug, Default)]
pub(super) struct TreeLayout {
    pub segments: Vec<TreePath>,
    /// Per row of the part: the draft node at that row, `None` for a copy of
    /// the newest token.
    pub row_node: Vec<Option<usize>>,
    pub total_rows: u32,
}

impl TreeLayout {
    /// The leaf paths of `nodes`, best-first and parent before children; the
    /// paths cover every selected node. `None` for an empty tree.
    pub(super) fn build(nodes: &[DraftTreeNode]) -> Option<Self> {
        if nodes.is_empty() {
            return None;
        }
        let mut children = vec![Vec::new(); nodes.len()];
        let mut has_child = vec![false; nodes.len()];
        for (i, node) in nodes.iter().enumerate() {
            let parent = node.parent;
            if parent >= 0 {
                let p = parent as usize;
                if p >= i || p >= nodes.len() {
                    return None;
                }
                children[p].push(i);
                has_child[p] = true;
            } else if parent != -1 {
                return None;
            }
        }
        let leaves: Vec<usize> = (0..nodes.len()).filter(|i| !has_child[*i]).collect();
        if leaves.is_empty() {
            return None;
        }
        let mut layout = TreeLayout::default();
        for leaf in leaves {
            let mut path = Vec::new();
            let mut at = leaf as i32;
            while at >= 0 {
                let i = at as usize;
                path.push(i);
                at = nodes[i].parent;
                if path.len() > nodes.len() {
                    return None;
                }
            }
            path.reverse();
            let offset = layout.total_rows;
            let rows = 1 + path.len() as u32;
            layout.row_node.push(None);
            for &node in &path {
                layout.row_node.push(Some(node));
            }
            layout.segments.push(TreePath { row_offset: offset, rows, nodes: path });
            layout.total_rows += rows;
        }
        Some(layout)
    }

    /// Whether `accepted` is a prefix of one leaf path; returns that path.
    pub(super) fn path_of(&self, accepted: &[usize]) -> Option<usize> {
        self.segments
            .iter()
            .position(|s| s.nodes.len() >= accepted.len() && s.nodes[..accepted.len()] == *accepted)
    }

    /// The rows of the layout, newest token rows included. The scheduler
    /// counts the rows beyond one per window.
    pub(super) fn extra_rows(&self) -> u32 {
        self.total_rows.saturating_sub(1)
    }
}

/// Per node of `nodes`, the extra rows (`TreeLayout::total_rows - 1`) needed
/// to verify the best-first prefix that ends with it. `u32::MAX` for a node
/// that does not make a tree.
pub(super) fn row_costs(nodes: &[DraftTreeNode]) -> Vec<u32> {
    (1..=nodes.len())
        .map(|k| TreeLayout::build(&nodes[..k]).map_or(u32::MAX, |l| l.extra_rows()))
        .collect()
}

/// The longest prefix of `nodes` whose layout fits in `rows` rows (the base
/// newest token row included).
pub(super) fn fit_nodes(nodes: &[DraftTreeNode], rows: u32) -> usize {
    let mut taken = nodes.len();
    while taken > 0 {
        if let Some(layout) = TreeLayout::build(&nodes[..taken])
            && layout.total_rows <= rows
        {
            return taken;
        }
        taken -= 1;
    }
    0
}

#[cfg(test)]
mod tests {
    use super::*;

    fn node(token: u32, parent: i32, depth: u32) -> DraftTreeNode {
        DraftTreeNode { token, parent, depth, chance: 0.5 }
    }

    #[test]
    fn a_tree_is_one_segment_per_leaf_path_with_the_newest_token_first() {
        // root children A and B, A's child A1: leaves are A1 and B.
        let nodes = [node(10, -1, 1), node(20, 0, 2), node(30, -1, 1)];
        let layout = TreeLayout::build(&nodes).expect("a tree");
        assert_eq!(layout.segments.len(), 2);
        assert_eq!(layout.segments[0].nodes, vec![0, 1]);
        assert_eq!((layout.segments[0].row_offset, layout.segments[0].rows), (0, 3));
        assert_eq!(layout.segments[1].nodes, vec![2]);
        assert_eq!((layout.segments[1].row_offset, layout.segments[1].rows), (3, 2));
        assert_eq!(layout.total_rows, 5);
        assert_eq!(layout.row_node, [None, Some(0), Some(1), None, Some(2)]);
        assert_eq!(layout.path_of(&[]), Some(0));
        assert_eq!(layout.path_of(&[0]), Some(0));
        assert_eq!(layout.path_of(&[2]), Some(1));
        assert_eq!(layout.path_of(&[0, 1]), Some(0));
        assert_eq!(layout.path_of(&[1]), None, "a child without its parent");
    }

    #[test]
    fn a_chain_has_one_segment_and_a_bad_parent_refuses_the_tree() {
        let chain = [node(1, -1, 1), node(2, 0, 2), node(3, 1, 3)];
        let layout = TreeLayout::build(&chain).expect("a chain");
        assert_eq!(layout.segments.len(), 1);
        assert_eq!(layout.total_rows, 4);
        assert_eq!(layout.path_of(&[0, 1]), Some(0));
        assert_eq!(layout.path_of(&[0, 1, 2]), Some(0));
        assert_eq!(layout.path_of(&[0, 2]), None);
        assert!(TreeLayout::build(&[]).is_none());
        assert!(TreeLayout::build(&[node(1, -1, 1), node(2, 5, 2)]).is_none());
        assert!(TreeLayout::build(&[node(1, -2, 1)]).is_none());
    }

    #[test]
    fn a_branch_costs_the_rows_of_its_leaf_paths() {
        let nodes = [node(10, -1, 1), node(20, 0, 2), node(30, -1, 1)];
        // A chain of two nodes costs two extra rows; the third node, a second
        // root child, makes the layout five rows in all (four extra).
        assert_eq!(row_costs(&nodes), vec![1, 2, 4]);
        assert_eq!(fit_nodes(&nodes, 2), 1);
        assert_eq!(fit_nodes(&nodes, 3), 2);
        assert_eq!(fit_nodes(&nodes, 4), 2);
        assert_eq!(fit_nodes(&nodes, 5), 3);
    }
}
