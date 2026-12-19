use std::collections::HashMap;

use serde::{Deserialize, Serialize};
use vegart_core::{
    BlockId, CheckpointId, GdnHandle, KvSpillHandle, NodeId, PrefixAtom, Result, TapHandle,
    VegaError,
};

use crate::checkpoint_policy::CheckpointKind;
use crate::l3_nvme::L3Key;

/// Current storage tier of one 64-token KV + paged `idx_pooled` block referenced by a radix node.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum BlockLoc {
    L1Vram(BlockId),
    L2Ram(KvSpillHandle),
    L3Nvme { key: L3Key, block_index: u32 },
}

/// Reference to one 64-token block along a cached prefix.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct KvBlockRef {
    pub loc: BlockLoc,
    pub valid_tokens: u8,
}

/// Current storage tier of a node's FP32 GDN snapshot.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum GdnLoc {
    L2Ram(GdnHandle),
    L3Nvme(L3Key),
}

/// Current storage tier of a node's compact DFlash2 context tap ring.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum TapLoc {
    L2Ram(TapHandle),
    L3Nvme(L3Key),
}

/// Only a committed restore can make a checkpoint hot for L3 write-back.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum L3Admission {
    #[default]
    Cold,
    Deferred,
    DeferredBoundary,
    Reused,
}

/// Hybrid cache payload attached to a `RadixNode` representing an exact restorable checkpoint.
#[derive(Clone, Debug)]
pub struct NodeCheckpoint {
    /// Identity of this snapshot instance (kept across L2/L3 tier moves of the same bytes, never
    /// reused when the node's checkpoint is replaced).
    pub id: CheckpointId,
    pub gdn: GdnLoc,
    pub taps: Option<TapLoc>,
    pub kv_blocks: Vec<KvBlockRef>,
    /// True if this node is an automatically pinned fork point (given extra eviction weight).
    pub is_fork_point: bool,
    /// Checkpoint reason; its L2 GDN eviction tier is [`gdn_eviction_tier`]
    /// (`PeriodicGrid < MessageBoundary = RequestEnd < ForkPoint < Preempted`).
    pub priority: CheckpointKind,
    /// Optional content-addressed L3 key once persisted to NVMe.
    pub l3_key: Option<L3Key>,
    pub l3_admission: L3Admission,
}

impl NodeCheckpoint {
    pub fn has_any_l1_blocks(&self) -> bool {
        self.kv_blocks
            .iter()
            .any(|b| matches!(b.loc, BlockLoc::L1Vram(_)))
    }

    pub fn all_kv_in_l1(&self) -> bool {
        self.kv_blocks
            .iter()
            .all(|b| matches!(b.loc, BlockLoc::L1Vram(_)))
    }
}

/// One node inside the `UnifiedRadixTree`.
#[derive(Clone, Debug)]
pub struct RadixNode {
    pub id: NodeId,
    pub parent: Option<NodeId>,
    /// Compressed edge key from `parent` to this node (empty only for root).
    pub edge: Vec<PrefixAtom>,
    /// Cumulative prefix length from root to this node.
    pub depth: usize,
    pub children: HashMap<PrefixAtom, NodeId>,
    pub checkpoint: Option<NodeCheckpoint>,
    pub hit_count: u64,
    pub last_access: u64,
}

/// Result of walking the `UnifiedRadixTree` against an incoming prompt's `PrefixAtom` sequence.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RadixMatch {
    /// Total prefix atoms matched in the tree (even past the last GDN checkpoint; used for LPM & fork detection).
    pub matched_tokens: usize,
    /// Deepest node along the matched path carrying a valid restorable `NodeCheckpoint` (GDN + KV).
    pub usable_node: Option<NodeId>,
    /// Prefix length of `usable_node` (`0` if none).
    pub usable_len: usize,
    /// Recommended fork-point offset if the incoming prompt diverged mid-edge or hit a shared branch
    /// that does not yet have its own GDN checkpoint.
    pub fork_point: Option<usize>,
}

/// Compressed Unified Radix Tree supporting multimodal `PrefixAtom` keys, mid-edge splitting,
/// longest-usable-prefix matching, and leaf-first LRU + hit-weighted victim selection.
#[derive(Debug)]
pub struct UnifiedRadixTree {
    nodes: HashMap<NodeId, RadixNode>,
    next_id: u32,
    tick: u64,
    fork_min_hits: u32,
    /// Nodes holding a checkpoint (kept incrementally so `checkpoint_count` is `O(1)`).
    checkpoints: usize,
}

impl UnifiedRadixTree {
    pub const ROOT_ID: NodeId = NodeId::new(0);

    pub fn new(fork_min_hits: u32) -> Self {
        let mut nodes = HashMap::new();
        nodes.insert(
            Self::ROOT_ID,
            RadixNode {
                id: Self::ROOT_ID,
                parent: None,
                edge: Vec::new(),
                depth: 0,
                children: HashMap::new(),
                checkpoint: None,
                hit_count: 0,
                last_access: 0,
            },
        );
        Self {
            nodes,
            next_id: 1,
            tick: 0,
            fork_min_hits: fork_min_hits.max(1),
            checkpoints: 0,
        }
    }

    pub fn node_count(&self) -> usize {
        self.nodes.len()
    }

    pub fn checkpoint_count(&self) -> usize {
        debug_assert_eq!(
            self.checkpoints,
            self.nodes.values().filter(|n| n.checkpoint.is_some()).count()
        );
        self.checkpoints
    }

    pub fn get(&self, id: NodeId) -> Option<&RadixNode> {
        self.nodes.get(&id)
    }

    pub fn get_mut(&mut self, id: NodeId) -> Option<&mut RadixNode> {
        self.nodes.get_mut(&id)
    }

    pub fn nodes(&self) -> impl Iterator<Item = &RadixNode> {
        self.nodes.values()
    }

    pub fn nodes_mut(&mut self) -> impl Iterator<Item = &mut RadixNode> {
        self.nodes.values_mut()
    }

    /// `O(atoms.len())` longest-usable-prefix walk with automatic fork-point detection.
    pub fn match_prefix(&mut self, atoms: &[PrefixAtom]) -> RadixMatch {
        self.tick += 1;
        let now = self.tick;

        let mut cur_id = Self::ROOT_ID;
        let mut pos = 0usize;
        let mut usable_node: Option<NodeId> = None;
        let mut usable_len = 0usize;
        let mut fork_point: Option<usize> = None;

        while pos < atoms.len() {
            let next_child = self
                .nodes
                .get(&cur_id)
                .and_then(|n| n.children.get(&atoms[pos]).copied());
            let Some(child_id) = next_child else {
                // Stopped cleanly at `cur_id`. If `cur_id` is non-root, has no checkpoint yet,
                // and has been hit >= fork_min_hits (or already has children), mark as fork point.
                if let Some(node) = self.nodes.get(&cur_id) {
                    if node.depth > usable_len
                        && node.checkpoint.is_none()
                        && (!node.children.is_empty()
                            || node.hit_count >= u64::from(self.fork_min_hits))
                    {
                        fork_point = Some(node.depth);
                    }
                }
                break;
            };

            let (edge_len, common) = {
                let child = &self.nodes[&child_id];
                let common = common_prefix_len(&child.edge, &atoms[pos..]);
                (child.edge.len(), common)
            };

            if common < edge_len {
                // Diverged mid-edge at `pos + common`!
                // Schedule a fork-point snapshot right at the branch point!
                pos += common;
                if pos > usable_len {
                    fork_point = Some(pos);
                }
                break;
            }

            // Full edge match -> descend into `child_id`
            pos += edge_len;
            cur_id = child_id;
            let node = self.nodes.get_mut(&cur_id).unwrap();
            node.hit_count += 1;
            node.last_access = now;
            if node.checkpoint.is_some() {
                usable_node = Some(cur_id);
                usable_len = node.depth;
            }
        }

        // If the prompt ended cleanly on an interior node without a checkpoint, consider fork-point pinning.
        if fork_point.is_none() && pos > usable_len {
            if let Some(node) = self.nodes.get(&cur_id) {
                if node.checkpoint.is_none()
                    && (!node.children.is_empty() || node.hit_count >= u64::from(self.fork_min_hits))
                {
                    fork_point = Some(pos);
                }
            }
        }

        RadixMatch {
            matched_tokens: pos,
            usable_node,
            usable_len,
            fork_point,
        }
    }

    /// Read-only `O(atoms.len())` longest matched prefix length for LPM scheduling priority
    /// (does not mutate hit counts or LRU timestamps).
    pub fn peek_match_len(&self, atoms: &[PrefixAtom]) -> (usize, usize) {
        let mut cur_id = Self::ROOT_ID;
        let mut pos = 0usize;
        let mut usable_len = 0usize;

        while pos < atoms.len() {
            let Some(&child_id) = self.nodes[&cur_id].children.get(&atoms[pos]) else {
                break;
            };
            let child = &self.nodes[&child_id];
            let common = common_prefix_len(&child.edge, &atoms[pos..]);
            pos += common;
            if common < child.edge.len() {
                break;
            }
            cur_id = child_id;
            if child.checkpoint.is_some() {
                usable_len = child.depth;
            }
        }
        (pos, usable_len)
    }

    /// Ensure a node exists for exact prefix `atoms` (splitting an existing edge mid-way if needed),
    /// attach `checkpoint`, and return `(NodeId, previous_checkpoint_if_replaced)`.
    pub fn insert_checkpoint(
        &mut self,
        atoms: &[PrefixAtom],
        checkpoint: NodeCheckpoint,
    ) -> Result<(NodeId, Option<NodeCheckpoint>)> {
        if atoms.is_empty() {
            return Err(VegaError::Cache(
                "cannot insert checkpoint at empty root prefix".into(),
            ));
        }
        self.tick += 1;
        let now = self.tick;

        let mut cur_id = Self::ROOT_ID;
        let mut pos = 0usize;

        while pos < atoms.len() {
            let first = atoms[pos];
            let next_child = self.nodes[&cur_id].children.get(&first).copied();

            match next_child {
                None => {
                    // Create new leaf child for remaining suffix `atoms[pos..]`
                    let new_id = self.alloc_node_id();
                    let new_node = RadixNode {
                        id: new_id,
                        parent: Some(cur_id),
                        edge: atoms[pos..].to_vec(),
                        depth: atoms.len(),
                        children: HashMap::new(),
                        checkpoint: Some(checkpoint),
                        hit_count: 1,
                        last_access: now,
                    };
                    self.nodes.insert(new_id, new_node);
                    self.nodes.get_mut(&cur_id).unwrap().children.insert(first, new_id);
                    self.checkpoints += 1;
                    return Ok((new_id, None));
                }
                Some(child_id) => {
                    let (edge_len, common) = {
                        let child = &self.nodes[&child_id];
                        let common = common_prefix_len(&child.edge, &atoms[pos..]);
                        (child.edge.len(), common)
                    };

                    if common == edge_len {
                        // Advance through entire child edge
                        pos += edge_len;
                        cur_id = child_id;
                        let n = self.nodes.get_mut(&cur_id).unwrap();
                        n.hit_count += 1;
                        n.last_access = now;
                        continue;
                    }

                    // Split `child_id`'s edge at `common`!
                    let split_id = self.alloc_node_id();
                    let split_depth = pos + common;
                    let (prefix_edge, suffix_edge, child_hits) = {
                        let child = self.nodes.get_mut(&child_id).unwrap();
                        let prefix_edge = child.edge[..common].to_vec();
                        let suffix_edge = child.edge[common..].to_vec();
                        child.edge = suffix_edge.clone();
                        child.parent = Some(split_id);
                        (prefix_edge, suffix_edge, child.hit_count)
                    };

                    let mut split_children = HashMap::new();
                    split_children.insert(suffix_edge[0], child_id);

                    // Replace parent's link from `child_id` to `split_id`
                    self.nodes
                        .get_mut(&cur_id)
                        .unwrap()
                        .children
                        .insert(first, split_id);

                    if pos + common == atoms.len() {
                        // Checkpoint lands right on the newly created split node!
                        self.nodes.insert(
                            split_id,
                            RadixNode {
                                id: split_id,
                                parent: Some(cur_id),
                                edge: prefix_edge,
                                depth: split_depth,
                                children: split_children,
                                checkpoint: Some(checkpoint),
                                hit_count: child_hits + 1,
                                last_access: now,
                            },
                        );
                        self.checkpoints += 1;
                        return Ok((split_id, None));
                    } else {
                        // Create new sibling branch off `split_id` for remaining `atoms[pos+common..]`
                        let leaf_id = self.alloc_node_id();
                        let leaf_edge = atoms[pos + common..].to_vec();
                        let leaf_first = leaf_edge[0];
                        split_children.insert(leaf_first, leaf_id);

                        self.nodes.insert(
                            split_id,
                            RadixNode {
                                id: split_id,
                                parent: Some(cur_id),
                                edge: prefix_edge,
                                depth: split_depth,
                                children: split_children,
                                checkpoint: None,
                                hit_count: child_hits + 1,
                                last_access: now,
                            },
                        );
                        self.nodes.insert(
                            leaf_id,
                            RadixNode {
                                id: leaf_id,
                                parent: Some(split_id),
                                edge: leaf_edge,
                                depth: atoms.len(),
                                children: HashMap::new(),
                                checkpoint: Some(checkpoint),
                                hit_count: 1,
                                last_access: now,
                            },
                        );
                        self.checkpoints += 1;
                        return Ok((leaf_id, None));
                    }
                }
            }
        }

        // Exact match on existing node `cur_id`
        let node = self.nodes.get_mut(&cur_id).unwrap();
        let prev = node.checkpoint.replace(checkpoint);
        node.last_access = now;
        if prev.is_none() {
            self.checkpoints += 1;
        }
        Ok((cur_id, prev))
    }

    /// Reconstruct the full prefix `Vec<PrefixAtom>` from root to `node_id` (used for L3 `L3Key` hashing).
    pub fn reconstruct_prefix(&self, node_id: NodeId) -> Result<Vec<PrefixAtom>> {
        let mut parts: Vec<&[PrefixAtom]> = Vec::new();
        let mut cur = node_id;
        let mut total = 0usize;
        while cur != Self::ROOT_ID {
            let node = self
                .nodes
                .get(&cur)
                .ok_or_else(|| VegaError::Cache(format!("unknown radix node {cur}")))?;
            parts.push(&node.edge);
            total += node.edge.len();
            cur = node.parent.unwrap_or(Self::ROOT_ID);
        }
        let mut out = Vec::with_capacity(total);
        for slice in parts.into_iter().rev() {
            out.extend_from_slice(slice);
        }
        Ok(out)
    }

    /// Select the coldest candidate node matching `predicate` using **leaf-first LRU + hit-weighted**
    /// scoring (optimal for L1 VRAM KV block eviction so shared interior prefixes stay in L1):
    /// 1. Leaves (`children.is_empty()`) are strictly preferred over interior shared nodes.
    /// 2. Among equal leaf/interior class, lower `(hit_score, last_access)` is evicted first,
    ///    giving automatic protection to hot shared prefixes and fork points without `pin=N` hacks.
    pub fn select_eviction_victim<F>(&self, mut predicate: F) -> Option<NodeId>
    where
        F: FnMut(&RadixNode) -> bool,
    {
        self.nodes
            .values()
            .filter(|n| {
                n.id != Self::ROOT_ID
                    && !n
                        .checkpoint
                        .as_ref()
                        .is_some_and(|c| c.priority == CheckpointKind::Preempted)
                    && predicate(n)
            })
            .min_by_key(|n| {
                let is_interior = u8::from(!n.children.is_empty());
                let is_fork = u8::from(n.checkpoint.as_ref().is_some_and(|c| c.is_fork_point));
                // Lower score = evicted sooner.
                // Leaf nodes (0) always evict before interior nodes (1).
                let hit_bucket = n.hit_count.saturating_mul(2) + u64::from(is_fork) * 4;
                (is_interior, hit_bucket, n.last_access, n.id)
            })
            .map(|n| n.id)
    }

    /// Every node matching `predicate`, coldest first, by the same order as
    /// [`Self::select_eviction_victim`] (one `O(n log n)` pass for batched eviction).
    pub fn eviction_order<F>(&self, mut predicate: F) -> Vec<NodeId>
    where
        F: FnMut(&RadixNode) -> bool,
    {
        let mut v: Vec<((u8, u64, u64, NodeId), NodeId)> = self
            .nodes
            .values()
            .filter(|n| {
                n.id != Self::ROOT_ID
                    && !n
                        .checkpoint
                        .as_ref()
                        .is_some_and(|c| c.priority == CheckpointKind::Preempted)
                    && predicate(n)
            })
            .map(|n| {
                let is_interior = u8::from(!n.children.is_empty());
                let is_fork = u8::from(n.checkpoint.as_ref().is_some_and(|c| c.is_fork_point));
                let hit_bucket = n.hit_count.saturating_mul(2) + u64::from(is_fork) * 4;
                ((is_interior, hit_bucket, n.last_access, n.id), n.id)
            })
            .collect();
        v.sort_unstable_by_key(|&(k, _)| k);
        v.into_iter().map(|(_, id)| id).collect()
    }

    /// Select the lowest-value GDN checkpoint candidate for L2 GDN/tap eviction.
    ///
    /// Unlike L1 KV spilling (which prefers leaves), L2 GDN eviction ranks **checkpoint value** by
    /// [`gdn_eviction_tier`]: `PeriodicGrid` goes first, `MessageBoundary` and `RequestEnd` share
    /// one LRU tier, `ForkPoint` goes last, and `Preempted` is never evicted. Within a tier, nodes
    /// for which `protected` returns `true` (an idle slot is parked on their checkpoint) go after
    /// every unprotected node; then lower hit count, then least recently used.
    pub fn select_gdn_eviction_victim<P, F>(
        &self,
        mut protected: P,
        mut predicate: F,
    ) -> Option<NodeId>
    where
        P: FnMut(NodeId) -> bool,
        F: FnMut(&RadixNode) -> bool,
    {
        self.nodes
            .values()
            .filter(|n| {
                n.id != Self::ROOT_ID
                    && !n
                        .checkpoint
                        .as_ref()
                        .is_some_and(|c| c.priority == CheckpointKind::Preempted)
                    && predicate(n)
            })
            .min_by_key(|n| {
                let tier = gdn_eviction_tier(
                    n.checkpoint
                        .as_ref()
                        .map(|c| c.priority)
                        .unwrap_or(CheckpointKind::PeriodicGrid),
                );
                let hit_bucket = n.hit_count.saturating_mul(2);
                (tier, protected(n.id), hit_bucket, n.last_access, n.id)
            })
            .map(|n| n.id)
    }

    /// Clear a node's checkpoint and prune dead leafless ancestors (also compressing single-child
    /// checkpointless chains so the tree never bloats).
    pub fn take_checkpoint_and_prune(&mut self, node_id: NodeId) -> Option<NodeCheckpoint> {
        let cp = self.nodes.get_mut(&node_id)?.checkpoint.take();
        if cp.is_some() {
            self.checkpoints -= 1;
        }
        self.prune_upward(node_id);
        cp
    }

    fn prune_upward(&mut self, mut cur: NodeId) {
        while cur != Self::ROOT_ID {
            let Some(node) = self.nodes.get(&cur) else {
                break;
            };
            if node.checkpoint.is_some() {
                break;
            }
            if node.children.is_empty() {
                let parent_id = node.parent;
                let first_atom = node.edge[0];
                self.nodes.remove(&cur);
                if let Some(pid) = parent_id {
                    if let Some(p) = self.nodes.get_mut(&pid) {
                        p.children.remove(&first_atom);
                    }
                    cur = pid;
                    continue;
                }
                break;
            }
            if node.children.len() == 1 {
                // Compress pass-through node into its single child
                let parent_id = node.parent.unwrap();
                let (&_child_key, &child_id) = node.children.iter().next().unwrap();
                let node_edge = node.edge.clone();
                let first_atom = node_edge[0];
                self.nodes.remove(&cur);

                let child = self.nodes.get_mut(&child_id).unwrap();
                let mut merged = node_edge;
                merged.extend_from_slice(&child.edge);
                child.edge = merged;
                child.parent = Some(parent_id);

                if let Some(p) = self.nodes.get_mut(&parent_id) {
                    p.children.insert(first_atom, child_id);
                }
                break;
            }
            break;
        }
    }

    fn alloc_node_id(&mut self) -> NodeId {
        let id = NodeId::new(self.next_id);
        self.next_id += 1;
        id
    }
}

#[inline]
fn common_prefix_len(a: &[PrefixAtom], b: &[PrefixAtom]) -> usize {
    a.iter().zip(b.iter()).take_while(|(x, y)| x == y).count()
}

/// L2 GDN eviction tier of a checkpoint kind (lower is evicted first).
///
/// `MessageBoundary` and `RequestEnd` share a tier so that a burst of one-off requests (each
/// leaving a `RequestEnd` snapshot) cannot push out the boundary checkpoints that running chat
/// agents resume from; recency and hit count decide between them instead.
pub fn gdn_eviction_tier(kind: CheckpointKind) -> u8 {
    match kind {
        CheckpointKind::PeriodicGrid => 0,
        CheckpointKind::MessageBoundary | CheckpointKind::PenultimateMessageBoundary | CheckpointKind::RequestEnd => 1,
        CheckpointKind::ForkPoint => 2,
        CheckpointKind::Preempted => 3,
    }
}

#[cfg(test)]
mod tests {
    use vegart_core::TokenId;

    use super::*;

    fn dummy_cp(gdn_id: u64, is_fork: bool) -> NodeCheckpoint {
        NodeCheckpoint {
            id: CheckpointId::new(gdn_id),
            gdn: GdnLoc::L2Ram(GdnHandle::new(gdn_id)),
            taps: None,
            kv_blocks: Vec::new(),
            is_fork_point: is_fork,
            priority: if is_fork {
                CheckpointKind::ForkPoint
            } else {
                CheckpointKind::RequestEnd
            },
            l3_key: None,
            l3_admission: L3Admission::Cold,
        }
    }

    #[test]
    fn gdn_eviction_evicts_interior_periodic_grid_before_request_end_leaf() {
        let mut tree = UnifiedRadixTree::new(2);
        let full: Vec<PrefixAtom> = (0..128).map(|i| PrefixAtom::Token(TokenId(i))).collect();
        let mut periodic_cp = dummy_cp(1, false);
        periodic_cp.priority = CheckpointKind::PeriodicGrid;
        let (grid_node, _) = tree.insert_checkpoint(&full[..64], periodic_cp).unwrap();
        let (end_node, _) = tree.insert_checkpoint(&full, dummy_cp(2, false)).unwrap();

        // L1 KV victim prefers leaf (`end_node`), while L2 GDN victim MUST prefer `PeriodicGrid` (`grid_node`)!
        assert_eq!(
            tree.select_eviction_victim(|n| n.checkpoint.is_some()),
            Some(end_node)
        );
        assert_eq!(
            tree.select_gdn_eviction_victim(|_| false, |n| n.checkpoint.is_some()),
            Some(grid_node)
        );
    }

    #[test]
    fn gdn_eviction_puts_message_boundary_and_request_end_in_one_lru_tier() {
        let mut tree = UnifiedRadixTree::new(2);
        let atoms = |base: u32| -> Vec<PrefixAtom> {
            (base..base + 64).map(|i| PrefixAtom::Token(TokenId(i))).collect()
        };
        // Older one-off RequestEnd snapshots first, then a fresh MessageBoundary checkpoint.
        let (old_a, _) = tree.insert_checkpoint(&atoms(1000), dummy_cp(1, false)).unwrap();
        let (old_b, _) = tree.insert_checkpoint(&atoms(2000), dummy_cp(2, false)).unwrap();
        let mut mb = dummy_cp(3, false);
        mb.priority = CheckpointKind::MessageBoundary;
        let (mb_node, _) = tree.insert_checkpoint(&atoms(3000), mb).unwrap();
        let mut fork = dummy_cp(4, true);
        fork.priority = CheckpointKind::ForkPoint;
        let (fork_node, _) = tree.insert_checkpoint(&atoms(4000), fork).unwrap();
        let mut grid = dummy_cp(5, false);
        grid.priority = CheckpointKind::PeriodicGrid;
        let (grid_node, _) = tree.insert_checkpoint(&atoms(5000), grid).unwrap();

        let mut order = Vec::new();
        while let Some(v) = tree.select_gdn_eviction_victim(
            |_| false,
            |n| n.checkpoint.is_some() && !order.contains(&n.id),
        ) {
            order.push(v);
        }
        // Grid first, then RequestEnd / MessageBoundary by recency (the fresh boundary outlives
        // older RequestEnd snapshots), fork point last.
        assert_eq!(order, vec![grid_node, old_a, old_b, mb_node, fork_node]);

        // A parked boundary outlives every unparked checkpoint of its tier, however recent.
        let only = |a: NodeId, b: NodeId| move |n: &RadixNode| n.id == a || n.id == b;
        let parked = |id: NodeId| id == mb_node;
        assert_eq!(
            tree.select_gdn_eviction_victim(parked, only(mb_node, old_a)),
            Some(old_a)
        );
        let (new_re, _) = tree.insert_checkpoint(&atoms(6000), dummy_cp(6, false)).unwrap();
        assert_eq!(
            tree.select_gdn_eviction_victim(parked, only(mb_node, new_re)),
            Some(new_re)
        );
        // Parking never lifts a checkpoint above a higher tier.
        assert_eq!(
            tree.select_gdn_eviction_victim(parked, only(mb_node, fork_node)),
            Some(mb_node)
        );
    }

    #[test]
    fn mid_edge_split_detects_fork_point_and_shares_branch() {
        let mut tree = UnifiedRadixTree::new(2);
        let a: Vec<PrefixAtom> = (0..100).map(|i| PrefixAtom::Token(TokenId(i))).collect();
        tree.insert_checkpoint(&a, dummy_cp(1, false)).unwrap();

        // Sibling diverges at token 40
        let mut b = a[..40].to_vec();
        b.extend((200..260).map(|i| PrefixAtom::Token(TokenId(i))));

        let m = tree.match_prefix(&b);
        assert_eq!(m.matched_tokens, 40);
        assert_eq!(m.usable_len, 0);
        assert_eq!(m.fork_point, Some(40));

        // Capture fork point at 40 and leaf at 100
        let (fork_node, _) = tree.insert_checkpoint(&b[..40], dummy_cp(2, true)).unwrap();
        let (_leaf_b, _) = tree.insert_checkpoint(&b, dummy_cp(3, false)).unwrap();

        assert_eq!(tree.reconstruct_prefix(fork_node).unwrap(), b[..40]);

        // Third sibling sharing 40 tokens gets an immediate 100% fork-point hit!
        let mut c = a[..40].to_vec();
        c.extend((500..520).map(|i| PrefixAtom::Token(TokenId(i))));
        let m2 = tree.match_prefix(&c);
        assert_eq!(m2.matched_tokens, 40);
        assert_eq!(m2.usable_len, 40);
        assert_eq!(m2.usable_node, Some(fork_node));
        assert_eq!(m2.fork_point, None);

        // Leaf-first eviction must pick a leaf, never the shared fork node
        let victim = tree.select_eviction_victim(|n| n.checkpoint.is_some()).unwrap();
        assert_ne!(victim, fork_node);
    }
}
