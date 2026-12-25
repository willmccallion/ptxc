//! Greedy producer-consumer fusion.

use super::partitioner::Partitioner;
use super::policy::{
    DepthStride, Host, Role, TransposedDepth, depth_axis, reads_through_transpose, role,
    takes_into_reads,
};
use ptxc_core::{Axis, DType};
use ptxc_graph::{Graph, Node, NodeId, Op, PartitionError, Partitioned, Use, ValueId};
use std::collections::{HashMap, HashSet};

/// XLA's producer-consumer fusion, greedily (D82): each group, taken from
/// the last, absorbs a producer group once every reader of the producer's
/// outputs is in it.
///
/// A producer that reduces joins only consumers that read it elementwise
/// at each of its elements, so its reduction becomes their epilogue's; one
/// that does not is inlined into its readers' loads where `policy` allows,
/// a transpose into a product's operand only where tensor cores can still
/// load the operand's fragments whole (D94). A group holds at most one
/// reduction or product.
#[derive(Clone, Copy, Debug)]
pub struct GreedyPartitioner;

impl Partitioner for GreedyPartitioner {
    fn partition(&self, graph: Graph) -> Result<Partitioned, PartitionError> {
        let groups = Groups::singletons(&graph)?.fused();
        Partitioned::from_groups(graph, &groups)
    }
}

/// Groups of nodes as they merge: each node's group, and each group's
/// nodes, empty once merged away.
struct Groups<'g> {
    graph: &'g Graph,
    order: Vec<NodeId>,
    group_of: HashMap<NodeId, usize>,
    members: Vec<Vec<NodeId>>,
    /// The nodes updating the graph's states in place.
    updates: HashSet<NodeId>,
}

impl<'g> Groups<'g> {
    /// Each node of `graph` its own group.
    fn singletons(graph: &'g Graph) -> Result<Self, PartitionError> {
        let order = graph.topological_order()?;
        let group_of = order.iter().enumerate().map(|(group, &node)| (node, group)).collect();
        let members = order.iter().map(|&node| vec![node]).collect();
        let updates =
            graph.states().iter().filter_map(|&state| graph.update_of(state).ok()).collect();
        Ok(Self { graph, order, group_of, members, updates })
    }

    /// The groups after each, from the last, has absorbed every producer
    /// group it can.
    fn fused(mut self) -> Vec<Vec<NodeId>> {
        for &node in self.order.clone().iter().rev() {
            let group = self.group_of[&node];
            while let Some(producer) = self.absorbable_producer(group) {
                self.merge(producer, group);
            }
        }
        self.members.into_iter().filter(|members| !members.is_empty()).collect()
    }

    /// A group computing a value `group` reads that `group` may absorb,
    /// regions and joins last: a group holding one takes no anchor, whose
    /// epilogue it could otherwise have become.
    fn absorbable_producer(&self, group: usize) -> Option<usize> {
        let producers: HashSet<usize> = self.members[group]
            .iter()
            .filter_map(|&node| self.graph.node(node))
            .flat_map(|node| node.operands().iter())
            .filter_map(|&value| Some(self.group_of[&self.graph.producer(value)?]))
            .filter(|&producer| producer != group)
            .collect();
        let mut producers: Vec<usize> = producers.into_iter().collect();
        producers.sort_unstable();
        let (picks, others): (Vec<usize>, Vec<usize>) =
            producers.into_iter().partition(|&producer| self.roles(producer).any(Role::picks));
        others.into_iter().chain(picks).find(|&producer| self.absorbs(group, producer))
    }

    /// Whether `group` may absorb `producer`: every reader of what
    /// `producer` computes is in `group`, and `policy` lets those readers,
    /// and the products reading through them, take it.
    fn absorbs(&self, group: usize, producer: usize) -> bool {
        let roles: Vec<Role> = self.roles(producer).collect();
        if roles.iter().any(|role| matches!(role, Role::Apart | Role::Update)) {
            return false;
        }
        let Some(readers) = self.readers(producer, group) else { return false };
        let reduces = roles.iter().any(|role| matches!(role, Role::Anchor(_)));
        if !reduces {
            let host = self.host(group);
            let taken = readers.iter().all(|&read| self.takes_into_reads(read, host, &roles));
            return taken && self.products_read_through(group, producer);
        }
        self.host(group) == Host::Loop { picks: 0 }
            && readers.iter().all(|&(reader, value)| self.reads_elementwise(reader, value))
    }

    /// Each node of `group` reading a value `producer` computes, with the
    /// value; `None` if any other node reads one, or one is a graph output.
    ///
    /// Groups are walked from the last, so a producer is still a single
    /// node when a group that reads it is reached: none of its values is
    /// read within it.
    fn readers(&self, producer: usize, group: usize) -> Option<Vec<(NodeId, ValueId)>> {
        let mut readers = Vec::new();
        for &node in &self.members[producer] {
            let outputs =
                self.graph.node(node).map(|node| node.outputs().iter()).into_iter().flatten();
            for &value in outputs {
                for reader in self.graph.uses(value) {
                    match *reader {
                        Use::Operand { node: by, .. } if self.group_of[&by] == group => {
                            readers.push((by, value));
                        }
                        _ => return None,
                    }
                }
            }
        }
        Some(readers)
    }

    /// Whether `reader` may have a group of ops of `roles`, computing
    /// `value`, inlined into its loads of it. An update loads its starts to
    /// place what it stores, which must stay a plain read.
    fn takes_into_reads(
        &self,
        (reader, value): (NodeId, ValueId),
        host: Host,
        roles: &[Role],
    ) -> bool {
        let Some(node) = self.graph.node(reader) else { return false };
        let role = self.role(reader, node);
        let places = role == Role::Update && node.operands().iter().nth(1) != Some(&value);
        !places && takes_into_reads((node, role), host, roles)
    }

    /// The role of `node`, node `id`.
    fn role(&self, id: NodeId, node: &Node) -> Role {
        if self.updates.contains(&id) {
            Role::Update
        } else if self.widens(node) {
            Role::Widening
        } else {
            role(node)
        }
    }

    /// Whether `node` reads integers of at most 8 bits as floats: cast to a
    /// type that holds them exactly, as each but FP8 does, or dequantized
    /// from a grid with 0 for every zero point.
    fn widens(&self, node: &Node) -> bool {
        let to = match node.op() {
            Op::Cast(attrs) => attrs.to(),
            Op::Dequantize(attrs) if attrs.params.is_symmetric() => attrs.output,
            _ => return false,
        };
        let is_small = |&value: &ValueId| {
            matches!(self.graph.value(value).ty().dtype(), DType::I4 | DType::I8 | DType::U8)
        };
        matches!(to, DType::F32 | DType::F16 | DType::Bf16) && node.operands().iter().all(is_small)
    }

    /// Whether every product of `group` reading an operand through a
    /// transpose of `producer` may, by `reads_through_transpose`.
    fn products_read_through(&self, group: usize, producer: usize) -> bool {
        let nodes = self.members[producer].iter().filter_map(|&node| self.graph.node(node));
        nodes.into_iter().all(|node| {
            match (node.op(), node.operands().iter().as_slice(), node.outputs().iter().as_slice()) {
                (Op::Transpose(attrs), &[input], &[output]) => {
                    self.products_read_transposed(group, &attrs.permutation, [input, output])
                }
                _ => true,
            }
        })
    }

    /// Whether every product of `group` reading `output`, transposed by
    /// `permutation` from `input`, may read `input` through it.
    fn products_read_transposed(
        &self,
        group: usize,
        permutation: &[Axis],
        [input, output]: [ValueId; 2],
    ) -> bool {
        let dtype = self.graph.value(output).ty().dtype();
        self.product_depths(group, output).into_iter().all(|depth| {
            let written = self.depth_stride(output, depth);
            let folded = self.depth_stride(input, permutation[depth.index()]);
            reads_through_transpose(dtype, TransposedDepth { written, folded })
        })
    }

    /// The axes of `value` along which the products of `group` sum it,
    /// reading it directly or through transposes in `group`.
    fn product_depths(&self, group: usize, value: ValueId) -> Vec<Axis> {
        let rank = self.graph.value(value).ty().shape().rank();
        let mut depths = Vec::new();
        for reader in self.graph.uses(value) {
            let Use::Operand { node, index } = *reader else { continue };
            if self.group_of[&node] != group {
                continue;
            }
            let Some(node) = self.graph.node(node) else { continue };
            match (node.op(), node.outputs().iter().as_slice()) {
                (Op::Transpose(attrs), &[output]) => {
                    let read = self.product_depths(group, output).into_iter();
                    depths.extend(read.map(|depth| attrs.permutation[depth.index()]));
                }
                (op, _) => depths.extend(depth_axis(op, index, rank)),
            }
        }
        depths
    }

    /// Where `value` stores `axis`.
    fn depth_stride(&self, value: ValueId, axis: Axis) -> DepthStride {
        let ty = self.graph.value(value).ty();
        let innermost = ty.layout().memory_order(ty.shape().rank()).last() == Some(&axis);
        if innermost { DepthStride::Innermost } else { DepthStride::Strided }
    }

    /// Whether `reader` is elementwise and reads `value` at each of its own
    /// elements: its output has `value`'s shape.
    fn reads_elementwise(&self, reader: NodeId, value: ValueId) -> bool {
        let Some(node) = self.graph.node(reader) else { return false };
        let shape = |value: ValueId| self.graph.value(value).ty().shape();
        role(node) == Role::Elementwise
            && node.outputs().iter().all(|&output| shape(output) == shape(value))
    }

    /// What `group` is built around.
    fn host(&self, group: usize) -> Host {
        let nodes = self.members[group].iter().filter_map(|&node| self.graph.node(node));
        let anchor = nodes.into_iter().find(|node| matches!(role(node), Role::Anchor(_)));
        match anchor.map(Node::op) {
            Some(Op::Attention(_)) => Host::Attention,
            Some(_) => Host::Anchored,
            None => Host::Loop { picks: self.roles(group).filter(|role| role.picks()).count() },
        }
    }

    /// The roles of `group`'s ops.
    fn roles(&self, group: usize) -> impl Iterator<Item = Role> + '_ {
        self.members[group].iter().filter_map(|&id| Some(self.role(id, self.graph.node(id)?)))
    }

    /// Moves `producer`'s nodes into `group`.
    fn merge(&mut self, producer: usize, group: usize) {
        let moved = std::mem::take(&mut self.members[producer]);
        for &node in &moved {
            let _old = self.group_of.insert(node, group);
        }
        self.members[group].extend(moved);
    }
}
