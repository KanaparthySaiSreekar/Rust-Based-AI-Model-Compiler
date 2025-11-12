//! Computation graph representation using directed acyclic graphs

use crate::{Operation, TensorInfo, Value};
use petgraph::graph::DiGraph;
use petgraph::visit::{EdgeRef, Topo};
use petgraph::Direction;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

pub use petgraph::graph::{NodeIndex, EdgeIndex};

/// Node in the computation graph
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum Node {
    /// Input to the graph
    Input {
        name: String,
        info: TensorInfo,
    },
    /// Operation node
    Operation(Operation),
    /// Output from the graph
    Output {
        name: String,
    },
    /// Constant value
    Constant {
        name: String,
        value: Value,
    },
}

impl Node {
    /// Returns the name of this node
    pub fn name(&self) -> &str {
        match self {
            Node::Input { name, .. } => name,
            Node::Operation(op) => &op.name,
            Node::Output { name } => name,
            Node::Constant { name, .. } => name,
        }
    }

    /// Returns true if this is an input node
    pub fn is_input(&self) -> bool {
        matches!(self, Node::Input { .. })
    }

    /// Returns true if this is an output node
    pub fn is_output(&self) -> bool {
        matches!(self, Node::Output { .. })
    }

    /// Returns true if this is a constant node
    pub fn is_constant(&self) -> bool {
        matches!(self, Node::Constant { .. })
    }

    /// Returns true if this is an operation node
    pub fn is_operation(&self) -> bool {
        matches!(self, Node::Operation(_))
    }
}

/// Edge in the computation graph (represents data flow)
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Edge {
    /// Optional tensor information for this edge
    pub info: Option<TensorInfo>,
    /// Output index from the source node (for multi-output ops)
    pub src_output_idx: usize,
    /// Input index to the destination node
    pub dst_input_idx: usize,
}

impl Default for Edge {
    fn default() -> Self {
        Self {
            info: None,
            src_output_idx: 0,
            dst_input_idx: 0,
        }
    }
}

/// Computation graph representing a neural network
#[derive(Debug, Clone)]
pub struct ComputeGraph {
    /// The underlying directed graph
    graph: DiGraph<Node, Edge>,
    /// Input nodes
    inputs: Vec<NodeIndex>,
    /// Output nodes
    outputs: Vec<NodeIndex>,
    /// Name to node index mapping
    name_to_node: HashMap<String, NodeIndex>,
    /// Graph metadata
    pub metadata: GraphMetadata,
}

/// Metadata about the computation graph
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct GraphMetadata {
    pub name: String,
    pub version: String,
    pub description: String,
    pub properties: HashMap<String, String>,
}

impl ComputeGraph {
    /// Creates a new empty computation graph
    pub fn new() -> Self {
        Self {
            graph: DiGraph::new(),
            inputs: Vec::new(),
            outputs: Vec::new(),
            name_to_node: HashMap::new(),
            metadata: GraphMetadata::default(),
        }
    }

    /// Adds an input node to the graph
    pub fn add_input(&mut self, name: impl Into<String>, info: TensorInfo) -> NodeIndex {
        let name = name.into();
        let node = Node::Input {
            name: name.clone(),
            info,
        };
        let idx = self.graph.add_node(node);
        self.inputs.push(idx);
        self.name_to_node.insert(name, idx);
        idx
    }

    /// Adds an output node to the graph
    pub fn add_output(&mut self, name: impl Into<String>, source: NodeIndex) -> NodeIndex {
        let name = name.into();
        let node = Node::Output { name: name.clone() };
        let idx = self.graph.add_node(node);
        self.outputs.push(idx);
        self.graph.add_edge(source, idx, Edge::default());
        self.name_to_node.insert(name, idx);
        idx
    }

    /// Adds an operation node to the graph
    pub fn add_operation(&mut self, op: Operation) -> NodeIndex {
        let name = op.name.clone();
        let idx = self.graph.add_node(Node::Operation(op));
        self.name_to_node.insert(name, idx);
        idx
    }

    /// Adds a constant node to the graph
    pub fn add_constant(&mut self, name: impl Into<String>, value: Value) -> NodeIndex {
        let name = name.into();
        let node = Node::Constant {
            name: name.clone(),
            value,
        };
        let idx = self.graph.add_node(node);
        self.name_to_node.insert(name, idx);
        idx
    }

    /// Adds an edge between two nodes
    pub fn add_edge(&mut self, from: NodeIndex, to: NodeIndex, edge: Edge) -> EdgeIndex {
        self.graph.add_edge(from, to, edge)
    }

    /// Adds a simple edge with default parameters
    pub fn connect(&mut self, from: NodeIndex, to: NodeIndex) -> EdgeIndex {
        self.add_edge(from, to, Edge::default())
    }

    /// Gets a node by index
    pub fn node(&self, idx: NodeIndex) -> Option<&Node> {
        self.graph.node_weight(idx)
    }

    /// Gets a mutable reference to a node
    pub fn node_mut(&mut self, idx: NodeIndex) -> Option<&mut Node> {
        self.graph.node_weight_mut(idx)
    }

    /// Gets a node by name
    pub fn get_node_by_name(&self, name: &str) -> Option<NodeIndex> {
        self.name_to_node.get(name).copied()
    }

    /// Returns all input nodes
    pub fn inputs(&self) -> &[NodeIndex] {
        &self.inputs
    }

    /// Returns all output nodes
    pub fn outputs(&self) -> &[NodeIndex] {
        &self.outputs
    }

    /// Returns the number of nodes in the graph
    pub fn node_count(&self) -> usize {
        self.graph.node_count()
    }

    /// Returns the number of edges in the graph
    pub fn edge_count(&self) -> usize {
        self.graph.edge_count()
    }

    /// Returns the predecessors of a node
    pub fn predecessors(&self, node: NodeIndex) -> Vec<NodeIndex> {
        self.graph
            .neighbors_directed(node, Direction::Incoming)
            .collect()
    }

    /// Returns the successors of a node
    pub fn successors(&self, node: NodeIndex) -> Vec<NodeIndex> {
        self.graph
            .neighbors_directed(node, Direction::Outgoing)
            .collect()
    }

    /// Returns edges going into a node
    pub fn incoming_edges(&self, node: NodeIndex) -> Vec<EdgeIndex> {
        self.graph
            .edges_directed(node, Direction::Incoming)
            .map(|e| e.id())
            .collect()
    }

    /// Returns edges coming out of a node
    pub fn outgoing_edges(&self, node: NodeIndex) -> Vec<EdgeIndex> {
        self.graph
            .edges_directed(node, Direction::Outgoing)
            .map(|e| e.id())
            .collect()
    }

    /// Returns edge data
    pub fn edge(&self, idx: EdgeIndex) -> Option<&Edge> {
        self.graph.edge_weight(idx)
    }

    /// Returns mutable edge data
    pub fn edge_mut(&mut self, idx: EdgeIndex) -> Option<&mut Edge> {
        self.graph.edge_weight_mut(idx)
    }

    /// Returns a topological ordering of the nodes
    pub fn topological_order(&self) -> Vec<NodeIndex> {
        let mut topo = Topo::new(&self.graph);
        let mut order = Vec::new();
        while let Some(node) = topo.next(&self.graph) {
            order.push(node);
        }
        order
    }

    /// Performs shape inference on the graph
    pub fn infer_shapes(&mut self) -> crate::Result<()> {
        let order = self.topological_order();

        for node_idx in order {
            if let Some(Node::Operation(op)) = self.node(node_idx) {
                // Collect input tensor info
                let mut input_infos = Vec::new();
                for pred_idx in self.predecessors(node_idx) {
                    if let Some(pred_node) = self.node(pred_idx) {
                        match pred_node {
                            Node::Input { info, .. } => {
                                input_infos.push(info.clone());
                            }
                            Node::Constant { value, .. } => {
                                if let Some(dtype) = value.dtype() {
                                    // Create a placeholder info for constants
                                    input_infos.push(TensorInfo::new(dtype, crate::Shape::scalar()));
                                }
                            }
                            Node::Operation(_) => {
                                // Get output shape from predecessor's outgoing edge
                                for edge_idx in self.outgoing_edges(pred_idx) {
                                    if let Some(edge) = self.edge(edge_idx) {
                                        if let Some(ref info) = edge.info {
                                            input_infos.push(info.clone());
                                            break;
                                        }
                                    }
                                }
                            }
                            _ => {}
                        }
                    }
                }

                // Infer output shapes
                let op = op.clone();
                let output_infos = op.infer_output_shapes(&input_infos)?;

                // Update outgoing edges with inferred shapes
                let outgoing = self.outgoing_edges(node_idx);
                for (i, edge_idx) in outgoing.iter().enumerate() {
                    if let Some(edge) = self.edge_mut(*edge_idx) {
                        if i < output_infos.len() {
                            edge.info = Some(output_infos[i].clone());
                        }
                    }
                }
            }
        }

        Ok(())
    }

    /// Validates the graph structure
    pub fn validate(&self) -> crate::Result<()> {
        // Check for cycles (should be DAG)
        if petgraph::algo::is_cyclic_directed(&self.graph) {
            return Err(crate::Error::GraphError(
                "Graph contains cycles".to_string(),
            ));
        }

        // Check that all inputs and outputs exist
        for &input_idx in &self.inputs {
            if self.node(input_idx).is_none() {
                return Err(crate::Error::GraphError("Invalid input node".to_string()));
            }
        }

        for &output_idx in &self.outputs {
            if self.node(output_idx).is_none() {
                return Err(crate::Error::GraphError("Invalid output node".to_string()));
            }
        }

        Ok(())
    }

    /// Removes a node from the graph
    pub fn remove_node(&mut self, idx: NodeIndex) -> Option<Node> {
        if let Some(node) = self.node(idx) {
            let name = node.name().to_string();
            self.name_to_node.remove(&name);
        }

        self.inputs.retain(|&i| i != idx);
        self.outputs.retain(|&i| i != idx);

        self.graph.remove_node(idx)
    }

    /// Returns an iterator over all nodes
    pub fn nodes(&self) -> impl Iterator<Item = (NodeIndex, &Node)> {
        self.graph.node_indices().filter_map(|idx| {
            self.graph.node_weight(idx).map(|node| (idx, node))
        })
    }
}

impl Default for ComputeGraph {
    fn default() -> Self {
        Self::new()
    }
}
