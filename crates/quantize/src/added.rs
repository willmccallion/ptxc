//! What quantizing adds to a model: each tensor's grid, its quantized values
//! and the nodes that read them back, and where they go in its graph.

use crate::error::QuantizeError;
use crate::smooth_quant::InputGrid;
use crate::weight_matrices::Product;
use crate::weights::{channel_grids, floats_as, quantize_on};
use ptxc_core::{
    Affine, Axis, DType, Dim, Granularity, HostTensor, I4, QuantDType, QuantParams, Scale, Shape,
    TensorData, ZeroPoint,
};
use ptxc_graph::ValueName;
use ptxc_onnx::tensor_to_proto;
use ptxc_onnx_proto::attribute_proto::AttributeType;
use ptxc_onnx_proto::{AttributeProto, GraphProto, NodeProto, TensorProto};
use std::collections::{HashMap, HashSet};

/// The axis of a value's inputs to a product, as ONNX counts axes from the
/// last.
const INPUTS_AXIS: i64 = -1;

/// The names of a grid's initializers.
struct GridNames {
    scale: String,
    zero_point: String,
}

impl GridNames {
    fn of(tensor: &str) -> Self {
        Self { scale: format!("{tensor}_scale"), zero_point: format!("{tensor}_zero_point") }
    }

    /// The inputs of a node that quantizes `tensor` on the grid, or reads
    /// it back from there.
    fn after(&self, tensor: &str) -> Vec<String> {
        vec![tensor.to_owned(), self.scale.clone(), self.zero_point.clone()]
    }
}

/// The names a quantized tensor adds.
struct TensorNames {
    grid: GridNames,
    quantized: String,
    dequantized: String,
    /// What a graph output's producer writes once its dequantized values
    /// take the output's name.
    unquantized: String,
}

impl TensorNames {
    fn of(tensor: &str) -> Self {
        Self {
            grid: GridNames::of(tensor),
            quantized: format!("{tensor}_quantized"),
            dequantized: format!("{tensor}_dequantized"),
            unquantized: format!("{tensor}_unquantized"),
        }
    }
}

/// An activation's quantize and dequantize nodes.
struct Pair {
    tensor: String,
    quantize: NodeProto,
    dequantize: NodeProto,
    is_graph_output: bool,
}

/// What quantizing adds to the model.
#[derive(Default)]
pub(crate) struct Added {
    initializers: Vec<TensorProto>,
    /// Each weights' dequantization, which reads only initializers.
    weights: Vec<NodeProto>,
    pairs: Vec<Pair>,
    /// Each quantized tensor's readers' new input, by the tensor's name.
    replaced: HashMap<String, String>,
    /// The new input of each product that reads its value smoothed, by the
    /// name of its output.
    smoothed: HashMap<String, String>,
    /// The float weights the quantized ones replace.
    float_weights: HashSet<String>,
}

impl Added {
    /// The constant `weights`, called `name`, quantized on the grids of
    /// `params` and read back in `dtype`.
    pub(crate) fn add_weights(
        &mut self,
        name: &ValueName,
        (weights, dtype): (&HostTensor, DType),
        params: &QuantParams,
    ) -> Result<(), QuantizeError> {
        let names = TensorNames::of(name.as_str());
        let quantized = quantize_on(weights, params)?;
        let shape =
            params.granularity().maps_shape(weights.shape()).ok_or(QuantizeError::TooLarge)?;
        self.initializers.extend(grid_initializers((params, shape), &names.grid, dtype)?);
        self.initializers.push(tensor_to_proto(&quantized, &names.quantized)?);
        self.weights.push(dequantize_node(params, &names, &names.dequantized));
        let _ = self.float_weights.insert(name.as_str().to_owned());
        let _ = self.replaced.insert(name.as_str().to_owned(), names.dequantized);
        Ok(())
    }

    /// The pair quantizing the activation `name` on `scale` as the model
    /// runs.
    pub(crate) fn add_activation(
        &mut self,
        graph: &GraphProto,
        name: &ValueName,
        scale: Scale,
    ) -> Result<(), QuantizeError> {
        let params = one_grid(scale)?;
        let names = TensorNames::of(name.as_str());
        let tensor = name.as_str().to_owned();
        let is_graph_output =
            graph.output.iter().any(|output| output.name.as_deref() == Some(tensor.as_str()));
        let (source, dequantized) = if is_graph_output {
            (names.unquantized.clone(), tensor.clone())
        } else {
            (tensor.clone(), names.dequantized.clone())
        };
        self.initializers.extend(grid_initializers(
            (&params, Shape::scalar()),
            &names.grid,
            DType::F32,
        )?);
        let quantize = node("QuantizeLinear", names.grid.after(&source), &names.quantized);
        let dequantize = dequantize_node(&params, &names, &dequantized);
        if !is_graph_output {
            let _ = self.replaced.insert(tensor.clone(), dequantized);
        }
        self.pairs.push(Pair { tensor, quantize, dequantize, is_graph_output });
        Ok(())
    }

    /// The input of `product` quantized on `grid` as the model runs, and read
    /// back in `dtype` by it and the other products it is added for.
    pub(crate) fn add_smoothed_input(
        &mut self,
        product: &Product,
        grid: &InputGrid,
        dtype: DType,
    ) -> Result<(), QuantizeError> {
        let tensor = product.input.as_str();
        let names = TensorNames::of(tensor);
        let output = product.output.as_str().to_owned();
        let _ = self.smoothed.insert(output, names.dequantized.clone());
        if self.pairs.iter().any(|pair| pair.tensor == tensor) {
            return Ok(());
        }
        let own = channel_grids(grid.scales(), Axis::new(0))?;
        let inputs = u64::try_from(grid.scales().len()).map_err(|_| QuantizeError::TooLarge)?;
        let shape = Shape::new(vec![Dim::new(inputs)])?;
        self.initializers.extend(grid_initializers((&own, shape), &names.grid, dtype)?);
        let read_back = GridNames::of(&format!("{tensor}_smoothed"));
        let one = one_grid(grid.read_back())?;
        self.initializers.extend(grid_initializers((&one, Shape::scalar()), &read_back, dtype)?);
        let mut quantize = node("QuantizeLinear", names.grid.after(tensor), &names.quantized);
        quantize.attribute.push(int_attribute("axis", Some(INPUTS_AXIS)));
        let inputs = read_back.after(&names.quantized);
        let dequantize = node("DequantizeLinear", inputs, &names.dequantized);
        self.pairs.push(Pair {
            tensor: tensor.to_owned(),
            quantize,
            dequantize,
            is_graph_output: false,
        });
        Ok(())
    }

    /// Makes `graph` the quantized one.
    pub(crate) fn apply(self, graph: &mut GraphProto) -> Result<(), QuantizeError> {
        self.check_names(graph)?;
        self.rewire(graph);
        self.place(graph);
        Ok(())
    }

    /// The names quantizing adds to the model.
    fn added_names(&self) -> impl Iterator<Item = &String> {
        let initializers = self.initializers.iter().filter_map(|tensor| tensor.name.as_ref());
        let weights = self.weights.iter().flat_map(|node| &node.output);
        let pairs = self.pairs.iter().flat_map(|pair| {
            let renamed_or_dequantized = if pair.is_graph_output {
                &pair.quantize.input[0]
            } else {
                &pair.dequantize.output[0]
            };
            [&pair.quantize.output[0], renamed_or_dequantized]
        });
        initializers.chain(weights).chain(pairs)
    }

    /// Fails if a name quantizing adds is one the model already uses.
    fn check_names(&self, graph: &GraphProto) -> Result<(), QuantizeError> {
        let used: HashSet<&str> = graph
            .node
            .iter()
            .flat_map(|node| &node.output)
            .chain(graph.initializer.iter().filter_map(|tensor| tensor.name.as_ref()))
            .chain(graph.input.iter().filter_map(|input| input.name.as_ref()))
            .map(String::as_str)
            .collect();
        let taken = self.added_names().find(|name| used.contains(name.as_str()));
        taken.map_or(Ok(()), |name| Err(QuantizeError::NameTaken(name.clone())))
    }

    /// Makes every node reading a quantized tensor read its dequantized
    /// values, and a quantized graph output's producer write under a new
    /// name, so the output's dequantized values keep the output's name.
    fn rewire(&self, graph: &mut GraphProto) {
        let renamed: HashMap<&str, &str> = self
            .pairs
            .iter()
            .filter(|pair| pair.is_graph_output)
            .map(|pair| (pair.tensor.as_str(), pair.quantize.input[0].as_str()))
            .collect();
        for node in &mut graph.node {
            if let Some(smoothed) = node.output.first().and_then(|name| self.smoothed.get(name)) {
                node.input[0].clone_from(smoothed);
            }
            for input in &mut node.input {
                if let Some(replacement) = self.replaced.get(input.as_str()) {
                    input.clone_from(replacement);
                }
            }
            for output in &mut node.output {
                if let Some(&new) = renamed.get(output.as_str()) {
                    *output = new.to_owned();
                }
            }
        }
    }

    /// Orders the nodes so each pair runs just after its tensor is computed,
    /// the weights' dequantizations and the graph inputs' pairs first, and
    /// swaps the float weights for the quantized ones.
    fn place(self, graph: &mut GraphProto) {
        let mut pairs: HashMap<String, [NodeProto; 2]> = self
            .pairs
            .into_iter()
            .map(|pair| (pair.quantize.input[0].clone(), [pair.quantize, pair.dequantize]))
            .collect();
        let mut placed = self.weights;
        for input in graph.input.iter().filter_map(|input| input.name.as_ref()) {
            placed.extend(pairs.remove(input).into_iter().flatten());
        }
        for node in std::mem::take(&mut graph.node) {
            let after: Vec<NodeProto> =
                node.output.iter().filter_map(|output| pairs.remove(output)).flatten().collect();
            placed.push(node);
            placed.extend(after);
        }
        graph.node = placed;
        let is_float_weights =
            |name: Option<&String>| name.is_some_and(|name| self.float_weights.contains(name));
        graph.initializer.retain(|tensor| !is_float_weights(tensor.name.as_ref()));
        graph.input.retain(|input| !is_float_weights(input.name.as_ref()));
        graph.initializer.extend(self.initializers);
    }
}

/// The symmetric int8 grid of one `scale`.
fn one_grid(scale: Scale) -> Result<QuantParams, QuantizeError> {
    let map = Affine { scale, zero_point: ZeroPoint::new(0) };
    Ok(QuantParams::new(QuantDType::I8, Granularity::PerTensor(map))?)
}

/// The scale and zero point initializers of a grid's maps, which fill
/// `shape`. The scales are `dequantized`, the type ONNX gives the values read
/// back on them.
fn grid_initializers(
    (params, shape): (&QuantParams, Shape),
    names: &GridNames,
    dequantized: DType,
) -> Result<[TensorProto; 2], QuantizeError> {
    let maps = params.granularity().maps();
    let scales = floats_as(dequantized, maps.iter().map(|map| map.scale.get()).collect())?;
    let zero_points = match params.dtype() {
        QuantDType::I4 => TensorData::I4(vec![I4::default(); maps.len()]),
        _ => TensorData::I8(vec![0; maps.len()]),
    };
    let tensor = |data| HostTensor::new(shape.clone(), data).map_err(QuantizeError::from);
    Ok([
        tensor_to_proto(&tensor(scales)?, &names.scale)?,
        tensor_to_proto(&tensor(zero_points)?, &names.zero_point)?,
    ])
}

/// The `DequantizeLinear` of a tensor's quantized values on `params`,
/// writing `output`.
fn dequantize_node(params: &QuantParams, names: &TensorNames, output: &str) -> NodeProto {
    let mut dequantize = node("DequantizeLinear", names.grid.after(&names.quantized), output);
    match params.granularity() {
        Granularity::PerTensor(_) => {}
        Granularity::PerAxis { axis, .. } => {
            dequantize.attribute.push(int_attribute("axis", i64::try_from(axis.index()).ok()));
        }
        Granularity::PerBlock(blocks) => dequantize.attribute.extend([
            int_attribute("axis", i64::try_from(blocks.axis.index()).ok()),
            int_attribute("block_size", i64::try_from(blocks.block.get()).ok()),
        ]),
    }
    dequantize
}

fn int_attribute(name: &str, value: Option<i64>) -> AttributeProto {
    AttributeProto {
        name: Some(name.to_owned()),
        r#type: Some(AttributeType::Int as i32),
        i: value,
        ..AttributeProto::default()
    }
}

fn node(op_type: &str, input: Vec<String>, output: &str) -> NodeProto {
    NodeProto {
        op_type: Some(op_type.to_owned()),
        name: Some(output.to_owned()),
        input,
        output: vec![output.to_owned()],
        ..NodeProto::default()
    }
}
