//! The QDQ model: the source model with a `QuantizeLinear` and
//! `DequantizeLinear` pair on each quantized tensor, every reader of it
//! reading the dequantized values, as ONNX Runtime's QDQ quantizer writes
//! one, so every ONNX runtime reads it.

use crate::bias::raise_for_bias;
use crate::error::QuantizeError;
use crate::sites::{Sites, WeightSite, initializer};
use crate::threshold::Threshold;
use crate::weights::{channel_grids, channel_scales, quantize_on};
use ptxc_core::{
    Affine, Dim, Granularity, HostTensor, QuantDType, QuantParams, Scale, Shape, TensorData,
    ZeroPoint,
};
use ptxc_graph::ValueName;
use ptxc_onnx::{tensor_from_proto, tensor_to_proto};
use ptxc_onnx_proto::AttributeProto;
use ptxc_onnx_proto::attribute_proto::AttributeType;
use ptxc_onnx_proto::{GraphProto, ModelProto, NodeProto, TensorProto};
use std::collections::{HashMap, HashSet};
use std::path::Path;

/// Each calibrated activation's threshold, by name.
pub type Thresholds = HashMap<ValueName, Threshold>;

/// `model` with its `sites` quantized: activations per tensor on their
/// `thresholds`, weights per channel, read from `model_dir` if external.
pub fn quantized_model(
    model: &ModelProto,
    sites: &Sites,
    thresholds: &Thresholds,
    model_dir: Option<&Path>,
) -> Result<ModelProto, QuantizeError> {
    let mut quantized = model.clone();
    let graph = quantized.graph.as_mut().ok_or(QuantizeError::NoGraph)?;
    let mut added = Added::default();
    for site in sites.weights() {
        added.add_weights(graph, site, thresholds, model_dir)?;
    }
    for name in sites.activations() {
        added.add_activation(graph, name, thresholds)?;
    }
    added.check_names(graph)?;
    added.rewire(graph);
    added.place(graph);
    Ok(quantized)
}

/// The scale an activation is quantized with.
fn activation_scale(thresholds: &Thresholds, name: &ValueName) -> Result<Scale, QuantizeError> {
    let threshold =
        thresholds.get(name).ok_or_else(|| QuantizeError::Uncalibrated(name.clone()))?;
    Ok(threshold.int8_scale())
}

/// The names a quantized tensor adds.
struct TensorNames {
    scale: String,
    zero_point: String,
    quantized: String,
    dequantized: String,
    /// What a graph output's producer writes once its dequantized values
    /// take the output's name.
    unquantized: String,
}

impl TensorNames {
    fn of(tensor: &str) -> Self {
        Self {
            scale: format!("{tensor}_scale"),
            zero_point: format!("{tensor}_zero_point"),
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
struct Added {
    initializers: Vec<TensorProto>,
    /// Each weights' dequantization, which reads only initializers.
    weights: Vec<NodeProto>,
    pairs: Vec<Pair>,
    /// Each quantized tensor's readers' new input, by the tensor's name.
    replaced: HashMap<String, String>,
    /// The float weights the quantized ones replace.
    float_weights: HashSet<String>,
}

impl Added {
    /// The weights of `site`, on grids raised for its bias if it has one.
    fn add_weights(
        &mut self,
        graph: &GraphProto,
        site: &WeightSite,
        thresholds: &Thresholds,
        model_dir: Option<&Path>,
    ) -> Result<(), QuantizeError> {
        let weights = read_initializer(graph, &site.name, model_dir)?;
        let mut scales = channel_scales(&weights, site.axis)?;
        if let Some(bias) = &site.bias {
            let values = read_initializer(graph, &bias.name, model_dir)?;
            let TensorData::F32(values) = values.data() else {
                return Err(QuantizeError::NotF32(values.dtype()));
            };
            raise_for_bias(&mut scales, activation_scale(thresholds, &bias.input)?, values);
        }
        let params = channel_grids(&scales, site.axis)?;
        let names = TensorNames::of(site.name.as_str());
        self.initializers.extend(grid_initializers(&params, &names)?);
        self.initializers
            .push(tensor_to_proto(&quantize_on(&weights, &params)?, &names.quantized)?);
        self.weights.push(dequantize_node(&params, &names, &names.dequantized));
        let _ = self.float_weights.insert(site.name.as_str().to_owned());
        let _ = self.replaced.insert(site.name.as_str().to_owned(), names.dequantized);
        Ok(())
    }

    /// The pair quantizing the activation `name` as the model runs.
    fn add_activation(
        &mut self,
        graph: &GraphProto,
        name: &ValueName,
        thresholds: &Thresholds,
    ) -> Result<(), QuantizeError> {
        let map =
            Affine { scale: activation_scale(thresholds, name)?, zero_point: ZeroPoint::new(0) };
        let params = QuantParams::new(QuantDType::I8, Granularity::PerTensor(map))?;
        let names = TensorNames::of(name.as_str());
        let tensor = name.as_str().to_owned();
        let is_graph_output =
            graph.output.iter().any(|output| output.name.as_deref() == Some(tensor.as_str()));
        let (source, dequantized) = if is_graph_output {
            (names.unquantized.clone(), tensor.clone())
        } else {
            (tensor.clone(), names.dequantized.clone())
        };
        self.initializers.extend(grid_initializers(&params, &names)?);
        let inputs = vec![source, names.scale.clone(), names.zero_point.clone()];
        let quantize = node("QuantizeLinear", inputs, &names.quantized);
        let dequantize = dequantize_node(&params, &names, &dequantized);
        if !is_graph_output {
            let _ = self.replaced.insert(tensor.clone(), dequantized);
        }
        self.pairs.push(Pair { tensor, quantize, dequantize, is_graph_output });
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

fn read_initializer(
    graph: &GraphProto,
    name: &ValueName,
    model_dir: Option<&Path>,
) -> Result<HostTensor, QuantizeError> {
    let proto = initializer(graph, name.as_str())
        .ok_or_else(|| QuantizeError::MissingInitializer(name.clone()))?;
    Ok(tensor_from_proto(proto, model_dir)?)
}

/// The scale and zero point initializers of `params`: scalars for a
/// per-tensor grid, vectors for a per-channel one.
fn grid_initializers(
    params: &QuantParams,
    names: &TensorNames,
) -> Result<[TensorProto; 2], QuantizeError> {
    let (maps, shape): (&[Affine], Shape) = match params.granularity() {
        Granularity::PerTensor(map) => (std::slice::from_ref(map), Shape::scalar()),
        Granularity::PerAxis { maps, .. } => {
            let channels = u64::try_from(maps.len()).map_err(|_| QuantizeError::TooLarge)?;
            (maps, Shape::vector(Dim::new(channels)))
        }
    };
    let scales = TensorData::F32(maps.iter().map(|map| map.scale.get()).collect());
    let zero_points = TensorData::I8(vec![0; maps.len()]);
    let tensor = |data| HostTensor::new(shape.clone(), data).map_err(QuantizeError::from);
    Ok([
        tensor_to_proto(&tensor(scales)?, &names.scale)?,
        tensor_to_proto(&tensor(zero_points)?, &names.zero_point)?,
    ])
}

/// The `DequantizeLinear` of a tensor's quantized values on `params`,
/// writing `output`.
fn dequantize_node(params: &QuantParams, names: &TensorNames, output: &str) -> NodeProto {
    let inputs = vec![names.quantized.clone(), names.scale.clone(), names.zero_point.clone()];
    let mut dequantize = node("DequantizeLinear", inputs, output);
    if let Granularity::PerAxis { axis, .. } = params.granularity() {
        dequantize.attribute.push(AttributeProto {
            name: Some("axis".to_owned()),
            r#type: Some(AttributeType::Int as i32),
            i: i64::try_from(axis.index()).ok(),
            ..AttributeProto::default()
        });
    }
    dequantize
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
