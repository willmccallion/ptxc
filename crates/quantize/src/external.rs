//! Tensors a model keeps in files beside it.

use crate::error::QuantizeError;
use ptxc_onnx::{tensor_from_proto, tensor_to_proto};
use ptxc_onnx_proto::tensor_proto::DataLocation;
use ptxc_onnx_proto::{GraphProto, TensorProto};
use std::path::Path;

/// Reads each initializer of `graph` kept in a file in `model_dir` into the
/// graph, so the model can be written to another directory.
pub(crate) fn embed_external(
    graph: &mut GraphProto,
    model_dir: Option<&Path>,
) -> Result<(), QuantizeError> {
    for tensor in graph.initializer.iter_mut().filter(|tensor| is_external(tensor)) {
        let name = tensor.name.clone().unwrap_or_default();
        *tensor = tensor_to_proto(&tensor_from_proto(tensor, model_dir)?, &name)?;
    }
    Ok(())
}

fn is_external(tensor: &TensorProto) -> bool {
    tensor.data_location == Some(DataLocation::External as i32)
}
