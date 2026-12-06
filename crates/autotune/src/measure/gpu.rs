//! Measures candidates on the GPU: each is run on its workload's inputs
//! and checked against the workload's default schedule there before it is
//! timed with events, as BENCHMARKING.md times kernels.

use super::inputs::generated;
use super::measurer::{Candidate, MeasureError, Measurer};
use ptxc_codegen::generate;
use ptxc_core::{ByteSize, DType, ElementCount, HostTensor, Microseconds, SizeError, TensorData};
use ptxc_cuda::{BlockDim, Context, CudaError, DeviceBuffer, Function, GridDim, Stream};
use ptxc_loop::{Access, ComputeDef, IterKind, LoweredKernel};
use ptxc_schedule::{WorkloadKey, default_schedule};
use ptxc_target::{BlockCount, Target, ThreadsPerBlock};
use ptxc_testkit::compare::{Tolerance, compare_outputs};
use std::collections::HashMap;
use std::fmt;
use std::num::NonZeroU32;
use std::sync::Arc;

/// How often a candidate is launched before it is timed, and how often it
/// is timed, its median taken.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Timing {
    /// Untimed launches first.
    pub warmups: u32,
    /// Timed launches.
    pub repeats: NonZeroU32,
}

impl Timing {
    /// A few warmups and enough repeats for a stable median.
    pub const DEFAULT: Self = Self { warmups: 3, repeats: NonZeroU32::MIN.saturating_add(19) };
}

/// A workload's inputs on the device and its default schedule's outputs.
struct Reference {
    inputs: Vec<DeviceBuffer>,
    outputs: Vec<HostTensor>,
}

/// A measurer on one device's context and stream.
pub struct GpuMeasurer {
    context: Context,
    stream: Stream,
    target: Target,
    timing: Timing,
    references: HashMap<WorkloadKey, Reference>,
}

impl GpuMeasurer {
    /// A measurer on `context`, for kernels generated for `target`.
    pub fn new(context: Context, target: Target, timing: Timing) -> Result<Self, CudaError> {
        let stream = context.stream()?;
        Ok(Self { context, stream, target, timing, references: HashMap::new() })
    }

    /// `candidate`'s median latency, once its outputs match its workload's
    /// reference.
    fn measure_one(&mut self, candidate: &Candidate) -> Result<Microseconds, MeasureError> {
        let key = WorkloadKey::of(&candidate.workload);
        if !self.references.contains_key(&key) {
            let reference = self.reference(&candidate.workload)?;
            let _new = self.references.insert(key, reference);
        }
        let loaded = self.load(&candidate.kernel)?;
        let reference = &self.references[&key];
        let outputs = self.outputs(&loaded, &reference.inputs)?;
        let reduced = reduction_length(&candidate.workload);
        compare_outputs(&outputs, &reference.outputs, |dtype| {
            Tolerance::for_dtype(dtype).for_reduction(reduced)
        })?;
        self.time(&loaded, &reference.inputs)
    }

    /// `workload`'s inputs, on the device, and its default schedule's
    /// outputs from them.
    fn reference(&self, workload: &Arc<ComputeDef>) -> Result<Reference, MeasureError> {
        let kernel = default_schedule(Arc::clone(workload), &self.target)?.lower();
        let inputs = workload
            .inputs()
            .iter()
            .map(|input| {
                let count = host_length(input.shape.element_count().get())?;
                self.upload(&generated(input.dtype, count))
            })
            .collect::<Result<Vec<_>, _>>()?;
        let loaded = self.load(&kernel)?;
        let outputs = self.outputs(&loaded, &inputs)?;
        Ok(Reference { inputs, outputs })
    }

    /// `data` in a new device buffer.
    fn upload(&self, data: &TensorData) -> Result<DeviceBuffer, MeasureError> {
        let bytes = data.to_le_bytes();
        let length = u64::try_from(bytes.len()).map_err(|_| MeasureError::TooLarge)?;
        // NOTE: the driver refuses zero-byte allocations; an empty tensor
        // gets one byte no kernel touches.
        let mut buffer = self.context.alloc(ByteSize::new(length.max(1)))?;
        if !bytes.is_empty() {
            self.stream.copy_from_host(&bytes, &mut buffer)?;
        }
        Ok(buffer)
    }

    /// `kernel` generated, loaded, and given its output buffers.
    fn load(&self, kernel: &LoweredKernel) -> Result<Loaded, MeasureError> {
        let module = self.context.load_ptx(&generate(kernel, &self.target)?.to_string())?;
        let function = module.function(kernel.name())?;
        let outputs = output_sizes(kernel)?
            .into_iter()
            .map(|(dtype, bytes)| {
                let buffer = self.context.alloc(ByteSize::new(bytes.get().max(1)))?;
                Ok(Output { dtype, bytes, buffer })
            })
            .collect::<Result<Vec<_>, CudaError>>()?;
        Ok(Loaded { kernel: kernel.clone(), function, outputs })
    }

    /// `loaded`'s outputs after one launch on `inputs`.
    fn outputs(
        &self,
        loaded: &Loaded,
        inputs: &[DeviceBuffer],
    ) -> Result<Vec<HostTensor>, MeasureError> {
        loaded.launch(inputs, &self.stream)?;
        self.stream.synchronize()?;
        loaded
            .outputs
            .iter()
            .map(|output| {
                let mut host = vec![0_u8; host_length(output.bytes.get())?];
                if !host.is_empty() {
                    self.stream.copy_to_host(&output.buffer, &mut host)?;
                }
                Ok(HostTensor::vector(TensorData::from_le_bytes(output.dtype, &host)?))
            })
            .collect()
    }

    /// The median of `loaded`'s timed launches on `inputs`, after its
    /// warmups.
    fn time(&self, loaded: &Loaded, inputs: &[DeviceBuffer]) -> Result<Microseconds, MeasureError> {
        for _ in 0..self.timing.warmups {
            loaded.launch(inputs, &self.stream)?;
        }
        let (start, end) = (self.context.event()?, self.context.event()?);
        let mut samples = Vec::new();
        for _ in 0..self.timing.repeats.get() {
            start.record(&self.stream)?;
            loaded.launch(inputs, &self.stream)?;
            end.record(&self.stream)?;
            end.synchronize()?;
            samples.push(end.elapsed_since(&start)?.get());
        }
        Ok(Microseconds::new(median(samples)))
    }
}

impl fmt::Debug for GpuMeasurer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "GpuMeasurer({} references, {:?})", self.references.len(), self.timing)
    }
}

impl Measurer for GpuMeasurer {
    fn measure(&mut self, candidates: &[Candidate]) -> Vec<Result<Microseconds, MeasureError>> {
        candidates.iter().map(|candidate| self.measure_one(candidate)).collect()
    }
}

/// A kernel loaded on the device, with its output buffers.
struct Loaded {
    kernel: LoweredKernel,
    function: Function,
    outputs: Vec<Output>,
}

/// A buffer on the device that a kernel writes an output to.
struct Output {
    dtype: DType,
    bytes: ByteSize,
    buffer: DeviceBuffer,
}

impl Loaded {
    /// Queues one launch on `inputs`, its parameters in the kernel's order.
    fn launch(&self, inputs: &[DeviceBuffer], stream: &Stream) -> Result<(), CudaError> {
        let launch = self.kernel.launch();
        let [gx, gy, gz] = launch.grid.map(BlockCount::get);
        let [bx, by, bz] = launch.block.map(ThreadsPerBlock::get);
        let mut call =
            self.function.launch().grid(GridDim::new(gx, gy, gz)).block(BlockDim::new(bx, by, bz));
        let (mut read, mut written) = (inputs.iter(), self.outputs.iter());
        for param in self.kernel.params() {
            let buffer = match param.access {
                Access::Read => read.next(),
                Access::Write => written.next().map(|output| &output.buffer),
            };
            if let Some(buffer) = buffer {
                call = call.arg(buffer);
            }
        }
        call.launch(stream)
    }
}

/// The type and size of each buffer `kernel` writes, in its parameters'
/// order.
fn output_sizes(kernel: &LoweredKernel) -> Result<Vec<(DType, ByteSize)>, SizeError> {
    let written = kernel.params().iter().filter(|param| param.access == Access::Write);
    written
        .map(|param| {
            let buffer = &kernel.buffers()[param.buffer];
            Ok((buffer.dtype, buffer.size.in_bytes(buffer.dtype)?))
        })
        .collect()
}

/// The middle of `samples`, the upper of two middles; `samples` holds one
/// for each of `Timing::repeats`, never zero.
fn median(mut samples: Vec<f64>) -> f64 {
    samples.sort_by(f64::total_cmp);
    samples[samples.len() / 2]
}

/// `count` as a host length, or `TooLarge` past the host's address space.
fn host_length(count: u64) -> Result<usize, MeasureError> {
    usize::try_from(count).map_err(|_| MeasureError::TooLarge)
}

/// The values `workload` sums into each output: the product of its
/// reduction axes' extents, or 1.
fn reduction_length(workload: &ComputeDef) -> ElementCount {
    let reduced = workload.iter_vars().iter().filter(|axis| axis.kind == IterKind::Reduce);
    ElementCount::new(reduced.map(|axis| axis.extent.get()).product())
}

#[cfg(test)]
mod tests {
    use super::{median, output_sizes, reduction_length};
    use ptxc_core::{ByteSize, DType, Dim, ElementCount, Shape};
    use ptxc_loop::{
        ComputeBuilder, ComputeDef, ComputeName, ReduceOp, TensorExpr, TensorName, VarName,
    };
    use ptxc_target::{SmVersion, preset};
    use std::sync::Arc;

    /// `out[i] = sum over k of a[i, k]` over 8 rows of 16, f32.
    fn row_sums() -> Arc<ComputeDef> {
        let mut compute = ComputeBuilder::new(ComputeName::new("row_sums"));
        let shape = Shape::new(vec![Dim::new(8), Dim::new(16)]).unwrap();
        let input = compute.input(TensorName::new("a"), DType::F32, shape);
        let (_, i) = compute.spatial(VarName::new("i"), Dim::new(8));
        let (k_axis, k) = compute.reduce_axis(VarName::new("k"), Dim::new(16));
        let body = Box::new(TensorExpr::load(input, vec![i, k]));
        let sum = TensorExpr::Reduce { op: ReduceOp::Sum, axes: vec![k_axis], body };
        compute.output(TensorName::new("out"), sum);
        Arc::new(compute.finish().unwrap())
    }

    #[test]
    fn the_median_is_the_middle_sample_in_order() {
        assert_eq!(median(vec![3.0, 1.0, 5.0, 2.0, 4.0]), 3.0);
        assert_eq!(median(vec![4.0, 1.0, 3.0, 2.0]), 3.0);
    }

    #[test]
    fn a_workload_sums_the_extents_of_its_reduction_axes() {
        assert_eq!(reduction_length(&row_sums()), ElementCount::new(16));
    }

    #[test]
    fn a_kernel_s_outputs_are_the_buffers_it_writes() {
        let target = preset(SmVersion::SM_89).unwrap();
        let kernel = ptxc_schedule::default_schedule(row_sums(), &target).unwrap().lower();

        assert_eq!(output_sizes(&kernel).unwrap(), [(DType::F32, ByteSize::new(8 * 4))]);
    }
}
