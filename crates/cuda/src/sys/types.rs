//! Driver API handle and enum types, as `cuda.h` declares them.

use std::ffi::{c_int, c_uint, c_void};

/// `CUresult`: 0 is success, anything else names an error.
pub(crate) type CuResult = c_int;

/// `CUDA_SUCCESS`.
pub(crate) const CUDA_SUCCESS: CuResult = 0;

/// `CUDA_ERROR_INVALID_VALUE`, which `cuFuncGetParamInfo` returns past the
/// last parameter.
pub(crate) const CUDA_ERROR_INVALID_VALUE: CuResult = 1;

/// `CUdevice`: a device ordinal as the driver numbers it.
pub(crate) type CuDevice = c_int;

/// `CUdeviceptr`: a device address.
pub(crate) type CuDevicePtr = u64;

/// `CUjit_option`.
pub(crate) type CuJitOption = c_int;

/// `CU_JIT_ERROR_LOG_BUFFER`: where the JIT writes its error log.
pub(crate) const CU_JIT_ERROR_LOG_BUFFER: CuJitOption = 5;

/// `CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES`: that buffer's size.
pub(crate) const CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES: CuJitOption = 6;

/// `CU_DEVICE_ATTRIBUTE_CLOCK_RATE`: the SMs' peak clock, in kHz.
pub(crate) const CU_DEVICE_ATTRIBUTE_CLOCK_RATE: c_int = 13;

/// `CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT`.
pub(crate) const CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT: c_int = 16;

/// `CU_DEVICE_ATTRIBUTE_MEMORY_CLOCK_RATE`: the memory's peak clock, in kHz.
pub(crate) const CU_DEVICE_ATTRIBUTE_MEMORY_CLOCK_RATE: c_int = 36;

/// `CU_DEVICE_ATTRIBUTE_GLOBAL_MEMORY_BUS_WIDTH`, in bits.
pub(crate) const CU_DEVICE_ATTRIBUTE_GLOBAL_MEMORY_BUS_WIDTH: c_int = 37;

/// `CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR`.
pub(crate) const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR: c_int = 75;

/// `CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR`.
pub(crate) const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR: c_int = 76;

/// `CU_STREAM_NON_BLOCKING`: a stream that never synchronizes with the
/// legacy default stream, so no work queued there, by any thread or
/// library, depends on it or on a capture it holds.
pub(crate) const CU_STREAM_NON_BLOCKING: c_uint = 1;

/// `CU_EVENT_DEFAULT`: an event that records timing.
pub(crate) const CU_EVENT_DEFAULT: c_uint = 0;

/// `CUstreamCaptureMode`.
pub(crate) type CuStreamCaptureMode = c_int;

/// `CU_STREAM_CAPTURE_MODE_THREAD_LOCAL`: while this thread captures, only
/// it is barred from calls a capture cannot hold; other threads' captures
/// and calls are left alone.
pub(crate) const CU_STREAM_CAPTURE_MODE_THREAD_LOCAL: CuStreamCaptureMode = 1;

/// `CU_STREAM_SET_CAPTURE_DEPENDENCIES`: the nodes given replace those the
/// stream's next work follows.
pub(crate) const CU_STREAM_SET_CAPTURE_DEPENDENCIES: c_uint = 1;

macro_rules! handles {
    ($($(#[$doc:meta])* $name:ident),* $(,)?) => {$(
        $(#[$doc])*
        #[repr(transparent)]
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        pub(crate) struct $name(pub(crate) *mut c_void);

        impl $name {
            /// The null handle, for out-parameters the driver fills in.
            pub(crate) const fn null() -> Self {
                Self(std::ptr::null_mut())
            }
        }

        // SAFETY: the driver API is thread-safe, and its handles may be used
        // from any thread; this type only carries the handle value.
        unsafe impl Send for $name {}
        // SAFETY: as above; a shared handle is only passed back to the driver.
        unsafe impl Sync for $name {}
    )*};
}

handles! {
    /// `CUcontext`.
    CuContext,
    /// `CUmodule`.
    CuModule,
    /// `CUfunction`.
    CuFunction,
    /// `CUstream`.
    CuStream,
    /// `CUevent`.
    CuEvent,
    /// `CUgraph`.
    CuGraph,
    /// `CUgraphExec`.
    CuGraphExec,
}

/// `CUgraphNode`. Only the thread recording a graph uses its nodes, so
/// unlike the other handles it stays on one thread.
#[repr(transparent)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct CuGraphNode(*mut c_void);
