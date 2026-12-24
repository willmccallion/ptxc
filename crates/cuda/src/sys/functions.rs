//! The function-pointer table: each driver API function ptxc calls,
//! resolved from `libcuda.so.1` by its exported name. Where `cuda.h` maps a
//! name to a versioned symbol (`cuMemAlloc` to `cuMemAlloc_v2`), the table
//! uses the versioned one, as a compiled C caller would.

use super::library::Library;
use super::types::{
    CuContext, CuDevice, CuDevicePtr, CuEvent, CuFunction, CuGraph, CuGraphExec, CuGraphNode,
    CuJitOption, CuModule, CuResult, CuStream, CuStreamCaptureMode,
};
use std::ffi::{c_char, c_int, c_uint, c_ulonglong, c_void};

macro_rules! api {
    ($($(#[$doc:meta])* $field:ident = $symbol:literal: fn($($arg:ty),* $(,)?);)*) => {
        /// The resolved driver functions.
        pub(crate) struct Api {
            $($(#[$doc])* pub(crate) $field: unsafe extern "C" fn($($arg),*) -> CuResult,)*
        }

        impl Api {
            /// Resolves every function from `library`.
            pub(crate) fn resolve(library: &Library) -> Result<Self, String> {
                Ok(Self {$($field: {
                    let address = library.symbol($symbol)?;
                    // SAFETY: `$symbol` is exported by the CUDA driver with
                    // the C prototype `cuda.h` gives, which this signature
                    // transcribes.
                    unsafe {
                        std::mem::transmute::<
                            *mut c_void,
                            unsafe extern "C" fn($($arg),*) -> CuResult,
                        >(address.as_ptr())
                    }
                },)*})
            }
        }
    };
}

api! {
    /// `cuInit`.
    init = c"cuInit": fn(c_uint);
    /// `cuGetErrorName`.
    get_error_name = c"cuGetErrorName": fn(CuResult, *mut *const c_char);
    /// `cuDeviceGet`.
    device_get = c"cuDeviceGet": fn(*mut CuDevice, c_int);
    /// `cuDeviceGetAttribute`.
    device_get_attribute = c"cuDeviceGetAttribute": fn(*mut c_int, c_int, CuDevice);
    /// `cuDevicePrimaryCtxRetain`.
    primary_ctx_retain = c"cuDevicePrimaryCtxRetain": fn(*mut CuContext, CuDevice);
    /// `cuDevicePrimaryCtxGetState`.
    #[cfg_attr(
        not(all(test, feature = "gpu")),
        expect(dead_code, reason = "only the GPU tests read the state")
    )]
    primary_ctx_get_state = c"cuDevicePrimaryCtxGetState": fn(CuDevice, *mut c_uint, *mut c_int);
    /// `cuDevicePrimaryCtxRelease`.
    primary_ctx_release = c"cuDevicePrimaryCtxRelease_v2": fn(CuDevice);
    /// `cuCtxSetCurrent`.
    ctx_set_current = c"cuCtxSetCurrent": fn(CuContext);
    /// `cuModuleLoadDataEx`.
    module_load_data_ex = c"cuModuleLoadDataEx":
        fn(*mut CuModule, *const c_void, c_uint, *mut CuJitOption, *mut *mut c_void);
    /// `cuModuleUnload`.
    module_unload = c"cuModuleUnload": fn(CuModule);
    /// `cuModuleGetFunction`.
    module_get_function = c"cuModuleGetFunction": fn(*mut CuFunction, CuModule, *const c_char);
    /// `cuFuncGetParamInfo`.
    func_get_param_info = c"cuFuncGetParamInfo": fn(CuFunction, usize, *mut usize, *mut usize);
    /// `cuMemAlloc`.
    mem_alloc = c"cuMemAlloc_v2": fn(*mut CuDevicePtr, usize);
    /// `cuMemFree`.
    mem_free = c"cuMemFree_v2": fn(CuDevicePtr);
    /// `cuMemcpyHtoDAsync`.
    memcpy_htod_async = c"cuMemcpyHtoDAsync_v2": fn(CuDevicePtr, *const c_void, usize, CuStream);
    /// `cuMemcpyDtoHAsync`.
    memcpy_dtoh_async = c"cuMemcpyDtoHAsync_v2": fn(*mut c_void, CuDevicePtr, usize, CuStream);
    /// `cuMemcpyDtoDAsync`.
    memcpy_dtod_async = c"cuMemcpyDtoDAsync_v2": fn(CuDevicePtr, CuDevicePtr, usize, CuStream);
    /// `cuStreamCreate`.
    stream_create = c"cuStreamCreate": fn(*mut CuStream, c_uint);
    /// `cuStreamDestroy`.
    stream_destroy = c"cuStreamDestroy_v2": fn(CuStream);
    /// `cuStreamSynchronize`.
    stream_synchronize = c"cuStreamSynchronize": fn(CuStream);
    /// `cuStreamBeginCapture`.
    stream_begin_capture = c"cuStreamBeginCapture_v2": fn(CuStream, CuStreamCaptureMode);
    /// `cuStreamGetCaptureInfo`, without edge data: the null pointers skip
    /// what ptxc does not ask for.
    stream_get_capture_info = c"cuStreamGetCaptureInfo_v2": fn(
        CuStream,
        *mut c_int,
        *mut c_ulonglong,
        *mut CuGraph,
        *mut *const CuGraphNode,
        *mut usize,
    );
    /// `cuStreamUpdateCaptureDependencies`, without edge data.
    stream_update_capture_dependencies = c"cuStreamUpdateCaptureDependencies":
        fn(CuStream, *mut CuGraphNode, usize, c_uint);
    /// `cuStreamEndCapture`.
    stream_end_capture = c"cuStreamEndCapture": fn(CuStream, *mut CuGraph);
    /// `cuGraphInstantiate`.
    graph_instantiate = c"cuGraphInstantiateWithFlags": fn(*mut CuGraphExec, CuGraph, c_ulonglong);
    /// `cuGraphLaunch`.
    graph_launch = c"cuGraphLaunch": fn(CuGraphExec, CuStream);
    /// `cuGraphExecDestroy`.
    graph_exec_destroy = c"cuGraphExecDestroy": fn(CuGraphExec);
    /// `cuGraphDestroy`.
    graph_destroy = c"cuGraphDestroy": fn(CuGraph);
    /// `cuEventCreate`.
    event_create = c"cuEventCreate": fn(*mut CuEvent, c_uint);
    /// `cuEventDestroy`.
    event_destroy = c"cuEventDestroy_v2": fn(CuEvent);
    /// `cuEventRecord`.
    event_record = c"cuEventRecord": fn(CuEvent, CuStream);
    /// `cuEventSynchronize`.
    event_synchronize = c"cuEventSynchronize": fn(CuEvent);
    /// `cuEventElapsedTime`.
    event_elapsed_time = c"cuEventElapsedTime_v2": fn(*mut f32, CuEvent, CuEvent);
    /// `cuLaunchKernel`.
    launch_kernel = c"cuLaunchKernel": fn(
        CuFunction,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        CuStream,
        *mut *mut c_void,
        *mut *mut c_void,
    );
}
