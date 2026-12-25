//! The part of the CUDA driver API the engine uses, bound at run time: to NVIDIA's driver, or to
//! AMD's HIP, which has the same calls.
//!
//! `libcuda.so.1` ships with the NVIDIA driver, not with the toolkit, so
//! binding it with `dlopen` lets one binary start on machines without CUDA
//! (and report that) instead of failing to link. Signatures follow `cuda.h`
//! of CUDA 13; where the header maps a name to a versioned symbol
//! (`cuMemAlloc` -> `cuMemAlloc_v2`), the versioned symbol is bound.
//!
//! The same table is filled from `libamdhip64` on an AMD card: each function names its HIP
//! symbol beside CUDA's. Where HIP takes the same arguments with the same numbers (the flags,
//! the attributes of functions, the error codes, the structs of virtual memory), HIP's function
//! stands in the table itself; where it does not, an adapter of [`crate::hip`] does, in braces.
//! The rest of the crate calls through the table and does not know the vendor.

#![allow(non_camel_case_types, non_snake_case)]

use std::ffi::{c_char, c_int, c_uint, c_void};

use libloading::Library;

use crate::hip;

pub(crate) type CUresult = c_int;
pub(crate) type CUdevice = c_int;
pub(crate) type CUdeviceptr = u64;
pub(crate) type CUcontext = *mut c_void;
pub(crate) type CUmodule = *mut c_void;
pub(crate) type CUfunction = *mut c_void;
pub(crate) type CUstream = *mut c_void;
pub(crate) type CUevent = *mut c_void;
pub(crate) type CUgraph = *mut c_void;
pub(crate) type CUgraphExec = *mut c_void;
pub(crate) type CUgraphNode = *mut c_void;

/// `CUgraphExecUpdateResultInfo`: why an update of a graph's instance failed.
#[repr(C)]
#[derive(Debug)]
pub(crate) struct CUgraphExecUpdateResultInfo {
    pub result: c_int,
    pub error_node: CUgraphNode,
    pub error_from_node: CUgraphNode,
}

pub(crate) type CUmemGenericAllocationHandle = u64;

/// `CUmemLocation`: a device by its ordinal (`CU_MEM_LOCATION_TYPE_DEVICE`).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct CUmemLocation {
    pub kind: c_int,
    pub id: c_int,
}

/// `CUmemAllocationProp`: memory of one device, no handle to share it.
#[repr(C)]
pub(crate) struct CUmemAllocationProp {
    pub kind: c_int,
    pub requested_handle_types: c_int,
    pub location: CUmemLocation,
    pub win32_handle_meta_data: *mut c_void,
    /// `allocFlags`: compression type, RDMA, usage, reserved; all 0.
    pub alloc_flags: [u8; 8],
}

/// `CUmemAccessDesc`.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct CUmemAccessDesc {
    pub location: CUmemLocation,
    pub flags: c_int,
}

pub(crate) const CU_MEM_ALLOCATION_TYPE_PINNED: c_int = 1;
pub(crate) const CU_MEM_LOCATION_TYPE_DEVICE: c_int = 1;
pub(crate) const CU_MEM_ACCESS_FLAGS_PROT_READWRITE: c_int = 3;
pub(crate) const CU_MEM_ALLOC_GRANULARITY_MINIMUM: c_int = 0;

pub(crate) const CUDA_SUCCESS: CUresult = 0;
pub(crate) const CUDA_ERROR_NOT_READY: CUresult = 600;
pub(crate) const CUDA_ERROR_PEER_ACCESS_ALREADY_ENABLED: CUresult = 704;
pub(crate) const CUDA_ERROR_PRIMARY_CONTEXT_ACTIVE: CUresult = 708;
/// The errors a kernel leaves in its context for good (`cuda.h`: the process "must be terminated
/// and relaunched"): an illegal address, a launch that timed out, a hardware stack error, an
/// illegal instruction, a misaligned address, an invalid address space, an invalid program counter
/// and a launch that failed.
pub(crate) const CONTEXT_FATAL_ERRORS: [CUresult; 8] = [700, 702, 714, 715, 716, 717, 718, 719];
pub(crate) const CUDA_ERROR_GRAPH_EXEC_UPDATE_FAILURE: CUresult = 910;

pub(crate) const CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT: c_int = 16;
pub(crate) const CU_DEVICE_ATTRIBUTE_PCI_BUS_ID: c_int = 33;
pub(crate) const CU_DEVICE_ATTRIBUTE_PCI_DEVICE_ID: c_int = 34;
pub(crate) const CU_DEVICE_ATTRIBUTE_MEMORY_CLOCK_RATE: c_int = 36;
pub(crate) const CU_DEVICE_ATTRIBUTE_GLOBAL_MEMORY_BUS_WIDTH: c_int = 37;
pub(crate) const CU_DEVICE_ATTRIBUTE_PCI_DOMAIN_ID: c_int = 50;
pub(crate) const CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE: c_int = 38;
pub(crate) const CU_DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_BLOCK_OPTIN: c_int = 97;
pub(crate) const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR: c_int = 75;
pub(crate) const CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR: c_int = 76;

pub(crate) const CU_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK: c_int = 0;
pub(crate) const CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES: c_int = 1;
pub(crate) const CU_FUNC_ATTRIBUTE_NUM_REGS: c_int = 4;
pub(crate) const CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES: c_int = 8;

/// `CUtensorMap`: what a tensor copy knows of the matrix it copies tiles of.
#[repr(C, align(64))]
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct CUtensorMap(pub [u64; 16]);

pub(crate) const CU_TENSOR_MAP_SWIZZLE_NONE: c_int = 0;
pub(crate) const CU_TENSOR_MAP_SWIZZLE_64B: c_int = 2;
pub(crate) const CU_TENSOR_MAP_L2_PROMOTION_NONE: c_int = 0;
pub(crate) const CU_TENSOR_MAP_L2_PROMOTION_L2_128B: c_int = 2;

pub(crate) const CU_DEVICE_P2P_ATTRIBUTE_PERFORMANCE_RANK: c_int = 1;
pub(crate) const CU_DEVICE_P2P_ATTRIBUTE_ACCESS_SUPPORTED: c_int = 2;

pub(crate) const CU_MEMHOSTALLOC_PORTABLE: c_uint = 1;
pub(crate) const CU_MEMHOSTALLOC_DEVICEMAP: c_uint = 2;
pub(crate) const CU_MEMHOSTREGISTER_PORTABLE: c_uint = 1;
pub(crate) const CU_MEMHOSTREGISTER_DEVICEMAP: c_uint = 2;
pub(crate) const CU_MEMHOSTREGISTER_READ_ONLY: c_uint = 8;
pub(crate) const CU_STREAM_NON_BLOCKING: c_uint = 1;
pub(crate) const CU_EVENT_DISABLE_TIMING: c_uint = 2;
/// `CU_STREAM_CAPTURE_MODE_RELAXED`: a capture that forbids no call of other code.
pub(crate) const CU_STREAM_CAPTURE_MODE_RELAXED: c_int = 2;
/// `CU_EVENT_RECORD_EXTERNAL`: a record inside a capture that records the event itself when
/// the graph runs, for the host and for streams outside the graph.
pub(crate) const CU_EVENT_RECORD_EXTERNAL: c_uint = 1;

/// The function of the HIP column of the table: a symbol of the library, or an adapter.
macro_rules! hip_function {
    ($library:ident, $signature:ty, $symbol:literal) => {
        // SAFETY: the caller of `bind_hip` guarantees this is libamdhip64, whose symbol of this
        // name takes these arguments (hip_runtime_api.h).
        unsafe {
            *$library.get::<$signature>(concat!($symbol, "\0").as_bytes()).map_err(|_| $symbol)?
        }
    };
    ($library:ident, $signature:ty, {$adapter:path}) => {
        $adapter as $signature
    };
}

/// HIP's name of a function of the table for a message: its symbol; for one with an adapter
/// none, since the adapter calls another (`hip_call` has the names of those).
macro_rules! hip_name {
    ($symbol:literal) => {
        Some($symbol)
    };
    ({$adapter:path}) => {
        None
    };
}

macro_rules! driver_api {
    ($( fn $name:ident = $symbol:literal, $hip:tt ( $($arg:ty),* ); )*) => {
        /// The bound driver functions. The library stays loaded for as long
        /// as this table exists, which keeps the function pointers valid.
        pub(crate) struct Api {
            _library: Library,
            $( pub(crate) $name: unsafe extern "C" fn($($arg),*) -> CUresult, )*
        }

        impl Api {
            /// Binds every function, or returns the name of the first symbol
            /// that is missing.
            ///
            /// # Safety
            ///
            /// `library` must be the CUDA driver library; the symbols are
            /// trusted to have the signatures declared here.
            pub(crate) unsafe fn bind(library: Library) -> Result<Self, &'static str> {
                $(
                    // SAFETY: the caller guarantees this is libcuda, whose
                    // symbol of this name has this signature (cuda.h).
                    let $name = unsafe {
                        *library
                            .get::<unsafe extern "C" fn($($arg),*) -> CUresult>(
                                concat!($symbol, "\0").as_bytes(),
                            )
                            .map_err(|_| $symbol)?
                    };
                )*
                Ok(Self { _library: library, $($name),* })
            }

            /// Binds every function to HIP's, or returns the name of the first symbol that is
            /// missing. The adapters need [`hip::bind`] first.
            ///
            /// # Safety
            ///
            /// `library` must be AMD's HIP runtime (`libamdhip64`); the symbols are trusted to
            /// have the signatures declared here.
            pub(crate) unsafe fn bind_hip(library: Library) -> Result<Self, &'static str> {
                $(
                    let $name = hip_function!(
                        library, unsafe extern "C" fn($($arg),*) -> CUresult, $hip
                    );
                )*
                Ok(Self { _library: library, $($name),* })
            }
        }

        /// The functions of the table: CUDA's symbol, and HIP's where it has the same form.
        const NAMES: &[(&str, Option<&str>)] = &[$( ($symbol, hip_name!($hip)) ),*];
    };
}

/// What HIP calls the function `call` of CUDA, for the messages on AMD's cards.
pub(crate) fn hip_call(call: &'static str) -> &'static str {
    let named = |symbol: &str| symbol == call || symbol.trim_end_matches("_v2") == call;
    if let Some((_, Some(hip))) = NAMES.iter().find(|(cuda, _)| named(cuda)) {
        return hip;
    }
    match call {
        "cuDeviceGetAttribute" => "hipDeviceGetAttribute",
        "cuDeviceGetP2PAttribute" => "hipDeviceGetP2PAttribute",
        "cuDevicePrimaryCtxSetFlags" => "hipSetDeviceFlags",
        "cuCtxSetCurrent" => "hipSetDevice",
        "cuCtxEnablePeerAccess" => "hipDeviceEnablePeerAccess",
        "cuMemHostRegister" => "hipHostRegister",
        "cuMemcpyAsync" => "hipMemcpyAsync",
        "cuMemcpyPeerAsync" => "hipMemcpyPeerAsync",
        "cuGraphExecUpdate" => "hipGraphExecUpdate",
        other => other,
    }
}

driver_api! {
    fn init = "cuInit", "hipInit"(c_uint);
    fn get_error_name = "cuGetErrorName", "hipDrvGetErrorName"(CUresult, *mut *const c_char);
    fn get_error_string = "cuGetErrorString", "hipDrvGetErrorString"(CUresult, *mut *const c_char);

    fn device_get_count = "cuDeviceGetCount", "hipGetDeviceCount"(*mut c_int);
    fn device_get = "cuDeviceGet", "hipDeviceGet"(*mut CUdevice, c_int);
    fn device_get_name = "cuDeviceGetName", "hipDeviceGetName"(*mut c_char, c_int, CUdevice);
    fn device_get_uuid = "cuDeviceGetUuid_v2", "hipDeviceGetUuid"(*mut [u8; 16], CUdevice);
    fn device_total_mem = "cuDeviceTotalMem_v2", "hipDeviceTotalMem"(*mut usize, CUdevice);
    fn device_get_attribute = "cuDeviceGetAttribute", {hip::device_get_attribute}(
        *mut c_int, c_int, CUdevice
    );
    fn device_can_access_peer = "cuDeviceCanAccessPeer", "hipDeviceCanAccessPeer"(
        *mut c_int, CUdevice, CUdevice
    );
    fn device_get_p2p_attribute = "cuDeviceGetP2PAttribute", {hip::device_get_p2p_attribute}(
        *mut c_int, c_int, CUdevice, CUdevice
    );

    fn primary_ctx_set_flags = "cuDevicePrimaryCtxSetFlags_v2", {hip::primary_ctx_set_flags}(
        CUdevice, c_uint
    );
    fn primary_ctx_retain = "cuDevicePrimaryCtxRetain", {hip::primary_ctx_retain}(
        *mut CUcontext, CUdevice
    );
    fn primary_ctx_release = "cuDevicePrimaryCtxRelease_v2", {hip::primary_ctx_release}(CUdevice);
    fn ctx_set_current = "cuCtxSetCurrent", {hip::ctx_set_current}(CUcontext);
    fn ctx_synchronize = "cuCtxSynchronize", "hipDeviceSynchronize"();
    fn ctx_enable_peer_access = "cuCtxEnablePeerAccess", {hip::ctx_enable_peer_access}(
        CUcontext, c_uint
    );

    fn mem_get_info = "cuMemGetInfo_v2", "hipMemGetInfo"(*mut usize, *mut usize);
    fn mem_alloc = "cuMemAlloc_v2", "hipMalloc"(*mut CUdeviceptr, usize);
    fn mem_free = "cuMemFree_v2", "hipFree"(CUdeviceptr);
    fn mem_host_alloc = "cuMemHostAlloc", "hipHostMalloc"(*mut *mut c_void, usize, c_uint);
    fn mem_free_host = "cuMemFreeHost", "hipHostFree"(*mut c_void);
    fn mem_host_register = "cuMemHostRegister_v2", {hip::mem_host_register}(*mut c_void, usize, c_uint);
    fn mem_host_unregister = "cuMemHostUnregister", "hipHostUnregister"(*mut c_void);
    fn mem_host_get_device_pointer = "cuMemHostGetDevicePointer_v2", "hipHostGetDevicePointer"(
        *mut CUdeviceptr, *mut c_void, c_uint
    );

    fn mem_get_allocation_granularity =
        "cuMemGetAllocationGranularity", "hipMemGetAllocationGranularity"(
        *mut usize, *const CUmemAllocationProp, c_int
    );
    fn mem_address_reserve = "cuMemAddressReserve", "hipMemAddressReserve"(
        *mut CUdeviceptr, usize, usize, CUdeviceptr, u64
    );
    fn mem_address_free = "cuMemAddressFree", "hipMemAddressFree"(CUdeviceptr, usize);
    fn mem_create = "cuMemCreate", "hipMemCreate"(
        *mut CUmemGenericAllocationHandle, usize, *const CUmemAllocationProp, u64
    );
    fn mem_release = "cuMemRelease", "hipMemRelease"(CUmemGenericAllocationHandle);
    fn mem_map = "cuMemMap", "hipMemMap"(
        CUdeviceptr, usize, usize, CUmemGenericAllocationHandle, u64
    );
    fn mem_unmap = "cuMemUnmap", "hipMemUnmap"(CUdeviceptr, usize);
    fn mem_set_access = "cuMemSetAccess", "hipMemSetAccess"(
        CUdeviceptr, usize, *const CUmemAccessDesc, usize
    );

    fn memcpy_htod = "cuMemcpyHtoD_v2", "hipMemcpyHtoD"(CUdeviceptr, *const c_void, usize);
    fn memcpy_dtoh = "cuMemcpyDtoH_v2", "hipMemcpyDtoH"(*mut c_void, CUdeviceptr, usize);
    fn memcpy_htod_async = "cuMemcpyHtoDAsync_v2", "hipMemcpyHtoDAsync"(
        CUdeviceptr, *const c_void, usize, CUstream
    );
    fn memcpy_dtoh_async = "cuMemcpyDtoHAsync_v2", "hipMemcpyDtoHAsync"(
        *mut c_void, CUdeviceptr, usize, CUstream
    );
    fn memcpy_dtod_async = "cuMemcpyDtoDAsync_v2", "hipMemcpyDtoDAsync"(
        CUdeviceptr, CUdeviceptr, usize, CUstream
    );
    fn memcpy_async = "cuMemcpyAsync", {hip::memcpy_async}(
        CUdeviceptr, CUdeviceptr, usize, CUstream
    );
    fn memcpy_peer_async = "cuMemcpyPeerAsync", {hip::memcpy_peer_async}(
        CUdeviceptr, CUcontext, CUdeviceptr, CUcontext, usize, CUstream
    );
    fn memset_d8_async = "cuMemsetD8Async", "hipMemsetD8Async"(CUdeviceptr, u8, usize, CUstream);

    fn module_load_data = "cuModuleLoadData", "hipModuleLoadData"(*mut CUmodule, *const c_void);
    fn module_unload = "cuModuleUnload", "hipModuleUnload"(CUmodule);
    fn module_get_function = "cuModuleGetFunction", "hipModuleGetFunction"(
        *mut CUfunction, CUmodule, *const c_char
    );
    fn launch_kernel = "cuLaunchKernel", "hipModuleLaunchKernel"(
        CUfunction, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, CUstream,
        *mut *mut c_void, *mut *mut c_void
    );

    fn func_set_attribute = "cuFuncSetAttribute", "hipFuncSetAttribute"(CUfunction, c_int, c_int);
    fn func_get_attribute = "cuFuncGetAttribute", "hipFuncGetAttribute"(
        *mut c_int, c_int, CUfunction
    );
    fn occupancy_max_active_blocks =
        "cuOccupancyMaxActiveBlocksPerMultiprocessor",
        "hipModuleOccupancyMaxActiveBlocksPerMultiprocessor"(
        *mut c_int, CUfunction, c_int, usize
    );

    fn stream_create = "cuStreamCreateWithPriority", "hipStreamCreateWithPriority"(
        *mut CUstream, c_uint, c_int
    );
    fn stream_destroy = "cuStreamDestroy_v2", "hipStreamDestroy"(CUstream);
    fn stream_synchronize = "cuStreamSynchronize", "hipStreamSynchronize"(CUstream);
    fn stream_query = "cuStreamQuery", "hipStreamQuery"(CUstream);
    fn stream_wait_event = "cuStreamWaitEvent", "hipStreamWaitEvent"(CUstream, CUevent, c_uint);

    fn event_create = "cuEventCreate", "hipEventCreateWithFlags"(*mut CUevent, c_uint);
    fn event_destroy = "cuEventDestroy_v2", "hipEventDestroy"(CUevent);
    fn event_record = "cuEventRecord", "hipEventRecord"(CUevent, CUstream);
    fn event_record_with_flags = "cuEventRecordWithFlags", "hipEventRecordWithFlags"(
        CUevent, CUstream, c_uint
    );
    fn event_query = "cuEventQuery", "hipEventQuery"(CUevent);
    fn event_synchronize = "cuEventSynchronize", "hipEventSynchronize"(CUevent);
    fn event_elapsed_time = "cuEventElapsedTime_v2", "hipEventElapsedTime"(
        *mut f32, CUevent, CUevent
    );

    fn stream_begin_capture = "cuStreamBeginCapture_v2", "hipStreamBeginCapture"(CUstream, c_int);
    fn stream_end_capture = "cuStreamEndCapture", "hipStreamEndCapture"(CUstream, *mut CUgraph);
    fn graph_get_nodes = "cuGraphGetNodes", "hipGraphGetNodes"(
        CUgraph, *mut CUgraphNode, *mut usize
    );
    fn graph_destroy = "cuGraphDestroy", "hipGraphDestroy"(CUgraph);
    fn graph_instantiate = "cuGraphInstantiateWithFlags", "hipGraphInstantiateWithFlags"(
        *mut CUgraphExec, CUgraph, u64
    );
    fn graph_exec_update = "cuGraphExecUpdate_v2", {hip::graph_exec_update}(
        CUgraphExec, CUgraph, *mut CUgraphExecUpdateResultInfo
    );
    fn graph_upload = "cuGraphUpload", "hipGraphUpload"(CUgraphExec, CUstream);
    fn graph_launch = "cuGraphLaunch", "hipGraphLaunch"(CUgraphExec, CUstream);
    fn graph_exec_destroy = "cuGraphExecDestroy", "hipGraphExecDestroy"(CUgraphExec);

    fn tensor_map_encode_tiled = "cuTensorMapEncodeTiled", {hip::tensor_map_encode_tiled}(
        *mut CUtensorMap, c_int, c_uint, *mut c_void, *const u64, *const u64, *const c_uint,
        *const c_uint, c_int, c_int, c_int, c_int
    );
}
