//! CUDA graphs: the work a stream would run, recorded once ([`Stream::begin_capture`],
//! [`Stream::end_capture`]) and launched as one item ([`GraphExec::launch`]).
//!
//! A graph keeps every kernel's arguments as they were when it was recorded and reads its
//! buffers when it runs: what changes between two launches must be data in device memory, or
//! the instance is brought up to date from a graph of the same shape recorded again
//! ([`GraphExec::update`]). A device runs the kernels of a graph with less time between them
//! than the same kernels launched one by one on a stream.

use crate::device::Device;
use crate::error::Result;
use crate::stream::Stream;
use crate::sys::*;

impl Stream {
    /// Records the work enqueued on this stream from now on into a graph instead of running
    /// it, until [`Stream::end_capture`]. Other code may call the driver meanwhile (the relaxed
    /// mode); what this stream waits for or what other streams join must end inside the
    /// capture.
    pub fn begin_capture(&self) -> Result<()> {
        let driver = self.device().bind()?;
        // SAFETY: the stream is alive while `self` is.
        driver.check("cuStreamBeginCapture", unsafe {
            (driver.api.stream_begin_capture)(self.raw(), CU_STREAM_CAPTURE_MODE_RELAXED)
        })
    }

    /// Ends the capture that [`Stream::begin_capture`] began: the graph of what was enqueued.
    pub fn end_capture(&self) -> Result<Graph> {
        let driver = self.device().bind()?;
        let mut raw: CUgraph = std::ptr::null_mut();
        // SAFETY: the stream is alive; the pointer is valid for one handle.
        driver.check("cuStreamEndCapture", unsafe {
            (driver.api.stream_end_capture)(self.raw(), &mut raw)
        })?;
        Ok(Graph { device: self.device().clone(), raw })
    }
}

impl crate::stream::Event {
    /// [`Event::record`](crate::Event::record) on a stream that is being recorded into a graph
    /// ([`Stream::begin_capture`]): the graph records the event itself each time it runs, so
    /// the host and streams outside the graph can wait for that point of it. Outside a capture
    /// it is a record like any other.
    pub fn record_in_graph(&self, stream: &Stream) -> Result<()> {
        let driver = self.device().bind()?;
        // SAFETY: both handles are alive.
        driver.check("cuEventRecordWithFlags", unsafe {
            (driver.api.event_record_with_flags)(self.raw(), stream.raw(), CU_EVENT_RECORD_EXTERNAL)
        })
    }
}

/// Recorded work, destroyed when dropped.
#[derive(Debug)]
pub struct Graph {
    device: Device,
    raw: CUgraph,
}

// SAFETY: a graph handle may be used from any thread, one at a time.
unsafe impl Send for Graph {}

impl Graph {
    /// How many nodes (kernels, copies, waits) the graph has.
    pub fn nodes(&self) -> Result<usize> {
        let driver = self.device.bind()?;
        let mut count = 0usize;
        // SAFETY: a null array asks for the count only.
        driver.check("cuGraphGetNodes", unsafe {
            (driver.api.graph_get_nodes)(self.raw, std::ptr::null_mut(), &mut count)
        })?;
        Ok(count)
    }

    /// An instance of the graph that can be launched.
    pub fn instantiate(&self) -> Result<GraphExec> {
        let driver = self.device.bind()?;
        let mut raw: CUgraphExec = std::ptr::null_mut();
        // SAFETY: the graph is alive; the pointer is valid for one handle.
        driver.check("cuGraphInstantiate", unsafe {
            (driver.api.graph_instantiate)(&mut raw, self.raw, 0)
        })?;
        Ok(GraphExec { device: self.device.clone(), raw })
    }
}

impl Drop for Graph {
    fn drop(&mut self) {
        if let Ok(driver) = self.device.bind() {
            // SAFETY: the handle came from cuStreamEndCapture and is destroyed once.
            unsafe { (driver.api.graph_destroy)(self.raw) };
        }
    }
}

/// An instance of a graph, destroyed when dropped.
#[derive(Debug)]
pub struct GraphExec {
    device: Device,
    raw: CUgraphExec,
}

// SAFETY: an instance's handle may be used from any thread, one at a time.
unsafe impl Send for GraphExec {}

impl GraphExec {
    /// Takes the arguments of every node from `graph`, which must have this instance's shape
    /// (the same nodes in the same order, only their arguments changed). Returns false, and
    /// leaves the instance as it was, when the shapes differ. Launches already enqueued keep
    /// what they had.
    pub fn update(&self, graph: &Graph) -> Result<bool> {
        let driver = self.device.bind()?;
        let mut info = CUgraphExecUpdateResultInfo {
            result: 0,
            error_node: std::ptr::null_mut(),
            error_from_node: std::ptr::null_mut(),
        };
        // SAFETY: both handles are alive; the pointer is valid for the info.
        let code = unsafe { (driver.api.graph_exec_update)(self.raw, graph.raw, &mut info) };
        if code == CUDA_ERROR_GRAPH_EXEC_UPDATE_FAILURE {
            return Ok(false);
        }
        driver.check("cuGraphExecUpdate", code).map(|()| true)
    }

    /// Moves the instance onto the device ahead of its first launch.
    pub fn upload(&self, stream: &Stream) -> Result<()> {
        let driver = self.device.bind()?;
        // SAFETY: both handles are alive.
        driver.check("cuGraphUpload", unsafe { (driver.api.graph_upload)(self.raw, stream.raw()) })
    }

    /// Enqueues the whole graph on `stream`.
    pub fn launch(&self, stream: &Stream) -> Result<()> {
        let driver = self.device.bind()?;
        // SAFETY: both handles are alive.
        driver.check("cuGraphLaunch", unsafe { (driver.api.graph_launch)(self.raw, stream.raw()) })
    }
}

impl Drop for GraphExec {
    fn drop(&mut self) {
        if let Ok(driver) = self.device.bind() {
            // SAFETY: the handle came from cuGraphInstantiate and is destroyed once.
            unsafe { (driver.api.graph_exec_destroy)(self.raw) };
        }
    }
}
