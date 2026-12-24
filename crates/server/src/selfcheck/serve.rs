//! One model served as `ares --model` serves it: loaded by the server's own
//! loader, behind the server's own routes on a port of this machine that the
//! system picks, so that every number of the self-check is what a client of
//! the server gets.

use std::sync::Arc;
use std::time::Instant;

use tokio::net::TcpListener;
use tokio::sync::oneshot;
use tokio::task::JoinHandle;

use super::client::Client;
use crate::load::DeviceLoader;
use crate::models::{AcquireError, Models, SystemClock};
use crate::options::ModelOptions;
use crate::preset::Presets;
use crate::{Config, serve_models};

/// A model that is loaded and served.
pub(crate) struct Served {
    pub client: Client,
    /// The id requests name.
    pub id: String,
    /// From the start of the load to the model's first request.
    pub load_seconds: f64,
    /// VRAM this process held on each device once the model was loaded, by
    /// NVML's count: `(ordinal, bytes)`.
    pub vram: Vec<(u32, u64)>,
    models: Arc<Models>,
    stop: oneshot::Sender<()>,
    serving: JoinHandle<std::io::Result<()>>,
}

/// Loads the model of `options` and serves it. The load's refusal or failure
/// is the error, with the server's reason.
pub(crate) async fn serve(options: ModelOptions) -> Result<Served, String> {
    let presets = Presets::single(options);
    let id = presets.models[0].id.clone();
    let models = Arc::new(Models::start(
        presets,
        Arc::new(DeviceLoader::default()),
        Arc::new(SystemClock::default()),
    ));
    let begun = Instant::now();
    let loaded = models.wait_loaded(&id).await;
    let load_seconds = begun.elapsed().as_secs_f64();
    if let Err(error) = loaded {
        models.shutdown().await;
        return Err(match error {
            AcquireError::Failed { reason, .. } | AcquireError::Restarting { reason } => reason,
            other => format!("{other:?}"),
        });
    }
    let vram = vram_of_process();
    let listener = TcpListener::bind(("127.0.0.1", 0))
        .await
        .map_err(|e| format!("cannot listen on a port of 127.0.0.1: {e}"))?;
    let address = listener.local_addr().map_err(|e| format!("cannot read the address: {e}"))?;
    let (stop, stopped) = oneshot::channel::<()>();
    let serving = tokio::spawn(serve_models(
        listener,
        models.clone(),
        Config::default(),
        async move {
            let _ = stopped.await;
        },
        std::future::pending(),
    ));
    Ok(Served { client: Client::new(address), id, load_seconds, vram, models, stop, serving })
}

impl Served {
    /// Stops serving and unloads the model; returns the seconds the unload
    /// took.
    pub(crate) async fn close(self) -> f64 {
        let _ = self.stop.send(());
        let _ = self.serving.await;
        let begun = Instant::now();
        self.models.shutdown().await;
        begun.elapsed().as_secs_f64()
    }
}

/// What this process holds on each CUDA or HIP device now, where NVML or the amdgpu driver says.
fn vram_of_process() -> Vec<(u32, u64)> {
    let Some(vendor) = ares_cuda::chosen_vendor() else { return Vec::new() };
    let Ok(devices) = ares_cuda::devices_of(vendor) else { return Vec::new() };
    devices
        .iter()
        .filter_map(|info| {
            let used = ares_cuda::device_use(info.pci).ok()?;
            (used.own > 0).then_some((info.ordinal, used.own))
        })
        .collect()
}
