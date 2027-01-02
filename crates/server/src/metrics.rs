//! `GET /metrics`: what an engine has done and holds, in the text format
//! monitoring systems scrape: the counters and gauges of its statistics
//! ([`ares_api::EngineStats`]) and the histograms of how long its requests
//! took ([`latency`]).

pub(crate) mod latency;

use ares_api::{DriveReads, ModelCopy};
use axum::extract::{Request, State};
use axum::http::{HeaderValue, header};
use axum::response::{IntoResponse, Response};

use crate::error::ApiError;
use crate::models::AcquireError;
use crate::routes::{App, model_in_query, wanted};

/// The gauge that says whether the model is loaded: the one metric of a
/// model that is not, which has no engine to count.
fn loaded_gauge(loaded: bool) -> String {
    format!(
        "# HELP ares_model_loaded Whether the model is loaded (its counters start again at a \
         load)\n# TYPE ares_model_loaded gauge\nares_model_loaded {}\n",
        u8::from(loaded)
    )
}

fn text(body: String) -> Response {
    ([(header::CONTENT_TYPE, HeaderValue::from_static("text/plain; version=0.0.4"))], body)
        .into_response()
}

/// `GET /metrics`: what an engine has done and holds, in the text format
/// monitoring systems scrape. The engine is the one of `?model=<id>`, or of
/// the only model there is. A model that is not loaded has none: it answers
/// with `ares_model_loaded 0` alone, so that a scraper does not take the
/// server for down.
pub(crate) async fn metrics(State(app): State<App>, request: Request) -> Response {
    let name = match wanted(&app, model_in_query(request.uri().query())) {
        Ok(name) => name,
        Err(error) => return error.into_response(),
    };
    let lease = match app.models.loaded(&name).await {
        Ok(lease) => lease,
        Err(AcquireError::NotLoaded { .. }) => return text(loaded_gauge(false)),
        Err(error) => return ApiError::from(error).into_response(),
    };
    // The engine may wait for the end of its step before it answers.
    let flight = lease.flight().clone();
    let drafting = drafting_gauges(lease.drafting()) + &load_gauges(&lease);
    let read = move || {
        let engine = lease.engine();
        (engine.stats(), engine.vram_held(), engine.drive_reads(), engine.model_copies())
    };
    let (stats, vram, drives, copies) = tokio::task::spawn_blocking(read).await.unwrap_or_default();
    let latency = &flight.latency;
    match stats {
        Some(stats) => {
            let flight = flight.counters_text();
            let resident = crate::resident::gauges();
            text(
                loaded_gauge(true)
                    + &drafting
                    + &vram_gauges(&vram)
                    + &drive_counters(&drives)
                    + &copy_gauges(&copies)
                    + &stats_text(&stats)
                    + &flight
                    + &latency.render()
                    + &resident,
            )
        }
        None => ApiError::unsupported("the engine keeps no statistics").into_response(),
    }
}

/// The VRAM the model's engine holds of each device now, by its own books (#312).
fn vram_gauges(held: &[(u32, u64)]) -> String {
    if held.is_empty() {
        return String::new();
    }
    let mut text = String::from(
        "# HELP ares_vram_bytes VRAM the model's engine holds of the device now, by its own \
         books: what its parts reserved, with the experts' slots as they are\n# TYPE \
         ares_vram_bytes gauge\n",
    );
    for (device, bytes) in held {
        text.push_str(&format!("ares_vram_bytes{{device=\"{device}\"}} {bytes}\n"));
    }
    text
}

/// What each drive gave the model while it ran: its experts and the rows of its n-gram table.
fn drive_counters(drives: &[DriveReads]) -> String {
    if drives.is_empty() {
        return String::new();
    }
    type Count = fn(&DriveReads) -> u64;
    let rows: [(&str, &str, Count); 6] = [
        ("drive_read_bytes_total", "Bytes the drive gave the model while it ran", |d| d.bytes),
        ("drive_reads_total", "Reads the drive gave them in", |d| d.chunks),
        ("drive_busy_microseconds_total", "Time in which the drive was asked for something", |d| {
            d.busy_ns / 1000
        }),
        ("drive_demand_reads_total", "Reads of the drive that a step waited for", |d| {
            d.demand_chunks
        }),
        (
            "drive_demand_read_microseconds_total",
            "Time those took from when the drive was asked, summed over them",
            |d| d.demand_ns / 1000,
        ),
        (
            "drive_files_dropped_total",
            "Files that stopped giving reads and are read from another copy since (--model-copy)",
            |d| d.files_dropped,
        ),
    ];
    let mut text = String::new();
    for (name, help, count) in rows {
        text.push_str(&format!("# HELP ares_{name} {help}\n# TYPE ares_{name} counter\n"));
        for drive in drives {
            text.push_str(&format!(
                "ares_{name}{{drive=\"{}\",reads=\"{}\"}} {}\n",
                drive.drive,
                drive.reads,
                count(drive)
            ));
        }
    }
    text
}

/// How much of the copies that the engine makes of its model on other drives (`--model-copy`) is
/// there.
fn copy_gauges(copies: &[ModelCopy]) -> String {
    if copies.is_empty() {
        return String::new();
    }
    type Bytes = fn(&ModelCopy) -> u64;
    let rows: [(&str, &str, Bytes); 2] = [
        ("model_copy_bytes", "Bytes the copy of a model's file on the drive is to hold", |c| {
            c.wanted
        }),
        ("model_copy_ready_bytes", "Bytes of that copy that are there and read from it", |c| {
            c.ready
        }),
    ];
    let mut text = String::new();
    for (name, help, bytes) in rows {
        text.push_str(&format!("# HELP ares_{name} {help}\n# TYPE ares_{name} gauge\n"));
        for copy in copies {
            let file = copy.file.replace('\\', "\\\\").replace('"', "\\\"").replace('\n', "\\n");
            text.push_str(&format!(
                "ares_{name}{{drive=\"{}\",file=\"{file}\"}} {}\n",
                copy.drive,
                bytes(copy)
            ));
        }
    }
    text
}

/// What the model's load left to know (#312): how long it took, and the RAM its engine may use.
fn load_gauges(lease: &crate::models::Lease) -> String {
    let loaded = lease.loaded_in();
    format!(
        "# HELP ares_last_load_seconds How long the model's load took\n# TYPE \
         ares_last_load_seconds gauge\nares_last_load_seconds {:.3}\n# HELP ares_ram_limit_bytes \
         The most RAM the model's engine may use (its share of --ram)\n# TYPE \
         ares_ram_limit_bytes gauge\nares_ram_limit_bytes {}\n",
        loaded.seconds,
        lease.ram_limit()
    )
}

/// The gauges of what a model drafts with: the drafters it drafts with, and those `--drafters`
/// names that its load left out (#302), which a scraper can alert on.
fn drafting_gauges(drafting: &crate::models::Drafting) -> String {
    let named_out = drafting.left_out.iter().filter(|out| out.named).count();
    format!(
        "# HELP ares_drafters_active Drafters the model drafts with\n# TYPE ares_drafters_active \
         gauge\nares_drafters_active {}\n# HELP ares_drafters_left_out Drafters --drafters names \
         that the load left out (/props says why)\n# TYPE ares_drafters_left_out gauge\n\
         ares_drafters_left_out {named_out}\n",
        drafting.active.len()
    )
}

/// The counters and gauges of `GET /metrics`.
fn stats_text(stats: &ares_api::EngineStats) -> String {
    let (ram, ssd) = (&stats.ram, &stats.ssd);
    let far = &stats.far_blocks;
    let rows: &[(&str, &str, &str, u64)] = &[
        (
            "cache_transfer_nanoseconds_total",
            "counter",
            "Time the step loop waited while the prompt cache moved state between the devices \
             and host memory, for RAM and the SSD alike",
            stats.cache_transfer_ns,
        ),
        (
            "cache_ram_pages",
            "gauge",
            "Pages of sequence state the prompt cache holds in RAM",
            ram.pages,
        ),
        ("cache_ram_bytes", "gauge", "Page-locked RAM the prompt cache's pages hold", ram.bytes),
        (
            "cache_ram_pages_in_total",
            "counter",
            "Pages that left the devices and were copied into the prompt cache in RAM",
            ram.pages_in,
        ),
        (
            "cache_ram_pages_read_total",
            "counter",
            "Pages a prompt took back to the devices from the prompt cache in RAM",
            ram.pages_read,
        ),
        (
            "cache_ram_pages_dropped_total",
            "counter",
            "Pages worth keeping that the prompt cache in RAM gave up unwritten",
            ram.pages_dropped,
        ),
        (
            "cache_ssd_pages_written_total",
            "counter",
            "Pages of sequence state the prompt cache wrote to SSD",
            ssd.pages_written,
        ),
        (
            "cache_ssd_checkpoints_written_total",
            "counter",
            "Checkpoints of recurrent state the prompt cache wrote to SSD",
            ssd.checkpoints_written,
        ),
        (
            "cache_ssd_written_bytes_total",
            "counter",
            "Bytes the prompt cache wrote to SSD",
            ssd.bytes_written,
        ),
        (
            "cache_ssd_written_bytes_day",
            "gauge",
            "Bytes written to the prompt cache's directory on SSD in the last 24 hours",
            ssd.bytes_written_day,
        ),
        (
            "cache_ssd_write_budget_bytes",
            "gauge",
            "The most bytes the prompt cache writes to SSD in a day (0: no limit)",
            ssd.write_budget,
        ),
        (
            "cache_ssd_writes_over_budget_total",
            "counter",
            "Pages and checkpoints the prompt cache did not write to SSD because its day's \
             write budget was spent",
            ssd.writes_over_budget,
        ),
        (
            "cache_ssd_write_nanoseconds_total",
            "counter",
            "Time the prompt cache's writer spent writing and syncing",
            ssd.write_ns,
        ),
        (
            "cache_ssd_pages_read_total",
            "counter",
            "Pages of sequence state the prompt cache read back from SSD",
            ssd.pages_read,
        ),
        (
            "cache_ssd_checkpoints_read_total",
            "counter",
            "Checkpoints of recurrent state the prompt cache read back from SSD",
            ssd.checkpoints_read,
        ),
        (
            "cache_ssd_read_bytes_total",
            "counter",
            "Bytes the prompt cache read back from SSD",
            ssd.bytes_read,
        ),
        (
            "cache_ssd_read_nanoseconds_total",
            "counter",
            "Time the prompt cache's readers spent reading and checking, summed",
            ssd.read_ns,
        ),
        ("cache_ssd_bytes", "gauge", "Bytes the model's store takes on SSD", ssd.store_bytes),
        (
            "cache_ssd_pending",
            "gauge",
            "Pages and checkpoints that wait to be written to SSD",
            ssd.pending,
        ),
        (
            "cache_ssd_checkpoints_skipped_total",
            "counter",
            "Checkpoints of recurrent state that were due on SSD and were given up unwritten",
            ssd.checkpoints_skipped,
        ),
        (
            "cache_ssd_behind_wait_nanoseconds_total",
            "counter",
            "Time the engine's steps waited for the prompt cache's writer",
            ssd.waited_ns,
        ),
        (
            "cache_ssd_behind_pages_dropped_total",
            "counter",
            "Pages worth keeping that were not written to SSD because the drive did not keep up",
            ssd.pages_behind,
        ),
        (
            "cache_ssd_behind_checkpoints_dropped_total",
            "counter",
            "Checkpoints of recurrent state that were not written to SSD because the drive did \
             not keep up",
            ssd.checkpoints_behind,
        ),
        (
            "cache_ssd_checkpoints_held_total",
            "counter",
            "Checkpoints of recurrent state the writer held back while a prompt waited or was computed",
            ssd.checkpoints_held,
        ),
        (
            "cache_ssd_checkpoints_kept_total",
            "counter",
            "Checkpoints of recurrent state brought back from the buffer they were written from, \
             without a read",
            ssd.checkpoints_kept,
        ),
        (
            "requests_finished_total",
            "counter",
            "Requests that ran to their end",
            stats.requests_finished,
        ),
        (
            "requests_cancelled_total",
            "counter",
            "Requests that were cancelled",
            stats.requests_cancelled,
        ),
        (
            "requests_refused_total",
            "counter",
            "Requests refused for lack of room",
            stats.requests_refused,
        ),
        (
            "requests_outranked_total",
            "counter",
            "Times a running request gave way to a request of a better priority",
            stats.requests_outranked,
        ),
        (
            "requests_displaced_total",
            "counter",
            "Requests in a full line refused because a request of a better priority came",
            stats.requests_displaced,
        ),
        ("steps_total", "counter", "Steps of the engine", stats.steps),
        (
            "graph_pieces_total",
            "counter",
            "Pieces of steps the devices ran as CUDA graphs",
            stats.graph_pieces,
        ),
        (
            "graph_instances_total",
            "counter",
            "Pieces of steps that needed a graph instance of their own instead of updating one",
            stats.graph_instances,
        ),
        (
            "graph_failures_total",
            "counter",
            "Graph instances the driver could not make at the first try",
            stats.graph_failures,
        ),
        (
            "far_block_reads_total",
            "counter",
            "Blocks of K and V beyond VRAM that the rows of steps read, a block counted for every \
             row that reads it",
            far.reads,
        ),
        (
            "far_block_hits_total",
            "counter",
            "Of the far blocks read, those read from a copy in VRAM that was there or that the \
             step made for another row",
            far.hits,
        ),
        (
            "far_block_copies_total",
            "counter",
            "Far blocks of K and V copied over the link into VRAM",
            far.copies,
        ),
        (
            "far_block_short_total",
            "counter",
            "Steps of a layer that missed more far blocks than the copies had slots for",
            far.short,
        ),
        (
            "far_block_in_place_total",
            "counter",
            "Of the far blocks read, those that got no copy and were read over the link",
            far.in_place,
        ),
        ("prompt_tokens_total", "counter", "Prompt tokens computed", stats.prompt_tokens),
        ("generated_tokens_total", "counter", "Tokens generated", stats.generated_tokens),
        ("drafts_proposed_total", "counter", "Draft tokens put to the test", stats.drafts_proposed),
        ("drafts_accepted_total", "counter", "Draft tokens accepted", stats.drafts_accepted),
        (
            "prefix_hits_total",
            "counter",
            "Starts of a request from cells the prefix cache held",
            stats.prefix_hits,
        ),
        (
            "cached_cells_total",
            "counter",
            "Cells taken from the prefix cache instead of computed",
            stats.cached_cells,
        ),
        (
            "replayed_rows_total",
            "counter",
            "Rows run again to rebuild recurrent state from cached cells",
            stats.replayed_rows,
        ),
        (
            "checkpoints_saved_total",
            "counter",
            "Checkpoints of recurrent state taken",
            stats.checkpoints_saved,
        ),
        (
            "checkpoints_restored_total",
            "counter",
            "Checkpoints restored by the start of a request",
            stats.checkpoints_restored,
        ),
        (
            "checkpoints_dropped_total",
            "counter",
            "Checkpoints given up for the budget or with their page",
            stats.checkpoints_dropped,
        ),
        (
            "page_copies_total",
            "counter",
            "Pages copied before a sequence wrote into a page that others read",
            stats.page_copies,
        ),
        (
            "pages_brought_near_total",
            "counter",
            "Pages of decoding sequences that came into VRAM from beyond it",
            stats.pages_brought_near,
        ),
        ("sequences", "gauge", "Sequences running", u64::from(stats.sequences)),
        (
            "requests_waiting",
            "gauge",
            "Requests in line for a sequence now",
            u64::from(stats.waiting),
        ),
        ("pages_free", "gauge", "Free pages of sequence state", u64::from(stats.pages_free)),
        ("pages", "gauge", "Pages of sequence state", u64::from(stats.pages)),
        (
            "cached_pages",
            "gauge",
            "Pages and tails the prefix cache holds",
            u64::from(stats.cached_pages),
        ),
        (
            "checkpoint_ram_bytes",
            "gauge",
            "Page-locked RAM held for checkpoints of recurrent state",
            stats.checkpoint_ram,
        ),
        ("expert_picks_total", "counter", "Experts the routers picked", stats.experts.picks),
        (
            "expert_hits_total",
            "counter",
            "Picked experts that were in a VRAM slot",
            stats.experts.hits,
        ),
        (
            "expert_misses_ram_total",
            "counter",
            "Picked experts that were not in a slot and were in the RAM tier",
            stats.experts.from_ram,
        ),
        (
            "expert_misses_disk_total",
            "counter",
            "Picked experts that were not in a slot and only in the model file",
            stats.experts.from_disk,
        ),
        (
            "expert_misses_on_their_way_total",
            "counter",
            "Picked experts that were not in a slot and already on their way",
            stats.experts.on_their_way,
        ),
        (
            "expert_cpu_total",
            "counter",
            "Experts the CPU computed instead of the device",
            stats.experts.cpu_experts,
        ),
        (
            "expert_uploads_total",
            "counter",
            "Experts uploaded to a VRAM slot",
            stats.experts.uploads,
        ),
        (
            "expert_read_in_place_total",
            "counter",
            "Experts the devices read where they lie in the RAM tier",
            stats.experts.read_in_place,
        ),
        (
            "expert_read_bytes_total",
            "counter",
            "Bytes of experts read from the model file",
            stats.experts.read_bytes,
        ),
        (
            "expert_reads_total",
            "counter",
            "Experts read from the model file, every kind of read",
            stats.experts.reads,
        ),
        (
            "expert_demand_reads_total",
            "counter",
            "Experts read from the model file into the RAM tier that a step waited for",
            stats.experts.demand_reads,
        ),
        (
            "expert_demand_read_microseconds_total",
            "counter",
            "Time the reads a step waited for took from their start to the bytes in RAM, summed",
            stats.experts.demand_read_us,
        ),
        (
            "expert_wait_microseconds_total",
            "counter",
            "Time layers waited for the experts they missed, summed over layers",
            stats.experts.wait_us,
        ),
        (
            "expert_wait_cpu_microseconds_total",
            "counter",
            "Wait of decode steps whose layers waited last for the CPU's sums",
            stats.experts.wait_last_us[0],
        ),
        (
            "expert_wait_ram_microseconds_total",
            "counter",
            "Wait of decode steps whose layers waited last for an upload from RAM",
            stats.experts.wait_last_us[1],
        ),
        (
            "expert_wait_file_microseconds_total",
            "counter",
            "Wait of decode steps whose layers waited last for a read of the file",
            stats.experts.wait_last_us[2],
        ),
        (
            "expert_wait_on_its_way_microseconds_total",
            "counter",
            "Wait of decode steps whose layers waited last for an expert on its way",
            stats.experts.wait_last_us[3],
        ),
        (
            "expert_predicted_total",
            "counter",
            "Experts the routers of later layers, applied early, named for a layer",
            stats.experts.predicted,
        ),
        (
            "expert_predicted_picked_total",
            "counter",
            "Predicted experts the layer's own router then picked",
            stats.experts.predicted_picked,
        ),
        (
            "expert_ahead_reads_total",
            "counter",
            "Predicted experts in no tier read from the model file ahead of their router",
            stats.experts.ahead_reads,
        ),
        (
            "expert_ahead_read_bytes_total",
            "counter",
            "Bytes of experts read ahead of their router",
            stats.experts.ahead_read_bytes,
        ),
        (
            "expert_ahead_used_total",
            "counter",
            "Experts read ahead that their router then picked",
            stats.experts.ahead_used,
        ),
        (
            "expert_ahead_wasted_total",
            "counter",
            "Experts read ahead that their router did not pick",
            stats.experts.ahead_wasted,
        ),
        (
            "expert_ram_tier_bytes",
            "gauge",
            "Page-locked RAM the tier of experts holds now",
            stats.experts.ram_tier_bytes,
        ),
        (
            "expert_transit_admitted_total",
            "counter",
            "Experts a wide step read from the model file that the RAM tier kept",
            stats.experts.transit_admitted,
        ),
        (
            "expert_transit_adopted_total",
            "counter",
            "Experts that took a VRAM slot from their transit slot",
            stats.experts.transit_adopted,
        ),
        (
            "expert_transit_guess_uploads_total",
            "counter",
            "Guesses of wide steps uploaded from the RAM tier before their layer's record",
            stats.experts.transit_guess_uploads,
        ),
        (
            "expert_transit_guess_uploads_used_total",
            "counter",
            "Guesses of wide steps uploaded before their record that the record named",
            stats.experts.transit_guess_uploads_used,
        ),
        ("expert_vram_experts", "gauge", "Experts in VRAM slots now", stats.experts.vram_experts),
        (
            "expert_ram_experts",
            "gauge",
            "Experts in the RAM tier now, copies of those in VRAM among them",
            stats.experts.ram_experts,
        ),
        (
            "expert_outside_experts",
            "gauge",
            "Experts in neither VRAM nor the RAM tier now: a pick of one reads the drive",
            stats.experts.outside_experts,
        ),
        (
            "expert_total_experts",
            "gauge",
            "The experts the model has over its layers: what the two gauges above are shares of",
            stats.experts.total_experts,
        ),
        (
            "ram_bytes",
            "gauge",
            "Page-locked RAM the model's engine holds now: the prompt cache's pages, the \
             checkpoints of recurrent state and the tier of experts",
            ram.bytes + stats.checkpoint_ram + stats.experts.ram_tier_bytes,
        ),
    ];
    let mut text = String::new();
    for &(name, kind, help, value) in rows {
        text.push_str(&format!(
            "# HELP ares_{name} {help}\n# TYPE ares_{name} {kind}\nares_{name} {value}\n"
        ));
    }
    text
}
