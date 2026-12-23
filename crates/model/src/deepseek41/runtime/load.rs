//! The weights of a `deepseek41` model on one device: the dense tensors in one
//! arena and every routed expert in VRAM (a slot per expert, laid out as the
//! expert kernels expect).
//!
//! [`LayoutPlan`] is the host-side description of that layout. It is built
//! from the borrowed [`Weights`] and needs no device, so it is what the unit
//! tests check and what [`DeviceWeights::load`] uploads.

use ares_core::{GgmlType, Ledger};
use ares_gpu::{Arena, DevicePtr, ExpertShape, Gpu};
use ares_runtime::ModelError;

use crate::deepseek41::config::Config;
use crate::deepseek41::weights::{Matrix, Weights};
use crate::files::Matrix as FileMatrix;

/// Alignment of every tensor in the arenas.
pub const ALIGN: u64 = 64;

/// A dense matrix in the device arena: its type, shape and offset.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MatInfo {
    pub ty: GgmlType,
    pub n_in: u32,
    pub n_out: u32,
    pub at: u64,
    pub bytes: u64,
}

impl MatInfo {
    /// Bytes of one row of the matrix.
    pub fn row_bytes(&self) -> u64 {
        self.bytes / u64::from(self.n_out.max(1))
    }
}

/// The compressor of a source layer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CompressorLayout {
    pub kv: MatInfo,
    pub gate: Option<MatInfo>,
    pub norm: u64,
}

/// The indexer of an indexer source layer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IndexerLayout {
    pub q_b: MatInfo,
    pub k: Option<MatInfo>,
    pub k_norm: Option<u64>,
    pub proj: MatInfo,
}

/// The Engram projections of a layer that applies the block.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EngramLayout {
    /// The index of the layer in `config.engram.layers`.
    pub layer_index: usize,
    pub kv: MatInfo,
    pub gate: u64,
}

/// One layer of dense weights, with offsets into the dense arena and its
/// expert pool offset in the expert arena.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LayerLayout {
    pub attn_norm: u64,
    pub attn_sinks: u64,
    pub q_a: MatInfo,
    pub q_a_norm: u64,
    pub q_b: MatInfo,
    pub kv: MatInfo,
    pub kv_a_norm: u64,
    pub output_a: MatInfo,
    pub output_b: MatInfo,
    pub compressor: Option<CompressorLayout>,
    pub indexer: Option<IndexerLayout>,
    pub hc_attn_fn: MatInfo,
    pub hc_attn_base: u64,
    pub hc_attn_scale: u64,
    pub hc_ffn_fn: MatInfo,
    pub hc_ffn_base: u64,
    pub hc_ffn_scale: u64,
    pub ffn_norm: u64,
    pub router: MatInfo,
    pub router_bias: u64,
    pub router_bias_vl: u64,
    pub shared_gate: MatInfo,
    pub shared_up: MatInfo,
    pub shared_down: MatInfo,
    pub engram: Option<EngramLayout>,
    /// The shape the routed experts of this layer are stored in.
    pub expert_shape: ExpertShape,
    /// Offset of this layer's expert pool in the expert arena.
    pub expert_at: u64,
    /// Bytes of this layer's expert pool.
    pub expert_bytes: u64,
}

/// Everything the device part needs to know of the weights and the pages.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LayoutPlan {
    pub dense_bytes: u64,
    pub expert_bytes: u64,
    pub output_norm: u64,
    pub output: MatInfo,
    pub layers: Vec<LayerLayout>,
    pub kv_entry_bytes: u64,
    pub key_slot_bytes: u64,
    pub page_bytes: u64,
    pub sources: usize,
}

impl LayoutPlan {
    /// The offsets at which tensors begin in the dense arena.
    pub fn dense_starts(&self) -> Vec<u64> {
        let mut out = vec![self.output_norm, self.output.at];
        for l in &self.layers {
            out.extend([
                l.attn_norm,
                l.attn_sinks,
                l.q_a.at,
                l.q_a_norm,
                l.q_b.at,
                l.kv.at,
                l.kv_a_norm,
                l.output_a.at,
                l.output_b.at,
                l.hc_attn_fn.at,
                l.hc_attn_base,
                l.hc_attn_scale,
                l.hc_ffn_fn.at,
                l.hc_ffn_base,
                l.hc_ffn_scale,
                l.ffn_norm,
                l.router.at,
                l.router_bias,
                l.router_bias_vl,
                l.shared_gate.at,
                l.shared_up.at,
                l.shared_down.at,
            ]);
            if let Some(c) = &l.compressor {
                out.push(c.kv.at);
                out.push(c.norm);
                if let Some(g) = &c.gate {
                    out.push(g.at);
                }
            }
            if let Some(i) = &l.indexer {
                out.push(i.q_b.at);
                out.push(i.proj.at);
                if let Some(k) = &i.k {
                    out.push(k.at);
                }
                if let Some(kn) = i.k_norm {
                    out.push(kn);
                }
            }
            if let Some(e) = &l.engram {
                out.push(e.kv.at);
                out.push(e.gate);
            }
        }
        out.sort_unstable();
        out.dedup();
        out
    }

    /// The offsets at which layers' expert pools begin.
    pub fn expert_starts(&self) -> Vec<u64> {
        self.layers.iter().map(|l| l.expert_at).collect()
    }
}

/// The cache geometry of the compressed K/V and indexer keys on one device.
pub fn cache_geometry(config: &Config) -> ares_gpu::CacheGeometry {
    let a = &config.attention;
    ares_gpu::CacheGeometry {
        k: ares_gpu::CacheFormat::Q8,
        v: ares_gpu::CacheFormat::Q8,
        head_dim: a.head_dim as u32,
        kv_heads: 1,
        kv_total: 1,
        first_kv_head: 0,
        q_per_kv: a.n_head as u32,
    }
}

/// Bytes of the indexer key pool of one page of 128 compressed cells.
pub fn key_slot_bytes(config: &Config) -> u64 {
    ares_gpu::ENTRY_CELLS as u64 * config.attention.indexer.key_dim as u64 * 2
}

/// Bytes one page takes on the device: every source layer's converted K/V
/// entry and its indexer key slot, one after the other in the pools.
pub fn page_bytes(config: &Config) -> u64 {
    let geo = cache_geometry(config);
    let sources = config.attention.kv_source_layers.len() as u64;
    sources * (geo.converted_entry_bytes() + key_slot_bytes(config))
}

fn align_up(cursor: &mut u64, bytes: u64) -> u64 {
    let at = cursor.next_multiple_of(ALIGN);
    *cursor = at + bytes;
    at
}

fn matrix_info(m: &FileMatrix<'_>, at: u64) -> Result<MatInfo, ModelError> {
    let n_in = u32::try_from(m.cols())
        .map_err(|_| ModelError::Invalid("a matrix has too many columns".into()))?;
    let n_out = u32::try_from(m.rows())
        .map_err(|_| ModelError::Invalid("a matrix has too many rows".into()))?;
    Ok(MatInfo { ty: m.ty(), n_in, n_out, at, bytes: m.bytes().len() as u64 })
}

fn place_matrix(cursor: &mut u64, m: &FileMatrix<'_>) -> Result<MatInfo, ModelError> {
    let at = align_up(cursor, 0);
    let info = matrix_info(m, at)?;
    *cursor = at + info.bytes;
    Ok(info)
}

fn place_floats(cursor: &mut u64, len: usize) -> u64 {
    align_up(cursor, len as u64 * 4)
}

/// Builds the layout of `weights` without touching a device.
pub fn plan_layout(config: &Config, weights: &Weights<'_>) -> Result<LayoutPlan, ModelError> {
    let c = config;
    let mut cursor = 0u64;
    let output_norm = place_floats(&mut cursor, weights.output_norm.len());
    let output = place_matrix(&mut cursor, &weights.output)?;
    let mut layers = Vec::with_capacity(c.layers_len());
    let mut expert_cursor = 0u64;
    for (layer, w) in weights.layers.iter().enumerate() {
        let attn_norm = place_floats(&mut cursor, w.attn_norm.len());
        let attn_sinks = place_floats(&mut cursor, w.attn_sinks.len());
        let q_a = place_matrix(&mut cursor, &w.q_a)?;
        let q_a_norm = place_floats(&mut cursor, w.q_a_norm.len());
        let q_b = place_matrix(&mut cursor, &w.q_b)?;
        let kv = place_matrix(&mut cursor, &w.kv)?;
        let kv_a_norm = place_floats(&mut cursor, w.kv_a_norm.len());
        let output_a = place_matrix(&mut cursor, &w.output_a)?;
        let output_b = place_matrix(&mut cursor, &w.output_b)?;
        let compressor = match &w.compressor {
            Some(k) => Some(CompressorLayout {
                kv: place_matrix(&mut cursor, &k.kv)?,
                gate: k.gate.as_ref().map(|g| place_matrix(&mut cursor, g)).transpose()?,
                norm: place_floats(&mut cursor, k.norm.len()),
            }),
            None => None,
        };
        let indexer = match &w.indexer {
            Some(i) => {
                let q_b = place_matrix(&mut cursor, &i.q_b)?;
                let k = i.k.as_ref().map(|k| place_matrix(&mut cursor, k)).transpose()?;
                let k_norm = i.k_norm.as_ref().map(|v| place_floats(&mut cursor, v.len()));
                let proj = place_matrix(&mut cursor, &i.proj)?;
                Some(IndexerLayout { q_b, k, k_norm, proj })
            }
            None => None,
        };
        let engram = match &w.engram {
            Some(e) => Some(EngramLayout {
                layer_index: c.engram.as_ref().and_then(|g| g.layer_index(layer)).ok_or_else(
                    || {
                        ModelError::Invalid(format!(
                            "layer {layer} has Engram weights without a configured Engram layer"
                        ))
                    },
                )?,
                kv: place_matrix(&mut cursor, &e.kv)?,
                gate: place_floats(&mut cursor, e.gate.len()),
            }),
            None => None,
        };
        let hc_attn_fn = place_matrix(&mut cursor, &w.hc_attn_fn)?;
        let hc_attn_base = place_floats(&mut cursor, w.hc_attn_base.len());
        let hc_attn_scale = place_floats(&mut cursor, w.hc_attn_scale.len());
        let hc_ffn_fn = place_matrix(&mut cursor, &w.hc_ffn_fn)?;
        let hc_ffn_base = place_floats(&mut cursor, w.hc_ffn_base.len());
        let hc_ffn_scale = place_floats(&mut cursor, w.hc_ffn_scale.len());
        let ffn_norm = place_floats(&mut cursor, w.ffn_norm.len());
        let router = place_matrix(&mut cursor, &w.router)?;
        let router_bias = place_floats(&mut cursor, w.router_bias.len());
        let router_bias_vl = place_floats(&mut cursor, w.router_bias_vl.len());
        let shared_gate = place_matrix(&mut cursor, &w.shared_gate)?;
        let shared_up = place_matrix(&mut cursor, &w.shared_up)?;
        let shared_down = place_matrix(&mut cursor, &w.shared_down)?;

        let gate_ty = w.gate_exps.ty();
        if w.up_exps.ty() != gate_ty {
            return Err(ModelError::Invalid(format!(
                "layer {layer}: gate experts are {gate_ty} and up experts are {}",
                w.up_exps.ty()
            )));
        }
        let shared_ty = gate_ty;
        let down_ty = w.down_exps.ty();
        let shape = ExpertShape {
            n_embd: u32::try_from(c.n_embd)
                .map_err(|_| ModelError::Invalid("n_embd does not fit 32 bits".into()))?,
            n_ff: u32::try_from(c.experts.ff)
                .map_err(|_| ModelError::Invalid("expert width does not fit 32 bits".into()))?,
            n_experts: u32::try_from(c.experts.count)
                .map_err(|_| ModelError::Invalid("expert count does not fit 32 bits".into()))?,
            top_k: u32::try_from(c.experts.used)
                .map_err(|_| ModelError::Invalid("expert top-k does not fit 32 bits".into()))?,
            gate_ty,
            down_ty,
        };
        let _ = shared_ty;
        if w.gate_exps.n_expert() != c.experts.count
            || w.up_exps.n_expert() != c.experts.count
            || w.down_exps.n_expert() != c.experts.count
        {
            return Err(ModelError::Invalid(format!(
                "layer {layer}: expert stacks hold {}/{}/{} experts, configuration says {}",
                w.gate_exps.n_expert(),
                w.up_exps.n_expert(),
                w.down_exps.n_expert(),
                c.experts.count
            )));
        }
        let slot_bytes = shape.slot_bytes().ok_or_else(|| {
            ModelError::Invalid(format!("layer {layer}: expert shape has no whole-block slot"))
        })?;
        let expert_at = align_up(&mut expert_cursor, 0);
        let pool_bytes = slot_bytes
            .checked_mul(c.experts.count as u64)
            .ok_or_else(|| ModelError::Invalid("layer expert pool size overflows".into()))?;
        expert_cursor = expert_at + pool_bytes;
        layers.push(LayerLayout {
            attn_norm,
            attn_sinks,
            q_a,
            q_a_norm,
            q_b,
            kv,
            kv_a_norm,
            output_a,
            output_b,
            compressor,
            indexer,
            hc_attn_fn,
            hc_attn_base,
            hc_attn_scale,
            hc_ffn_fn,
            hc_ffn_base,
            hc_ffn_scale,
            ffn_norm,
            router,
            router_bias,
            router_bias_vl,
            shared_gate,
            shared_up,
            shared_down,
            engram,
            expert_shape: shape,
            expert_at,
            expert_bytes: pool_bytes,
        });
    }
    let geo = cache_geometry(c);
    Ok(LayoutPlan {
        dense_bytes: cursor.max(ALIGN),
        expert_bytes: expert_cursor.max(ALIGN),
        output_norm,
        output,
        layers,
        kv_entry_bytes: geo.converted_entry_bytes(),
        key_slot_bytes: key_slot_bytes(c),
        page_bytes: page_bytes(c),
        sources: c.attention.kv_source_layers.len(),
    })
}

trait ConfigLayers {
    fn layers_len(&self) -> usize;
}
impl ConfigLayers for Config {
    fn layers_len(&self) -> usize {
        self.n_layer
    }
}

fn write_f32<B: Gpu>(arena: &Arena<B>, at: u64, values: &[f32]) -> Result<(), ModelError> {
    let mut bytes = Vec::with_capacity(values.len() * 4);
    for v in values {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    arena.write(at, &bytes)?;
    Ok(())
}

fn write_matrix<B: Gpu>(
    arena: &Arena<B>,
    info: &MatInfo,
    m: &Matrix<'_>,
) -> Result<(), ModelError> {
    if m.bytes().len() as u64 != info.bytes {
        return Err(ModelError::Invalid(format!(
            "matrix at {} holds {} bytes, layout says {}",
            info.at,
            m.bytes().len(),
            info.bytes
        )));
    }
    arena.write(info.at, m.bytes())?;
    Ok(())
}

/// The dense and expert weight arenas on a device.
#[derive(Debug)]
pub struct DeviceWeights<B: Gpu> {
    pub plan: LayoutPlan,
    dense: Arena<B>,
    experts: Arena<B>,
}

impl<B: Gpu> DeviceWeights<B> {
    /// Reserves and uploads every dense weight and every routed expert of
    /// `weights` into VRAM.
    pub fn load(
        device: &B::Device,
        weights: &Weights<'_>,
        plan: &LayoutPlan,
        ledger: &mut Ledger,
    ) -> Result<Self, ModelError> {
        ledger.reserve("DeepSeek-V4.1 dense weights", plan.dense_bytes)?;
        let dense_starts = plan.dense_starts();
        let dense = Arena::new(device, plan.dense_bytes, &dense_starts)?;

        write_f32(&dense, plan.output_norm, &weights.output_norm)?;
        write_matrix(&dense, &plan.output, &weights.output)?;
        for (layer, (w, f)) in weights.layers.iter().zip(&plan.layers).enumerate() {
            let bad = |what: &str| {
                ModelError::Invalid(format!("layer {layer}: {what} does not match the layout"))
            };
            write_f32(&dense, f.attn_norm, &w.attn_norm)?;
            write_f32(&dense, f.attn_sinks, &w.attn_sinks)?;
            write_matrix(&dense, &f.q_a, &w.q_a)?;
            write_f32(&dense, f.q_a_norm, &w.q_a_norm)?;
            write_matrix(&dense, &f.q_b, &w.q_b)?;
            write_matrix(&dense, &f.kv, &w.kv)?;
            write_f32(&dense, f.kv_a_norm, &w.kv_a_norm)?;
            write_matrix(&dense, &f.output_a, &w.output_a)?;
            write_matrix(&dense, &f.output_b, &w.output_b)?;
            if let (Some(fl), Some(wl)) = (&f.compressor, &w.compressor) {
                write_matrix(&dense, &fl.kv, &wl.kv)?;
                write_f32(&dense, fl.norm, &wl.norm)?;
                match (&fl.gate, &wl.gate) {
                    (Some(fg), Some(wg)) => write_matrix(&dense, fg, wg)?,
                    (None, None) => {}
                    _ => return Err(bad("compressor gate")),
                }
            } else if f.compressor.is_some() || w.compressor.is_some() {
                return Err(bad("compressor"));
            }
            if let (Some(fl), Some(wl)) = (&f.indexer, &w.indexer) {
                write_matrix(&dense, &fl.q_b, &wl.q_b)?;
                write_matrix(&dense, &fl.proj, &wl.proj)?;
                match (&fl.k, &wl.k) {
                    (Some(fk), Some(wk)) => write_matrix(&dense, fk, wk)?,
                    (None, None) => {}
                    _ => return Err(bad("indexer key projection")),
                }
                match (fl.k_norm, &wl.k_norm) {
                    (Some(at), Some(v)) => write_f32(&dense, at, v)?,
                    (None, None) => {}
                    _ => return Err(bad("indexer key norm")),
                }
            } else if f.indexer.is_some() || w.indexer.is_some() {
                return Err(bad("indexer"));
            }
            if let (Some(fl), Some(wl)) = (&f.engram, &w.engram) {
                write_matrix(&dense, &fl.kv, &wl.kv)?;
                write_f32(&dense, fl.gate, &wl.gate)?;
            } else if f.engram.is_some() || w.engram.is_some() {
                return Err(bad("Engram projections"));
            }
            write_matrix(&dense, &f.hc_attn_fn, &w.hc_attn_fn)?;
            write_f32(&dense, f.hc_attn_base, &w.hc_attn_base)?;
            write_f32(&dense, f.hc_attn_scale, &w.hc_attn_scale)?;
            write_matrix(&dense, &f.hc_ffn_fn, &w.hc_ffn_fn)?;
            write_f32(&dense, f.hc_ffn_base, &w.hc_ffn_base)?;
            write_f32(&dense, f.hc_ffn_scale, &w.hc_ffn_scale)?;
            write_f32(&dense, f.ffn_norm, &w.ffn_norm)?;
            write_matrix(&dense, &f.router, &w.router)?;
            write_f32(&dense, f.router_bias, &w.router_bias)?;
            write_f32(&dense, f.router_bias_vl, &w.router_bias_vl)?;
            write_matrix(&dense, &f.shared_gate, &w.shared_gate)?;
            write_matrix(&dense, &f.shared_up, &w.shared_up)?;
            write_matrix(&dense, &f.shared_down, &w.shared_down)?;
        }

        ledger.reserve("DeepSeek-V4.1 routed experts", plan.expert_bytes)?;
        let experts = Arena::new(device, plan.expert_bytes, &plan.expert_starts())?;
        for (layer, (w, f)) in weights.layers.iter().zip(&plan.layers).enumerate() {
            let shape = &f.expert_shape;
            let slot = shape.slot_bytes().ok_or_else(|| {
                ModelError::Invalid(format!("layer {layer}: expert slot has no size"))
            })?;
            let up_offset = shape.up_offset().ok_or_else(|| {
                ModelError::Invalid(format!("layer {layer}: expert up offset has no size"))
            })?;
            let down_offset = shape.down_offset().ok_or_else(|| {
                ModelError::Invalid(format!("layer {layer}: expert down offset has no size"))
            })?;
            let gate_bytes = shape.gate_bytes().ok_or_else(|| {
                ModelError::Invalid(format!("layer {layer}: expert gate has no size"))
            })?;
            let down_bytes = shape.down_bytes().ok_or_else(|| {
                ModelError::Invalid(format!("layer {layer}: expert down has no size"))
            })?;
            for e in 0..shape.n_experts as usize {
                let at = f.expert_at + e as u64 * slot;
                let gate = w.gate_exps.expert(e);
                let up = w.up_exps.expert(e);
                let down = w.down_exps.expert(e);
                if gate.bytes().len() as u64 != gate_bytes
                    || up.bytes().len() as u64 != gate_bytes
                    || down.bytes().len() as u64 != down_bytes
                {
                    return Err(ModelError::Invalid(format!(
                        "layer {layer} expert {e}: matrix sizes do not match {}x{}",
                        shape.n_embd, shape.n_ff
                    )));
                }
                experts.write(at, gate.bytes())?;
                experts.write(at + up_offset, up.bytes())?;
                experts.write(at + down_offset, down.bytes())?;
            }
        }
        Ok(Self { plan: plan.clone(), dense, experts })
    }

    /// Address of the dense tensor at `at`.
    pub fn dense_at(&self, at: u64) -> DevicePtr {
        self.dense.ptr(at)
    }

    /// Address of a dense matrix.
    pub fn mat(&self, m: &MatInfo) -> DevicePtr {
        self.dense.ptr(m.at)
    }

    /// Address of a vector of floats.
    pub fn vec(&self, at: u64) -> DevicePtr {
        self.dense.ptr(at)
    }

    /// Address of a layer's expert pool.
    pub fn expert_pool(&self, layer: &LayerLayout) -> DevicePtr {
        self.experts.ptr(layer.expert_at)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::deepseek41::runtime::test_support::small_gguf;
    use crate::deepseek41::weights::Weights;

    #[test]
    fn layout_is_aligned_and_page_geometry_matches_the_hand_calculation() {
        let gguf = small_gguf(4, true);
        let config = Config::from_gguf(&gguf).unwrap();
        let weights = Weights::load(&gguf, &config).unwrap();
        let plan = plan_layout(&config, &weights).unwrap();
        assert_eq!(plan.layers.len(), 4);
        for layer in &plan.layers {
            assert_eq!(layer.expert_at % ALIGN, 0);
            assert_eq!(layer.expert_shape.n_experts, 4);
            assert!(layer.expert_bytes > 0);
        }
        assert_eq!(plan.dense_bytes % ALIGN, 0);
        assert_eq!(plan.expert_bytes % ALIGN, 0);
        let geo = cache_geometry(&config);
        assert_eq!(geo.head_dim, 32);
        assert_eq!(geo.kv_heads, 1);
        assert_eq!(geo.q_per_kv, 4);
        assert_eq!(plan.kv_entry_bytes, geo.converted_entry_bytes());
        assert_eq!(plan.key_slot_bytes, 128 * 32 * 2);
        assert_eq!(plan.sources, 2);
        assert_eq!(plan.page_bytes, 2 * (plan.kv_entry_bytes + plan.key_slot_bytes));
    }

    #[test]
    fn matrix_rows_are_whole_and_expert_shapes_are_derived_from_the_file() {
        let gguf = small_gguf(4, true);
        let config = Config::from_gguf(&gguf).unwrap();
        let weights = Weights::load(&gguf, &config).unwrap();
        let plan = plan_layout(&config, &weights).unwrap();
        assert_eq!(plan.output.n_in, 64);
        assert_eq!(plan.output.n_out, 32);
        assert_eq!(plan.output.row_bytes(), plan.output.bytes / 32);
        let shape = &plan.layers[0].expert_shape;
        assert_eq!((shape.n_embd, shape.n_ff, shape.n_experts, shape.top_k), (64, 8, 4, 2));
        assert_eq!(shape.gate_ty, GgmlType::F32);
        assert_eq!(shape.down_ty, GgmlType::F32);
    }
}
