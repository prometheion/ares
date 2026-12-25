//! A drafter written smaller: the MTP block of a model or a DFlash drafter, whose weights are most of
//! what it costs, in four or in two bits. A drafter only decides how many drafts are accepted and
//! never what is said, so which of the two is kept is measured (the server's `load/drafters.rs`).
//!
//! [`Full`] is a drafter as a file holds it: among the tensors of a model file, or in a file of its
//! own. It is written as a file of its own that the model's loader takes as it takes any other: a
//! `qwen35-mtp` file, a `qwen4exp` or `qwen4exp-mtp` file of the block alone, a `dflash` file.
//!
//! What is written smaller:
//!
//! - of a dense model's block every matrix (Q4_K, or Q2_K);
//! - of a DFlash drafter its transformer matrices so; its selector's tables and gate and its
//!   convolutions' projections steer discrete draft picks and convolution weights, so they are
//!   written in Q8_0 at most (their source type if already narrower): cutting them to Q2_K got
//!   0.17 right drafts of three against 1.82 of the source, and Q8_0 got 1.69 at both Q4 and Q2
//!   in about 9 % to 42 % fewer bytes than the source;
//! - of a mixture's block its experts (Q4_K, where the rows are no whole blocks of it Q4_0; or Q2_0,
//!   which has kernels of its own as gate, up and down); its dense matrices are little beside them;
//! - no norm, no vector, and no matrix that takes as few bits already.

use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use ares_core::GgmlType;
use ares_gguf::{Gguf, GgufBuilder, Planned, TensorInfo, Writer};
use sha2::{Digest, Sha256};

use crate::qwen4exp::weights::MtpForm;
use crate::{dflash, qwen4exp, qwen35};

/// The most output one piece of a tensor has for a thread.
const PIECE: usize = 8 << 20;

/// The rows of a matrix whose values are compared with the source's when the file is written.
const SAMPLE_ROWS: usize = 64;

/// What a drafter is.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Kind {
    Mtp,
    Dflash,
}

impl Kind {
    /// Counts up when the encoders or the choice of types of this kind change: a file of another
    /// number is made again. Each kind has its own, so a change of one leaves the copies of the
    /// other as they are (the DFlash rule for the selector and the convolutions, 2, did not touch
    /// an MTP block, 1).
    pub fn encoder(self) -> u64 {
        match self {
            Kind::Mtp => 1,
            Kind::Dflash => 2,
        }
    }

    /// Its name, as `--drafters` takes it and as the names of files have it.
    pub fn name(self) -> &'static str {
        match self {
            Kind::Mtp => "mtp",
            Kind::Dflash => "dflash",
        }
    }
}

/// How small a drafter is written.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Level {
    /// About 4.5 bits a weight.
    Q4,
    /// 2.25 to 2.6 bits a weight.
    Q2,
}

impl Level {
    pub const ALL: [Level; 2] = [Level::Q4, Level::Q2];

    /// Its name in file names.
    pub fn name(self) -> &'static str {
        match self {
            Level::Q4 => "q4",
            Level::Q2 => "q2",
        }
    }
}

/// Which file a written drafter is of, so that one of another model or another source is not taken
/// for it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct About {
    /// The model file it was made for ([`crate::files::fingerprint`]).
    pub model: String,
    /// The file it was made from.
    pub source: String,
}

/// Why a drafter was not written.
#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("{0}")]
    Io(#[from] std::io::Error),
    #[error("the file that was written is not read back: {0}")]
    Gguf(#[from] ares_gguf::Error),
    #[error("{0}")]
    Type(#[from] ares_quant::Error),
    /// What was written does not stand for what was read.
    #[error("the file that was written is not the drafter: {0}")]
    Wrong(String),
    #[error("stopped")]
    Stopped,
}

/// A drafter as a file holds it.
pub struct Full<'g> {
    gguf: &'g Gguf,
    kind: Kind,
    tensors: Vec<&'g TensorInfo>,
    /// The metadata of the file it is written to.
    meta: GgufBuilder,
    /// Its weights are experts and nothing else of it is written smaller.
    experts: bool,
}

impl std::fmt::Debug for Full<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Full").field("kind", &self.kind).field("bytes", &self.bytes()).finish()
    }
}

/// What was written.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Written {
    /// The bytes of its tensors.
    pub bytes: u64,
    /// The largest error of a matrix that was written smaller, over a sample of its rows: the root of
    /// the mean square of the difference over that of the values.
    pub error: f64,
    pub seconds: f64,
}

/// How the work of writing is done.
#[derive(Clone, Copy)]
pub struct Work<'a> {
    pub threads: usize,
    /// Run by each thread before its first row.
    pub begins: &'a (dyn Fn() + Sync),
    /// Ends it, with nothing written.
    pub stop: &'a AtomicBool,
}

impl std::fmt::Debug for Work<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Work").field("threads", &self.threads).finish_non_exhaustive()
    }
}

/// Which tensors of a file are the drafter's.
type Holds = Box<dyn Fn(&str) -> bool>;

impl<'g> Full<'g> {
    /// The drafter that `gguf` holds: the block among the tensors of a model file, or a file of a
    /// drafter alone.
    pub fn of(gguf: &'g Gguf) -> Option<Self> {
        Self::mtp(gguf).or_else(|| Self::dflash(gguf))
    }

    /// The MTP block that `gguf` holds.
    pub fn mtp(gguf: &'g Gguf) -> Option<Self> {
        let meta = GgufBuilder::new();
        let (meta, experts, holds): (_, _, Holds) = match gguf.architecture()? {
            qwen35::config::ARCHITECTURE | qwen35::MTP_ARCHITECTURE => {
                let (layer, width) = qwen35::weights::mtp_layer(gguf)?;
                let arch = qwen35::MTP_ARCHITECTURE;
                let meta = meta
                    .str("general.architecture", arch)
                    .u32(&format!("{arch}.block_count"), layer + 1)
                    .u32(&format!("{arch}.embedding_length"), width);
                let prefix = format!("blk.{layer}.");
                (meta, false, Box::new(move |name| name.starts_with(&prefix)))
            }
            qwen4exp::config::ARCHITECTURE | qwen4exp::weights::MTP_ARCHITECTURE => {
                let form = MtpForm::of(gguf)?;
                let meta = match form {
                    MtpForm::Packed { .. } => {
                        meta.str("general.architecture", qwen4exp::weights::MTP_ARCHITECTURE)
                    }
                    MtpForm::Named { layer, .. } => {
                        let arch = qwen4exp::config::ARCHITECTURE;
                        meta.str("general.architecture", arch)
                            .u32(&format!("{arch}.block_count"), layer as u32 + 1)
                            .u32(&format!("{arch}.nextn_predict_layers"), 1)
                    }
                };
                (meta, true, Box::new(move |name| form.holds(name)))
            }
            _ => return None,
        };
        let tensors: Vec<_> = gguf.tensors().iter().filter(|t| holds(&t.name)).collect();
        (!tensors.is_empty()).then_some(Self { gguf, kind: Kind::Mtp, tensors, meta, experts })
    }

    /// The DFlash drafter that `gguf` is. A DSpark file is the `dflash`
    /// architecture's other variant and is never rewritten or requantized by
    /// the DFlash2 path.
    pub fn dflash(gguf: &'g Gguf) -> Option<Self> {
        if gguf.architecture() != Some(dflash::ARCHITECTURE) || crate::dspark::is_dspark(gguf) {
            return None;
        }
        // The tokens stay (the configuration counts them); what reads text with them does not.
        let left = ["tokenizer.ggml.merges", "tokenizer.chat_template", "general.alignment"];
        let meta = gguf
            .raw_metadata()
            .filter(|(key, _, _)| !left.contains(key) && !key.starts_with(ABOUT))
            .fold(GgufBuilder::new(), |meta, (key, ty, bytes)| meta.raw(key, ty, bytes));
        let tensors = gguf.tensors().iter().collect();
        Some(Self { gguf, kind: Kind::Dflash, tensors, meta, experts: false })
    }

    pub fn kind(&self) -> Kind {
        self.kind
    }

    /// The bytes of its tensors.
    pub fn bytes(&self) -> u64 {
        self.tensors.iter().map(|t| t.size).sum()
    }

    /// What it is, in so many hexadecimal digits of a digest of its tensors: their names and sizes,
    /// every small one (the norms) whole and samples of the others. Two model files that differ in
    /// their block alone (a block the model's makers have since replaced) have the same
    /// [`crate::files::fingerprint`], which samples the whole file, and are two drafters by this.
    pub fn digest(&self, digits: usize) -> String {
        const WHOLE: usize = 64 << 10;
        const SAMPLE: usize = 4096;
        const SAMPLES: usize = 8;
        let mut hash = Sha256::new();
        for tensor in &self.tensors {
            let data = self.gguf.data(tensor);
            hash.update(tensor.name.as_bytes());
            hash.update(tensor.size.to_le_bytes());
            if data.len() <= WHOLE {
                hash.update(data);
                continue;
            }
            for i in 0..=SAMPLES {
                let at = (data.len() - SAMPLE) / SAMPLES * i;
                hash.update(&data[at..at + SAMPLE]);
            }
        }
        let mut text: String = hash.finalize().iter().map(|byte| format!("{byte:02x}")).collect();
        text.truncate(digits);
        text
    }

    /// The type `tensor` is written in.
    fn ty(&self, tensor: &TensorInfo, level: Level) -> GgmlType {
        let name = &*tensor.name;
        if self.kind == Kind::Dflash
            && let Some(ty) = dflash_special_ty(tensor)
        {
            return ty;
        }
        let weights = match self.experts {
            true => name.contains("_exps.") || name.contains(".experts."),
            false => {
                ares_gguf::trimmed_dims(tensor.dims.as_slice()).len() == 2
                    && name.ends_with(".weight")
            }
        };
        let wanted: &[GgmlType] = match level {
            Level::Q4 => &[GgmlType::Q4_K, GgmlType::Q4_0],
            Level::Q2 if self.experts => &[GgmlType::Q2_0],
            Level::Q2 => &[GgmlType::Q2_K, GgmlType::Q2_0],
        };
        let columns = tensor.dims.get(0);
        // Bits of so many values, a whole number of blocks of every type.
        let bits = |ty: GgmlType| ty.bytes_for(1024).unwrap_or(u64::MAX);
        let whole = |ty: &&GgmlType| columns.is_multiple_of(u64::from(ty.block_values()));
        match wanted.iter().find(whole) {
            Some(ty) if weights && bits(*ty) < bits(tensor.ty) => *ty,
            _ => tensor.ty,
        }
    }

    /// Its tensors as they are written at `level`.
    fn planned(&self, level: Level) -> Vec<Planned> {
        self.tensors
            .iter()
            .map(|t| Planned { name: t.name.clone(), dims: t.dims, ty: self.ty(t, level) })
            .collect()
    }

    /// The bytes of its tensors written at `level`.
    pub fn bytes_at(&self, level: Level) -> u64 {
        self.planned(level).iter().filter_map(Planned::size).sum()
    }

    /// Writes it to `path` at `level`. The file is there under its name when it was compared with
    /// what it was made from: every tensor that is copied whole, of the others a sample of rows
    /// through the CPU reference.
    pub fn write(
        &self,
        level: Level,
        about: &About,
        path: &Path,
        work: Work<'_>,
    ) -> Result<Written, Error> {
        let begun = Instant::now();
        let planned = self.planned(level);
        let meta = self
            .meta
            .clone()
            .str(&key("model"), &about.model)
            .str(&key("source"), &about.source)
            .str(&key("level"), level.name())
            .u64(&key("encoder"), self.kind.encoder());
        let mut writer = Writer::create(path, &meta, &planned)?;
        for (tensor, planned) in self.tensors.iter().zip(&planned) {
            self.write_tensor(tensor, planned.ty, &mut writer, work)?;
        }
        let mut error = 0.0f64;
        writer.finish(|new| {
            error = self.compare(&planned, new)?;
            Ok::<(), Error>(())
        })?;
        let bytes = planned.iter().filter_map(Planned::size).sum();
        Ok(Written { bytes, error, seconds: begun.elapsed().as_secs_f64() })
    }

    /// Writes the data of `tensor` in the type `ty`.
    fn write_tensor(
        &self,
        tensor: &TensorInfo,
        ty: GgmlType,
        writer: &mut Writer,
        work: Work<'_>,
    ) -> Result<(), Error> {
        let source = self.gguf.data(tensor);
        if ty == tensor.ty {
            for piece in source.chunks(PIECE) {
                if work.stop.load(Ordering::Acquire) {
                    return Err(Error::Stopped);
                }
                writer.write(piece)?;
            }
            return Ok(());
        }
        let columns = tensor.dims.get(0);
        let (from, to) = (row_bytes(tensor.ty, columns), row_bytes(ty, columns));
        let rows = source.len() / from;
        let threads = work.threads.max(1);
        let piece = (PIECE / to).clamp(1, rows.max(1));
        let mut out = vec![0u8; (piece * threads).min(rows) * to];
        let convert = |row: &[u8], values: &mut [f32], out: &mut [u8]| {
            ares_quant::dequantize(tensor.ty, row, values)?;
            ares_quant::quantize(ty, values, out)
        };
        // A type without a decoder or an encoder is known by the first row.
        if rows > 0 {
            convert(&source[..from], &mut vec![0.0; columns as usize], &mut out[..to])?;
        }
        let encode = |block: &[u8], out: &mut [u8]| {
            (work.begins)();
            let mut values = vec![0.0f32; columns as usize];
            for (row, out) in block.chunks_exact(from).zip(out.chunks_exact_mut(to)) {
                convert(row, &mut values, out).expect("the first row was converted");
            }
        };
        for block in source.chunks(piece * threads * from) {
            if work.stop.load(Ordering::Acquire) {
                return Err(Error::Stopped);
            }
            let out = &mut out[..block.len() / from * to];
            std::thread::scope(|scope| {
                for (block, out) in block.chunks(piece * from).zip(out.chunks_mut(piece * to)) {
                    let encode = &encode;
                    scope.spawn(move || encode(block, out));
                }
            });
            writer.write(out)?;
        }
        Ok(())
    }

    /// Compares the file that was written, `new`, with what it was made from; returns the largest
    /// error of its matrices.
    fn compare(&self, planned: &[Planned], new: &Path) -> Result<f64, Error> {
        let written = Gguf::open(new)?;
        let same = written.tensors().len() == planned.len()
            && planned.iter().zip(written.tensors()).all(|(planned, info)| planned.is(info));
        if !same {
            return Err(Error::Wrong("its directory is another".to_owned()));
        }
        let mut worst = 0.0f64;
        for (source, info) in self.tensors.iter().zip(written.tensors()) {
            let (from, to) = (self.gguf.data(source), written.data(info));
            if source.ty == info.ty {
                if from != to {
                    return Err(Error::Wrong(format!("{} is not the source's", info.name)));
                }
                continue;
            }
            let error = relative_error(source.ty, from, info.ty, to, source.dims.get(0))?;
            // Zeros would be as far off as the values are large.
            if !(error.is_finite() && error < 1.0) {
                return Err(Error::Wrong(format!(
                    "{} in {} is off by {error:.2} of its values",
                    info.name, info.ty
                )));
            }
            worst = worst.max(error);
        }
        Ok(worst)
    }
}

/// The bytes of a row of `columns` values.
fn row_bytes(ty: GgmlType, columns: u64) -> usize {
    ty.bytes_for(columns).expect("the file's directory was read") as usize
}

/// A DFlash tensor that steers a draft instead of transforming the residual: a table or gate of
/// the selector, or a dynamic convolution's projection.
fn is_dflash_special(name: &str) -> bool {
    name.starts_with("selector") || name.contains("_conv_proj.")
}

/// The type a DFlash special matrix is written in, `None` for the other tensors.
///
/// Q4 and Q2 write them in Q8_0 at most (their source type if already narrower, or if a row is no
/// whole blocks of Q8_0): cutting them to 4 or 2 bits broke the selector's picks (0.86 and 0.17
/// drafts of three right against 1.82 of the source; Q8_0 gave 1.81 and 1.69).
fn dflash_special_ty(tensor: &TensorInfo) -> Option<GgmlType> {
    if !is_dflash_special(&tensor.name) {
        return None;
    }
    let columns = tensor.dims.get(0);
    let bits = |ty: GgmlType| ty.bytes_for(1024).unwrap_or(u64::MAX);
    if bits(GgmlType::Q8_0) < bits(tensor.ty) && columns.is_multiple_of(32) {
        return Some(GgmlType::Q8_0);
    }
    Some(tensor.ty)
}

/// How far the rows `to` are from the rows `from`, over rows spread evenly over the matrix.
fn relative_error(
    from_ty: GgmlType,
    from: &[u8],
    to_ty: GgmlType,
    to: &[u8],
    columns: u64,
) -> Result<f64, ares_quant::Error> {
    let (from_row, to_row) = (row_bytes(from_ty, columns), row_bytes(to_ty, columns));
    let rows = from.len() / from_row;
    let (mut want, mut got) = (vec![0.0f32; columns as usize], vec![0.0f32; columns as usize]);
    let (mut off, mut all) = (0.0f64, 0.0f64);
    let sample = rows.min(SAMPLE_ROWS);
    for i in 0..sample {
        let row = if sample > 1 { i * (rows - 1) / (sample - 1) } else { 0 };
        ares_quant::dequantize(from_ty, &from[row * from_row..][..from_row], &mut want)?;
        ares_quant::dequantize(to_ty, &to[row * to_row..][..to_row], &mut got)?;
        for (a, b) in want.iter().zip(&got) {
            off += (f64::from(*a) - f64::from(*b)).powi(2);
            all += f64::from(*a).powi(2);
        }
    }
    Ok(if all > 0.0 { (off / all).sqrt() } else { off.sqrt() })
}

/// The keys of what a written drafter says of itself.
const ABOUT: &str = "ares.drafter.";

fn key(what: &str) -> String {
    format!("{ABOUT}{what}")
}

/// Whether `gguf` is the drafter of `kind` written at `level` of what `about` names, by the
/// encoders of this build.
pub fn is_written(gguf: &Gguf, kind: Kind, level: Level, about: &About) -> bool {
    let is = |what: &str, value: &str| gguf.str(&key(what)) == Some(value);
    is("model", &about.model)
        && is("source", &about.source)
        && is("level", level.name())
        && gguf.u64(&key("encoder")) == Some(kind.encoder())
}

/// What a file is, in so many hexadecimal digits of a digest of its size, its header and samples of
/// its data, over all its parts.
pub(crate) fn digest(gguf: &Gguf, digits: usize) -> String {
    let mut identity = Vec::new();
    for part in 0..gguf.n_parts() {
        crate::files::identity(gguf.path(part as u16), &mut identity);
    }
    let digest = Sha256::digest(&identity);
    let mut text: String = digest.iter().map(|byte| format!("{byte:02x}")).collect();
    text.truncate(digits);
    text
}

#[cfg(test)]
mod tests {
    use ares_gguf::Dims;

    use super::*;

    fn tensor(name: &str, columns: u64, ty: GgmlType) -> TensorInfo {
        TensorInfo {
            name: name.into(),
            dims: Dims::new(&[columns, 2]).unwrap(),
            ty,
            part: 0,
            offset: 0,
            size: 0,
        }
    }

    #[test]
    fn a_dspark_file_is_not_a_dflash2_drafter_to_rewrite() {
        let dir = std::env::temp_dir();
        let tag = format!("ares-dspark-classify-{}", std::process::id());
        let dspark = dir.join(format!("{tag}-dspark.gguf"));
        GgufBuilder::new()
            .str("general.architecture", dflash::ARCHITECTURE)
            .u32("dflash.hyper_connection.count", 4)
            .write(&dspark)
            .unwrap();
        let file = Gguf::open(&dspark).unwrap();
        assert!(crate::dspark::is_dspark(&file));
        assert!(Full::dflash(&file).is_none());
        assert!(Full::of(&file).is_none());

        let dflash2 = dir.join(format!("{tag}-dflash2.gguf"));
        GgufBuilder::new()
            .str("general.architecture", dflash::ARCHITECTURE)
            .tensor("fc.weight", &[4, 4], GgmlType::F32, vec![0u8; 4 * 4 * 4])
            .write(&dflash2)
            .unwrap();
        let file = Gguf::open(&dflash2).unwrap();
        assert!(!crate::dspark::is_dspark(&file));
        assert!(Full::dflash(&file).is_some());
        assert_eq!(Full::of(&file).unwrap().kind(), Kind::Dflash);
        let _ = std::fs::remove_file(dspark);
        let _ = std::fs::remove_file(dflash2);
    }

    #[test]
    fn a_dflash_specials_type_is_capped_at_q8() {
        use GgmlType::{BF16, Q4_K, Q8_0};
        for name in [
            "selector_hidden.weight",
            "selector_successor.weight",
            "blk.0.attn_conv_proj.weight",
            "blk.4.ffn_conv_proj.weight",
        ] {
            let bf16 = tensor(name, 256, BF16);
            assert_eq!(dflash_special_ty(&bf16), Some(Q8_0), "{name}");
            let q8 = tensor(name, 256, Q8_0);
            assert_eq!(dflash_special_ty(&q8), Some(Q8_0), "{name}");
            let q4 = tensor(name, 256, Q4_K);
            assert_eq!(dflash_special_ty(&q4), Some(Q4_K), "{name}");
        }
        // Not a whole number of Q8_0 blocks: stays as it is.
        let odd = tensor("selector_hidden.weight", 250, BF16);
        assert_eq!(dflash_special_ty(&odd), Some(BF16));
        // Other matrices are quantized the usual way.
        assert_eq!(dflash_special_ty(&tensor("fc.weight", 256, BF16)), None);
        assert_eq!(dflash_special_ty(&tensor("blk.0.ffn_up.weight", 256, BF16)), None);
    }
}
