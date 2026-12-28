//! The tensors of a GGUF file as a model's weight table takes them: each by
//! name with the dimensions the configuration gives it, and at the end a
//! tensor that no one took is refused.

use std::collections::HashSet;

use ares_core::GgmlType;
use ares_gguf::{Gguf, TensorInfo};

use super::FileError;

/// A weight matrix as stored: `rows` output values, each a dot product over
/// `cols` input values, one row after the other in quantized blocks.
///
/// In GGUF the dimensions are `[cols, rows]` (the first one is contiguous),
/// so a matrix that maps `n_in` inputs to `n_out` outputs has `cols == n_in`.
///
/// An NVFP4 file stores a matrix without a [factor](Matrix::factor), which it holds beside it.
/// The decoded values ([`Matrix::decode_row`], [`Matrix::decode`]) have it; the
/// [bytes](Matrix::bytes) do not, and whoever multiplies them multiplies the outputs by it.
#[derive(Clone, Copy, Debug)]
pub struct Matrix<'g> {
    ty: GgmlType,
    rows: usize,
    cols: usize,
    data: &'g [u8],
    /// The tensor's name in the model file and the row of that tensor this matrix starts at
    /// (nonzero for a half of a merged tensor), for LoRA adapters.
    name: Option<(&'g str, usize)>,
    factor: f32,
}

impl<'g> Matrix<'g> {
    /// A matrix of `rows` rows of `cols` values of `ty` in `data`, whose rows
    /// were checked to be whole blocks that decode.
    pub(crate) fn new(ty: GgmlType, rows: usize, cols: usize, data: &'g [u8]) -> Self {
        Self { ty, rows, cols, data, name: None, factor: 1.0 }
    }

    pub(crate) fn named(mut self, name: &'g str) -> Self {
        self.name = Some((name, 0));
        self
    }

    pub(crate) fn with_factor(mut self, factor: f32) -> Self {
        self.factor = factor;
        self
    }

    /// What every value of the matrix is multiplied by once its blocks are decoded, and so every
    /// output of a product: `<matrix>.scale` of an NVFP4 file, 1 for any other matrix.
    pub fn factor(&self) -> f32 {
        self.factor
    }

    /// The name of the file's tensor this matrix is (a part of), and the row of that tensor
    /// its first row is.
    pub(crate) fn name(&self) -> Option<(&'g str, usize)> {
        self.name
    }

    /// The rows `rows` of the matrix as a matrix of their own.
    pub(crate) fn slice(&self, rows: std::ops::Range<usize>) -> Self {
        let size = self.data.len() / self.rows;
        Self {
            ty: self.ty,
            rows: rows.len(),
            cols: self.cols,
            data: &self.data[rows.start * size..rows.end * size],
            name: self.name.map(|(name, at)| (name, at + rows.start)),
            factor: self.factor,
        }
    }

    /// The same stored values as a matrix of `rows` rows of `cols` values: made-up models read a
    /// file's matrix with other sides.
    ///
    /// # Panics
    ///
    /// Panics when the values are others in number, or a row is not whole blocks.
    pub(crate) fn with_sides(&self, rows: usize, cols: usize) -> Self {
        assert_eq!(rows * cols, self.rows * self.cols, "another number of values");
        assert!(cols.is_multiple_of(self.ty.block_values() as usize), "rows of broken blocks");
        Self { rows, cols, name: None, ..*self }
    }

    /// The element type the rows are stored in.
    pub fn ty(&self) -> GgmlType {
        self.ty
    }

    /// The number of outputs.
    pub fn rows(&self) -> usize {
        self.rows
    }

    /// The number of inputs.
    pub fn cols(&self) -> usize {
        self.cols
    }

    /// The stored bytes of the whole matrix, row after row: what a device
    /// loader uploads.
    pub fn bytes(&self) -> &'g [u8] {
        self.data
    }

    /// The stored bytes of row `row`.
    pub fn row_bytes(&self, row: usize) -> &'g [u8] {
        let size = self.data.len() / self.rows;
        &self.data[row * size..(row + 1) * size]
    }

    /// Decodes row `row` into `out` (`cols` values).
    ///
    /// # Panics
    ///
    /// Panics when `row` or the length of `out` is out of range. The type was
    /// checked to be decodable when the matrix was built, so decoding itself
    /// cannot fail.
    pub fn decode_row(&self, row: usize, out: &mut [f32]) {
        assert_eq!(out.len(), self.cols, "a row has {} values", self.cols);
        ares_quant::dequantize(self.ty, self.row_bytes(row), out)
            .expect("the type and length of the rows were checked when the matrix was built");
        self.apply_factor(out);
    }

    fn apply_factor(&self, values: &mut [f32]) {
        if self.factor != 1.0 {
            values.iter_mut().for_each(|v| *v *= self.factor);
        }
    }

    /// The whole matrix as `f32`, row after row.
    pub fn decode(&self) -> Vec<f32> {
        let mut out = vec![0.0; self.rows * self.cols];
        ares_quant::dequantize(self.ty, self.data, &mut out)
            .expect("the type and length of the rows were checked when the matrix was built");
        self.apply_factor(&mut out);
        out
    }
}

/// The matrices of all routed experts of one kind in a layer, as stored:
/// expert `e` is the `e`-th contiguous slab of `rows` rows. Nothing is read
/// until an expert is asked for.
///
/// A file that stores two kinds in one tensor (the MTP block's gate and up)
/// gives two stacks over the same bytes: the slabs of a stack are then `stride`
/// bytes apart and start `skip` bytes into the tensor.
#[derive(Clone, Copy, Debug)]
pub struct ExpertStack<'g> {
    ty: GgmlType,
    n_expert: usize,
    rows: usize,
    cols: usize,
    data: &'g [u8],
    /// Bytes from one expert's slab to the next, and where the first starts.
    stride: usize,
    skip: usize,
    /// Bytes of one expert's matrix.
    size: usize,
    /// The experts' factors ([`Matrix::factor`]) as stored: little-endian `f32`, one an expert
    /// or one for all.
    factors: Option<&'g [u8]>,
    /// The part of the model file the tensor is in, and its offset there.
    part: u16,
    offset: u64,
}

/// Where one matrix of every routed expert of a layer is in a model file: what a reader of the
/// file needs to fetch an expert.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExpertPlace {
    /// The part of the file the tensor is in.
    pub part: u16,
    /// The file offset of the matrix of expert 0.
    pub base: u64,
    /// Bytes from one expert's matrix to the next.
    pub stride: usize,
    /// Bytes of one matrix.
    pub len: usize,
}

impl<'g> ExpertStack<'g> {
    /// The element type the experts are stored in.
    pub fn ty(&self) -> GgmlType {
        self.ty
    }

    /// The number of experts.
    pub fn n_expert(&self) -> usize {
        self.n_expert
    }

    /// The stored bytes of one expert's matrix.
    pub fn expert_bytes(&self) -> usize {
        self.size
    }

    /// What the outputs of expert `expert`'s matrix are multiplied by ([`Matrix::factor`]).
    ///
    /// # Panics
    ///
    /// Panics when `expert` is out of range.
    pub fn factor(&self, expert: usize) -> f32 {
        assert!(expert < self.n_expert, "the layer has {} experts", self.n_expert);
        self.factors.map_or(1.0, |factors| {
            let (factors, _) = factors.as_chunks::<4>();
            f32::from_le_bytes(factors[if factors.len() == 1 { 0 } else { expert }])
        })
    }

    /// Whether the file holds a factor for the experts.
    pub fn has_factors(&self) -> bool {
        self.factors.is_some()
    }

    /// Where the matrix of expert 0 starts in the tensor that holds the stack,
    /// and the bytes from one expert's matrix to the next: what a reader of the
    /// file needs to fetch one expert.
    pub fn span(&self) -> (usize, usize) {
        (self.skip, self.stride)
    }

    /// Where the experts are in the file the stack was read from.
    pub fn place(&self) -> ExpertPlace {
        ExpertPlace {
            part: self.part,
            base: self.offset + self.skip as u64,
            stride: self.stride,
            len: self.size,
        }
    }

    /// The experts with their matrices read as `rows` rows of `cols` values
    /// ([`Matrix::with_sides`]).
    pub(crate) fn with_sides(&self, rows: usize, cols: usize) -> Self {
        let matrix = self.expert(0).with_sides(rows, cols);
        Self { rows: matrix.rows, cols: matrix.cols, ..*self }
    }

    /// The matrix of expert `expert`: a view of its bytes in the mapped file.
    ///
    /// # Panics
    ///
    /// Panics when `expert` is out of range.
    pub fn expert(&self, expert: usize) -> Matrix<'g> {
        assert!(expert < self.n_expert, "the layer has {} experts", self.n_expert);
        let at = self.skip + expert * self.stride;
        Matrix::new(self.ty, self.rows, self.cols, &self.data[at..at + self.size])
            .with_factor(self.factor(expert))
    }
}

/// The tensors of one file, taken by name; the names taken are kept, so that
/// a tensor no one took can be refused at the end.
pub(crate) struct Table<'g> {
    gguf: &'g Gguf,
    claimed: HashSet<String>,
    /// Whether the products of the matrices apply their factors.
    factors: bool,
}

/// Whether a tensor recorded with `found` dimensions has the `expected` shape, ignoring trailing
/// 1s on either side (some of unsloth's Muse Glimmer quants record every tensor with four).
fn dims_match(found: &[u64], expected: &[u64]) -> bool {
    ares_gguf::trimmed_dims(found) == ares_gguf::trimmed_dims(expected)
}

impl<'g> Table<'g> {
    pub(crate) fn new(gguf: &'g Gguf) -> Self {
        Self { gguf, claimed: HashSet::new(), factors: true }
    }

    /// The tensors of a file whose matrices are multiplied without their factors
    /// ([`Matrix::factor`]): one that has some is refused.
    pub(crate) fn without_factors(gguf: &'g Gguf) -> Self {
        Self { factors: false, ..Self::new(gguf) }
    }

    /// The tensor `name`, `None` when the file has none; one of other
    /// dimensions than `dims` is an error.
    pub(crate) fn find(
        &mut self,
        name: &str,
        dims: &[u64],
    ) -> Result<Option<&'g TensorInfo>, FileError> {
        let Some(info) = self.gguf.tensor(name) else { return Ok(None) };
        if !dims_match(info.dims.as_slice(), dims) {
            return Err(FileError::TensorShape {
                name: name.to_owned(),
                found: info.dims.as_slice().to_vec(),
                expected: dims.to_vec(),
            });
        }
        self.claimed.insert(name.to_owned());
        Ok(Some(info))
    }

    /// The tensor `name` of dimensions `dims`, which the file must have.
    pub(crate) fn info(&mut self, name: &str, dims: &[u64]) -> Result<&'g TensorInfo, FileError> {
        self.find(name, dims)?.ok_or_else(|| FileError::MissingTensor { name: name.to_owned() })
    }

    /// The bytes of `info`, taken as `rows` rows of `cols` values each, after
    /// checking that a row is a whole number of blocks and that its first one
    /// decodes: a type that cannot be decoded is an error of loading, not of
    /// the first multiplication. Only that one row is read.
    pub(crate) fn rows(
        &self,
        info: &'g TensorInfo,
        cols: usize,
        rows: u64,
    ) -> Result<&'g [u8], FileError> {
        let data = self.bytes(info);
        let row_bytes = info.ty.bytes_for(cols as u64).filter(|b| b * rows == data.len() as u64);
        let Some(row_bytes) = row_bytes else {
            return Err(FileError::TensorRows { name: info.name.clone(), ty: info.ty, cols });
        };
        let mut first = vec![0.0; cols];
        ares_quant::dequantize(info.ty, &data[..row_bytes as usize], &mut first).map_err(
            |source| FileError::TensorType { name: info.name.clone(), ty: info.ty, source },
        )?;
        Ok(data)
    }

    /// The matrix `name` of `rows` rows of `cols` values, `None` when the
    /// file has none.
    pub(crate) fn optional_matrix(
        &mut self,
        name: &str,
        cols: usize,
        rows: usize,
    ) -> Result<Option<Matrix<'g>>, FileError> {
        let Some(info) = self.find(name, &[cols as u64, rows as u64])? else { return Ok(None) };
        let data = self.rows(info, cols, rows as u64)?;
        let factor = self
            .factors(info, 1)?
            .map_or(1.0, |stored| f32::from_le_bytes(*stored.first_chunk().expect("one value")));
        Ok(Some(
            Matrix::new(info.ty, rows, cols, data).named(info.name.as_str()).with_factor(factor),
        ))
    }

    /// The factors the file holds beside the matrix `matrix` ([`Matrix::factor`]), as stored:
    /// one, or one for each of its `n_expert` experts. `None` where it holds none.
    ///
    /// The scale of its input (`<matrix>.input_scale`) is taken too, and changes nothing
    /// ([`Table::finish`]).
    ///
    /// `<matrix>.scale` is what llama.cpp's converter writes beside a matrix of an NVFP4 file:
    /// the checkpoint's scale of the whole tensor, or of each expert. The kernels multiply the
    /// outputs of NVFP4 matrices by it and of no other type, and it is one value for a product.
    /// So a scale of another shape (FP8 files have one for each output row), beside a matrix of
    /// another type, or of the embedding table (whose rows are read, not multiplied; llama.cpp
    /// refuses that too) is refused by its name, unless all of it is 1.
    fn factors(
        &mut self,
        matrix: &'g TensorInfo,
        n_expert: usize,
    ) -> Result<Option<&'g [u8]>, FileError> {
        let base = matrix.name.strip_suffix(".weight").unwrap_or(&matrix.name);
        let gguf = self.gguf;
        if let Some(input) = gguf.tensor(&format!("{base}.input_scale")) {
            self.claimed.insert(input.name.clone());
        }
        let Some(info) = gguf.tensor(&format!("{base}.scale")) else { return Ok(None) };
        self.claimed.insert(info.name.clone());
        let values = self.decode(info)?;
        if values.iter().all(|v| *v == 1.0) {
            return Ok(None);
        }
        let taken = matrix.ty == GgmlType::NVFP4 && base != "token_embd";
        let applies = self.factors
            && taken
            && info.ty == GgmlType::F32
            && (values.len() == 1 || values.len() == n_expert)
            && values.iter().all(|v| v.is_finite());
        if !applies {
            return Err(Self::refused(matrix, info));
        }
        Ok(Some(gguf.data(info)))
    }

    fn refused(matrix: &TensorInfo, scale: &TensorInfo) -> FileError {
        FileError::MatrixScale {
            name: scale.name.clone(),
            weight: matrix.name.clone(),
            ty: matrix.ty,
            dims: scale.dims.as_slice().to_vec(),
        }
    }

    /// `m`, which a kernel reads that knows no factor of a matrix: refused where it has one.
    pub(crate) fn plain(&self, m: Matrix<'g>) -> Result<Matrix<'g>, FileError> {
        let Some((name, _)) = m.name.filter(|_| m.factor != 1.0) else { return Ok(m) };
        let scale = format!("{}.scale", name.strip_suffix(".weight").unwrap_or(name));
        let tensors = (self.gguf.tensor(name), self.gguf.tensor(&scale));
        let (Some(matrix), Some(scale)) = tensors else {
            return Err(FileError::MissingTensor { name: scale });
        };
        Err(Self::refused(matrix, scale))
    }

    /// The matrix `name` of `rows` rows of `cols` values.
    pub(crate) fn matrix(
        &mut self,
        name: &str,
        cols: usize,
        rows: usize,
    ) -> Result<Matrix<'g>, FileError> {
        self.optional_matrix(name, cols, rows)?
            .ok_or_else(|| FileError::MissingTensor { name: name.to_owned() })
    }

    /// Two matrices that read the same input, `a` of `rows_a` rows and `b` of
    /// `rows_b` rows of `cols` values: from the tensor `merged` that holds the
    /// rows of `a` and then those of `b` (as llama.cpp's converter writes such
    /// pairs since Qwen4-35B-A3B, so that one product computes both), or from
    /// the two tensors of their own when the file has no `merged`. The rows of
    /// the merged tensor are cut as they are stored: each half is a view of
    /// the file's bytes, whatever its type.
    pub(crate) fn matrix_pair(
        &mut self,
        merged: &str,
        [a, b]: [&str; 2],
        cols: usize,
        [rows_a, rows_b]: [usize; 2],
    ) -> Result<(Matrix<'g>, Matrix<'g>), FileError> {
        match self.optional_matrix(merged, cols, rows_a + rows_b)? {
            Some(both) => Ok((both.slice(0..rows_a), both.slice(rows_a..rows_a + rows_b))),
            None => Ok((self.matrix(a, cols, rows_a)?, self.matrix(b, cols, rows_b)?)),
        }
    }

    /// The matrices of `n_expert` experts, each `rows` rows of `cols` values, stored as the
    /// tensor `name`, one expert after the other.
    pub(crate) fn experts(
        &mut self,
        name: &str,
        cols: usize,
        rows: usize,
        n_expert: usize,
    ) -> Result<ExpertStack<'g>, FileError> {
        let info = self.info(name, &[cols as u64, rows as u64, n_expert as u64])?;
        let data = self.rows(info, cols, (rows * n_expert) as u64)?;
        let size = data.len() / n_expert;
        let factors = self.factors(info, n_expert)?;
        let (part, offset) = (info.part, info.offset);
        let stack = ExpertStack {
            ty: info.ty,
            n_expert,
            rows,
            cols,
            data,
            stride: size,
            skip: 0,
            size,
            part,
            offset,
            factors,
        };
        Ok(stack)
    }

    /// Two stacks stored as one tensor, each expert's `rows` rows of the first
    /// followed by its `rows` rows of the second.
    pub(crate) fn fused_experts(
        &mut self,
        name: &str,
        cols: usize,
        rows: usize,
        n_expert: usize,
    ) -> Result<[ExpertStack<'g>; 2], FileError> {
        let info = self.info(name, &[cols as u64, 2 * rows as u64, n_expert as u64])?;
        let data = self.rows(info, cols, (2 * rows * n_expert) as u64)?;
        let stride = data.len() / n_expert;
        let size = stride / 2;
        let factors = self.factors(info, n_expert)?;
        Ok([0, size].map(|skip| ExpertStack {
            ty: info.ty,
            n_expert,
            rows,
            cols,
            data,
            stride,
            skip,
            size,
            factors,
            part: info.part,
            offset: info.offset,
        }))
    }

    /// The stored bytes of `info`.
    pub(crate) fn bytes(&self, info: &'g TensorInfo) -> &'g [u8] {
        self.gguf.data(info)
    }

    /// All values of `info` decoded to `f32`.
    pub(crate) fn decode(&self, info: &'g TensorInfo) -> Result<Vec<f32>, FileError> {
        let mut out = vec![0.0; info.dims.as_slice().iter().product::<u64>() as usize];
        ares_quant::dequantize(info.ty, self.bytes(info), &mut out).map_err(|source| {
            FileError::TensorType { name: info.name.clone(), ty: info.ty, source }
        })?;
        Ok(out)
    }

    /// The tensor `name` of dimensions `dims` decoded to `f32`, `None` when
    /// the file has none.
    pub(crate) fn optional_floats(
        &mut self,
        name: &str,
        dims: &[u64],
    ) -> Result<Option<Vec<f32>>, FileError> {
        self.find(name, dims)?.map(|info| self.decode(info)).transpose()
    }

    /// The tensor `name` of dimensions `dims` decoded to `f32`.
    pub(crate) fn floats(&mut self, name: &str, dims: &[u64]) -> Result<Vec<f32>, FileError> {
        let info = self.info(name, dims)?;
        self.decode(info)
    }

    /// The vector `name` of `len` values decoded to `f32`, stored as a vector or as a matrix of
    /// one column (`[len, 1]`, as Qwen4-35B-A3B's BF16 file stores the gates of its shared
    /// experts, or padded with trailing 1s).
    pub(crate) fn vector(&mut self, name: &str, len: usize) -> Result<Vec<f32>, FileError> {
        self.floats(name, &[len as u64])
    }

    /// The first tensor of the file that no one took and for which `ours`
    /// holds.
    pub(crate) fn unclaimed(&self, ours: impl Fn(&str) -> bool) -> Option<&'g TensorInfo> {
        self.gguf.tensors().iter().find(|t| ours(&t.name) && !self.claimed.contains(&t.name))
    }

    /// Refuses the first tensor of the file that no one took and for which
    /// `ours` holds: it is not part of `of` (a noun, "the qwen35
    /// architecture").
    ///
    /// The scales llama.cpp's converter writes beside a matrix of an NVFP4 or
    /// FP8 file are the exception. `<matrix>.scale` was taken with its matrix
    /// ([`Table::factors`]); beside a tensor that is not one, only a scale of 1
    /// is left out, and another is refused by its name ([`FileError::MatrixScale`]).
    /// `<matrix>.input_scale` divides the matrix's input before it is rounded
    /// and multiplies the product back: Ares rounds an input with a scale for
    /// every 32 values, so a scale of the whole input changes nothing (#249).
    pub(crate) fn finish(
        &self,
        of: &'static str,
        ours: impl Fn(&str) -> bool,
    ) -> Result<(), FileError> {
        let unclaimed =
            self.gguf.tensors().iter().filter(|t| ours(&t.name) && !self.claimed.contains(&t.name));
        for extra in unclaimed {
            let name = extra.name.as_str();
            let scaled = |suffix: &str| {
                let base = name.strip_suffix(suffix)?;
                let weight = format!("{base}.weight");
                self.gguf.tensor(&weight).is_some().then_some(weight)
            };
            if scaled(".input_scale").is_some() {
                continue;
            }
            let Some(weight) = scaled(".scale") else {
                return Err(FileError::UnexpectedTensor { name: name.to_owned(), of });
            };
            if self.decode(extra)?.into_iter().any(|value| value != 1.0) {
                let ty = self.gguf.tensor(&weight).map_or(extra.ty, |weight| weight.ty);
                return Err(FileError::MatrixScale {
                    name: name.to_owned(),
                    weight,
                    ty,
                    dims: extra.dims.as_slice().to_vec(),
                });
            }
        }
        Ok(())
    }
}

/// The number of tokens of a model whose embedding table `token_embd.weight`
/// has rows of `n_embd` values: its rows, which the vocabulary of the file
/// (`tokenizer.ggml.tokens`) must match when it has one.
pub(crate) fn vocabulary(gguf: &Gguf, n_embd: usize) -> Result<usize, FileError> {
    let name = "token_embd.weight";
    let embd = gguf.tensor(name).ok_or_else(|| FileError::MissingTensor { name: name.into() })?;
    let dims = ares_gguf::trimmed_dims(embd.dims.as_slice());
    if dims.len() != 2 || dims[0] != n_embd as u64 {
        return Err(FileError::TensorShape {
            name: name.into(),
            found: embd.dims.as_slice().to_vec(),
            expected: vec![n_embd as u64, dims.get(1).copied().unwrap_or(0)],
        });
    }
    if let Some(tokens) = gguf.array("tokenizer.ggml.tokens")
        && tokens.len() != dims[1]
    {
        return Err(FileError::BadKey {
            key: "tokenizer.ggml.tokens".into(),
            problem: format!("has {} entries but {name} has {} rows", tokens.len(), dims[1]),
        });
    }
    Ok(dims[1] as usize)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ares_gguf::GgufBuilder;

    /// A tensor written with four dimensions, padded with trailing 1s (as some of unsloth's
    /// Muse Glimmer quants are), is taken as the same shape as its real dimensions, by the
    /// weight table and by the vocabulary check. A leading or middle 1 is not trimmed.
    #[test]
    fn trailing_one_dimensions_match_their_real_shape() {
        let dir = std::env::temp_dir().join(format!("ares-table-dims-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("padded.gguf");
        let values: Vec<f32> = (0..12).map(|i| i as f32).collect();
        GgufBuilder::new()
            .str_array("tokenizer.ggml.tokens", &["a", "b", "c", "d", "e", "f"])
            .tensor_f32("token_embd.weight", &[2, 6, 1, 1], &values)
            .tensor_f32("norm.weight", &[2, 1, 1, 1], &[1.0, 2.0])
            .write(&path)
            .unwrap();
        let gguf = Gguf::open(&path).unwrap();
        assert_eq!(vocabulary(&gguf, 2).unwrap(), 6);
        let mut table = Table::new(&gguf);
        assert!(table.info("token_embd.weight", &[2, 6]).is_ok());
        assert!(table.info("norm.weight", &[2]).is_ok());
        let values = table.floats("token_embd.weight", &[2, 6]).unwrap();
        assert_eq!(values, (0..12).map(|i| i as f32).collect::<Vec<_>>());
        assert!(matches!(
            table.find("token_embd.weight", &[2, 5]),
            Err(FileError::TensorShape { .. })
        ));
        assert!(!dims_match(&[1, 2], &[2]), "[1, n] is not [n]");
        assert!(!dims_match(&[2, 1, 3], &[2, 3]), "a 1 before a real dimension stays");
        assert!(dims_match(&[2, 1, 1, 1], &[2, 1]));
        let _ = std::fs::remove_dir_all(dir);
    }

    /// The factors a file holds beside its matrices: one, or one for each expert, of an NVFP4
    /// matrix; any other is refused by its name.
    #[test]
    fn a_scale_no_kernel_applies_is_refused_by_name() {
        let dir = std::env::temp_dir().join(format!("ares-table-scales-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let (nvfp4, mxfp4) = (GgmlType::NVFP4, GgmlType::MXFP4);
        let experts = |ty: GgmlType, scales: &[f32], name: &str| {
            let path = dir.join(format!("{name}.gguf"));
            let bytes = ty.bytes_for(64 * 2 * 3).unwrap() as usize;
            GgufBuilder::new()
                .tensor("e.weight", &[64, 2, 3], ty, vec![0x11; bytes])
                .tensor_f32("e.scale", &[scales.len() as u64], scales)
                .write(&path)
                .unwrap();
            Gguf::open(&path).unwrap()
        };
        let file = experts(nvfp4, &[0.5, 0.25, 2.0], "each");
        let stack = Table::new(&file).experts("e.weight", 64, 2, 3).unwrap();
        assert_eq!([0, 1, 2].map(|e| stack.factor(e)), [0.5, 0.25, 2.0]);
        let file = experts(nvfp4, &[0.5], "one");
        let stack = Table::new(&file).experts("e.weight", 64, 2, 3).unwrap();
        assert_eq!([0, 1, 2].map(|e| stack.factor(e)), [0.5; 3]);

        for (ty, scales, name) in [
            (nvfp4, &[0.5f32, 0.25][..], "two for three experts"),
            (nvfp4, &[0.5, f32::NAN, 1.0], "no number"),
            (mxfp4, &[0.5], "beside another type"),
        ] {
            let file = experts(ty, scales, name);
            let refused = Table::new(&file).experts("e.weight", 64, 2, 3);
            let refused = refused.err().unwrap_or_else(|| panic!("{name} is taken"));
            assert!(refused.to_string().contains("e.scale"), "{name}: {refused}");
        }
        // Where the kernels know no factors, one that is not 1 is refused too.
        let file = experts(nvfp4, &[0.5], "tower");
        assert!(Table::without_factors(&file).experts("e.weight", 64, 2, 3).is_err());
        let file = experts(nvfp4, &[1.0], "tower of ones");
        assert!(Table::without_factors(&file).experts("e.weight", 64, 2, 3).is_ok());
        let _ = std::fs::remove_dir_all(dir);
    }
}
