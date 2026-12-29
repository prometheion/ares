//! What the recurrent block of a model computes: the sizes and the forms the models have, as
//! values every crate shares. The description of a model holds them, and the layer kernels of both
//! backends take them as arguments.
//! (`docs/dev/architecture/recurrent-kinds.md`)

use crate::Activation;

/// The geometry of a recurrent block: a delta rule that updates the matrix of every value head
/// `updates` times a row, each update with a key and a value of its own, and reads it once with
/// the row's query.
///
/// Its channels are the queries of every key head, then the keys of every update (all heads of the
/// first, then of the second, and so on), then the values of every update in the same order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RecurrentShape {
    /// Query and key heads.
    pub n_k_heads: u32,
    /// Value heads (a multiple of `n_k_heads`; value head `h` uses key head `h % n_k_heads`).
    pub n_v_heads: u32,
    /// The width of a query and key head.
    pub head_dim: u32,
    /// The width of a value head.
    pub head_v_dim: u32,
    /// The updates a row makes: 1 for the gated delta rule, 3 for the delta product of Mistral 5
    /// Nano.
    pub updates: u32,
    /// The width of the causal convolution (4).
    pub conv_kernel: u32,
}

impl RecurrentShape {
    /// A gated delta rule of one update whose heads all have the width `head_dim`.
    pub const fn delta_rule(
        n_k_heads: u32,
        n_v_heads: u32,
        head_dim: u32,
        conv_kernel: u32,
    ) -> Self {
        Self { n_k_heads, n_v_heads, head_dim, head_v_dim: head_dim, updates: 1, conv_kernel }
    }

    /// Values of the queries of a row, and of the keys of one update.
    pub const fn key_dim(&self) -> u32 {
        self.n_k_heads * self.head_dim
    }

    /// Values of the output of a row, and of the values of one update.
    pub const fn value_dim(&self) -> u32 {
        self.n_v_heads * self.head_v_dim
    }

    /// The channels that are normed head by head behind the convolution: queries and keys.
    pub const fn norm_dim(&self) -> u32 {
        (1 + self.updates) * self.key_dim()
    }

    /// Channels of the convolution: queries, keys and values.
    pub const fn conv_dim(&self) -> u32 {
        self.norm_dim() + self.updates * self.value_dim()
    }

    /// Values of the keys and values of a row, of all its updates.
    pub const fn kv_dim(&self) -> u32 {
        self.conv_dim() - self.key_dim()
    }

    /// Betas of a row: one an update and value head.
    pub const fn beta_dim(&self) -> u32 {
        self.updates * self.n_v_heads
    }

    /// Values of the convolution window of one sequence and block.
    pub const fn conv_state_len(&self) -> u64 {
        self.conv_dim() as u64 * (self.conv_kernel - 1) as u64
    }

    /// Values of the matrices of one sequence and block: `head_v_dim` rows of `head_dim` for every
    /// value head.
    pub const fn delta_state_len(&self) -> u64 {
        self.value_dim() as u64 * self.head_dim as u64
    }

    /// What of these sizes no kernel takes.
    pub fn check(&self) -> Result<(), String> {
        if self.head_dim != 128 {
            return Err(format!("head width {} (the kernels are built for 128)", self.head_dim));
        }
        if self.n_k_heads == 0
            || self.n_v_heads == 0
            || !self.n_v_heads.is_multiple_of(self.n_k_heads)
        {
            return Err(format!(
                "{} value heads over {} key heads",
                self.n_v_heads, self.n_k_heads
            ));
        }
        if self.updates == 0 || !self.conv_dim().is_multiple_of(128) {
            return Err(format!(
                "{} updates of values {} wide in {} heads (the channels are a multiple of 128)",
                self.updates, self.head_v_dim, self.n_v_heads
            ));
        }
        if self.conv_kernel < 2 || self.conv_kernel > 8 {
            return Err(format!("convolution width {} (2 to 8)", self.conv_kernel));
        }
        Ok(())
    }
}

/// The function of the output gate `z`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OutputGate {
    /// `silu(z)`: Qwen3.5, Qwen3.8 and Mistral 5 Nano.
    Silu,
    /// `sigmoid(z)`: qwen4exp.
    Sigmoid,
}

/// How a recurrent block gates and norms what it read, a value head at a time.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GatedNorm {
    pub gate: OutputGate,
    /// Where the gate stands: behind the norm, `rms(o) * weight * gate(z)`, or in front of it,
    /// `rms(o * gate(z)) * weight`.
    pub in_front: bool,
}

impl GatedNorm {
    /// The gate behind the norm.
    pub const fn behind(gate: OutputGate) -> Self {
        Self { gate, in_front: false }
    }

    /// The form as the kernels take it (`ARES_GATE_*` in `kernels/layer_norm.cuh`).
    pub fn code(&self) -> u32 {
        let gate = match self.gate {
            OutputGate::Silu => 0,
            OutputGate::Sigmoid => 1,
        };
        gate | u32::from(self.in_front) << 1
    }
}

/// A recurrent block as the kernels run it: its sizes, how its state is stored and its gated norm.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RecurrentForm {
    pub shape: RecurrentShape,
    /// Whether the matrices of the state are stored in f16, else in f32.
    pub state_f16: bool,
    pub norm: GatedNorm,
    /// The value heads the weights of the norm are for: 1 where all share one head's.
    pub norm_heads: u32,
}

/// The forms of the layer kernels that the layers of a model run: what a load makes ahead of the first
/// step on a backend that makes a pipeline for each (`ares_vulkan::LayerKernels::prepare`).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct LayerForms {
    /// The recurrent layers, where the device has any.
    pub recurrent: Option<RecurrentForm>,
    /// What the dense parts and the shared experts make of their products.
    pub activations: Vec<Activation>,
    /// Whether constants mix the residual streams, in a step of their own between the halves.
    pub fixed_streams: bool,
    /// Whether the model rotates queries or keys; otherwise no step computes a rotary table.
    pub rotates: bool,
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The sizes of Qwen3.8-27B's block and of Mistral 5 Nano's
    /// (`docs/dev/studies/mistral-5-nano.md`, sections 2 and 3.5).
    #[test]
    fn the_sizes_are_the_models() {
        let rule = RecurrentShape::delta_rule(16, 48, 128, 4);
        assert_eq!((rule.conv_dim(), rule.norm_dim(), rule.kv_dim()), (10_240, 4096, 8192));
        assert_eq!((rule.beta_dim(), rule.delta_state_len()), (48, 48 * 128 * 128));
        let product = RecurrentShape {
            n_k_heads: 24,
            n_v_heads: 24,
            head_dim: 128,
            head_v_dim: 64,
            updates: 3,
            conv_kernel: 4,
        };
        assert_eq!((product.key_dim(), product.value_dim()), (3072, 1536));
        assert_eq!((product.conv_dim(), product.norm_dim()), (16_896, 12_288));
        assert_eq!((product.beta_dim(), product.conv_state_len()), (72, 3 * 16_896));
        assert_eq!(product.delta_state_len(), 24 * 64 * 128);
        assert!(rule.check().is_ok() && product.check().is_ok());
        // Three heads of 64 values in three updates are no whole number of warps.
        assert!(RecurrentShape { n_k_heads: 3, n_v_heads: 3, ..product }.check().is_err());
        assert!(RecurrentShape { updates: 0, ..rule }.check().is_err());
        assert!(RecurrentShape { n_v_heads: 40, ..rule }.check().is_err());
    }
}
