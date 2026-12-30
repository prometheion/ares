//! What the image tower's plan takes from the facade without a device: the step in which each
//! backend's tile kernels take the inputs of a matrix (`Kernels::matmul_input_multiple`), which
//! decides how far a float matrix like `ffn_down` (4304 inputs) is padded, and that the tower's
//! kernels are a trait of both backends (a compile-time fact the test states).

use ares_core::GgmlType;
use ares_gpu::{Cuda, Gpu, Kernels as _, TowerKernels, Vulkan};

fn step<B: Gpu>(ty: GgmlType) -> u32 {
    B::Kernels::matmul_input_multiple(ty)
}

#[test]
fn the_backends_take_inputs_in_their_own_steps() {
    // Floats: the tile kernels' step of K, 32 on CUDA and 64 on Vulkan.
    for ty in [GgmlType::F16, GgmlType::F32, GgmlType::BF16] {
        assert_eq!(step::<Cuda>(ty), 32, "{ty:?}");
        assert_eq!(step::<Vulkan>(ty), 64, "{ty:?}");
    }
    // Quantized types: whole blocks, and at least the step.
    assert_eq!(step::<Cuda>(GgmlType::Q8_0), 32);
    assert_eq!(step::<Vulkan>(GgmlType::Q8_0), 64);
    for ty in [GgmlType::Q4_K, GgmlType::Q6_K, GgmlType::IQ2_XXS] {
        assert_eq!(step::<Cuda>(ty), 256, "{ty:?}");
        assert_eq!(step::<Vulkan>(ty), 256, "{ty:?}");
    }
    // The tower's `ffn_down` (4304 inputs) is padded to 4320 on CUDA and 4352 on Vulkan.
    assert_eq!(4304u32.next_multiple_of(step::<Cuda>(GgmlType::F16)), 4320);
    assert_eq!(4304u32.next_multiple_of(step::<Vulkan>(GgmlType::F16)), 4352);
}

/// Both backends implement the tower's kernels, and only the attention's head sizes they have
/// kernels for are named by `has_attention` (72 is the Qwen3.8 projectors', 96 Muse
/// Glimmer's, 128 pixtral's).
#[test]
fn both_backends_have_the_tower_kernels_for_the_projectors_heads() {
    fn has<B: Gpu>(head_dim: u32) -> bool {
        <B::TowerKernels as TowerKernels<B>>::has_attention(head_dim)
    }
    for head in [72, 96, 128, 64, 80] {
        let expect = [72, 96, 128].contains(&head);
        assert_eq!(has::<Cuda>(head), expect, "CUDA, heads of {head}");
        assert_eq!(has::<Vulkan>(head), expect, "Vulkan, heads of {head}");
    }
}
