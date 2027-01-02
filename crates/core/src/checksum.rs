//! A checksum that finds damage in what the engine keeps on a drive.

/// A 64-bit checksum over `parts`, eight bytes at a time.
pub fn checksum<'a>(parts: impl Iterator<Item = &'a [u8]>) -> u64 {
    fn fold(a: u64, b: u64) -> u64 {
        let product = u128::from(a) * u128::from(b);
        (product as u64) ^ ((product >> 64) as u64)
    }
    let mut sum = 0x9e37_79b9_7f4a_7c15u64;
    for part in parts {
        let (words, tail) = part.as_chunks::<8>();
        for word in words {
            sum = fold(sum ^ u64::from_le_bytes(*word), 0xbf58_476d_1ce4_e5b9);
        }
        let mut last = [0u8; 8];
        last[..tail.len()].copy_from_slice(tail);
        sum =
            fold(sum ^ u64::from_le_bytes(last) ^ (part.len() as u64) << 56, 0x94d0_49bb_1331_11eb);
    }
    sum
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn any_bit_changes_the_sum_and_so_does_the_length() {
        let data: Vec<u8> = (0..1000u32).map(|i| (i * 7) as u8).collect();
        let sum = |bytes: &[u8]| checksum([bytes].into_iter());
        for at in [0, 7, 8, 500, 999] {
            let mut other = data.clone();
            other[at] ^= 1;
            assert_ne!(sum(&other), sum(&data), "byte {at}");
        }
        assert_ne!(sum(&data[..999]), sum(&data));
        assert_ne!(sum(&[0; 8]), sum(&[0; 16]));
    }
}
