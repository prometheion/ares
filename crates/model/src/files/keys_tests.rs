use std::path::PathBuf;

use ares_gguf::{Gguf, GgufBuilder, ValueType};

use super::FileError;
use super::keys::Keys;

fn open(name: &str, ty: ValueType, bytes: &[u8]) -> (PathBuf, Gguf) {
    let dir = std::env::temp_dir().join(format!("ares-keys-{name}-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("model.gguf");
    GgufBuilder::new().raw("test.x", ty, bytes).write(&path).unwrap();
    let gguf = Gguf::open(&path).unwrap();
    (dir, gguf)
}

#[test]
fn a_float_must_still_be_positive_and_finite_as_f32() {
    for (name, ty, bytes) in [
        ("underflow", ValueType::F64, 1e-60f64.to_le_bytes()),
        ("overflow", ValueType::F64, 1e300f64.to_le_bytes()),
    ] {
        let (dir, gguf) = open(name, ty, &bytes);
        let err = Keys::under(&gguf, "test").float("x").unwrap_err();
        assert!(
            matches!(&err, FileError::BadKey { key, problem }
                if key == "test.x" && problem.contains("32-bit float")),
            "{name}: {err}"
        );
        let _ = std::fs::remove_dir_all(dir);
    }
    let (dir, gguf) = open("ok", ValueType::F32, &1e-20f32.to_le_bytes());
    assert_eq!(Keys::under(&gguf, "test").float("x").unwrap(), 1e-20);
    let _ = std::fs::remove_dir_all(dir);
}
