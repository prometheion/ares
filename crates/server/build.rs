//! Names the build, for `ares --version`, the first line of the log and `/props`
//! (`ares_server::BUILD_INFO`): `ares v0.1.0 (3f2a1bc, 2026-12-21)` for a release, `ares
//! 3f2a1bc (2026-12-21)` for any other commit (`build/describe.rs`).
//!
//! A release is a commit that carries the tag `v<version>` of the version in `Cargo.toml`; the
//! release workflow (`.github/workflows/release.yml`) sets both. A tag of another name or
//! version does not name the build.
//!
//! The commit is what `git rev-parse --short HEAD` says when the source is a
//! checkout of its own repository. A tree `git archive` wrote (GitHub's source
//! archive of a release is one) names its commit and its release tag in
//! `build/archive.txt`, which git fills in. Any other tree without `.git` (a copy
//! made with rsync) names the commit in `ARES_BUILD_COMMIT`; without either the
//! commit is `unknown`. A tree that lies inside some other repository is not
//! taken for a checkout of that one.
//!
//! The day is the UTC date the build script ran, or the one of
//! `SOURCE_DATE_EPOCH` (seconds since 1970) for a build that is to come out
//! the same twice. The script runs again when the commit or the tags change, not for
//! every edit, so a build of changes not yet committed carries the day the
//! commit was first built.

#[path = "build/describe.rs"]
mod describe;

use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=build/describe.rs");
    println!("cargo:rerun-if-env-changed=ARES_BUILD_COMMIT");
    println!("cargo:rerun-if-env-changed=SOURCE_DATE_EPOCH");

    let manifest =
        PathBuf::from(std::env::var_os("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR"));
    // The workspace's root: crates/server/..
    let root = manifest.join("../..");
    let version = std::env::var("CARGO_PKG_VERSION").expect("CARGO_PKG_VERSION");
    let (commit, tag) = match describe::checkout(&root, &version) {
        Some(checkout) => {
            for path in &checkout.watched {
                println!("cargo:rerun-if-changed={}", path.display());
            }
            (checkout.commit, checkout.tag)
        }
        None => {
            println!("cargo:rerun-if-changed=build/archive.txt");
            let archived = std::fs::read_to_string(manifest.join("build/archive.txt"))
                .ok()
                .and_then(|text| describe::archive(&text, &version));
            match archived {
                Some(archived) => (archived.commit, archived.tag),
                None => {
                    let named = std::env::var("ARES_BUILD_COMMIT")
                        .ok()
                        .map(|commit| commit.trim().to_owned())
                        .filter(|commit| !commit.is_empty());
                    (named.unwrap_or_else(|| "unknown".to_owned()), None)
                }
            }
        }
    };
    let info = describe::build_info(tag.as_deref(), &commit, &build_date());
    println!("cargo:rustc-env=ARES_BUILD_INFO={info}");
}

/// The day of the build, `YYYY-MM-DD` in UTC.
fn build_date() -> String {
    let seconds = std::env::var("SOURCE_DATE_EPOCH")
        .ok()
        .and_then(|value| value.trim().parse::<u64>().ok())
        .unwrap_or_else(|| {
            SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)
        });
    let (year, month, day) = civil_date(seconds / 86_400);
    format!("{year:04}-{month:02}-{day:02}")
}

/// The date of the day `days` after 1970-01-01 in the proleptic Gregorian
/// calendar (Howard Hinnant's `civil_from_days`, for days from 1970 on).
fn civil_date(days: u64) -> (u64, u64, u64) {
    let z = days + 719_468;
    let era = z / 146_097;
    let day_of_era = z % 146_097;
    let year_of_era =
        (day_of_era - day_of_era / 1460 + day_of_era / 36_524 - day_of_era / 146_096) / 365;
    let day_of_year = day_of_era - (365 * year_of_era + year_of_era / 4 - year_of_era / 100);
    let shifted_month = (5 * day_of_year + 2) / 153;
    let day = day_of_year - (153 * shifted_month + 2) / 5 + 1;
    let month = if shifted_month < 10 { shifted_month + 3 } else { shifted_month - 9 };
    let year = year_of_era + era * 400 + u64::from(month <= 2);
    (year, month, day)
}
