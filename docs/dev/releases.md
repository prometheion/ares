# Releases

A release is one server binary for Linux x86_64, a tag `v<version>` on `main`, and a GitHub
release with the binary, its checksums and its notes. The workflow
`.github/workflows/release.yml` makes all of it; nothing is released on a push.

## Branches from 0.1.0 on

| Branch | What lands there | Releases |
| --- | --- | --- |
| `main` | bug fixes for the released version, and documents | patches: 0.1.1, 0.1.2 |
| `dev/0.2` | everything else: features, speed work, new models, and changes to an option or an API | the next minor version |

- **Until 0.1.0 is out**, `main` takes everything that release needs. `dev/0.2` is open since
  2026-12-24 for work that comes after it, such as new models, a new backend and the studies for
  them. `main` is merged into it often, so that the two do not grow apart.
- **A pull request** for a bug users of the release meet goes to `main`; every other one goes to
  `dev/0.2`. A bug that is only in `dev/0.2` is fixed there.
- **Fixes flow one way:** `main` is merged into `dev/0.2` after each patch, and at least once a
  week. Nothing is cherry-picked from `dev/0.2` to `main`: a fix both need is made on `main` first.
- **Issues:** GitHub closes the issues a pull request names only on `main`. One fixed in `dev/0.2`
  is closed by hand, with the version it comes in.
- **Testers** get a binary of `dev/0.2` from a dry run of the release workflow on that branch, which
  publishes nothing.
- **The minor release:** `dev/0.2` is merged into `main` with a merge commit, not squashed, so that
  its history stays. The release is then made on `main` as below, and `dev/0.3` is opened from its
  tag.

## Making one

1. On `main`, `CHANGELOG.md` has the lines of the release under `## Unreleased` (each pull
   request adds its own, see `AGENTS.md`, "Commits and pull requests").
2. Run the workflow with the version and `dry_run` set: Actions, release, Run workflow, or
   `gh workflow run release.yml -f version=0.1.0 -f dry_run=true`. It does everything but
   publish, and the run's artifact holds the files it would publish.
3. Run it again with `dry_run` off, on `main`. The version is `X.Y.Z`, without the `v`.
4. Hold merges to `main` until the run has published. The release commit is made on the commit
   the run started from and pushed to `main` as a fast-forward only after the build, hours
   later: a merge in between refuses the push, and the whole run has to be made again.

| Step | What it does | Where it stops |
| --- | --- | --- |
| The version | `X.Y.Z`, no tag of it yet, `CHANGELOG.md` in its form (`tools/release.py check`) | a run not on `main` without `dry_run`, a bad version, a tag that exists |
| The release commit | `tools/release.py prepare`: Unreleased under `## <version> - <date>`, an empty Unreleased above it, the version in `Cargo.toml` (and Cargo.lock by `cargo update --workspace`); then the tag `v<version>` on that commit, in the job's clone only | an Unreleased without a line, a version not newer than the last release or than `Cargo.toml`, a change to any other file |
| Host tests | `cargo test --workspace --locked --tests` and `cargo test --workspace --locked --doc` on the release commit, with its tag | a failing test |
| Build | `cargo zigbuild --release` for `x86_64-unknown-linux-gnu.2.28`, with `ARES_CUDA_ARCHS=75,80,86,89,120`, and with ROCm's compiler (`tools/rocm-compiler.sh`) `ARES_HIP_ARCHS=gfx10-3-generic,gfx11-generic,gfx12-generic` | kernels that do not build, AMD's too |
| Check | the newest glibc symbol is 2.28 or older; `ares --version` says `ares v<version> (<commit>, <date>)`; `ares --list-devices` starts without a driver | either check |
| Publish | pushes the release commit to `main` and the tag in one atomic push, then `gh release create --latest` with the notes of `tools/release.py notes` | `main` moved since the run started (the push is refused; hold merges and run the workflow again) |

The build job holds a read-only token. It hands the release commit and its tag to the publish
job as a git bundle, with the files; only the publish job may write, and it runs after every
check has passed.

## The binary

| | |
| --- | --- |
| Files | `ares-linux-x86_64.tar.gz` (the directory `ares-linux-x86_64/`: `ares`, `LICENSE`, `THIRD-PARTY-NOTICES`) and `SHA256SUMS`. The names carry no version, so `releases/latest/download/<name>` always fetches the newest. |
| glibc | 2.28 or newer: RHEL 8 and its rebuilds, Debian 10, Ubuntu 20.04 and newer. It is linked by zig against that glibc's symbols, in the CUDA 13 image `build.yml` uses (whose own glibc is 2.39), because LunarG's `glslc` comes for Ubuntu only. |
| Kernel | Linux 6.0 or newer with io_uring on for mixtures of experts (`crates/io` asks for `IORING_SETUP_SINGLE_ISSUER`), which is newer than the kernels the oldest of those systems came with. Dense models have no such need. |
| CUDA | machine code for 7.5, 8.0, 8.6, 8.9 and 12.0, no PTX: a class it has no code for is refused by `ares-cuda` and runs on Vulkan. 7.5 and 8.0 are untested on real cards. |
| HIP | machine code for RDNA 2, 3 (with 3.5) and 4, about 9 MB, built with the compiler of ROCm 7.2.4, whose packages the script pins. AMD's runtime is not in it: `libamdhip64.so.7` is the user's. CI builds the same kernels on every change (`AMD kernels` in `build.yml`). |
| Backend | chosen at run time ([hardware.md](../user/hardware.md#cuda-hip-or-vulkan)): CUDA where `libcuda.so.1` loads, implements CUDA 13.0 or newer and reports a device of a built class; HIP where its library loads and every discrete card is of RDNA 4; Vulkan otherwise, with a warning for a driver that is too old. Neither driver is linked: the binary starts on any machine and says what it finds. |
| Version | `ares v0.1.0 (<commit>, <date>)`. A build of the release's source archive (GitHub's "Source code") names it too: git fills in `crates/server/build/archive.txt` when it writes the archive. A build of any commit that does not carry the tag of the version in `Cargo.toml` names the commit alone (`crates/server/build.rs`). |

## When it fails

- **Before the publish job:** nothing was pushed or published. Mend the cause on `main` (a
  changelog line, a test) and run the workflow again.
- **The push is refused:** `main` moved while the run built. Hold merges to `main` and run the
  workflow again.
- **The publish job failed after the push** (the release was not made): re-run the failed job.
  It finds the tag on `origin` at the commit it built and goes on to the release.
- **A rule on `main`:** the push is made with the workflow's token as GitHub Actions. A
  ruleset that protects `main` must let GitHub Actions bypass it, or the push is refused.
