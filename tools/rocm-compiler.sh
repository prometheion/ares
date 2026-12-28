#!/usr/bin/env bash
# Puts the compiler for AMD's kernels into a directory, without installing ROCm:
#
#   tools/rocm-compiler.sh <directory>
#   ROCM_PATH=<directory>/opt/rocm cargo build --release -p ares-server
#
# It is what crates/cuda/build.rs needs of ROCm and no more: AMD's clang, the device libraries
# and HIP's headers, from three of AMD's packages for Ubuntu 24.04 (546 MB to fetch). The
# packages are pinned by their sha256. They are unpacked, not installed, so their
# dependencies (HIP's runtime, the kernel driver's library) stay out: a build uses none of them.
# The one thing of the system the compiler needs is libxml2 (libxml2.so.2, the package libxml2).
# The release workflow and the check of the AMD kernels use it; a machine with ROCm does not
# need it. A directory that has it already is written over; take a new one for another version.
set -euo pipefail

version=7.2.4
base=https://repo.radeon.com/rocm/apt/$version/pool/main
packages="
3eb8d40b967001201768b4375144313ac5b0bb157137b6d631f8537ab2be3475 r/rocm-llvm/rocm-llvm_22.0.0.26084.70204-93~24.04_amd64.deb
78ed94b0732bfc3c0c6db7863eec777bb5d88c901d46c9f37ec925a2393dff89 r/rocm-device-libs/rocm-device-libs_1.0.0.70204-93~24.04_amd64.deb
1fd68b7e90c17d201563f9cd4eae536bd2cf089fad026181770be2750d552376 h/hip-dev/hip-dev_7.2.53211.70204-93~24.04_amd64.deb
"

if [ $# != 1 ]; then
  echo "usage: tools/rocm-compiler.sh <directory>" >&2
  exit 2
fi
mkdir -p "$1"
into=$(cd "$1" && pwd)
deb=$into/package.deb
trap 'rm -f "$deb"' EXIT
while read -r sum path; do
  [ -n "$sum" ] || continue
  curl -sSfL --retry 3 -o "$deb" "$base/$path"
  echo "$sum  $deb" | sha256sum -c --quiet - ||
    { echo "$path is not the pinned package: its sha256 differs" >&2; exit 1; }
  dpkg-deb -x "$deb" "$into"
done <<< "$packages"

# The packages lie in opt/rocm-<version>; opt/rocm is the name build.rs looks for.
ln -sfn "rocm-$version" "$into/opt/rocm"
"$into/opt/rocm/lib/llvm/bin/clang++" --version | head -1
echo "ROCM_PATH=$into/opt/rocm"
