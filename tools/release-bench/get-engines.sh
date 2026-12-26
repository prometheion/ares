#!/bin/bash
# get-engines.sh DIR 35B-FILE [strata|llama|all]: the other engines at the versions of the comparison, into DIR.
# Nothing is installed outside DIR, and what is there already is kept. It needs curl, tar, Python 3.11 or newer with
# venv, and for the file 35B-FILE (…Q8_0-00001-of-00002.gguf) about 40 GB in DIR.
set -eu
[ $# -ge 2 ] || { sed -n '2,4p' "$0"; exit 2; }
mkdir -p "$1/downloads"; dir=$(realpath "$1"); model=$(realpath "$2"); what=${3:-all}
get() {   # name, sha256 (- for none), address
  local file=$dir/downloads/$1
  [ -s "$file" ] || { echo "fetching $1"; curl -fL -C - --retry 9 --retry-all-errors -o "$file.part" "$3" && mv "$file.part" "$file"; }
  [ "$2" = - ] || echo "$2  $file" | sha256sum -c --quiet || { echo "$1 has another sha256: delete it and start again"; exit 1; }
}
unpack() { [ -d "$dir/$2" ] || { mkdir -p "$dir/$2.new"; tar xzf "$dir/downloads/$1" -C "$dir/$2.new" ${3:+--strip-components=$3}; mv "$dir/$2.new" "$dir/$2"; }; }

if [ "$what" != strata ]; then
  L=https://github.com/ggml-org/llama.cpp/releases/download/b13712
  get llama.tar.gz acb2fb786167d7656d136ef2f9b8cca3e780a89cb825a32a281d875bcef7d817 $L/llama-b13712-bin-ubuntu-cuda-13.5-x64.tar.gz
  get llama-cuda.tar.gz e8f3449a9b8d56356afc688380327760c438ad85eb9e86448bda41df7b9aa24b $L/cudart-llama-b13712-bin-ubuntu-cuda-13.5-x64.tar.gz
  unpack llama.tar.gz llama-b13712 1
  # CUDA's libraries beside the program, for a machine without them
  [ -e "$dir/llama-b13712/.cuda" ] || { tar xzf "$dir/downloads/llama-cuda.tar.gz" -C "$dir/llama-b13712" --strip-components=1; touch "$dir/llama-b13712/.cuda"; }
  LD_LIBRARY_PATH=$dir/llama-b13712 "$dir/llama-b13712/llama-server" --version
fi
if [ "$what" != llama ]; then
  S=https://github.com/Niko1221/Strata
  get strata-source.tar.gz 453b3c2697ffeef54a3253b554d0ba03664eefe4726a7bbb19452bb6152653bd $S/archive/refs/tags/v0.2.44.tar.gz
  get strata-q4-lite.tar.gz 80857f3009a51ae515d605a5e7c7d200246c5d2b5669547b8d017c656a12c324 \
    $S/releases/download/v0.2.42/strata-q4-lite-0.1.94-linux-x86_64-cuda-cuda13.tar.gz
  get strata-engine.tar.gz 67a45d7d7e1c9b5e15f13ee402eae61053db774ef8bf48f707d7fbeb00120740 \
    $S/releases/download/v0.2.42/strata-engine-0.1.94-linux-x86_64-cuda-cuda13.tar.gz
  unpack strata-source.tar.gz Strata-0.2.44 1
  unpack strata-q4-lite.tar.gz strata-q4-lite-0.1.94
  unpack strata-engine.tar.gz strata-engine-0.1.94
  python=$dir/strata-python/bin/python
  [ -x "$python" ] || { python3 -m venv "$dir/strata-python"; "$python" -m pip install -q -r "$dir/Strata-0.2.44/terminal/requirements.txt"; }
  # What Strata's setup does with a GGUF of Qwen4: a view of the 40 blocks, the pack, the draft layer of the file.
  tools=$dir/Strata-0.2.44/terminal/tools; mkdir -p "$dir/packs"; cd "$dir/packs"; export PYTHONDONTWRITEBYTECODE=1
  [ -e q8.done ] || {
    "$python" "$tools/qwen4_split_gguf.py" --gguf "$model" --out q8-trunk40.gguf
    "$python" "$tools/iq_pack.py" --gguf q8-trunk40.gguf --out q8-pack --compat-bf16
    "$python" "$tools/qwen4_mtp_rt.py" --gguf "$model" --out q8-mtp-rt --experts native
    touch q8.done
  }
fi
echo "done: $dir"
