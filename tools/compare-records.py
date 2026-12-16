#!/usr/bin/env python3
"""Compare the step records two builds of the runtime wrote over the same tests.

    ARES_TEST_RECORDS=/tmp/before cargo test -p ares-runtime   # on the build before
    ARES_TEST_RECORDS=/tmp/after cargo test -p ares-runtime    # on the build after
    python3 tools/compare-records.py /tmp/before /tmp/after [/tmp/before-again]

Each directory holds a file per host executor (`ares_runtime::testing::RECORDS_TO`): its
records in the order they were handed over, each a little-endian u32 length and its bytes. A
test whose steps depend on how long they took (the price of a step is measured on the clock)
may write other records from one run to the next on the same build (the seeds of the sampler
rows, which a request that names none draws, are left out of the comparison everywhere): a third directory, a
second run of the build before, names those tests, and for them only the records before the
first one that differed from run to run are judged.

It prints one line per executor whose judged records differ, and a summary; it exits with 1 if
any did, or if an executor is in one build only.
"""
import os
import sys


# Where a record says how many rows are picked and where their sampler rows lie (header words
# 2 and `H_OFF_SAMPLERS`, `crates/runtime/src/record.rs`), the bytes of a sampler row
# (`SampleRow::BYTES`) and where its seed lies in it (words `W_SEED_LO` and `W_SEED_HI`,
# `crates/sampler/src/row.rs`).
H_PICKED, H_OFF_SAMPLERS = 2, 21
SAMPLE_ROW_BYTES, SEED_AT, SEED_BYTES = 128, 4, 8


def without_seeds(record):
    """The record with the seeds of its sampler rows set to 0: a request that names no seed
    draws one, so they differ from run to run whatever the conductor does."""
    if len(record) < 4 * (H_OFF_SAMPLERS + 1):
        return record
    word = lambda i: int.from_bytes(record[4 * i:4 * i + 4], 'little')
    picked, at = word(H_PICKED), word(H_OFF_SAMPLERS)
    out = bytearray(record)
    for row in range(picked):
        seed = at + row * SAMPLE_ROW_BYTES + SEED_AT
        if seed + SEED_BYTES <= len(out):
            out[seed:seed + SEED_BYTES] = bytes(SEED_BYTES)
    return bytes(out)


def records(path):
    with open(path, 'rb') as f:
        data = f.read()
    out, at = [], 0
    while at + 4 <= len(data):
        n = int.from_bytes(data[at:at + 4], 'little')
        out.append(without_seeds(data[at + 4:at + 4 + n]))
        at += 4 + n
    return out


def first_difference(a, b):
    for k, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return k
    return None if len(a) == len(b) else min(len(a), len(b))


def main():
    if len(sys.argv) not in (3, 4):
        sys.exit(__doc__)
    before, after = sys.argv[1], sys.argv[2]
    again = sys.argv[3] if len(sys.argv) == 4 else None
    names = sorted(set(os.listdir(before)) | set(os.listdir(after)))
    steady = varying = differ = missing = 0
    records_compared = 0
    for name in names:
        a_path, b_path = os.path.join(before, name), os.path.join(after, name)
        if not (os.path.exists(a_path) and os.path.exists(b_path)):
            missing += 1
            print(f'{name}: only in {"the build before" if os.path.exists(a_path) else "the build after"}')
            continue
        a, b = records(a_path), records(b_path)
        # The records the build before wrote alike in both its runs.
        judged = len(a)
        if again is not None:
            c_path = os.path.join(again, name)
            moved = first_difference(a, records(c_path)) if os.path.exists(c_path) else 0
            judged = len(a) if moved is None else moved
        k = first_difference(a, b)
        records_compared += min(judged, len(b))
        if judged < len(a):
            varying += 1
        else:
            steady += 1
        if k is not None and k < judged:
            differ += 1
            print(f'{name}: record {k} of {len(a)} before and {len(b)} after differs')
    print(
        f'{steady} executors wrote the same records in both runs before, {varying} others from '
        f'run to run (judged up to the first that moved); {differ} wrote other records after; '
        f'{missing} are in one build only; {records_compared} records compared'
    )
    sys.exit(1 if differ or missing else 0)


if __name__ == '__main__':
    main()
