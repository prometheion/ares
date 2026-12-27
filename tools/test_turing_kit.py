#!/usr/bin/env python3
"""Tests of tools/turing-kit: what it reads out of the benches' outputs, and what its archive leaves out.

    python3 tools/test_turing_kit.py
"""
import argparse
import json
import pathlib
import re
import sys
import tempfile
import unittest
import unittest.mock
import zipfile

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "turing-kit"))
sys.dont_write_bytecode = True

import run  # noqa: E402
import table  # noqa: E402


class Outputs(unittest.TestCase):
    """The forms the benches print in (crates/cuda/examples)."""

    def test_weights_at_few_rows(self):
        rows = list(table.few_rows("CUDA0 card\nq4_K 17408x5120 (50.1 MB, 32 copies), launches 4w/1 up to 8 rows, 8w/8 up to 16\n"
                                   "   1 rows: file   120.00 us  417.7 GB/s (host 1.20) | device   110.00 us  455.8 GB/s   92%\n"))
        self.assertEqual([(r["case"], r["us"], r["gbs"]) for r in rows], [("q4_K 17408x5120, 1 rows", 120.0, 417.7), ("q4_K 17408x5120, 1 rows", 110.0, 455.8)])

    def test_the_tensor_cores_products_are_shares_of_the_product_they_run(self):
        text = ("  q4_K table: up to 32 rows fast r32f (0.100 ms on the probe), exact r32f (0.100 ms)\n"
                "  q4_K table: up to 4294967295 rows fast r64h (0.100 ms on the probe), exact r64f (0.100 ms)\n"
                "  q4_K      1024 rows | int8*   2.000 ms  512000 rows/s   91.3 TOPS | f16h    3.000 ms  341333 rows/s   60.9 TOPS | layout    1.500 ms  682667 rows/s  121.7 TOPS\n")
        rows = list(table.prefill(text))
        self.assertEqual([(r["peak"], r["tops"], r["note"] != "") for r in rows], [("int8", 91.3, True), ("f16_f16", 60.9, False), ("f16_f16", 121.7, False)])
        self.assertAlmostEqual(table.share(rows[0], {"int8": 182.6, "read_gbs": 500}), 50)

    def test_the_short_table_keeps_the_fastest_path_and_one_layout(self):
        rows = [table.row("weights, tensor cores, int8", "q4_K, 1024 rows", 2.0, tops=90.0, peak="int8"), table.row("weights, tensor cores, f16", "q4_K, 1024 rows", 3.0, tops=60.0, peak="f16_f32"),
                table.row("weights, tensor cores, int8", "q4_K, 512 rows", 1.0, tops=80.0, peak="int8"), table.row("weights, file's layout", "q4_K 8x8, 1 rows", 1.0, 1.0),
                table.row("weights, device's layout", "q4_K 8x8, 1 rows", 1.0, 1.0), table.row("weights, file's layout", "iq2_xxs 8x8, 1 rows", 1.0, 1.0)]
        self.assertEqual([rows.index(one) for one in table.short(rows)], [0, 4, 5])

    def test_the_mixers_read_of_both_checkouts(self):
        line = "  1 rows: down    5.00 us   400 GB/s | up    5.00 us   400 GB/s | both   10.00 us   400 GB/s | one launch    9.00 us   444 GB/s"
        head = "CUDA0 card (46 multiprocessors), 4 streams of 2048, rank 256\nq8_0 (2.23 MB a matrix, 240 copies of each)\n"
        self.assertEqual(len(list(table.mixer(head + line + "\n"))), 4)
        self.assertEqual(len(list(table.mixer(head + line + " (the two launches)\n"))), 3)
        prompt = "q8_0 (a prompt, 1 pieces of down, 60 copies)\n  64 rows: norm 1.0, down 2.0 | 12.5 us a read\n"
        self.assertEqual([r["us"] for r in table.mixer(prompt)], [12.5])

    def test_the_layers_columns(self):
        text = "\nDecode steps\n" + f"{'kernel (us per launch, GB/s)':<34}{'1 seq x 1 row':>20}{'1 seq x 4 rows':>20}\n{'rms norm':<34}{'     1.5     28':>20}{'-':>20}\n"
        self.assertEqual([(r["kernel"], r["case"], r["us"], r["gbs"]) for r in table.layers(text)], [("layer, rms norm", "1 seq x 1 row", 1.5, 28.0)])

    def test_a_suite_that_dies_names_the_test_it_was_in(self):
        self.assertEqual(table.test_counts("test a ... ok\ntest b ... FAILED\n\nfailures:\n\nfailures:\n    b\n\ntest result: FAILED. 1 passed; 1 failed; 0 ignored\n"),
                         {"passed": 1, "failed": ["b"], "skipped_lines": 0})
        self.assertEqual(table.test_counts("test a ... ok\ntest b ... ")["failed"], ["b"])


class Options(unittest.TestCase):
    def test_every_option_the_kit_gives_is_the_examples_own(self):
        kit = run.Kit.__new__(run.Kit)
        for name, example, whole, short in run.BENCHES:
            self.assertTrue((run.REPO / f"crates/cuda/examples/{example}.rs").is_file(), example)
            left_out = {option for wanted in (whole, short) if wanted for option in kit.arguments(example, wanted)[1]}
            self.assertLessEqual(left_out, {run.NEEDS_OPTION.get(name)}, name)

    def test_an_option_the_checkout_lacks_goes_with_its_value(self):
        kit = run.Kit.__new__(run.Kit)
        kept, left_out = kit.arguments("mixer_read_bench", "--rows 1 --not-there 64,512 q8_0")
        self.assertEqual((kept, left_out), (["--device", "0", "--rows", "1", "q8_0"], ["--not-there"]))

    def test_every_example_is_run_or_named(self):
        there = {path.stem for path in (run.REPO / "crates/cuda/examples").glob("*.rs")}
        self.assertEqual(there - {example for _, example, _, _ in run.BENCHES} - set(run.OTHER_BENCHES) - set(run.NOT_TURING), set())


class Archive(unittest.TestCase):
    def clean(self):
        home = pathlib.Path("/home/jo.doe")
        with unittest.mock.patch("pathlib.Path.home", return_value=home), \
                unittest.mock.patch("os.uname", return_value=argparse.Namespace(nodename="blackbox.lan")), \
                unittest.mock.patch.dict("os.environ", {"USER": "jo.doe"}):
            return run.Cleaner({pathlib.Path("/home/jo.doe/ares/target"): "target"}, pathlib.Path("/mnt/games/llm/model.gguf"))

    def test_names_folders_and_numbers_go(self):
        clean = self.clean()
        text = clean("jo.doe@blackbox /home/jo.doe/wedding/a.log ~/taxes/b.log /home/jo.doe/ares/target/release/ares /mnt/games/llm/model.gguf '/data/Jo Private/b.gguf' /srv/secret/c.gguf "
                     "GPU-12345678-1234-1234-1234-123456789abc Serial Number: 0323456789012 aa:bb:cc:dd:ee:ff at 12:00:01")
        for word in ("jo.doe", "blackbox", "games", "secret", "wedding", "taxes", "12345678", "0323456789012", "aa:bb"):
            self.assertNotIn(word, text)
        self.assertIn("models/model.gguf", text)
        self.assertIn(" target/release/ares ", text)
        self.assertIn("12:00:01", text)

    def test_what_is_no_secret_stays(self):
        text = "crates/cuda/src/x.rs:12 https://github.com/prometheion/ares /usr/lib/libcuda.so 3 rows/s http://127.0.0.1:80/v1/models"
        self.assertEqual(self.clean()(text), text)

    def test_the_archive_has_clean_text_files_only(self):
        with tempfile.TemporaryDirectory() as folder, unittest.mock.patch("os.uname", return_value=argparse.Namespace(nodename="blackbox")):
            out = pathlib.Path(folder)
            for name in ("benches/peak.txt", "model/nsys-prompt.nsys-rep", "cache/profile.json", "build/programs.json", "model/kernels-prompt.csv"):
                (out / name).parent.mkdir(exist_ok=True)
                (out / name).write_text("on blackbox\n")
            kit = run.Kit.__new__(run.Kit)
            kit.out, kit.target, kit.commit, kit.args = out, out / "none", "0123456789ab", argparse.Namespace(model=None, strata=None, short=False)
            with unittest.mock.patch("run.say"):
                kit.pack()
            with zipfile.ZipFile(next(out.glob("*.zip"))) as archive:
                self.assertEqual(sorted(archive.namelist()), ["ares-turing/benches/peak.txt", "ares-turing/kernels.md", "ares-turing/model/kernels-prompt.csv", "ares-turing/table.md"])
                self.assertNotIn("blackbox", "".join(archive.read(name).decode() for name in archive.namelist()))


if __name__ == "__main__":
    unittest.main()
