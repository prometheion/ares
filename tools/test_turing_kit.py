#!/usr/bin/env python3
"""Tests of tools/turing-kit: what it reads out of the benches' outputs, and what its archive leaves out.

    python3 tools/test_turing_kit.py
"""
import argparse
import json
import pathlib
import re
import signal
import socket
import subprocess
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


    def test_a_share_above_the_reading_speed_and_a_prompts_attention_have_no_percent(self):
        peak = {"int8": 100.0, "read_gbs": 400}
        self.assertIsNone(table.share(table.row("attention, prompt", "q8/q8, 1024 rows", 1.0, 100.0), peak))
        self.assertEqual(table.share(table.row("attention, window", "q8/q8, 8 rows", 1.0, 100.0), peak), 25)

    def test_the_table_says_when_strata_drafted_all_the_same(self):
        part = {"prompt_rate": 60.0, "prompt_tokens": 9, "decode_rate": 5.0, "written": 128, "timings": {"draft_n": 16}}
        self.assertIn("DRAFTED 32 tokens", table.rates({"drafts_asked": False, "prompt": part, "decode": part}))
        self.assertNotIn("DRAFTED", table.rates({"drafts_asked": True, "prompt": part, "decode": part}))


class Options(unittest.TestCase):
    def test_every_suite_that_opens_a_card_is_run_or_named(self):
        there = {path.stem for path in (run.REPO / "crates/model/tests").glob("*.rs")
                 if re.search(r"ARES_TEST_CUDA|gpu::(gpu|enabled)\(|use common::gpu", path.read_text())}
        self.assertEqual(there, (set(run.MODEL_SUITES) | set(run.OTHER_SUITES)) & {path.stem for path in (run.REPO / "crates/model/tests").glob("*.rs")})

    def test_strata_gets_no_option_that_drafts(self):
        given = {"args": ["--pack", "p", "--spec", "4", "--spec-min-p", "0.5", "--mtp", "folder", "--kv", "int8", "--batch-mtp"], "user_args": ["--spec", "3", "--prefill", "auto"]}
        run.without_drafts(given)
        self.assertEqual(given, {"args": ["--pack", "p", "--kv", "int8"], "user_args": ["--prefill", "auto"], "drafting": "off", "mtp": False, "qwen4_mtp_mode": "off"})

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


class Runs(unittest.TestCase):
    """How a run goes on, stops and cleans up, without a card."""

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = pathlib.Path(folder.name)
        silent = unittest.mock.patch("run.say")
        self.said = silent.start()
        self.addCleanup(silent.stop)

    def kit(self, **args):
        kit = run.Kit.__new__(run.Kit)
        kit.args = argparse.Namespace(**{"model": None, "strata": None, "short": False, "ram": None, "again": [], "card": None, "drafters": "none", "port": 1, **args})
        kit.out, kit.target, kit.commit, kit.state, kit.child, kit.server, kit.failed = self.folder / "out", self.folder / "target", "0123456789ab", "state", None, None, 0
        kit.card, kit.env = {"index": "0", "name": "card"}, {}
        return kit

    def test_a_whole_run_does_not_keep_the_short_numbers(self):
        file, ran = self.folder / "m.gguf", []
        for short in (True, False, False):
            self.kit(short=short).served("profile", lambda: ran.append(short) or {"said": "a fault"}, file)
        self.assertEqual(ran, [True, False])
        self.assertIn("done before (a fault)", self.said.call_args[0][0])

    def test_a_stop_in_a_late_stage_still_packs(self):
        kit, ran = self.kit(), []
        kit.facts = lambda: ran.append("facts")
        kit.model = unittest.mock.Mock(side_effect=run.Stop("no more"))
        kit.strata = lambda: ran.append("strata")
        kit.pack = lambda: ran.append("pack")
        with unittest.mock.patch("run.Kit", return_value=kit), unittest.mock.patch("run.show_plan"), unittest.mock.patch("sys.argv", ["run.py", "facts", "model", "strata", "pack"]):
            self.assertEqual(run.main(), 1)
        self.assertEqual(ran, ["facts", "pack"])
        self.assertIn("stopped: no more", (kit.out / "times.txt").read_text())

    def test_a_wrong_model_strata_or_port_is_found_before_the_first_stage(self):
        kit = self.kit()
        with self.assertRaisesRegex(run.Stop, "no such file"):
            run.check(kit, ["model"], argparse.Namespace(model=self.folder / "none.gguf", strata=None, port=1))
        file = self.folder / "m.gguf"
        file.write_bytes(b"GGUF" + bytes(20))
        with self.assertRaisesRegex(run.Stop, "no run config"):
            run.check(kit, ["strata"], argparse.Namespace(model=file, strata=self.folder, port=1))
        with socket.socket() as other:
            other.bind(("127.0.0.1", 0))
            other.listen()
            with self.assertRaisesRegex(run.Stop, "is in use"):
                run.check(kit, ["model"], argparse.Namespace(model=file, strata=None, port=other.getsockname()[1]))

    def test_a_server_outside_the_childs_group_is_waited_for_and_then_killed(self):
        for seconds, code in ((30, 0), (0.2, -signal.SIGKILL)):  # Ends by itself in time, or does not.
            server = subprocess.Popen([sys.executable, "-c", f"import time; time.sleep({1 if code == 0 else 60})", "the.log"], start_new_session=True)
            self.addCleanup(server.kill)
            kit = self.kit()
            kit.server = (str(pathlib.Path(f"/proc/{server.pid}/exe").readlink()), "the.log")
            kit.server_gone(seconds)
            self.assertEqual(server.wait(1), code)

    def test_a_link_of_a_model_keeps_its_name(self):
        (self.folder / "0123abcd").write_bytes(b"GGUF")
        link = self.folder / "Q-00001-of-00002.gguf"
        link.symlink_to("0123abcd")
        self.assertEqual(run.model_file(link).name, link.name)

    def test_no_key_of_strata_reaches_its_files(self):
        config, model = self.folder / "strata-m.json", self.folder / "m.gguf"
        config.write_text(json.dumps({"exe": "strata", "args": ["--native", str(model), "--spec", "4"], "api_key": "sk-secret-1", "port": 1}))
        model.write_bytes(b"GGUF")
        kit = self.kit(model=model, strata=config)
        kit.start = unittest.mock.Mock(side_effect=RuntimeError("no server here"))
        with unittest.mock.patch("run.find_strata", return_value=(config, "python", self.folder)), unittest.mock.patch.object(kit, "programs", return_value={"bin:ares": "ares"}), \
                unittest.mock.patch("run.query", return_value=[]), unittest.mock.patch("time.sleep"):
            kit.strata()
        files = [path for path in kit.out.rglob("*") if path.is_file()]
        self.assertEqual(len(files), 5)
        for path in files:
            self.assertNotIn("sk-secret", path.read_text(), path.name)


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

    def test_keys_and_tokens_go(self):
        config = json.dumps({"api_key": "secret-1", "token": "secret-22", "args": ["--api-key", "secret-3"]}, indent=1)
        text = self.clean()("\n".join([config, json.dumps({"command": config}), "--api-key secret-4 HF_TOKEN=secret-55 Authorization: Bearer secret-6"]))
        self.assertNotIn("secret", text)
        for words in ('"prompt_tokens": 2526, "first_token_s": 39.384', "eos token: 151645, 65.5 tokens/s"):
            self.assertEqual(self.clean()(words), words)

    def test_folders_with_spaces_and_file_addresses_go(self):
        text = self.clean()("open /mnt/Anna Smith/models/x.gguf at 12 GB/s, file:///mnt/anna/y.gguf, '/data/my own things/z.gguf' and /mnt/anna/a.gguf 3 tokens/s")
        self.assertEqual(text, "open .../x.gguf at 12 GB/s, .../y.gguf, '.../z.gguf' and .../a.gguf 3 tokens/s")

    def test_a_link_and_its_file_have_both_folders_cleaned(self):
        with tempfile.TemporaryDirectory() as folder:
            (pathlib.Path(folder) / "blobs").mkdir()
            (pathlib.Path(folder) / "snap").mkdir()
            (pathlib.Path(folder) / "blobs/01").write_text("")
            link = pathlib.Path(folder) / "snap/m.gguf"
            link.symlink_to("../blobs/01")
            self.assertEqual(run.Cleaner({}, link)(f"{link} {link.resolve()}"), "models/m.gguf models/01")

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
