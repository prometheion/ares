#!/usr/bin/env python3
"""Tests of tools/agent-load.py against a small server of their own.

    python3 tools/test_agent_load.py
"""
import contextlib
import http.server
import importlib.util
import io
import json
import os
import pathlib
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import unittest.mock

HERE = os.path.dirname(os.path.abspath(__file__))
SPEC = importlib.util.spec_from_file_location("agent_load", os.path.join(HERE, "agent-load.py"))
agent_load = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(agent_load)


class FakeServer:
    """Streams `max_tokens` words, or does what `behave(number, body)` says for a request:
    "refuse", "cut", "error", "no usage", the number of tokens to stop after, or a pair of that
    number and the finish_reason."""

    def __init__(self, behave=lambda number, body: None, cached=True, key=None):
        self.bodies = []
        self.running = self.most_running = 0
        lock = threading.Lock()
        fake = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *_):
                pass

            def refused(self):
                if key is None or self.headers["Authorization"] == f"Bearer {key}":
                    return False
                self.send_response(401)
                self.end_headers()
                return True

            def do_GET(self):
                if self.refused():
                    return
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b'{"data": [{"id": "fake"}]}')

            def event(self, value):
                self.wfile.write(b"data: " + json.dumps(value).encode() + b"\n\n")

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                if self.refused():
                    return
                with lock:
                    fake.bodies.append(body)
                    number = len(fake.bodies)
                    fake.running += 1
                    fake.most_running = max(fake.most_running, fake.running)
                try:
                    self.answer(body, behave(number, body))
                finally:
                    with lock:
                        fake.running -= 1

            def answer(self, body, way):
                if way == "refuse":
                    self.send_error(503, "no room")
                    return
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b": keep-alive\n\n")
                self.event({"choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}}]})
                tokens, finish = body["max_tokens"], "length"
                if isinstance(way, int):
                    tokens, finish = way, "stop"
                elif isinstance(way, tuple):
                    tokens, finish = way
                for _ in range(tokens):
                    time.sleep(0.001)
                    self.event({"choices": [{"index": 0, "delta": {"content": "word "}}]})
                if way == "cut":
                    return
                if way == "error":
                    self.event({"error": {"message": "out of memory"}})
                    return
                self.event({"choices": [{"index": 0, "delta": {}, "finish_reason": finish}]})
                if way != "no usage":
                    usage = {"prompt_tokens": 1000, "completion_tokens": tokens}
                    if cached:
                        usage["prompt_tokens_details"] = {"cached_tokens": 900}
                    self.event({"choices": [], "usage": usage})
                self.wfile.write(b"data: [DONE]\n\n")

        self.http = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        # A client that goes away in the middle is what one of the tests does.
        self.http.handle_error = lambda *_: None
        self.url = f"http://127.0.0.1:{self.http.server_port}"

    def __enter__(self):
        threading.Thread(target=self.http.serve_forever, daemon=True).start()
        return self

    def __exit__(self, *_):
        self.http.shutdown()
        self.http.server_close()


def run(server, *more):
    """The exit code, what was printed, and what --json wrote."""
    with tempfile.TemporaryDirectory() as directory:
        file = pathlib.Path(directory, "run.json")
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = agent_load.main(["--url", server.url, "--agents", "3", "--turns", "3", "--reply-tokens", "20",
                                    "--stagger", "0.01", "--tool-seconds", "0", "--json", str(file), *more])
        return code, out.getvalue() + err.getvalue(), json.loads(file.read_text()) if file.exists() else None


def by_agent(bodies):
    """The bodies in an order that does not depend on which agent was quicker."""
    return sorted((json.dumps(body, sort_keys=True) for body in bodies), key=lambda text: (len(text), text))


class Run(unittest.TestCase):
    def test_a_whole_run(self):
        with FakeServer() as server:
            code, out, raw = run(server)
        self.assertEqual(code, 0, out)
        self.assertIn("9 of 9", out)
        self.assertNotIn("NOTE", out)
        self.assertGreater(server.most_running, 1)
        summary = raw["summary"]
        self.assertEqual(summary["tokens_written"], sum(body["max_tokens"] for body in server.bodies))
        self.assertEqual((summary["prompt_tokens"], summary["cached_tokens"]), (9000, 8100))
        self.assertAlmostEqual(summary["turns_a_minute"], 9 * 60 / summary["seconds"])
        self.assertEqual(len(raw["requests"]), 9)

    def test_the_requests_are_greedy_and_of_a_fixed_length(self):
        with FakeServer() as server:
            run(server)
        for body in server.bodies:
            self.assertEqual((body["temperature"], body["ignore_eos"], body["stream"]), (0, True, True))
            self.assertEqual(body["chat_template_kwargs"], {"enable_thinking": False})
        self.assertGreater(len({body["max_tokens"] for body in server.bodies}), 1)

    def test_a_turn_adds_the_reply_and_a_tool_output(self):
        with FakeServer() as server:
            run(server, "--agents", "1")
        first, second, _ = (body["messages"] for body in server.bodies)
        self.assertEqual(second[: len(first)], first)
        self.assertEqual([message["role"] for message in second[len(first):]], ["assistant", "user"])
        self.assertEqual(second[-2]["content"], "word " * server.bodies[0]["max_tokens"])

    def test_the_same_tag_sends_the_same_requests(self):
        sent = []
        for tag in ("1", "1", "2"):
            with FakeServer() as server:
                run(server, "--tag", tag)
            sent.append(by_agent(server.bodies))
        self.assertEqual(sent[0], sent[1])
        self.assertNotEqual(sent[0], sent[2])

    def test_a_run_has_a_tag_of_its_own_in_the_first_line(self):
        with FakeServer() as server:
            _, _, one = run(server)
            _, _, two = run(server)
        lines = {body["messages"][0]["content"].splitlines()[0] for body in server.bodies}
        self.assertEqual(lines, {f"Run {raw['setup']['tag']}" for raw in (one, two)})
        self.assertEqual(len(lines), 2)
        self.assertEqual(one["setup"]["work"], two["setup"]["work"])

    def test_the_warm_up_is_not_measured_and_shares_no_prompt(self):
        with FakeServer() as server:
            _, _, raw = run(server, "--warm")
        self.assertEqual(len(server.bodies), 10)
        self.assertEqual(len(raw["requests"]), 9)
        self.assertEqual(server.bodies[0]["messages"][0]["role"], "user")

    def test_members_can_be_added_and_taken_out(self):
        with FakeServer() as server:
            run(server, "--body", '{"logit_bias": {"7": -100}, "ignore_eos": null}')
        self.assertEqual(server.bodies[0]["logit_bias"], {"7": -100})
        self.assertNotIn("ignore_eos", server.bodies[0])

    def test_a_short_reply_is_named(self):
        with FakeServer(lambda number, _: 2 if number == 4 else None) as server:
            code, out, raw = run(server)
        self.assertEqual(code, 0)
        self.assertIn("1 replies have another length", out)
        self.assertIn("2 of ", out)
        self.assertEqual(len(raw["summary"]["other_length"]), 1)

    def test_a_server_that_does_not_tell_its_cache(self):
        with FakeServer(cached=False) as server:
            code, out, raw = run(server)
        self.assertEqual(code, 0)
        self.assertIsNone(raw["summary"]["cached_tokens"])
        self.assertIn("the server does not tell", out)


class Key(unittest.TestCase):
    def test_a_server_that_asks_for_a_key(self):
        with FakeServer(key="secret-1") as server:
            code, out, raw = run(server, "--api-key", "secret-1")
            self.assertEqual(code, 0, out)
            self.assertNotIn("secret-1", out + json.dumps(raw))
            with unittest.mock.patch.dict("os.environ", {"AGENT_LOAD_API_KEY": "secret-1"}):
                self.assertEqual(run(server)[0], 0)
            with unittest.mock.patch.dict("os.environ"):
                os.environ.pop("AGENT_LOAD_API_KEY", None)
                code, out, _ = run(server)
            self.assertEqual(code, 1)
            self.assertIn("401", out)


class Failures(unittest.TestCase):
    def check(self, way, message):
        with FakeServer(lambda number, _: way if number == 2 else None) as server:
            code, out, raw = run(server)
        self.assertEqual(code, 1, out)
        self.assertIn("FAILED: 1 requests failed", out)
        self.assertIn(message, out)
        summary = raw["summary"]
        self.assertEqual(len(summary["failed"]), 1)
        # Its agent stops, the others go on.
        self.assertEqual(summary["turns_finished"] + 1 + summary["not_finished"], 9)
        self.assertGreaterEqual(summary["turns_finished"], 6)

    def test_a_refused_request(self):
        self.check("refuse", "HTTP 503")

    def test_a_stream_that_is_cut(self):
        self.check("cut", "ended before the reply did")

    def test_an_error_in_the_stream(self):
        self.check("error", "out of memory")

    def test_a_reply_without_usage(self):
        self.check("no usage", "without its usage")

    def test_a_reply_that_ends_with_an_error(self):
        self.check((3, "error"), 'finish_reason "error"')

    def test_a_reply_that_never_says_why_it_ended(self):
        self.check((3, None), "finish_reason null")

    def test_a_reply_cut_short_as_length(self):
        self.check((3, "length"), 'ended as "length" after 3 of ')

    def test_every_request_fails(self):
        with FakeServer(lambda *_: "refuse") as server:
            code, out, raw = run(server)
        self.assertEqual(code, 1)
        self.assertIn("0 of 9", out)
        self.assertEqual(raw["summary"]["not_finished"], 6)

    def test_a_run_that_is_stopped_reports_what_it_has(self):
        # The first agent's first reply is whole; the second reply never ends.
        with FakeServer(lambda number, _: 10**6 if number == 2 else None) as server:
            process = subprocess.Popen([sys.executable, os.path.join(HERE, "agent-load.py"), "--url", server.url,
                                        "--agents", "1", "--turns", "3", "--reply-tokens", "5", "--tool-seconds", "0"],
                                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            while len(server.bodies) < 2 and process.poll() is None:
                time.sleep(0.01)
            process.terminate()
            out, _ = process.communicate(timeout=30)
        self.assertEqual(process.returncode, 1, out)
        self.assertIn("STOPPED before the end", out)
        self.assertIn("1 of 3", out)
        self.assertIn("2 were not finished", out)

    def test_no_server(self):
        with FakeServer() as server:
            pass
        code, out, _ = run(server)
        self.assertEqual(code, 1)
        self.assertIn("no server at", out)


class Numbers(unittest.TestCase):
    def record(self, agent, sent, text, written, **more):
        return {"agent": agent, "turn": 1, "sent": sent, "text": text, "ended": text[-1][0], "written": written,
                "asked": written, "prompt": 10, "cached": 0, "finish": "length", "thinking": "", **more}

    def test_the_speed_beside_a_prompt_and_without(self):
        # The first replies from 1 to 5: 10 tokens a second, and 5 while the second is read (2 to 4).
        first = self.record(1, 0.0, [(1.0, 5), (2.0, 50), (4.0, 50), (5.0, 50)], 31)
        second = self.record(2, 2.0, [(4.0, 5), (5.0, 50)], 11)
        beside, alone = agent_load.reply_speeds([first, second])
        self.assertAlmostEqual(beside[0], 2.0)
        self.assertAlmostEqual(beside[1], 10.0)
        self.assertAlmostEqual(alone[0], 3.0)
        self.assertAlmostEqual(alone[1], 30.0)

    def test_the_sums_of_a_run(self):
        first = self.record(1, 0.0, [(1.0, 5), (2.0, 50), (4.0, 50), (5.0, 50)], 31)
        second = self.record(2, 2.0, [(4.0, 5), (6.0, 50)], 11)
        summary = agent_load.summarize([first, second], 2)
        self.assertAlmostEqual(summary["seconds"], 6.0)
        self.assertAlmostEqual(summary["turns_a_minute"], 20.0)
        self.assertAlmostEqual(summary["tokens_a_second"], 7.0)
        self.assertAlmostEqual(summary["first_token_median"], 1.5)
        self.assertAlmostEqual(summary["first_token_worst"], 2.0)
        self.assertAlmostEqual(summary["longest_gap"]["seconds"], 2.0)
        self.assertAlmostEqual(summary["seconds_of_both"], 2.0)

    def test_spans(self):
        self.assertEqual(agent_load.union([(3, 5), (0, 1), (4, 6), (1, 2)]), [[0, 2], [3, 6]])
        self.assertEqual(agent_load.overlap(1, 4, [[0, 2], [3, 6]]), 2)


class Work(unittest.TestCase):
    def test_every_agent_has_a_task_and_texts_of_its_own(self):
        agents = agent_load.plan(agent_load.arguments(["--agents", "8"]))
        first = [agent["said"][0] for agent in agents]
        self.assertEqual(len(set(first)), 8)
        self.assertIn("searches, listings and configuration files", first[1])
        outputs = [output for agent in agents[:4] for output in agent["said"]]
        self.assertEqual(len(set(outputs)), len(outputs))
        for output in outputs:
            self.assertLess(3500, len(output))
            self.assertLess(len(output), 9000)

    def test_the_lengths_keep_the_mean_and_stay_below_the_guards(self):
        self.assertEqual(sum(agent_load.LENGTHS) / len(agent_load.LENGTHS), 1.0)
        for agent in agent_load.plan(agent_load.arguments([])):
            self.assertLess(max(agent["lengths"]), 256)


@unittest.skipUnless(sys.platform == "linux", "reads /proc")
class MemoryOfAProcess(unittest.TestCase):
    def test_a_child_is_counted_with_its_shared_memory(self):
        # The child of the child holds 64 MiB of shared memory, as page-locked buffers show.
        inner = ("import mmap, sys; m = mmap.mmap(-1, 64 << 20); m.write(b'x' * (64 << 20)); "
                 "print('ready', flush=True); sys.stdin.read()")
        outer = f"import subprocess, sys; subprocess.run([sys.executable, '-c', {inner!r}])"
        with subprocess.Popen([sys.executable, "-c", outer], stdin=subprocess.PIPE, stdout=subprocess.PIPE) as child:
            child.stdout.readline()
            memory = agent_load.Memory(child.pid)
            memory.look_ram()
            child.stdin.close()
        self.assertGreaterEqual(memory.ram["peak"]["shared"], 64 << 20)
        self.assertGreaterEqual(memory.ram["peak"]["held"], memory.ram["peak"]["shared"])

    def look(self, code):
        """The RAM of a Python process that runs `code`, which prints "ready" and then waits."""
        with subprocess.Popen([sys.executable, "-c", code], stdin=subprocess.PIPE, stdout=subprocess.PIPE) as child:
            said = child.stdout.readline()
            memory = agent_load.Memory(child.pid)
            memory.look_ram()
            child.stdin.close()
        if said == b"cannot lock\n":
            self.skipTest("this user may not lock 4 MiB of memory")
        self.assertEqual(said, b"ready\n")
        return memory.ram

    def test_shared_memory_of_two_processes_counts_once(self):
        ram = self.look("import mmap, os, sys\nm = mmap.mmap(-1, 64 << 20); m.write(b'x' * (64 << 20))\n"
                        "r, w = os.pipe()\n"
                        "if os.fork() == 0:\n    m[:]; os.write(w, b'1'); sys.stdin.read(); os._exit(0)\n"
                        "os.read(r, 1); print('ready', flush=True); sys.stdin.read(); os.wait()")
        self.assertGreaterEqual(ram["peak"]["shared"], 63 << 20)
        self.assertLess(ram["peak"]["shared"], 80 << 20)

    def test_a_locked_file_is_held_and_another_is_not(self):
        # 4 MiB, half of what a user may lock by default. A directory in RAM would make it shared memory.
        with tempfile.NamedTemporaryFile(dir=HERE) as file:
            file.write(b"x" * (4 << 20))
            file.flush()
            code = ("import ctypes, mmap, sys\n"
                    f"file = open({file.name!r}, 'r+b'); m = mmap.mmap(file.fileno(), 0); m[:]\n"
                    "at = ctypes.c_void_p(ctypes.addressof(ctypes.c_char.from_buffer(m)))\n"
                    "failed = LOCK and ctypes.CDLL(None).mlock(at, ctypes.c_size_t(len(m)))\n"
                    "print('cannot lock' if failed else 'ready', flush=True); sys.stdin.read()")
            locked = self.look(code.replace("LOCK", "True"))
            mapped = self.look(code.replace("LOCK", "False"))
        self.assertEqual(locked["peak"]["locked"], 4 << 20)
        self.assertEqual(mapped["peak"]["locked"], 0)
        for ram in (locked, mapped):
            peak = ram["peak"]
            self.assertEqual(peak["held"], sum(peak[k] for k in ("anonymous", "shared", "locked", "huge", "swap")))
            self.assertEqual(ram["with_files_peak"], peak["held"] + peak["files"])
        # The file is in the second sum either way, and only once.
        self.assertLess(abs(locked["with_files_peak"] - mapped["with_files_peak"]), 2 << 20)

    def test_what_is_locked_and_no_file(self):
        def mapping(device, inode, path, **sizes):
            return (f"7f0000000000-7f0000400000 rw-s 00000000 {device} {inode}    {path}\n"
                    + "".join(f"{name}:    {size} kB\n" for name, size in sizes.items()) + "VmFlags: rd wr lo\n")
        smaps = (mapping("00:24", 7, "/models/a b.gguf", Pss=4096, Anonymous=1024, Locked=4096)
                 + mapping("00:1b", 8, "/dev/shm/segment", Pss=512, Anonymous=0, Locked=512)
                 + mapping("00:01", 9, "/dev/zero (deleted)", Pss=256, Anonymous=0, Locked=256)
                 + mapping("00:00", 0, "", Pss=2048, Anonymous=2048, Locked=2048))
        mounts = ("43 39 0:27 / /dev/shm rw,nosuid shared:3 - tmpfs tmpfs rw\n"
                  "30 1 0:36 / / rw,relatime shared:1 - btrfs /dev/nvme0n1p2 rw\n")
        found = agent_load.mappings(smaps, agent_load.tmpfs_devices(mounts))
        self.assertEqual(agent_load.locked_files(found), 3072 << 10)
        self.assertEqual(agent_load.shared_memory(found, {}), 768 << 10)
        self.assertEqual(agent_load.shared_memory(found, {"9": 1}), 512 << 10)

    def test_the_fall_of_the_available_ram_says_since_when(self):
        with FakeServer() as server:
            pid = ("--pid", str(os.getpid()))
            _, out, raw = run(server, *pid)
            self.assertIn("without what the server took before it", out)
            self.assertFalse(raw["memory"]["available_fell_with_load"])
            _, out, raw = run(server, *pid, "--available-before", str(1 << 40))
        self.assertIn("GiB since before the server started", out)
        self.assertGreater(raw["memory"]["available_fell"], 1 << 49)

    def test_page_locked_buffers_count_whole(self):
        # 2 MiB and 1 MiB of buffers, a private mapping and the device itself, which do not count.
        zero = ("10004600000-10004800000 rw-s 00000000 00:01 236113    /dev/zero (deleted)\n"
                "10004800000-10004900000 rw-s 00000000 00:01 236114    /dev/zero (deleted)\n"
                "7f0000000000-7f0000100000 rw-p 00000000 00:01 236115    /dev/zero (deleted)\n"
                "7f0000200000-7f0000300000 rw-p 00000000 00:00 0\n")
        device = "7f0000400000-7f0000500000 rw-s 00000000 00:05 1042    /dev/nvidiactl\n"
        self.assertEqual(agent_load.driver_buffers(zero + device), {"236113": 2 << 20, "236114": 1 << 20})
        self.assertEqual(agent_load.driver_buffers(zero), {})

    def test_no_such_process(self):
        memory = agent_load.Memory(2**22 + 1)
        memory.look_ram()
        self.assertEqual(memory.ram["peak"]["held"], 0)


if __name__ == "__main__":
    unittest.main()
