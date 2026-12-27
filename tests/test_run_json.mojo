"""`run --json` on a model file prints the documented keys, in order.

test_cli.mojo pins what `run_json` returns. This file goes through `execute`,
so it also pins what `run` hands to `run_json`. Each test file is its own
program, so `_OutputCapture` and the key scanner are copies.
"""

from std.ffi import c_int, external_call
from std.testing import assert_equal, assert_true, TestSuite

from main import execute
from mojo_dllm.sys.mem import Bytes


struct _OutputCapture(Movable):
    var read_fd: Int
    var write_fd: Int
    var saved_stdout: Int

    def __init__(out self) raises:
        var fds = Bytes(8)
        if external_call["pipe", c_int](fds.addr) != 0:
            raise Error("pipe failed")
        self.read_fd = Int(fds.i32().unsafe_load(0))
        self.write_fd = Int(fds.i32().unsafe_load(1))
        self.saved_stdout = Int(external_call["dup", c_int](c_int(1)))
        if self.saved_stdout < 0:
            raise Error("dup stdout failed")
        if external_call["dup2", c_int](c_int(self.write_fd), c_int(1)) < 0:
            raise Error("redirect stdout failed")

    def finish(mut self) raises -> String:
        _ = external_call["fflush", c_int](Int(0))
        _ = external_call["dup2", c_int](c_int(self.saved_stdout), c_int(1))
        _ = external_call["close", c_int](c_int(self.saved_stdout))
        _ = external_call["close", c_int](c_int(self.write_fd))
        var data = Bytes(16384)
        # `Int` arguments, as `open` below declares `read`: one program cannot
        # declare it twice.
        var n = Int(
            external_call["read", Int](self.read_fd, data.u8(), data.size)
        )
        _ = external_call["close", c_int](c_int(self.read_fd))
        if n < 0:
            raise Error("read captured stdout failed")
        return String(
            StringSpan(unsafe_from_utf8=Span(unsafe_ptr=data.u8(), length=n))
        )


def _documented_keys() -> List[String]:
    """The keys of an LLaDA run, in the order of the table in docs/cli.md."""
    return [
        "runtime",
        "version",
        "arch",
        "device",
        "threads",
        "prompt_tokens",
        "gen_length",
        "steps",
        "remasking",
        "block_length",
        "full_logits",
        "stopped_early",
        "forward_passes",
        "steps_taken",
        "stop_reason",
        "load_s",
        "tokenizer_s",
        "generate_s",
        "ms_per_step",
        "forward_ms",
        "gemm_ms_per_forward",
        "attention_ms_per_forward",
        "lm_head_ms_per_forward",
        "peak_rss_bytes",
        "step_ms",
        "tokens",
        "text",
    ]


def _top_level_keys(line: String) -> List[String]:
    """The keys of the top-level object of `line`, in order of appearance."""
    var keys = List[String]()
    var depth = 0
    var in_string = False
    var escaped = False
    var current = String("")
    var last_string = String("")
    var after_string = False
    for ch in line.codepoints():
        var c = String(ch)
        if in_string:
            if escaped:
                escaped = False
                current += c
            elif c == "\\":
                escaped = True
                current += c
            elif c == '"':
                in_string = False
                last_string = current
                after_string = True
            else:
                current += c
            continue
        if c == '"':
            in_string = True
            current = String("")
            continue
        if c == ":" and after_string and depth == 1:
            keys.append(last_string)
        after_string = False
        if c == "{" or c == "[":
            depth += 1
        elif c == "}" or c == "]":
            depth -= 1
    return keys^


def test_run_json_keys_are_the_documented_ones_in_order() raises:
    var output = _OutputCapture()
    var code = execute(
        [
            "mojo-dllm",
            "run",
            "--model",
            "tests/fixtures/tiny-llada-chat.gguf",
            "--prompt",
            "hi",
            "--max-tokens",
            "4",
            "--steps",
            "4",
            "--threads",
            "1",
            "--json",
        ]
    )
    var printed = output.finish()
    assert_equal(code, 0)
    var line = String("")
    for part in printed.split("\n"):
        if part.startswith("{"):
            line = String(part)
    assert_true(line != "", "run --json printed no object: " + printed)
    var got = _top_level_keys(line)
    var want = _documented_keys()
    assert_equal(len(got), len(want), line)
    for i in range(len(want)):
        assert_true(
            got[i] == want[i],
            "key " + String(i) + " is " + got[i] + ", expected " + want[i],
        )


def test_every_json_key_is_documented() raises:
    var doc: String
    with open("docs/cli.md", "r") as f:
        doc = f.read()
    for key in _documented_keys():
        assert_true(
            doc.find("| `" + key + "` |") >= 0,
            "docs/cli.md has no table row for " + key,
        )


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()
