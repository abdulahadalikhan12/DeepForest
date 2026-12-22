"""Fork-only helper: run the Python code in one docs page the way a reader would.

Blocks run in order in one shared namespace, from an empty working directory,
so a reader's copy-paste session is reproduced. Each block gets a time limit.
Line numbers in tracebacks match the page, because each block is compiled
padded to its original position.

Usage: python docs_check/run_snippets.py PAGE [--list]
Writes a Markdown summary to $GITHUB_STEP_SUMMARY when it is set.
Always exits 0 so every page gets a result.
"""

import contextlib
import io
import json
import os
import re
import signal
import sys
import tempfile
import time
import traceback
from pathlib import Path

BLOCK_TIMEOUT = int(os.environ.get("BLOCK_TIMEOUT", "900"))
FENCE = re.compile(r"^(\s*)```\s*(\S*)\s*$")


def md_blocks(text):
    """Yield (first_code_line_number, source) for each ```python block."""
    lines = text.splitlines()
    i = 0
    while i < len(lines):
        m = FENCE.match(lines[i])
        if m and m.group(2) in ("python", "py", "{code-block}"):
            indent = len(m.group(1))
            start = i + 2
            body = []
            i += 1
            while i < len(lines) and not FENCE.match(lines[i]):
                body.append(lines[i][indent:] if lines[i][:indent].strip() == "" else lines[i])
                i += 1
            yield start, strip_prompts("\n".join(body))
        i += 1


def strip_prompts(src):
    """Turn a >>> console transcript into runnable code, dropping output lines."""
    if not src.lstrip().startswith(">>>"):
        return src
    out = []
    for line in src.splitlines():
        if line.startswith(">>> ") or line == ">>>":
            out.append(line[4:])
        elif line.startswith("... "):
            out.append(line[4:])
    return "\n".join(out)


def nb_blocks(text):
    nb = json.loads(text)
    for n, cell in enumerate(nb["cells"], 1):
        if cell["cell_type"] != "code":
            continue
        src = "".join(cell["source"])
        # Shell and magic lines can't run under exec; comment them out.
        src = "\n".join(
            "# [skipped] " + ln if ln.lstrip().startswith(("!", "%")) else ln
            for ln in src.splitlines()
        )
        yield n, src


class BlockTimeout(Exception):
    pass


def _alarm(signum, frame):
    raise BlockTimeout(f"block ran longer than {BLOCK_TIMEOUT}s")


class Tee(io.TextIOBase):
    def __init__(self, *streams):
        self.streams = streams

    def write(self, s):
        for st in self.streams:
            st.write(s)
        return len(s)

    def flush(self):
        for st in self.streams:
            st.flush()


def main():
    page = Path(sys.argv[1]).resolve()
    text = page.read_text(encoding="utf-8")
    blocks = list(nb_blocks(text) if page.suffix == ".ipynb" else md_blocks(text))
    rel = page.relative_to(Path.cwd()) if page.is_relative_to(Path.cwd()) else page
    if "--list" in sys.argv:
        for line, src in blocks:
            print(f"--- {rel}:{line}\n{src}")
        return

    workdir = tempfile.mkdtemp(prefix="docs_snippet_")
    os.chdir(workdir)
    signal.signal(signal.SIGALRM, _alarm)
    ns = {"__name__": "__main__"}
    results = []
    for line, src in blocks:
        label = "cell" if page.suffix == ".ipynb" else "L"
        print(f"\n===== {rel} {label}{line} =====\n{src}\n----- output -----", flush=True)
        buf = io.StringIO()
        t0 = time.time()
        status, err = "ok", ""
        padded = src if page.suffix == ".ipynb" else "\n" * (line - 1) + src
        try:
            code = compile(padded, str(rel), "exec")
            signal.alarm(BLOCK_TIMEOUT)
            with contextlib.redirect_stdout(Tee(sys.__stdout__, buf)), \
                 contextlib.redirect_stderr(Tee(sys.__stderr__, buf)):
                exec(code, ns)
        except BlockTimeout as e:
            status, err = "timeout", str(e)
        except BaseException as e:  # noqa: BLE001 - we want every failure recorded
            status = "error"
            tb = traceback.format_exception(e)
            err = f"{type(e).__name__}: {e}".splitlines()[0][:300]
            print("".join(tb), flush=True)
        finally:
            signal.alarm(0)
        dt = time.time() - t0
        results.append((line, status, err, dt, buf.getvalue()))
        print(f"----- {status} in {dt:.1f}s {err}", flush=True)

    icon = {"ok": "PASS", "error": "FAIL", "timeout": "TIMEOUT"}
    md = [f"### {rel}", "", "| block | result | time | error |", "|---|---|---|---|"]
    for line, status, err, dt, _ in results:
        md.append(f"| {line} | {icon[status]} | {dt:.0f}s | {err.replace('|', '/')} |")
    summary = "\n".join(md) + "\n"
    print("\n" + summary)
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as fh:
            fh.write(summary)


if __name__ == "__main__":
    main()
