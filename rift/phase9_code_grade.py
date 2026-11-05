"""Grade generated HumanEval code inside a resource-bounded WSL/Linux sandbox."""

import ast
import json
import os
import re
import subprocess


_RUNNER = """
import json, os, resource, sys
code, checks, function = json.load(sys.stdin)
resource.setrlimit(resource.RLIMIT_AS, (256 * 1024 * 1024,) * 2)
resource.setrlimit(resource.RLIMIT_CPU, (2, 2))
resource.setrlimit(resource.RLIMIT_NPROC, (1, 1))
resource.setrlimit(resource.RLIMIT_FSIZE, (65536, 65536))
with open('/dev/null', 'wb') as sink:
    os.dup2(sink.fileno(), 1)
    os.dup2(sink.fileno(), 2)
scope = {'__name__': '__humaneval__'}
exec(compile(code, '<candidate>', 'exec'), scope)
exec(compile(checks, '<checks>', 'exec'), scope)
scope['check'](scope[function])
os._exit(113)
"""


def command(script):
    prefix = ["wsl.exe", "-d", "Ubuntu", "--exec"] if os.name == "nt" else []
    return [*prefix, "timeout", "--kill-after=1s", "4s", "bwrap", "--unshare-all", "--die-with-parent",
            "--new-session", "--clearenv", "--cap-drop", "ALL", "--ro-bind", "/usr", "/usr",
            "--symlink", "usr/lib", "/lib", "--symlink", "usr/lib64", "/lib64", "--dev", "/dev",
            "--dir", "/tmp", "--chdir", "/tmp", "--", "/usr/bin/python3", "-I", "-c", script]


def verify_sandbox():
    probe = "import os; assert not os.path.exists('/mnt/c'); assert not os.path.exists('/home'); assert not os.path.exists('/init')"
    subprocess.run(command(probe), stdin=subprocess.DEVNULL, capture_output=True, check=True, timeout=15)


def grade(output, tests, entry_point):
    fenced = re.search(r"```(?:python|py)?\s*\n(.*?)```", output, re.DOTALL | re.IGNORECASE)
    code = (fenced[1] if fenced else output).strip()
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError, RecursionError):
        return {"exact_match": False, "completed": False, "execution": "syntax_error"}
    completed = any(isinstance(node, ast.FunctionDef) and node.name == entry_point for node in tree.body)
    if not completed:
        return {"exact_match": False, "completed": False, "execution": "missing_entry_point"}
    payload = json.dumps([code, tests, entry_point]).encode()
    try:
        result = subprocess.run(command(_RUNNER), input=payload, capture_output=True, timeout=15)
    except subprocess.TimeoutExpired:
        return {"exact_match": False, "completed": True, "execution": "timeout"}
    if result.stderr.startswith((b"bwrap:", b"timeout:")):
        raise RuntimeError(result.stderr.decode(errors="replace"))
    passed = result.returncode == 113
    return {"exact_match": passed, "completed": True,
            "execution": "pass" if passed else "timeout" if result.returncode in (124, 137) else "failed"}
