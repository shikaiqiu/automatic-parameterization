"""Line coverage of the autop package with nothing installed (sys.settrace), to find code no input reaches.

    python scripts/coverage.py run OUT.json SCRIPT ARGS...     # or: run OUT.json -m MODULE ARGS...
    python scripts/coverage.py report DIR [module.py ...]       # every DIR/*.json run, joined

`run` traces only frames of files under autop/ and writes the executed lines at exit, on SIGTERM too (a timeout
still leaves its lines). `report` lists, per module and function, the executable lines no run reached, counting
the raises among them (a refusal is meant to be rare). Over the validation runs (1,172 jobs: the
suite's solves and checks, the 19 paper programs, the rule tests and a sample of every fuzzer) the calculus ran
93% of its lines, and the code none of them reached and no input can reach was deleted (the MILP over a
requirement's alternatives, a Stein rule that needed slot Gaussians with the parity mode off): what is left
unreached is refusals and rules for instruction patterns no test program contains."""
import ast
import atexit
import collections
import glob
import json
import os
import runpy
import signal
import sys
import threading

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))     # the repository
ROOT = os.path.join(BASE, "autop") + os.sep                                  # the package traced


def run(out, rest):
    seen = set()
    done = []

    def local(frame, event, arg):
        if event == "line":
            seen.add((frame.f_code.co_filename, frame.f_lineno))
        return local

    def glob_(frame, event, arg):
        if frame.f_code.co_filename.startswith(ROOT):
            seen.add((frame.f_code.co_filename, frame.f_code.co_firstlineno))
            return local
        return None

    def dump():
        if done:
            return
        done.append(1)
        sys.settrace(None)
        lines = collections.defaultdict(set)
        for f, ln in seen:
            lines[os.path.relpath(f, BASE)].add(ln)
        with open(out, "w") as fh:
            json.dump({k: sorted(v) for k, v in lines.items()}, fh)

    def term(signum, frame):
        dump()
        os._exit(124)

    atexit.register(dump)
    signal.signal(signal.SIGTERM, term)
    sys.settrace(glob_)
    threading.settrace(glob_)
    if rest[0] == "-m":
        sys.argv = [rest[1]] + rest[2:]
        runpy.run_module(rest[1], run_name="__main__", alter_sys=True)
    else:
        sys.argv = rest
        runpy.run_path(rest[0], run_name="__main__")


def _executable(path):
    code = compile(open(path).read(), path, "exec")
    out, todo = set(), [code]
    while todo:
        c = todo.pop()
        out.update(ln for _, _, ln in c.co_lines() if ln is not None)
        todo.extend(k for k in c.co_consts if hasattr(k, "co_lines"))
    return out


def _enclosing(path):
    spans = [(n.lineno, n.end_lineno, n.name) for n in ast.walk(ast.parse(open(path).read()))
             if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))]

    def name(ln):
        best = None
        for a, b, nm in spans:
            if a <= ln <= b and (best is None or a > best[0]):
                best = (a, nm)
        return best[1] if best else "<module>"
    return name


def report(cov_dir, modules=()):
    hit = collections.defaultdict(set)
    runs = 0
    for f in glob.glob(os.path.join(cov_dir, "*.json")):
        try:
            d = json.load(open(f))
        except (OSError, ValueError):
            continue
        runs += 1
        for k, v in d.items():
            hit[k].update(v)
    print(f"{runs} runs")
    modules = modules or sorted(os.path.relpath(p, ROOT) for p in glob.glob(os.path.join(ROOT, "**", "*.py"),
                                                                            recursive=True))
    for m in modules:
        path = os.path.join(ROOT, m)
        ex = _executable(path)
        got = hit.get(os.path.join("autop", m), set())
        miss = sorted(ex - got)
        src = open(path).read().splitlines()
        name = _enclosing(path)
        print(f"\n== {m}: {len(ex & got)} of {len(ex)} executable lines run, {len(miss)} never")
        by = collections.OrderedDict()
        for ln in miss:
            by.setdefault(name(ln), []).append(ln)
        for fn, lns in by.items():
            raises = sum(1 for ln in lns if "raise " in src[ln - 1])
            print(f"  {fn}: {len(lns)} ({raises} raise) "
                  f" " + ",".join(map(str, lns[:30])) + (" ..." if len(lns) > 30 else ""))


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "run":
        run(sys.argv[2], sys.argv[3:])
    elif len(sys.argv) > 2 and sys.argv[1] == "report":
        report(sys.argv[2], sys.argv[3:])
    else:
        print(__doc__)
