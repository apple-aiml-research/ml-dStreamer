#
# For licensing see accompanying LICENSE file.
# Copyright (C) 2026 Apple Inc. All Rights Reserved.
#

"""Find the project venv and re-exec into it. Imported before torch, by design.

WHY THIS IS A MODULE AND NOT A COMMENT IN A README
Every SHELL entry point here locates the vLLM venv (scripts/_layout.sh) and sources the
optional .vllm_env.sh before calling python. A script invoked as `python scripts/foo.py`
gets whatever interpreter is first on PATH instead, and the failure never says "wrong
interpreter". It says one of:

    ModuleNotFoundError: No module named 'vllm'
    ValueError: ... model type `gpt_oss` but Transformers does not recognize this
                architecture ... update Transformers

The second is worse than the first, because the message proposes a fix (upgrade
transformers) that is wrong: the right transformers is already installed, in the other
venv (the base env pins transformers 4.51 for the eager code; the vLLM venv has 5.x).

WORSE STILL, A SCRIPT CAN SILENTLY SUCCEED UNDER THE WRONG INTERPRETER.
render_gptoss_prompts.py --self-test only needs a tokenizer, so it can pass under the base
env and report "this renderer reproduces training's prefix exactly" -- a claim about a
tokenizer the serving engine will never use.
"""

from __future__ import annotations

import os
import pathlib
import sys

_GUARD = "_DS_REEXEC"


def find_venv(start: pathlib.Path | None = None) -> pathlib.Path | None:
    """The vLLM venv, searched in the same order as scripts/_layout.sh.

    An explicit VENV in the environment wins; otherwise vllm-port/.venv-vllm (where
    setup_vllm_env.sh creates it), then <repo>/.venv-vllm, then ../.venv-vllm beside the
    repo. A shell entry point and a python one that disagree about which venv is "the" venv
    is the same class of bug as no venv at all, and harder to see, because each works in
    isolation.
    """
    env_venv = os.environ.get("VENV")
    if env_venv and (pathlib.Path(env_venv) / "bin" / "python").is_file():
        return pathlib.Path(env_venv)
    here = pathlib.Path(start or pathlib.Path(__file__).resolve().parent.parent)
    for cand in (here / ".venv-vllm", here.parent / ".venv-vllm",
                 here.parent.parent / ".venv-vllm"):
        if (cand / "bin" / "python").is_file():
            return cand
    return None


def _env_from_vllm_env_sh(repo: pathlib.Path, env: dict) -> dict:
    """Apply .vllm_env.sh's `export VAR=value` lines to `env`.

    Parsed rather than sourced: we are already in python and only need the variables. It
    matters BEFORE the exec, not after -- variables like LD_LIBRARY_PATH (e.g. a CUDA
    forward-compat directory) are read by the loader at process start.
    """
    env_file = repo / ".vllm_env.sh"
    if not env_file.is_file():
        return env
    for line in env_file.read_text().splitlines():
        line = line.strip()
        if not line.startswith("export ") or "=" not in line:
            continue
        key, _, val = line[len("export "):].partition("=")
        val = val.strip().strip('"').strip("'")
        # Only $VAR / ${VAR} expansion, which is all these lines use (they prepend to
        # LD_LIBRARY_PATH). A full shell expansion would be more machinery than the file
        # needs and more ways to be wrong.
        for name, cur in list(env.items()):
            val = val.replace(f"${{{name}}}", cur).replace(f"${name}", cur)
        env[key.strip()] = val
    return env


def reexec_in_venv(require: str = "vllm") -> None:
    """Re-run this script under the project venv if `require` is not importable.

    Call it BEFORE importing torch: the system interpreter may lack torch too, and then
    the script dies on that import instead of re-executing -- the same confusing failure
    one line earlier.

    Args:
        require: module whose absence means we are on the wrong interpreter. "vllm" for
            anything touching the engine; "transformers" is NOT enough, because the system
            venv has a transformers -- just one too old to know gpt_oss.
    """
    if os.environ.get(_GUARD) == "1":
        return                                   # already re-executed; do not loop
    try:
        __import__(require)
        return
    except ImportError:
        pass

    repo = pathlib.Path(__file__).resolve().parent.parent
    venv = find_venv(repo)
    if venv is None:
        raise SystemExit(
            f"FATAL: {require!r} is not importable and no project venv was found.\n"
            f"  Looked for .venv-vllm under {repo}, {repo.parent} and {repo.parent.parent} "
            f"(or set VENV).\n"
            f"  Create it with:  bash vllm-port/scripts/setup_vllm_env.sh --gpu"
        )

    env = dict(os.environ, **{_GUARD: "1"})
    env["PYTHONPATH"] = os.pathsep.join(
        p for p in (str(repo), env.get("PYTHONPATH", "")) if p
    )
    env = _env_from_vllm_env_sh(repo, env)
    py = str(venv / "bin" / "python")
    print(
        f"  {require!r} not importable under {sys.executable}\n"
        f"  re-executing under {py}",
        file=sys.stderr,
    )
    script = str(pathlib.Path(sys.argv[0]).resolve())
    os.execve(py, [py, script, *sys.argv[1:]], env)
