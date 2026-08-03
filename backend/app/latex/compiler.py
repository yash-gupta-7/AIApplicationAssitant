"""Wraps ``pdflatex`` to compile a LaTeX source string into a PDF.

Compilation shells out to the real ``pdflatex`` binary (via subprocess),
run twice so cross-references (table of contents, labels, etc.) resolve —
this mirrors how ``latexmk``/manual workflows compile multi-pass documents.
Requires a working TeX distribution on ``PATH``; see the Docker image built
in Task 1 (``texlive-latex-base``, ``texlive-latex-extra``,
``texlive-fonts-recommended``) for the environment this targets.
"""

from __future__ import annotations

import os
import subprocess
from dataclasses import dataclass
from pathlib import Path

_TIMEOUT_SECONDS = 30
_TEX_FILENAME = "resume.tex"
_PDF_FILENAME = "resume.pdf"

# TeX Live's default is ``openin_any=a`` -- a document may ``\input`` /
# ``\openin`` *any* readable path on the host. The ``.tex`` compiled here is
# fully user-controlled (it is an uploaded resume), so under the default a
# malicious upload containing ``\input{/etc/passwd}`` or ``\input{/app/.env}``
# would typeset that file's contents into a PDF the uploader then downloads --
# and this process's environment holds JWT_SECRET / LLM_API_KEY /
# DATABASE_URL. ``p`` ("paranoid") restricts reads/writes to the current
# directory tree and forbids dotfiles and absolute/parent paths, which is all
# a self-contained resume needs. Passed via the environment rather than
# texmf.cnf so the restriction travels with this call site regardless of the
# host's TeX configuration.
_HARDENED_TEX_ENV = {"openin_any": "p", "openout_any": "p"}


@dataclass
class CompileResult:
    success: bool
    pdf_bytes: bytes | None
    log: str


def compile_tex(tex: str, workdir: Path) -> CompileResult:
    """Compile `tex` source into a PDF inside `workdir`.

    Runs ``pdflatex -interaction=nonstopmode -halt-on-error
    -no-shell-escape`` twice against a `.tex` file written into `workdir`,
    so any references depending on a second pass (e.g. `\\ref`) resolve. The
    subprocess runs with ``cwd=workdir`` and ``openin_any=p openout_any=p``
    in its environment, so a hostile upload cannot read files outside the
    per-run work directory (see ``_HARDENED_TEX_ENV``). Returns the produced PDF bytes on
    success, or a failure with the combined stdout/stderr log on failure
    (including when `pdflatex` itself is missing from PATH).
    """
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    texfile = workdir / _TEX_FILENAME
    texfile.write_text(tex, encoding="utf-8")

    combined_log = ""
    for _ in range(2):
        try:
            proc = subprocess.run(
                [
                    "pdflatex",
                    "-interaction=nonstopmode",
                    "-halt-on-error",
                    "-no-shell-escape",
                    "-output-directory",
                    str(workdir),
                    # Relative name (with ``cwd=workdir``) rather than the
                    # absolute path: under ``openin_any=p`` absolute input
                    # names are only accepted inside the output directory, so
                    # a relative name inside ``cwd`` sidesteps the question
                    # entirely.
                    _TEX_FILENAME,
                ],
                capture_output=True,
                timeout=_TIMEOUT_SECONDS,
                cwd=str(workdir),
                env={**os.environ, **_HARDENED_TEX_ENV},
            )
        except FileNotFoundError as exc:
            return CompileResult(
                success=False,
                pdf_bytes=None,
                log=f"{combined_log}pdflatex executable not found: {exc}",
            )
        except subprocess.TimeoutExpired as exc:
            stdout = (exc.stdout or b"").decode("utf-8", errors="replace")
            stderr = (exc.stderr or b"").decode("utf-8", errors="replace")
            return CompileResult(
                success=False,
                pdf_bytes=None,
                log=f"{combined_log}{stdout}{stderr}pdflatex timed out after {_TIMEOUT_SECONDS}s",
            )

        stdout = proc.stdout.decode("utf-8", errors="replace")
        stderr = proc.stderr.decode("utf-8", errors="replace")
        combined_log += stdout + stderr

        if proc.returncode != 0:
            # A failing first pass means the second pass would fail too
            # (or reuse a stale/nonexistent .pdf); stop early.
            break

    pdf_path = workdir / _PDF_FILENAME
    if pdf_path.exists():
        pdf_bytes = pdf_path.read_bytes()
        if pdf_bytes[:4] == b"%PDF":
            return CompileResult(success=True, pdf_bytes=pdf_bytes, log=combined_log)

    return CompileResult(success=False, pdf_bytes=None, log=combined_log)
