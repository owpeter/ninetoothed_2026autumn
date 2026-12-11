"""Invoke Triton's AOT compiler with isolated MetaX CUDA-bridge templates.

Some MetaX Triton distributions compile device code but ship launcher templates
only for cuda/hip. MetaX's cu-bridge provides the CUDA driver interface. Reuse
the installed CUDA templates in a temporary compiler tree; preserve the actual
MetaX compiler target and warp size, and never modify the installed package.
"""

import argparse
import runpy
import shutil
import tempfile
from pathlib import Path


def prepare_compiler(compiler_path: Path, backend: str, staging: Path) -> Path:
    """Return the upstream compiler or an isolated tree with bridge templates."""
    templates = compiler_path.parent / "extra"
    if backend != "maca" or (templates / backend).is_dir():
        return compiler_path

    cuda_templates = templates / "cuda"
    if not all((cuda_templates / name).is_file() for name in ("compile.c", "compile.h")):
        raise RuntimeError("MetaX AOT requires Triton's CUDA-bridge C/H launcher templates")

    staged_compiler = staging / "compile.py"
    shutil.copy2(compiler_path, staged_compiler)
    shutil.copytree(cuda_templates, staging / "extra" / backend)
    return staged_compiler


def main():
    """Preserve Triton's CLI and vendor target when staging missing templates."""
    import triton
    import triton.tools.compile as compiler

    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--target", "-t")
    args, _ = parser.parse_known_args()
    backend = (
        args.target.split(":", 1)[0]
        if args.target
        else triton.runtime.driver.active.get_current_target().backend
    )
    with tempfile.TemporaryDirectory(prefix="ninetoothed-triton-aot-") as directory:
        path = prepare_compiler(Path(compiler.__file__), backend, Path(directory))
        runpy.run_path(str(path), run_name="__main__")


if __name__ == "__main__":
    main()
