#!/usr/bin/env bash
# Validate compiler output only. Does not execute a device kernel.
set -euo pipefail
test $# -eq 2 || { echo "Usage: bash verify_tp8.sh NineToothed-root InfiniOps-root" >&2; exit 2; }
export CUDA_VISIBLE_DEVICES=""
export NINETOOTHED_TRITON_TARGET=cuda:71:64
export CUDA_HOME=/usr/local/corex
export TRITON_LIBDEVICE_PATH=$CUDA_HOME/nvvm/libdevice/libdevice.compute_bi.10.bc
export CPATH=$CUDA_HOME/include:${CPATH:-} LIBRARY_PATH=$CUDA_HOME/lib64:${LIBRARY_PATH:-}
export NINETOOTHED_CACHE_DIR=$PWD/nt-cache
export PYTHONPATH="$1/src:$2/src/ninetoothed/ops/iluvatar_delta:${PYTHONPATH:-}"
python - <<'PY'
import json
from collections import defaultdict
from pathlib import Path
import build

out = Path("aot").resolve()
build.build(out)
variants = defaultdict(dict)
for path in Path("nt-cache/triton").rglob("*.json"):
    info = json.loads(path.read_text())
    name = info.get("name", "")
    if name in ("infini_ops_ix_chunk_delta_kernel", "infini_ops_ix_recurrent_delta_kernel"):
        assert info["target"] == {"backend": "cuda", "arch": 71, "warp_size": 64}
        align = 4 if "tt.divisibility = 4" in path.with_suffix(".ttir").read_text() else 1
        variants[name][align] = info["shared"]
        assert info["num_warps"] == 4
        assert path.with_suffix(".cubin").stat().st_size > 0
assert len(variants) == 2
for name in sorted(variants):
    assert set(variants[name]) == {1, 4}
    matches = [p for p in out.rglob("*.cpp") if "cuLaunchKernel(" in p.read_text() and name in p.read_text()]
    assert len(matches) == 2
    for path in matches:
        text = path.read_text()
        assert "4 * 64, 1, 1," in text
        assert "cuCtxGetDevice(&dev)" in text
        assert "if (!gX || !gY || !gZ) return CUDA_SUCCESS;" in text
    print(name, "shared bytes by guaranteed alignment", variants[name])
print("TP8 offline AOT and launcher checks passed")
PY
