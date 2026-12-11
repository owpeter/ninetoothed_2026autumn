import pytest

from ninetoothed.backends.materializers.triton_compile import prepare_compiler


def fixture_tree(tmp_path):
    upstream = tmp_path / "upstream"
    cuda = upstream / "extra" / "cuda"
    cuda.mkdir(parents=True)
    # The actual target remains selected by Triton; the launcher consumes its
    # warp size rather than assuming NVIDIA's 32 lanes.
    (cuda / "compile.c").write_text("block = {num_warps} * {warp_size};")
    (cuda / "compile.h").write_text("CUresult launch(CUstream);")
    compiler = upstream / "compile.py"
    compiler.write_text("# installed vendor compiler, copied unchanged\n")
    staging = tmp_path / "staging"
    staging.mkdir()
    return compiler, staging


def test_missing_metax_templates_are_staged_without_mutating_triton(tmp_path):
    compiler, staging = fixture_tree(tmp_path)
    staged = prepare_compiler(compiler, "maca", staging)
    assert staged.read_bytes() == compiler.read_bytes()
    assert not (compiler.parent / "extra" / "maca").exists()
    assert (staging / "extra" / "maca" / "compile.c").read_text() == "block = {num_warps} * {warp_size};"


@pytest.mark.parametrize("backend", ("cuda", "hip", "unknown"))
def test_other_backends_use_upstream_compiler(tmp_path, backend):
    compiler, staging = fixture_tree(tmp_path)
    assert prepare_compiler(compiler, backend, staging) == compiler
    assert not list(staging.iterdir())


def test_existing_vendor_templates_take_precedence(tmp_path):
    compiler, staging = fixture_tree(tmp_path)
    (compiler.parent / "extra" / "maca").mkdir()
    assert prepare_compiler(compiler, "maca", staging) == compiler


def test_missing_bridge_templates_fail_explicitly(tmp_path):
    compiler, staging = fixture_tree(tmp_path)
    (compiler.parent / "extra" / "cuda" / "compile.h").unlink()
    with pytest.raises(RuntimeError, match="CUDA-bridge"):
        prepare_compiler(compiler, "maca", staging)
