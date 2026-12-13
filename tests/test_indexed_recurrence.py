import pytest
import torch

import ninetoothed.language as ntl
from ninetoothed import Tensor
from ninetoothed.compiler import lower, make
from ninetoothed.compiler.passes import default_spec
from tests.utils import get_available_devices


PASS = "ssa.triton.indexed_recurrence"


def arrangement(x, state, trace, final):
    final = final.tile((1, 4, 16))
    final.dtype = final.dtype.squeeze(0)
    return x, state, trace, final


def application(x, state, trace, final):
    batch = final.offsets(0)
    rows = final.offsets(1)
    cols = final.offsets(2)
    acc = state.source[batch, rows[:, None], cols[None, :]]
    for step in range(x.source.shape[1]):
        update = x.source[batch, step, cols]
        acc = acc + update[None, :]
        trace.source[batch, step, rows] = ntl.sum(acc, axis=1)
    final = acc


def args():
    return (Tensor(3, dtype="float32"), Tensor(shape=(None, 8, 16), dtype="float32"),
            Tensor(3, dtype="float32"), Tensor(shape=(None, 8, 16), dtype="float32"))


def pipeline():
    passes = default_spec("triton").passes
    return (*passes[:-1], PASS, passes[-1])


def test_recurrence_is_opt_in_and_uses_terminal_output_grid():
    assert PASS not in default_spec("triton").passes
    artifact = lower(arrangement, application, args(), backend="triton", pipeline=pipeline())
    assert artifact.metadata["ssa_metadata"]["schedule"]["indexed_recurrence"]["enabled"]
    assert artifact.metadata["program_mode"]["block"]
    assert "tl.sum(" in artifact.primary_source


@pytest.mark.parametrize("device", get_available_devices())
@pytest.mark.parametrize("length", (0, 1, 7))
def test_indexed_recurrence_strided_runtime(device, length):
    kernel = make(arrangement, application, args(), backend="triton", pipeline=pipeline(),
                  num_warps=4, num_stages=1, max_num_configs=1)
    x = torch.randint(-3, 4, (3, length, 32), device=device).float()[..., ::2]
    state = torch.randint(-3, 4, (3, 8, 32), device=device).float()[..., ::2]
    trace = torch.empty((3, length, 8), device=device)
    final = torch.empty_like(state)
    kernel(x, state, trace, final)
    accumulated = state[:, None] + x.cumsum(1)[:, :, None, :]
    torch.testing.assert_close(trace, accumulated.sum(-1), rtol=0, atol=0)
    expected = accumulated[:, -1] if length else state
    torch.testing.assert_close(final, expected, rtol=0, atol=0)


def invalid_implicit_input(x, state, trace, final):
    acc = state
    for step in range(2):
        acc = acc + 1
    final = acc


def test_recurrence_rejects_implicit_input_domain():
    def implicit_arrangement(x, state, trace, final):
        state = state.tile((1, 4, 16))
        state.dtype = state.dtype.squeeze(0)
        final = final.tile((1, 4, 16))
        final.dtype = final.dtype.squeeze(0)
        return x, state, trace, final
    with pytest.raises(ValueError, match="explicit source coordinates"):
        lower(implicit_arrangement, invalid_implicit_input, args(), backend="triton", pipeline=pipeline())


def scatter_arrangement(values, indices, output, anchor):
    anchor = anchor.tile((4,))
    return values, indices, output, anchor


def scatter_application(values, indices, output, anchor):
    position = anchor.offsets(0)
    index = indices.source[position]
    value = values.source[position]
    output.source[index] = value
    anchor = value


@pytest.mark.parametrize("device", get_available_devices())
def test_loopless_indexed_scatter_masks_invalid_destinations(device):
    kernel = make(scatter_arrangement, scatter_application,
                  (Tensor(1, dtype="float32"), Tensor(1, dtype="int32"),
                   Tensor(1, dtype="float32"), Tensor(1, dtype="float32")),
                  backend="triton", pipeline=pipeline(), num_warps=4,
                  num_stages=1, max_num_configs=1)
    values = torch.arange(1, 9, dtype=torch.float32, device=device)
    indices = torch.tensor([2, 0, -1, 4, 1, 3, 5, 99], dtype=torch.int32, device=device)
    output = torch.full((6,), -1.0, device=device)
    anchor = torch.empty_like(values)
    kernel(values, indices, output, anchor)
    torch.testing.assert_close(output, torch.tensor([2, 5, 1, 6, 4, 7], dtype=torch.float32, device=device))
    torch.testing.assert_close(anchor, values)


def guarded_arrangement(x, enabled, out):
    out = out.tile((1, 16))
    out.dtype = out.dtype.squeeze(0)
    return x, enabled, out


def guarded_application(x, enabled, out):
    row = out.offsets(0)
    columns = out.offsets(1)
    acc = ntl.zeros(out.shape, dtype=ntl.float32)
    if enabled.source[row] > 0:
        for step in range(3):
            acc = acc + x.source[row, columns] * (step + 1)
    out = acc


def guarded_args():
    return Tensor(2,dtype="float32"), Tensor(1,dtype="int32"), Tensor(2,dtype="float32")


def test_indexed_scalar_branch_keeps_loop_inside_control_flow():
    import ast
    artifact = lower(guarded_arrangement, guarded_application, guarded_args(),
                     backend="triton", pipeline=pipeline())
    tree = ast.parse(artifact.primary_source)
    kernel = next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name.endswith("_kernel"))
    conditionals = [n for n in kernel.body if isinstance(n,ast.If)]
    assert len(conditionals)==1
    assert any(isinstance(n,ast.For) for n in ast.walk(conditionals[0]))
    assert not any(isinstance(n,ast.For) for n in kernel.body)


@pytest.mark.parametrize("device", get_available_devices())
def test_indexed_scalar_branch_broadcasts_zero_result(device):
    kernel = make(guarded_arrangement, guarded_application, guarded_args(), backend="triton",
                  pipeline=pipeline(), num_warps=4, num_stages=1, max_num_configs=1)
    x = torch.arange(3*32,device=device,dtype=torch.float32).reshape(3,32)
    enabled = torch.tensor([0,1,0],device=device,dtype=torch.int32)
    out = torch.empty_like(x)
    kernel(x,enabled,out)
    expected = x*enabled[:,None]*6
    torch.testing.assert_close(out,expected,atol=0,rtol=0)


def large_arrangement(x,out):
    return x,out.tile((128,128))


def large_application(x,out):
    rows=out.offsets(0)
    columns=out.offsets(1)
    out=x.source[rows[:,None],columns[None,:]]*2.0


def test_large_indexed_block_requires_explicit_budget():
    tensors=(Tensor(2,dtype="float32"),Tensor(2,dtype="float32"))
    with pytest.raises(ValueError,match="block budget"):
        lower(large_arrangement,large_application,tensors,backend="triton",pipeline=pipeline())
    artifact=lower(large_arrangement,large_application,tensors,backend="triton",pipeline=pipeline(),
                   pass_options={PASS:{"max_block_elements":16384}})
    assert artifact.metadata["ssa_metadata"]["schedule"]["indexed_recurrence"]["max_block_elements"]==16384
    with pytest.raises(ValueError,match="block budget"):
        lower(large_arrangement,large_application,tensors,backend="triton",pipeline=pipeline(),
              pass_options={PASS:{"max_block_elements":8192}})


@pytest.mark.parametrize("value",(True,0,-1,65537,1.5,"16384",None))
def test_indexed_block_budget_rejects_invalid_options(value):
    with pytest.raises(ValueError,match="max_block_elements"):
        lower(guarded_arrangement,guarded_application,guarded_args(),backend="triton",pipeline=pipeline(),
              pass_options={PASS:{"max_block_elements":value}})


def test_indexed_block_budget_rejects_unknown_options():
    with pytest.raises(ValueError,match="Unknown indexed recurrence options"):
        lower(guarded_arrangement,guarded_application,guarded_args(),backend="triton",pipeline=pipeline(),
              pass_options={PASS:{"unbounded":True}})


@pytest.mark.parametrize("device",get_available_devices())
def test_large_indexed_block_strided_execution(device):
    kernel=make(large_arrangement,large_application,
                (Tensor(2,dtype="float32"),Tensor(2,dtype="float32")),backend="triton",pipeline=pipeline(),
                pass_options={PASS:{"max_block_elements":16384}},num_warps=4,num_stages=1,max_num_configs=1)
    x=torch.arange(129*260,device=device,dtype=torch.float32).reshape(129,260)[:,::2]
    out=torch.empty_like(x)
    kernel(x,out)
    torch.testing.assert_close(out,x*2,atol=0,rtol=0)


def indexed_norm_arrangement(x, weight, epsilon, out):
    out = out.tile((1, 32))
    out.dtype = out.dtype.squeeze(0)
    return x, weight, epsilon, out


def indexed_norm_application(x, weight, epsilon, out):
    row = out.offsets(0)
    col = out.offsets(1)
    value = x.source[row, col]
    scale = ntl.rsqrt(ntl.sum(value * value, axis=0) / out.source.shape[1] + epsilon)
    out = value * scale * weight.source[col]


@pytest.mark.parametrize("device", get_available_devices())
@pytest.mark.parametrize("batch", (1, 3))
def test_indexed_reduction_uses_explicit_broadcast_domain(device, batch):
    kernel = make(indexed_norm_arrangement, indexed_norm_application,
                  (Tensor(shape=(None, 32), dtype="float32"),
                   Tensor(shape=(32,), dtype="float32"),
                   Tensor(0, dtype="float32"),
                   Tensor(shape=(None, 32), dtype="float32")),
                  backend="triton", pipeline=pipeline(), num_warps=4,
                  num_stages=1, max_num_configs=1)
    x = torch.randn(batch, 64, device=device)[:, ::2]
    weight = torch.randn(64, device=device)[::2]
    expected = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6) * weight
    kernel(x, weight, 1e-6, x)
    torch.testing.assert_close(x, expected)


def cube_arrangement(x, out):
    return x.tile((4, 8, 16)), out.tile((8,))


def cube_application(x, out):
    planes = x.offsets(0) % 4
    cols = out.offsets(0)
    features = x.offsets(2) % 16
    values = x.source[planes[:, None, None], cols[None, :, None], features[None, None, :]]
    out = ntl.sum(ntl.sum(values, axis=2), axis=0)


def cube_args():
    return Tensor(shape=(4, 8, 16), dtype="float32"), Tensor(shape=(8,), dtype="float32")


def test_rank_three_indexed_gather_is_explicit_and_bounded():
    def compile_tile(**options):
        return lower(cube_arrangement, cube_application, cube_args(), backend="triton",
                     pipeline=pipeline(), pass_options={PASS: options})

    with pytest.raises(ValueError, match="block budget"):
        compile_tile()
    with pytest.raises(ValueError, match="block budget"):
        compile_tile(max_block_rank=3, max_block_elements=256)
    result = compile_tile(max_block_rank=3, max_block_elements=512)
    schedule = result.metadata["ssa_metadata"]["schedule"]["indexed_recurrence"]
    assert schedule["max_block_rank"] == 3
    assert schedule["max_block_elements"] == 512


@pytest.mark.parametrize("value", (0, 1, 4, True, 3.0, "3", None))
def test_invalid_indexed_gather_rank(value):
    with pytest.raises(ValueError, match="max_block_rank"):
        lower(cube_arrangement, cube_application, cube_args(), backend="triton",
              pipeline=pipeline(), pass_options={PASS: {"max_block_rank": value}})


@pytest.mark.parametrize("device", get_available_devices())
def test_rank_three_indexed_gather_execution(device):
    fn = make(cube_arrangement, cube_application, cube_args(), backend="triton",
              pipeline=pipeline(), pass_options={PASS: {"max_block_rank": 3}},
              num_warps=2, num_stages=1, max_num_configs=1)
    data = torch.arange(4 * 8 * 32, device=device, dtype=torch.float32).reshape(4, 8, 32)[:, :, ::2]
    out = torch.empty(8, device=device, dtype=torch.float32)
    fn(data, out)
    torch.testing.assert_close(out, data.sum((0, 2)), atol=0, rtol=0)


def reserved_arrangement(hidden, offsets, mask, index, __nt_offsets):
    __nt_offsets = __nt_offsets.tile((1, 16))
    __nt_offsets.dtype = __nt_offsets.dtype.squeeze(0)
    return hidden, offsets, mask, index, __nt_offsets


def reserved_application(hidden, offsets, mask, index, __nt_offsets):
    row = __nt_offsets.offsets(0)
    col = __nt_offsets.offsets(1)
    end = offsets.source[row + 1]
    pick = ntl.where(mask.source[row] > 0, end - 1, index.source[row])
    __nt_offsets = hidden.source[pick, col]


def test_indexed_offsets_argument_is_not_rebound_in_prologue():
    import ast

    spec = (Tensor(shape=(None, 16), dtype="bfloat16"), Tensor(1, dtype="int32"),
            Tensor(1, dtype="int32"), Tensor(1, dtype="int32"),
            Tensor(shape=(None, 16), dtype="bfloat16"))
    artifact = lower(reserved_arrangement, reserved_application, spec,
                     backend="triton", pipeline=pipeline())
    kernel = next(fn for fn in ast.parse(artifact.primary_source).body
                  if isinstance(fn, ast.FunctionDef) and fn.name.endswith("_kernel"))
    public = {arg.arg for arg in kernel.args.args}
    writes = {n.id for n in ast.walk(kernel) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}
    assert {"index", "offsets", "mask", "__nt_offsets"} <= public
    assert not writes & public
    assert {"__nt_index", "__nt_offsets_1", "__nt_mask"} <= writes
    assert "tl.load(offsets +" in artifact.primary_source
