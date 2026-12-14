import pytest
import torch

import ninetoothed.language as ntl
from ninetoothed import Tensor
from ninetoothed.compiler import lower, make
from ninetoothed.compiler.passes import default_spec
from ninetoothed.errors import LoweringError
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


def picks_arrangement(data, output):
    data = data.tile((1, 16))
    data.dtype = data.dtype.squeeze(0)
    output = output.tile((1, 4))
    output.dtype = output.dtype.squeeze(0)
    return data, output


def picks_application(data, output):
    row = output.offsets(0)
    col = output.offsets(1)
    index = data.offsets(1) % 16
    v = data.source[row, index].to(ntl.float32)
    result = ntl.zeros(output.shape, dtype=ntl.int32)
    for j in range(4):
        winner = ntl.argmax(v, axis=0)
        v = ntl.where(winner == index, -1.0, v)
        result = ntl.where(col == j, winner, result)
    output = result


def picks_args():
    return Tensor(shape=(None, 16), dtype="float32"), Tensor(shape=(None, 4), dtype="int32")


def test_indexed_first_argmax_and_bounded_static_loop():
    def source(limit):
        return lower(picks_arrangement, picks_application, picks_args(), backend="triton", pipeline=pipeline(),
                     pass_options={PASS: {"static_loop_limit": limit}}).primary_source

    code = source(4)
    assert "tl.argmax(" in code and "tie_break_left=True" in code
    assert "tl.static_range(0, 4, 1)" in code
    assert "tl.static_range" not in source(3)
    assert "tl.static_range" not in source(0)
    for limit in (True, -1, 17, 1.5):
        with pytest.raises(ValueError, match="static_loop_limit"):
            source(limit)
    dynamic = lower(arrangement, application, args(), backend="triton", pipeline=pipeline(),
                    pass_options={PASS: {"static_loop_limit": 16}})
    assert "tl.static_range" not in dynamic.primary_source


@pytest.mark.parametrize("device", get_available_devices())
@pytest.mark.parametrize("limit", (0, 4))
def test_indexed_first_argmax_ties(device, limit):
    kernel = make(picks_arrangement, picks_application, picks_args(), backend="triton", pipeline=pipeline(),
                  pass_options={PASS: {"static_loop_limit": limit}}, num_warps=1, num_stages=1, max_num_configs=1)
    data = torch.zeros((3, 16), device=device)
    data[1, ::3] = 1
    data[2, [15, 14, 1]] = 5
    result = torch.full((3, 4), -1, dtype=torch.int32, device=device)
    kernel(data, result)
    assert result.tolist() == [[0, 1, 2, 3], [0, 3, 6, 9], [1, 14, 15, 0]]


def test_first_argmax_requires_vector_axis():
    def implicit(data, output):
        row = output.offsets(0)
        v = data.source[row, data.offsets(1) % 16]
        output = ntl.argmax(v) + output.offsets(1)

    def invalid(data, output):
        row = output.offsets(0)
        v = data.source[row, data.offsets(1) % 16]
        output = ntl.argmax(v, axis=1) + output.offsets(1)

    def matrix(data, output):
        row = output.offsets(0)
        v = data.source[row, data.offsets(1) % 16]
        output = ntl.argmax(v[None, :], axis=0) + output.offsets(1)

    def negative(data, output):
        row = output.offsets(0)
        v = data.source[row, data.offsets(1) % 16]
        output = ntl.argmax(v, dim=-1) + output.offsets(1)

    for app in (implicit, invalid, matrix):
        with pytest.raises(LoweringError, match="argmax requires"):
            lower(picks_arrangement, app, picks_args(), backend="triton", pipeline=pipeline())
    code = lower(picks_arrangement, negative, picks_args(), backend="triton", pipeline=pipeline())
    assert "tl.argmax(" in code.primary_source and "axis=0, tie_break_left=True" in code.primary_source


def test_static_trip_count_from_tile_divisions():
    def quotient(data, output):
        row = output.offsets(0)
        col = output.offsets(1)
        result = ntl.zeros(output.shape, dtype=ntl.int32)
        for i in range(128 // 2 // data.shape[0]):
            result = ntl.where(col == i, (row + 1).to(ntl.int32), result)
        output = result

    def code(limit):
        return lower(picks_arrangement, quotient, picks_args(), backend="triton", pipeline=pipeline(),
                     pass_options={PASS: {"static_loop_limit": limit}}).primary_source

    assert "tl.static_range(0, 4, 1)" in code(4)
    assert "tl.static_range" not in code(3)
    assert "tl.static_range" not in code(0)


def test_opt_in_dot_accumulator_on_matching_fp32_loop_carry():
    def arrange(lhs, rhs, out):
        return lhs.tile((16, 16)), rhs, out.tile((16, 16))

    def application(lhs, rhs, out):
        rows = out.offsets(0)
        cols = out.offsets(1)
        acc = ntl.zeros(out.shape, dtype=ntl.float32)
        for i in range(4):
            ids = i * 16 + lhs.offsets(1) % 16
            a = lhs.source[rows[:, None], ids[None, :]]
            b = rhs.source[cols[None, :], ids[:, None]]
            acc = acc + ntl.dot(a, b)
        out = acc

    def multiple_uses(lhs, rhs, out):
        rows = out.offsets(0)
        cols = out.offsets(1)
        acc = ntl.zeros(out.shape, dtype=ntl.float32)
        for i in range(4):
            ids = i * 16 + lhs.offsets(1) % 16
            a = lhs.source[rows[:, None], ids[None, :]]
            b = rhs.source[cols[None, :], ids[:, None]]
            term = ntl.dot(a, b)
            acc = (acc + term) + term * term
        out = acc

    def code(dtype, fuse, app=application):
        args = (Tensor(shape=(16, 64), dtype=dtype), Tensor(shape=(16, 64), dtype=dtype),
                Tensor(shape=(16, 16), dtype="float32"))
        return lower(arrange, app, args, backend="triton", pipeline=pipeline(),
                     pass_options={PASS: {"fuse_dot_accumulator": fuse}}).primary_source

    for dtype in ("bfloat16", "float16"):
        fused = code(dtype, True)
        assert fused.count("tl.dot(") == 1
        assert ", acc=" in fused
        assert ", acc=" not in code(dtype, False)
    assert ", acc=" not in code("float32", True)
    assert ", acc=" not in code("bfloat16", True, multiple_uses)
    for invalid in (0, 1, None, "yes"):
        with pytest.raises(ValueError, match="boolean"):
            code("bfloat16", invalid)


def test_static_and_dynamic_source_block_bounds_stay_distinct():
    def application(data, output):
        row = output.offsets(0)
        col = output.offsets(1)
        result = ntl.zeros(output.shape, dtype=ntl.int32)
        for i in range(data.source.shape[1] // data.shape[0]):
            result = ntl.where(col == i, (row + 1).to(ntl.int32), result)
        output = result

    def code(size):
        args = (Tensor(shape=(None, size), dtype="float32"), Tensor(shape=(None, 4), dtype="int32"))
        return lower(picks_arrangement, application, args, backend="triton", pipeline=pipeline(),
                     pass_options={PASS: {"static_loop_limit": 8}}).primary_source

    assert "tl.static_range(0, 4, 1)" in code(64)
    assert "tl.static_range" not in code(None)
    assert "tl.static_range" not in code(256)


def test_statically_proved_load_masks_are_opt_in():
    def arrangement(data, out):
        return data, out.tile((16,))

    def application(data, out):
        index = out.offsets(0)
        out = data.source[index] + 1.0

    def code(n, opt):
        args = tuple(Tensor(shape=(n,), dtype="float32") for _ in range(2))
        return lower(arrangement, application, args, backend="triton", pipeline=pipeline(),
                     pass_options={PASS: {"elide_static_masks": opt}}).primary_source

    def guarded(source):
        import ast
        calls = [call for call in ast.walk(ast.parse(source)) if isinstance(call, ast.Call)
                 and isinstance(call.func, ast.Attribute) and call.func.attr == "load"]
        guards = {any(k.arg == "mask" for k in call.keywords) for call in calls}
        assert len(guards) == 1
        return guards.pop()

    assert guarded(code(32, False))
    assert not guarded(code(32, True))
    assert guarded(code(31, True))
    assert guarded(code(None, True))
    for invalid in (0, 1, None, "true"):
        with pytest.raises(ValueError, match="boolean"):
            code(32, invalid)


def test_range_proof_declines_nonuniform_and_overflowing_indices():
    from ninetoothed.backends.emitters.triton_bounds import elide_static_load_masks

    def emit(expr, grid="4"):
        source = (f"i = {expr}\n"
                  "x = tl.load(ptr + i, mask=(i >= 0) & (i < 64), other=0.0)\n"
                  "tl.store(out + i, x, mask=(i < 64))")
        return elide_static_load_masks(source, grid).splitlines()

    full = "tl.program_id(0) * 16 + tl.arange(0, 16)"
    rewritten = emit(full)
    assert "mask=" not in rewritten[1] and "other=" not in rewritten[1]
    assert "mask=" in rewritten[2]
    for value in (full + " + 1", full + " - 1", "tl.load(ids)",
                  "tl.program_id(1) % 16", "(tl.program_id(0) * 1073741824) % 32",
                  "(tl.program_id(0) - 1) % 32", "tl.arange(0, 16) // 0", "tl.arange(0, 64) * scale"):
        assert "mask=" in emit(value)[1]
    for grid in ("5", "n", "-1", "0", "1 << 36"):
        assert "mask=" in emit(full, grid)[1]


def test_range_proof_handles_static_loops_but_drops_carried_facts():
    from ninetoothed.backends.emitters.triton_bounds import elide_static_load_masks

    text = """j = 0
for step in tl.static_range(0, 4, 1):
    k = step * 16 + tl.arange(0, 16)
    a = tl.load(ptr + k, mask=(k >= 0) & (k < 64), other=0)
    b = tl.load(ptr + j, mask=(j >= 0) & (j < 64), other=0)
    j = j + 32
c = tl.load(ptr + j, mask=(j >= 0) & (j < 64), other=0)"""
    code = elide_static_load_masks(text, "16")
    assert "a = tl.load(ptr + k)" in code
    assert code.count("mask=") == 2
    assert elide_static_load_masks(text.replace("static_range", "range"), "16").count("mask=") == 3
    assert elide_static_load_masks(text.replace("0, 4, 1", "0, 5, 1"), "16") == text.replace(
        "0, 4, 1", "0, 5, 1")


def test_static_load_mask_accepts_bounded_bit_selection_only():
    from ninetoothed.backends.emitters.triton_bounds import elide_static_load_masks

    def process(index):
        text = f"""expert = tl.load(ids + tl.program_id(0))
low = 511
high = 512
i = {index}
k = i * 2048 + tl.arange(0, 2048)
y = tl.load(w + k, mask=(k >= 0) & (k < 1048576), other=0)
z = tl.load(w + expert, mask=(expert >= 0) & (expert < 512), other=0)
tl.store(dst + i, y, mask=(i < 512))"""
        return elide_static_load_masks(text, "10")

    for expr in ("expert & 511", "511 & expert", "expert & 0", "expert & 0x1f8", "expert & low", "low & expert"):
        emitted = process(expr)
        assert "y = tl.load(w + k)" in emitted
        assert emitted.count("mask=") == 2
    for expr in ("expert", "expert & 512", "expert & high", "expert & -1", "expert & mask", "expert | 511",
                 "expert ^ 511", "expert % 512", "(expert & 511) + 1", "expert & 0xffffffff"):
        assert process(expr).count("mask=") == 3


def _slide_tiles(state, out):
    return state, out.tile((16,))


def _slide(state, out):
    rows = out.offsets(0)
    old = state.source[rows, 0]
    other = state.source[rows, 1]
    state.source[rows, 0] = other
    new = state.source[rows, 0]
    state.source[rows, 1] = old
    out = old + new


def _branch_slide(state, out):
    rows = out.offsets(0)
    acc = ntl.zeros(out.shape, dtype=ntl.float32)
    for k in range(2):
        acc = acc + state.source[rows, k]
    total = ntl.sum(acc, axis=0)
    result = acc + total
    if ntl.min(rows, axis=0) < 16:
        for i in range(2):
            left = state.source[rows, 0]
            right = state.source[rows, 1]
            state.source[rows, 0] = right
            state.source[rows, 1] = left
            result = result + left + total
    out = result


def _delayed_select(state, out):
    rows = out.offsets(0)
    saved = state.source[rows, 0]
    if ntl.min(rows, axis=0) >= 16:
        saved = state.source[rows, 1]
    state.source[rows, 1] = state.source[rows, 0]
    out = saved


def _slide_args():
    return (Tensor(shape=(32, 2), dtype="float32"), Tensor(shape=(32,), dtype="float32"))


def test_same_source_reads_stay_on_their_side_of_a_store():
    source = lower(_slide_tiles, _slide, _slide_args(), backend="triton",
                   pipeline=pipeline()).primary_source
    events = [line.strip().startswith("tl.store(") for line in source.splitlines()
              if "tl.load(state +" in line or "tl.store(state +" in line]
    assert events == [False, False, True, False, True]


def test_indexed_read_in_a_yielding_region_precedes_the_next_store():
    source = lower(_slide_tiles, _delayed_select, _slide_args(), backend="triton",
                   pipeline=pipeline()).primary_source
    assert source.count("tl.load(state +") >= 2
    assert source.rindex("tl.load(state +") < source.index("tl.store(state +")


def test_indexed_loop_carry_is_shared_and_nested_history_precedes_stores():
    source = lower(_slide_tiles, _branch_slide, _slide_args(), backend="triton",
                   pipeline=pipeline()).primary_source
    assert source.count("tl.sum(") == 1
    assert source.count(" in range(") == 2
    assert source.count("tl.load(state +") == 3
    assert source.rindex("tl.load(state +") < source.index("tl.store(state +")


@pytest.mark.parametrize("device", get_available_devices())
@pytest.mark.parametrize("app", (_slide, _branch_slide, _delayed_select))
def test_indexed_history_runtime(device, app):
    kernel = make(_slide_tiles, app, _slide_args(), backend="triton", pipeline=pipeline(),
                  num_warps=1, num_stages=1, max_num_configs=1)
    state = torch.arange(64, dtype=torch.float32, device=device).reshape(32, 2)
    ref = state.clone()
    out = torch.empty(32, dtype=state.dtype, device=device)
    kernel(state, out)
    expected = ref.sum(-1)
    if app is _slide:
        ref = ref.flip(-1)
    elif app is _delayed_select:
        expected = torch.cat((ref[:16, 0], ref[16:, 1]))
        ref[:, 1] = ref[:, 0]
    else:
        total = expected.reshape(2, 16).sum(-1).repeat_interleave(16)
        expected += total
        expected[:16] += ref[:16].sum(-1) + 2 * total[:16]
    torch.testing.assert_close(out, expected, rtol=0, atol=0)
    torch.testing.assert_close(state, ref, rtol=0, atol=0)


def _pattern_tile(data, out):
    return data, out.tile((16,))


def _pattern_round_trip(data, out):
    x = data.source[out.offsets(0)]
    bits = ntl.bitcast(x, ntl.int32)
    out = ntl.bitcast(bits, ntl.float32)


def _pattern_args():
    return (Tensor(shape=(32,), dtype="float32"), Tensor(shape=(32,), dtype="float32"))


def test_indexed_fp32_bitcast_and_inverse():
    source = lower(_pattern_tile, _pattern_round_trip, _pattern_args(),
                   backend="triton", pipeline=pipeline()).primary_source
    # Contiguous and strided paths each emit exactly one conversion pair.
    paths = source.count("tl.store(")
    assert paths >= 1
    assert source.count(".to(tl.int32, bitcast=True)") == paths
    assert source.count(".to(tl.float32, bitcast=True)") == paths
    with pytest.raises((ValueError, LoweringError), match="bitcast"):
        lower(_pattern_tile, _pattern_round_trip, _pattern_args(), backend="triton")


def test_indexed_bitcast_rejects_width_mismatch_and_numeric_option():
    def wrong_width(data, out):
        out = ntl.bitcast(data.source[out.offsets(0)], ntl.int64)

    def wrong_source(data, out):
        out = ntl.bitcast(data.source[out.offsets(0)].to(ntl.bfloat16), ntl.int32)

    def same_type(data, out):
        out = ntl.bitcast(data.source[out.offsets(0)], ntl.float32)

    def no_dtype(data, out):
        out = ntl.bitcast(data.source[out.offsets(0)])

    def ambiguous(data, out):
        out = data.source[out.offsets(0)].to(ntl.int32, bitcast=True)

    for app in (wrong_width, wrong_source, same_type, no_dtype, ambiguous):
        with pytest.raises(LoweringError, match="bitcast"):
            lower(_pattern_tile, app, _pattern_args(), backend="triton", pipeline=pipeline())


@pytest.mark.parametrize("device", get_available_devices())
def test_indexed_bitcast_preserves_payloads(device):
    kernel = make(_pattern_tile, _pattern_round_trip, _pattern_args(), backend="triton",
                  pipeline=pipeline(), num_warps=1, num_stages=1, max_num_configs=1)
    bits = torch.tensor([0, -2147483648, 1, 0x3f800000, 0x3f800001, 0x7fc12345,
                         0x7f800000, -8388608] * 4, dtype=torch.int32, device=device)
    out = torch.empty_like(bits)
    kernel(bits.view(torch.float32), out.view(torch.float32))
    assert torch.equal(bits, out)


def test_local_mask_proofs_do_not_assume_dynamic_grid_extent():
    from ninetoothed.backends.emitters.triton_bounds import elide_static_load_masks

    text = """row = tl.program_id(0)
block = 32
steps = 2048 // block
idx = row * 32 + tl.arange(0, 32)
lane = idx & 31
expert = tl.load(ids + row, mask=(row < n), other=-1) & 511
carried = 0
for step in range(0, steps, 1):
    k = lane + step * block
    w = tl.load(weights + expert * 2048 + k, mask=(expert >= 0) & (expert < 512) & (k >= 0) & (k < 2048), other=0)
    x = tl.load(inputs + idx, mask=(idx >= 0) & (idx < 2048), other=0)
    p = tl.load(outputs + carried, mask=(carried >= 0) & (carried < 2048), other=0)
    carried = carried + 64
    tl.store(outputs + k, w, mask=k < 2048)"""
    def rewrite(lo="0", hi="steps", inc="1"):
        body = text.replace("range(0, steps, 1)", f"range({lo}, {hi}, {inc})")
        return elide_static_load_masks(body, "(tokens + 15) // 16")

    result = rewrite()
    assert "w = tl.load(weights + expert * 2048 + k)" in result
    assert result.count("mask=") == 4
    for bounds in [("-1", "steps", "1"), ("0", "steps+1", "1"), ("0", "n", "1"),
                   ("0", "steps", "2"), ("0", "steps", "stride"), ("0", "steps", "0")]:
        assert rewrite(*bounds).count("mask=") == 5
    assert elide_static_load_masks(text.replace("idx & 31", "idx"), "n").count("mask=") == 5


def test_shared_indexed_dot_panel_loads_once():
    def arrange(x, w, out):
        return x.tile((16, 32)), w, out.tile((16, 64))

    def application(x, w, out):
        rows = out.offsets(0)
        cols = out.offsets(1) & 63
        key = x.offsets(1) & 31
        gate = ntl.zeros(out.shape, dtype=ntl.float32)
        up = ntl.zeros(out.shape, dtype=ntl.float32)
        for j in range(4):
            k = key + j * 32
            block = x.source[rows[:, None], k[None, :]]
            gate = gate + ntl.dot(block, w.source[cols[None, :], k[:, None]])
            up = up + ntl.dot(block, w.source[64 + cols[None, :], k[:, None]])
        out = gate * up

    args = (Tensor(shape=(None, 128), dtype="bfloat16"), Tensor(shape=(128, 128), dtype="bfloat16"),
            Tensor(shape=(None, 64), dtype="float32"))
    source = lower(arrange, application, args, backend="triton", pipeline=pipeline(),
                   pass_options={PASS: {"elide_static_masks": True, "fuse_dot_accumulator": True}}).primary_source
    assert source.count("tl.load(x +") == source.count("tl.store(out +")
    assert source.count("tl.load(w +") == 2 * source.count("tl.load(x +")
    assert source.count("tl.dot(") == source.count(", acc=") == source.count("tl.load(w +")
    for line in source.splitlines():
        if "tl.load(x +" in line:
            assert "mask=" in line
        if "tl.load(w +" in line:
            assert "mask=" not in line


def test_range_proof_reduces_one_lane_program_vectors_without_trusting_data():
    from ninetoothed.backends.emitters.triton_bounds import elide_static_load_masks

    def guarded(expression, grid="2560"):
        source = ("indices = tl.program_id(0) + tl.arange(0, 1)\n"
                  f"row = {expression} // 16\n"
                  "expert = tl.load(plan + row, mask=(row >= 0) & (row < 160), other=-1)")
        return "mask=" in elide_static_load_masks(source, grid).splitlines()[-1]

    for op in ("min", "max"):
        expr = f"tl.{op}(indices, axis=0)"
        assert not guarded(expr)
        assert guarded(expr, "2561")
        assert guarded(expr, "dynamic_size")
        assert guarded(f"tl.{op}(indices, axis=0, return_indices=True)")
        assert guarded(f"tl.{op}(dynamic_rows, axis=0)")
    assert guarded("tl.sum(indices, axis=0)")


def test_fixed_gather_does_not_cross_a_branch_or_lose_masks():
    from ninetoothed.backends.emitters.triton_invariants import hoist_invariant_loads

    for iterator in ("range", "tl.static_range"):
        body = ("width = 128 // 32\n"
                "if expert >= 0:\n"
                f"    for i in {iterator}(0, width, 1):\n"
                "        lane = tl.program_id(0) * 16 + tl.arange(0, 16)\n"
                "        row = tl.load(order + lane, mask=lane < size, other=0)\n"
                "        col = i * 32 + tl.arange(0, 32)\n"
                "        val = tl.load(x + row[:, None] + col[None, :])\n"
                "        acc = tl.dot(val, rhs, acc=acc)")
        changed = hoist_invariant_loads(body)
        assert changed.index("if expert") < changed.index("lane =") < changed.index("row =")
        assert changed.index("row =") < changed.index("for i") < changed.index("col =") < changed.index("val =")
        assert "mask=lane < size, other=0" in changed
        assert hoist_invariant_loads(changed) == changed


def test_invariant_index_read_keeps_indirect_carries_and_zero_trip_loops():
    from ninetoothed.backends.emitters.triton_invariants import hoist_invariant_loads

    source = ("for i in range(0, 4, 1):\n"
              "    first = tl.load(offsets + base)\n"
              "    value = tl.load(data + i + first)\n"
              "    acc = acc + value")
    for text in (source.replace(", 4,", ", 0,"), source.replace(", 4,", ", n,"),
                 source.replace(", 4,", ", 1,"), source.replace(", 1):", ", 2):"),
                 source.replace("base)", "base, volatile=True)"),
                 source.replace("base)", "base + acc)"),
                 source.replace("base)", "base, mask=i < n)"),
                 source.replace("base)", "base + i)"),
                 source.replace("tl.load(data", "opaque(data"),
                 source + "\n    tl.store(data, acc)",
                 source + "\n    other = tl.atomic_add(data, acc)",
                 source + "\n    base = value",
                 source + "\n    first = acc",
                 source.replace("    first", "    prev = first\n    first"),
                 source.replace("    first", "    if i:\n        first")):
        assert hoist_invariant_loads(text) == text


def test_opt_in_hoist_emits_a_single_gather_before_the_contraction():
    def arrange(x, w, order, out):
        w = w.tile((16, 16))
        return x, w, order, out.tile((16, 16))

    def application(x, w, order, out):
        tokens = order.source[out.offsets(0)]
        cols = out.offsets(1)
        offsets = w.offsets(0) % 16
        acc = ntl.zeros(out.shape, dtype=ntl.float32)
        for step in range(4):
            k = 16 * step + offsets
            a = x.source[tokens[:, None], k[None, :]]
            acc = acc + ntl.dot(a, w.source[k[:, None], cols[None, :]])
        out = acc

    def emit(flag):
        args = (Tensor(shape=(None, 64), dtype="bfloat16"), Tensor(shape=(64, 16), dtype="bfloat16"),
                Tensor(1, dtype="int32"), Tensor(shape=(None, 16), dtype="float32"))
        options = {"hoist_invariant_loads": flag, "elide_static_masks": True}
        return lower(arrange, application, args, backend="triton", pipeline=pipeline(),
                     pass_options={PASS: options}).primary_source

    hoisted = emit(True)
    assert hoisted.index("tl.load(order +") < hoisted.index(" in range(") < hoisted.index("tl.load(x +")
    assert hoisted.count("tl.load(order +") == 1
    old = emit(False)
    assert old.index(" in range(") < old.index("tl.load(order +")
    with pytest.raises((ValueError, LoweringError), match="hoist_invariant_loads"):
        emit(1)


def _narrow_arrange(data, out):
    return data.tile((16, 64)), out.tile((16, 32))


def _halves(data, out):
    rows = data.offsets(0) & 15
    cols = data.offsets(1) & 63
    block = data.source[rows[:, None], cols[None, :]]
    left = ntl.narrow(block, 1, 0, 32)
    right = ntl.narrow(block, 1, 32, 32)
    out = left - right


def _narrow_args():
    return (Tensor(shape=(16, 64), dtype="float32"), Tensor(shape=(16, 32), dtype="float32"))


def test_indexed_narrow_split_preserves_order_and_rejects_misalignment():
    source = lower(_narrow_arrange, _halves, _narrow_args(), backend="triton", pipeline=pipeline()).primary_source
    assert source.count("tl.split(") == 2 * source.count("tl.store(") > 0
    assert "(16, 2, 32)" in source and "(0, 2, 1)" in source
    with pytest.raises((ValueError, LoweringError), match="narrow"):
        lower(_narrow_arrange, _halves, _narrow_args(), backend="triton")

    def misaligned(data, out):
        block = data.source[data.offsets(0)[:, None], data.offsets(1)[None, :]]
        out = ntl.narrow(block, 1, 1, 32)

    def dynamic(data, out):
        block = data.source[data.offsets(0)[:, None], data.offsets(1)[None, :]]
        out = ntl.narrow(block, 1, data.offsets(0), 32)

    def short(data, out):
        block = data.source[data.offsets(0)[:, None], data.offsets(1)[None, :]]
        out = ntl.narrow(block, 1, 0, 8)

    def boolean_axis(data, out):
        block = data.source[data.offsets(0)[:, None], data.offsets(1)[None, :]]
        out = ntl.narrow(block, True, 0, 32)

    for app in (misaligned, dynamic, short, boolean_axis):
        with pytest.raises(LoweringError, match="narrow"):
            lower(_narrow_arrange, app, _narrow_args(), backend="triton", pipeline=pipeline())


def test_indexed_narrow_rows():
    def arrange(data, out):
        return data.tile((32, 32)), out.tile((16, 32))

    def rows(data, out):
        r = data.offsets(0)
        c = data.offsets(1)
        block = data.source[r[:, None], c[None, :]]
        out = ntl.narrow(block, 0, 16, 16)

    args = (Tensor(shape=(32, 32), dtype="float32"), Tensor(shape=(16, 32), dtype="float32"))
    source = lower(arrange, rows, args, backend="triton", pipeline=pipeline()).primary_source
    assert "tl.split(" in source and "(2, 16, 32)" in source and "(1, 2, 0)" in source


@pytest.mark.parametrize("device", get_available_devices())
def test_indexed_narrow_column_values(device):
    kernel = make(_narrow_arrange, _halves, _narrow_args(), backend="triton",
                  pipeline=pipeline(), num_warps=1, num_stages=1, max_num_configs=1)
    data = torch.randn((16, 64), dtype=torch.float32, device=device)
    out = torch.empty((16, 32), dtype=data.dtype, device=device)
    kernel(data, out)
    assert torch.equal(out, data[:, :32] - data[:, 32:])


def _reshape_groups(data, out):
    block = data.source[data.offsets(0)[:, None], data.offsets(1)[None, :]]
    flat = ntl.reshape(block, (1024,))
    stripes = ntl.reshape(flat, (32, 32))
    out = ntl.narrow(stripes, 0, 0, 16)


def test_indexed_reshape_preserves_size_and_uses_local_values():
    source = lower(_narrow_arrange, _reshape_groups, _narrow_args(), backend="triton",
                   pipeline=pipeline()).primary_source
    assert "tl.reshape(" in source and "(1024,)" in source and "(32, 32)" in source
    def only_reshape(data, out):
        tile = data.source[data.offsets(0)[:, None], data.offsets(1)[None, :]]
        out = ntl.reshape(tile, (16, 64))

    def identity_tiles(data, out):
        return data.tile((16, 64)), out.tile((16, 64))

    with pytest.raises((ValueError, LoweringError), match="reshape"):
        lower(identity_tiles, only_reshape, (_narrow_args()[0], _narrow_args()[0]), backend="triton")

    def shorter(data, out):
        tile = data.source[data.offsets(0)[:, None], data.offsets(1)[None, :]]
        out = ntl.reshape(tile, (16, 32))

    def invalid(data, out):
        tile = data.source[data.offsets(0)[:, None], data.offsets(1)[None, :]]
        out = ntl.reshape(tile, (True, 1024))

    def inferred(data, out):
        tile = data.source[data.offsets(0)[:, None], data.offsets(1)[None, :]]
        out = ntl.reshape(tile, (data.offsets(1), 16))

    for fn in (shorter, invalid, inferred):
        with pytest.raises(LoweringError, match="reshape"):
            lower(_narrow_arrange, fn, _narrow_args(), backend="triton", pipeline=pipeline())


@pytest.mark.parametrize("device", get_available_devices())
def test_indexed_reshape_group_values(device):
    kernel = make(_narrow_arrange, _reshape_groups, _narrow_args(), backend="triton",
                  pipeline=pipeline(), num_warps=1, num_stages=1, max_num_configs=1)
    data = torch.arange(1024, device=device, dtype=torch.float32).reshape(16, 64)
    out = torch.empty((16, 32), dtype=data.dtype, device=device)
    kernel(data, out)
    assert torch.equal(out, data.reshape(32, 32)[:16])
