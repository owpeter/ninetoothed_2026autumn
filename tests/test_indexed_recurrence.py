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
