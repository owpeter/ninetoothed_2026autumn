"""Opt-in vector blocks for bounded, explicitly indexed recurrence graphs.

An arranged terminal output defines the program grid. Other tensor accesses
must name source coordinates explicitly; intermediate arrays have bounded
static shapes. ``pass_options`` may explicitly raise ``max_block_elements``
from 4096 up to a hard limit of 65536 for larger tensor-core tiles.
Three-dimensional gather / reduction tiles require an explicit
``max_block_rank=3``. The element budget still applies to every intermediate.
This leaves the existing inferred reduction schedules intact.
"""
from dataclasses import replace
from math import prod

from ninetoothed.backends.core import Target
from ninetoothed.compiler.passes import LANGUAGE_SPECIFIC, Pass


class TritonIndexedRecurrence(Pass):
    name = "ssa.triton.indexed_recurrence"
    category = LANGUAGE_SPECIFIC
    phase = "optimization"
    supported_backends = (Target.TRITON,)
    default_enabled = False

    def run(self, program, context):
        options = dict(context.pass_options.get(self.name, {}))
        unknown = options.keys() - {"max_block_elements", "max_block_rank"}
        if unknown:
            raise ValueError(f"Unknown indexed recurrence options: {sorted(unknown)}.")
        max_block_elements = options.get("max_block_elements", 4096)
        if (isinstance(max_block_elements, bool) or not isinstance(max_block_elements, int)
                or not 1 <= max_block_elements <= 65536):
            raise ValueError("Indexed recurrence max_block_elements must be an integer in [1, 65536].")
        max_block_rank = options.get("max_block_rank", 2)
        if type(max_block_rank) is not int or max_block_rank not in (2, 3):
            raise ValueError("Indexed recurrence max_block_rank must be 2 or 3.")
        if context.resolved_target.backend != Target.TRITON:
            raise ValueError("Indexed recurrence requires Triton.")
        if len(program.blocks) != 1:
            raise ValueError("Indexed recurrence requires one entry block.")
        block = program.blocks[0]
        terminal = block.operations[-1]
        if terminal.opcode != "mem.store" or len(terminal.operands) != 2 or (
            set(terminal.attrs) - {"target", "target_shape"}
        ):
            raise ValueError("Indexed recurrence requires a terminal whole-output store.")
        anchor = terminal.operands[1]
        tensors = {t.name: t for t in context.tensors}
        tensor = tensors.get(anchor)
        if tensor is None or tensor.layout is None or len(tensor.layout.levels) != 1:
            raise ValueError("Indexed recurrence requires a single-level output tile.")
        values = {v.name: v for v in program.inputs}
        tensor_inputs = {v.name for v in program.inputs if v.type.kind == "tensor"}

        def bounded(value):
            if value.type.kind != "tensor":
                return
            try:
                shape = tuple(int(str(d)) for d in value.type.shape)
            except ValueError as exc:
                raise ValueError("Indexed recurrence needs static intermediate shapes.") from exc
            if len(shape) > max_block_rank or any(d < 1 or d & (d - 1) for d in shape) or prod(shape) > max_block_elements:
                raise ValueError("Indexed recurrence intermediate exceeds its block budget.")

        def walk(region):
            for arg in region.args:
                bounded(arg)
                values[arg.name] = arg
            for op in region.operations:
                if op.opcode == "mem.store" and op is not terminal:
                    if not op.attrs.get("source") or not op.attrs.get("indices"):
                        raise ValueError("Secondary writes require explicit source indices.")
                for operand in op.operands:
                    if operand not in tensor_inputs:
                        continue
                    if op.opcode in {"index.offset", "shape.dim", "dtype.of", "mem.store"}:
                        continue
                    if op.opcode == "tensor.extract" and op.attrs.get("source"):
                        continue
                    raise ValueError("Recurrence inputs require explicit source coordinates.")
                for result in op.results:
                    bounded(result)
                    values[result.name] = result
                for child in op.regions:
                    walk(child)

        walk(block)
        bounded(values[anchor])
        if values[terminal.operands[0]].type.shape != values[anchor].type.shape:
            raise ValueError("Indexed recurrence needs a matching terminal tile.")
        schedule = dict(program.metadata.get("schedule", {}))
        schedule["indexed_recurrence"] = {"enabled": True, "anchor": anchor, "max_block_elements": max_block_elements}
        if max_block_rank != 2:
            schedule["indexed_recurrence"]["max_block_rank"] = max_block_rank
        return replace(program, metadata=dict(program.metadata) | {"schedule": schedule})
