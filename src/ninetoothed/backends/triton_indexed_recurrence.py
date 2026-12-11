"""Opt-in vector blocks for bounded, explicitly indexed recurrence graphs.

An arranged terminal output defines the program grid. Other tensor accesses
must name source coordinates explicitly; intermediate arrays have bounded
static shapes. This leaves the existing inferred reduction schedules intact.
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
        saw_loop = False

        def bounded(value):
            if value.type.kind != "tensor":
                return
            try:
                shape = tuple(int(str(d)) for d in value.type.shape)
            except ValueError as exc:
                raise ValueError("Indexed recurrence needs static intermediate shapes.") from exc
            if len(shape) > 2 or any(d < 1 or d & (d - 1) for d in shape) or prod(shape) > 4096:
                raise ValueError("Indexed recurrence intermediate exceeds its block budget.")

        def walk(region):
            nonlocal saw_loop
            for arg in region.args:
                bounded(arg)
                values[arg.name] = arg
            for op in region.operations:
                saw_loop |= op.opcode == "scf.for"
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
        if not saw_loop or values[terminal.operands[0]].type.shape != values[anchor].type.shape:
            raise ValueError("Indexed recurrence needs a loop and a matching terminal tile.")
        schedule = dict(program.metadata.get("schedule", {}))
        schedule["indexed_recurrence"] = {"enabled": True, "anchor": anchor}
        return replace(program, metadata=dict(program.metadata) | {"schedule": schedule})
