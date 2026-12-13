"""Opt-in vector blocks for bounded, explicitly indexed recurrence graphs.

An arranged terminal output defines the program grid. Other tensor accesses
must name source coordinates explicitly; intermediate arrays have bounded
static shapes. ``pass_options`` may explicitly raise ``max_block_elements``
from 4096 up to a hard limit of 65536 for larger tensor-core tiles.
Three-dimensional gather / reduction tiles require an explicit
``max_block_rank=3``. The element budget still applies to every intermediate.
Small literal loops can opt into Triton unrolling with static_loop_limit.
The optional fuse_dot_accumulator contracts a single-use block dot plus
its FP32 carry. This changes floating-point rounding and defaults to off.
Set elide_static_masks to prove full tiles. Dynamic launches only use
local bounds that do not rely on the grid size. Enable hoist_invariant_loads
to lift repeated gathers out of nonempty read-only loops.
"""
from collections import Counter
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
        unknown = options.keys() - {"max_block_elements", "max_block_rank", "static_loop_limit",
                                    "fuse_dot_accumulator", "elide_static_masks", "hoist_invariant_loads"}
        if unknown:
            raise ValueError(f"Unknown indexed recurrence options: {sorted(unknown)}.")
        max_block_elements = options.get("max_block_elements", 4096)
        if (isinstance(max_block_elements, bool) or not isinstance(max_block_elements, int)
                or not 1 <= max_block_elements <= 65536):
            raise ValueError("Indexed recurrence max_block_elements must be an integer in [1, 65536].")
        static_loop_limit = options.get("static_loop_limit", 0)
        if type(static_loop_limit) is not int or not 0 <= static_loop_limit <= 16:
            raise ValueError("Indexed recurrence static_loop_limit must be an integer in [0, 16].")
        fuse_dot = options.get("fuse_dot_accumulator", False)
        if type(fuse_dot) is not bool:
            raise ValueError("Indexed recurrence fuse_dot_accumulator must be a boolean.")
        elide_masks = options.get("elide_static_masks", False)
        if type(elide_masks) is not bool:
            raise ValueError("Indexed recurrence elide_static_masks must be a boolean.")
        hoist = options.get("hoist_invariant_loads", False)
        if type(hoist) is not bool:
            raise ValueError("Indexed recurrence hoist_invariant_loads must be a boolean.")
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

        uses = Counter()
        candidates = {}

        def walk(region, loop=False):
            for arg in region.args:
                bounded(arg)
                values[arg.name] = arg
            previous = None
            for op in region.operations:
                if fuse_dot:
                    uses.update(op.operands)
                    # Adjacent operations in one loop body. Never move a load
                    # across stores, reuse an intermediate, or fold a cast.
                    if (loop and op.opcode == "arith.add" and len(op.operands) == 2
                            and previous is not None and previous.opcode == "linalg.dot"
                            and len(previous.results) == 1 and len(previous.operands) == 2
                            and len(op.results) == 1 and op.operands[1] == previous.results[0].name
                            and all(len(values[n].type.shape) == 2 for n in previous.operands)
                            and any(arg.name == op.operands[0] for arg in region.args)):
                        acc = values[op.operands[0]].type
                        product = previous.results[0].type
                        if (acc.dtype == "float32" and len(acc.shape) == 2 and product.shape == acc.shape
                                and op.results[0].type.shape == acc.shape):
                            candidates[op.results[0].name] = op.operands[1]
                    previous = op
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
                    walk(child, op.opcode == "scf.for")

        walk(block)
        bounded(values[anchor])
        if values[terminal.operands[0]].type.shape != values[anchor].type.shape:
            raise ValueError("Indexed recurrence needs a matching terminal tile.")
        schedule = dict(program.metadata.get("schedule", {}))
        schedule["indexed_recurrence"] = {"enabled": True, "anchor": anchor, "max_block_elements": max_block_elements}
        fused = tuple(name for name, dot in candidates.items() if uses[dot] == 1)
        if fused:
            schedule["indexed_recurrence"]["dot_accumulators"] = fused
        if hoist:
            schedule["indexed_recurrence"]["hoist_invariant_loads"] = True
        if elide_masks:
            schedule["indexed_recurrence"]["elide_static_masks"] = True
        if static_loop_limit:
            schedule["indexed_recurrence"]["static_loop_limit"] = static_loop_limit
        if max_block_rank != 2:
            schedule["indexed_recurrence"]["max_block_rank"] = max_block_rank
        return replace(program, metadata=dict(program.metadata) | {"schedule": schedule})
