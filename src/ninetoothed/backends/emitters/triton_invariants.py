"""Move fixed gathers out of nonempty, read-only indexed Triton loops."""

import ast

from .triton_bounds import _interval, _triton


def _reads(expr):
    return {n.id for n in ast.walk(expr) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}


def _hoist(loop, known):
    # Only straight-line assignments emitted for an indexed recurrence.
    # Never speculate across a branch or a potentially empty iteration space.
    if (not isinstance(loop.target, ast.Name) or loop.orelse or not isinstance(loop.iter, ast.Call)
            or len(loop.iter.args) != 3 or loop.iter.keywords
            or not (_triton(loop.iter, "static_range") or
                    (isinstance(loop.iter.func, ast.Name) and loop.iter.func.id == "range"))):
        return []
    if not all(isinstance(s, ast.Assign) and len(s.targets) == 1 and isinstance(s.targets[0], ast.Name)
               for s in loop.body):
        return []
    assigned = [s.targets[0].id for s in loop.body]
    local = set(assigned)
    index = loop.target.id
    if len(local) != len(assigned) or index in local or local & _reads(loop.iter):
        return []
    start, end, step = [_interval(v, known) for v in loop.iter.args]
    if (not start or not end or step != (1, 1) or start[0] != start[1] or end[0] != end[1]
            or end[0] - start[0] < 2):
        return []

    invariant, move, observed = set(), set(), set()
    dependencies = {}
    for name, stmt in zip(assigned, loop.body):
        # A volatile read, opaque call or store invalidates the whole loop,
        # even when the pointer expressions look unrelated.
        gather = False
        for node in ast.walk(stmt.value):
            if isinstance(node, ast.Call):
                if _triton(node, "load"):
                    if len(node.args) != 1 or any(k.arg not in ("mask", "other") for k in node.keywords):
                        return []
                    gather = True
                elif not any(_triton(node, f) for f in ("program_id", "arange", "dot")):
                    return []
            if isinstance(node, (ast.Lambda, ast.NamedExpr, ast.comprehension, ast.Yield, ast.Await)):
                return []
        reads = _reads(stmt.value)
        # Names read before their assignment include loop carries.
        # A value derived from the induction variable is never invariant.
        observed.update(reads)
        if name in observed or index in reads or not (reads & local) <= invariant:
            continue
        invariant.add(name)
        dependencies[name] = reads & local
        if gather:
            move.add(name)
    if not move:
        return []
    # Include only the inputs of hoistable reads. Avoid extending live
    # ranges of unrelated tiles, in particular tensor-core accumulators.
    for name in reversed(assigned):
        if name in move:
            move.update(dependencies[name])
    if move == local:
        return []
    selected = [s for s in loop.body if s.targets[0].id in move]
    loop.body = [s for s in loop.body if s.targets[0].id not in move]
    return selected


def _visit(block, known):
    changed = False
    out = []
    for stmt in block:
        if isinstance(stmt, ast.If):
            changed |= _visit(stmt.body, dict(known))
            changed |= _visit(stmt.orelse, dict(known))
        if isinstance(stmt, ast.For):
            moved = _hoist(stmt, known)
            changed |= bool(moved)
            out.extend(moved)
            for binding in moved:
                known.pop(binding.targets[0].id, None)
        out.append(stmt)
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
            known[stmt.targets[0].id] = _interval(stmt.value, known)
        else:
            for item in ast.walk(stmt):
                if isinstance(item, ast.Name) and isinstance(item.ctx, ast.Store):
                    known.pop(item.id, None)
    block[:] = out
    return changed


def hoist_invariant_loads(body):
    """Keep masks and the enclosing branch intact, moving only fixed gathers."""
    try:
        tree = ast.parse(body)
    except (SyntaxError, RecursionError, ValueError):
        return body
    return ast.unparse(tree) if _visit(tree.body, {}) else body
