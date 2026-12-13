"""Conservative interval proofs for static Triton source loads.

Used only on emitted, explicitly indexed blocks. Local facts can be
independent of the launch size. Unknown values, casts, negative operands and possible int32 overflow keep
their masks. Never use the padded tile extent as the source tensor size.
"""

import ast


_MAX = (1 << 31) - 1


def _triton(call, name):
    return (isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute)
            and call.func.attr == name and isinstance(call.func.value, ast.Name)
            and call.func.value.id == "tl")


def _interval(node, known):
    if isinstance(node, ast.Constant) and type(node.value) is int and 0 <= node.value <= _MAX:
        return node.value, node.value
    if isinstance(node, ast.Name):
        return known.get(node.id)
    if isinstance(node, ast.Subscript):
        # Only insertion of broadcast axes or a full slice is accepted.
        items = node.slice.elts if isinstance(node.slice, ast.Tuple) else [node.slice]
        if all((isinstance(s, ast.Constant) and s.value is None)
               or (isinstance(s, ast.Slice) and s.lower is s.upper is s.step is None)
               for s in items):
            return _interval(node.value, known)
    # A single-axis reduction selects a value from its input. Do not
    # infer ranges for the optional index result or other variants.
    if ((_triton(node, "min") or _triton(node, "max"))
            and len(node.args) == 1 and len(node.keywords) == 1
            and node.keywords[0].arg == "axis"
            and _interval(node.keywords[0].value, known) == (0, 0)):
        return _interval(node.args[0], known)
    if isinstance(node, ast.Call) and not node.keywords:
        if (_triton(node, "program_id") and len(node.args) == 1
                and _interval(node.args[0], known) == (0, 0)):
            return known.get(None)
        if _triton(node, "arange") and len(node.args) == 2:
            low, high = [_interval(a, known) for a in node.args]
            if low and high and low[0] < high[1]:
                return low[0], high[1] - 1
    if not isinstance(node, ast.BinOp):
        return None
    lhs = _interval(node.left, known)
    rhs = _interval(node.right, known)
    if isinstance(node.op, ast.BitAnd):
        # The mask can be a separate SSA binding. A constant operand
        # bounds the result even if the other side is a signed lane.
        for operand in (lhs, rhs):
            if operand and operand[0] == operand[1] and 0 <= operand[0] <= _MAX:
                return 0, operand[0]
    if lhs is None or rhs is None:
        return None
    a, b = lhs
    c, d = rhs
    if isinstance(node.op, ast.Add):
        lo, hi = a + c, b + d
    elif isinstance(node.op, ast.Sub):
        lo, hi = a - d, b - c
    elif isinstance(node.op, ast.Mult):
        lo, hi = a * c, b * d
    elif isinstance(node.op, ast.FloorDiv) and c > 0:
        lo, hi = a // d, b // c
    elif isinstance(node.op, ast.Mod) and c > 0:
        lo, hi = 0, min(b, d - 1)
    else:
        return None
    return (lo, hi) if 0 <= lo <= hi <= _MAX else None


def _true(node, known):
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitAnd):
        return _true(node.left, known) and _true(node.right, known)
    if not isinstance(node, ast.Compare) or len(node.ops) != 1:
        return False
    lhs = _interval(node.left, known)
    rhs = _interval(node.comparators[0], known)
    if not lhs or not rhs:
        return False
    return ((isinstance(node.ops[0], ast.GtE) and lhs[0] >= rhs[1])
            or (isinstance(node.ops[0], ast.Lt) and lhs[1] < rhs[0]))


def _rewrite(statements, known):
    changed = False
    for stmt in statements:
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
            for call in ast.walk(stmt.value):
                if not _triton(call, "load") or len(call.args) != 1:
                    continue
                guard = next((k.value for k in call.keywords if k.arg == "mask"), None)
                if guard is not None and _true(guard, known):
                    call.keywords = [k for k in call.keywords if k.arg not in ("mask", "other")]
                    changed = True
            known[stmt.targets[0].id] = _interval(stmt.value, known)
            continue

        if isinstance(stmt, ast.If):
            # Contiguous and strided dispatch paths have independent SSA
            # locals. Do not infer a predicate from either branch condition.
            changed |= _rewrite(stmt.body, dict(known))
            changed |= _rewrite(stmt.orelse, dict(known))

        # No facts for loop-carried names or values written conditionally.
        for name in ast.walk(stmt):
            if isinstance(name, ast.Name) and isinstance(name.ctx, ast.Store):
                known.pop(name.id, None)
        if (isinstance(stmt, ast.For) and isinstance(stmt.target, ast.Name)
                and isinstance(stmt.iter, ast.Call) and not stmt.iter.keywords
                and len(stmt.iter.args) == 3):
            static = _triton(stmt.iter, "static_range")
            ordinary = isinstance(stmt.iter.func, ast.Name) and stmt.iter.func.id == "range"
            if not (static or ordinary):
                continue
            start, stop, step = [_interval(a, known) for a in stmt.iter.args]
            # Normal Triton loops do not require unrolling. Only prove
            # unit increments and exact nonnegative compile-time bounds.
            if ordinary and (step != (1, 1) or not start or not stop
                             or start[0] != start[1] or stop[0] != stop[1]):
                continue
            if start and stop and step and step[0] > 0 and start[0] < stop[1]:
                nested = dict(known)
                nested[stmt.target.id] = (start[0], stop[1] - 1)
                changed |= _rewrite(stmt.body, nested)
    return changed


def elide_static_load_masks(body, grid_total):
    """Simplify proven full-tile loads. Stores and uncertain loads stay guarded."""
    try:
        size = _interval(ast.parse(str(grid_total), mode="eval").body, {})
        tree = ast.parse(body)
    except (SyntaxError, ValueError, RecursionError):
        return body
    # A dynamic launch gives no useful bound for program_id. Fixed
    # feature lanes and bounded bit selections still admit local proofs.
    known = {None: (0, size[0] - 1)} if size and size[0] == size[1] and size[0] > 0 else {}
    if _rewrite(tree.body, known):
        return ast.unparse(tree)
    return body
