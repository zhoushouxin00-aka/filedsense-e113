"""Add profiling scopes to loaded methods from the pinned FieldSense source."""
import ast
import inspect
import textwrap


def named_range(statements, name):
    node = ast.parse("with _fieldsense_detail_range(None):\n    pass").body[0]
    node.items[0].context_expr.args = [ast.Constant(name) if isinstance(name, str) else name]
    node.body = statements
    return ast.copy_location(node, statements[0])


def rewrite(method, transform, range_factory):
    lines, first = inspect.getsourcelines(method)
    tree = ast.parse(textwrap.dedent("".join(lines)))
    transform(tree.body[0])
    ast.fix_missing_locations(tree)
    ast.increment_lineno(tree, first - 1)
    namespace = dict(method.__globals__, _fieldsense_detail_range=range_factory)
    exec(compile(tree, inspect.getsourcefile(method), "exec"), namespace)
    return namespace[method.__name__]


def processor_forward(fn):
    loops = [node for node in fn.body if isinstance(node, ast.For)]
    if len(loops) != 1:
        raise ValueError("The pinned processor should have a single top-level macro loop")
    macro = loops[0]
    baseline, geometry, operations, final_mask = macro.body
    if ast.unparse(geometry.targets[0]) != "e" or not isinstance(operations, ast.For):
        raise ValueError("The pinned geometry reinjection and operation loop have changed")
    condition = geometry.value.test
    true_branch = ast.copy_location(ast.Assign(targets=geometry.targets, value=geometry.value.body), geometry)
    false_branch = ast.copy_location(ast.Assign(targets=geometry.targets, value=geometry.value.orelse), geometry)
    profiled_geometry = ast.copy_location(
        ast.If(test=condition, body=[named_range([true_branch], "edge_geometry_reinjection")], orelse=[false_branch]),
        geometry,
    )
    dispatch, = operations.body
    ffn_branch, = dispatch.orelse
    ffn_branch.orelse = [named_range(ffn_branch.orelse, "reverse_fusion")]
    macro.body = [named_range(
        [baseline, profiled_geometry, operations, named_range([final_mask], "block_output_mask")],
        ast.parse('f"block-{i + 1}"', mode="eval").body,
    )]
    setup = next(node for node in fn.body if isinstance(node, ast.Assign)
                 and ast.unparse(node.targets[0]) == "(z, initial)")
    index = fn.body.index(setup)
    fn.body[index:index + 1] = [named_range([setup], "processor_input_projection")]


def attention_forward(fn):
    loop, = [node for node in fn.body if isinstance(node, ast.For)]
    shape, packed, tokens, attention, *gather = loop.body
    if ast.unparse(tokens.targets[0]) != "tokens" or ast.unparse(attention.targets[0]) != "out":
        raise ValueError("The pinned attention token pack and delta call have changed")
    loop.body = [
        named_range([shape, packed, tokens], "edge_token_pack"),
        named_range([attention], "attention_delta"),
        named_range(gather, "attention_unpack"),
    ]
    index = fn.body.index(loop) + 1
    fn.body[index:] = [named_range(fn.body[index:], "attention_output_scatter")]


def install(recipe, range_factory):
    for owner, transform in (
        (recipe.LocalRecipeProcessor, processor_forward),
        (recipe.LocalAttention, attention_forward),
    ):
        owner.forward = rewrite(owner.forward, transform, range_factory)
