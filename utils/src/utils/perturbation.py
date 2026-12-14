import copy

from utils.data import Cst, CstNode

__all__ = ["swap_subtrees"]


def swap_subtrees(cst: Cst, node1: CstNode, node2: CstNode) -> Cst:
    """
    Returns a new Cst where the subtrees rooted at `node1` and `node2` have
    swapped places, both in the tree and in the source text.

    Neither node may be an ancestor of the other. `cst` is not modified.
    """
    # Call the node that comes first in the source `a`, and the other `b`
    a, b = sorted([node1, node2], key=lambda node: node.start)

    def subtree(node: CstNode) -> set[int]:
        """IDs of `node` and all of its descendants"""
        ids, stack = set(), [node.id]
        while stack:
            node_id = stack.pop()
            ids.add(node_id)
            stack.extend(cst.nodes[node_id].children)
        return ids

    in_a, in_b = subtree(a), subtree(b)
    if a.id in in_b or b.id in in_a:
        raise ValueError("One node is an ancestor of the other")

    # 1. Swap the text. Offsets are in bytes, measured from the start of the
    #    original file, so convert them to positions within this fragment.
    source = cst.source.encode("utf-8")
    offset = cst.root_node.start
    a_start, a_end = a.start - offset, a.end - offset
    b_start, b_end = b.start - offset, b.end - offset

    new_source = (
        source[:a_start]  # before a
        + source[b_start:b_end]  # b's text, moved to where a was
        + source[a_end:b_start]  # the text between them
        + source[a_start:a_end]  # a's text, moved to where b was
        + source[b_end:]  # after b
    )

    # 2. Shift every node's offsets to match the new text
    len_a, len_b = a.end - a.start, b.end - b.start

    def move(pos: int, node_id: int) -> int:
        if node_id in in_a:  # a moved to the end of b's old position
            return pos + (b.end - a.end)
        if node_id in in_b:  # b moved to a's old start
            return pos + (a.start - b.start)
        if a.end <= pos <= b.start:  # text between a and b
            return pos + (len_b - len_a)
        return pos  # text before a or after b

    nodes = copy.deepcopy([node.to_dict() for node in cst.nodes])
    for node in nodes:
        node["start"] = move(node["start"], node["id"])
        node["end"] = move(node["end"], node["id"])

    # 3. Swap the positions of a and b in the tree
    a_siblings = nodes[a.parent]["children"]
    b_siblings = nodes[b.parent]["children"]
    a_index, b_index = a_siblings.index(a.id), b_siblings.index(b.id)
    a_siblings[a_index], b_siblings[b_index] = b.id, a.id
    nodes[a.id]["parent"], nodes[b.id]["parent"] = b.parent, a.parent

    # 4. Renumber the nodes in preorder, so IDs follow the order of the text
    #    again (`Cst.lca` and `Cst.leaves` rely on this)
    preorder, stack = [], [cst.root_node.id]
    while stack:
        node_id = stack.pop()
        preorder.append(node_id)
        stack.extend(reversed(nodes[node_id]["children"]))

    new_id = {old_id: i for i, old_id in enumerate(preorder)}

    renumbered = []
    for old_id in preorder:
        node = nodes[old_id]
        parent = node["parent"]
        renumbered.append(
            {
                **node,
                "id": new_id[old_id],
                "parent": None if parent is None else new_id[parent],
                "children": [new_id[child] for child in node["children"]],
            }
        )

    # 5. Build a fresh Cst, so no cached properties are carried over
    return Cst.from_dict(
        {
            "language": cst.language,
            "source": new_source.decode("utf-8"),
            "nodes": renumbered,
        }
    )
