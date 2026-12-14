from dataclasses import dataclass
from functools import cached_property
from typing import Self

import numpy as np
from tree_sitter import Node

__all__ = ["NEWICK_LUT", "Cst", "CstNode"]

NEWICK_LUT = {
    "(": "<OpenParen>",
    ")": "<CloseParen>",
    "[": "<OpenSquare>",
    "]": "<CloseSquare>",
    "'": "<SingleQuote>",
    ":": "<Colon>",
    ";": "<SemiColon>",
    ",": "<Comma>",
    "_": "<Underscore>",
    "\t": "<Tab>",
    "\n": "<Newline>",
    "\r": "<Return>",
}


def preorder_traversal(tree):
    cursor = tree.walk()

    nodes: dict = {}
    next_id = 0
    path = []

    root_id = next_id
    next_id += 1
    nodes[root_id] = {"parent": None, "children": [], "node": cursor.node}

    path.append(root_id)

    while True:
        current_id = path[-1]

        if cursor.goto_first_child():
            child_id = next_id
            next_id += 1
            nodes[current_id]["children"].append(child_id)
            nodes[child_id] = {
                "parent": current_id,
                "children": [],
                "node": cursor.node,
            }
            path.append(child_id)
            continue

        while True:
            if len(path) == 1:
                return nodes

            if cursor.goto_next_sibling():
                path.pop()
                sibling_id = next_id
                next_id += 1
                parent_id = path[-1]
                nodes[parent_id]["children"].append(sibling_id)
                nodes[sibling_id] = {
                    "parent": parent_id,
                    "children": [],
                    "node": cursor.node,
                }
                path.append(sibling_id)
                break

            cursor.goto_parent()
            path.pop()


@dataclass
class CstNode:
    text: str | None
    id: int
    parent: int | None
    children: list[int]
    start: int
    end: int

    @classmethod
    def from_dict(cls, dict) -> Self:
        return cls(
            text=dict["text"],
            id=dict["id"],
            parent=dict["parent"],
            children=dict["children"],
            start=dict["start"],
            end=dict["end"],
        )

    def to_dict(self) -> dict:
        return {
            "text": self.text,
            "id": self.id,
            "parent": self.parent,
            "children": self.children,
            "start": self.start,
            "end": self.end,
        }

    def is_leaf(self) -> bool:
        return self.children == []

    def is_root(self) -> bool:
        return self.parent is None


class Cst:
    nodes: list[CstNode]
    source: str
    language: str

    def __init__(self, nodes, source, language):
        self.nodes = [None] * len(nodes)  # ty: ignore[invalid-assignment]
        self.source = source.decode("utf-8")
        self.language = language

        for id, node in nodes.items():
            start, end = node["node"].byte_range

            self.nodes[id] = CstNode(
                id=id,
                parent=node["parent"],
                children=node["children"],
                text=node["node"].text.decode("utf-8")
                if node["children"] == []
                else None,
                start=start,
                end=end,
            )

    @classmethod
    def from_parse_tree(cls, language: str, source: bytes, parse_tree: Node) -> Self:
        nodes = preorder_traversal(parse_tree)

        return cls(language=language, nodes=nodes, source=source)

    @classmethod
    def from_dict(cls, dict) -> Self:
        tmp = cls(
            language=dict["language"], source=bytes(dict["source"], "utf-8"), nodes={}
        )

        tmp.nodes = [CstNode.from_dict(node) for node in dict["nodes"]]
        return tmp

    def to_dict(self):
        return {
            "language": self.language,
            "source": self.source,
            "nodes": [node.to_dict() for node in self.nodes],
        }

    def to_newick(self) -> str:
        rendered: dict[int, str] = {}
        stack = [(self.root_node.id, False)]

        while stack:
            nid, children_done = stack.pop()
            node = self.nodes[nid]

            if node.is_leaf():
                rendered[nid] = NEWICK_LUT.get(node.text, node.text)  # ty: ignore[invalid-assignment]
            elif children_done:
                inner = ",".join(rendered.pop(c) for c in node.children)
                rendered[nid] = f"({inner})"
            else:
                stack.append((nid, True))
                stack.extend((c, False) for c in node.children)

        return rendered[self.root_node.id] + ";"

    def __path_to_root(self, node: CstNode) -> list[int]:
        """
        Finds the path from `node` to the root of the tree

        Returns a list of node IDs
        """
        path = [node.id]

        while node.parent is not None:
            node = self.nodes[node.parent]
            path.append(node.id)

        return path

    def __compute_depth(self, node: CstNode):
        """
        Computes the depth of `node` within the tree
        """
        return len(self.__path_to_root(node)) - 1

    def lca(
        self, node1: CstNode, node2: CstNode, return_idx: bool = False
    ) -> CstNode | int:
        lca_idx = max(set(self.__path_to_root(node1)) & set(self.__path_to_root(node2)))

        if return_idx:
            return lca_idx
        else:
            return self.nodes[lca_idx]

    def __compute_distance(self, source: CstNode, target: CstNode):
        """
        Computes the length of the path between the source and target nodes
        """
        lca_idx = self.lca(source, target, return_idx=True)
        lca_depth = self.depth[lca_idx]
        return self.depth[source.id] + self.depth[target.id] - 2 * lca_depth

    @cached_property
    def root_node(self) -> CstNode:
        potential_root_nodes = [node for node in self.nodes if node.is_root()]

        assert len(potential_root_nodes) > 0, (
            "Expected exactly one root node, found none"
        )
        assert len(potential_root_nodes) < 2, (
            "Expected exactly one root node, found multiple"
        )

        return potential_root_nodes[0]

    @cached_property
    def leaf_indicies(self) -> np.ndarray:
        return np.array([node.id for node in self.nodes if node.is_leaf()])

    @cached_property
    def leaves(self) -> list[CstNode]:
        """
        A list of all leaf nodes
        """
        return [self.nodes[leaf_id] for leaf_id in self.leaf_indicies]

    @cached_property
    def leaf_char_spans(self) -> list[tuple[int, int]]:
        """
        (start, end) character offsets of each leaf within `self.source`
        """
        # Node offsets are bytes, measured from the start of the original file
        # rather than from the start of this fragment.
        offset = self.root_node.start

        byte_to_char = []
        for char_index, char in enumerate(self.source):
            byte_to_char.extend([char_index] * len(char.encode("utf-8")))
        byte_to_char.append(len(self.source))

        return [
            (byte_to_char[leaf.start - offset], byte_to_char[leaf.end - offset])
            for leaf in self.leaves
        ]

    @cached_property
    def leaf_chunks(self) -> list[str]:
        """
        The source split at the end of each leaf: chunk `i` is the whitespace
        before leaf `i` followed by the text of leaf `i`
        """
        chunks = []
        previous_end = 0
        for _, end in self.leaf_char_spans:
            chunks.append(self.source[previous_end:end])
            previous_end = end
        return chunks

    @cached_property
    def num_leaves(self) -> int:
        """
        Number of leaves in the tree
        """
        return len(self.leaf_indicies)

    @cached_property
    def distance(self) -> np.ndarray:
        """
        A symmetrical NxN matrix containing the path distance between nodes `i` and `j`
        """
        distance_matrix = np.zeros((self.num_leaves, self.num_leaves), dtype=np.uint)

        for i, leaf_i in enumerate(self.leaves):
            for j, leaf_j in enumerate(self.leaves):
                distance_matrix[i, j] = distance_matrix[j, i] = self.__compute_distance(
                    leaf_i, leaf_j
                )

        return distance_matrix

    @cached_property
    def depth(self) -> np.ndarray:
        """
        A list storing the depth of each node
        """
        return np.array([self.__compute_depth(node) for node in self.nodes])
