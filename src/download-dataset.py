import json
import tomllib
from dataclasses import dataclass
from functools import cached_property
from random import shuffle

import tree_sitter as ts
from datasets import load_dataset
from tqdm import tqdm
from tree_sitter import Query, QueryCursor
from tree_sitter_language_pack import (
    detect_language_from_extension,
    get_language,
    get_parser,
)
from utils.data import Cst


@dataclass
class SupportedLanguage:
    ts_language: ts.Language
    ts_parser: ts.Parser
    query: str

    @cached_property
    def query_cursor(self):
        q = Query(self.ts_language, f"{self.query} @functions")
        return QueryCursor(q)

    @classmethod
    def from_dict(cls, dict):
        name = dict.get("name")
        query = dict.get("queryString")

        if name is None:
            raise ValueError("Language name missing")

        if query is None:
            raise ValueError("Language query string missing")

        return cls(
            ts_language=get_language(name), ts_parser=get_parser(name), query=query
        )


CONFIG_PATH = "./configs/languages/supported_languages.toml"


def walk_tree(tree: ts.Node):
    cursor = tree.walk()
    visited_children = False

    while True:
        if not visited_children:
            yield cursor.node
            if not cursor.goto_first_child():
                visited_children = True
        elif cursor.goto_next_sibling():
            visited_children = False
        elif not cursor.goto_parent():
            break


def strip_comments(content: bytes, root: ts.Node):
    spans = []
    for node in walk_tree(root):
        if node.type.endswith("comment") or node.type in ["haddock"]:
            spans.append((node.start_byte, node.end_byte))

    stripped = bytearray(content)

    for start, end in sorted(spans, reverse=True):
        stripped[start:end] = b" "

    return stripped


def main():
    with open(CONFIG_PATH, "rb") as config_file:
        config = tomllib.load(config_file)

    supported_languages = {
        language.get("name"): SupportedLanguage.from_dict(language)
        for language in config.get("language", [])
    }

    ds = load_dataset(
        "bigcode/the-stack",
        streaming=True,
        split="train",
        data_files=config.get("dataFiles"),
    ).shuffle()

    function_count = {language: 0 for language in supported_languages}
    trees = []

    for sample in tqdm(ds):
        if all(
            count >= config.get("functionsPerLanguage")
            for count in function_count.values()
        ):
            print("Data collection complete, saving...")
            print(function_count)
            break

        detected_language = detect_language_from_extension(sample["ext"])

        if detected_language is None or not (
            language := supported_languages.get(detected_language)
        ):
            continue

        if function_count[detected_language] >= config.get("functionsPerLanguage"):
            continue

        content = bytes(sample["content"], "utf-8")

        tree = language.ts_parser.parse(content)
        stripped = strip_comments(content, tree)
        tree = language.ts_parser.parse(stripped)

        if not (
            functions := language.query_cursor.captures(tree.root_node).get("functions")
        ):
            continue

        parsed_functions = [
            Cst.from_parse_tree(
                detected_language,
                stripped[function.start_byte : function.end_byte],
                function,
            )
            for function in functions
        ]

        parsed_functions = list(
            filter(
                lambda function: (
                    len(function.leaves) >= config.get("minLeavesPerFunction")
                ),
                parsed_functions,
            )
        )

        shuffle(functions)
        parsed_functions = parsed_functions[: config.get("functionsPerFile")]
        function_count[detected_language] += len(parsed_functions)
        trees.extend(parsed_functions)

    with open("trees.new.json", "w") as file:
        json.dump([tree.to_dict() for tree in trees], file)


if __name__ == "__main__":
    main()
