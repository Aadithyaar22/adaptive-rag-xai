"""Switch the existing Space entry point to the synced index, preserving its UI."""
import ast
import re
import sys
from pathlib import Path


def migrate(space):
    app = space / "app.py"
    requirements = space / "requirements.txt"
    source = app.read_text()
    tree = ast.parse(source)
    builders = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "build_vectorstore"]
    if builders:
        initialization = '    build_vectorstore()\n'
        if len(builders) != 1 or source.count(initialization) != 1 or "import chromadb\n" not in source:
            raise ValueError("Unrecognized Space index initializer; review app.py before syncing")
        builder = builders[0]
        lines = source.splitlines(keepends=True)
        start = min([builder.lineno, *(decorator.lineno for decorator in builder.decorator_list)])
        del lines[start - 1:builder.end_lineno]
        source = "".join(lines).replace(initialization, "", 1)
        source = re.sub(
            r"^(?:import (?:json|chromadb)|from pathlib import Path|"
            r"from sentence_transformers import SentenceTransformer|"
            r"(?:CHROMA_DIR|DOCS_PATH|EMBED_MODEL|COLLECTION_NAME|BATCH_SIZE) = .*?)\n",
            "", source, flags=re.MULTILINE,
        )
        source = source.replace("Groq · ChromaDB", "Groq · SQLite")
    if "chromadb" in source or "build_vectorstore(" in source:
        raise ValueError("Unexpected legacy Chroma references in the Space entry point")
    ast.parse(source)
    dependencies = requirements.read_text().splitlines(keepends=True)
    dependencies = [line for line in dependencies if not re.match(r"\s*chromadb\b", line, re.IGNORECASE)]
    if not any(re.match(r"\s*numpy\b", line, re.IGNORECASE) for line in dependencies):
        dependencies = ["".join(dependencies).rstrip() + "\nnumpy\n"]
    app.write_text(source)
    requirements.write_text("".join(dependencies))


if __name__ == "__main__":
    migrate(Path(sys.argv[1]))
