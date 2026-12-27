from pathlib import Path


def load_documents(directory: str) -> list[dict[str, str]]:
    documents = []

    for file_path in Path(directory).glob("*.md"):
        documents.append(
            {
                "name": file_path.name,
                "content": file_path.read_text(encoding="utf-8"),
            }
        )

    return documents
