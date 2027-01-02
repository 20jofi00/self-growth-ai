from pathlib import Path


def load_documents(directory: str) -> list[dict[str, str]]:
    documents = []

    for file_path in Path(directory).iterdir():
        if file_path.suffix.lower() != ".md" or not file_path.is_file():
            continue
        documents.append(
            {
                "name": file_path.name,
                "content": file_path.read_text(encoding="utf-8"),
            }
        )

    return documents
