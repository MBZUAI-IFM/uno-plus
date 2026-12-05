from pathlib import Path
import json
import numpy as np


def get_index_path(path: Path) -> Path:
    assert path.is_file()
    return Path(f"{path}.index.npy")


def build_chunk_index(path: Path, content_key: str, overwrite: bool) -> None:
    """
    Build an index for a chunk (.jsonl file)

    A stored index is an array of shape (2, n_documents), where columns correspond to:
    - the size of the document entries (in bytes)
    - the size of the document contents (in chars)

    Note that one document corresponds to one column (and not a row).
    """
    assert path.exists() and path.suffix == ".jsonl", path
    index_path = get_index_path(path)
    if index_path.exists():
        if overwrite:
            print(f"Index for {path} already exists. Overwriting ...")
        else:
            print(f"Index for {path} already exists. Nothing to do.")
            return
    print(f"Building index for {path} ...")
    index = []
    MAX_SIZE = (1 << 32) - 1  # be sure we
    with path.open("r", encoding="utf-8") as fp:
        for line in fp:
            size = len(line.encode("utf-8"))
            entry = json.loads(line)
            content_size = len(entry[content_key])
            assert size <= MAX_SIZE
            index.append((size, content_size))
    index_arr = np.array(index, dtype=np.uint32)
    index_arr = np.ascontiguousarray(index_arr.transpose())
    print(
        f"Found {len(index)} lines in {path} ({int(index_arr[1].sum())} chars) -- "
        f"Exporting to {index_path} ..."
    )
    np.save(str(index_path), index_arr, allow_pickle=False)


def reload_chunk_index(path: Path) -> np.ndarray:
    """
    Reload an index and update it with the byte start position and cumulated document sizes.
    A reloaded index is an array of shape (3, n_documents), where columns correspond to:
    - the start position of the document entries (in bytes)
    - the size of the document entries (in bytes)
    - the cumulated sizes of the document contents (in chars)
    """
    assert path.exists() and path.suffix == ".jsonl"
    index_path = get_index_path(path)
    assert index_path.is_file(), index_path
    index_ = np.load(str(index_path)).astype(np.uint64)
    assert index_.ndim == 2 and index_.shape[0] == 2, index_.shape
    _, n_docs = index_.shape
    index = np.empty([3, n_docs], dtype=np.uint64)
    index[0] = np.concatenate([[0], index_[0, :-1].cumsum()], axis=0)
    index[1] = index_[0]
    index[2] = index_[1].cumsum()
    assert index.shape == (3, n_docs), index.shape
    return index


def read_from_jsonl(path: Path, start_byte: int, size: int):
    """
    Retrieve an object from a .jsonl file.
    Maybe cache the file handler?
    """
    with path.open("rb") as fp:
        fp.seek(start_byte)
        line = fp.read(size).decode("utf-8")
    entry = json.loads(line)
    return entry


def verify_index(path: Path, content_key: str):
    """
    Verify that the index is valid by reloading each entry one by one.
    """
    index = reload_chunk_index(path)
    n_docs = index.shape[1]
    with path.open("rb") as fp:
        for i in range(n_docs):
            fp.seek(int(index[0, i]))
            read = fp.read(int(index[1, i])).decode("utf-8")
            entry = json.loads(read)
            assert content_key in entry
            if i < n_docs - 1:
                assert index[0, i + 1] == index[0, i] + index[1, i]
                assert index[0, i + 1] == fp.tell()
