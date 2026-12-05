from dataclasses import dataclass


@dataclass
class AvailableDataset:
    data_dir: str
    pattern: str
    content_key: str
    n_files: int
