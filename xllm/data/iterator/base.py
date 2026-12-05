from typing import Optional, List, Iterator, Union, Dict, Any
from dataclasses import dataclass
from abc import abstractmethod
import numpy as np


@dataclass
class Batch:
    x: np.ndarray
    y: np.ndarray
    mask: Optional[np.ndarray] = None
    src_names: Optional[List[str]] = None
    padding_ratio: float = -1.0
    truncation_ratio: float = -1.0

    def __post_init__(self):
        assert self.x.ndim == 2
        assert self.x.shape == self.y.shape
        assert self.x.dtype == np.int64
        assert self.y.dtype == np.int64
        assert self.mask is None or self.mask.shape == self.x.shape
        assert self.src_names is None or len(self.src_names) == len(self.x)


class DataIterator:
    @abstractmethod
    def __iter__(self) -> Iterator[Batch]:
        ...

    @abstractmethod
    def get_position(self) -> Optional[Union[List[int], List[Dict[str, Any]]]]:
        ...

    @abstractmethod
    def set_position(self, position: Optional[Union[List[int], List[Dict[str, Any]]]]):
        ...

    def close(self):
        pass
