import json
import os
from logging import getLogger
from typing import List, Optional, Union

from .tokenizer import Tokenizer
from xllm.config import TokenizerConf

logger = getLogger()


class HuggingFaceTokenizer(Tokenizer):
    def __init__(self, tokenizer_cfg: TokenizerConf):
        super().__init__(tokenizer_cfg)
        try:
            import transformers
        except ImportError:
            raise EnvironmentError(
                f"The transformers library must be installed to use huggingface tokenizer"
            )

        model_path = tokenizer_cfg.tokenizer_path
        self._tokenizer = transformers.AutoTokenizer.from_pretrained(pretrained_model_name_or_path=model_path)
        logger.info(f"Reloaded huggingface tokenizer from {model_path}")

        # If the tokenizer_config.json doesn't embed chat_template, try loading from chat_template.jinja
        if not getattr(self._tokenizer, "chat_template", None):
            jinja_path = os.path.join(model_path, "chat_template.jinja")
            if os.path.isfile(jinja_path):
                with open(jinja_path) as _f:
                    self._tokenizer.chat_template = _f.read()
                logger.info(f"Loaded chat_template from {jinja_path}")

        self.already_tokenized_data = tokenizer_cfg.data_tokenized

        # BOS / EOS token IDs
        self.vocab_size = len(self._tokenizer)
        self._eos_id = self._tokenizer.eos_token_id
        self._pad_id = -1 if self._tokenizer.pad_token_id is None else self._tokenizer.pad_token_id

        assert self._eos_id is not None

        self._bos_id = self._resolve_bos_id(model_path)
        if self._bos_id is None:
            logger.warning(
                f"Tokenizer at {model_path} has no bos_token_id and config.json has no "
                "bos_token_id; encode(..., bos=True) will fail."
            )

        logger.info(
            f"#words: {self.vocab_size} - BOS ID: {self.bos_id} - EOS ID: {self.eos_id} - PAD ID: {self.pad_id}"
        )

    def encode(self, s: Union[str, List[int]], bos: bool, eos: bool) -> List[int]:
        if self.already_tokenized_data:
            t = s
        else:
            assert type(s) is str
            t = self._tokenizer(s, add_special_tokens=False).input_ids

        if bos:
            if self._bos_id is None:
                raise ValueError(
                    "encode(..., bos=True) requested, but this tokenizer has no BOS token ID "
                    "and config.json did not provide bos_token_id."
                )
            t.insert(0, self.bos_id)
        if eos:
            t.append(self.eos_id)

        return t

    def decode(self, tokens: List[int], cut_at_eos: bool = True, remove_prefix_bos: bool = True) -> str:
        if cut_at_eos:
            tokens = self.cut_at_eos(tokens)
        if remove_prefix_bos:
            tokens = self.remove_prefix_bos(tokens)

        return self._tokenizer.decode(tokens)

    @property
    def bos_id(self) -> int:
        return self._bos_id

    @property
    def eos_id(self) -> int:
        return self._eos_id

    @property
    def pad_id(self) -> int:
        return self._pad_id

    def _resolve_bos_id(self, model_path: str) -> Optional[int]:
        bos_id = self._tokenizer.bos_token_id
        if bos_id is not None:
            return bos_id

        config_path = os.path.join(model_path, "config.json")
        if not os.path.isfile(config_path):
            return None

        try:
            with open(config_path) as handle:
                config = json.load(handle)
        except Exception as exc:
            logger.warning(f"Failed to read {config_path} for bos_token_id: {exc}")
            return None

        bos_id = config.get("bos_token_id")
        if bos_id is None:
            return None
        if isinstance(bos_id, list):
            bos_id = bos_id[0] if bos_id else None
        if bos_id is None:
            return None

        bos_id = int(bos_id)
        logger.info(
            f"Tokenizer at {model_path} has no bos_token_id; using config.json "
            f"bos_token_id ({bos_id}) as BOS."
        )
        return bos_id
