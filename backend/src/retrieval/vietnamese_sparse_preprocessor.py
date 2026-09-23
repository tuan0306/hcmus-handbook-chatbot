from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass
from hashlib import sha256
from typing import Any, Mapping

from pyvi import ViTokenizer


class VietnameseSparsePreprocessorError(RuntimeError):
    """Base error cho preprocessor."""


class VietnameseSparsePreprocessorValidationError(VietnameseSparsePreprocessorError):
    """Input/Output validation error."""


import importlib.metadata

@dataclass(frozen=True, slots=True)
class VietnameseSegmentationSpec:
    """Contract bất biến cho cấu hình tách từ."""
    tokenizer_name: str = "pyvi"
    tokenizer_version: str = "DYNAMIC"
    normalization: str = "NFC"
    lowercase: bool = True
    separator: str = "_"

    def __post_init__(self) -> None:
        if self.tokenizer_version == "DYNAMIC":
            try:
                version = importlib.metadata.version("pyvi")
            except importlib.metadata.PackageNotFoundError:
                version = "unknown"
            object.__setattr__(self, "tokenizer_version", version)
            
        if self.tokenizer_name != "pyvi":
            raise VietnameseSparsePreprocessorValidationError("Chỉ hỗ trợ tokenizer_name='pyvi'.")
        if self.separator != "_":
            raise VietnameseSparsePreprocessorValidationError("Chỉ hỗ trợ separator='_'.")

    @property
    def fingerprint(self) -> str:
        payload = {
            "tokenizer_name": self.tokenizer_name,
            "tokenizer_version": self.tokenizer_version,
            "normalization": self.normalization,
            "lowercase": self.lowercase,
            "separator": self.separator,
        }
        serialized = json.dumps(
            payload,
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        return sha256(serialized.encode("utf-8")).hexdigest()

    def contract_payload(self) -> dict[str, Any]:
        return {
            "tokenizer_name": self.tokenizer_name,
            "tokenizer_version": self.tokenizer_version,
            "normalization": self.normalization,
            "lowercase": self.lowercase,
            "separator": self.separator,
            "fingerprint": self.fingerprint,
        }


class VietnameseSparsePreprocessor:
    """Xử lý tokenizer chuẩn cho Qdrant BM25 sparse_text."""

    def __init__(self, spec: VietnameseSegmentationSpec) -> None:
        if not isinstance(spec, VietnameseSegmentationSpec):
            raise VietnameseSparsePreprocessorValidationError("spec phải là VietnameseSegmentationSpec.")
        self._spec = spec
        self._whitespace_pattern = re.compile(r"\s+")
        self._protected_pattern = re.compile(
            r"""(?x)
            (?:[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+) | # Email
            (?:https?://[^\s]+) | # URL
            (?:0\d{2,3}[-\s]?\d{3,4}[-\s]?\d{3,4}) | # Phone number
            (?:[A-Z]{3,4}\d{4,5}) | # Course codes like CSC10001
            (?:Điều\s\d+(?:\.\d+)?) # Điều 12.3
            """
        )

    @property
    def spec(self) -> VietnameseSegmentationSpec:
        return self._spec

    def segment(self, text: str) -> str:
        """Thực hiện NFC, lowercase, whitespace normalize và segmentation."""
        if not isinstance(text, str):
            raise VietnameseSparsePreprocessorValidationError("text phải là string.")
        
        normalized = unicodedata.normalize(self._spec.normalization, text)
        
        # 1. Protect tokens
        protected_tokens = []
        
        def _protect(match: re.Match[str]) -> str:
            protected_tokens.append(match.group(0))
            return f" __PROTECTED_{len(protected_tokens) - 1}__ "
            
        protected_text = self._protected_pattern.sub(_protect, normalized)
        
        if self._spec.lowercase:
            protected_text = protected_text.lower()
            
        protected_text = self._whitespace_pattern.sub(" ", protected_text).strip()
        
        if not protected_text:
            raise VietnameseSparsePreprocessorValidationError("text rỗng sau khi chuẩn hóa khoảng trắng.")
            
        # 2. Segment
        segmented = ViTokenizer.tokenize(protected_text)
        
        if not segmented:
            raise VietnameseSparsePreprocessorValidationError("Không có token nào được sinh ra.")
            
        # 3. Restore protected tokens
        for i, token in enumerate(protected_tokens):
            if self._spec.lowercase:
                token = token.lower()
            segmented = segmented.replace(f"__protected_{i}__", token)
            segmented = segmented.replace(f"__PROTECTED_{i}__", token)
            
        # 4. Final validation and whitespace normalization
        segmented = self._whitespace_pattern.sub(" ", segmented).strip()
        if not segmented:
            raise VietnameseSparsePreprocessorValidationError("Output bị rỗng sau khi khôi phục token.")
            
        return segmented
