from __future__ import annotations

from dataclasses import dataclass
import math
import os
from typing import Sequence
from .base import RerankedItem, RerankerError, RerankResult
from .rate_limiter import CohereRateLimiter, RateLimiterConfig

class CohereRerankError(RerankerError):
    def __init__(self, message: str, rate_limit_wait_ms: float, retry_wait_ms: float, retry_count: int) -> None:
        super().__init__(message)
        self.rate_limit_wait_ms = rate_limit_wait_ms
        self.retry_wait_ms = retry_wait_ms
        self.retry_count = retry_count


@dataclass(frozen=True, slots=True)
class CohereRerankerConfig:
    """Cấu hình chỉ thuộc về bộ xếp hạng lại Cohere."""

    api_key: str
    model: str = "rerank-multilingual-v3.0"
    top_n: int | None = None
    requests_per_minute: int = 10
    max_retries: int = 3
    rate_limit_buffer_seconds: float = 1.0
    # None = chờ tới khi có quota (benchmark). API cần đặt để fallback sang hybrid thay vì treo người dùng.
    max_wait_seconds: float | None = None

    @classmethod
    def from_environment(
        cls,
        *,
        api_key_env: str = "COHERE_API_KEY",
        model: str = "rerank-multilingual-v3.0",
        top_n: int | None = None,
        requests_per_minute: int = 10,
        max_retries: int = 3,
        rate_limit_buffer_seconds: float = 1.0,
        max_wait_seconds: float | None = None,
    ) -> "CohereRerankerConfig":
        if not isinstance(api_key_env, str) or not api_key_env.strip():
            raise RerankerError("Tên biến môi trường API key phải là chuỗi không rỗng.")
        api_key = os.getenv(api_key_env)
        if api_key is None or not api_key.strip():
            raise RerankerError(f"Thiếu {api_key_env}.")
        return cls(
            api_key=api_key.strip(), 
            model=model, 
            top_n=top_n,
            requests_per_minute=requests_per_minute,
            max_retries=max_retries,
            rate_limit_buffer_seconds=rate_limit_buffer_seconds,
            max_wait_seconds=max_wait_seconds,
        )

    def __post_init__(self) -> None:
        if not isinstance(self.api_key, str) or not self.api_key.strip():
            raise RerankerError("Cohere api_key phải là chuỗi không rỗng.")
        if not isinstance(self.model, str) or not self.model.strip():
            raise RerankerError("Cohere model phải là chuỗi không rỗng.")
        if self.top_n is not None and (
            isinstance(self.top_n, bool) or not isinstance(self.top_n, int) or self.top_n < 1
        ):
            raise RerankerError("top_n phải là số nguyên dương hoặc None.")
        if isinstance(self.requests_per_minute, bool) or not isinstance(self.requests_per_minute, int) or self.requests_per_minute <= 0:
            raise RerankerError("requests_per_minute phải là số nguyên > 0.")
        if isinstance(self.max_retries, bool) or not isinstance(self.max_retries, int) or self.max_retries < 0:
            raise RerankerError("max_retries phải là số nguyên >= 0.")
        if isinstance(self.rate_limit_buffer_seconds, bool) or not isinstance(self.rate_limit_buffer_seconds, (int, float)) or not math.isfinite(float(self.rate_limit_buffer_seconds)) or self.rate_limit_buffer_seconds < 0:
            raise RerankerError("rate_limit_buffer_seconds phải là số hữu hạn >= 0.")
        if self.max_wait_seconds is not None and (
            isinstance(self.max_wait_seconds, bool)
            or not isinstance(self.max_wait_seconds, (int, float))
            or not math.isfinite(self.max_wait_seconds)
            or self.max_wait_seconds < 0
        ):
            raise RerankerError("max_wait_seconds phải là số hữu hạn >= 0 hoặc None.")
            
@dataclass(frozen=True, slots=True)
class CohereRerankResult(RerankResult):
    cohere_api_latency_ms: float
    rate_limit_wait_ms: float
    retry_wait_ms: float
    retry_count: int


class CohereReranker:
    """Triển khai Cohere của hợp đồng bộ xếp hạng lại độc lập với nhà cung cấp."""

    def __init__(self, *, config: CohereRerankerConfig) -> None:
        if not isinstance(config, CohereRerankerConfig):
            raise RerankerError("config phải là CohereRerankerConfig.")
        try:
            import cohere
        except ImportError as exc:
            raise RerankerError("Thiếu dependency 'cohere'.") from exc

        try:
            self._client = cohere.ClientV2(api_key=config.api_key)
            from cohere.errors import TooManyRequestsError
            self._too_many_requests_error_class = TooManyRequestsError
        except Exception as exc:
            raise RerankerError(f"Không thể khởi tạo Cohere client: {exc}") from exc
        self._config = config
        self._rate_limiter = CohereRateLimiter(RateLimiterConfig(
            requests_per_minute=config.requests_per_minute,
            rate_limit_buffer_seconds=config.rate_limit_buffer_seconds
        ))

    @property
    def config(self) -> CohereRerankerConfig:
        return self._config

    def rerank(
        self,
        *,
        query: str,
        documents: Sequence[str],
    ) -> CohereRerankResult:
        if not isinstance(query, str) or not query.strip():
            raise RerankerError("query phải là chuỗi không rỗng.")
        if isinstance(documents, (str, bytes)):
            raise RerankerError("documents phải là một dãy chuỗi.")
        docs = tuple(documents)
        if not docs:
            return CohereRerankResult((), 0.0, 0.0, 0.0, 0)
        if any(not isinstance(doc, str) or not doc.strip() for doc in docs):
            raise RerankerError("documents chỉ được chứa các chuỗi không rỗng.")

        top_n = self._config.top_n if self._config.top_n is not None else len(docs)
        top_n = min(top_n, len(docs))
        
        rate_limit_wait_ms = 0.0
        retry_wait_ms = 0.0
        retry_count = 0
        max_wait = self._config.max_wait_seconds
        # SDK tự retry (ngủ tới 60s) và chờ response tới 300s, nên giới hạn chờ phải áp dụng cho cả SDK.
        request_options = None if max_wait is None else {"max_retries": 0, "timeout_in_seconds": 10}

        import time
        for attempt in range(self._config.max_retries + 1):
            # Wait for rate limit slot right before making the request
            rate_limit_wait_ms += self._rate_limiter.wait_for_slot(max_wait)
            
            try:
                t0 = time.perf_counter()
                response = self._client.rerank(
                    model=self._config.model,
                    query=query,
                    documents=list(docs),
                    top_n=top_n,
                    request_options=request_options,
                )
                cohere_api_latency_ms = (time.perf_counter() - t0) * 1000.0
                break
            except self._too_many_requests_error_class as exc:
                if attempt >= self._config.max_retries:
                    raise CohereRerankError(f"Yêu cầu Cohere rerank thất bại sau {retry_count} retries (429): {exc}", rate_limit_wait_ms, retry_wait_ms, retry_count) from exc
                
                # Try to extract Retry-After from headers if SDK exposes it
                retry_after_val = None
                headers = getattr(exc, "headers", None)
                if headers is not None and hasattr(headers, "items"):
                    # Case-insensitive header lookup (hoạt động với cả dict và httpx.Headers)
                    for k, v in headers.items():
                        if str(k).lower() == "retry-after":
                            try:
                                retry_after_val = float(v)
                            except ValueError:
                                pass
                            break
                            
                if retry_after_val is not None and retry_after_val > 0:
                    wait_time = retry_after_val
                else:
                    # Retry-After unavailable -> exponential backoff (giới hạn 60s)
                    wait_time = min(2 ** attempt + 1.0, 60.0)
                    
                if max_wait is not None and retry_wait_ms / 1000.0 + wait_time > max_wait:
                    raise CohereRerankError(f"Cohere yêu cầu chờ {wait_time:.0f}s (429): {exc}", rate_limit_wait_ms, retry_wait_ms, retry_count) from exc
                time.sleep(wait_time)
                retry_wait_ms += wait_time * 1000.0
                retry_count += 1
            except Exception as exc:
                raise CohereRerankError(f"Yêu cầu Cohere rerank thất bại: {exc}", rate_limit_wait_ms, retry_wait_ms, retry_count) from exc

        results = tuple(response.results)
        seen: set[int] = set()
        output: list[RerankedItem] = []
        for result in results:
            index = getattr(result, "index", None)
            score = getattr(result, "relevance_score", None)
            if isinstance(index, bool) or not isinstance(index, int) or not 0 <= index < len(docs):
                raise RerankerError(f"Cohere trả về document index không hợp lệ: {index!r}.")
            if index in seen:
                raise RerankerError(f"Cohere trả về document index trùng lặp: {index}.")
            if isinstance(score, bool) or not isinstance(score, (int, float)) or not math.isfinite(float(score)):
                raise RerankerError(f"Cohere trả về relevance score không hợp lệ cho index {index}.")
            seen.add(index)
            output.append(RerankedItem(index=index, relevance_score=float(score)))

        if len(output) != top_n:
            raise RerankerError(
                f"Cohere trả về {len(output)} kết quả; kì vọng chính xác {top_n} kết quả."
            )
        return CohereRerankResult(
            items=tuple(output),
            cohere_api_latency_ms=cohere_api_latency_ms,
            rate_limit_wait_ms=rate_limit_wait_ms,
            retry_wait_ms=retry_wait_ms,
            retry_count=retry_count
        )
