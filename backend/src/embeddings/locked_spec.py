"""Locked embedding contract dùng chung cho runtime và benchmark."""

from .embeddings import EmbeddingModelSpec, build_vietnamese_embedding_v2_spec

LOCKED_MODEL = "AITeamVN/Vietnamese_Embedding_v2"
LOCKED_REVISION = "18b44161e041bf1d3a333ab5144b5b7b93f914d2"
LOCKED_FINGERPRINT = (
    "3987b3e4bfe5050e1230d5073effd31a57c22484396b3942e3cf045467222849"
)
LOCKED_DIMENSION = 1024


def locked_embedding_spec() -> EmbeddingModelSpec:
    """Tạo và xác thực embedding spec khớp contract đã được khóa."""

    spec = build_vietnamese_embedding_v2_spec(revision=LOCKED_REVISION)

    if (
        spec.model_name != LOCKED_MODEL
        or spec.revision != LOCKED_REVISION
        or spec.expected_dimension != LOCKED_DIMENSION
        or spec.fingerprint != LOCKED_FINGERPRINT
        or spec.query_prefix != ""
        or spec.document_prefix != ""
        or not spec.normalize_embeddings
    ):
        raise ValueError(
            "Embedding spec hiện tại không khớp locked embedding contract."
        )

    return spec
