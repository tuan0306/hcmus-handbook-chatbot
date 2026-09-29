from src.retrieval.sparse.vietnamese_preprocessor import (
    VietnameseSegmentationSpec,
    VietnameseSparsePreprocessor,
    VietnameseSparsePreprocessorValidationError,
)
import pytest


def test_vietnamese_segmentation_spec_defaults() -> None:
    spec = VietnameseSegmentationSpec()
    import importlib.metadata
    try:
        expected_version = importlib.metadata.version("pyvi")
    except importlib.metadata.PackageNotFoundError:
        expected_version = "unknown"
        
    assert spec.tokenizer_name == "pyvi"
    assert spec.tokenizer_version == expected_version
    assert spec.normalization == "NFC"
    assert spec.lowercase is True
    assert spec.separator == "_"
    assert spec.fingerprint is not None
    payload = spec.contract_payload()
    assert payload["fingerprint"] == spec.fingerprint


def test_preprocessor_segments_vietnamese_compounds() -> None:
    spec = VietnameseSegmentationSpec()
    preprocessor = VietnameseSparsePreprocessor(spec)
    
    result = preprocessor.segment("học bổng khuyến khích học tập")
    assert result == "học_bổng khuyến_khích học_tập"
    
    result2 = preprocessor.segment("công tác sinh viên")
    assert result2 == "công_tác sinh_viên"


def test_preprocessor_handles_unicode_and_case() -> None:
    spec = VietnameseSegmentationSpec()
    preprocessor = VietnameseSparsePreprocessor(spec)
    
    result = preprocessor.segment("Học Phí Sinh VIÊN   Năm 2024")
    assert result == "học_phí sinh_viên năm 2024"


def test_preprocessor_preserves_exact_tokens() -> None:
    spec = VietnameseSegmentationSpec()
    preprocessor = VietnameseSparsePreprocessor(spec)
    
    result = preprocessor.segment("Mã môn: CSC10001, Email: example@hcmus.edu.vn, Phone: 028-1234-5678, Luật: Điều 12.3")
    assert "csc10001" in result
    assert "example@hcmus.edu.vn" in result
    assert "028-1234-5678" in result
    assert "điều 12.3" in result


def test_preprocessor_rejects_empty_and_invalid() -> None:
    spec = VietnameseSegmentationSpec()
    preprocessor = VietnameseSparsePreprocessor(spec)
    
    with pytest.raises(VietnameseSparsePreprocessorValidationError):
        preprocessor.segment("")
        
    with pytest.raises(VietnameseSparsePreprocessorValidationError):
        preprocessor.segment("   \n \t  ")
        
    with pytest.raises(VietnameseSparsePreprocessorValidationError):
        preprocessor.segment(None) # type: ignore
