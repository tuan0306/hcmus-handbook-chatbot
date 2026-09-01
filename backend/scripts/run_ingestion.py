from pathlib import Path
import json
import sys

BACKEND_DIR = Path(__file__).resolve().parent.parent
PROJECT_ROOT = BACKEND_DIR.parent

if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

if hasattr(sys.stdout,"reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

from src.ingestion.chunker import IngestionPipeline
from src.ingestion.validator import ChunkValidator

PDF_PATH=PROJECT_ROOT/"data"/"raw"/"STSV2025_ONLINE.pdf"
PROCESSED_DIR=PROJECT_ROOT/"data"/"processed"
CHUNKS_PATH=PROCESSED_DIR/"processed_chunks.jsonl"
REPORT_PATH=PROCESSED_DIR/"chunk_stats.json"
EXCLUDED_PAGES={
    44:"LOW_TEXT_QUALITY_REQUIRES_OCR",
    50:"CORRUPTED_TEXT_EXTRACTION_REQUIRES_OCR",
    51:"CORRUPTED_TEXT_EXTRACTION_REQUIRES_OCR",
    52:"CORRUPTED_TEXT_EXTRACTION_REQUIRES_OCR",
}


def write_chunks_jsonl(chunks,output_path):
    output_path.parent.mkdir(parents=True,exist_ok=True)
    temporary_path=output_path.with_suffix(output_path.suffix+".tmp")

    with temporary_path.open("w",encoding="utf-8",newline="\n") as stream:
        for chunk in chunks:
            stream.write(json.dumps(chunk.to_dict(),ensure_ascii=False)+"\n")

    temporary_path.replace(output_path)


def main():
    if not PDF_PATH.is_file():
        raise FileNotFoundError(f"Không tìm thấy PDF đầu vào: {PDF_PATH}")

    with IngestionPipeline(PDF_PATH,excluded_pages=EXCLUDED_PAGES) as pipeline:
        chunks=pipeline.run()

    validator=ChunkValidator()
    report=validator.validate(chunks,excluded_pages=EXCLUDED_PAGES)

    validator.write_report(report,REPORT_PATH)
    report.raise_for_errors()
    write_chunks_jsonl(chunks,CHUNKS_PATH)

    print(f"Tổng chunk: {report.stats.total_chunks}")
    print(f"Body / Contact / Table: {report.stats.body_chunks} / {report.stats.contact_chunks} / {report.stats.table_chunks}")
    print(f"Logical table groups: {report.stats.logical_table_groups}")
    print(f"Errors / Warnings / Info: {report.error_count} / {report.warning_count} / {report.info_count}")
    print(f"Excluded pages: {', '.join(map(str,sorted(EXCLUDED_PAGES)))}")
    print(f"Chunks: {CHUNKS_PATH}")
    print(f"Report: {REPORT_PATH}")

if __name__ == "__main__":
    main()
