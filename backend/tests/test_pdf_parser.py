from pathlib import Path
import os
import sys

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from src.ingestion.pdf_parser import PDFParser

def test_pdf_parser():
    pdf_path=BACKEND_DIR.parent / "data" / "raw" / "STSV2025_ONLINE.pdf"
    print(f"BẮT ĐẦU KIỂM THỬ PDF PARSER: {pdf_path.name}")

    parser=PDFParser(pdf_path)
    total_pages=len(parser.doc)

    print(f"\n[TEST 1] Kiểm tra nạp tài liệu:")
    print(f"  -> Tổng số trang: {total_pages} trang")
    assert total_pages>0, "File PDF không có trang nào"

    print(f"\n[TEST 2] Quét và xây dựng Header/Footer Blacklist:")
    blacklist=parser.build_header_footer_blacklist(threshold_pages=5)
    print(f"  -> Phát hiện {len(blacklist)} dòng text rác lặp lại:")
    for noise in blacklist:
        print(f"     [NOISE]: '{noise}'")

    print(f"\n[TEST 3] Kiểm tra lọc trang Noise (Skip Page Detection):")
    skipped_pages=[]
    for i,page in enumerate(parser.doc):
        page_num=i+1
        if parser.is_skip_page(page,page_num):
            skipped_pages.append(page_num)
    print(f"  -> Tổng số trang được đánh dấu Skip ({len(skipped_pages)} trang): {skipped_pages}")
    assert len(skipped_pages)>0, "Bộ lọc không phát hiện được trang bìa/mục lục nào"

    print(f"\n[TEST 4] Kiểm tra RichBlock & Character-Weighted Bold Tracking:")
    sample_pages=[5,15,45]
    for p_num in sample_pages:
        if p_num<=total_pages:
            page=parser.doc[p_num-1]
            blocks=parser.extract_rich_blocks_from_page(page,p_num,False)
            print(f"\n  * [Trang {p_num}] Trích xuất được {len(blocks)} khối văn bản:")
            for b in blocks[:3]:
                print(f"     {b}")
                print(f"        Max Font: {b.max_font_size}pt | Bold Ratio: {b.bold_char_ratio} | Full Bold: {b.is_full_bold} | First Line Bold: {b.first_line_is_bold}")

    print(f"\n[TEST 5] Kiểm tra Column-Wise Y-Sorting trên Phần Giới thiệu:")
    intro_page_num=14
    if intro_page_num<=total_pages:
        intro_page=parser.doc[intro_page_num-1]
        sorted_blocks=parser.extract_rich_blocks_from_page(intro_page,intro_page_num,apply_column_sort=True)
        print(f"  -> Trang {intro_page_num} sau khi phân cột có {len(sorted_blocks)} khối:")
        for b in sorted_blocks[:4]:
            print(f"     {b} (Bbox X0: {b.x0:.1f}, X1: {b.x1:.1f})")
            print(f"        Max Font: {b.max_font_size}pt | Bold Ratio: {b.bold_char_ratio} | Full Bold: {b.is_full_bold} | First Line Bold: {b.first_line_is_bold}")

    print(f"\n>>> TẤT CẢ 5 BÀI TEST CHO PDF PARSER ĐÃ PASS HOÀN HẢO! <<<")

if __name__ == "__main__":
    test_pdf_parser()