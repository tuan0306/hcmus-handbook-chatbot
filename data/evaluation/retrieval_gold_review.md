# Retrieval Gold Set — Review Log

Gold-set version: `1.0.0`  
Corpus chunks SHA-256: `1b839efae1c45d427881fe9339ab25808b7f532cf2e54c99633ec67f000fc4f5`  
Source SHA-256: `9481c8545f68025800d4b3f4e173752b9731ce451b1c98a42a2cd4e748ba2a28`  
Review status: `approved`  
Query count: `60`

## Coverage

| Category | Actual | Required |
|---|---:|---:|
| Body | 20 | 20 |
| Contact | 10 | 10 |
| Single-page table | 8 | 8 |
| Multi-page table | 8 | 8 |
| Cross-page body | 6 | 6 |
| Ambiguous | 4 | 4 |
| Negative | 4 | 4 |
| **Total** | **60** | **60** |

## Batch status

| Batch | Queries | Composition | Review |
|---|---:|---|---|
| A | 15 | 8 body, 3 contact, 2 table SP, 2 negative | Confirmed by user |
| B | 15 | 5 body, 3 contact, 3 table SP, 2 cross-page, 2 ambiguous | Corpus/PDF source audit completed by Codex |
| C | 15 | 4 body, 2 contact, 2 table SP, 5 table MP, 2 cross-page | Corpus/PDF source audit completed by Codex |
| D | 15 | 3 body, 2 contact, 1 table SP, 3 table MP, 2 cross-page, 2 ambiguous, 2 negative | Corpus/PDF source audit completed by Codex |

## Automated validation

The following invariants pass for all 60 records:

- metadata schema and JSONL parsing;
- unique query IDs and category prefixes;
- exact category quotas;
- corpus and source SHA-256 provenance;
- existence of every evidence UUID;
- disjoint relevant, supporting and alternative evidence sets;
- exact page union derived from assigned evidence;
- contact, table and cross-page chunk-type constraints;
- table-group membership and single/multi-page group size;
- presence of every `must_match_token` in assigned evidence;
- review metadata for all records;
- coverage of both `INTRO_ZONE` and `POLICY_ZONE`;
- exactly two queries for each of the four multi-page table groups.

## PDF source audit

The source audit used `data/raw/STSV2025_ONLINE.pdf`, whose SHA-256 is
locked above. All 56 positive queries were checked for exact token anchors on
their declared PDF pages; the result was `56/56 PASS` with zero missing
anchors.

The eight multi-page table labels were additionally checked against the
rendered PDF pages:

| Logical table | Pages used by gold queries | Checks |
|---|---|---|
| Academic classification, 2021 onward | 78–79 | `8–<9 → Giỏi`; `4–<5 → Yếu` |
| Student disciplinary framework | 115–116 | Second BHYT violation → Khiển trách; prohibited weapons → Buộc thôi học |
| Conduct-score framework | 128, 133 | GPA `8.0–<9.0 → +10`; blood donation → `+10` |
| Detailed disciplinary appendix | 153, 156 | prohibited drugs/weapons first offence → Buộc thôi học; third BHYT violation → Cảnh cáo |

The remaining body, contact, single-page table, cross-page and ambiguous
records were checked against their corpus raw text, hierarchy, neighbouring
chunks and declared PDF pages. Negative queries were searched across the full
corpus for their defining concepts.

## Review provenance and limitation

Batch A was explicitly confirmed by the user. Batches B–D were independently
checked by Codex against the locked corpus and PDF, and their per-record
reviewer is recorded as `Codex source audit`. This is an AI-assisted source
audit, not a claim that a second human reviewer has approved every semantic
label.

The user explicitly confirmed final approval on 03/09/2026 after the Batch A
human review and the Codex-assisted source audit for Batches B–D. Version
`1.0.0` is therefore the immutable retrieval benchmark baseline for P3.3.

## Commands

```powershell
cd backend
python scripts/evaluation/review_retrieval_gold.py --validate
python scripts/evaluation/review_retrieval_gold.py --coverage
python -m pytest tests/test_retrieval_gold_schema.py -q `
  --basetemp=tests/.pytest_tmp_gold_final
```

For a detailed record review:

```powershell
python scripts/evaluation/review_retrieval_gold.py --query-id table-mp-001 `
  --max-content-chars 0
```

## Final human-approval checklist

- [x] Batch A confirmed by the user.
- [x] Batches B–D pass schema and corpus validation.
- [x] All positive exact anchors occur on the declared PDF pages.
- [x] All four multi-page table groups have exactly two queries.
- [x] Multi-page row/column semantics were visually checked.
- [x] Negative concepts were searched across the full corpus.
- [x] User reviews or accepts the source audit for Batch B–D.
- [x] User explicitly approves promotion to `approved`.
