# Installation & Setup

## 1. Install Dependencies
```bash
pip install -r requirements.txt
```

If CUDA available:
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
pip install -r requirements.txt
```

## 2. Verify Installation
```bash
pytest tests/test_smoke.py
```

## 3. Project Status
- Code: Skeleton complete
- Data: NOT DOWNLOADED (awaiting supervisor decisions)
- Config: Placeholder values (see docs/decision_log.md)

## 4. Next Steps (see docs/research_readiness_report.md)
1. Supervisor approval on critical decisions (DEC-003 to DEC-010)
2. Data acquisition (Landsat + ERA5)
3. Populate data/metadata/dataset_manifest.csv
4. Phase 1: Data Foundation
