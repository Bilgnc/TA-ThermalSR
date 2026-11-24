#!/usr/bin/env bash
# Verifikasi setelah agen lain (Codex) menyentuh repo.
# Pakai: bash scripts/verify_after_agent.sh
# Keluar != 0 bila ada yang dilanggar.
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1

GAGAL=0
echo "=== 1. Berkas yang berubah ==="
git status --short | sed 's/^/  /'

echo
echo "=== 2. Berkas terlindungi tidak boleh berubah ==="
TERLINDUNG="results/metrics dataset/processed outputs/checkpoints demo_bundle"
for d in $TERLINDUNG; do
  if ! git diff --quiet HEAD -- "$d" 2>/dev/null; then
    echo "  DILANGGAR: $d berubah"
    git diff --stat HEAD -- "$d" | sed 's/^/    /'
    GAGAL=1
  elif [ -n "$(git ls-files --others --exclude-standard "$d" 2>/dev/null | head -3)" ]; then
    echo "  PERHATIAN: ada berkas baru di $d (tidak otomatis gagal)"
  fi
done
[ $GAGAL -eq 0 ] && echo "  OK: tidak ada yang berubah"

echo
echo "=== 3. Larangan protokol evaluasi ==="
if git diff HEAD -- backend/src/evaluation/evaluator.py | grep -E '^\+.*(data_range|valid_mask)' | grep -v '^\+#' | head -5 | grep -q .; then
  echo "  PERHATIAN: ada perubahan pada parameter protokol evaluasi — tinjau manual"
  git diff HEAD -- backend/src/evaluation/evaluator.py | grep -E '^\+.*(data_range|valid_mask)' | head -5 | sed 's/^/    /'
fi

echo
echo "=== 4. Ringkasan diff ==="
git diff --stat HEAD | tail -15

echo
echo "=== 5. Tes ==="
LOG="${TMPDIR:-/tmp}/verify_agent_pytest.log"
.venv/Scripts/python.exe -m pytest -q >"$LOG" 2>&1
RC=$?
tail -3 "$LOG" | sed 's/^/  /'
if [ $RC -ne 0 ]; then
  echo "  GAGAL: tes tidak hijau. Log: $LOG"
  GAGAL=1
fi

echo
if [ $GAGAL -eq 0 ]; then
  echo "HASIL: OK — perubahan boleh ditinjau untuk di-commit."
else
  echo "HASIL: ADA MASALAH — jangan commit sebelum diperbaiki."
fi
exit $GAGAL