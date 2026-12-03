#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/env.sh"

python "${ANATOGRAPH_PROJECT_ROOT}/scripts/prepare_data/validate_project.py" --root "${ANATOGRAPH_PROJECT_ROOT}"

for script in "${ANATOGRAPH_PROJECT_ROOT}"/scripts/*.sh; do
  bash -n "${script}"
done

if python -c "import pytest" >/dev/null 2>&1; then
  PYTHONPATH="${ANATOGRAPH_PROJECT_ROOT}/src:${ANATOGRAPH_PROJECT_ROOT}" python -m pytest "${ANATOGRAPH_PROJECT_ROOT}/tests"
else
  PYTHONPATH="${ANATOGRAPH_PROJECT_ROOT}/src:${ANATOGRAPH_PROJECT_ROOT}" python - <<'PYTEST_FALLBACK'
import importlib.util
from pathlib import Path

root = Path.cwd()
passed = 0
for path in sorted((root / "tests").glob("test_*.py")):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    for name in sorted(dir(mod)):
        if name.startswith("test_") and callable(getattr(mod, name)):
            getattr(mod, name)()
            passed += 1
print(f"Executed {passed} unit tests successfully.")
PYTEST_FALLBACK
fi

echo "All repository checks passed."
