#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "${SCRIPT_DIR}/env.sh"

PYTHON_BIN="${PYTHON_BIN:-python3}"
VENV_DIR="${VENV_DIR:-${ANATOGRAPH_PROJECT_ROOT}/.venv}"

if ! "${PYTHON_BIN}" -c 'import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)'; then
  echo "Python 3.10 or newer is required. Set PYTHON_BIN to a suitable interpreter." >&2
  exit 2
fi

if [[ ! -d "${VENV_DIR}" ]]; then
  "${PYTHON_BIN}" -m venv "${VENV_DIR}"
fi
# shellcheck disable=SC1091
source "${VENV_DIR}/bin/activate"
python -m pip install --upgrade pip setuptools wheel
python -m pip install -e "${ANATOGRAPH_PROJECT_ROOT}[dev]"
python "${ANATOGRAPH_PROJECT_ROOT}/scripts/prepare_data/validate_project.py" --root "${ANATOGRAPH_PROJECT_ROOT}"
python -m pytest "${ANATOGRAPH_PROJECT_ROOT}/tests"
echo "Environment ready: ${VENV_DIR}"
