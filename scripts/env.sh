#!/usr/bin/env bash
# This file is sourced by both strict batch scripts and interactive shells.
# Do not change the caller's errexit/nounset/pipefail options here.

ANATOGRAPH_SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export ANATOGRAPH_PROJECT_ROOT="${ANATOGRAPH_PROJECT_ROOT:-$(cd "${ANATOGRAPH_SCRIPT_DIR}/.." && pwd)}"

if [[ -f "${ANATOGRAPH_PROJECT_ROOT}/.env" ]]; then
  set -a
  # shellcheck disable=SC1091
  source "${ANATOGRAPH_PROJECT_ROOT}/.env"
  set +a
fi

export nnUNet_raw="${nnUNet_raw:-${ANATOGRAPH_PROJECT_ROOT}/datasets/nnUNet_raw}"
export nnUNet_preprocessed="${nnUNet_preprocessed:-${ANATOGRAPH_PROJECT_ROOT}/datasets/nnUNet_preprocessed}"
export nnUNet_results="${nnUNet_results:-${ANATOGRAPH_PROJECT_ROOT}/models/nnUNet_results}"
export ANATOGRAPH_RESULTS="${ANATOGRAPH_RESULTS:-${ANATOGRAPH_PROJECT_ROOT}/results}"
export PYTHONPATH="${ANATOGRAPH_PROJECT_ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
