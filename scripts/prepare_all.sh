#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck disable=SC1091
source "${SCRIPT_DIR}/env.sh"

PATHS_FILE="${ANATOGRAPH_PATHS_FILE:-${ANATOGRAPH_PROJECT_ROOT}/configs/paths.local.sh}"
if [[ ! -f "${PATHS_FILE}" ]]; then
  echo "Missing ${PATHS_FILE}. Copy configs/paths.example.sh and set the data paths." >&2
  exit 2
fi
# shellcheck disable=SC1090
source "${PATHS_FILE}"

ANATOGRAPH_NPFP="${ANATOGRAPH_NPFP:-8}"
ANATOGRAPH_NP="${ANATOGRAPH_NP:-8}"

prepare_one() {
  local dataset="$1"
  local images="$2"
  local labels="$3"
  local tests="$4"
  local test_labels="$5"
  local expected="$6"
  local metadata="$7"
  local strata="$8"
  local audit_dir="${ANATOGRAPH_PROJECT_ROOT}/datasets/manifests/${dataset}"
  local audit_args=(--images "${images}" --labels "${labels}" --output "${audit_dir}" --expected-labels "${expected}")
  if [[ -n "${metadata}" && -f "${metadata}" ]]; then
    audit_args+=(--metadata-csv "${metadata}")
  fi
  python "${ANATOGRAPH_PROJECT_ROOT}/scripts/prepare_data/audit_dataset.py" "${audit_args[@]}"
  local args=(--dataset "${dataset}" --images "${images}" --labels "${labels}" --output-root "${nnUNet_raw}")
  if [[ -n "${tests}" && -d "${tests}" ]]; then
    args+=(--test-images "${tests}")
  fi
  if [[ -n "${test_labels}" && -d "${test_labels}" ]]; then
    args+=(--test-labels "${test_labels}")
  fi
  python "${ANATOGRAPH_PROJECT_ROOT}/scripts/prepare_data/convert_to_nnunet.py" "${args[@]}"

}



prepare_one aortaseg24 "${AORTASEG24_IMAGES}" "${AORTASEG24_LABELS}" "${AORTASEG24_TEST_IMAGES:-}" "${AORTASEG24_TEST_LABELS:-}" "0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23" "" ""
prepare_one avt "${AVT_IMAGES}" "${AVT_LABELS}" "${AVT_TEST_IMAGES:-}" "${AVT_TEST_LABELS:-}" "0,1" "${AVT_METADATA:-}" "source,pathology"
prepare_one imagetbad "${IMAGETBAD_IMAGES}" "${IMAGETBAD_LABELS}" "${IMAGETBAD_TEST_IMAGES:-}" "${IMAGETBAD_TEST_LABELS:-}" "0,1,2,3" "" ""
prepare_one btcv "${BTCV_IMAGES}" "${BTCV_LABELS}" "${BTCV_TEST_IMAGES:-}" "${BTCV_TEST_LABELS:-}" "0,1,2,3,4,5,6,7,8,9,10,11,12,13" "" ""

python "${ANATOGRAPH_PROJECT_ROOT}/scripts/prepare_data/build_joint_dataset.py" --nnunet-raw "${nnUNet_raw}"
python "${ANATOGRAPH_PROJECT_ROOT}/scripts/prepare_data/verify_locked_splits.py"

for name in Dataset501_AortaSeg24 Dataset502_SEGA_AVT Dataset503_ImageTBAD Dataset504_BTCV Dataset505_AnatoGraphJoint; do
  id="${name:7:3}"

  nnUNetv2_extract_fingerprint -d "${id}" \
    -np "${ANATOGRAPH_NPFP}" --verify_dataset_integrity

  mkdir -p "${nnUNet_preprocessed}/${name}"

  cp "${ANATOGRAPH_PROJECT_ROOT}/configs/plans/${name}/nnUNetResEncUNetLPlans.json" \
    "${nnUNet_preprocessed}/${name}/nnUNetResEncUNetLPlans.json"

  nnUNetv2_preprocess -d "${id}" \
    -plans_name nnUNetResEncUNetLPlans \
    -c 3d_fullres -np "${ANATOGRAPH_NP}"
done

declare -a names=(Dataset501_AortaSeg24 Dataset502_SEGA_AVT Dataset503_ImageTBAD Dataset504_BTCV Dataset505_AnatoGraphJoint)
declare -a keys=(aortaseg24 avt imagetbad btcv joint)
for index in 0 1 2 3 4; do
  python "${ANATOGRAPH_PROJECT_ROOT}/scripts/prepare_data/install_splits.py" \
    --splits "${ANATOGRAPH_PROJECT_ROOT}/datasets/splits/${keys[$index]}_5fold.json" \
    --dataset-name "${names[$index]}" --overwrite
done

echo "Data preparation and ResEnc-L planning completed."
