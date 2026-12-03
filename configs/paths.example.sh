# Copy to configs/paths.local.sh and replace each value with an approved local path.
# The local file is ignored by Git.
export AORTASEG24_IMAGES="/path/to/AortaSeg24/imagesTr"
export AORTASEG24_LABELS="/path/to/AortaSeg24/labelsTr"
export AORTASEG24_TEST_IMAGES="/path/to/AortaSeg24/imagesTs"
export AORTASEG24_TEST_LABELS="/path/to/AortaSeg24/labelsTs"

export AVT_IMAGES="/path/to/SEGA/Original/nnUNet_raw/Dataset104_SEGA/imagesTr"
export AVT_LABELS="/path/to/SEGA/Original/nnUNet_raw/Dataset104_SEGA/labelsTr"
export AVT_TEST_IMAGES="/path/to/SEGA/Original/nnUNet_raw/Dataset104_SEGA/imagesTs"
export AVT_TEST_LABELS="/path/to/SEGA/Original/nnUNet_raw/Dataset104_SEGA/labelsTs"
# Optional CSV with columns: case_id,source,pathology. Leave blank to derive it from the locked manifest.
export AVT_METADATA=""

export IMAGETBAD_IMAGES="/path/to/ImageTBAD/imagesTr"
export IMAGETBAD_LABELS="/path/to/ImageTBAD/labelsTr"
export IMAGETBAD_TEST_IMAGES="/path/to/ImageTBAD/imagesTs"
export IMAGETBAD_TEST_LABELS="/path/to/ImageTBAD/labelsTs"

export BTCV_IMAGES="/path/to/BTCV/imagesTr"
export BTCV_LABELS="/path/to/BTCV/labelsTr"
export BTCV_TEST_IMAGES="/path/to/BTCV/imagesTs"
export BTCV_TEST_LABELS="/path/to/BTCV/labelsTs"
