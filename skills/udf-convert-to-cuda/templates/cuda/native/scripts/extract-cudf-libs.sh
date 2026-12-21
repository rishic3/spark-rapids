#!/bin/bash
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
TARGET_DIR="${TARGET_DIR:-${PROJECT_DIR}/target}"
NATIVE_DEPS_DIR="${TARGET_DIR}/native-deps"
CUDF_REPO_DIR="${TARGET_DIR}/cudf-repo"
RAPIDS_JAR_DIR="${TARGET_DIR}/rapids-jar"

SCALA_VERSION="${SCALA_VERSION:-2.12}"
RAPIDS4SPARK_ARTIFACT_ID="${RAPIDS4SPARK_ARTIFACT_ID:-cudf-spark_${SCALA_VERSION}}"
RAPIDS4SPARK_VERSION="${RAPIDS4SPARK_VERSION:-26.10.2}"
CUDA_VERSION="${CUDA_VERSION:-cuda12}"
CUDF_BRANCH="${CUDF_BRANCH:-v26.10.00}"

mkdir -p "${NATIVE_DEPS_DIR}" "${CUDF_REPO_DIR}"

choose_rapids_jar() {
  local artifact_id="${RAPIDS4SPARK_ARTIFACT_ID}"
  local jar_name="${artifact_id}-${RAPIDS4SPARK_VERSION}"
  local maven_dir="${HOME}/.m2/repository/com/nvidia/${artifact_id}/${RAPIDS4SPARK_VERSION}"
  local candidates=(
    "${RAPIDS_JAR_DIR}/${jar_name}-${CUDA_VERSION}.jar"
    "${RAPIDS_JAR_DIR}/${jar_name}.jar"
    "${maven_dir}/${jar_name}-${CUDA_VERSION}.jar"
    "${maven_dir}/${jar_name}.jar"
  )

  for candidate in "${candidates[@]}"; do
    if [[ -f "${candidate}" ]]; then
      echo "${candidate}"
      return 0
    fi
  done

  echo "ERROR: Could not find a ${artifact_id} jar." >&2
  echo "Tried target/rapids-jar and ~/.m2 for version ${RAPIDS4SPARK_VERSION} (${CUDA_VERSION})." >&2
  echo "Run the build through Maven with -Pcuda-native-udf so the profile can copy the cuDF Spark dependency first." >&2
  return 1
}

JAR_PATH="$(choose_rapids_jar)"

echo "Using cuDF Spark JAR: ${JAR_PATH}"
echo "Using cuDF header ref: ${CUDF_BRANCH}"

TEMP_DIR="${TARGET_DIR}/cudf-extract"
rm -rf "${TEMP_DIR}"
mkdir -p "${TEMP_DIR}"

# libcudf.so is stored in the JAR as fixed-size chunks plus a manifest; nvcomp is linked statically.
if ! unzip -q -o "${JAR_PATH}" "*/libcudf.so.chunks*" -d "${TEMP_DIR}"; then
  echo "ERROR: Failed to extract the chunked libcudf.so from ${JAR_PATH}" >&2
  echo "The selected cuDF Spark JAR may not include native Linux CUDA libraries." >&2
  rm -rf "${TEMP_DIR}"
  exit 1
fi

MANIFEST="$(find "${TEMP_DIR}" -name libcudf.so.chunks.properties | head -n 1)"
manifest_value() {
  grep -E "^$1=" "${MANIFEST}" | cut -d= -f2 | tr -d '[:space:]'
}
CHUNK_COUNT="$(manifest_value chunk.count)"
LIBRARY_SIZE="$(manifest_value library.size)"
for ((i = 0; i < CHUNK_COUNT; i++)); do
  cat "${MANIFEST%.properties}/$(printf '%05d' "${i}")"
done > "${NATIVE_DEPS_DIR}/libcudf.so"
rm -rf "${TEMP_DIR}"

if [[ "$(stat -c %s "${NATIVE_DEPS_DIR}/libcudf.so")" != "${LIBRARY_SIZE}" ]]; then
  echo "ERROR: Reassembled libcudf.so does not match library.size=${LIBRARY_SIZE} in the chunk manifest" >&2
  rm -f "${NATIVE_DEPS_DIR}/libcudf.so"
  exit 1
fi

if [[ ! -d "${CUDF_REPO_DIR}/.git" ]]; then
  git clone --depth 1 --branch "${CUDF_BRANCH}" https://github.com/rapidsai/cudf.git "${CUDF_REPO_DIR}"
else
  echo "Using existing cuDF headers at ${CUDF_REPO_DIR}"
fi

if [[ ! -d "${CUDF_REPO_DIR}/cpp/include" ]]; then
  echo "ERROR: cuDF headers not found at ${CUDF_REPO_DIR}/cpp/include" >&2
  exit 1
fi

echo "Native dependencies ready:"
echo "  Libraries: ${NATIVE_DEPS_DIR}"
echo "  Headers:   ${CUDF_REPO_DIR}/cpp/include"
