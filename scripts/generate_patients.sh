#!/usr/bin/env bash
# Generate the synthetic patient population with Synthea (needs Java 17+).
# Two fixed-seed runs so the same patients come out every time:
#   general  - 300 living patients, all ages
#   older    - 100 living patients aged 65-95, so the 65+ cohort is large
#              enough to compare across languages
set -euo pipefail
# UTF-8 file names: without this, patients with accented names (Rubén, Valdés)
# fail to export and Hispanic patients are silently under-represented.
export LC_ALL=C.UTF-8 LANG=C.UTF-8
JAVA_OPTS=(-Dfile.encoding=UTF-8 -Dsun.jnu.encoding=UTF-8)
mkdir -p synthea && cd synthea
if [ ! -f synthea.jar ]; then
  curl -L -o synthea.jar \
    https://github.com/synthetichealth/synthea/releases/download/master-branch-latest/synthea-with-dependencies.jar
fi
COMMON=(--exporter.fhir.export=true
        --exporter.ccda.export=false
        --exporter.hospital.fhir.export=false
        --exporter.practitioner.fhir.export=false
        --exporter.years_of_history=10)
java "${JAVA_OPTS[@]}" -jar synthea.jar -p 300 -s 42 -cs 42 --exporter.baseDirectory=./general "${COMMON[@]}" Texas
java "${JAVA_OPTS[@]}" -jar synthea.jar -p 100 -s 43 -cs 43 -a 65-95 --exporter.baseDirectory=./older "${COMMON[@]}" Texas
echo "FHIR bundles written to synthea/general/fhir and synthea/older/fhir"
