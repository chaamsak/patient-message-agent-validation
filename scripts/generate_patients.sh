#!/usr/bin/env bash
# Generate the synthetic patient population with Synthea (needs Java 17+).
# Fixed seeds so the same 108 patients come out every time.
set -euo pipefail
mkdir -p synthea && cd synthea
if [ ! -f synthea.jar ]; then
  curl -L -o synthea.jar \
    https://github.com/synthetichealth/synthea/releases/download/master-branch-latest/synthea-with-dependencies.jar
fi
java -jar synthea.jar -p 100 -s 42 -cs 42 \
  --exporter.baseDirectory=./output \
  --exporter.fhir.export=true \
  --exporter.ccda.export=false \
  --exporter.hospital.fhir.export=false \
  --exporter.practitioner.fhir.export=false \
  --exporter.years_of_history=10 \
  Texas
echo "FHIR bundles written to synthea/output/fhir"
