#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/../.local/elasticsearch-9.6.0"
export ES_JAVA_OPTS="-Xms1g -Xmx1g"
exec ./bin/elasticsearch \
  -Ecluster.name=arcadia-local \
  -Ehttp.host=127.0.0.1 -Ehttp.port=9200 \
  -Etransport.host=127.0.0.1 -Etransport.port=9300
