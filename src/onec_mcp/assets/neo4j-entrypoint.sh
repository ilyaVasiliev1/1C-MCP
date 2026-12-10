#!/bin/bash
set -eu
# Local Compose secrets keep the host's 0600 root ownership. Neo4j validates
# readability as its service user, so prepare an owned copy in RAM only.
install -d -m 0700 -o neo4j -g neo4j /run/config-graph
install -m 0400 -o neo4j -g neo4j /run/secrets/neo4j_auth /run/config-graph/neo4j_auth
exec /startup/docker-entrypoint.sh "$@"
