#!/bin/bash
set -eu
# Read inside the container. Password is not included in the command-line arguments.
IFS= read -r neo4j_auth_value < /run/config-graph/neo4j_auth
export NEO4J_USERNAME="${neo4j_auth_value%%/*}"
export NEO4J_PASSWORD="${neo4j_auth_value#*/}"
unset neo4j_auth_value
if [ "$#" -eq 0 ]; then
    set -- 'RETURN 1 AS ok'
fi
exec cypher-shell -a bolt://localhost:7687 -d neo4j --non-interactive --format plain "$@"
