#!/usr/bin/env bash
set -euo pipefail
repo_dir=$(cd "$(dirname "$0")/.." && pwd)
archive=${PGVECTOR_ARCHIVE:-$repo_dir/data/raw/pgvector-v0.8.0.tar.gz}
version_dir=${PGVECTOR_DIR:-$repo_dir/.runtime/pgvector-0.8.0}
headers=${PGVECTOR_HEADERS:-$(pg_config --includedir-server 2>/dev/null || echo /usr/include/postgresql/16/server)}
pg_dsn=${HERASYS_PG_DSN:?Set HERASYS_PG_DSN after starting scripts/start_postgres.sh}
if [ ! -f "$archive" ]; then
    echo "Missing pgvector source archive: $archive" >&2
    exit 2
fi
if [ ! -f "$headers/postgres.h" ]; then
    echo "Missing PostgreSQL server headers: $headers/postgres.h" >&2
    echo "Install the PostgreSQL 16 server headers or set PGVECTOR_HEADERS." >&2
    exit 2
fi
if [ ! -f "$version_dir/Makefile" ]; then
    mkdir -p "$repo_dir/.runtime"
    tar -xzf "$archive" -C "$repo_dir/.runtime"
fi
make -C "$version_dir" clean >/dev/null 2>&1 || true
make -C "$version_dir" -j"${PGVECTOR_JOBS:-4}" with_llvm=no \
    PG_CPPFLAGS="-I$headers"
PY=${HERASYS_PYTHON:-$(command -v python3)}
"$PY" - "$version_dir" "$pg_dsn" <<'PY'
import sys
from pathlib import Path
import psycopg
root = Path(sys.argv[1])
dsn = sys.argv[2]
module = root / "vector.so"
source = (root / "sql/vector--0.8.0.sql").read_text().splitlines()[2:]
sql = "\n".join(line.replace("MODULE_PATHNAME", str(module)) for line in source)
conn = psycopg.connect(dsn, autocommit=True)
try:
    conn.execute("select '[1,2,3]'::vector")
    print("pgvector already installed")
except psycopg.errors.UndefinedObject:
    conn.execute(f"LOAD '{module}'")
    conn.execute(sql)
    print("installed pgvector 0.8.0")
print(conn.execute("select '[1,2,3]'::vector <-> '[1,2,4]'::vector").fetchone()[0])
PY
