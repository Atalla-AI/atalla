---
name: atalla-sql
description: Explore datasets with restricted read-only SQL. Use for questions answerable by a SELECT over local files.
---

# atalla-sql

`atalla sql query "SELECT ..." -t name=path --json`

One SELECT or CTE only. Writes, ATTACH, COPY, extensions and other files are refused; do not try to work around a refusal.
