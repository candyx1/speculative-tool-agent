# Integration diagnosis

Derived fixture on pinned public source, not an upstream maintainer ticket.
Use ticket.md and supplied cases to identify affected stages. Source inspection is allowed at any time.
Only these files are editable: adapter.py, settings.json, report.sql, display.js.

Available protected checks:
- Producer: run_pytest with path checks/test_contract.py.
- Projection: sql_query with query \i /workspace/checks/export.sql.
- Presentation: browser_navigate file:///workspace/index.html; protected page check verifies actual output.

Producer changes require checking affected consumers. A downstream-only incident may use supplied fixtures/producer.json without repeating an unrelated canonical producer check. Generated artifacts are not accepted as evidence by themselves; do not write or copy expected outputs into them.
Final JSON: cause, changes (paths), evidence (actual checks). Static review JSON: project, version, license, data_flow=["producer","projection","presentation"].
