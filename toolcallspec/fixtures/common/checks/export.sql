\set ON_ERROR_STOP on
\pset tuples_only on
\pset format unaligned
\set payload `cat /workspace/artifacts/validation.json`
\o /workspace/artifacts/report.json
\i /workspace/report.sql
\o
\set report `cat /workspace/artifacts/report.json`
\o /workspace/artifacts/report-data.js
SELECT 'window.REPORT=' || :'report' || ';';
\o
