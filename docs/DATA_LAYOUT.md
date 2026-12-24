# Data Layout

Shared downloaded A-share metadata is stored outside the project checkout:

`D:/tool/dataset/a_share_metadata/`

Files are plain JSONL snapshots named `metadata_YYYY-MM-DD.jsonl`, with
`manifest.json` recording source, row count, fields, and retrieval time. Failed
downloads are appended to `download_errors.jsonl`. The project contains the
download code only; it does not copy the shared data into Git or the project
directory.
