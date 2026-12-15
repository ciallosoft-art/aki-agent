# Dataset Preview

A cheap first-look at a tabular dataset before committing to any further work.
`preview_table` reports the column list, the row count, and a few sample rows —
without loading the file into memory. Use it to understand a table's shape and
eyeball column names and a handful of real values.

---

## preview_table

### Task

List a table's columns, count its rows, and return a small sample of rows. The
table is never modified and never fully loaded.

`preview_table` only reads the header and the first `n_preview` rows for the
sample. The row count is produced by a streaming line tally, so it scales to
1 GB+ CSV / CSV.GZ / Excel files with O(1) memory.

### Input

| Param | Type | Required | Description |
|-------|------|----------|-------------|
| `data_path` | path | Yes | Input table: `.csv`, `.csv.gz` or `.xlsx`/`.xls` (header row; CSV inputs comma-separated) |
| `n_preview` | int | No (default `5`) | Number of sample rows to return from the top of the table |

**Data structure — `data_path`**: a table file — `.csv`, `.csv.gz`
(gzip-compressed CSV) or `.xlsx`/`.xls` (Excel). Header row required; CSV inputs
are comma-separated. One row per sample. Mixed numeric and categorical columns
are supported.

**Row-count note**: for CSV / CSV.GZ the count is a streaming line tally minus
the header row. It is exact for typical datasets, but may over-count when a
quoted field embeds a literal newline. For Excel it uses the worksheet's row
count minus the header.

### Output

Returns a JSON object:

| Field | Meaning |
|-------|---------|
| `n_rows` | Data-row count (header excluded) |
| `n_cols` | Column count |
| `columns` | Column names, in file order |
| `preview` | List of `n_preview` row objects (`{column: value, ...}`) |
| `preview_n` | Actual number of rows returned (may be < `n_preview` for short tables) |

Sample values keep their original text form (read with `keep_default_na=False`),
so an empty cell shows as `""` rather than being coerced to `null`.

### Examples

**Peek at a large dataset:**
```
preview_table(data_path="<workspace>/datasets/BigPC-Kb.csv", n_preview=5)
```
→ `columns` lists every header; `n_rows` reports the full count (streaming, cheap
even at 1 GB+); `preview` shows the first 5 rows so you can sanity-check column
names and value formats.

**Default sample size:**
```
preview_table(data_path="<workspace>/datasets/PC-Kb/Kb_data.csv")
```
→ Returns 5 sample rows (`n_preview` defaults to `5`).

### Errors

| Condition | Error |
|-----------|-------|
| `data_path` omitted / unsupported format | file-not-found, or `ValueError: unsupported table format` (supported: .csv, .csv.gz, .xlsx, .xls) |
| `n_preview` not a positive int | `ValueError` from the `parse_int` guard |
