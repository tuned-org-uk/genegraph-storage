# Changelog

## 0.73.3 (2026-12-16)

### Changed

- Update `smartcore` to 0.9. Use `smartcore` 0.9 if you pass `DenseMatrix`
  values to or from the storage API.

## 0.73.2 (2026-12-09)

### Changed

- Update `smartcore` to 0.8.0.

## 0.73.1 (2026-12-09)

### Changed

- Update Arrow, Parquet, URL, UUID, Prost, FastLanes, `ordered-float`, and
  `rand` dependency versions.

## 0.73.0 (2026-10-26)

### Added

- Add optional `parquet`, `zarr`, and `npy` features. Parquet and Zarr remain
  enabled by default. NPY is opt-in. NPY supports little-endian C-order
  Float64 and UInt64 arrays, plus rank-2 Float64 dense matrix file I/O.
- Gate Zarr modules and format dependencies. Disabled Parquet and NPY file
  requests return typed unsupported-format errors before output directory
  creation.

### Changed

- Return `StorageError::UnsupportedFormat` for unknown dense-file extensions
  on both load and save paths. The save path previously returned `Invalid`.

## 0.72.1 (2026-10-26)

### Fixed

- Preserve `FixedSizeList<Float32|Float64>` child nullability in Lance
  writes, reads, and collection schema inspection (#147). The writer stores
  the child contract in namespaced protobuf field metadata. Files without
  this metadata retain the official nullable-child default. Official readers
  do not interpret this extension.

## 0.72.0 (2026-09-22)

> Version note: 0.71.0 is intentionally skipped — the arrow/parquet 60.0
> dependency upgrade folded into this release per maintainer decision
> (#145), so no standalone 0.71.0 ships.

Arrow-IPC interop path on `StorageBackend` (#142): `.arrow` file and
`.arrows` streaming artifacts as a first-class interop surface next to the
Parquet path. The codec lives in `src/ipc.rs` (format only — no locks, no
registry logic); both in-tree backends compose it. The surface is gated
behind the `arrow-ipc` Cargo feature (off by default): `arrow` is already
an unconditional dependency, so the gate controls API surface only.

**Added**

- `StorageBackend::save_dense_to_ipc` / `load_dense_from_ipc` (feature
  `arrow-ipc`): exact `DenseMatrix<f64>` round-trip through the Arrow IPC
  file format; the loader accepts `.arrow` and falls back to `.arrows`,
  concatenating batches in order. Defaults are typed
  `UnsupportedFormat` rejections for backends without the path.
- `StorageBackend::open_ipc_stream_writer` (feature `arrow-ipc`):
  incremental-flush stream handle (`crate::ipc::IpcStreamWriterHandle`,
  `write_batch` / `finish`), registry-free like the #106 path tier — the
  stream surface takes no metadata path, so no registry entry is minted.
- `StorageBackend::save_graph_to_ipc` / `load_graph_from_ipc` (feature
  `arrow-ipc`): graph collections through IPC with the canonical
  `graph_record_batch` validation and dataset-level stamping; fixed
  widths per the #142 type mapping (`u32` node ids, `f64` weights).
- Lance path layout: `{instance}_{key}.arrow` / `.arrows`, generation
  scoping through `scoped_generation(n)` works transparently; Zarr
  layout: `{key}.arrow` / `.arrows` under the root. Graph IPC on Zarr
  keeps its typed `UnsupportedFiletype` rejection (the Zarr layer has no
  graph concept; the interop path does not smuggle one in).
- Registry facts for IPC artifacts: `storage_format = "arrow-ipc"` with
  the semantic `CollectionKind` unchanged (`dense` -> vector-space,
  `graph` -> graph). Catalog descriptors now derive `TableDescriptor::format`
  from the leading storage-format token, and `register_table` accepts
  `arrow-ipc` / `arrow-ipc-stream` while keeping its typed rejection for
  anything else.
- `generations::artifact_file_name_ext` / `artifact_file_path_ext`: the
  extension-general naming forms (`.lance` stays the delegated default).
- `StorageError::IPC`: typed Arrow-IPC codec errors (non-exhaustive enum,
  downstream wildcard arms unaffected).

**Changed**

- `TableDescriptor::format` is now derived from the registry entry's
  storage format instead of being hardcoded to `lance`; Zarr entries
  describe as `zzarr` (they never were Lance tables).
- `arrow` / `parquet` bumped 59.3.0 -> 60.0.0 (supersedes #143/#144).
  Arrow 60's schema-metadata `Metadata` port needed no call-site changes
  here (`with_metadata`/`new_with_metadata` take `impl Into<Metadata>`);
  the IPC writer/reader APIs the interop path uses are unchanged and the
  file byte layout is unchanged (the conformance test re-pins it).
  Arrow 60's rebuilt timings exposed a race in the
  `append_registry_refresh_converges_to_the_disk_shape` polling loop: a
  read racing the writer's chunk flush now polls through the transient
  error (bounded) instead of unwrapping it. The pre-existing `pin_*`
  sweep race tests remain documented in #23.

Refs: #142

## 0.70.0 (2026-09-21)

Graph source lineage and a vector-space staleness signal (#140), ported
from Genefold/arro-server#56 (`index_stale`). A graph collection can now
declare the vector space it was built from; the catalog turns that stamp
into a staleness signal that follows the data — re-save the vectors, the
linked graph goes stale; rebuild the graph, it goes fresh again. Layer
rules: the catalog owns lineage reasoning (`Catalog::graph_source`,
`GraphStaleness`); write paths only stamp caller-declared facts, with no
registry reads (no cross-collection tricks). One rule, every format: the
signal reads registry facts only, so it computes identically over Lance
and Zarr registries; Zarr keeps its typed rejection for graph
collections.

**Added**

- `GraphWriteOptions::source` (`graph::GraphSource`): declared lineage,
  stamped as the reserved `source`/`source_rows` metadata on both the
  dataset schema and the registry entry, on registry-coupled and
  registry-free graph saves alike.
- `Catalog::graph_source(name)`: resolves a registered vector-space
  source and its row count.
- `VectorSpaceDescriptor::graph_staleness`
  (`catalog::GraphStaleness`: `Unlinked` / `Fresh` / `Stale` /
  `Unknown`), computed at describe time from current registry facts —
  never persisted, no latch to clear. Without lineage, a
  `num_nodes`/rows mismatch is `Stale` and an agreement is `Unknown`.

**Fixed**

- `source`/`source_rows` joined the reserved collection metadata keys;
  user properties may not shadow them.

Refs: #140, Genefold/arro-server#56

## 0.69.2 (2026-09-15)

Registry-directory write guard for Zarr roots (Genefold/arro-server-rs#14
review). The root scan skipped `{root}/.arro` by node markers, but key
resolution did not reject the name: `save_dense(".arro", …)` could write
`zarr.json` into the kernel namespace (registry file + rendezvous locks)
and the scan would then surface it as a dataset.

**Fixed**

- `clean_rel` now rejects any relative path whose first segment is
  `.arro` with `StorageError::Invalid`. Covers every key-based
  resolution: `dataset_path` (saves) and `dataset_dir` (open, append,
  overwrite, summarize-by-ID). Locked in by
  `dataset_keys_must_not_target_the_kernel_registry_dir`.

Refs: Genefold/arro-server-rs#14, Genefold/arro-server-rs#16,
Genefold/arro-server-rs#26

## 0.69.1 (2026-09-15)

Adds `ZarrStorage::summarize_by_id` (Genefold/arro-server-rs#8): resolve a
dataset ID to its array summary in one call — label check, traversal
guard, existence, and the O(1) node summary. Inherent method (not on the
`ZarrStorageOps` trait) so external implementors keep compiling.

Refs: Genefold/arro-server-rs#8, Genefold/arro-server-rs#26

## 0.69.0 (2026-09-15)

Enforces the genefold-vd concurrency patterns on the Zarr write paths
(Genefold/arro-server-rs#5 review follow-up): dataset writes now compose
the in-process mailbox with a fail-fast cross-process rendezvous flock.

**Added**

- `commit::try_with_dataset_file_lock`: the dataset-write analog of
  `try_with_metadata_file_lock`. Mailbox first (same-process writers
  queue, concurrent in-process appends all succeed), then a `LOCK_NB`
  flock — a foreign holder surfaces `LockWouldBlock` naming the lock
  file before any write. POSIX only; off unix, writes serialize
  in-process only with a one-time warning (LockFileEx escape hatch:
  tuned-org-uk/genegraph-storage#124).
- Zarr rendezvous convention: `{root}/.arro/locks/{dataset_id}.lock`,
  re-derived from the decoded rel path so crafted IDs cannot steer the
  lock outside the kernel namespace. Files carry no data, stay in
  place, and never surface in discovery.

**Changed**

- Creation (`save_dense`/`save_vector`/`save_index`), `append_vectors`
  and `overwrite_vectors` run under the composed lock; creation and
  appends to one dataset now exclude each other across processes too.
- Mailbox keys (commit actor and dataset dir) are lexically absolute
  (`std::path::absolute`): one mailbox per path regardless of spelling.
- The registry shape refresh reads the shape from `zarr.json` inside
  the commit-actor cycle, so refreshes of concurrent appends converge
  to the on-disk truth in any completion order.
- `save_dense_to_file` stays mailbox-only: no root-scoped rendezvous
  exists for raw paths; cross-process callers own their locking
  (documented).

Refs: Genefold/arro-server-rs#5, Genefold/arro-server-rs#26

## 0.68.0 (2026-09-15)

Review fixes for the Zarr vector write paths (Genefold/arro-server-rs#5
review). All four findings land with reproduction tests.

**Fixed**

- `append_vectors`: the registry shape refresh is now best-effort in both
  directions — a registry save failure is logged, never propagated, so a
  failed refresh can no longer surface as an append failure (which would
  make a retrying client append twice). Unregistered keys are not
  republished.
- Dataset creation (`save_dense`, `save_dense_to_file`, `save_vector`,
  `save_index`) routes through the per-dataset write mailbox, so the
  `InvalidState` overwrite rejection is guaranteed under concurrency.
- `clean_rel` rejects segments carrying `--`: a key segment with the
  dataset-ID separator would encode into an ID that decodes to a
  different path. `make_dataset_id`/`decode_dataset_id` is now a
  bijection over creatable keys.
- Root scan: chunk-grid entries that are not `u64` surface
  `UnsupportedFormat` instead of being silently dropped.

**Changed**

- `commit::with_dataset_write_lock` documented: in-process only, raw-path
  mailbox key. `zzarr::append` documented: the resize-publishes-before-
  data crash window is accepted (Python parity).

Refs: Genefold/arro-server-rs#5, Genefold/arro-server-rs#26

## 0.67.0 (2026-09-15)

Adds the Zarr vector write paths (Genefold/arro-server-rs#5): appends and
row overwrites on 2-D arrays through `ZarrStorageOps`, ported from the
Python backend's `append_vectors`/`overwrite_vectors`. Every write runs
under the dataset's write mailbox: concurrent appends to one dataset
serialize with contiguous, non-overlapping start rows (in-process mailbox;
cross-process writers need a flock); different datasets
proceed in parallel.

**Added**

- `ZarrStorageOps::append_vectors`: leading-axis resize + O(M) tail
  write, `(start_row, new_nrows)` return, best-effort registered-shape
  refresh, and no seed requirement (uploaded user trees are
  registry-free).
- `ZarrStorageOps::overwrite_vectors`: validate-all-then-write row
  replacement, shape unchanged, last duplicate wins, `RowUpdate` input
  type.
- `ZarrArray::write_subset` (hyperrectangular store, the read_subset
  counterpart); f64->f32 auto-cast with `Overflow` above the f32 range
  (#51).

**Changed**

- Validation of both write paths runs inside the dataset write lock
  (single phase), which supersedes the Python two-phase TOCTOU
  re-check with a strictly stronger guarantee.

Refs: Genefold/arro-server-rs#5, Genefold/arro-server-rs#26

## 0.66.0 (2026-09-15)

Adds `ZarrStorage` (Genefold/arro-server-rs#4): a `StorageBackend`
sibling of `LanceStorageGraph` over one Zarr root directory. Dense and
scalar artifacts persist as Zarr v3 arrays; operations that do not fit
Zarr trees surface `StorageError::UnsupportedFiletype` and are never
forced. The kernel-owned metadata registry is pinned at
`{root}/.arro/metadata.json` — outside user trees, atomically published,
and never scanned as a dataset.

**Added**

- `zarr_storage` module: `ZarrStorage` backend, the dataset-ID codec
  (`make_dataset_id`/`decode_dataset_id`, Python `base.py` contract),
  and the root scan over v3 `zarr.json` plus legacy `.zarray`/`.zgroup`
  markers (shape, dtype, chunks, fill value, child counts).
- `traits::zarr` child trait `ZarrStorageOps` (`list_datasets`, `open`,
  `summarize`) with `DatasetSummary`/`NodeKind`, the `traits::lance`
  analog.
- `StorageBackend` impl: dense/vector/lambdas/index save-load over Zarr
  trees, kernel registry metadata I/O, `file://` URI helpers, and typed
  `UnsupportedFiletype` for sparse/graph/RecordBatch-collection IO.
- Zarr datasets surface through `Catalog`/`LocalRegistry` via the
  `GeneMetadata` files map (artifact `storage_format` records `zzarr`).

Refs: Genefold/arro-server-rs#4, Genefold/arro-server-rs#26

## 0.65.0 (2026-09-15)

Adds Zarr v3 ("zzarr") array support (#3, tracked as
Genefold/arro-server-rs#3): a new `zzarr` module over the `zarrs` crate
provides Zarr v3 array IO (open, read subsets, write, resize/append)
and the zzarr CSR persistence used by the arro-server index store
(`data.zarr` f32, `indices.zarr`/`indptr.zarr` i64, `meta.json` written
atomically). Conformance is fixture-based: golden arrays written by
Python `zarr` >= 3.0 (bytes + zstd codecs, default chunk key encoding)
live under `tests/fixtures/zarr/` with a `uv` generator script; a `uv`
verifier reads back Rust-written arrays.

**Added**

- `zzarr` module: `open`, `read_subset`, `write_array`, `resize`
  (leading-axis append), `write_csr`, `read_csr`, `CsrMeta`.
- Golden Python-written fixtures and `tests/fixtures/zarr/` tooling.

Refs: Genefold/arro-server-rs#3, Genefold/arro-server-rs#26

## 0.64.1 (2026-09-07)

Aligns the test RNG stack with the tree: smartcore 0.6.14 already
requires `rand ^0.10.1`, so the dev-dependencies pin the same major.

**Changed**

- `rand` 0.9.2 -> 0.10.2 and `rand_distr` 0.5.1 -> 0.6.0 (dev-deps).
  The 0.9 stack (`rand 0.9.5`, `rand_chacha`, `rand_core 0.9.5`) leaves
  the tree; one `rand 0.10.2` remains, matching smartcore's requirement
  and genefold-vd's pins. rand 0.10 moved the convenience methods
  (`random`, `random_range`) from `Rng` to the blanket `RngExt`; the two
  affected test imports follow.

## 0.64.0 (2026-09-07)

Adds the dataset verification inspection primitive (#115, #104 Phase 2):
a consumer `verify` cross-checks a dataset's stamped schema against its
registry descriptor without decoding any column buffer. Modeled on the
downstream verify recipe (Genefold/genefold-vd#58), which cross-checks
loaded shapes; this primitive is the schema-level counterpart.

**Added**

- `lancefmt::verify::DatasetFacts` (#115): the fact set of a dataset
  (`kind`, `rows`/`cols`, `nnz`, `num_nodes`, `weight_type`,
  `node_id_width`, `weighted`). `None` means "do not assert".
  - `from_schema` extracts what a dataset stamps (schema footer only).
  - `from_file_info` / `from_descriptor` derive the expectation from a
    registry entry, following what each writer stamps: sparse artifacts
    carry the shape stamps; RFC-#81 collections carry `kind` (graphs
    carry the graph facts); dense datasets stamp nothing.
- `lancefmt::verify_dataset_schema` (#115): reads the dataset schema
  footer and cross-checks it against `DatasetFacts`. Count mismatches
  surface as `StorageError::DimensionMismatch`, type/semantic mismatches
  as `StorageError::Invalid`; every error names the fact. The first
  mismatch wins.
- `StorageBackend::verify_collection_from_path` and
  `verify_collection` (#115): provided backend surface (async wrapper
  over the lancefmt primitive on the blocking pool). No implementor
  burden, per the #117-2 extension policy.

**Changed**

- The expectation grammar follows the real writer contracts, corrected
  during TDD: dense artifacts stamp nothing (the registry shape is a
  computed fact, not a verifiable stamp), sparse artifacts stamp
  `rows`/`cols`/`nnz`, RFC-#81 collections stamp `kind`, graphs stamp
  the graph facts. The per-filetype derivation prevents over-assertion
  of registry-computed facts.

Refs: #115, #104, Genefold/genefold-vd#58.

## 0.63.0 (2026-09-07)

Acts on the #117 review. The core trait loses its ML-pipeline vocabulary,
one naming grammar replaces five `format!` copies, and the dense file
I/O dispatchers split into per-format helpers. Fixes the Windows CI
failures of the flock-dependent downstream canary.

**Added**

- `ClusteringArtifacts` sub-trait (`traits::clustering`, #117-1): the ten
  clustering artifact methods (`save_centroid_map`, `save_subcentroids`,
  `save_item_norms`, `save_cluster_assignments`, `save_subcentroid_lambdas`
  and their loaders) move off `StorageBackend`. General-purpose implementors
  no longer stub ML-pipeline vocabulary. `LanceStorageGraph` implements the
  sub-trait; clustering callers must import it.
- `generations::artifact_file_name` / `artifact_file_path` /
  `metadata_file_name` / `metadata_file_path` (#117-3): the single naming
  grammar for artifact datasets and metadata registries. `file_path`,
  `metadata_path`, the `FileInfo` stamps and the catalog fallback build
  from it, so the on-disk name and the registered name cannot drift.
- `generations::validate_logical_name` (#117-3): rejects instance names
  carrying the reserved `__g<n>` suffix. `LanceStorageGraph::new` enforces
  it; `scoped_generation` and `spawn` keep minting and accepting
  generation-qualified names through the internal constructor.
- `StorageBackend` trait docs state the extension policy (#117-2):
  consumer-specific vocabulary belongs on extension sub-traits; core-trait
  additions must provide defaults when derivable.

**Changed**

- **Breaking**: `LanceStorageGraph::new` returns
  `StorageResult<LanceStorageGraph>` (#117-3). The reserved-suffix rule is
  enforced early and typed, matching the fail-fast convention (#102).
  Callers add `.expect(...)` or propagate.
- **Breaking**: `StorageBackend` implementors that implemented the
  clustering methods move them to a `ClusteringArtifacts` implementation.
  The core trait shrinks by ten methods.
- `load_graph_from_path_strict` becomes a provided method (#117-2): its
  body was already the strict options call, so implementors only need
  `load_graph_from_path_with_options`.
- `init()` defaults the log filter to `info` (#117-5), matching its
  documented contract. Debug output requires `RUST_LOG=debug`.
- `load_dense_from_file` / `save_dense_to_file` dispatch per extension
  (#117-4); the lance and parquet branches live in module-private helpers
  (`load_dense_lance`, `read_parquet_batches`, `dense_matrix_from_parquet`,
  `save_dense_lance`, `save_dense_parquet`, `checked_dense_batch`).

**Fixed**

- The two api_public tests that depend on a foreign flock holder
  (`downstream_metadata_cycle_runs_under_both_locks`,
  `downstream_try_lock_cycle_maps_contention_to_lock_would_block`) are
  `#[cfg(unix)]`, like the crate-internal flock tests (8272ee5). Windows
  CI no longer panics on the POSIX-only `with_file_lock` convention.

Refs: #117.

## 0.62.0 (2026-09-07)

Removes the unmaintained `paste` proc-macro from the dependency tree
(#121). The crate never used `paste` directly. It arrived transitively
through `parquet` 58.x and `lance-bitpacking` 11.0.0.

**Changed**

- `arrow` and `parquet` move from `^58` to `^59`. arrow-rs dropped the
  `paste` dependency in 59.0.0. The 59.0.0 breaking changes (removed
  deprecations, Thrift metadata internals) do not touch the API surface
  this crate uses.
- `lance-bitpacking` is replaced by `fastlanes` 0.7.2. `fastlanes` is
  the maintained upstream crate that `lance-bitpacking` forked. It uses
  the `pastey` crate, the maintained successor of `paste`. The
  `BitPacking::unchecked_unpack` signature and the 1024-value FastLanes
  block layout are identical, so `src/lancefmt/reader.rs` changes only
  its import. Decode output is byte-identical; the golden-fixture
  conformance suite (official Lance files) verifies this.

**Fixed**

- Removed a stray blank line after `#[cfg(unix)]` in
  `src/tests/test_commit.rs`. The pre-existing failure broke
  `cargo clippy --all-targets -- -D warnings` on `main`.

Refs: #121.

## 0.61.0 (2026-09-03)

Completes the registry-free collections API (#107) and makes the
metadata-only read path first-class (#109), with an opt-in strict graph
read mode (#108). A registry-owning consumer (genefold-vd Workstream B)
can now save and reload scalar collections with no GeneMetadata I/O and
no hand-written schema metadata, gate on dataset kind/stamps without a
full columnar scan, and detect the unstamped-`num_nodes` hazard at the
API instead of silently resizing.

**Added**

- `save_scalars_to_path` / `load_scalars_from_path` (#107): registry-free
  scalar collection I/O mirroring the reader's exact contract. A single
  non-nullable `Float64` column (neutral default name `lambda`), dataset
  stamped `kind = vector-space`, parent dirs created, no `GeneMetadata`
  read or write. `load_scalars` now delegates to the path-based reader.
- `lancefmt::read_schema` (#109): metadata-only dataset read that parses
  the flat schema (fields + KV metadata) from the newest manifest without
  decoding any column buffers; matches `scan_all(...).schema()`. Surfaced
  on the backend as `collection_schema_from_path` / `collection_schema`.
- Strict graph read mode (#108): `GraphReadOptions` with a `strict` flag,
  plus `load_graph_from_path_with_options` and the
  `load_graph_from_path_strict` convenience variant. Strict mode rejects
  datasets without a `num_nodes` stamp with a typed `StorageError::Invalid`
  (instead of silently resizing to `max_id + 1`) and validates the
  `src`/`dst`/`weight` column names, positively identifying pre-collections
  triplet artifacts (`row`/`col`/`value`) rather than positionally coercing
  them. The tolerant default is unchanged (the compat shim).

**Changed**

- `load_scalars` is now a thin delegate over `load_scalars_from_path`;
  the kind gate and single-column/`Float64|Float32` validation are shared.
- **Breaking**: `StorageBackend` gains the required registry-free methods
  `save_scalars_to_path`, `load_scalars_from_path`,
  `load_graph_from_path_with_options`, `load_graph_from_path_strict` and
  `collection_schema_from_path` (four of which have no default
  implementation), so external implementors of the trait must add them.
  `collection_schema` is provided with a default implementation.

Refs: #107, #108, #109, Genefold/genefold-vd#46.

## 0.60.0 (2026-09-03)

First catalog-complete release line (#106): the catalog contract
(#75 M-C1) becomes end-to-end adoptable — catalog-owning consumers
(genefold-vd Workstream B) can save and load collections with no
GeneMetadata I/O through the registry-free collection writers, graph
weights are schema-declared (`f64` default) with an opt-in compliance
range, and scalar collections are uniformly loadable. Version jumps
from 0.53.x to mark the milestone.

**Fixed**

- Restored artifact-first ordering in `save_vectors_with` /
  `save_graph_with`: the registry publish (through the commit actor) is
  the single commit point, so a live registry entry only exists once the
  artifact is durable at its final location. The 0.53.0 ordering
  (registry before artifact) could commit entries pointing at artifacts
  whose write then failed — worse than the unreferenced residue left by a
  failed publish, which discovery never treats as live and which a later
  sweep reclaims. Regression-guarded by a test that forces the artifact
  write to fail and asserts the registry file is untouched with no live
  entry; the residue case (failed publish) is pinned as the documented
  crash-recovery contract (orphan sweep, never a compensating rewrite).
- `load_scalars` enforces the logical collection kind (#106 review): the
  dataset must be stamped `kind = vector-space`; missing or mismatched
  kinds are rejected (physical shape determines decodability, the
  logical kind determines semantic validity). Legacy scalar writers
  (`save_primitive_column`: lambdas, norms, vectors, indices, centroid
  maps, cluster assignments) now stamp the dataset-level kind, matching
  the registry-level `for_filetype("vector")` shim.

**Changed**

- Graph weight ranges are an opt-in compliance check, not a
  storage-layer assumption (#106): `GraphWriteOptions::weight_range:
  Option<(f64, f64)>` asserts that every weight already lies in the
  declared closed interval (e.g. `Some((0.0, 1.0))` for producers that
  normalize upstream) and rejects violations — NaN lies in no interval —
  with `Invalid`; inverted intervals are rejected configurations. With
  no range declared the crate persists weights faithfully:
  data-independent normalization transforms (`x/(1+x)`, `1-exp(-x)`,
  `atan(x)/(π/2)`) belong to the producer (tracked in
  Genefold/genefold-vd#51), and
  dataset-wide min-max normalization is incompatible with immutable
  generations anyway. The f32 width keeps its #51 narrowing guard:
  finite values beyond the f32 range surface `Overflow`, inexact
  narrowings `Invalid`, infinities narrow bit-exactly and NaN is
  preserved as NaN (classification semantics; full bit-exactness
  requires the f64 width).

**Docs**

- Corrected the `graph.rs` module-level width defaults (`f64` weights,
  not `f32`); README documents the faithful-persistence contract, the
  opt-in `weight_range` check and the failure semantics (single commit
  point, orphan sweep for residue).

## 0.53.0 (2026-09-03)

Collections adoption blockers for genefold-vd Workstream B (#106,
follow-up to the RFC #81 collection API).

**Added**

- Schema-declared graph weight widths (#106): `GraphWriteOptions::weight_type`
  (`WeightType::{F64, F32}`) mirrors `NodeIdWidth`. The default `f64`
  width matches the legacy sparse-matrix `value` column — an f64 CSR
  (laplacian, adjacency) round-trips bit-identically through
  `save_graph`, exactly like through `save_sparse`. The explicit `f32`
  width halves the storage bytes for memory-bound consumers but rejects
  weights that cannot be stored exactly (`Invalid` with guidance towards
  `WeightType::F64`; out-of-range values surface `Overflow`) instead of
  silently narrowing them — the #51 invariant, float edition. `GraphEdge`
  weights are `f64` at the API boundary (losslessly upcast from `f32`
  storage on load), the width is stamped into the dataset schema metadata
  and the registry properties (`weight_type`), and `StoredGraph` reports
  it. This resolves the RFC #81 open question ("Weights: Float64 only, or
  allow Float32?") with "both, schema-declared, f64 default".
- Registry-free collection writes and path-based readers (#106):
  `save_vectors_to_path` / `save_graph_to_path` validate, stamp
  dataset-level collection metadata (kind, layout facts, user properties)
  and write the dataset at an explicit path with **no `GeneMetadata`
  read or write** — registry ownership stays with consumers that run
  their own metadata file (e.g. an ArrowSpaceMetadata commit pointer at
  the instance metadata path). Counterparts
  `load_vectors_from_path` / `load_graph_from_path` complement the
  already registry-free name-based readers. Guarded from the external
  consumer view in `tests/api_public.rs`.
- Scalar collection reader `load_scalars` (#106): a single
  `Float64|Float32` column (lambdas, norms, ...) loads as `Vec<f64>`
  (lossless upcast), so every `kind=vector-space` collection is uniformly
  loadable instead of requiring the legacy fixed-key readers.

**Changed**

- `save_vectors_with` / `save_graph_with` commit the registry entry
  **before** writing the artifact (the `save_sparse` ordering): a failed
  registry step no longer leaves a stray orphan artifact behind (#106,
  spike-verified on a consumer directory whose metadata path holds a
  foreign document).
- **Breaking**: `GraphEdge::weighted` takes `f64` (was `f32`;
  `f32`-origin values pass as `f64::from(w)` and keep round-tripping
  bit-exactly through the default `f64` store); `GraphWriteOptions` and
  `StoredGraph` gain the `weight_type` field; `StorageBackend` gains the
  required registry-free methods above.

## 0.52.0 (2026-09-02)

**Added**

- Non-blocking file-lock variants for fail-fast consumer RMW cycles
  (#105, follow-up to #100): `commit::try_with_file_lock(lock_path, f)`
  and `commit::try_with_metadata_file_lock(metadata_path, cycle)` take
  the same lock files with the same hold scopes as their blocking
  counterparts, but acquisition is non-blocking (`flock(LOCK_EX |
  LOCK_NB)`): on contention the call returns immediately with the new
  distinctly matchable `StorageError::LockWouldBlock { path }` naming
  the lock file, instead of parking the waiter on the blocking pool.
  Advisory (cooperating-writers-only) and rendezvous-point semantics
  (lock file created on demand, left in place) are unchanged and
  documented next to the blocking forms; off unix the try forms fail
  with `StorageError::UnsupportedFormat`.

## 0.51.0 (2026-09-02)

Consumer-review follow-ups from the genefold-vd adoption line
(genegraph-storage #100, #101, #102).

**Added**

- `commit::with_commit_actor` is public: downstream consumers running
  their own metadata read-modify-write cycles serialize against the same
  per-path in-process commit actor the `save_*` registry paths use
  (#100).
- Cross-process arbitration convention (#100): `commit::with_file_lock`
  (advisory `flock`, hold scope = the closure, runs on the blocking
  pool; typed `UnsupportedFormat` off unix) and
  `commit::lock_file_for_metadata` (`{metadata-stem}.lock` next to the
  metadata file). Contract documented in the `commit` module docs and
  the README; `tests/api_public.rs` guards the public surface by
  compiling the crate as an external consumer.

**Changed**

- `generations::write_json_atomic` fsyncs the parent directory after the
  rename, and on a freshly created parent the new directory (and its
  parent) as well, so the metadata commit pointer survives a post-rename
  crash (#101). The directory-fsync helper moves from the lancefmt
  writer to `generations::fsync_dir` as the shared discipline; bare
  filenames (`parent() == ""`) resolve to `.` and keep working.
- `StorageBackend::save_sparse` rejects `nnz=0` matrices early and typed
  (`StorageError::Invalid` — "fully disconnected: adjacency nnz=0")
  before the metadata commit cycle and any artifact write, so a
  disconnected graph leaves no partial directory behind (#102). The
  lancefmt writer's empty-batch guard remains as the format-layer
  backstop.

## 0.26.0 (2026-09-02)

Transactional generations: the durability layer for append-style writers
(genegraph-storage #93, RFC #81 phase P5). Lessons taken from
Migorithm/duva: immutable segments + a single atomic commit pointer.

**Added**

- `generations` module: `{logical}__g{N}` generation naming/parse helpers,
  `list_generations` (committed only — a generation without a metadata
  file was never committed), `list_artifact_generations` (committed +
  orphaned, for sweeps), `delete_generation` (prefix-exact removal of a
  generation's artifacts and metadata), `write_json_atomic` (tmp + fsync +
  rename — the only sanctioned way to publish a metadata file).
- `LanceStorageGraph::scoped_generation(n)`: a handle routing artifact IO
  at `{logical}__g{n}_{key}.lance` with the per-generation metadata file
  as commit pointer; logical identity recoverable via
  `generations::logical_name`.

**Changed**

- `StorageBackend::save_metadata` (default impl) now publishes atomically
  via `write_json_atomic` instead of an in-place write that could be
  observed half-written after a crash.

## 0.25.0 (2026-09-02)

Version line for the post-M5 development cycle (in-house Lance v2.1
implementation shipped and verified in 0.20.0; see #75 close-out and
RFC #81 for the generic vector-space + graph storage plan).

**Removed**

- The `official-lance` feature (M5 transition escape hatch) after one
  release cycle, and the `lance` dev-dependency itself: the crate no
  longer references the official lance crate anywhere in its dependency
  graph (#75 M5 plan). Interop conformance is now fixture-based — the
  golden fixtures written by the official crate (0.13.2) are read back
  by the in-house reader's suite; the fixture generator and
  official-reader round-trip tests were pruned with the dev-dependency.

**Added**

- Ergonomic metadata construction: `GeneMetadata::{new, with_base,
  with_dimensions, add_file, new_fileinfo}` are now inherent methods,
  so the common construction chain no longer requires importing the
  `Metadata` trait (the trait remains for generic code).
- (cycle opens) RFC #81: named collections, generic dense vector
  widths, first-class graph storage (edges + weights), vector-space to
  graph linkage.

## 0.20.0 (2026-09-02)

The in-house Lance milestone (#75 M4 + M5 + M-C1): the default build no
longer depends on the official `lance` crate.

**Breaking**

- `lance` moved out of the default dependency tree (now an optional
  dependency behind the new `official-lance` feature, plus a
  dev-dependency for conformance tests). The default build runs the
  in-house Lance v2.1 implementation (`lancefmt`) for all
  `StorageBackend` I/O. Runtime dependency graph: **542 -> 208 packages;
  datafusion family 30 -> 0**; the only remaining lance-family crate is
  the `lance-bitpacking` leaf.
- New runtime dependencies: `prost`, `prost-types`, `lance-bitpacking`
  (all Apache-2.0).

**Added**

- M4: `lancefmt` overwrite semantics — writing to an existing dataset
  creates a new manifest version (`N+1.manifest`, updated version hint)
  whose fragment set replaces the previous one; readers (ours and
  official) always land on the latest version.
- `Int64` column support in `lancefmt` (schema, writer, reader incl.
  InlineBitpacking decode) — needed by `save_cluster_assignments`.
- M-C1: catalog contract (`src/catalog.rs`): `TableDescriptor` +
  `Catalog` trait mirroring the Lance Namespace / Polaris Generic Table
  API shape (`name`/`format`/`base-location`/`properties`), with
  `LocalRegistry` implemented over the existing JSON metadata registry
  (standards-hygiene per decision D1 in #75; no catalog server client).

**Changed**

- `LanceStorage::write_lance_batch_async` /
  `read_lance_all_batches_async` run `lancefmt` on the blocking pool by
  default; the `official-lance` feature restores the previous behavior
  during the transition cycle.

## 0.13.3 (2026-09-02)

## 0.13.3 (2026-09-02)

**Added**

- M1: in-house Lance v2.1 **writer** (`lancefmt::write_dataset`) for the
  artifact schema subset (`Float64`, `UInt32`, `FixedSizeList<Float64>`,
  non-null): MiniBlock pages with Flat value compression, manifest v1 with
  inline Overwrite transaction, txn file, version hint. Byte-layout mirrors
  the official writer.
- M2: in-house Lance v2.1 **full-scan reader** (`lancefmt::scan_all`):
  manifest open, footer parse, MiniBlock chunk walk; decodes Flat,
  InlineBitpacking (FastLanes via `lance-bitpacking`) and FixedSizeList
  value compressions over all-valid repdef layers.
- 3-way interop proof (15 tests): ours->ours round-trips, official lance 11
  reads our files, our reader reads the official golden fixtures.
- Arrow schema <-> `lance.file.Field` mapping (logical types `double`,
  `uint32`, `fixed_size_list:double:N`) incl. schema-metadata round-trip.
- Generated protobuf types committed under `src/lancefmt/pb/` (prost 0.14,
  provenance headers; consumers need no `protoc`); vendored
  `transaction.proto`.

**Changed**

- New runtime dependencies: `prost`, `prost-types`, `lance-bitpacking`
  (all Apache-2.0; `lance-bitpacking` is a leaf crate).

**Notes**

- `StorageBackend` still routes to the official `lance` crate; the swap to
  `lancefmt` internals is M5 of #75.
- Encodings outside the supported subset are rejected with
  `StorageError::UnsupportedFormat` (never guessed, per #75).

## 0.13.2 (2026-09-02)

**Added**

- M0 of the in-house Lance format plan (#75, re-scoped; framing in #74):
  `lancefmt` module pinning the **Lance v2.1 spec** with vendored protobuf
  definitions (Apache-2.0, from lance 11.0.0, provenance in
  `src/lancefmt/protos/README.md`) and a root `NOTICE`.
- Conformance harness: golden fixtures generated by official lance 11 for our
  artifact schemas (`float64_nonnull`, `float64_multipage`, `uint32_nonnull`,
  `fsl_f64_nonnull`, `sparse_triplet_meta`) plus round-trip tests; fixture
  generator is an explicit `--ignored` test.
- Conformance finding recorded: the official writer does not preserve
  FixedSizeList child-field nullability; documented and tolerated in tests.
- Dependency baseline recorded on #75 (512 crates on main; 30 datafusion
  family, 19 lance family) — re-measured at M5.

**Fixed**

- Windows CI: `test_path_to_uri_absolute_missing_path_is_ok` is now
  platform-aware (drive-letter absolute paths, `file:///C:/...` URIs).

No runtime behavior changes in this release: the `lancefmt` module is
spec + data + tests only. Writer/reader land in M1+M2 (#78), the
`StorageBackend` swap in M5.

## 0.13.1 (2026-09-01)

Issues #45-#55: no more panics in library code; typed errors for all
recoverable conditions.

**Breaking**

- `StorageError` is now `#[non_exhaustive]` and gains variants
  `InvalidState`, `UnsupportedFormat`, `UnsupportedFiletype`,
  `DimensionMismatch { expected, found }`, `Overflow` (#53). Downstream
  `match` expressions need a wildcard arm.
- `FileInfo::which_format` / `FileInfo::which_filetype` return
  `StorageResult<String>` instead of panicking on unknown input (#45).
- `FileInfo::new` returns `StorageResult<Self>`;
  `Metadata::new_fileinfo` returns `StorageResult<FileInfo>` (#45).
- `LanceStorageGraph` fields `_base`/`_name` renamed to `base`/`name`
  (pub(crate) only, no public API impact) (#55).

**Fixed**

- `validate_initialized` returns `StorageError::InvalidState` on metadata
  path mismatch instead of `assert_eq!`-panicking (#47).
- `from_sparse_record_batch` returns `StorageError::DimensionMismatch`
  instead of panicking on schema/storage metadata disagreement (#46).
- `path_to_uri` propagates path resolution failures (permissions, symlink
  loops) as `StorageError::Io`; only `NotFound` still falls back to the
  given absolute path (fresh saves) (#48).
- `save_index` / `save_centroid_map` reject `usize` values above `u32::MAX`
  with `StorageError::Overflow` instead of silently truncating (#51).
- `save_metadata` / `load_metadata` / `GeneMetadata::read` use `tokio::fs`
  instead of blocking `std::fs` inside async fns (#49).
- `load_dense_from_file` parquet path runs on `tokio::task::spawn_blocking`
  instead of blocking the executor (#52).

**Changed**

- Duplicated save pattern across `save_lambdas`, `save_vector`,
  `save_index`, `save_centroid_map`, `save_subcentroid_lambdas`,
  `save_item_norms`, `save_cluster_assignments` consolidated into
  `LanceStorage::save_primitive_column` (~150 lines removed) (#50).
- README quickstart fixed (wrong imports, invalid tuple syntax, wrong
  method order); equivalent example added as a run-on-every-`cargo test`
  doc-test on `LanceStorageGraph` (#54).

## 0.13.0 (2026-09-01)

**Breaking**

- `lance` upgraded 6.0.0 -> 11.0.0 (arrow/parquet stay ^58). Files written by
  0.12.x are readable; re-verify downstream builds against lance 11.
- `StorageBackend::path_to_uri` now returns `StorageResult<String>`:
  relative paths are rejected with a typed error instead of being joined
  against cwd / CARGO_MANIFEST_DIR; existing paths canonicalise; absolute
  non-existing paths are allowed (fresh saves). `basepath_to_uri` fallible.
- `LanceStorage::read_lance_first_batch_async` removed from the trait.
- `smartcore` pinned to 0.6.14 to align with arrowspace 0.26 / genefold-vd
  (single smartcore tree across the boundary; DenseMatrix/CsMat cross it).

**Fixed**

- G2: all 8 artifact load paths read ALL batches (previously truncated at
  the 8192-row scan batch boundary). Repro tests: 10k lambdas, 10k-nnz sparse.
- G7: typed `path_to_uri` via `url::Url::from_file_path` (no lossy fallbacks).

**Consumers**

- genefold-vd adoption pending (Genefold/genefold-vd#23 Workstream B);
  latentfold-core must adapt to the fallible `path_to_uri`.
