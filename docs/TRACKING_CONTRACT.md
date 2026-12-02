# Tracking contract v1: ids, records, links, statuses

One id per thing, and the links from images to label versions, review batches, inference checks, datasets, runs and models.
This extends [LABEL_CHANGES.md](LABEL_CHANGES.md) (contract v1: edit records → `lv_*` → `changes.jsonl`) and doesn't change any of its fields.
Registry style follows `batches.jsonl` ([INFERENCE_CHECK.md](INFERENCE_CHECK.md)):
- append-only JSONL, with one record per line;
- each line repeats the whole record, so the **last line per `id` is current**;
- lines are never rewritten.

- Schemas: `registry/schemas/<entity>.json` (draft 2020-12). Samples: `registry/samples/<entity>.jsonl`.
- Checker: `python registry/validate.py [--jsonl f ...] [--report out.json] [--verbose]`.
  - It is read-only and refuses a `--report` path under a protected root (`data_utils/config.protected_roots()`: Box and the processing datasets).
  - Tests: `python -m unittest discover -s registry/tests`.
- Every entity record carries `schema: "<entity>/1"`, `id` and `logged` (ISO time of the line). Optional: `recorded_by` (`<tool> <git sha>` or `backfill:<importer> <sha>`), `note`, `via`.
  - `via` (round 9): the agent that wrote the line (e.g. `"claude"`, `^[a-z][a-z0-9_-]{0,31}$`); absent when a person ran the command. The responsible person stays in the line's own field (`status_by`, `who`, ...); together they display as "claude for pujan" (`registry/actor.py` `label()`).
  - Source: `$CRYOEV_VIA` (set only in Claude Code sessions). `registry.append` / `set_status` / `new_job` and the importer read it when no `via` argument is passed (`via=None` = none), so the CLI commands and any script an agent runs (`jobs/sync.py`, `dataset_from_lv`, `predict_set`, ...) are stamped. Servers remove both variables in `main()`, and `tools/services.py` starts every child without them. The person: `--who`, else `$CRYOEV_FOR` (a `people.json` id), else the command's old default.
  - Format marker: the first line with `via` / `status_via` writes `<registry>/FORMAT.json` `{"min_reader": 2}`. Writers and the importer refuse a registry whose `min_reader` is above their own reader version.
  - `registry.append(record, via=...)` always drops a `via` the record arrived with, so a line copied from an agent's line (a later `set-status`, an importer carry-forward) never credits the agent with a person's write.
  - The importers' no-change check ignores `via` (as `logged` / `recorded_by`): who ran the import is not a change, so a rerun appends 0 whoever runs it.
  - `status_via` (envelope, next to `status_by`): the agent that set the explicit status. `set-status` writes it (absent when a person sets the status); it travels with `status_by` wherever that is carried (set-status's own copy, the importers), so an agent-set status keeps reading "claude for pujan" after later lines, and a person's new status clears it. `append()` never strips it. Display: `status_by` pairs with `status_via`, never with the line's `via` (`actor.label_of`).
  `label_change/1` is the existing `changes.jsonl` row. It is unchanged and has no envelope.

## Ids
| Entity | Id format | Example | Comes from |
|---|---|---|---|
| image | **stem** = `image_key(name)` = `rf_key(stem_of_name(name))`: the extension is joined by `_`, and runs of spaces/hyphens become `-` | `20260126-MDA-MB-KH__2_square143_hole73_0_hm_png`, `0004_Jul30_jpg` | Already in use as the key: pull `extra.name`, `changes.jsonl.image`, tracking CSVs, and export file names before `.rf.<hash>`. Session tiles: MANIFEST `output_name`. Helpers: `registry/ids.py` |
| session | `YYYYMMDD` or `YYYYMMDD-N` (second session that day) | `20261027`, `20260827-2` | Folder in `Cryo-image-processing`. Pre-manifest sessions use the tracker "Session date" and record `date_basis`. The master CSV keys rows by date: a `-N` session owns the rows whose `key_source` names its folder (`validate.master_folder`), and only it gets those slots |
| grid | inventory **Grid#** (≥ 4 digits) | `2602` | Tracker "Cryo Grids" `Grid#` = master `inventory_id`. The scope cassette slot is not an id: it is `session_grid` on image/session |
| roboflow_image | Roboflow id (20 alphanumeric) | `rLVhwdZNhLMotG5BPhpj` | Pull `extra.roboflow_id`, upload MANIFEST `roboflow_id` |
| pull | `roboflow_pull_<YYYYMMDD_HHMM>` | `roboflow_pull_20261029_1811` | Folder name (`CryoAI-laptop/`) |
| roboflow_export | Folder name under `CryoAI/training images/` | `roboflow - 20261028 cryoai v5 S1` | Roboflow version download, or a re-split of one (`derived_from`) |
| label_version | `lv_<YYYYMMDD_HHMM>` | `lv_20261030_0909` | LABEL_CHANGES.md (unchanged) |
| review_package (review batch) | data.js `id`. **Must equal the folder name and be unique.** Parts are `<parent>_part<N>` | `prelipo_v5F5_review_v2_part3` | `build_review_package.py` |
| inference_check | `batch_id` = `<session>_<model>_<YYYYmmdd-HHMMSS>` | `20261027_v5_evnonev_y8m_20261029_20261030-090300` | `inference_check.py stage` |
| dataset | `training outputs/` folder name (= `run_experiments.py --dataset`) | `roboflow_20261028_cryoai_v5_S1_evnonev` | Dataset build step |
| job_bundle | zip stem `<dataset>__job_<YYYYmmdd-HHMMSS>` | `…_evnonev__job_20261030-140000` | `make_job_bundle.py` |
| run | Run folder name `<YYYY-MM-DD_HHMMSS>_y<v><size>_<imgsz>_<batch>b_<epochs>ep_Run_<N>` (probes: `…_probe_…`) | `2026-10-29_054810_y8m_1440_8b_300ep_Run_15` | `run_experiments.py`. The config can be parsed from the name (`ids.parse_run`) |
| model | `models.yaml` key. New ones use `v<N>_<tag>_<arch>_<YYYYMMDD>` | `v5_evnonev_y8m_20261029` | `models/models.yaml` |
| person | `people.json` id | `pujan` | Roster (LABEL_CHANGES.md) |

## Records: required fields (beyond `schema`, `id`, `logged`)
| Record | Required | Notable optional |
|---|---|---|
| `image/1` | `session`, `grid`, `rf_id` (each may be null) | `rf_name`, `output_name`, `session_date_basis`, `session_grid`, `montage`, `source_file` (MANIFEST: the montage tile it was made from), `position`, `nm_per_px`, `md5`, `duplicate_of`, `copy_of` (upload copies) |
| `session/1` | `date`, `date_basis` (folder/tracker/inferred), `status` | `session_grids` (slot → Grid#), `local_folder`, `sample_labels` (slot → label), acquisition summary (see Raw imaging: `instrument` = scope model name, `magnification`, `pixel_size_a`, `defocus_um`, `target_defocus_um`, `dose`, `voltage_kv`, `binning`, `acq_dates`, `n_mdoc`, `n_imaging`, `n_other`, `other_magnification`, `acquisition_gap`), `box_folder`, `tracker_status` |
| `grid/1` | `sample` | `replaced_by`, master CSV fields (see Raw imaging: `sample_label`, `project`, `prep_date`, `grid_type`, `replicate`, `glow_discharge`, `storage`, `n_montages`, `notes`, `flags`), `discarded`, `imaged` |
| `roboflow_image/1` | `stem`, `project` | `split`, `tags`, `uploaded`, `upload_batch`, `first_seen_pull`, `deleted` |
| `pull/1` | `path`, `project`, `created`, `n_images`, `coco_sha256` | `image_set` |
| `roboflow_export/1` | `path`, `counts` | `rf_version`, `derived_from`, `split_method`, `split_file`, `classes` |
| `label_version/1` | the version.json fields from LABEL_CHANGES.md, plus `status` | `labels_sha256`, `supersedes`, `superseded_by`, `pushed_to` |
| `review_package/1` | `path`, `kind` (review/sandbox/control/part), `base`, `base_kind` (pull/export/prediction_set), `n_images`, `built`, `status` | `parent`, `parts`, `model`, `run`, `predictions_dir`, `flag_conf`, `reviewers`, `n_edit_records` |
| `inference_check/1` | a `batches.jsonl` line (`batch_id`, `created`, `session`, `model`, `n`, `status`) with `id` = `batch_id` | everything else in batches.jsonl |
| `dataset/1` | `created`, `source` {kind: label_version or roboflow_export, id}, `split` {method, file, sha256}, `counts`, `classes`, `images_sha256`, `status` | `label_version`, `export`, `class_map`, `excluded_sessions` |
| `job_bundle/1` | `dataset`, `created`, `cryoEV_commit`, `run_experiments_args`, `zip_path`, `status` | `weights_init`, `ultralytics_bundled_on`, `zip_sha256` |
| `run/1` | `dataset`, `config` {arch, imgsz, batch, epochs}, `status` | `job_bundle` (null + `job_bundle_gap`), `machine`, `cryoEV_commit`, `metrics`, `experiment_log_timestamp` |
| `model/1` | `run` (nullable), `weights`, `imgsz`, `status` | `dataset`, `weights_sha256`, `classes`, `conf`, `init_from`, `scores` (inference_check ids) |

- `images_sha256` = sha256 of the sorted `<split>\t<stem>\n` lines. It is the frozen image list. The split file is kept next to it.

## Links
| From | → To | Field |
|---|---|---|
| image | session, grid, roboflow_image | `session`, `grid`, `rf_id` |
| session | grids | `grids`, `session_grids` |
| grid | renumbered grid | `replaced_by` / `legacy_ids` (tracker "Grid ID Changes") |
| pull | roboflow_images | its `current.coco.json` (`extra.roboflow_id`) |
| review_package | pull (or older: export), model/run, parent | `base`, `model`/`run`, `parent` |
| edit record | review_package, image | wrapper `pkg`, `file` → `image_key(file)` (LABEL_CHANGES.md) |
| label_version | pull, review_package, previous version | `base`, `pkg`, `supersedes` |
| label_change row | label_version, image, roboflow_image, person | `label_version`, `image`, `rf_id`, `who` |
| inference_check | session, model | `session`, `model`. Its `export/` labels are test data for that session |
| dataset | label_version **or** roboflow_export, split list | `source`, `split.file` + `split.sha256`, `images_sha256` |
| job_bundle | dataset, init weights | `dataset`, `weights_init` |
| run | dataset, job_bundle, config | `dataset`, `job_bundle`, `config` |
| model | run, dataset, init model, scores | `run`, `dataset`, `init_from`, `scores` |

- "What trained on what" means model → run → dataset → label_version / export → images (`split.file`).
- "What's being relabeled" means images with an edit record in an open package, or a row in a label version that isn't pushed yet.

## Statuses (queue and history view)
| Page lane | Entity: status | Set by |
|---|---|---|
| queued | dataset `frozen`; job_bundle `bundled`/`sent`; run `queued` | Dataset build, `make_job_bundle.py`, a manual line |
| staged | inference_check `staged`; review_package `built` | `inference_check.py stage`, `build_review_package.py` |
| in review | review_package `in_review` (≥ 1 edit record) | Derived from `edits/`, or a manual line |
| reviewed | review_package `reviewed`; inference_check `reviewed` | Manual line / `inference_check.py log` |
| applied | label_version `created` → `qc_passed`; review_package `applied` | `apply_review_edits.py`, then QC |
| pushed | label_version `pushed` (+ `pushed_to`) | Push step (needs the user's OK) |
| trained | run `running` → `finished`/`failed`; dataset `trained`; job_bundle `returned` | Importer of returned run folders |
| scored | inference_check `scored`; model `candidate` → `production` / `retired` | `inference_check.py score`, the user |
| (closed) | review_package `superseded`/`abandoned`; label_version `superseded`; session `excluded` | Manual line |

- An image's stage is **derived**, not stored: imaged → uploaded → in review → relabeled → pushed → in dataset → trained on.

## Existing artifacts → contract (validator on real data, 2026-10-30)
| Artifact | Maps to | Found / linked | What's missing |
|---|---|---|---|
| `roboflow_pull_20261029_1811` | pull + 170 roboflow_image | 1/1, 170/170 | Project name isn't stored in the folder |
| `tracking/v2/*.csv` + pull + session MANIFESTs + upload MANIFESTs | image | 846 / 338 (2026-11-05: 554) | 504 no inventory Grid# (2026-11-05: 288, after 20260827-2's 216 tiles resolved); 58 no session date; 44 session year inferred; `blind_NN` upload copies not linked to their source tile |
| master CSV + tracker "Imaging Sessions" + folders | session | 37 / 6 | 28 pre-manifest sessions are not in the master CSV; 20261021 and 20261027 are not in the tracker sheet yet |
| tracker "Cryo Grids" + master | grid | 161 / 142 | 19 renumbered (need `replaced_by`); 8 master rows have no inventory id |
| `CryoAI/training images/*` | roboflow_export | 8 / 3 | 5 are empty local placeholders (the COCO is on Box/desktop) |
| `labels/lv_*` | label_version | 2 / 2 | `lv_20261030_0846` superseded (SUPERSEDED.md). Both changes.jsonl files: 122/122 rows valid |
| `review/*/data.js`, `CryoAI/annotation review/*` | review_package | 13 / 2 | 11 have pre-v1 edit records (no `pkg`/`fmt`/`rx`); id `prelipo_v5F5_review` is used by 2 folders (the SANDBOX copy); no status is recorded anywhere |
| `inference_checks/batches.jsonl` | inference_check | 1 / 1 | No `schema` on lines (mapped as legacy) |
| `training outputs/*` + models.yaml | dataset / run | 2/0, 3/0 | No label_version (trained from exports); no job bundles; Run_1/Run_2 folders and all `args.yaml` are not local |
| `models/models.yaml` | model | 6 / 3 | 3 have no `source_run` (v3_run1, allLayer_run14, yifei); 2 legacy ids; no status or weights sha256 |
| `job_bundles/` | job_bundle | 0 | None made yet |

**Gaps that can't be backfilled from local data:**
- Run → job bundle for every existing run. They predate bundles, so set `job_bundle_gap: "pre-bundle run"`.
- Dataset → label_version for every existing dataset. They were trained from Roboflow exports.
- Image lists for datasets before v5: only on Box/desktop, and only if those exports still exist.
- The run for `v3_run1_20260824`, `allLayer_run14_20260713` and `yifei_202512`. Config for Run_1/Run_2 needs `EXPERIMENT_LOG.csv` from the desktop.
- Roboflow ids of images deleted before the first pull. Per-image label history between exports. Who edited in Roboflow (`editors.csv` is mostly empty).
- `pkg`/`rx` on pre-v1 edit records (the package comes from the folder). `who_auth` (no logins).
- Session dates for the 58 `UNKNOWN` pre-manifest images. Grid# for pre-manifest grids.
- Review-package statuses before now. Only edits-present / applied can be derived.

## Lipo/VLDL (session 20261012)
- It belongs to another session/project. Its images are in the v5 exports and S1 (`split_assignment.csv` batch `20261012 …`), and its own session folder exists.
- The contract covers them like any session, but **nothing about them is written** here, in samples or in reports. The validator skips them and only counts `excluded`. Exception: a dataset's `image_list` file (`<registry>/lists/`, in the data folder, never in the repo) lists every image it trained on, these included; the page shows only their count.

## Registry (v1.1, `registry/registry.py`)
- **One file per entity:** `CryoAI-laptop/registry/<entity>.jsonl` (local, not Box). Writes go through `data_utils/path_guard.py`.
- **Last means file order**, not `logged`. `current()` → `{id: record}`, `history(id)` → lines oldest first.
- **Single writer.** Owner logs (`inference_checks/batches.jsonl`, `labels/lv_*/version.json`) stay the source of truth and are read by the importers, not copied.
- **Write lock.** `registry.append` holds an OS lock on `<registry>/.registry.lock` for each line's check + write (waits up to 30 s), so a job pull can't interleave with a manual import or set-status.
- **Export counts leave out excluded sessions.** A `roboflow_export` record's `counts` skip images from `EXCLUDED_SESSIONS` (`validate.py`, today 20261012), so v5 S1 shows 103/23/34 while its dataset trained on 114/26/39.
  `inference_check` and `label_version` lines are pointers (`owner` = `<batches.jsonl>#<batch_id>` / `<version.json>`) plus status lines.
  The rest of the record is derived from the owner file at read time.
- **Explicit beats derived.** A `set-status` line (with `status_by`, a `people.json` id, and `status_via` when an agent set it) wins over any derived status, and the importers keep both.
- **Upload sessions (round 7).** The portal (`portal/upload_sessions.py`, only with `CJ_UPLOAD_SESSIONS=on`) turns a finished raw-upload conversion into its session's `session/1` line: read → merge → append under `<registry>/.upload_session.lock`. It owns `conversions` ([{`id`, `uploaded_by`, grids, labels, tile counts, acquisition}]) and `details` (grid ids, display sample names, prep notes); lab fields are never replaced. The importer (and `registry.py set-status` on a session) holds the same lock while it writes, and the importer carries those two keys forward, as it keeps `status_by`. A lab-recorded sample label is never replaced: an upload that names the grid otherwise is shown as "Lab label (upload: X)", and an uploader may rename (display only) just the grids of their own uploads.
  **Known limit: a mistyped imaging date.** The session id is the date the uploader types, so a wrong date files the upload under another (possibly a lab) session. Fix (admin): re-upload under the right date, then `python -m portal.upload_sessions unregister --registry <registry> --session <wrong id> --conversion <cid> --who <id>` appends the wrong session's line without that conversion (a session the portal made and left empty becomes `excluded`; nothing is deleted).
- Model `production` is set only by `registry.py set-status <id> production --who pujan`, run by the user: a model line with `via` and status production is refused, even for a model that already is production (agents never promote or restamp the user's decision).
- **Image keys.** Legacy keys (in a pull or `tracking/v2`) stay as they are. New session tiles (only in a session MANIFEST) are `<session>__<key>`.
  Generic upload/labeling copies (`blind_NN`) are `<session>_<key>` (e.g. `20261027_blind_03_png`), with `copy_of` from `*selection_PRIVATE.csv` when it names a registered tile. Files are not renamed.
  The importer refuses an existing key that arrives with a different session, and a stem that a second Roboflow id claims. It reports them and writes nothing for them.
- **Model ids** may contain uppercase (`^[A-Za-z0-9][A-Za-z0-9_]*$`). This applies to `model.id`, `init_from`, `review_package.model` and `inference_check.model`.
  Legacy ids become `aliases` of a canonical `v0_…` id: `allLayer_run14_20260713` → `v0_alllayer_y8n_20260713`, `yifei_202512` → `v0_yifei_y8n_20251201` (the day is unknown). `models.yaml` keys are unchanged.
- **Child → parent links only.** Removed: `model.scores`, `review_package.parts`, `label_version.superseded_by` (the new version keeps `supersedes`), `session.grids`, `grid.legacy_ids`, `image.rf_id`/`roboflow_project` (now `roboflow_image.stem` → image).
  Grid and session records link to nothing but their parents (`session_grids`); their other fields describe the grid or session (master CSV, raw metadata).
- Datasets may link straight to a local `lv_*` (`source.kind: label_version`), with no Roboflow push needed. `roboflow_export` has an optional `label_version`.
- Dataset `images_sha256` / `split.sha256` may be null, with an `images_sha256_gap` / `split.sha256_gap` reason. Never use fake all-zero hashes.
- `SANDBOX*` review packages are left out of the registry. `label_change/1` status also allows `duplicate-dropped`, which `apply_review_edits.py` writes.

## Raw imaging (2026-11-05, `registry/importers.py`)
- **Grid** fields come from `imaged_grids_master.csv` (rows of the excluded session left out). A grid imaged in several sessions merges its rows:
  - prep fields (`sample_label`, `project`, `prep_date`, `grid_type`, `replicate`, `glow_discharge`): the earliest session's non-empty value;
  - `storage`: the latest session's (where the grid is now);
  - `n_montages`: the sum; `notes` / `flags`: `<session>: <text>` per row, joined by `; ` (as written when the grid has one row).
- **Session** acquisition summary: the session's raw `.mdoc` / `.idoc` sidecars, read with the canonical `cryoem_core/metadata.py` `parse_metadata` (loaded by path, read only).
  - Raw folder: `2. Raw images/`; the five older sessions use `importers.RAW_LAYOUT` (their processing configs' setting; a test greps the configs).
  - `instrument` is the scope **model name only** (e.g. `Glacios`): the header's serial number and ` at <site>` are never stored.
  - Per-image stats (`magnification`, `pixel_size_a`, `defocus_um`, `target_defocus_um`, `binning`, `dose`) use imaging images only: magnification ≥ 5,000x, atlas files (name contains `atlas`) left out. Low-mag and search maps are counted as `n_other` with `other_magnification`. `dose` uses ExposureDose > 0 only (0 = not calibrated: 20260804 has none).
  - `n_mdoc` counts `.mdoc` and `.idoc` files, atlas included. `acq_dates` is the scope clock and may fall on the next day (20260827-2 ran on 2026-08-28).
  - No raw folder, no files or no parser: `acquisition_gap` says why.
  - Raw gone (round 18): when the raw is not read at all and the session has a line, the acquisition fields (`importers.ACQ_KEYS`, incl. `n_mdoc`, and the portal's top-level ones for an upload session) are carried from that line, and `acquisition_gap` ends "acquisition values kept from the last registry line". When the raw is back they are recomputed and the gap goes.
  - Session folder gone (round 19, #112): when the whole `<processing root>/<session>` folder is not on this machine but the session's line names a `local_folder`, `local_folder` (where it normally lives), `sample_labels`, `status` and `date_basis` are carried from that line and `folder_gap` says so (it ends "kept from the last registry line"). A legacy image whose session / grid only its MANIFEST row gave keeps them the same way (with `folder_gap`); the session's tile images are not rebuilt at all, so their lines stay as they are. Only `session`, `grid`, `session_date_basis`, `session_grid` are carried for an image (a field tracking drops is a real change). No processing root at all is not "every folder gone": nothing is carried, and `cryoev register` refuses `--do` (the dry run warns). Folder back: everything is read from it again and `folder_gap` goes (a `*_gap` removal, which `register --do` accepts).
- **Cache:** `<registry>/cache/mdoc_summaries.json` holds the parsed per-file summaries, keyed by path + mtime + size and the parser's sha256. It is derived: safe to delete (the next import re-parses) and not backed up. An entry is dropped only when its session's raw was read and the file is gone; a session whose raw is not read keeps its entries.
- **Prediction review packages** (`base_kind: prediction_set`, data.js `source: prediction_set:<ps_id>`): validate checks `<CryoAI-laptop>/predict/<ps_id>/`; the importer leaves their registry lines to their builder.

## Open questions (user)
Answered on 2026-10-30, see the Registry section: 1 (per-entity files), 2 (session-prefixed ids + `copy_of`), 3 (SANDBOX excluded), 4 (local lv allowed), 5 (pujan sets production; v5 F5 = production), 6 (aliases).

1. Where does the registry live? Proposal: `CryoAI-laptop/registry/<entity>.jsonl` (local, not Box).
2. Blind and labeling upload copies (`blind_01.png` …) have generic names that will collide across sessions. Either give them session-prefixed names, or add a `copy_of` link (the mapping is now only in a PRIVATE selection file).
3. `SANDBOX_prelipo_v5F5_review` reuses the id `prelipo_v5F5_review`. Should it be renamed, or should SANDBOX folders be left out of the registry?
4. Should future datasets always come from a pushed label version (via a re-export), or may they be built straight from `lv_*/labels.coco.json`?
5. Who promotes a model to `production`, and is `candidate` the right state for v5 F5 now?
6. Legacy model ids (`allLayer_run14_20260713`, `yifei_202512`): keep them as they are, or alias them?

- **Answers (user, 2026-10-30):** 1 yes; 2 session-prefixed ids in the registry; 3 SANDBOX left out; 4 straight from `lv_*` is fine; 5 only the user promotes, v5 F5 is `production`; 6 aliased (canonical ids to be confirmed, see [NEXT_ITERATION.md](NEXT_ITERATION.md)).

## Suggested changes to files owned by others (not made; listed in NEXT_ITERATION.md)
- `inference/inference_check.py`: add `"schema": "inference_check/1"` (and `id` = `batch_id`) to each `batches.jsonl` line.
- `annotation/apply_review_edits.py`: when a version replaces an older one, write `supersedes` into the new version.json. Keep SUPERSEDED.md, but also log a `label_version` status line.
  - Done 2026-11-04: `supersedes` = the newest earlier lv of the same `pkg` and `base`. The importer then logs the older lv as `superseded`.
- `annotation/build_review_package.py`:
  - data.js `id` = folder name;
  - explicit `base` (pull id) and `model` id fields instead of the free-text `run`;
  - `parent` on part packages.
- `training/make_job_bundle.py`: append a `job_bundle/1` line, and put `bundle_id` into JOB.json.
- `training/run_experiments.py`: write `run.json` (`run/1`: dataset, bundle id, commit, config) into each run folder.
- `models/models.yaml`: add `run`, `dataset`, `status` and `weights_sha256` keys.

## History page (piece 7)
- `python registry/history_page.py [--registry FILE_OR_DIR ...] [--out FILE]`. Defaults: every `*.jsonl` in `CryoAI-laptop/registry/` (one file per entity, as `registry.py` writes) → `CryoAI-laptop/registry/history.html`. Try it with `--registry registry/samples`.
- v2 (2026-11-02): the status board is replaced by a **Queue** (one lane per job type: Annotate, Revise, Train, Check; cards blocked → in_progress → ready, done/cancelled under "Done (n)"; each card: name, status, n images, progress bar `done/total unit`, who, where, inputs → outputs, blocked reason, next action). Tapping a model (tree, production line, "Models" strip, queue links) opens a **Model page** above its detail: badge, dataset → source, per-split trained vs listed ("unknown" when missing), the image list (read from `image_list.file` next to the registry and embedded at build time; images not in the registry are counted, not named), init model, scores (inference checks). Pointer records get their owner file's fields, as `registry.current()` does. Layout: on wide screens the detail panel sits to the right of the queue + tree and stays in view while scrolling; on phones it opens as a bottom sheet.
- One static HTML file (inline CSS/JS, no network): history tree (pull → label versions → datasets → job bundles → runs → models; review packages under the label version they produced, else their model/base; inference checks under their model), detail with status history on tap, entity/status filters, id search.
- Reads child → parent links only and derives children (a label version is superseded when another one has `supersedes: <id>`, or by its status). Current = last line per id in file order. Partial status lines keep earlier fields. `*_gap` fields and `copy_of` are shown.
- 1b (2026-11-02): tabs **History tree / Lineage graph / Image lookup**.
  - **Graph:** columns Roboflow labels (exports, pulls) → local labels (`lv_*`, prediction sets) → datasets → models → review/revise (packages, revise/annotate jobs). SVG edges parent → child from `inputs[]` (legacy fields when a record has none). The revise column's `base` input is not drawn (the lv shows it). Model → package/job → label version is the dashed back-edge. Parts sit indented under their package. Default = current lineage: superseded / abandoned / cancelled / retired records (and a label version with a successor) are hidden until "Show history", then dimmed. Production is ★. A box opens the detail panel. The graph scrolls sideways inside its box; the page doesn't.
  - **Lookup:** image name or substring (a Roboflow-style name `x y.png` is normalised to the key) → datasets + split (`lists/<dataset>.tsv`), label versions that changed it (their `changes.jsonl` next to `version.json`; else the registry's `label_change` rows), review packages (`<path>/data.js`; a package whose folder moved has no list), jobs (`package` or `image_list`), Roboflow image + split, session / grid. One embedded index (image → small ints into one entity list). Only images that are records are named; other list names are counted.
- Has its own JSONL reader. It can switch to `registry.current()` / `history(id)` later. The output path is checked with `data_utils/path_guard.py`. Tests: `registry/tests/test_history_page.py`.

## v2 addendum (2026-11-02): jobs and inputs
- **`job/1`**: one batch of images with a type and a state (schema `registry/schemas/job.json`, samples `registry/samples/job.jsonl`).
  - Id: `job_<YYYYMMDD>_<slug>` (`ids.job_id`). It never equals another record's id, because `registry.current()` keys by bare id.
  - `type`: annotate / revise / train / check. `where`: app / roboflow / desktop / laptop.
  - `status`: ready → in_progress → done, plus blocked (`blocked_reason`) and cancelled. Use the existing `registry.py set-status`.
  - `progress` {done, total, unit}, `n_images`, `image_list` {file, sha256}, `package` (for app jobs), `who`, `inputs`, `outputs`.
  - Batches are split or merged by need. For now that means a new job with `inputs` role `replaces` → the old job, and the old job marked cancelled.
- **`inputs: [{id, role, entity?}]`** on model, dataset and label_version. Roles: `base`, `edits`, `predictions`, `train_data`, `init_weights`, `images`, `source`, `replaces`. It is child → parent, so a record can have several parents (a DAG).
- **Dataset**:
  - `image_list` = per-image (stem, split) membership as trained (from the split file's `split` column, without `DROPPED-duplicate` rows);
  - `counts_trained` = what the model trained on;
  - `counts_listed` = the images in the registry. They differ when a session is left out (20261012 lipo).
- **Importer (v2, `registry/importers.py`):**
  - Dataset membership comes from the split file's `split` column (never `source_split`, never `roboflow_image.split`), minus `DROPPED-*` rows; with no split file, from the export's split folders.
  - The list is written to `<registry>/lists/<dataset>.tsv` (`stem\tsplit`, sorted; rewritten only when it changes). `not_listed` gives the reason counts (`excluded_session`, `not_in_registry`), never the excluded ids.
  - No local data: `image_list`, `counts_trained` and `counts_listed` are null, and `counts.*.images` is null with `counts_gap` ("unknown", never 0).
  - Source gone (round 18): when the split file / COCO is no longer local but the dataset's registered line has what it gave (a list, counts), that record is kept whole (only frozen → trained), as for a label-version dataset; its list file stays as written. Only a dataset with no line gets the null record. Since round 19 the kept record carries `folder_gap` naming what is missing, and a dataset is also kept when its list came from the split file and that file is gone (membership would fall back to the export's split folders, DROPPED rows included), or when its export was kept whole this run.
  - Export folder emptied or partly gone (round 19, #112): when a split's COCO the line counted is missing, `SPLIT_REPORT.md` (`derived_from`) or `split_assignment.csv` (`split_file`) is missing, or (no COCO at all) anything else the line has would be lost (e.g. tracking/v2 no longer lists a placeholder's images), the line's record is kept whole + `folder_gap` naming what is missing; its `lists/exports/*.tsv` is not rewritten. With every split's COCO here, `not_listed` / `counts_listed` are not losses (they follow the registry). An export folder gone entirely is not scanned, so its line stays as it is.
  - List check (round 19, #112): `registry.py import` and `cryoev register` (dry run and `--do`) report every dataset / export line whose `image_list.file` is missing from `<registry>/lists` or does not match its `sha256` (a list the import writes counts as there). Report only: the import is not refused.
  - `inputs`: label_version gets `base` (version.json `base`) and `edits` (`pkg`); dataset gets `source`; model gets `train_data` and `init_weights` (`init_from`).
  - One revise job per top-level review package (no `_partN`, no `SANDBOX_*`). Its id is `ids.job_id(<built date>, <package>)`, with `where: app`, `package`, `port` 8766. `progress.done` counts `edits/*.json` whose `edit.reviewed` is true (wrapper or bare form), out of `n_images`.
  - The job status is `in_progress` if any record has decisions or `reviewed`, else `ready`. The package's `applied` status is never mapped to done. An explicit set-status line (with its `blocked_reason`) is kept.
- **CLI:** `registry.py job new --type … --where … --name … (--images LISTFILE | --session YYYYMMDD) [--who] [--total]` writes a ready job and copies the list to `<registry>/lists/<job id>.txt` (image keys). It refuses an id that any record already uses.
  - `set-status <job> blocked --reason …` is how a job is blocked; leaving `blocked` drops the reason.
