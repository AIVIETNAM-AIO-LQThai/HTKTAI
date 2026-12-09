# HTKAI

## Set up

Run from the extracted project directory. Python 3.10+ (3.12 recommended).

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e .
python -m playwright install chromium
python tests/test_generator.py
#python -m data_generation --num-images 40 --balanced --output data/synthetic/smoke
#python -m data_generation --config configs/generation.json --output data/synthetic
```

On Linux/macOS activate with `source .venv/bin/activate`. The renderer uses a system Chromium if found, or the Playwright-installed browser. Set `rendering.chromium_executable` in the config if needed. Install fonts with Vietnamese support (e.g. Arial, DejaVu Sans/Serif) and adjust `rendering.fonts` to your installed fonts. A completed generation replaces only the generator-owned outputs in the selected synthetic directory; unrelated files and data/public are preserved. A failed generation leaves the previous dataset intact. `--balanced` cycles through the 30 families to exercise coverage; a small image quota may stop before every family is visited. It is not the default training sampler. Default generation produces exactly 300 accepted images; rejected candidates are replaced and counterfactual images count toward the same quota. No generation is triggered by importing the modules.

## Package responsibilities

| Module               | Responsibility                                                                                                      |
| -------------------- | ------------------------------------------------------------------------------------------------------------------- |
| `models.py`          | Typed document, entity, value, field, region, section, table, request, annotation; JSON round-trip                  |
| `knowledge.py`       | Declarative concepts, contextual lexical senses, relationships, independent Vietnamese aliases, expression patterns |
| `values.py`          | Fictional names/IDs, date/number/unit/money formatting, domain-specific values                                      |
| `generation.py`      | Generate semantic instances and compose family-constrained document structures                                      |
| `counterfactuals.py` | Label, accent/case, empty/absent, table naming, value formatting, role swaps, column/section reorder, total changes |
| `annotation.py`      | Part 1 requests, bindings, arithmetic from displayed operands, Part 2 literal keys and nested/table structures      |
| `normalization.py`   | Hybrid key normalizer, strict JSON handling                                                                         |
| `rendering.py`       | Local HTML/Chromium rendering, DOM text/evidence boxes, mild blur and blank/texture negatives                       |
| `validation.py`      | Structural constraints, exact source-leaf correspondence, types, collision checks                                   |
| `dataset.py`         | Grouped split allocation, JSONL, coverage and difficulty                                                            |
| `training.py`        | Six-column loader, strict model-facing conversation construction, optional Hugging Face export                      |
| `token_budget.py`    | Optional actual Qwen processor token measurement                                                                    |
| `pipeline.py`        | End-to-end orchestration and export                                                                                 |

## Resources and language

`resources/concepts.json` has 103 concepts; `lexicon.json` has 272 surface entries with contextual senses; `document_families.json` has 30 curated family definitions. `relationships.json` stores typed associations and confusable concept pairs. `expression_patterns.json` and `value_pools.json` contain compositional patterns and fictional value pools. Stable internal identifiers are English; document titles, visible labels, values, prompt text and guided schema aliases are Vietnamese-first. Reserved induction keys (`document_title`, `header_info`, `footer_note`) and the requested computation `is_total_valid` are exceptions following the supplied rulebook. Some natural technical terms and bilingual labels are retained. `CK` has multiple senses, including discount and final exam grade; `Danh bạ` is a collection, not a phone number. `nchuyen` is preserved if visibly written. Relationships do not license arbitrary semantic substitution.

## Output schema

The notebook generates the dataset directly. Every rendered image has a neutral sequential filename (`000001.png`, `000002.png`, ...), and one row in `annotations.jsonl`. Both extraction tasks are stored under that image, without task-specific image copies or split files. Internal base/variant identities remain in metadata to prevent leakage.

```json
{
  "image_id": "000001",
  "image": "images/000001.png",
  "split": "train",
  "difficulty": "L1",
  "annotations": [
    {
      "sample_id": "sample_000001",
      "task": "part2_schema_induction",
      "schema": null,
      "ground_truth": { "sdt": "0900000001" }
    },
    {
      "sample_id": "sample_000002",
      "task": "part1_schema_guided",
      "schema": { "so_dien_thoai": "string | null" },
      "ground_truth": { "so_dien_thoai": "0900000001" }
    }
  ]
}
```

`read_images(root)` reads image-level rows. `read_records(root, split)` expands them into the official six columns only when training or exporting. `schema_json` is an empty string for induction; confirm the official loader convention. Stored task counts are not the training-time sampling ratio.

```text
<run>/
  images/*.png
  annotations.jsonl
  metadata/documents.jsonl
  metadata/manifest.jsonl
  metadata/requests.jsonl
  metadata/groundings.jsonl
  metadata/render_evidence.jsonl
  metadata/rejections.jsonl
  metadata/coverage.json
  metadata/statistics.json
  metadata/validation_report.json
  metadata/resource_hashes.json
  generation_config.json
```

Related documents have separate sequential IDs (`doc_000001`, etc.) but share an internal base-group ID and split. Each accepted image has at least one annotation for each task. Exact duplicate image files are rejected. The generator stages a fresh dataset and replaces its previous outputs after success. Rerunning with the same seed is reproducible subject to renderer/font versions. The split weights apply to base groups, not exact image counts. Older `canonical/` directories, if present, are not touched; new runs export canonical documents under `metadata/`.

## Model-facing messages (no metadata injection)

```python
import json
from pathlib import Path
from data_generation.training import read_records, build_messages
root = Path('data/synthetic')
prompts = json.loads(Path('configs/prompts.json').read_text(encoding='utf-8'))
record = next(read_records(root, 'train'))
messages = build_messages(record, str(root / record['image']), prompts)
```

For inference use `include_target=False`. Only image, instructions, Part 1 schema (if applicable), and assistant target enter the conversation. `configs/prompts.json` contains illustrative prompts; replace them with the exact competition prompts. The function does not implement a training collator or assistant-only loss masking. The trainer must verify masking and image processor settings.

## Optional processor profiling / HF export

```powershell
python -m pip install -e ".[profiling]"
python -m data_generation --num-images 20 --profile-tokens --output data/synthetic/profiled
```

The profiler requires access to the configured model processor; it builds complete and prompt-only sequences, checks prefix alignment, and rejects over-budget records without truncating the JSON. The default processor is Qwen2-VL-2B-Instruct as specified in the supplied project context. The processor can be changed in `configs/generation.json`. The optional profiler and Hugging Face export were **not executed** in the authoring environment; verify with your model, exact official chat template, and processor. Token counts are `null` and status `not_measured` when disabled.

```python
from data_generation.training import export_hf
export_hf('data/synthetic', 'data/synthetic/pilot_hf')
```

## Notebook and tests

No demonstration dataset is bundled. Open `notebooks/03_synthetic_data_generation.ipynb` and run its cells to generate and inspect the dataset. Run `python tests/test_generator.py` for independent fixtures and 300 logical document/counterfactual tests. The notebook calls the generator in a UTF-8 subprocess to avoid Playwright event-loop conflicts. Set `NUM_IMAGES` in the first code cell. Run `python tests/test_pipeline.py` to check exact counts, rejected-candidate replacement, grouped splits, and reruns with actual Chromium rendering.

## Explicit boundaries and next steps

- This is a **working MVP**, with consolidated modules, not every proposed package submodule. Resources are curated starter coverage, not a complete Vietnamese ontology or a verified competition distribution. Family-specific field sets and context constrain sampling; grammatical realization is intentionally restricted. Linguistic registers are coarse. Broader phrase generation, arbitrary deep composition, additional template families, richer role/qualifier modeling, coverage-adaptive sampling and dedicated lexical/template holdouts remain extensions. Current layouts share a reusable HTML template with varying styles and spatial arrangements.
- Only established structures are generated: flat fields, scoped groups, named tables, mixed documents, blank/text-free negative images. Unnamed tables, same-scope normalized collisions, ambiguous paragraph semantics, partial occlusion, missing whole containers, merged cells and complex checkbox annotations are not invented. Some forms with optional fields intentionally omit them. Synthetic names/identifiers may coincidentally match real people or accounts; never treat them as real contact data. No private source records are used.
- Arithmetic is limited to equality of displayed integer VND totals with summed displayed line amounts. Incorrect totals are intentionally generated. Other formulas, rounding and tax logic require verified policies.
- Source/DOM consistency and bounding boxes are checked, but do not prove human readability, correct glyph rendering in every font, or semantic plausibility. Manually audit samples, then adjust coverage and render settings before training. No claim is made that exact official evaluator behavior is independently verified.
- Add new concepts/aliases/families via resources; implement a new value generator only when existing value types are insufficient. Extend independent expected-output tests whenever introducing new annotation rules.
