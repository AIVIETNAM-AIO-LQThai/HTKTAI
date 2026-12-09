# Synthetic Document Data Generation: Framework and Design

## 1. Motivation and problem definition

A vision-language model (VLM) used for document information extraction must do more than recognize text. It must identify which text constitutes a label, associate that label with the correct value, understand the scope of a section or table, and express the resulting information in a precise JSON structure. A model may therefore read most of a document correctly and still fail at the extraction task.

Our objective is to construct a reproducible synthetic dataset that teaches these behaviors jointly. The generator should produce Vietnamese document images with automatically derived, verifiable annotations for two complementary tasks:

- **Schema-guided extraction:** given an image and a requested schema, populate the schema with information supported by the image.
- **Schema induction:** given only an image, discover its meaningful structure and express that structure using normalized visible labels and a small set of reserved keys.

Both tasks use the same underlying document. They differ in how the information is selected, named and organized. Synthetic generation should exploit this relationship rather than maintaining two unrelated datasets.

### 1.1 Findings from the pretrained baseline

The initial Qwen2-VL-2B-Instruct evaluation used six records corresponding to three unique document images: a deposit receipt, a rental contract and a sales invoice. The results establish concrete failure modes to address, but the sample is too small to estimate generalization or rank all possible document categories reliably.

| Diagnostic | Schema-guided extraction | Schema induction |
| --- | ---: | ---: |
| Task score | 36.67% | 8.36% |
| Key-path precision (independent diagnostic) | 100% | 23.53% |
| Key-path recall (independent diagnostic) | 100% | 16.00% |
| Exact leaf-value accuracy on ground-truth fields | 33.33% | 0.00% |
| Explicit-null accuracy | 0.00% | 0.00% |

Across the six responses, recoverable JSON was 100%, but strict raw JSON compliance was 0%. All responses were wrapped in Markdown fences; one also contained duplicate `footer_note` keys. No response reached the generation token cap. These are observations from the saved zero-shot run, not measured performance after adaptation.

The transcription probe suggests that the model has a useful visual foundation: it recognized many names, phone numbers, dates and table entries. Nevertheless, it misread a document title and a tax identifier, changed a currency character, and omitted a footer. Furthermore, it removed thousands separators and currency suffixes during structured extraction even when it could transcribe them correctly. We must distinguish recognition errors from errors in selecting, formatting or organizing recognized text. The aligned-string character error rate is not a pure OCR metric because it also includes incorrectly assigned values and copied schema placeholders.

### 1.2 Failure taxonomy and generation objectives

| ID | Observed or anticipated failure | Example | Desired behavior | Primary data intervention |
| --- | --- | --- | --- | --- |
| F1 | Output serialization | Markdown fences, repeated keys | One valid JSON object, unique keys | Compact positive targets for both tasks |
| F2 | Schema copying | `"phone": "string \\| null"` | Fill the field with a visible value or `null` | Vary schema descriptors and requested field subsets |
| F3 | Hallucination / missing information | Invented branch or bank code | Use `null` when requested evidence is absent | Matched present, empty, absent and distractor cases |
| F4 | Value rewriting | `"95,000 đ"` becomes `95000` | Preserve visible text and string type | Format-sensitive numerical, date, ID and text values |
| F5 | Semantic misbinding | Seller's tax code assigned to buyer | Select the field in the correct role and scope | Repeated labels, nearby distractors and role swaps |
| F6 | Incorrect key induction | `total` instead of `tong_cong` | Normalize actual visible label | Lexical variation and paired label substitutions |
| F7 | Incorrect hierarchy | `header_info.so_hd` instead of `so_hd` | Respect labeled fields and section scope | Header boundaries and repeated section labels |
| F8 | Table structure errors | Generic `content` array, lost rows or columns | Use table title, column keys and row objects | Variable table titles, column orders and row counts |
| F9 | Irrelevant extraction | Page number placed in `footer_note` | Omit non-content regions | Meaningful footers contrasted with page numbers and slogans |
| F10 | Visual recognition | Wrong digits, diacritics or omitted text | Accurately read visible evidence | Fonts, text sizes, document resolutions, mild degradations |
| F11 | Negative input hallucination | Extracting fields from an unreadable image | Return an empty object in induction | Blank and completely unreadable images |
| F12 | Arithmetic verification | Unchecked or invented validity flag | Derive a Boolean from readable displayed operands | Valid and deliberately invalid totals |

F1–F9 are primarily output-contract, instruction-following or structural problems, although visual understanding also contributes to them. F10 is explicitly recognition-oriented. F11 and F12 are important specification-driven cases not represented by the initial six samples, rather than confirmed zero-shot failures. The first dataset should emphasize F1–F9 while giving F10–F12 sufficient controlled coverage.

## 2. Output contract and deterministic annotation rules

The following rules define the target behavior. They should be implemented once in the annotation layer and applied consistently across document categories, rendering templates and training splits.

### 2.1 Shared rules

1. Each target is exactly one JSON object, including `{}` when appropriate. No Markdown fences, explanatory text or duplicate keys.
2. The target must be supported by the visible document and the requested task. Hidden generator metadata must never become output accidentally.
3. Preserve displayed values as strings, including punctuation, capitalization, Vietnamese accents, leading zeros, units and currency formatting. Use JSON `null` for missing values and a genuine JSON Boolean for an explicitly requested arithmetic verification field.
4. Preserve object and array types. A table row is an object, not a positional list of strings; a numeric-looking identifier or amount is still a string when the expected field is textual.
5. Serialize targets consistently using UTF-8 and compact JSON. JSON key order and whitespace are not semantic requirements, but a deterministic reading order provides a stable supervised target.

```python
json.dumps(target, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
```

The initial processor analysis measured a reduction from 689 to 598 target tokens across the six records when using compact serialization (approximately 13.2%). This motivates compact targets without assuming the same reduction for all documents.

### 2.2 Schema-guided extraction

The input schema is a nested JSON-shaped template with type descriptors, rather than necessarily a formal JSON Schema with `properties` and `type` keywords. A key named `items`, for instance, is an ordinary requested output key. The schema is a contract to fill, not content to copy.

```json
{
  "seller": {"tax_code": "string | null"},
  "buyer": {"tax_code": "string | null"},
  "total_amount": "string | null",
  "bank_swift_code": "string | null"
}
```

Annotation rules:

- Keep the requested key names, nested containers and types. Do not normalize or translate schema keys.
- Resolve a field to a visible source by semantic identity and section role, not merely the nearest matching label.
- Select only requested information; do not output every visible field automatically.
- Return `null` for a requested scalar field that is absent, empty or obscured.
- Expand a table's row-schema prototype into the actual visible rows, preserving requested columns. A prototype does not imply there is exactly one row.
- Compute `is_total_valid` only when requested, using readable operands and an explicitly defined arithmetic relation. Generate valid and invalid calculations without silently correcting displayed totals. For the initial generator, only include this field when all operands and the relation are unambiguous.

Multiple schemas may be constructed from one image: a full schema, a subset, a role-sensitive schema, and a schema containing plausible but absent fields. Each requested key must have an explicit mapping to an internal field ID, role, table column or supported computation. Avoid ambiguous requested fields that could legitimately refer to two visible values.

For cases not established by the initial examples, such as a requested table that is entirely absent, define and verify a separate empty-array/null policy before adding them to training. Do not silently generalize scalar null behavior to all container types.

### 2.3 Schema induction

The output is derived from the visible structure rather than from an external list of fields. The annotation layer must implement the following rules.

| Rule | Input evidence | Correct representation |
| --- | --- | --- |
| Literal label normalization | `SĐT liên hệ:` | `sdt_lien_he` |
| Reserved unlabelled regions | Document title, substantive header, substantive footer | `document_title`, `header_info`, `footer_note` |
| Labeled-field precedence | `MST: 0312345678` inside header | Root `mst`, not embedded in `header_info` |
| Omit irrelevant content | Page counter, watermark, slogan | No key or value generated |
| Scoped repeated labels | `Bên A` and `Bên B`, each with `Họ và tên` | `ben_a.ho_va_ten`, `ben_b.ho_va_ten` |
| Table mapping | Table title and visible column labels | Normalized title mapped to array of row objects |
| Empty labeled value | `Ghi chú: ........` | `"ghi_chu": null` |
| Absent field / region | No corresponding label or region | Omit key entirely |
| Negative image | Entirely blank or completely unreadable | `{}` |

An unlabelled region should not be synthesized just because the model recognizes a header or footer position. If a region contains substantive unlabelled text and labeled fields, preserve the unlabelled text as one string and extract each labeled field separately. Join multiple lines of the same unlabelled region in reading order with a single space; retain the original visible text. This is a deterministic initial convention consistent with the observed multiline header annotation.

Use the same normalization function everywhere, including section titles, table titles and column names:

```python
import re
import unicodedata


def normalize_key(text: str) -> str:
    if not text:
        return ""
    s = str(text).strip().lower().replace("đ", "d").replace("Đ", "d")
    s = unicodedata.normalize("NFD", s)
    s = "".join(ch for ch in s if unicodedata.category(ch) != "Mn")
    s = re.sub(r"[^a-z0-9]+", "_", s)
    return re.sub(r"_+", "_", s).strip("_")
```

This transformation applies only to keys. It must not alter the Vietnamese text of the values. In particular, the label `SĐT` should yield `sdt`, not a more descriptive English or Vietnamese alias. The visible table title `Chi tiết hàng hóa` should yield `chi_tiet_hang_hoa`, not `items` or `content`.

Avoid ambiguous normalization collisions in the first release. Two labels may normalize to the same key; repeated labels within distinct named sections are resolved by scope, but unresolved collisions in the same object must fail generation rather than overwrite a field. Likewise, unnamed tables, arbitrary deeply nested groups and multiple unrelated footers need an explicit annotation convention before they are included. Do not invent numbered keys or generic table names without visible support.

### 2.4 Distinguish absence, emptiness and irrelevance

A central problem in training is that absence is not the same as a visible empty field. Represent them separately in the internal document model.

| Source state | Schema-guided target, if requested | Schema-induction target |
| --- | --- | --- |
| Visible label and readable value | Displayed string | Normalized key and displayed string |
| Visible label and empty value | `null` | Normalized key with `null` |
| Field entirely absent | `null` | Omit key |
| Visible label with intentionally covered value | `null` | Defer until a reliable partial-occlusion convention is verified; initially exclude from induction pairs |
| Irrelevant page number or watermark | Not requested in initial schemas | Omit |
| Completely blank / unreadable document | Scalar requested fields become `null` | `{}` |

Use scalar-only schemas for fully negative images until missing-container behavior is established. Negative images must be genuinely unreadable, rather than merely low-quality documents that still contain extractable information. An augmentation must not convert a readable target into unsupported hidden text.

## 3. Framework: generate the document, not the annotation independently

The key design decision is to construct a single canonical document representation before generating either the image or its extraction targets. Rendering and annotation are two deterministic projections of that representation.

```mermaid
flowchart TD
    A[Seed and generation configuration] --> B[Document family and structural profile]
    B --> C[Canonical document specification]
    C --> D[Layout and visible text rendering]
    C --> E[Schema request generator]
    C --> F[Induction annotation builder]
    E --> G[Guided annotation builder]
    C --> G
    D --> H[Controlled image augmentation]
    H --> I[Visibility and consistency validation]
    F --> I
    G --> I
    I --> J[Token-budget and JSON validation]
    J --> K[Grouped dataset split and export]
```

This architecture avoids an unreliable alternative: rendering an image and then asking a separate model to infer the correct answer. Because the generator owns every displayed value and its semantic role, it can derive the labels programmatically, including missing information and correct/incorrect arithmetic totals.

### 3.1 Canonical representation

Each document specification contains typed nodes rather than an arbitrary prewritten HTML string. It records the text shown to the reader as distinct from the latent semantic identity used for guided extraction.

| Node or attribute | Purpose |
| --- | --- |
| `document_id`, `base_doc_id`, `template_family`, `seed` | Reproducibility and grouped splits |
| `title`, `header_lines`, `footer_lines` | Explicit meaningful unlabelled regions |
| `field_id` | Stable internal identity, independent of label spelling |
| `semantic_role` | Seller, buyer, depositor, employee, etc. |
| `label` | Exact visible field label |
| `display_value` | Exact visible text or `None` for empty values |
| `raw_value` | Optional typed latent value for generation or arithmetic only |
| `state` | Present, empty, absent or deliberately covered |
| `section` | Visible heading, scoped fields and optional subsections |
| `table` | Visible title, column definitions, ordered rows |
| `decorations` | Page number, watermark, slogan and other non-target content |
| `layout_id`, `augmentation_id` | Rendering and image-variation provenance |

A field's `raw_value` and `display_value` must be separate. For example, an amount may be stored internally as integer `95000` for arithmetic but displayed as `95,000 đ`. The latter is the extraction target. The renderer must consume the same display value as the annotator; the two components must never independently format the amount.

A section or table heading must also retain its original visible form. Semantic names such as `buyer`, `line_items` and `total_amount` may be useful internally and for guided schemas, but they are not automatically valid induction keys.

### 3.2 Paired example

Consider a newly generated document with the following visible content:

```text
CÔNG TY MINH AN
12 Nguyễn Huệ, TP.HCM
MST: 0310001234

PHIẾU GIAO HÀNG
Số phiếu: 00027

Bên giao                       Bên nhận
Họ và tên: Trần Minh An         Họ và tên: Lê Ngọc Bình
SĐT: 0901000200                SĐT: ........................

Chi tiết hàng hóa
Tên hàng       SL     Thành tiền
Bút bi          2      12,000 đ
Sổ tay          1      25,000 đ

Tổng cộng: 37,000 đ
Vui lòng giữ phiếu để đối chiếu.
Trang 1/1
```

A guided schema may request only the following information:

```json
{
  "delivery_id": "string | null",
  "recipient": {"name": "string | null", "phone": "string | null"},
  "items": [{"name": "string", "quantity": "string", "amount": "string"}],
  "bank_swift_code": "string | null",
  "is_total_valid": "boolean"
}
```

Its guided target is:

```json
{
  "delivery_id": "00027",
  "recipient": {"name": "Lê Ngọc Bình", "phone": null},
  "items": [
    {"name": "Bút bi", "quantity": "2", "amount": "12,000 đ"},
    {"name": "Sổ tay", "quantity": "1", "amount": "25,000 đ"}
  ],
  "bank_swift_code": null,
  "is_total_valid": true
}
```

The induction target for that same image is:

```json
{
  "header_info": "CÔNG TY MINH AN 12 Nguyễn Huệ, TP.HCM",
  "mst": "0310001234",
  "document_title": "PHIẾU GIAO HÀNG",
  "so_phieu": "00027",
  "ben_giao": {"ho_va_ten": "Trần Minh An", "sdt": "0901000200"},
  "ben_nhan": {"ho_va_ten": "Lê Ngọc Bình", "sdt": null},
  "chi_tiet_hang_hoa": [
    {"ten_hang": "Bút bi", "sl": "2", "thanh_tien": "12,000 đ"},
    {"ten_hang": "Sổ tay", "sl": "1", "thanh_tien": "25,000 đ"}
  ],
  "tong_cong": "37,000 đ",
  "footer_note": "Vui lòng giữ phiếu để đối chiếu."
}
```

The same representation therefore teaches semantic mapping, literal key induction, role disambiguation, leading zeros, blank fields, absent requested fields, table structure, header precedence, meaningful footers and arithmetic. The derived Boolean is requested only by the guided task; it is not a visible label and does not appear in the induction target. The example uses illustrative fictitious values, not real personal records.

## 4. Structural categories and the problems they target

Document topics such as invoices, contracts and certificates are useful, but they should not define the architecture of the generator. Two invoices can have radically different structural complexity, while an inventory report and a transcript may share the same table structure. Separate structural profiles from document domains and rendering templates.

### 4.1 Structural profile matrix

| Profile | Typical layout | First format problems to tackle | Additional controlled challenges | Example domains |
| --- | --- | --- | --- | --- |
| S1: Flat key-value | One title, independent label-value pairs | F1, F2, F3, F4, F6: raw JSON, fill schema, nulls, literal keys, exact strings | Field order, abbreviations, adjacent distractors | Receipts, registration forms, certificates |
| S2: Scoped groups | Two or more named sections with repeated labels | F5, F7: role binding, nesting, repeated keys | Side-by-side vs stacked sections, asymmetric missing fields | Contracts, delivery slips, applications |
| S3: Tables | Named table with visible column headers and rows | F8, F4: array of objects, title and column keys, row completeness, types | Column permutation, variable row counts, blank cells | Invoices, transcripts, inventory, quotations |
| S4: Mixed structure | Title, header, sections, tables, totals and footer | F7, F9, F12: region precedence, footer relevance, computed validity | Multiple labeled regions, mixed nulls, arithmetic distractors | Financial forms, purchase orders, service bills |
| S5: Negative / no evidence | Blank or fully unreadable image | F11, F3: abstention, no hallucinated keys, all requested scalar values null | Blank with realistic background, extreme blur | Domain-independent negatives |

F1 and F10 apply across all profiles. Every positive profile should include some ordinary clean documents; not every example needs to contain a trap. Distinguish difficulty from structural category: a flat receipt may be visually difficult, while a clean table may be easy to recognize.

### 4.2 Format challenges within each profile

**S1 — Flat documents.** Start with four to eight independent fields in a single object. Include common Vietnamese abbreviations, uppercase titles, punctuation-bearing labels and string values that look numeric. Teach the model that changing the label spelling changes the induced key, whereas changing the schema alias changes only the guided key. Include matched examples of a filled field, an empty visible field and an absent field. First test whether it stops copying type placeholders and wrapping answers in Markdown.

**S2 — Scoped documents.** Start with two clearly marked groups containing overlapping labels (`Họ và tên`, `SĐT`, `Địa chỉ`, `MST`). Use distinct, plausible values and make one group partially empty. Vary group order and placement without altering semantic identity. The expected nested paths must remain stable when the sections move. First test whether the model stops flattening or merging groups and assigns values to the correct role. Avoid unlabeled or ambiguous group boundaries in the first iteration.

**S3 — Tables.** Begin with one explicitly titled table, two to six data rows and three to five columns. Vary titles and column labels independently so the model cannot learn that all tables map to `items` or `content`. Vary the requested column subset for guided extraction, preserve displayed cell strings, and include blank cells. Keep rows distinguishable in the initial dataset; near-identical rows and multiline cells are later challenges. First test table key correctness, complete row extraction and row-column binding. Totals printed outside the table should remain distinct from table rows.

**S4 — Mixed documents.** Combine previously tested primitives rather than inventing special logic for every complex form. Generate substantive unlabelled headers next to labeled fields, meaningful footers near page counters, nested groups and a table with totals. Introduce valid and invalid arithmetic cases using integer minor units or `Decimal`, never binary floating-point comparisons. First test the precedence of labeled fields over unlabelled regions, unique reserved keys and correct Boolean verification. Only then increase the number of sections, tables or visual distractors.

**S5 — Negative documents.** Produce genuinely blank sheets and fully unreadable images without recoverable text. Use `{}` for induction and requested scalar keys with null values for guided extraction. Contrast these with lightly degraded but readable documents whose annotations stay unchanged. First test whether the model distinguishes no evidence from difficult evidence instead of learning to return `{}` whenever the image is noisy. Keep negatives a minority of training data.

### 4.3 Content domains (orthogonal to structural profiles)

The following domain catalog is a proposal for broad initial content coverage, not an exhaustive or empirically established distribution. Each family should support more than one layout when feasible.

| Domain | Candidate document families | Format-specific stress cases |
| --- | --- | --- |
| Financial | Deposit receipts, sales receipts, payment vouchers, bank notices, debt summaries | Currency suffixes, separators, leading zeros, subtotal vs total, account identifiers |
| Business | Rental contracts, purchase orders, quotations, delivery notes, inventory reports | Repeated seller/buyer labels, nested scopes, item tables, totals |
| Administrative | Applications, certificates, registration forms, authorization forms, declarations | Empty boxes, long names and addresses, date formats, official titles |
| Education | Transcripts, student records, timetables, exam results, enrollment forms | IDs, grades as strings, decimals, variable columns, repeated semesters |
| Healthcare | Appointment slips, lab reports, medical receipts, intake forms, prescriptions | Units, decimals, structured patient/provider fields, missing values; use fictitious data |
| Logistics and services | Shipping labels, warranty cards, utility bills, tickets, inspection reports | Tracking numbers, addresses, timestamps, units, page notes, compact layouts |

A document family defines semantic fields, roles, possible tables and reasonable arithmetic relations. A structural profile defines the arrangement of these fields. A template controls visual presentation. Keeping these concepts separate lets us generate new combinations without multiplying bespoke annotation code.

## 5. Controlled variation and counterfactual examples

Random generation alone does not guarantee coverage of the observed errors. The dataset should contain controlled pairs that differ in one relevant property. These pairs reduce reliance on superficial layout cues and expose whether the model follows the current task and document rather than memorizing common patterns.

| Intervention | Change | What must remain invariant / change |
| --- | --- | --- |
| Schema alias substitution | `customer_name` → `client_name` in requested schema | Guided key changes; image, value and induction target unchanged |
| Visible label substitution | `SĐT` → `Điện thoại` | Induction key changes; semantic guided mapping unchanged |
| Empty / absent transition | Filled field → blank label → removed label | Guided value becomes null; induction retains key only for visible blank |
| Role swap | Exchange values between seller and buyer | Values follow visible roles, not original positions |
| Section/layout reorder | Move a section or reverse column order | Semantic binding and named paths unchanged; rendering changes |
| Value-format substitution | `95000 đ` → `95,000 VNĐ` | Displayed value and extracted string change; raw amount stays constant |
| Table mutation | Add or remove a row | Target array changes by exactly that row; totals recomputed or deliberately marked invalid |
| Footer substitution | Meaningful instruction → page counter | Reserved footer key removed when no meaningful footer remains |
| Total corruption | Change only displayed total | Preserve visible amount; computed flag changes when requested |
| Visual degradation | Mild noise, rotation or JPEG artifacts | Targets unchanged only when content remains readable |

Store all variants under a common `base_doc_id`. Keep sibling images and schemas in the same data split. Otherwise, a validation set could contain the same document seen during training with only a different schema or a minor visual change.

The first release should generate matched examples for null handling, key normalization, role binding and table naming before introducing difficult visual degradations. These are the clearest failure modes in the baseline and can be taught with inexpensive clean synthetic images.

## 6. Rendering and visual diversity

### 6.1 Rendering pipeline

Use a structured Python document generator, Jinja2 HTML templates and a local browser renderer such as Playwright. Faker with the Vietnamese locale can provide fictional names and addresses, supplemented with deterministic domain-specific generators for identifiers, amounts, phone numbers, dates and product descriptions. Rendering must operate locally using fonts that support Vietnamese glyphs and the currency symbols used in the dataset.

Prefer reusable layout components:

- Title and unlabelled header blocks.
- Label-value rows and multi-column field grids.
- Named section blocks (stacked or side-by-side).
- Tables with explicit titles, column headers, borders and row styles.
- Totals, meaningful footer notes and separately tagged decorations.

Escape user-facing strings in HTML and prevent clipping or overflow. Render the document content at an appropriate size rather than imposing a full-page A4 canvas on all examples. The three initial images were compact documents (748×150, 904×383 and 534×368 pixels), so include wide receipts and forms as well as portrait pages and larger tables.

### 6.2 Independent variation axes

| Axis | Examples | Purpose |
| --- | --- | --- |
| Typography | Vietnamese-compatible serif/sans-serif, font sizes, boldness, capitalization | Character recognition, title detection |
| Layout | Field order, label-value spacing, columns, section placement, table width | Spatial binding and robustness |
| Lexical | Abbreviations, synonyms, punctuation, different section and table headings | Literal normalization and semantic mapping |
| Value formatting | Leading zeros, date order, comma/dot separators, currency symbols, decimal digits | Verbatim extraction |
| Content size | Number of fields, number of rows and columns, line lengths | Output completeness and token budget |
| Visual quality | Mild blur, noise, JPEG compression, contrast, shadow, small perspective changes | Recognition robustness |

Keep visual variation independent of field semantics and document class whenever possible. For example, all contracts should not have a single font, and a particular color should not predict whether a field is null. Begin with a clean rendering phase and add mild augmentation after the annotation rules are stable.

For safe augmentations, retain the original annotation only if all required content is still visible. Use renderer bounding boxes, clipping checks and manual preview audits to catch violations; bounding boxes alone do not prove legibility. Reject ambiguous crops and severe partial degradations in the first release. Fully unreadable examples should be produced by a dedicated negative pipeline with fresh annotations, rather than by applying arbitrary extreme transformations to positive examples.

## 7. Dataset generation and sampling strategy

### 7.1 Separate document count from training record count

One unique image can yield one induction record and one or more guided records. Dataset size must therefore be reported at three levels: canonical documents, unique rendered images, and task records. Multiple schemas of one image do not increase visual diversity, and duplicated induction targets should not be counted as new images.

A feasible pilot is approximately 300 unique images. Generate one induction record for each, then a guided record for a selected subset of 200. This produces 500 task records with a 40:60 guided-to-induction mix and no duplicated induction records. Selection must be stratified so the guided task covers all structural profiles, not merely the easiest documents. Counterfactual groups can include multiple images but remain grouped at split time.

| Structural profile | Initial image share | Example image count (300-image pilot) | Example guided records |
| --- | ---: | ---: | ---: |
| S1 — Flat | 25% | 75 | 50 |
| S2 — Scoped | 25% | 75 | 50 |
| S3 — Tables | 30% | 90 | 60 |
| S4 — Mixed | 15% | 45 | 30 |
| S5 — Negative | 5% | 15 | 10 |
| **Total** | **100%** | **300** | **200** |

The proposed mix reflects the observed weakness in schema induction and the need to learn nesting and tables. It is a starting hypothesis, not an optimized distribution. If the training loader supports weighted sampling, an alternative is to retain paired annotations for all images and sample tasks with unequal probabilities. Do not combine oversampling and weighted loss without accounting for their compounded effect.

### 7.2 Coverage and difficulty

Define coverage independently of domain counts. Each generated record carries tags for the structural profile, field states, label families, reserved regions, role collisions avoided, table dimensions, short strings, arithmetic state and image-quality regime. Track counts and co-occurrences.

Prioritize the following in the pilot:

- Every positive structural profile has clean readable examples and multiple lexical/layout variants.
- Null cases include both visible blanks and absent requested values; neither is tied to only one field name.
- Every table profile varies row counts, column labels and table names; mixed documents also contain clearly separated totals.
- Both valid and invalid arithmetic examples occur, with readable operands and an explicit relation.
- Both meaningful footers and non-content decorations occur, sometimes together.
- Numeric-like strings and Vietnamese diacritics occur in multiple domains.

Use a factorized difficulty description (structural depth, field count, row count, ambiguity, image quality), then optionally map to coarse labels such as L1/L2/L3. Avoid claiming that these labels represent a verified external difficulty classification. Oversample error-focused cases only after basic behavior works, and maintain a separate stress-test set rather than making training predominantly adversarial.

### 7.3 Splits and reproducibility

Split by base document and template family before expanding task records or augmented images. A practical starting point is 80% training, 10% validation and 10% held-out test, grouped by template family where enough families exist. The held-out templates should share structural primitives with training but use new combinations and appearances. Keep the original six annotated samples as a fixed diagnostic reference, not training data or a statistically representative test set. With a small pilot, report actual group and record counts rather than promising exact split percentages.

All random choices must derive from explicit seeds. Save the generator configuration, code version, dependency versions, template hashes and font/renderer settings. A new run with the same inputs should reconstruct the same logical document and annotations; pixel-level reproducibility may additionally depend on browser and font versions.

## 8. Validation and export contract

The generator is only useful if its labels are consistent. Perform validation before dataset export rather than relying on downstream training to absorb annotation noise.

### 8.1 Validation gates

| Gate | Checks |
| --- | --- |
| Canonical specification | Unique node IDs, valid roles, unique normalized sibling keys, valid table columns, valid states |
| Render consistency | All required labels and values rendered; no overflow or clipping; intended empty fields truly empty |
| Guided annotation | Requested paths and target shapes match; aliases map to intended fields; absent scalars null; no copied descriptors |
| Induction annotation | Keys exactly normalized; scopes and table titles correct; reserved keys scalar and unique; ignored content omitted |
| Value fidelity | Compare each target leaf against its linked displayed source or explicitly supported computed value |
| JSON | Strict parse, object root, no duplicate keys, no non-finite numbers; exact expected types |
| Token budget | Measure actual processed image + prompt + target sequence; reject or rerender oversized samples rather than truncating target JSON |
| Data integrity | Valid image files, unique sample IDs, grouped split integrity, no duplicated image/schema pairs across splits |

Validate duplicate keys **before** constructing dictionaries or when parsing raw JSON via `object_pairs_hook`; ordinary JSON deserialization can silently discard duplicate keys. For example, detect key collisions when building an annotation from node pairs instead of letting a dictionary overwrite the earlier field.

Use the same image processor and prompt configuration for token profiling, training and evaluation. The earlier processor analysis measured 549–834 total training tokens on the six initial examples, but the zero-shot run produced different visual token counts for two images. The processor settings therefore need to be pinned consistently. Start with a provisional 2,048-token training length and 1,024-token generation budget, then measure the pilot distribution; increase length or constrain layouts if needed. Do not truncate visual placeholders or supervised JSON to fit a limit.

### 8.2 Dataset interface

The exported training dataset should expose the following fields, compatible with the existing loader:

```text
sample_id          Unique task-record identifier
task               part1_schema_guided | part2_schema_induction
difficulty         Coarse generated difficulty label
image              Rendered document image
schema_json        Serialized requested schema (guided task); empty for induction
ground_truth_json  Compact serialized target object
```

Check the exact empty-schema representation against the existing dataset loader before export. Keep provenance in a separate manifest or in additional metadata columns that the training message builder does not consume. Suggested metadata include `base_doc_id`, `document_id`, `template_family`, `domain`, `profile`, `seed`, `variant_id`, `feature_tags`, token statistics and annotation version.

At training time, construct the input from the image, task-specific system prompt and user prompt (including the requested schema for the guided task). Only the target JSON should be appended as the assistant message. The generator's internal roles, typed values, annotations, template identifiers and validation tags must not leak into model inputs. Use assistant-only loss masking where supported and verify it in the training collator.

## 9. Proposed implementation layout

```text
src/
└── data_generation/
    ├── document.py          # Canonical node types and source states
    ├── field_generator.py   # Fictional values and display formatters
    ├── domains.py           # Semantic document-family definitions
    ├── profiles.py          # Composable structural profiles
    ├── schema_generator.py  # Requested aliases, subsets and distractors
    ├── annotation.py        # Both deterministic target builders
    ├── renderer.py          # HTML rendering and layout checks
    ├── augmentation.py      # Readability-preserving variants and negatives
    ├── validation.py        # Contract, source fidelity and token checks
    └── generate_dataset.py  # Sampling, split assignment and export

templates/
├── base.html
├── components/
├── flat/
├── scoped/
├── tabular/
└── mixed/

configs/
└── data_generation.json

data/
└── synthetic/
    ├── images/
    ├── train.jsonl
    ├── validation.jsonl
    ├── test.jsonl
    └── manifest.jsonl

notebooks/
└── 03_synthetic_data_generation.ipynb
```

The notebook should orchestrate and inspect the generator rather than hold all its logic. Python modules should be reusable by a command-line entry point, and paths should remain relative to the repository root. JSONL can reference image paths relative to the dataset root; a loader can convert those paths to image objects or export a Hugging Face Dataset with an image feature.

## 10. Development sequence and evaluation

The generator should be developed in increasing structural complexity. Each phase adds a testable behavior rather than merely increasing sample count.

| Phase | Deliverable | Acceptance criteria |
| --- | --- | --- |
| 1. Contract and flat generator | Canonical model, normalizer, simple renderer, both annotators | Exact keys/values, absent vs blank distinction, raw compact JSON |
| 2. Scoped documents | Role-aware fields, section components, paired schemas | Repeated labels remain scoped; role swaps and reordering give correct targets |
| 3. Tables | Table model, row generator, requested column selection | Correct titles, row count, columns, string types and null cells |
| 4. Mixed and negative documents | Header/footer policy, arithmetic, blank/unreadable generator | No decoration leakage; unique reserved keys; correct Boolean and empty object |
| 5. Diversity and audit | Domain families, layout variants, controlled augmentation | Coverage matrix populated, no visible/target mismatch in sampled audit |
| 6. Pilot and evaluation | Grouped splits, token report, training-ready dataset | 100% programmatic validation; no target truncation; baseline comparison on held-out images |

For the first fine-tuning experiment, use language-model LoRA with the vision encoder frozen. The baseline suggests that output-contract learning is the most urgent problem, and this setting provides a clean test of whether the existing visual representations are adequate. Compare against the untouched model on identical prompts, processor settings and held-out images. Only after examining residual recognition errors should we compare vision-layer adaptation, resolution changes or larger adaptation ranks.

Evaluation should include both overall task scores and error-specific diagnostics: strict JSON validity (including duplicate-key detection), schema placeholder rate, key-path precision/recall, exact string and short-value accuracy, null accuracy split by source state, role binding, table row/cell coverage, reserved-region correctness, and inference length. Use transcription probes as supporting evidence, not as definitive isolation of a vision encoder's contribution.

Retain the existing scoring implementation unchanged for comparability, but add independent contract checks. In the initial scorer, explicit null leaves are not retained in the flattened prediction dictionary, and the six ground-truth objects score only 98.18% against themselves. This is an evaluation limitation, not a reason to omit correct null annotations. Invalid JSON must likewise be tracked separately even if a permissive parser can recover or replace it.

The pilot is intended to verify the generation framework and learning direction. The proposed domain catalog, data proportions, augmentation levels and training size are not empirically optimized. Review the error breakdown on unseen templates after the first run and then increase coverage where the model still fails. More synthetic images are valuable only when they teach additional reliable behavior.

## 11. Design summary

The core design is a deterministic, source-grounded document generator in which semantic information, visible presentation and output annotation remain distinct. Structural profiles teach the model how to represent information; domain families teach it varied vocabulary and semantics; controlled counterfactuals teach it to follow the actual input; rendering diversity improves recognition and spatial robustness. Together these provide a principled route from a general-purpose VLM to a reliable structured document extractor without requiring manual annotation of every generated image.
