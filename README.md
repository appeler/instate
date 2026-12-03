# instate: state and language composition estimates for Indian surnames

[![CI](https://github.com/appeler/instate/actions/workflows/ci.yml/badge.svg)](https://github.com/appeler/instate/actions/workflows/ci.yml)
[![image](https://img.shields.io/pypi/v/instate.svg)](https://pypi.org/project/instate)
[![Documentation](https://github.com/appeler/instate/actions/workflows/docs.yml/badge.svg)](https://github.com/appeler/instate/actions/workflows/docs.yml)
[![image](https://static.pepy.tech/badge/instate)](https://pepy.tech/projects/instate)
[![Models](https://img.shields.io/badge/%F0%9F%A4%97-models-yellow)](https://huggingface.co/gojiberries/instate)

Instate looks up electoral-roll surname shares across 35 states and union
territories and estimates shares for unseen surnames with a calibrated
character model. It derives language compositions by mixing state shares
with Census 2011 mother-tongue shares.

The lookup contains 1,762,371 surname strings. Lookup and training retain
only surname-state cells with at least three source occurrences; totals
sum those retained cells. Most source rolls are from 2017, with Assam and
Lakshadweep from 2026. The outputs describe name patterns, not an
individual's residence, origin, or language.

Results follow the appeler [inference contract](https://github.com/appeler/appellation),
composition form: every row carries proportions that sum to one, explicit
abstention with a machine-readable reason instead of a default distribution,
and provenance columns identifying the exact artifacts used.

## Installation

    pip install instate

## Usage

`lookup_state_composition` reports the electoral-roll shares for surnames in
the table and abstains on the rest:

```python
import instate

result = instate.lookup_state_composition(["dhingra", "sood", "qzxv"])
result[
    [
        "surname",
        "scored",
        "abstention_reason",
        "state_share_delhi",
        "state_share_punjab",
        "surname_record_count",
    ]
]
#   surname  scored  abstention_reason  state_share_delhi  state_share_punjab  surname_record_count
#   dhingra    True               <NA>              0.531               0.232                  7556
#      sood    True               <NA>              0.191               0.358                 29961
#      qzxv   False  out-of-dictionary               <NA>                <NA>                  <NA>
```

`estimate_state_composition` runs the temperature-scaled BiLSTM for the same
quantity, including surnames the table has never seen:

```python
result = instate.estimate_state_composition(["chintalapati"])
```

`estimate_language_composition` mixes state evidence with each state's
Census 2011 mother-tongue shares. By default it uses the lookup where the
surname is known and falls back to the model, recording which in a
`language_basis` column:

```python
result = instate.estimate_language_composition(["sood", "chintalapati"])
result[["surname", "language_basis", "language_share_punjabi", "language_share_telugu"]]
```

DataFrame input uses the fleet signature: `data` first, then the column
name, with every option keyword-only.

```python
import pandas as pd

frame = pd.DataFrame({"lastname": ["sharma", "patel"], "person_id": [1, 2]})
result = instate.lookup_state_composition(frame, "lastname")
```

Two reference lookups round out the API: `lookup_state_official_languages`
maps states to their official languages, and `list_supported_states` returns
the 35-state vocabulary.

## Optional coverage adjustment

`instate.coverage.adjust_surname_counts` expands observed surname counts to
explicit, edition-matched electorate totals under a supplied MCAR assumption.
It returns observed counts, estimated counts, weights, and coverage diagnostics
separately. It does not change the lookup, model, or minimum observed-support
threshold. Surname resolution remains in `upnaam`.

See the [coverage guide](https://github.com/appeler/instate/blob/main/docs/coverage.md)
for a runnable example, output schema, and denominator choices. The working frame
is a census-like adult electorate, operationalized by printed roll totals.

## What the outputs mean

The state shares' denominator is the surname's retained occurrences across
included rolls. Cells with fewer than three occurrences are excluded before
normalization from both lookup and training; their counts do not contribute
to the published total. This is not a count of people in the current
population. The model targets the same kind of retained-record distribution,
with probabilities temperature-scaled against held-out surnames. In 3.6, the
lookup adds the recovered Andhra Pradesh 2017 roll to the reconciled Gujarat,
J&K, Telangana, and Lakshadweep inputs, while the model and its calibration retain
their 3.2 training sources. The lookup and model therefore
share an estimand, but not an identical source revision.

The language composition is defined, not observed:

    p(language | surname) = sum over states of
        p(state | surname) x census mother-tongue share of the language in the state

The mother-tongue shares come from Census of India 2011 table C-16, with
Telangana aggregated from its ten 2011 districts and languages below a 1%
share in every state pooled into `other`
([builder](https://github.com/appeler/instate/blob/main/model_training/build_state_language_shares.py), provenance and
hashes in the shipped manifest). Two caveats are part of the definition:
C-16 records mother tongue, not languages spoken, and the mixing assumes
language and surname are independent within a state, which understates
community-specific associations.

Known data weaknesses include incomplete source coverage and selective surname
evidence in several states. Trailing-vowel spelling variants (Kannada `patila`,
Odia `dasa`) are merged into their canonical forms (`patil`, `das`).

## Abstention

A surname the package cannot support gets `abstained = True` and a reason
from the contract's shared vocabulary (`missing-name`, `no-letters`,
`unsupported-script`, `out-of-dictionary`, `insufficient-evidence`), never a
default distribution. Supported input is romanized ASCII `a` to `z`; the
model additionally requires three supported characters.

## Model and evaluation

Version 3.6 retains the 3.2 checkpoint and its matching calibration. A retrained
candidate had worse record-weighted validation log loss (1.434 versus 1.373),
Brier score (0.263 versus 0.235), and top-three record mass (78.1% versus 79.2%)
on the same 20,000 names with updated targets. Its Karnataka result improved.
The paired surname-bootstrap interval for the log-loss difference includes zero
(-0.016 to 0.131); retaining the existing model is a conservative decision, not
proof of a population-level performance difference. The comparison is recorded
in `model_training/roll_recovery_model_diagnostic.json`.

The following training details and historical comparison describe the retained
3.2 model, not a model trained on the 3.6 lookup.

The state model is a two-layer character-level bidirectional LSTM trained on
1,483,554 canonical names. Hash assignment fixes the train, validation, and
test memberships. A separate hash orders validation names: the first 20,000
choose the epoch with the lowest record-weighted cross-entropy, and the other
165,724 fit one calibration temperature (1.200). Training restored
epoch 7 after eight epochs.

These uncalibrated scores use the 20,000 names that chose the checkpoint
(4,527,362 retained records). They are development evidence and do not
establish generalization. The historical test had already informed development;
it was not rescored, and this checkpoint cannot claim an untouched test result.

| Checkpoint | Log loss | Brier score | Top-three record mass |
| --- | ---: | ---: | ---: |
| Released 3.1 | 1.473 | 0.276 | 79.2% |
| Earlier initials candidate | 1.553 | 0.288 | 78.4% |
| Corrected selection | 1.374 | 0.235 | 79.2% |

Lower log loss and Brier score indicate closer agreement with the retained
state distributions. Top-three coverage is the share of record mass assigned
to those states. These measures weight source records, not people.

The checkpoint, data, split memberships, and calibration are bound by hashes.
The training and comparison records are in `model_training/karnataka_2017_training.json`
and `model_training/karnataka_2017_model_diagnostic.json`. Earlier test results
remain under `model_training/history/` and describe earlier checkpoints.

Model artifacts download automatically from a pinned Hugging Face revision.
For offline use, set `INSTATE_MODEL_DIR` to a directory containing
`instate_state_lstm.safetensors`, the matching calibration JSON, and lookup Parquet.

## Data

Sources: [parsed electoral rolls](https://doi.org/10.7910/DVN/MUEGDT) and
[source PDFs](https://doi.org/10.7910/DVN/OG47IV).
Census language shares rebuild from the pinned census downloads with
`model_training/build_state_language_shares.py`.

### Coverage by state

The source rolls do not cover every state equally. Coverage below is the
published lookup's retained record weight divided by the state's electorate at
the 2019 general election. This combines roll coverage, surname selection, and
the three-occurrence cell filter; it is not the share of elector cards parsed.
Where a state is short, the lookup and training data contain fewer records for
its surnames, and a surname shared with a better-covered state is pulled toward
that state.

| Coverage | States |
| --- | --- |
| 85 to 100 percent | Bihar, Odisha, Jharkhand, Goa, Tripura, Manipur, Maharashtra, Meghalaya, Haryana, Chandigarh, Puducherry, Punjab, Madhya Pradesh, Arunachal Pradesh, Mizoram, Uttarakhand, Sikkim, Tamil Nadu, Rajasthan, Uttar Pradesh, West Bengal, Himachal Pradesh |
| 80 to 85 percent | Gujarat, Nagaland, Daman and Diu, Telangana (English 2017 rolls, rebuilt in 3.1), Kerala |
| 55 to 70 percent | Delhi |
| under 55 percent | Andhra Pradesh; Jammu and Kashmir and Ladakh (selective surname evidence from the recovered English, Hindi and Urdu rolls) |
| 2026 roll | Assam (the 2026 final roll, all 126 constituencies; 113 percent of the 2019 electorate) |

Andaman and Dadra now use edition-matched printed controls rather than the
2019 benchmark above. Parse coverage and usable surname coverage are distinct:

| Rebuilt frame | Printed electorate | Parsed frame records | Recorded surname selections | Retained lookup records |
| --- | ---: | ---: | ---: | ---: |
| Andaman, final 2017 | 277,983 | 277,987 | 182,787 | 173,773 |
| Dadra, draft 2017 | 217,934 | 217,934 | 155,108 | 147,736 |
| Gujarat, 2017 | 36,917,881 | 36,913,368 | 36,699,419 | 36,575,058 |
| Andhra Pradesh, 2017 | 34,202,919 | 29,281,872 | 19,926,661 | 19,598,337 |

Andaman has six residual one-record discrepancies; the source audit retains
them rather than deleting or inventing records to force agreement. Dadra uses
all 266 draft parts. Final English supplements are missing for 11 parts, so
the incomplete final frame is not mixed into draft counts. Relative-only
surname candidates remain in the separate resolution artifacts, not observed
lookup counts. The retained neural model has not been retrained on these repairs.

Karnataka uses the recovered 2017 archive: 46,549 parts and 40,389,176
active records across 196 of 224 constituencies. The archive omits all 28
Bengaluru constituencies, AC150 through AC177, and 117 parts remain flagged
for reconciliation. Upnaam selects a Latin surname for 17,886,612 records
(44.3%) using household or relation evidence, or the explicit initials fallback,
and abstains on the rest.
After the shared filters, lookup and training retain 17,809,960 Karnataka
occurrences across 97,381 strings. Elector recovery and surname coverage
are different measures; these selective surname counts do not represent
the whole Karnataka electorate. Initials fallbacks retain a usable name
word without establishing that it is a family surname.

Gujarat uses all 43,142 source PDFs. 43,136 parts reconcile exactly to their
printed controls. Six physically truncated PDFs contain 1,087 recoverable cards
against 5,600 printed electors, which accounts for the 4,513-record difference
between the printed and parsed frames. Upnaam maps 36,699,419 selected surnames;
the shared national filters retain 36,575,058 occurrences.

Andhra Pradesh uses 10,954 source PDFs and historical parsed exports for 30,875
additional parts whose PDFs are absent from the published archive. The combined
frame contains 29,281,872 active records against 34,202,919 printed electors;
the source-missing historical portion accounts for all but one record of the
shortfall. Upnaam uses household and relation-name agreement, selects 19,926,661
surname occurrences, and does not infer a surname from token position alone.

J&K uses audited 2018 English, Hindi and Urdu handoffs. The three sources supply
1,947,771 selected occurrences across 6,538 Latin strings after 693,201 exact
Hindi/Urdu edition links are counted once. The shared filters retain 1,942,676
occurrences. The Urdu handoff preserves 4,608,102 active assembly records,
selects 970,947 corroborated native occurrences, and maps all 4,399 selected
Urdu token types. Unsupported source fields remain missing and their records
abstain. These selective counts do not represent the full electorate.

The separate full-roll export retains elector fields, source identities,
printed controls, native names, and complete or explicitly unresolved Latin
renderings. Its [schema and verification contract](https://github.com/appeler/instate/blob/main/model_training/JK_2018_ROLLS.md)
follow the shared electoral-roll parser schema. Demographic enrichment is
evaluated separately from the published 3.6.0 surname inputs above.

Lakshadweep uses 5,025 Latin surname selections from 57,618 active parsed 2026
entries; the shared lookup/training filters retain 3,311 occurrences across 381
strings. This selective sample has much lower surname coverage than the
complete box parse. The current selection sample has only four
Lakshadweep-bearing names. The lookup supplies direct evidence for covered
names. Regional diagnostics and a
comparison with the previous model are in
`model_training/karnataka_2017_model_diagnostic.json`. Chhattisgarh is not in
the vocabulary. Per-state sources, build commands, and what each gap would take
are in [`model_training/prep_er_data/SOURCES.md`](https://github.com/appeler/instate/blob/main/model_training/prep_er_data/SOURCES.md).

## Authors

Atul Dhingra, Gaurav Sood, and Rajashekar Chintalapati.

## Contributor Code of Conduct

The project welcomes contributions from everyone! In fact, it depends on
it. To maintain this welcoming atmosphere, and to collaborate in a fun
and productive way, we expect contributors to the project to abide by
the [Contributor Code of
Conduct](https://www.contributor-covenant.org/version/1/4/code-of-conduct/).

## License

The package is released under the [MIT
License](https://opensource.org/licenses/MIT).

<!-- adjacent:start -->

## 🔗 Adjacent Repositories

- [appeler/naampy](https://github.com/appeler/naampy) — Infer Sociodemographic Characteristics from Names Using Indian Electoral Rolls
- [appeler/outkast](https://github.com/appeler/outkast) — Using data from over 140M+ Indians from the SECC 2011, we map last names to caste \(SC, ST, Other\)
- [appeler/ethnicolr](https://github.com/appeler/ethnicolr) — Canonical package for name-based race and ethnicity estimates using Census, voter-file, and Wikipedia/Wikidata models.
- [appeler/pranaam](https://github.com/appeler/pranaam) — pranaam: predict religion based on name
- [appeler/ethnicolr2](https://github.com/appeler/ethnicolr2) — Maintenance-only preservation of legacy name-based race and ethnicity models. Use appeler/ethnicolr for new projects.

_Powered by [Adjacent](https://github.com/gojiplus/adjacent)_

<!-- adjacent:end -->
