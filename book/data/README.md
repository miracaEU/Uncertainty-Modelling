# Data for the uncertainty notebook

Everything the notebook needs to run the uncertainty model, about 10 MB. `MANIFEST.csv` lists every file with its size and SHA-256.

## `stage1/`: exposure profiles

For each infrastructure type (`{country}_{asset}`):

| File | Contents |
|---|---|
| `_segments.parquet` | One row per infrastructure feature (line segment, polygon or point): its object type, the damage-curve groups it belongs to, its river and coastal protection standard, and the per-basin return-period shifts under global warming. |
| `_{hazard}_profiles.parquet` | For each feature and return period: how much of it is exposed (metres of line, m² of area or a point) at which hazard intensity. Hazards: `river`, `coastal`, `earthquake`, `windstorm`. |
| `_coastal_{year}_{SSP}_profiles.parquet` | The same for coastal flooding under sea-level rise (2030, 2050, 2100; SSP1-2.6, 2-4.5, 5-8.5). |
| `_meta.json` | Provenance and summary counts of the overlay. |

These are the outputs of Stage 1 of the uncertainty study (`src/preprocess.py`): the hazard-exposure overlay, done once per country and asset type with [DamageScanner](https://github.com/VU-IVM/DamageScanner). The notebook does not redo the overlay. To add another country, run Stage 1 for it, then `python -m src.export_book_data --country <ISO3> --assets ...`.

## `curves/`: damage curves

- `Table_D2_Hazard_Fragility_and_Vulnerability_Curves_V1.1.0_conversions.xlsx`: the MIRACA multi-hazard vulnerability and fragility curves (flood depth-damage and windstorm curves), with the cost tables.
- `EQ_fragility.xlsx`: the earthquake fragility curves, converted to expected damage ratios per ground-motion level.

## Sources

| Input | Source |
|---|---|
| Infrastructure | MIRACA critical infrastructure exposure database, derived from © OpenStreetMap contributors (ODbL 1.0) |
| River flood depth | JRC pan-European river flood hazard maps, RP 10-500 (Baugh et al., 2026) |
| River flood protection | JRC European flood protection standards (Dottori et al., 2023) |
| Climate change, rivers | Per-basin shifts of the 10-, 100- and 500-year floods under 1.5-4 °C warming |
| Coastal flood depth | CoCliCo coastal flood hazard (collection `cfhp_all`, low-defended), present day and sea-level-rise scenarios |
| Coastal protection | COASTPROS-EU 2025, per NUTS2 region |
| Earthquake | ESHM20 peak ground acceleration with site amplification (Danciu et al., 2024) |
| Windstorm | 3-second gust return-period maps (Priestley et al., 2023) |
| Damage curves and costs | MIRACA vulnerability database (Nirandjan et al., 2024) |

Derived data from OpenStreetMap is subject to the [Open Database License](https://opendatacommons.org/licenses/odbl/). Cite the sources above when you use these files.
