# Terms of the shipped data and generated files

This page lists every data file the repository ships or generates, the sources it is built from,
the terms those sources state and the attribution they require. It summarises what each source says;
it is **not legal advice**. The open items at the end must be settled by the authors before the
repository is made public. Details of every source (publisher, dataset, period, URL) are in
[docs/DATA.md](../docs/DATA.md).

## Licences referred to

| Short name | Licence | URI |
|---|---|---|
| CC BY-SA 2.5 IN | Creative Commons Attribution-ShareAlike 2.5 India | https://creativecommons.org/licenses/by-sa/2.5/in/ |
| CC BY-SA 4.0 | Creative Commons Attribution-ShareAlike 4.0 International | https://creativecommons.org/licenses/by-sa/4.0/ |
| GODL-India | Government Open Data License - India | https://data.gov.in/government-open-data-license-india |
| ODbL | Open Data Commons Open Database License 1.0 | https://opendatacommons.org/licenses/odbl/1-0/ |
| CC BY-NC-SA 4.0 | Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International | https://creativecommons.org/licenses/by-nc-sa/4.0/ |

## Input files

| File | Sources | Terms stated by the source | Attribution |
|---|---|---|---|
| `data/raw/cleaned_dataset.csv` | Census of India 2011 tables via OpenCity; MoHUA Smart Cities Mission tables on data.gov.in; BBMP and BMTC inventories via OpenCity; BWSSB July-2025 water columns (unused); the earlier project's copy of the WQS 2013 score (unused) | Census tables: listed on OpenCity as "Other (Public Domain)". data.gov.in tables: GODL-India. BBMP/BMTC inventories: no licence stated on the dataset pages, so the OpenCity site terms apply (CC BY-NC-SA 4.0 and ODbL, which include a non-commercial condition). BWSSB columns: unknown. Score column: see the Databook row. | "Census of India 2011, via OpenCity (data.opencity.in)"; "MoHUA, Smart Cities Mission, Open Government Data Platform India (data.gov.in)" with the dataset URL; "BBMP / BMTC via OpenCity (data.opencity.in)" |
| `data/raw/BBMP_oldWards.geojson` | DataMeet, Municipal_Spatial_Data | CC BY-SA 2.5 IN (share-alike: the file and boundary data derived from it must be shared under the same licence) | "Ward boundaries: DataMeet, Municipal_Spatial_Data, BBMP_oldWards.geojson (CC BY-SA 2.5 India)", wherever the map is shown |
| `data/reference/ward_zone_lookup.csv` | Wikipedia contributors, *List of wards in Bangalore (2009-2023)*, revision 1355889024 | CC BY-SA 4.0 (share-alike) | "Wikipedia contributors, List of wards in Bangalore (2009-2023), revision 1355889024, CC BY-SA 4.0" |
| `data/reference/wqs2013_databook_categories.csv` | Janaagraha Centre for Citizenship and Democracy, *Ward Quality Score Databook 2013* (values parsed from the public PDF) | **No licence stated. Redistribution terms not yet confirmed (open item 1).** | "Janaagraha Centre for Citizenship and Democracy (2013), Ward Quality Score Databook 2013" |
| `data/reference/feature_dictionary.csv` | Written by this project | The repository's code licence, once the authors choose one (open item 2) | - |

## Generated files

Every generated file is derived from the inputs above and keeps the obligations of **all** the
sources it combines: attribution of each source, share-alike (CC BY-SA 2.5 IN for ward names, the
2001 population behind the growth feature and the map; CC BY-SA 4.0 for zones and constituencies),
the non-commercial condition of the OpenCity site terms where they apply, and whatever terms
Janaagraha sets for its scores.

| File(s) | Built from | Carries |
|---|---|---|
| `data/processed/` (`wards.csv`, `ward_features.csv`, `feature_names.txt`, `data_quality_report.json`) | all input files | Databook scores and ranks (`wards.csv`), DataMeet names and 2001 population, Wikipedia zones and constituencies, census and municipal inputs |
| `results/` (CSV, JSON and figures) | `data/processed/`, the models | Databook scores (for example `ward_table.csv`, `oof_predictions.csv`, `cvplus_intervals.csv`), ward names, zones and constituencies, model outputs |
| `models/final_model.joblib`, `models/model_card.json` | `data/processed/` (the model is fitted on the Databook target) | everything the model was fitted on |
| `templates/` | the inputs of ward 1 (`cleaned_dataset.csv`, the 2001 population of the boundary layer) | census, municipal and DataMeet values |
| `docs/feature_correlations.csv` | `data/processed/` and the Databook target | correlations with the Databook scores |

The dashboard shows the Databook scores, the map and values from all the other sources, so it must
show the attributions above (it does: map credit on the Map page, sources on the About page).

## Open items before a public release

1. **Janaagraha Databook.** Obtain written permission from Janaagraha to redistribute the ward scores
   parsed from the Databook (the reference file and every generated file listed above that carries
   them), and record it, with its date, in docs/DATA.md. Until then the repository must not be made
   public with these files.
2. **Code licence.** The authors have not yet chosen a licence for the code; until they add one, no
   licence is granted for it.
3. **BWSSB July-2025 columns.** Their provenance and licence are unknown. They are not used, but they
   are still in `data/raw/cleaned_dataset.csv`; releasing a copy without them changes the file's
   checksum, which the paper's Appendix A quotes (see docs/DATA.md).
4. **Combined terms.** Check, with legal advice, that the share-alike licences and the non-commercial
   OpenCity site terms can be met together for the generated files.
