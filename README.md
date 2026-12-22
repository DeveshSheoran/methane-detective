# Methane Detective: what kind of source is a methane plume over India coming from?

Satellites can now see single methane plumes over India, but a plume alone does not say whether it comes from a landfill, an oil and gas site or something else. This project trains a classifier on labelled sites **outside** India and asks how well it names the source type **inside** India, using only what the ground looks like from space.

![Methane sites in India](india_methane_map.png)

## Main results

- **The type can be recognised, with limits.** On 167 Indian sites (64 landfills, 103 oil and gas sites) the AUC is 0.89 (95% interval 0.84 to 0.94) and the balanced accuracy is 0.80 (0.73 to 0.86).
- **It knows when it does not know.** When the model is sure (landfill probability at most 0.3 or at least 0.7) it is right for 65 of 68 sites. The other 99 sites are left as "unsure". All three mistakes are oil and gas sites in Upper Assam that the model calls landfills.
- **Google's AI plume map needs a second source.** Of 419 Indian sources in the map, 38 of 39 with a high confidence plume lie within 2 km of a Carbon Mapper plume. Of the other 380, only 34 do.
- **The AI plume map cannot be turned directly into emission rates.** For the same satellite image of the Ghazipur landfill (30 October 2023) the rate is 0.48 t/h from Google's map with our calculation, 0.85 t/h from NASA, 0.98 t/h from Carbon Mapper, and 7.72 t/h in Zhang et al. (2025).

## Data

| Data | Used for |
|---|---|
| MAPL-EMIT plumes v1.0 (Google, on Earth Engine, CC-BY 4.0) | first list of plumes and sources in India |
| Carbon Mapper plume catalogue | source types, emission rates, training labels |
| NASA EMITL2BCH4PLM V002 (doi:10.5067/EMIT/EMITL2BCH4PLM.002) | check of rates |
| AlphaEarth satellite embeddings, 2023 (Google, on Earth Engine, CC-BY 4.0) | features of the ground |
| ESA WorldCover 10 m 2021 v200 (CC-BY 4.0) | share of built and bare land |

The raw data are not in this repository; the scripts download them.

## Method

1. Take every Carbon Mapper landfill and oil and gas site outside India that passes the site rules: 2,109 training sites.
2. Describe each site by its embedding (mean within 200 m), the difference from its surroundings (0.5 to 3 km), and the shares of built and bare land.
3. Fit a standardised logistic regression with balanced classes. The strength of regularisation (C = 0.003) is chosen by leaving out whole world regions, not random sites.
4. Test on Indian sites.

## Run

`python 01_count_india_plumes.py` and so on, up to `10_map.py`, in order. An Earth Engine account is needed for 01, 03, 04, 07 and 08. Scripts 01, 05, 06 and 10 take a shapefile of Indian states with `--shp`; without it, script 01 counts plumes in a box that also covers the neighbouring countries. Python packages: earthengine-api, geopandas, joblib, matplotlib, numpy, pandas, scikit-learn. `label_sheet_39_sources.csv` holds the labels made by hand.

## Limits, please read

- **India was not a fully blind test.** The first model failed on the oil fields of Assam. The setting was then chosen in a better way, without Indian data, but the reason for looking again was the Indian result.
- **Two land cover numbers alone reach the same AUC (0.89).** The embeddings do not rank sites better. What they add is that the 0.5 cut works in India: balanced accuracy 0.80, against 0.52 for land cover alone.
- **Test labels come from Carbon Mapper**, not from ground visits. Against 28 labels that we made ourselves from satellite pictures the model is right for 22.
- **At two places in Gujarat Carbon Mapper gives both types**, landfill and oil and gas, for plumes at nearly the same point. These sites are on the map and in the table but not in the test.
- **Only two types.** Coal, power and sewage sites are too few in India, so the model does not predict them.
- **Rates belong to the moments when a plume was seen.** They are not yearly emissions and must not be added up. Carbon Mapper rates are typically 1.33 times NASA's for the same plume (485 plumes, 79% within a factor of 2).
- **Google sources without a Carbon Mapper plume** are listed in `google_only_sources.csv` as unconfirmed. Many may be false alarms, and no type is given for them.

## Credit and terms of the data

- **Data by Carbon Mapper®** (https://data.carbonmapper.org). Source types, rates and training labels are theirs. `india_methane_sites.csv`, `google_only_sources.csv`, the trained model and the map are derived from their data. They are shared for non-commercial use only, with this credit, on the same terms: https://carbonmapper.org/terms
- MAPL-EMIT: this dataset is produced by Google (CC-BY 4.0).
- The AlphaEarth Foundations Satellite Embedding dataset is produced by Google and Google DeepMind (CC-BY 4.0).
- ESA WorldCover project 2021, contains modified Copernicus Sentinel data (CC-BY 4.0).

## References

- Batchu et al. (2026), Global monitoring of methane point sources using deep learning on hyperspectral radiance measurements from EMIT, arXiv:2604.10094
- Zhang et al. (2025), Environmental Science & Technology, doi:10.1021/acs.est.4c14196
