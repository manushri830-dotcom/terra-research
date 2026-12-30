# Labelling protocol (blind visual interpretation)

Goal: record what you SEE on satellite imagery at each sampled location. You are not deciding what
causes the heat, and you must not look anything up that would tell you the OpenStreetMap context.

## Rules
1. **Stay blind.** Do not open `reports/terra_map.html`, `cluster_profile.csv` or any report for these
   clusters until every row is labelled. The sheet deliberately hides persistence, OpenStreetMap
   flags and FIRMS information.
2. Open `satellite_url` for a row. Zoom in to street level (the link starts at zoom 17), then zoom out
   once to see the surroundings. Spend about 2-3 minutes per location.
3. Choose the single category that best describes what is at the marked point (look within about 300 m).
4. Give a confidence: **1** = a guess, **2** = fairly sure, **3** = clear.
5. If a map label or place name is shown, you may note it in `notes`, but choose the category from what
   you see in the imagery.
6. If imagery is too old, blurred, cloudy or the point is ambiguous, choose `cannot_tell`.
7. Optionally write the imagery date you saw in `imagery_date_seen`.
8. Edit only these columns: `visible_category`, `confidence_1_to_3`, `imagery_date_seen`, `notes`.
   Keep the header row. Save as **CSV (UTF-8)** under the same name.
9. Do not regenerate the sheet after you have started: it refuses to overwrite your work unless forced.
10. You have probably looked at the interactive map before. If you recognise a location, or remember its
    OpenStreetMap information from the map, write **seen before** in `notes`. The evaluation reports how
    many rows carry that note, so the limitation is measured instead of hidden.

## Categories (write the code exactly as shown)
| code | use when you see |
|---|---|
| `industrial_looking` | large sheds or plant buildings, chimneys, tanks, furnaces or kilns, storage yards, conveyors, rail sidings serving a facility |
| `mining_quarry` | open pits, excavation benches, spoil heaps, haul roads, exposed rock faces |
| `waste_landfill` | large heaps of dumped or mixed material, waste mounds, sorting or dumping yards |
| `farmland_vegetation` | fields, orchards, forest, scrub or grass with no dominant built structures |
| `built_up_residential` | houses, streets, markets, villages or towns |
| `water_other` | water bodies, bare ground, roads only, or anything not listed above |
| `cannot_tell` | imagery unusable or the point is ambiguous |

## After labelling
Run `python -m terra.labelling evaluate`. It joins your labels to the OpenStreetMap flags and reports
plain counts with wide intervals. It will refuse to run if a category is misspelt, a confidence is
missing, or the sheet no longer matches the current clusters.

## What this can and cannot show
One labeller, unknown imagery dates and a small sample. The result is a first sanity check of the
OpenStreetMap flags, not a validation of any source attribution.
