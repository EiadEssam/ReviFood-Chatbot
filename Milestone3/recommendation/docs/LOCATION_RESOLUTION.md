# Location resolution

Owner: Eyad. Code: `database/locations.py`, run as part of the database build. Tests: `tests/test_locations.py`.

Every restaurant gets a normalized `location_id`: `fifth_settlement`, `first_settlement` or `al_rehab`, or NULL when the evidence is missing or contradictory. **636 of 673 restaurants are placed (578 by the automatic rule, 58 by documented team decisions); 37 stay unresolved, none of them a popular recommendable restaurant.** The exact search label stays in `source_area`, and `location_evidence` records how each decision was made.

![Location resolution map](location_resolution_map.png)

## The problem

The restaurants were collected with two Google Maps searches. One search label, "Fifth Settlement", covers a single compact area. The other, "Rehab/First Settlement", combines two different places: Al Rehab is a gated city built by Talaat Moustafa Group, and First Settlement is a separate, older district. The label says where the search was aimed, not where a restaurant is. In fact 121 of its 391 restaurants are on the 90th Street band of Fifth Settlement.

## Sources

| Source | What it gives |
| --- | --- |
| [Wikipedia, "Al Rehab"](https://en.wikipedia.org/wiki/Al_Rehab) | Al Rehab city centre 30.066271 N, 31.485601 E; area about 9 km² |
| [Aqarmap, First Settlement](https://aqarmap.com.eg/en/neighborhood/cairo/new-cairo/first-settlement/) | First Settlement neighbourhoods, including Al-Banafsaj (البنفسج) |
| Each restaurant's Google Maps record | Name, address, mall, street, coordinates |

No published boundary polygon for Al Rehab or First Settlement could be obtained, so the method does not draw borders. It relies on each restaurant's own words, checked against its neighbours. The Wikipedia centre is used only to check the result, not by the rule.

## Rule

Evidence, strongest first. The first step that applies decides.

1. **Own text (`text`).** The restaurant's name, address, mall, street or neighbourhood names exactly one area:

   | Area | Words matched (case-insensitive) |
   | --- | --- |
   | `al_rehab` | rehab, ElRehab, الرحاب, رحاب, السوق الشرقي, Eastern Market, East Market, East Court |
   | `first_settlement` | First Settlement, 1st Settlement, التجمع الأول / الاول, البنفسج, Banafsaj, Banafseg |
   | `fifth_settlement` | Fifth Settlement, 5th Settlement, التجمع الخامس, Tagmoaa 5, الحي الخامس, 90th, Teseen, التسعين, شارع 90 |

   Phrases that name an area without being inside it are removed first: "Rehab Bridge", "كوبري الرحاب", "after / before Rehab". The text label is accepted only if, among the other text-labelled restaurants within 1 km (when there are at least 3), at least half name the same area.

2. **Search area (`search_area`).** The place came from the Fifth Settlement search and its text names no area.

3. **Nearby restaurants (`nearby_restaurants`).** No text evidence, but at least 3 restaurants placed by their own text lie within 1 km, and at least 80% of them are in the same area.

Otherwise the restaurant stays unresolved, with the reason in `location_evidence`.

4. **Manual decision (`manual`).** After the automatic rule, `data/location_manual.csv` is applied: one row per restaurant, with `place_id`, `location_manual` and a note. A manual decision wins over the automatic result; blank cells and values other than the three location IDs are ignored. Current decisions (team decision, 2026-12-15): the malls and sites **Garden 8, Concordia 1, O1 New Cairo, The Waterway Residential and Renaissance Cairo Mirage City Hotel are in First Settlement**. This covers 20 restaurants listed in those places plus 2 at the same sites (Barbar By D, at The Waterway; Citron Restaurant, at the Mirage City hotel). All 22 were unresolved before. In a second pass the team decided the 36 recommendable unresolved restaurants with 100 or more Google ratings one by one (31 First Settlement, 5 Al Rehab), using the restaurants placed nearby, the address and the Google Maps page. "White (The Waterway 2)", a separate development on 90th Street, is not included; its restaurants are placed in Fifth Settlement by their own text.

Not used as evidence: Google's `city` field, which is often wrong (for example "Nasr City" for places inside Fifth Settlement), and `city_clean`, which for most corrected rows repeats the combined search label.

**Fallback coordinates.** When at least 5 places share one exact point, that point is Google's fallback position, not a real location. 28 places share 30.008487, 31.428476. Their coordinates are not used for any distance check, but their text still counts: for example مطعم البحار, address "التجمع الاول بنفسج 9", is placed in First Settlement although it came from the Fifth Settlement search.

Settings (in `locations.py`): `RADIUS_KM = 1.0`, `MIN_NEIGHBOURS = 3`, `MIN_AGREEMENT = 0.8`, `FALLBACK_POINT_MIN_PLACES = 5`.

## Results

| `location_evidence` | Al Rehab | Fifth Settlement | First Settlement | Unresolved | Total |
| --- | ---: | ---: | ---: | ---: | ---: |
| `text` | 58 | 112 | 17 | | 187 |
| `search_area` | | 238 | | | 238 |
| `nearby_restaurants` | 59 | 52 | 42 | | 153 |
| `manual` | 5 | | 53 | | 58 |
| `text_contradicts_neighbours` | | | | 5 | 5 |
| `nearby_restaurants_disagree` | | | | 8 | 8 |
| `too_few_nearby_restaurants` | | | | 24 | 24 |
| **Total** | **122** | **402** | **112** | **37** | **673** |

By search label: all 282 places from the Fifth Settlement search are placed (281 in Fifth Settlement, 1 in First Settlement by its address). Of the 391 from the combined search, 122 are in Al Rehab, 121 in Fifth Settlement, 111 in First Settlement, and 37 are unresolved.

Recommendable restaurants per location: Al Rehab 101, Fifth Settlement 297, First Settlement 106, unresolved 32 (none with 100 or more Google ratings). An unresolved restaurant is never returned for a location filter, but it can still be found by name.

## Unresolved cases

| Reason | Count | What it means | Example |
| --- | ---: | --- | --- |
| `text_contradicts_neighbours` | 5 | The text names an area, but the restaurants around it are in another | Khabzino, "ميدان الرحاب" (Rehab Square), among First Settlement places; "El Rehab", a restaurant name, in First Settlement |
| `nearby_restaurants_disagree` | 8 | Neighbours split between areas | |
| `too_few_nearby_restaurants` | 24 | Fewer than 3 placed restaurants within 1 km | Places in the north-west and along Mohammed Naguib Axis |

The counts above are the automatic rule's reasons for the restaurants that are still unresolved. A restaurant decided by hand shows `manual` instead; for example طاسة بلدي ("BYard Mall Banafseg, N 90th Street", text naming two areas) and SPLIT were decided as First Settlement by the team.

To decide more of them by hand, add rows to `data/location_manual.csv` and rebuild.

To list them:

```sql
SELECT title, location_evidence, address, latitude, longitude, url
FROM restaurants WHERE location_id IS NULL ORDER BY location_evidence, title;
```

## Limitations

- The rule depends on how restaurants describe themselves. A wrong address on Google can place a restaurant wrongly if its neighbours do not contradict it.
- Places near a border can flip with the settings; for example "3 FOODS" sits at the 1 km edge of its neighbourhood and is unresolved.
- "Al Rehab" includes Al Rehab 2 and the Eastern Market (السوق الشرقي) in the east, up to about 31.518 E.
- A verified boundary polygon for each area would allow coordinate-only placement of the 37 unresolved restaurants.
- The 58 manual decisions rest on the team's knowledge and on Google Maps, not on a published boundary. Five of them go against most of their neighbours: طاسة بلدي and momo's burger (B-Yard Mall / Carrefour Banafsaj, among Fifth Settlement places on 90th Street), Wimpy and Pizza Hut at Bellagio, and KAZDORA. They are documented in `data/location_manual.csv`.
