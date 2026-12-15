# Cuisine taxonomy

Owner: Eyad. Code: `database/cuisines.py`, run as part of the database build. Tests: `tests/test_cuisines.py`.

Google gives each restaurant one primary category (`category_name`) from 79 raw values in our data, many of them about the kind of place rather than the food ("Restaurant", "Family restaurant"). The taxonomy maps them to **19 cuisines**. The raw category is kept unchanged; each restaurant gets one `cuisine_id` and a `cuisine_evidence` saying how it was decided. **615 of 673 restaurants have a cuisine; 38 recommendable restaurants have none** because nothing in their data says what they serve.

The list lives in the `cuisines` table and reaches the chatbot through `get_supported_cuisines()`. Ali's chatbot uses these IDs and does not keep its own list.

## Cuisines

| `cuisine_id` | Display name | Arabic | Raw Google categories | Recommendable (Fifth / First / Rehab) |
| --- | --- | --- | --- | --- |
| `egyptian` | Egyptian | مصري | Egyptian, Koshari, Falafel, Country food restaurant | 69 (44 / 13 / 7) |
| `grills` | Grills & BBQ | مشويات | Barbecue restaurant, Grill, Kebab shop, Kofta, Offal barbecue, Steak house | 32 (22 / 6 / 1) |
| `seafood` | Seafood | مأكولات بحرية | Seafood, Fish & chips, Angler fish restaurant, Seafood market | 46 (23 / 13 / 8) |
| `levantine` | Syrian & Lebanese | سوري ولبناني | Syrian, Lebanese, Palestinian restaurant | 39 (19 / 9 / 11) |
| `middle_eastern` | Middle Eastern | شرقي | Middle Eastern, Arab, Turkish, Yemeni, Mediterranean restaurant | 7 (5 / 2 / 0) |
| `shawarma` | Shawarma | شاورما | Shawarma restaurant | 13 (4 / 5 / 4) |
| `pizza` | Pizza | بيتزا | Pizza restaurant, Pizza Takeout | 43 (16 / 14 / 11) |
| `burgers` | Burgers | برجر | Hamburger restaurant | 51 (19 / 9 / 15) |
| `chicken` | Chicken | فراخ | Chicken restaurant, Chicken shop | 11 (6 / 1 / 3) |
| `sandwiches` | Sandwiches | سندوتشات | Sandwich shop | 3 (2 / 0 / 1) |
| `italian` | Italian | إيطالي | Italian restaurant, Pasta shop | 11 (7 / 2 / 2) |
| `sushi_japanese` | Sushi & Japanese | سوشي وياباني | Sushi restaurant, Sushi takeaway, Japanese, Authentic Japanese, Izakaya, Ramen, Seafood donburi | 31 (20 / 6 / 4) |
| `asian` | Asian | آسيوي | Asian, Asian fusion, Chinese, Wok, Indian restaurant | 9 (5 / 2 / 1) |
| `international` | International | عالمي | American, Western, French, Argentinian, Mexican, East African, Fusion, Eclectic, Brasserie, Bistro, Fine dining | 31 (15 / 5 / 9) |
| `healthy` | Healthy | أكل صحي | Health food restaurant | 0 |
| `breakfast` | Breakfast & Brunch | فطار وبرانش | Breakfast, Brunch, Pancake, Toast restaurant | 19 (11 / 5 / 3) |
| `desserts` | Desserts & Bakery | حلويات ومخبوزات | Bakery, Patisserie, Dessert shop, Donut shop, Ice cream shop, Japanese confectionery shop, Creperie | 22 (19 / 1 / 2) |
| `cafe` | Cafés | كافيهات | Cafe, Coffee shop, Coffee stand, Cafeteria, Lounge bar, Bar, Juice shop | 43 (26 / 4 / 11) |
| `fast_food` | Fast food | وجبات سريعة | none directly; see "Fast food is a style" | 84 fast-food places (49 / 12 / 17); 18 of them have no more specific cuisine |

Recommendable counts include restaurants with an unresolved location, so the three areas do not always add up to the total.

## Fast food is a style, not only a cuisine

McDonald's is both burgers and fast food, but the shared contract gives each restaurant one `cuisine_id`. So fast food is stored separately, as `restaurants.is_fast_food`:

- `is_fast_food = 1` when Google lists "Fast food restaurant" among the place's categories, or its name is a fast-food chain (McDonald's, Hardee's, KFC, Burger King, Pizza Hut, Papa John's, Domino's, Buffalo Burger, Bazooka, Cook Door, Wimpy, Subway). The chain list catches branches that Google does not mark, such as two Buffalo Burger branches and one Papa John's.
- `cuisine_id` still says what the place serves: McDonald's is `burgers`, KFC `chicken`, Pizza Hut `pizza`.
- A request for the cuisine `fast_food` returns every place with `is_fast_food = 1`, whatever it serves; a request for `burgers` includes McDonald's.

110 restaurants are fast food (84 recommendable): 30 burgers, 14 pizza, 5 chicken, 4 Syrian & Lebanese, 4 Egyptian, 3 shawarma and others, plus 18 with no more specific cuisine (`cuisine_id = fast_food`). No contract change is needed.

## Decision rules

The first rule that applies decides.

1. **Category (`category`).** The primary Google category is in the table above.
2. **Name (`name`).** The primary category is generic or missing, and the restaurant's name names a cuisine:

   | Cuisine | Words in the name |
   | --- | --- |
   | pizza | pizza, بيتزا |
   | burgers | burger, برجر; chains McDonald's, Hardee's |
   | chicken | chicken, فراخ, دجاج, بروست, broast, wings; chain KFC |
   | shawarma | shawarma, shawerma, شاورما, شاورمجي |
   | sushi_japanese | sushi, سوشي |
   | seafood | fish, seafood, سمك, اسماك, جمبري, shrimp, crab |
   | grills | grill, مشويات, mashwiyat, كباب, كبابجي, BBQ, حاتي, كفتة, kofta, شواية |
   | egyptian | كشري, koshary, فول, فلافل, طعمية, فطير, كبدة, سجق, حواوشي, طواجن, hamam / حمام |
   | levantine | شامي, سوري, Beirut, بيروت, Lebanese |
   | desserts | patisserie, حلويات, crepe, كريب, bakery, مخبز |
   | cafe | cafe, café, coffee, قهوة, كافيه |

   Two refinements: when a name holds a dish and also a region or kind of place ("شاورمة … السورية", Syrian shawarma), the dish wins; and "cafe" counts only if the name does not also say "restaurant" or "مطعم", so "Sovrano Restaurant & Cafe" is not a café.
3. **Secondary category (`secondary_category`).** The primary category is generic, the name is silent, and one of Google's other categories for the place is in the table above (the first one in Google's order).
4. **Fast food (`fast_food`).** The primary category is "Fast food restaurant" and nothing more specific was found; the cuisine itself is then `fast_food`.
5. **Manual (`manual`).** A team decision in `data/cuisine_manual.csv` wins over rules 1-4. Values must be a `cuisine_id` from the table; anything else is ignored and reported by the build.

Otherwise `cuisine_id` is NULL with the reason in `cuisine_evidence`: `generic_category` (for example "Restaurant", "Family restaurant" with nothing more specific), `name_names_two_cuisines`, or `no_category`.

**Generic categories** (never set a cuisine by themselves): Restaurant, Fast food restaurant, Family restaurant, Delivery Restaurant, Takeout Restaurant, Buffet restaurant, Soup kitchen, Food court, Lunch restaurant.

| `cuisine_evidence` | Restaurants | Recommendable |
| --- | ---: | ---: |
| `category` | 486 | 409 |
| `name` | 79 | 61 |
| `secondary_category` | 12 | 10 |
| `fast_food` | 38 | 18 |
| `generic_category` (no cuisine) | 58 | 38 |

## Design decisions and ambiguous cases

- **One cuisine per restaurant.** The shared contract has a single `cuisine_id`. A place that serves several cuisines gets the one from its primary category: "Fuego - Grill and Sushi bar" is a "Sushi restaurant" on Google, so it is `sushi_japanese`, not `grills`. If the team needs several cuisines per restaurant, that is a contract change (`cuisine_ids`) agreed by all three owners.
- **A specific primary category always wins over the name.** The name is used only when the category says nothing about the food.
- **Shawarma, pizza and burgers are their own cuisines**, although they could be grouped under "Fast food" or "Syrian": they are what users ask for by name.
- **Koshari, falafel and liver sandwiches are Egyptian.** Users ask for "أكل مصري"; the dish names are kept as name words.
- **Pizza is not assumed to be Italian.** "Pizza restaurant" maps to `pizza`; only "Italian restaurant" and "Pasta shop" map to `italian`.
- **Cafés are a supported cuisine.** They are kept as restaurants (team decision), and users ask for them.
- **Fast food is a style.** As a cuisine it is a last resort, used only when nothing more specific is known; as the `is_fast_food` flag it covers every fast-food place. McDonald's and Hardee's are burgers and fast food; KFC is chicken and fast food.
- **`healthy` has one restaurant, which is not recommendable**, so it has no results. The recommendation functions list only cuisines with at least one recommendable restaurant.
- **Chain names are a small fixed list** (McDonald's, Hardee's, KFC), written down rather than guessed.

## Arabic names

`cuisines.display_name_ar` holds an Arabic name for each cuisine (column "Arabic" above). The shared `CuisineOption` contract has one `display_name`, which uses the English name; the Arabic names are available to the chatbot from the database and this document.
