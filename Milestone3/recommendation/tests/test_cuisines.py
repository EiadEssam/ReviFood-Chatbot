"""Tests for the cuisine taxonomy.

Run from the repository root:

    py -m unittest discover -s Milestone3/recommendation/tests -t . -v
"""

from __future__ import annotations

import unittest

from Milestone3.recommendation.database.cuisines import (
    ARABIC_NAMES, CUISINE_IDS, GENERIC_CATEGORIES, TAXONOMY, classify, cuisines_in_name, is_fast_food)


class TaxonomyStructureTests(unittest.TestCase):
    def test_ids_are_unique_and_named(self):
        self.assertEqual(len(CUISINE_IDS), len(set(CUISINE_IDS)))
        self.assertEqual(set(ARABIC_NAMES), set(CUISINE_IDS))

    def test_each_raw_category_maps_to_one_cuisine(self):
        seen = [cat for _, _, cats in TAXONOMY for cat in cats]
        self.assertEqual(len(seen), len(set(seen)))

    def test_generic_categories_never_map_directly(self):
        mapped = {cat for _, _, cats in TAXONOMY for cat in cats}
        self.assertFalse(mapped & GENERIC_CATEGORIES)

    def test_contract_categories_all_covered_or_generic_or_removed(self):
        # every raw category listed in INTEGRATION_CONTRACT.md
        contract = {
            "American restaurant", "Angler fish restaurant", "Arab restaurant", "Argentinian restaurant",
            "Asian fusion restaurant", "Asian restaurant", "Authentic Japanese restaurant", "Bakery", "Bar",
            "Barbecue restaurant", "Bistro", "Brasserie", "Breakfast restaurant", "Brunch restaurant",
            "Buffet restaurant", "Cafe", "Cafeteria", "Caterer", "Chicken restaurant", "Chicken shop",
            "Chinese restaurant", "Coffee roastery", "Coffee shop", "Coffee stand", "Coffee store",
            "Convenience store", "Country food restaurant", "Creperie", "Delivery Restaurant",
            "Dessert shop", "Donut shop", "East African restaurant", "Eclectic restaurant",
            "Egyptian restaurant", "Falafel restaurant", "Family restaurant", "Fast food restaurant",
            "Fine dining restaurant", "Fish & chips restaurant", "Fish store", "Food court",
            "French restaurant", "Fusion restaurant", "Gas station", "Grill", "Grocery store",
            "Hamburger restaurant", "Health food restaurant", "Ice cream shop", "Indian restaurant",
            "Italian restaurant", "Izakaya restaurant", "Japanese confectionery shop",
            "Japanese restaurant", "Juice shop", "Kebab shop", "Kofta restaurant", "Koshari restaurant",
            "Lebanese restaurant", "Lounge bar", "Market", "Mediterranean restaurant",
            "Mexican restaurant", "Middle Eastern restaurant", "Nut store", "Offal barbecue restaurant",
            "Palestinian restaurant", "Pancake restaurant", "Patisserie", "Pizza Takeout",
            "Pizza restaurant", "Ramen restaurant", "Restaurant", "Sandwich shop",
            "Seafood donburi restaurant", "Seafood market", "Seafood restaurant", "Shawarma restaurant",
            "Shopping mall", "Soup kitchen", "Steak house", "Sushi restaurant", "Sushi takeaway",
            "Syrian restaurant", "Takeout Restaurant", "Toast restaurant", "Turkish restaurant",
            "Western restaurant", "Wok restaurant", "Yemeni restaurant",
        }
        removed = {"Gas station", "Convenience store", "Grocery store", "Shopping mall", "Market",
                   "Nut store", "Fish store", "Coffee roastery", "Coffee store", "Caterer"}
        mapped = {cat for _, _, cats in TAXONOMY for cat in cats}
        self.assertEqual(contract - mapped - GENERIC_CATEGORIES - removed, set())


class ClassifyTests(unittest.TestCase):
    def test_primary_category(self):
        self.assertEqual(classify("Pizza restaurant", ["Pizza restaurant"], "Milano"), ("pizza", "category"))
        self.assertEqual(classify("Koshari restaurant", [], "x"), ("egyptian", "category"))
        self.assertEqual(classify("Sushi takeaway", [], "x"), ("sushi_japanese", "category"))

    def test_specific_primary_beats_name(self):
        # a sushi bar named "Grill" stays sushi: the primary category is specific
        self.assertEqual(classify("Sushi restaurant", [], "Fuego - Grill and Sushi bar"),
                         ("sushi_japanese", "category"))

    def test_generic_category_uses_name(self):
        self.assertEqual(classify("Restaurant", ["Restaurant"], "بيتزا زهره البنفسج"), ("pizza", "name"))
        self.assertEqual(classify("Fast food restaurant", [], "استاكد برجر"), ("burgers", "name"))
        self.assertEqual(classify("Restaurant", [], "كبدة و مخ المحروسة"), ("egyptian", "name"))

    def test_chain_names(self):
        self.assertEqual(classify("Fast food restaurant", ["Fast food restaurant", "Sandwich shop"],
                                  "McDonald's - ماكدونالدز"), ("burgers", "name"))
        self.assertEqual(classify("Fast food restaurant", [], "KFC | Silver Star Mall"), ("chicken", "name"))

    def test_name_beats_secondary_category(self):
        self.assertEqual(classify("Fast food restaurant", ["Fast food restaurant", "American restaurant"],
                                  "Burger King - El Rehab"), ("burgers", "name"))

    def test_secondary_category_when_name_is_silent(self):
        self.assertEqual(classify("Fast food restaurant", ["Fast food restaurant", "Hamburger restaurant"],
                                  "Hashville"), ("burgers", "secondary_category"))

    def test_dish_beats_region_in_name(self):
        self.assertEqual(cuisines_in_name("شاورمة المعلم ابو مازن السورية"), ("shawarma",))
        self.assertEqual(cuisines_in_name("مطعم شامي"), ("levantine",))

    def test_restaurant_and_cafe_is_not_a_cafe(self):
        self.assertEqual(cuisines_in_name("Sovrano Restaurant & Cafe"), ())
        self.assertEqual(classify("Restaurant", [], "Sovrano Restaurant & Cafe"), (None, "generic_category"))
        self.assertEqual(cuisines_in_name("Nazim Coffee"), ("cafe",))

    def test_fast_food_fallback(self):
        self.assertEqual(classify("Fast food restaurant", [], "Harrold"), ("fast_food", "fast_food"))

    def test_generic_without_evidence_stays_empty(self):
        self.assertEqual(classify("Restaurant", ["Restaurant"], "Beit ward"), (None, "generic_category"))
        self.assertEqual(classify("Family restaurant", [], "Fananis"), (None, "generic_category"))

    def test_two_dishes_in_name_stay_empty(self):
        self.assertEqual(classify("Restaurant", [], "Pizza & Burger House"), (None, "name_names_two_cuisines"))

    def test_fast_food_is_a_style_next_to_the_cuisine(self):
        cats = ["Fast food restaurant", "Sandwich shop"]
        self.assertEqual(classify("Fast food restaurant", cats, "McDonald's - ماكدونالدز")[0], "burgers")
        self.assertTrue(is_fast_food(cats, "McDonald's - ماكدونالدز"))
        # a chain branch that Google does not mark as fast food
        self.assertTrue(is_fast_food(["Hamburger restaurant"], "Buffalo Burger - Concord Plaza Mall"))
        self.assertTrue(is_fast_food(["Pizza Takeout"], "Papa John's pizza"))
        # a sit-down restaurant is not fast food
        self.assertFalse(is_fast_food(["Italian restaurant"], "Pepenero New Cairo"))

    def test_missing_category(self):
        self.assertEqual(classify(None, [], "Premium Burger"), ("burgers", "name"))
        self.assertEqual(classify(None, [], "Mystery Place"), (None, "no_category"))


if __name__ == "__main__":
    unittest.main()
