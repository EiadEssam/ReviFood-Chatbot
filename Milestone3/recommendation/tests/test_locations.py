"""Tests for location resolution, on synthetic places.

Run from the repository root:

    py -m unittest discover -s Milestone3/recommendation/tests -t . -v
"""

from __future__ import annotations

import unittest

from Milestone3.recommendation.database.locations import Place, resolve, text_areas

FIFTH = "Fifth Settlement"
COMBINED = "Rehab/First Settlement"

# Two clusters about 4 km apart: "Rehab" in the north-east, "First" in the west.
REHAB = (30.070, 31.500)
FIRST = (30.060, 31.460)


def near(point, d_lat=0.0, d_lng=0.0):
    return point[0] + d_lat, point[1] + d_lng


def place(pid, area=COMBINED, at=REHAB, text=()):
    return Place(place_id=pid, source_area=area, lat=at[0], lng=at[1], text_areas=tuple(text))


def by_id(places):
    return {p.place_id: (p.location_id, p.evidence) for p in places}


class TextAreaTests(unittest.TestCase):
    def test_english_and_arabic_names(self):
        self.assertEqual(text_areas("Pizza", "Eastern Market, Rehab City"), ("al_rehab",))
        self.assertEqual(text_areas("مطعم", "منطقة خدمات البنفسج"), ("first_settlement",))
        self.assertEqual(text_areas("Sushi (5th Settlement)"), ("fifth_settlement",))
        self.assertEqual(text_areas("كشري", "التجمع الخامس"), ("fifth_settlement",))

    def test_road_named_after_an_area_is_not_inside_it(self):
        self.assertEqual(text_areas("Cafe", "Trivium Mall, North Street After Rehab Bridge"), ())
        self.assertEqual(text_areas("مطعم", "تقاطع كوبري الرحاب"), ())

    def test_two_areas_are_both_reported(self):
        self.assertEqual(text_areas("BYard Mall Banafseg, N 90th Street"),
                         ("fifth_settlement", "first_settlement"))

    def test_no_area(self):
        self.assertEqual(text_areas("Burger", "3F43+PRJ, New Cairo 1"), ())
        self.assertEqual(text_areas(None, None), ())


class ResolveTests(unittest.TestCase):
    def setUp(self):
        self.places = [
            # anchors: own text, in agreement with each other
            *[place(f"R{i}", at=near(REHAB, 0.001 * i), text=["al_rehab"]) for i in range(4)],
            *[place(f"F{i}", at=near(FIRST, 0.001 * i), text=["first_settlement"]) for i in range(4)],
            # no text, next to the Rehab anchors
            place("near_rehab", at=near(REHAB, 0.002, 0.002)),
            # no text, far from everything
            place("isolated", at=(30.200, 31.700)),
            # text says Rehab but it sits among First Settlement places (e.g. "Rehab Square")
            place("rehab_name_in_first", at=near(FIRST, 0.0005), text=["al_rehab"]),
            # text names two areas
            place("two_areas", at=near(FIRST, -0.002), text=["first_settlement", "fifth_settlement"]),
            # Fifth Settlement search with no text
            place("fifth_search", area=FIFTH, at=(30.000, 31.430)),
            # five places at one fallback point: one has text, the others do not
            place("fallback_text", area=FIFTH, at=(30.0085, 31.4285), text=["first_settlement"]),
            *[place(f"fallback_{i}", area=FIFTH, at=(30.0085, 31.4285)) for i in range(4)],
        ]
        self.result = by_id(resolve(self.places))

    def test_own_text_wins(self):
        self.assertEqual(self.result["R0"], ("al_rehab", "text"))
        self.assertEqual(self.result["F0"], ("first_settlement", "text"))

    def test_text_that_contradicts_its_neighbours_stays_unresolved(self):
        self.assertEqual(self.result["rehab_name_in_first"], (None, "text_contradicts_neighbours"))

    def test_text_naming_two_areas_stays_unresolved(self):
        self.assertEqual(self.result["two_areas"], (None, "text_names_two_areas"))

    def test_nearby_restaurants_decide_when_they_agree(self):
        self.assertEqual(self.result["near_rehab"], ("al_rehab", "nearby_restaurants"))

    def test_isolated_place_stays_unresolved(self):
        self.assertEqual(self.result["isolated"], (None, "too_few_nearby_restaurants"))

    def test_fifth_settlement_search_area(self):
        self.assertEqual(self.result["fifth_search"], ("fifth_settlement", "search_area"))

    def test_fallback_point_text_still_counts(self):
        self.assertEqual(self.result["fallback_text"], ("first_settlement", "text"))
        self.assertEqual(self.result["fallback_0"], ("fifth_settlement", "search_area"))
        self.assertFalse(next(p for p in self.places if p.place_id == "fallback_0").coords_reliable)

    def test_combined_label_alone_never_places_a_restaurant(self):
        lonely = resolve([place("only", at=REHAB)])
        self.assertEqual(by_id(lonely)["only"], (None, "too_few_nearby_restaurants"))

    def test_neighbours_that_disagree_leave_it_unresolved(self):
        # two clusters 1.6 km apart; each cluster agrees internally, the place between them sees both
        west, east = (30.060, 31.460), (30.060, 31.4766)
        mixed = [
            *[place(f"f{i}", at=near(west, 0.0005 * i), text=["first_settlement"]) for i in range(4)],
            *[place(f"r{i}", at=near(east, 0.0005 * i), text=["al_rehab"]) for i in range(4)],
            place("between", at=(30.0605, 31.4683)),
        ]
        result = by_id(resolve(mixed))
        self.assertEqual(result["f0"], ("first_settlement", "text"))
        self.assertEqual(result["r0"], ("al_rehab", "text"))
        self.assertEqual(result["between"], (None, "nearby_restaurants_disagree"))

    def test_mixed_cluster_discards_its_text_labels(self):
        # anchors packed together that name different areas contradict each other
        packed = [
            *[place(f"r{i}", at=near(REHAB, 0.001 * i), text=["al_rehab"]) for i in range(2)],
            *[place(f"f{i}", at=near(REHAB, -0.001 * (i + 1)), text=["first_settlement"]) for i in range(2)],
        ]
        self.assertTrue(all(ev == "text_contradicts_neighbours" for _, ev in by_id(resolve(packed)).values()))

if __name__ == "__main__":
    unittest.main()
