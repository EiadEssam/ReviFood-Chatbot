# Ranking comparison (top 5)

56 queries: each location alone and with every cuisine it has.

Overlap = share of restaurants two methods both put in the top list; same #1 = both methods pick the same first restaurant.

| Methods | Mean overlap | Same #1 | Identical lists |
|---|---:|---:|---:|
| raw vs bayesian | 84% | 33/56 | 19/56 |
| raw vs hybrid | 81% | 36/56 | 17/56 |
| raw vs hybrid_w50 | 80% | 34/56 | 17/56 |
| bayesian vs hybrid | 88% | 45/56 | 19/56 |
| bayesian vs hybrid_w50 | 87% | 42/56 | 19/56 |
| hybrid vs hybrid_w50 | 98% | 52/56 | 35/56 |

In the hybrid top lists, 148 of 230 entries (64%) had enough trusted reviews (>= 3) for sentiment to count; the rest were ranked by the Bayesian rating alone.

## Examples

### fifth_settlement / pizza

| # | raw | bayesian | hybrid |
|---:|---|---|---|
| 1 | Happy Joe's pizza (4.6, 10) 4.60 | 900 degrees / Polaris (4.3, 495) 4.25 | Pizza Hut / Ola Diplomats New Cairo (4.4, 150, 3+/0-) 4.38 |
| 2 | Pizza Hut / Ola Diplomats New Cairo (4.4, 150) 4.40 | Pizza Hut / Ola Diplomats New Cairo (4.4, 150) 4.24 | Pizza Hut / Total New Cairo (4.2, 644, 5+/1-) 4.21 |
| 3 | 900 degrees / Polaris (4.3, 495) 4.30 | Pizza Hut / Total New Cairo (4.2, 644) 4.17 | 900 degrees / Polaris (4.3, 495, 8+/3-) 4.16 |
| 4 | BESTKANO (4.3, 6) 4.30 | Pizza '88 - Mobil Gas Station Concord (4.2, 140) 4.12 | Pizza Hut / Americana Plaza Zayed (4.1, 767) 4.09 |
| 5 | Pizza Hut / Total New Cairo (4.2, 644) 4.20 | Pizza Hut / Americana Plaza Zayed (4.1, 767) 4.09 | Happy Joe's pizza (4.6, 10) 4.05 |

### first_settlement / burgers

| # | raw | bayesian | hybrid |
|---:|---|---|---|
| 1 | momo's burger (4.9, 207) 4.90 | Challenge burger (fuel up) (4.8, 905) 4.72 | momo's burger (4.9, 207, 16+/0-) 4.71 |
| 2 | Big LOU Burger (4.9, 102) 4.90 | Burger King - Ola Gas Station (4.8, 784) 4.71 | Challenge burger (fuel up) (4.8, 905, 8+/1-) 4.68 |
| 3 | MORE C BURGER (4.9, 22) 4.90 | momo's burger (4.9, 207) 4.61 | Big LOU Burger (4.9, 102, 7+/0-) 4.58 |
| 4 | Challenge burger (fuel up) (4.8, 905) 4.80 | Big LOU Burger (4.9, 102) 4.45 | Burger King - Ola Gas Station (4.8, 784, 2+/1-) 4.52 |
| 5 | Burger King - Ola Gas Station (4.8, 784) 4.80 | BRGR O1 Mall (4.4, 286) 4.30 | Willy's (4.2, 997, 4+/0-) 4.35 |

### al_rehab / any cuisine

| # | raw | bayesian | hybrid |
|---:|---|---|---|
| 1 | Keda Smash (5.0, 48) 5.00 | Flippin Burger (4.9, 819) 4.80 | Flippin Burger (4.9, 819, 11+/0-) 4.85 |
| 2 | Red Cluck (5.0, 30) 5.00 | Burger King - El Rehab (4.8, 965) 4.72 | Burger King - El Rehab (4.8, 965, 5+/0-) 4.78 |
| 3 | يع yuck (5.0, 26) 5.00 | Asmak Elmorshedy اسماك المرشدي ملك البحر - فرع التجمع (المطعم الطائر) (4.8, 937) 4.72 | Retro (4.8, 747, 8+/0-) 4.78 |
| 4 | Royal Taste (5.0, 12) 5.00 | Velvet Restaurant & Cafe (4.8, 749) 4.71 | Ibn Al Sham Restaurant (4.7, 19943) 4.70 |
| 5 | Flippin Burger (4.9, 819) 4.90 | Retro (4.8, 747) 4.71 | Ibn AlSham Old Branch (4.7, 15890) 4.70 |

### fifth_settlement / egyptian

| # | raw | bayesian | hybrid |
|---:|---|---|---|
| 1 | طيب كبده وسجق (5.0, 6) 5.00 | Shajarat Al-durr Restaurant - Tagamoa Branch مطعم شجرة الدر - فرع التجمع (4.8, 12420) 4.79 | Shajarat Al-durr Restaurant - Tagamoa Branch مطعم شجرة الدر - فرع التجمع (4.8, 12420, 8+/0-) 4.84 |
| 2 | Octoba Restaurant (4.9, 44) 4.90 | Khaliha Mashawy (4.8, 2001) 4.76 | Tayba Gourmet - طيبة غورميه (4.8, 1801, 18+/0-) 4.82 |
| 3 | Shajarat Al-durr Restaurant - Tagamoa Branch مطعم شجرة الدر - فرع التجمع (4.8, 12420) 4.80 | Tayba Gourmet - طيبة غورميه (4.8, 1801) 4.76 | Khaliha Mashawy (4.8, 2001, 11+/0-) 4.82 |
| 4 | Khaliha Mashawy (4.8, 2001) 4.80 | Shakour - شكور (4.7, 1361) 4.65 | Shakour - شكور (4.7, 1361, 12+/0-) 4.74 |
| 5 | Tayba Gourmet - طيبة غورميه (4.8, 1801) 4.80 | Aziz Egyptian Fusion (4.7, 504) 4.58 | Aziz Egyptian Fusion (4.7, 504, 8+/0-) 4.68 |

Entries: title (Google rating, number of ratings[, trusted positive/negative reviews when sentiment was used]) score.
