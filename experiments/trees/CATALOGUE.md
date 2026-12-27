# Layer-8 features with an explanation that survived targeted edits

118 of 2,048. Made by `tools/tree_catalogue_report.py`; how it was tested: [RESULTS_T2.md](RESULTS_T2.md).

- **Relational:** the tree loses ≥ 0.2 R² without facts about how pieces relate. These are the ones a random network almost never has.
- **Piece on the square:** part of the tree, but not tested by edits.
- **Tested conditions:** in brackets, activation left after breaking the condition / after the control edit.
- "Can move here" counts are 1 or more when "> 0.5"; cheapest attacker is pawn 1, knight and bishop 3, rook 5, queen 9, king 10, none 11.

| Feature | Relational | R² | Piece on the square | Tested conditions |
|---|---|---|---|---|
| 209 | yes | 0.94 |  | number of their attackers > 0.5 (0% / 94%) |
| 488 | yes | 0.90 | our king stands here > 0.5 | their cheapest attacker <= 10.0 (1% / 103%) |
| 725 | yes | 0.85 | our bishop stands here > 0.5 | moves of the piece here <= 0.5 (36% / 100%) |
| 291 | yes | 0.81 |  | we win by capturing here > 1.5 (1% / 98%) |
| 310 | yes | 0.81 |  | our queen can move here > 0.5 (1% / 95%) |
| 695 | yes | 0.79 | their bishop stands here > 0.5 | moves of the piece here <= 0.5 (46% / 100%) |
| 334 | yes | 0.79 | their rook stands here > 0.5 | moves of the piece here <= 0.5 (41% / 102%) |
| 1646 | yes | 0.79 |  | our knight can move here > 0.5 (1% / 103%) |
| 286 | yes | 0.78 | their pawn stands here > 0.5 | their bishops attacking or defending > 0.5 (42% / 103%) |
| 439 | yes | 0.76 |  | their pawns attacking or defending > 1.5 (0% / 96%) |
| 1484 | yes | 0.76 |  | they win by capturing here > 1.5 (0% / 98%) |
| 1438 | yes | 0.75 |  | they win by capturing here > 5.5 (2% / 100%) |
| 998 | yes | 0.74 |  | they win by capturing here > 1.5 (0% / 97%) |
| 1191 | yes | 0.74 |  | our knights attacking or defending > 0.5 (0% / 90%); attackers: ours minus theirs <= 0.5 (46% / 102%) |
| 231 | yes | 0.72 |  | their knight can move here > 0.5 (1% / 100%) |
| 1987 | yes | 0.71 |  | their pawn can push here > 0.5 (4% / 101%) |
| 1251 | yes | 0.71 | empty > 0.5 | their pawns attacking or defending > 0.5 (6% / 96%); our pawns attacking or defending > 0.5 (4% / 95%) |
| 873 | yes | 0.70 |  | our rook can move here > 0.5 (5% / 110%) |
| 256 | yes | 0.69 | their pawn stands here > 0.5 | their bishops attacking or defending > 0.5 (0% / 101%) |
| 1388 | yes | 0.69 |  | we win by capturing here > 8.5 (2% / 95%) |
| 1214 | yes | 0.68 |  | our rook can move here > 0.5 (1% / 107%) |
| 1896 | yes | 0.67 |  | their cheapest attacker <= 10.5 (3% / 90%) |
| 630 | yes | 0.67 |  | their rook can move here > 0.5 (1% / 88%); attackers: ours minus theirs > -1.5 (38% / 102%) |
| 1030 | yes | 0.66 | their knight stands here > 0.5 | our bishops attacking or defending > 0.5 (0% / 100%) |
| 847 | yes | 0.66 |  | we win by capturing here > 0.5 (26% / 99%) |
| 424 | yes | 0.66 |  | their bishop can move here > 0.5 (1% / 104%) |
| 608 | yes | 0.65 | our pawn stands here > 0.5 | their pawn can capture here > 0.5 (1% / 103%) |
| 359 | yes | 0.64 |  | our bishop can move here > 0.5 (2% / 103%) |
| 1224 | yes | 0.64 |  | their cheapest attacker <= 10.0 (0% / 77%) |
| 437 | yes | 0.64 |  | our pawn can push here > 0.5 (0% / 94%); our pawns attacking or defending > 0.5 (37% / 93%) |
| 333 | yes | 0.63 |  | attackers: ours minus theirs > 1.5 (43% / 100%) |
| 1609 | yes | 0.63 |  | our pawn can push here > 0.5 (4% / 106%) |
| 1221 | yes | 0.63 |  | our rooks attacking or defending > 0.5 (1% / 96%) |
| 409 | yes | 0.62 | their knight stands here > 0.5 | their piece here is pinned > 0.5 (0% / 98%) |
| 1525 | yes | 0.61 |  | our rook can move here > 0.5 (4% / 109%) |
| 1497 | yes | 0.60 |  | they win by capturing here > 1.5 (19% / 96%) |
| 598 | yes | 0.59 |  | their bishop can move here > 0.5 (40% / 101%) |
| 2015 | yes | 0.59 |  | our bishop can move here > 0.5 (0% / 113%) |
| 589 | yes | 0.58 |  | their pawns attacking or defending > 0.5 (0% / 94%); number of their attackers <= 1.5 (33% / 96%) |
| 699 | yes | 0.58 |  | their pawn can push here > 0.5 (3% / 103%) |
| 1734 | yes | 0.58 |  | our pawn can push here > 0.5 (3% / 98%) |
| 187 | yes | 0.57 |  | their rook can move here > 0.5 (0% / 107%) |
| 395 | yes | 0.57 | their pawn stands here > 0.5 | our bishop can move here > 0.5 (9% / 103%) |
| 1686 | yes | 0.56 |  | we win by capturing here > 2.5 (20% / 97%) |
| 1203 | yes | 0.56 |  | they win by capturing here > 4.5 (0% / 101%) |
| 918 | yes | 0.56 |  | our pawn can capture here > 0.5 (12% / 100%) |
| 1919 | yes | 0.55 |  | our rook can move here > 0.5 (25% / 106%) |
| 1708 | yes | 0.54 |  | their pawn can push here > 0.5 (2% / 91%) |
| 1340 | yes | 0.54 | our pawn stands here > 0.5 | their pawn can capture here > 0.5 (0% / 86%) |
| 227 | yes | 0.54 |  | material: ours minus theirs <= -7.5 (28% / 100%) |
| 495 | yes | 0.54 |  | we win by capturing here > 1.5 (8% / 103%) |
| 1938 | yes | 0.53 |  | they win by capturing here > 0.5 (12% / 100%) |
| 826 | yes | 0.53 |  | material: ours minus theirs <= -8.5 (0% / 110%) |
| 1375 | yes | 0.52 | empty > 0.5 | our pawns attacking or defending > 0.5 (0% / 101%) |
| 518 | yes | 0.52 | their pawn stands here <= 0.5 | their piece here is pinned > 0.5 (1% / 98%) |
| 1442 | yes | 0.51 |  | their queens attacking or defending > 0.5 (1% / 95%); our queen can move here > 0.5 (9% / 97%); attackers: ours minus theirs > 0.5 (30% / 99%) |
| 1998 | yes | 0.51 |  | our pawn can capture here > 0.5 (0% / 92%) |
| 1236 | yes | 0.51 |  | we are in check > 0.5 (0% / 92%) |
| 1630 | yes | 0.51 |  | material: ours minus theirs <= -8.5 (9% / 86%) |
| 1624 | yes | 0.51 | our piece here > 0.5 | our pawns attacking or defending > 0.5 (0% / 99%) |
| 2039 | yes | 0.51 |  | our cheapest attacker <= 2.0 (2% / 96%) |
| 24 | yes | 0.51 | our pawn stands here > 0.5 | our pawns attacking or defending > 1.5 (28% / 94%) |
| 2033 | yes | 0.50 |  | we win by capturing here > 1.5 (8% / 96%) |
| 836 |  | 0.93 | their queen stands here > 0.5 | number of our attackers <= 0.5 (26% / 100%) |
| 1507 |  | 0.92 | their pawn stands here > 0.5 | their rooks attacking or defending > 0.5 (1% / 94%) |
| 1625 |  | 0.91 | our pawn stands here > 0.5 | our rooks attacking or defending > 0.5 (45% / 102%) |
| 161 |  | 0.88 | our queen stands here > 0.5 | number of their attackers <= 0.5 (24% / 99%) |
| 83 |  | 0.86 | our rook stands here > 0.5 | moves of the piece here <= 4.5 (34% / 97%) |
| 1150 |  | 0.85 |  | we can castle > 0.5 (25% / 103%) |
| 440 |  | 0.84 | their pawn stands here > 0.5 | attackers: ours minus theirs <= -0.5 (42% / 99%) |
| 223 |  | 0.81 | their rook stands here > 0.5 | number of their attackers <= 0.5 (1% / 98%) |
| 1869 |  | 0.81 | their rook stands here > 0.5 | number of their attackers <= 0.5 (0% / 102%) |
| 988 |  | 0.80 |  | material: ours minus theirs <= -8.5 (29% / 117%) |
| 442 |  | 0.80 | their bishop stands here > 0.5 | their cheapest attacker <= 9.5 (24% / 89%) |
| 1868 |  | 0.80 | their knight stands here > 0.5 | their pawns attacking or defending > 0.5 (35% / 94%) |
| 2009 |  | 0.79 | their queen stands here > 0.5 | we win by capturing here <= 2.5 (41% / 102%) |
| 1158 |  | 0.77 |  | our pawn can push here > 0.5 (11% / 94%) |
| 1336 |  | 0.77 |  | our rooks attacking or defending > 0.5 (22% / 102%) |
| 1476 |  | 0.77 |  | attackers: ours minus theirs > 1.5 (43% / 93%) |
| 1038 |  | 0.75 | their bishop stands here > 0.5 | moves of the piece here <= 1.5 (44% / 100%) |
| 702 |  | 0.73 | their rook stands here > 0.5 | moves of the piece here <= 1.5 (24% / 100%) |
| 1915 |  | 0.73 | their pawn stands here > 0.5 | number of our attackers <= 0.5 (15% / 103%) |
| 1126 |  | 0.72 | their pawn stands here > 0.5 | their rooks attacking or defending > 0.5 (12% / 93%) |
| 1253 |  | 0.72 | our pawn stands here > 0.5 | our rooks attacking or defending > 0.5 (35% / 87%) |
| 1626 |  | 0.71 | our pawn stands here > 0.5 | our bishops attacking or defending > 0.5 (24% / 77%) |
| 1739 |  | 0.71 | our king stands here > 0.5 | our rooks attacking or defending > 0.5 (53% / 111%) |
| 1466 |  | 0.70 | their knight stands here > 0.5 | our bishop can move here > 0.5 (30% / 95%); their bishops attacking or defending > 0.5 (10% / 93%) |
| 191 |  | 0.69 |  | their pawn can push here > 0.5 (9% / 103%) |
| 1533 |  | 0.69 |  | our pawns attacking or defending > 1.5 (26% / 107%) |
| 970 |  | 0.69 |  | material: ours minus theirs > 8.5 (49% / 107%) |
| 1121 |  | 0.67 |  | our rooks attacking or defending > 0.5 (19% / 121%) |
| 681 |  | 0.67 | their queen stands here > 0.5 | total material > 50.5 (28% / 83%) |
| 1928 |  | 0.67 | their rook stands here > 0.5 | moves of the piece here <= 2.5 (20% / 104%) |
| 1491 |  | 0.66 |  | our rook can move here > 0.5 (1% / 112%) |
| 30 |  | 0.66 | their pawn stands here > 0.5 | their cheapest attacker <= 4.0 (25% / 93%) |
| 915 |  | 0.66 |  | material: ours minus theirs <= -8.5 (31% / 95%) |
| 1750 |  | 0.65 | their bishop stands here > 0.5 | their rooks attacking or defending > 0.5 (42% / 111%) |
| 1970 |  | 0.65 |  | their rook can move here > 0.5 (15% / 98%) |
| 678 |  | 0.65 | our pawn stands here > 0.5 | our cheapest attacker <= 4.0 (43% / 103%) |
| 1574 |  | 0.63 |  | our cheapest attacker > 10.0 (10% / 99%) |
| 1420 |  | 0.62 |  | material: ours minus theirs > 6.5 (34% / 90%) |
| 793 |  | 0.62 |  | our pawn can push here > 0.5 (26% / 92%) |
| 728 |  | 0.60 | their pawn stands here > 0.5 | our cheapest attacker > 7.0 (18% / 105%) |
| 393 |  | 0.60 | their pawn stands here > 0.5 | their pawns attacking or defending > 0.5 (32% / 101%) |
| 478 |  | 0.60 |  | our pawn can push here > 0.5 (14% / 103%) |
| 18 |  | 0.60 | our knight stands here > 0.5 | our cheapest attacker <= 7.0 (55% / 106%) |
| 909 |  | 0.59 |  | their pawns attacking or defending > 0.5 (12% / 97%); our bishop can move here > 0.5 (14% / 84%) |
| 1383 |  | 0.59 | their king stands here > 0.5 | their rooks attacking or defending <= 0.5 (38% / 105%) |
| 1755 |  | 0.59 | their pawn stands here > 0.5 | their bishops attacking or defending > 0.5 (37% / 93%); total material > 67.5 (14% / 69%) |
| 1469 |  | 0.58 | our rook stands here > 0.5 | number of our attackers <= 0.5 (42% / 103%) |
| 1243 |  | 0.57 | our knight stands here > 0.5 | their bishops attacking or defending > 0.5 (17% / 91%) |
| 307 |  | 0.57 |  | their pawn can push here > 0.5 (49% / 99%); our bishops attacking or defending > 0.5 (12% / 72%); their pawns attacking or defending > 0.5 (24% / 99%) |
| 365 |  | 0.56 | their bishop stands here <= 0.5; their rook stands here > 0.5 | attackers: ours minus theirs <= -0.5 (12% / 97%) |
| 358 |  | 0.56 | our bishop stands here > 0.5 | attackers: ours minus theirs <= 0.5 (47% / 98%) |
| 272 |  | 0.55 |  | their pawn can push here > 0.5 (1% / 94%) |
| 557 |  | 0.52 | their bishop stands here > 0.5 | their rooks attacking or defending <= 0.5 (46% / 104%); total material > 69.5 (4% / 58%) |
| 1247 |  | 0.52 | their pawn stands here > 0.5 | their cheapest attacker <= 2.0 (28% / 88%) |
| 1573 |  | 0.52 |  | our bishops attacking or defending > 0.5 (9% / 91%) |
