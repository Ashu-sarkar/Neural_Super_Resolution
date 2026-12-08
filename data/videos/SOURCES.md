# Waterfall video dataset

These clips are used only to validate the super-resolution training pipeline.
They are all from the same waterfall/nature domain and are licensed under
Creative Commons Attribution-ShareAlike 4.0.

## Training

- **Godachinmalki waterfalls video** — Rishi Muni
  - https://commons.wikimedia.org/wiki/File:Godachinmalki_waterfalls_video.webm
- **Racehorse Falls video 01** — Joe Mabel
  - https://commons.wikimedia.org/wiki/File:Racehorse_Falls_video_01.webm

## Held-out test

- **Sipi Falls view** — Atyang344
  - https://commons.wikimedia.org/wiki/File:Sipi_Falls_view.webm

License: https://creativecommons.org/licenses/by-sa/4.0/

## Lecture test clips (NPTEL)

Two 45-second excerpts each, in `data/videos/nptel/` (not committed), from
NPTEL courses on https://nptel.ac.in. The site states CC BY-NC-SA
(attribution, non-commercial, share-alike); check each course before reuse.

- 115106119 — NOC: Waves and Oscillations (IIT Madras)
- 106105847 — NOC: Algorithmic Graph Theory and Data Structures (IIT Kharagpur)
- 111107108 — NOC: Multivariable Calculus
- 111106131 — NOC: Introduction to Rings and Fields
- 106104227 — NOC: Computational Complexity Theory (IIT Kanpur)
- 115107121 — NOC: Introduction to Atmospheric and Space Sciences
- 113108632 — NOC: Advances in Additive Manufacturing of Materials

Used only as a held-out lecture test set.

## Lecture training clips (NPTEL)

Three 30-second excerpts (at 20%, 50% and 80% of one lecture) from each of
the 45 courses below, in `data/videos/nptel_train/` (not committed). Chosen
for text on screen: slides, tablet handwriting, whiteboards and blackboards.
None of the 7 test courses above is included. Same licence note:
CC BY-NC-SA, so `rgb_d56_lecture` weights are for non-commercial use.

Course codes (pages at `https://nptel.ac.in/courses/<code>`):

102103093, 102105089, 102105100, 102106080, 102106457, 102108077, 103103140, 103103145, 103103153,
103104151, 103105222, 104101092, 104101124, 104106093, 104106094, 105105226, 105106225, 106103237,
107106080, 108102584, 108105572, 109106166, 111104160, 111106525, 111107128, 111107523, 112106293,
112107208, 113104090, 113104106, 113105106, 113106098, 113106101, 114106042, 115101132, 115103108,
115105537, 121106011, 123105005, 124105013, 126105335, 126105336, 126105548, 127105532, 127107502
