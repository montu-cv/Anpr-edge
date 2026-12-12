# Sample video

`known_plates.mp4` (39 s, 1280×720) shows 13 held-out photos of Indian vehicles with
simulated camera motion, made by `python -m anpr.video.known_clip --step 12`. On the
T4 the engine accepted 6 plates, 5 of them right, and sent 7 to review. The wrong one
is `KL09AL9405`, read as `KL04AL4405`: its 9s look like 4s in that font.

The photos come from the public Kaggle sets listed in the main [README](../README.md#datasets-and-licences)
(Apache 2.0, CC0 and MIT, as their uploaders declare).
