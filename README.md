# Projective Geometry from Scratch

Two classic geometric computer vision problems solved with NumPy and linear algebra, without calling OpenCV's geometry solvers:

1. **Single-view metrology**: measure a person's height from a single uncalibrated photo, given one reference height.
2. **The normalised eight-point algorithm**: estimate the fundamental matrix between two photos and check it with epipolar lines and the Sampson error.

OpenCV is only used to read images and to detect and match SIFT features.

## 1. Height from a single image

<p align="center"><img src="docs/height_estimate.png" width="48%" alt="Height transfer construction"> <img src="docs/horizon.png" width="48%" alt="Floor vanishing points and horizon"></p>

Two people stand on the same floor; the one at the back is 187 cm tall. From hand-annotated vertical edges and floor tile lines:

- the **vertical vanishing point** is the least-squares intersection of the vertical edges (SVD of the stacked lines), which is far more stable than intersecting two noisy lines;
- the **horizon** is the line through the two vanishing points of the floor tile directions;
- the reference height is **transferred** to the target's position through a point on the horizon, and the **cross-ratio** along the target's vertical line gives the height ratio.

Estimated height of the person in front: **181.1 cm**. → [`single_view_metrology.ipynb`](single_view_metrology.ipynb)

## 2. Fundamental matrix with the eight-point algorithm

<p align="center"><img src="docs/epipolar_lines.png" width="85%" alt="Epipolar lines on both views"></p>

- 43 SIFT correspondences after a strict Lowe ratio test (0.35).
- Each correspondence gives one linear constraint on F; the system is solved by SVD after **Hartley normalisation**, then **rank 2** is enforced and F is de-normalised.
- Result agrees with `cv2.findFundamentalMat(..., FM_8POINT)` to numerical precision.
- **Sampson distance**: median 0.04 px², max 2.0 px², so every match lies within about a pixel of its epipolar line.

→ [`eight_point_algorithm.ipynb`](eight_point_algorithm.ipynb)

## Code

```
geometry/epipolar.py    normalize_points, eight_point, epipolar_lines, sampson_distance
geometry/metrology.py   vanishing_point, horizon, height_from_reference
tests/test_geometry.py  synthetic scenes with a known camera
```

The tests project random 3D points through known cameras and check that `eight_point` recovers the true F (and stays accurate with pixel noise), and that `height_from_reference` recovers a known height to within 0.5 cm.

## How to run

```bash
pip install -r requirements.txt
pip install pytest && pytest          # tests
jupyter lab                           # open either notebook
```

## Credits

This started as a team project for a university computer vision course, done with Filippo Focaccia and Giulio Pirotta. The code was later restructured into a reusable module with tests. Faces in the photo are blurred for privacy.
