# Geometry Behind the Distance Estimates

## Index
1. [Camera model and conventions](#1-camera-model-and-conventions)
2. [Cue 1: object size (similar triangles)](#2-cue-1-object-size-similar-triangles)
3. [Cue 2: ground-plane contact](#3-cue-2-ground-plane-contact)
4. [Uncertainty and fusion](#4-uncertainty-and-fusion)
5. [Pitch from the horizon](#5-pitch-from-the-horizon)
6. [Homography and bird's-eye view](#6-homography-and-birds-eye-view)
7. [Epipolar geometry and disparity–depth](#7-epipolar-geometry-and-disparitydepth)
8. [Optical-flow tracking](#8-optical-flow-tracking)
9. [Known limitations](#9-known-limitations)

---

## 1. Camera model and conventions

- Pinhole camera, intrinsics `K = [[fx, 0, cx], [0, fy, cy], [0, 0, 1]]` in pixels.
- Camera frame: `x` right, `y` down, `z` forward (optical axis).
- A 3D point `(X, Y, Z)` projects to `u = cx + fx·X/Z`, `v = cy + fy·Y/Z`.
- Focal length in pixels from a field of view: `f = (W/2) / tan(HFOV/2)`.
- If frames are resized, `fx, cx` scale by `W'/W` and `fy, cy` by `H'/H` (`CameraIntrinsics.scaled_to`).
- Mount: camera height `h` above a flat floor and a downward pitch `θ`.

## 2. Cue 1: object size (similar triangles)

An object of real height `H` at depth `Z` spans `h_px = fy·H / Z` pixels, so

```
Z = fy · H_real / h_px          (height cue)
Z = fx · W_real / w_px          (width cue)
```

- Real sizes come from class priors in `configs/objects.yaml` (road cone 0.70 m, stop sign 0.75 m, barrier 1.0 m).
- Works for any object, including pole-mounted stop signs that do not touch the ground.
- Not used when the box touches the image border on the relevant axis, because a cut-off box under-measures the size.

## 3. Cue 2: ground-plane contact

For objects standing on the floor, the bottom edge `v_b` of the box is the ground contact point.

- The ray through row `v_b` makes an angle `α = atan((v_b − cy)/fy)` with the optical axis.
- Relative to the horizontal it points down at `β = θ + α`.
- It meets the floor `h` metres below the camera at the forward distance

```
Z = h / tan(θ + α)
```

- This cue does not depend on the object's real size, so it complements the size cue.
- Rows at or above the horizon (`β ≤ 0`) never reach the ground, so the cue is skipped there.

## 4. Uncertainty and fusion

Each cue has a 1-σ error from first-order error propagation:

| Cue | Error model |
|---|---|
| Size | `σ_Z / Z = sqrt((σ_px / s_px)² + (σ_S / S)²)`: box jitter plus the spread of real object sizes |
| Ground | `dZ/dβ = −(h² + Z²)/h`, so `σ_Z = (h² + Z²)/h · sqrt((σ_px/fy)² + σ_θ²)` |

- The cues are fused by inverse-variance weighting: `Z = Σ wᵢ Zᵢ / Σ wᵢ` with `wᵢ = 1/σᵢ²`. The fused `σ = 1/sqrt(Σ wᵢ)`.
- Up close, the ground cue is very precise. Its error grows like `Z²`, so at range the size cue takes over automatically.
- Lateral offset: `X = (u_centre − cx)·Z / fx`. The reported distance is `sqrt(X² + Z²)`.
- If no cue is valid (box cut by the frame), a size-based value is still reported. It is flagged as an upper bound and shown as `<12.3m`.

## 5. Pitch from the horizon

- Rays parallel to the ground project onto the horizon row `v_h = cy − fy·tan θ`, so `θ = atan((cy − v_h)/fy)`.
- Clicking the horizon (or vanishing point) once calibrates the pitch: `--horizon <row>` on `infer.py` and `bev_demo.py`.
- On the sample dashcam frame this gives −13.8°. Without the correction, the bird's-eye view comes out visibly wrong.

## 6. Homography and bird's-eye view

A ground point `(X, Z)` lies at `(X, h, Z)` in the level vehicle frame. Rotating it into the pitched camera frame and projecting gives:

```
s·[u v 1]ᵀ = K · R_x(θ) · [X, h, Z]ᵀ = K · R_x(θ) · A · [X Z 1]ᵀ,   A = [[1,0,0],[0,0,h],[0,1,0]]
```

- `H = K·R·A` is a 3×3 homography from the ground plane to the image, and `H⁻¹` maps pixels back to metres.
- Composing `H` with a metres→BEV-pixel scaling and calling `cv2.warpPerspective` with the inverse produces the bird's-eye view (`robonav/geometry/bev.py`).
- No manual point picking is needed. `homography_from_points` covers the alternative of using 4 measured floor points.
- A unit test checks that the BEV mapping and the ground cue of section 3 agree exactly.

## 7. Epipolar geometry and disparity–depth

- **Epipolar constraint.** For two cameras with relative pose `(R, t)`, a point seen at normalised coordinates `x₁` and `x₂` satisfies `x₂ᵀ E x₁ = 0`, where `E = [t]ₓ R` is the essential matrix. With pixel coordinates this becomes `F = K₂⁻ᵀ E K₁⁻¹`. The match of a pixel must therefore lie on a line (its epipolar line), not anywhere in the image.
- **Rectified stereo.** The cameras share `K`, `R = I` and `t = (B, 0, 0)`, where `B` is the baseline. Then `E = [t]ₓ`, and the constraint reduces to `v₁ = v₂`: epipolar lines are image rows, so matching becomes a 1-D search.
- **Disparity → depth.** The left camera sees the point at `u_L = cx + f·X/Z`. The right camera, shifted by `B`, sees it at `u_R = cx + f·(X − B)/Z`. The disparity is `d = u_L − u_R = f·B/Z`, so

```
Z = f · B / d
```

- **Error.** `∂Z/∂d = −f·B/d² = −Z²/(f·B)`, so `σ_Z = Z²/(f·B)·σ_d`. Depth error grows with the square of the range, so a wider baseline or a longer focal length helps.
- Implementation: `robonav/geometry/stereo.py` provides SGBM disparity, `depth_from_disparity`, `depth_sigma` and a median depth per detection box.

## 8. Optical-flow tracking

- Shi–Tomasi corners inside each box are tracked frame to frame with pyramidal Lucas–Kanade, which assumes brightness constancy: `I_x·u + I_y·v + I_t = 0`, solved by least squares over a window.
- A forward–backward consistency check rejects bad tracks.
- The box is moved by the median flow and scaled by the change in point spread, since cones grow as the robot approaches.
- Detections are matched to the flow-propagated boxes by IoU.
- Because flow bridges the frames between detections, the detector only needs to run every N frames, which is a direct compute saving on edge hardware.
- Approach speed is the change in fused distance over time.

## 9. Known limitations

- Size priors are class averages. A 0.45 m cone read with the 0.70 m prior reads about 1.5× too far, which is why the ground cue and fusion matter.
- The ground cue assumes a flat floor and a known pitch. Ramps or a pitching vehicle bias it; the `noise.pitch_deg` setting models this.
- Lens distortion is not removed by default. `calibrate_camera.py` estimates it, and undistorting frames before detection improves accuracy near the image edges.
- The sample images have unknown intrinsics, so their distances are illustrative. Use a calibrated camera for real measurements.
