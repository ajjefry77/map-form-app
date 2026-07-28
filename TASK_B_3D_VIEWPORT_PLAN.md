# Task B — Interactive 3D viewport: proposed approach (for review before coding)

Deliverable for this round is the **mapping (B2)** and **fusion (B3)** approach only.
No code yet. Every API fact below was verified against a fresh clone of
3DDFA_V2 and the installed diffusers/numpy, not assumed — the verified numbers
are marked ✅.

---

## 0. What the repo already gives us (verified)

| Asset | Value | Source |
|---|---|---|
| Dense vertices | **38,365** ✅ | `configs/bfm_noneck_v3.pkl` → `u.shape[0]/3` |
| Triangles | **76,073** ✅ | `configs/tri.pkl`, shape `(3, 76073)` |
| Per-vertex UV | **38,365 × 2**, fixed topology ✅ | `configs/BFM_UV.mat` → `UV[indices.npy]` |
| Landmark → vertex map | `keypoints`, 204 = 68×3 flattened ✅ | `vertex = keypoints[3*i]//3`; lm27→v8161, lm30→v8192, lm8→v36091 ✅ |
| Dense reconstruction | `tddfa.recon_vers(..., dense_flag=True)` ✅ | `TDDFA.py:130` |
| Parameter split | `62 = 12 pose + 40 identity + 10 expression` ✅ | `utils/tddfa_util.py:_parse_param` |
| Canonical scale | ~**1495 units/mm** ✅ | face height 179,409 units ÷ ~120 mm |

**B1 (dense mesh extraction) is genuinely just wiring** — one flag on a call the
file already makes, plus two asset loads. It is B2 and B3 that are new work.

---

## 1. B2 — Mapping the 11 parameters onto dense-mesh displacements

### The key realisation: `KINEMATIC_MAP` is *already* a 3D authoring format

It was written as "author each slider once as (x, y, z) weights; each camera
reads the two axes it can see" (`VIEW_READS`). So the 3D representation is the
**original** one and the two 2D warps are its projections. B2 is therefore not
inventing a mapping — it is *stopping the projection* and using all three axes.

That reframes the work from "invent a correspondence" to "port three well-defined
pieces":

| 2D today | 3D equivalent |
|---|---|
| anchor = landmark index in pixels | anchor = dense vertex via `keypoints[3i]//3` |
| falloff = `exp(-d²/2σ²)`, d in px | same formula, d = Euclidean distance in canonical mesh units; σ = same ratio × 3D glabella–menton |
| direction = 2 of 3 `KINEMATIC_MAP` weights | all 3 weights, applied as an anatomical vector |
| scale_anchor = 2D glabella–menton | 3D glabella–menton (v8161 → v36091) |

**Displacements are applied in canonical (pre-`R`) space, not camera space.**
`_parse_param` separates `R|offset` from `alpha_shp`, so we deform the canonical
mean+basis shape and only then apply pose. This makes "+z = anterior" mean the
same thing regardless of how the patient's head was turned, and it is what lets a
single mesh serve both photographs.

### Per-parameter treatment

**(a) Single-anchor parameters** — `tip_rotation`, `tip_projection`,
`radix_depth`, `dorsum_height`, `columella_lift`, `supratip_break`.
Direct port: 3D Gaussian around the anchor vertex, displaced along the
`KINEMATIC_MAP` (x,y,z) vector. `radix_depth` finally becomes visible — in 3D it
is not "frontal-invisible", it just was not observable from a frontal *camera*.

**(b) Bilateral parameters** — `dorsum_width`, `alar_width`, `tip_width`.
These get *simpler* in 3D. Instead of two opposing 2D Gaussians
(`_accumulate_pinch`), a true narrowing is:

```
displacement(v) = -k · w(v) · sign(v.x - x_midsagittal) · x̂
```

One field, exact mirror symmetry by construction, no left/right resolution logic.

**(c) `asymmetry_correction`** — a lateral shift of the midline, expressible in 3D
but **not measurable** from our inputs: one lateral photo shows one side, so the
fused mesh is effectively symmetrised. Proposal: keep it applying to the mesh, and
label it in the 3D panel as driven by the frontal view only. It should not be
presented as a validated 3D correction.

**(d) `hump_reduction`** — the interesting one, and 3D is *better than* 2D here.

The mid-sagittal dorsal curve comes from geometry instead of image tracing:
take vertices with `|v.x − x_midsag| < ~4 mm` between sellion and tip
(**393 vertices** on the mean shape ✅ — ample). No silhouette tracing, so the
hair/backdrop/contrast failure modes that cost two iterations in Phase 2
disappear entirely.

Then **reuse `_dorsal_cut_profile()` unchanged.** It already takes
`(curve, normals, i0, i1, scale, reduction)` and is view-agnostic. That means the
validated guarantees carry over for free:

- `cut = max(deviation − target, 0)` → still cannot create a concavity
- chord-normal constant direction → still no curvature-induced inversion
- end taper → still exactly zero at radix and supratip

Propagation across the nose surface adds one term — a lateral falloff so the cut
is deepest at the midline and eases to zero at the sidewall. That is the correct
anatomy (a rasp removes most bone at the midline) and it is one extra multiply.

### ⚠️ The biggest risk in Task B, and its mitigation

**3DDFA's fitted mesh will under-represent the hump**, for the same reason its
sparse landmarks did (measured: **119% error** — landmarks reported the bridge as
2.6 px *concave* where the silhouette bulged 13.3 px convex).

I tested whether this is a *basis capacity* problem or a *fitting* problem, by
least-squares projecting a synthetic 4 mm dorsal hump onto the 40-dim identity
basis at those 393 mid-sagittal vertices:

```
target RMS      1.11 mm
residual RMS    0.14 mm   ->  13% unrepresentable   ✅
```

So the basis has **~87% of the capacity needed**. The loss is in the network's
regularisation toward the mean face, not in the model's expressive power.

**Mitigation (and I think this is the plan's most important element):** do not
trust the fitted mesh's dorsal profile. Instead, **correct the mesh's
mid-sagittal curve to agree with the 2D silhouette we already trace and have
already validated** (`_trace_dorsal_silhouette`, 96–100% confidence on the test
fixtures, 9.2 px measured against a 13.3 px ground truth). Concretely: project
the mesh's mid-sagittal curve into the profile camera, measure its disagreement
with the traced silhouette, and displace those vertices along the camera's depth
axis to close the gap before any slider is applied.

This connects the new 3D work to the part of the pipeline that is already
measured and trusted, rather than starting a second, independent accuracy problem.

---

## 2. B3 — Reconciling frontal (2D) and profile (3D)

### Why this is not a registration problem

The instinct is "align two point clouds", which is fiddly and error-prone. It is
avoidable: `_parse_param` gives `alpha_shp`, a **40-dim identity vector in a
canonical, pose-free basis** ✅. Two photographs of the same person should yield
the same `alpha_shp` up to fitting error. Fusing in coefficient space needs no
correspondence search, no ICP, and no scale estimation.

### Proposed three-stage fusion

**Stage 1 — run 3DDFA on the frontal image too.**
Currently frontal uses MediaPipe only. 3DDFA's primary case *is* frontal, and
`load_3ddfa_pipeline()` / `extract_profile_landmarks()` already exist — this is
one extra call, giving `alpha_shp_frontal` alongside `alpha_shp_profile`.
MediaPipe is kept for the 2D frontal warp, which is validated and must not change.

**Stage 2 — fuse coefficients, weighted by fit residual.**
```
alpha_fused = (w_f · alpha_f + w_p · alpha_p) / (w_f + w_p)
w_view      = 1 / (keypoint reprojection RMS of that view + eps)
```
Default 0.5/0.5 when residuals are comparable. Pose (`R`, `offset`) is **not**
fused — it is retained per-view for texture projection and discarded for display,
since the viewport shows canonical pose. That removes pose from the fusion problem
entirely.

**Stage 3 — per-axis correction, because a scalar weight cannot express what each
view actually knows.**
A frontal camera constrains lateral width well and depth poorly; a lateral camera
is the reverse. `alpha_shp` is a global basis, so this cannot be expressed as a
per-axis weight in Stage 2. Two targeted vertex-space corrections instead:

- **x (width)** from the frontal MediaPipe landmarks — match inter-canthal, alar
  and tip widths (indices 133/362, 129/358, 44/274 already used in Phase 2).
- **z (depth)** from the profile silhouette trace — the B2 mitigation above.

Each view corrects the axis it genuinely observes, and neither is asked for
information it does not have.

### Texture

Per-vertex colour sampled from **both** photographs using each view's own
`R|offset`, blended by `max(0, n̂·v̂_camera)^k` normalised across views — standard
view-dependent multi-view texturing. Front-facing vertices take frontal colour,
side-facing take profile colour.

**One non-obvious decision:** sample from the **ORIGINAL** photographs, not the
Phase 2/3 warped output. The warped image already has the geometry change baked
into its pixels; texturing a *displaced* mesh with an *already-displaced* image
double-counts the change. Original texture + displaced geometry is the only
internally consistent combination.

Bake to a 256² UV map via `uv_tex()`-style rasterisation. **This needs `Sim3DR`
compiled** (`Sim3DR/build_sim3dr.sh`) — the file currently builds only FaceBoxes'
NMS, so Task B must add that build step. Fallback if the build fails: glTF
`COLOR_0` vertex colours, which at 38k vertices on a face is acceptable and needs
no C extension.

---

## 3. B4–B6 — export and UI (straightforward once B2/B3 land)

- **Export**: `trimesh` → `.glb` (embeds geometry + texture in one file, which is
  why `gr.Model3D` prefers it over `.obj` + `.mtl` + image).
- **Placement**: `gr.Model3D` in a full-width row below the existing frontal and
  profile columns, as specified.
- **Debounce**: mesh regeneration is heavier than the 2D preview, so it goes on
  its own `.release` handler with `trigger_mode="once"` so rapid slider drags
  collapse to a single run, and `show_progress="minimal"`. The 2D previews keep
  their current handlers untouched — the 3D panel must never be able to make the
  2D UI feel slower.

**Estimated regeneration cost** (38,365 vertices, 76,073 triangles): displacement
is O(N) numpy, ~5–20 ms; glb serialisation ~50–150 ms; UV bake at 256² via Sim3DR
~100–300 ms. So ~0.2–0.5 s per update, which a debounced handler absorbs
comfortably.

**New dependencies**: `trimesh` (glb export), `scipy` (already present via
scikit-image, needed for `loadmat`), and a compiled `Sim3DR` for texture baking.

---

## 4. Open questions for you

1. **Scope of the frontal 3DDFA fit** (Stage 1). It is the principled route, but
   it adds a second model fit per upload. Acceptable, or would you rather I keep
   3DDFA on profile only and derive width purely from MediaPipe (simpler, one
   fewer failure mode, slightly less accurate identity shape)?
2. **`asymmetry_correction` in 3D** — apply it and label it frontal-derived, or
   omit it from the mesh entirely so the 3D view only ever shows what two
   photographs can actually support?
3. **Texture resolution** — 256² is 3DDFA's own default and is cheap. A face at
   512² is noticeably better on skin. Which way do you want the default?
4. **Is the viewport advisory or clinical?** If a patient will see it, I would add
   a visible watermark and disable the depth-only sliders in the 3D panel when the
   profile fit confidence is low, rather than showing a confident-looking mesh
   built on a weak fit.

I have **not** started coding B4–B6. Say which way you want (1)–(4) and I will
implement B1–B3 first, validate the fusion against the existing test fixtures,
then wire the viewport as a separate commit.
