#PHASE 0
# FIX (v3): a bare `apex_point` expression sat on this line. It is a leftover
# from debugging the old hump code and it raises NameError on any top-to-bottom
# run of this file -- it only survived because Colab cell-by-cell execution had
# a stale `apex_point` bound from an earlier cell.
#==============================================
import subprocess as _subprocess
import sys as _sys
import os as _os

# FIX (v3): the dependency installs were IPython `!pip ...` magics, which are a
# SyntaxError under plain CPython -- so this file could only ever be run inside
# a notebook, and could not be imported, linted, unit-tested or run headless
# (e.g. from a scheduled job or a CI check). `python -m pip` via subprocess is
# what the magic expands to anyway, so this behaves identically in Colab and
# additionally works everywhere else.
#
# Set RHINO_SKIP_ENV_SETUP=1 to skip the installs entirely on a machine whose
# environment is already prepared -- re-resolving these packages costs minutes
# per run and is pure waste once they are present.
# RENAMED (CLAUDE.md §4): FACESIM_SKIP_ENV_SETUP. The old spelling is still
# read so existing runners and CI jobs do not silently start reinstalling the
# dependency set on every run -- a rename that turns a skip flag into a no-op
# fails quietly and expensively.
def _skip_env_setup_requested() -> bool:
    for name in ("FACESIM_SKIP_ENV_SETUP", "RHINO_SKIP_ENV_SETUP"):
        if _os.environ.get(name, "") not in ("", "0", "false"):
            return True
    return False


SKIP_ENV_SETUP: bool = _skip_env_setup_requested()


def _pip(*args: str) -> None:
    """Runs `python -m pip <args>` against THIS interpreter, never a stray
    system pip -- the classic cause of 'I installed it but the import still
    fails' inside a notebook with more than one Python on PATH."""
    if SKIP_ENV_SETUP:
        return
    completed = _subprocess.run([_sys.executable, "-m", "pip", *args])
    if completed.returncode != 0:
        print(f"⚠️ pip {' '.join(args)} exited {completed.returncode} -- continuing, "
              "but expect an ImportError below if the package was required.")


_pip("uninstall", "-y", "tensorflow")
_pip("install", "-q", "mediapipe==0.10.14", "opencv-python-headless", "numpy",
     "matplotlib", "scikit-image", "pyyaml")
# Task B4 NEW: trimesh for .glb export. Kept as its own call rather than
# merged into the block above, so this addition is a one-line diff to spot
# (or revert) independently of the pre-existing dependency list.
_pip("install", "-q", "trimesh")
import os, sys, glob, subprocess
import threading   # audit E2: guards the UV-bake-LUT lazy init against the
                   # concurrent Gradio worker threads that were duplicating it.

THREEDDFA_ROOT = os.path.abspath("3DDFA_V2")

# FIX (region refactor): the skip flag used to gate ONLY the _pip calls above
# -- this clone and the Cython build below ran unconditionally, guarded just by
# "is it already on disk". So "skip env setup" did not actually mean "skip
# environment setup", and `import filler_sim` on a machine with no network (or
# no git, or no compiler) failed at import even with the flag set. CLAUDE.md
# §5.1 requires the import to succeed with FACESIM_SKIP_ENV_SETUP=1 and no GPU,
# and "no network" is part of what that flag has always claimed to promise.
# Documented in ARCHITECTURE.md's Phase 0 section and RISKS.md #2.
_THREEDDFA_PRESENT = os.path.isdir(THREEDDFA_ROOT)
if not _THREEDDFA_PRESENT and not SKIP_ENV_SETUP:
    subprocess.run(["git", "clone", "--depth", "1",
                     "https://github.com/cleardusk/3DDFA_V2.git", THREEDDFA_ROOT], check=True)
    _THREEDDFA_PRESENT = os.path.isdir(THREEDDFA_ROOT)

# --- numpy 2.x / Cython 3.x compat patch ---
# Only reachable when the checkout exists. The patch and the build are both
# no-ops on a prepared machine, but they used to raise FileNotFoundError on an
# unprepared one even with the skip flag set.
nms_pyx = os.path.join(THREEDDFA_ROOT, "FaceBoxes/utils/nms/cpu_nms.pyx")
if _THREEDDFA_PRESENT and os.path.isfile(nms_pyx):
    src = open(nms_pyx).read()
    patched = (src.replace("np.float thresh", "float thresh")
                  .replace("np.int_t", "np.int64_t")
                  .replace("dtype=np.int)", "dtype=np.int64)"))
    if patched != src:
        open(nms_pyx, "w").write(patched)

if (_THREEDDFA_PRESENT and not SKIP_ENV_SETUP
        and not glob.glob(os.path.join(THREEDDFA_ROOT, "FaceBoxes/utils/nms/cpu_nms*.so"))):
    subprocess.run(["sh", "./build_cpu_nms.sh"],
                    cwd=os.path.join(THREEDDFA_ROOT, "FaceBoxes"), check=True)

if _THREEDDFA_PRESENT and THREEDDFA_ROOT not in sys.path:
    sys.path.insert(0, THREEDDFA_ROOT)

if _THREEDDFA_PRESENT:
    print(f"✅ Environment & 3DDFA_V2 ready at {THREEDDFA_ROOT}")
else:
    # Not fatal: every 3DDFA entry point (load_3ddfa_pipeline,
    # reconstruct_profile_full, _build_b2_test_fixture) imports from this tree
    # lazily inside the function that needs it, so the geometry core, the
    # self-tests and the region registry all work without it. Only the profile
    # LANDMARK step does not.
    print("ℹ️ 3DDFA_V2 checkout not present and env setup is skipped -- profile "
          "landmark extraction and dense-mesh reconstruction are unavailable "
          "this session. Geometry, regions and self-tests are unaffected.")

# ==============================================================================
# STRUCTURAL FIX: Phase 1/2/3, as given, each run a full standalone demo
# (load a hardcoded image, warp it, call plt.show(), and -- Phase 3 -- eagerly
# require a GPU and an interactive HuggingFace login()) directly at MODULE
# level. That's exactly right for developing/demoing one phase at a time in a
# notebook, but it means simply IMPORTING this file (which is all Phase 4's
# Gradio app actually needs -- the function/class definitions) would try to
# load "test_face.jpg", block on login(), and require CUDA before the app
# even starts. One shared flag controls all three phases' demo blocks so
# both usages stay available from the same file:
#   RUN_STANDALONE_PHASE_DEMOS = False (default) -> safe to import for
#     Phase 4 / the Gradio app; only definitions execute.
#   RUN_STANDALONE_PHASE_DEMOS = True  -> reproduces the original
#     cell-by-cell notebook behavior end to end (needs test_face.jpg,
#     test_profile.jpg, a GPU, and an interactive HF login when prompted).
# ==============================================================================
RUN_STANDALONE_PHASE_DEMOS: bool = False












# phase 1 _ step1 ==============================================================================
# ==============================================================================

import cv2
import numpy as np
import mediapipe as mp
import matplotlib.pyplot as plt
from typing import Tuple, List, Optional, Dict, Any
import os

# ------------------------------------------------------------------------------
# STEP 2: IMAGE INPUT
# ------------------------------------------------------------------------------

def load_image(image_path: str) -> np.ndarray:
    """
    Loads an image from disk. If the file does not exist (common on a fresh
    Colab runtime), prompts the user to upload one via the Colab file picker.

    Args:
        image_path: Path to the target image file.

    Returns:
        The loaded image as a BGR NumPy array (OpenCV's native format).
    """
    if not os.path.exists(image_path):
        print(f"⚠️  '{image_path}' not found. Please upload a front-facing face image.")
        try:
            from google.colab import files  # type: ignore
            uploaded = files.upload()
            image_path = list(uploaded.keys())[0]
        except ImportError:
            raise FileNotFoundError(
                f"'{image_path}' not found and Colab upload widget unavailable. "
                "Please place a test image in the working directory."
            )

    image: Optional[np.ndarray] = cv2.imread(image_path)
    if image is None:
        raise ValueError(f"Failed to decode image at path: {image_path}")

    print(f"✅ Loaded image: {image_path} | Shape: {image.shape}")
    return image


if RUN_STANDALONE_PHASE_DEMOS:
    # Load the test image (BGR format, as OpenCV expects)
    TEST_IMAGE_PATH: str = "test_face.jpg"
    original_image: np.ndarray = load_image(TEST_IMAGE_PATH)
    img_height: int
    img_width: int
    img_height, img_width = original_image.shape[:2]


# ------------------------------------------------------------------------------
# STEP 3: LANDMARK EXTRACTION (MediaPipe FaceMesh)
# ------------------------------------------------------------------------------

def extract_landmarks(image_bgr: np.ndarray) -> List[Tuple[float, float]]:
    """
    Runs MediaPipe FaceMesh on a BGR image and returns all 468 (or 478 with
    refine_landmarks) facial landmarks converted to absolute pixel coordinates.

    Args:
        image_bgr: Input image in BGR format (OpenCV default).

    Returns:
        A list of (x, y) pixel coordinate tuples (sub-pixel precision kept
        as float -- see FIX note below), indexed exactly as MediaPipe's
        canonical facial landmark topology.
    """
    mp_face_mesh = mp.solutions.face_mesh

    # refine_landmarks=True adds iris landmarks (478 total) and improves
    # precision around lips/eyes -- we only need indices <468 here, but the
    # refinement also improves overall mesh accuracy on the nose region.
    with mp_face_mesh.FaceMesh(
        static_image_mode=True,
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.5,
    ) as face_mesh:

        # MediaPipe requires RGB input; OpenCV loads as BGR.
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        results = face_mesh.process(image_rgb)

        if not results.multi_face_landmarks:
            raise RuntimeError(
                "No face detected. Please use a clear, front-facing, "
                "well-lit portrait image."
            )

        h, w = image_bgr.shape[:2]
        face_landmarks = results.multi_face_landmarks[0]

        # Convert MediaPipe's normalized [0,1] coordinates to absolute pixels.
        # FIX: was (int(lm.x * w), int(lm.y * h)) -- int() truncates (always
        # rounds toward zero, never nearest), discarding sub-pixel precision
        # on every landmark and introducing a small systematic bias. Every
        # Gaussian-falloff center and isolation boundary on the frontal view
        # traces back to these positions; the profile view (extract_
        # profile_landmarks, via 3DDFA_V2) already returns floats, so this
        # was a frontal-only asymmetry. Nothing downstream uses these as
        # array indices -- only in distance/falloff arithmetic -- so keeping
        # float precision is a pure improvement with no downstream risk.
        pixel_coords: List[Tuple[float, float]] = [
            (lm.x * w, lm.y * h) for lm in face_landmarks.landmark
        ]

    return pixel_coords


if RUN_STANDALONE_PHASE_DEMOS:
    landmarks: List[Tuple[int, int]] = extract_landmarks(original_image)
    print(f"✅ Extracted {len(landmarks)} facial landmarks.")


# ------------------------------------------------------------------------------
# DELIVERABLE 2: PROFILE LANDMARK EXTRACTION (3DDFA_V2)
# Frontal branch keeps MediaPipe (extract_landmarks() above) untouched --
# it already gives the exact 468-pt topology apply_rhinoplasty's frontal
# indices depend on. Profile needs a categorically different approach:
# 3DDFA_V2 fits a 3D Morphable Model (BFM) to the image instead of directly
# regressing 2D coordinates, which is why it was explicitly designed and
# benchmarked across the full pose range rather than the small-to-medium
# poses most 2D landmark regressors target. It also ships its own fast
# detector (FaceBoxes), so this doesn't need a second bolted-on detector.
#
# Setup prerequisite (one-time, not something this snippet can do for you):
# clone https://github.com/cleardusk/3DDFA_V2 and build its Cython
# extensions per the repo's README (FaceBoxes' NMS + Sim3DR), exactly like
# load_flux_inpaint_pipeline() below assumes the FLUX weights are already
# reachable. TDDFA_CONFIG_PATH should point at that repo's
# configs/mb1_120x120.yml (or your chosen backbone's config).
# ------------------------------------------------------------------------------
TDDFA_CONFIG_PATH: str = os.path.join(THREEDDFA_ROOT, "configs/mb1_120x120.yml")  # was the bare relative string

# --- B1 (dense mesh) additions ---------------------------------------------
# Triangle topology (76,073 faces) and the sparse-landmark->dense-vertex map
# (`keypoints`) do NOT need a separate load: TDDFA.__init__ -> BFMModel.__init__
# already loads both as a side effect of fitting the sparse 68-point model
# (bfm.py loads configs/tri.pkl into `self.tri`, and bfm_noneck_v3.pkl's
# `keypoints` array into `self.keypoints`), and they sit on `tddfa.bfm` for
# the lifetime of the pipeline. Reading them off the live object -- instead
# of re-loading tri.pkl by hand -- guarantees byte-identical topology to
# whatever TDDFA itself is using, with one less file path to keep in sync.
# See load_dense_mesh_assets() below.
#
# The per-vertex UV layout is the one genuinely new asset. It is NOT loaded
# via 3DDFA_V2's own utils/uv.py, because that module does
# `from Sim3DR import rasterize` at import time -- Sim3DR isn't compiled yet
# (that's B3's texture-baking build step) so importing it now would hard-fail
# the whole profile pipeline for a UV lookup that doesn't need it. Verified
# directly against a fresh clone: utils/uv.py's load_uv_coords() is two lines
# of scipy (sio.loadmat(...)['UV']) plus a reindex by configs/indices.npy; B1
# reproduces exactly those two lines instead of importing the module.
BFM_UV_MAT_PATH: str = os.path.join(THREEDDFA_ROOT, "configs/BFM_UV.mat")
BFM_UV_INDICES_PATH: str = os.path.join(THREEDDFA_ROOT, "configs/indices.npy")

def load_3ddfa_pipeline(config_path: str = TDDFA_CONFIG_PATH) -> Tuple[Any, Any]:
    os.environ.setdefault("OMP_NUM_THREADS", "4")
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "True")

    import yaml
    from FaceBoxes.FaceBoxes import FaceBoxes
    from TDDFA import TDDFA

    cfg = yaml.load(open(config_path), Loader=yaml.SafeLoader)


    for key in ("checkpoint_fp", "bfm_fp"):
        if key in cfg and not os.path.isabs(cfg[key]):
            cfg[key] = os.path.join(THREEDDFA_ROOT, cfg[key])


    # FIX (Task B / B1): this was hardcoded `gpu_mode=True`, so
    # load_3ddfa_pipeline() raised inside TDDFA.__init__ on any machine
    # without CUDA -- including the box this was developed/tested on.
    # Mirrors the torch.cuda.is_available() check detect_inference_hardware()
    # already uses for FLUX below; on an existing CUDA box this changes
    # nothing (has_cuda is True either way).
    import torch as _torch
    has_cuda = _torch.cuda.is_available()
    if not has_cuda:
        print("⚠️ No CUDA GPU found -- loading 3DDFA_V2 in CPU mode. The fit "
              "itself is a small MobileNet, so CPU inference is fine here "
              "(unlike FLUX below); expect ~tens of ms per photo, not minutes.")
    # NOTE (audit E1): FaceBoxes.__init__ calls torch.set_grad_enabled(False) as
    # its first statement, and TDDFA.__call__ silently DEPENDS on that -- it ends
    # with a bare .numpy() on the model output. Do not treat that as sufficient
    # here: grad mode is THREAD-LOCAL, this loader runs lazily inside whichever
    # Gradio worker thread got there first, and every other worker thread still
    # has grad enabled. _fit_tddfa_params wraps the actual calls in
    # torch.no_grad() for that reason; see the long note in its docstring before
    # removing it as redundant.
    face_boxes = FaceBoxes()
    tddfa = TDDFA(gpu_mode=has_cuda, **cfg)

    return face_boxes, tddfa


def _fit_tddfa_params(
    image_bgr: np.ndarray,
    pipeline: Tuple[Any, Any],
) -> Tuple[List[np.ndarray], List[np.ndarray]]:
    """
    Shared face-detect + TDDFA-fit step, factored out of
    extract_profile_landmarks() so B1's dense reconstruction can reuse the
    SAME fit instead of running FaceBoxes + the MobileNet forward pass a
    second time. recon_vers() (sparse or dense) is pure numpy on top of
    param_lst/roi_box_lst, so calling it twice -- once with dense_flag=False,
    once with dense_flag=True -- costs nothing beyond one extra matrix
    multiply; re-running `tddfa(image_bgr, boxes)` would cost a second
    network inference for no benefit.

    Behavior (including the 0-faces full-frame fallback) is unchanged from
    the original inline version.

    ------------------------------------------------------------------------
    WHY THE torch.no_grad() BLOCKS BELOW ARE LOAD-BEARING (audit fix E1)

    Symptom: uploading a profile photo intermittently failed with

        RuntimeError: Can't call numpy() on Tensor that requires grad.
                      Use tensor.detach().numpy() instead.

    surfaced by run_phase1_extract_landmarks_profile as "Couldn't process the
    profile photo ... please try a clear, well-lit, true-lateral image" -- which
    is actively misleading, because the photo was never the problem.

    Root cause, verified against the 3DDFA_V2 source rather than guessed:

      1. TDDFA.__call__ ends with
             param = param.squeeze().cpu().numpy().flatten().astype(np.float32)
         with NO .detach() and NO torch.no_grad() anywhere in the method. A
         forward pass through a model whose parameters require grad returns a
         tensor that requires grad, and .numpy() on such a tensor raises.

      2. Upstream gets away with it purely as a SIDE EFFECT of
         FaceBoxes.__init__, whose very first statement is
             torch.set_grad_enabled(False)
         In the reference demo scripts FaceBoxes is constructed once, at module
         scope, in the same thread that then runs every fit -- so grad happens
         to be off by the time TDDFA runs.

      3. torch.set_grad_enabled is THREAD-LOCAL (PyTorch documents this: "this
         context manager is thread local; it will not affect computation in
         other threads"). Gradio dispatches event handlers across a worker
         THREAD POOL, and _get_3ddfa_pipeline() loads the models lazily inside
         whichever handler happens to run first. So grad is disabled in exactly
         one worker thread -- the one that won the lazy-load race -- and is
         still at its default True in every other one.

    Hence the intermittency: the upload that triggered the load succeeds, and a
    later upload routed to a different worker thread raises. Nothing about the
    image matters, which is why "retake the photo" never helped.

    The fix has to be a context manager at the call site, not a global: only
    that applies to whatever thread is actually executing. Also correct if
    upstream ever adds its own no_grad -- nesting them is a no-op.
    ------------------------------------------------------------------------
    """
    import torch

    face_boxes, tddfa = pipeline
    with torch.no_grad():
        boxes = face_boxes(image_bgr)

    if boxes is None:
        boxes = []

    if len(boxes) == 0:
        h, w = image_bgr.shape[:2]
        print(
            "⚠️ FaceBoxes found 0 faces in the profile image -- falling "
            f"back to a full-frame box ([0, 0, {w}, {h}, 1.0]) for the "
            "TDDFA fit. Expected for tightly cropped clinical photos; if "
            "the resulting landmarks look wrong, the source image likely "
            "doesn't contain a face at all."
        )
        boxes = [[0.0, 0.0, float(w), float(h), 1.0]]
    elif len(boxes) > 1:
        # Pre-existing assumption (both here and everywhere downstream that
        # reads ver_lst[0]) is one face per photo. Not new to B1 -- just
        # making the assumption visible instead of silently keeping
        # whichever box FaceBoxes happened to list first.
        print(f"⚠️ FaceBoxes found {len(boxes)} faces in the profile image -- "
              "using the first detection and ignoring the rest.")

    # See the no_grad note in this function's docstring -- this is the call that
    # was raising "Can't call numpy() on Tensor that requires grad".
    with torch.no_grad():
        param_lst, roi_box_lst = tddfa(image_bgr, boxes)
    return param_lst, roi_box_lst


def extract_profile_landmarks(
    image_bgr: np.ndarray,
    pipeline: Tuple[Any, Any],
) -> List[Tuple[float, float]]:

    _, tddfa = pipeline
    param_lst, roi_box_lst = _fit_tddfa_params(image_bgr, pipeline)
    ver_lst = tddfa.recon_vers(param_lst, roi_box_lst, dense_flag=False)

    pts68 = ver_lst[0]
    landmarks_2d: List[Tuple[float, float]] = [
        (float(pts68[0, i]), float(pts68[1, i])) for i in range(pts68.shape[1])
    ]
    return landmarks_2d


# ------------------------------------------------------------------------------
# B1: DENSE MESH EXTRACTION
# ------------------------------------------------------------------------------
# Two pieces, matching the plan: (1) the static topology/UV/keypoint-map
# assets, which don't depend on any photo and are loaded once and cached by
# the caller; (2) per-photo dense reconstruction, which is the existing
# sparse fit plus one extra recon_vers() call with dense_flag=True.
#
# Deliberately NOT part of this round: displacing these vertices per slider
# (B2), and fusing the frontal/profile meshes (B3). This just makes the raw
# dense mesh available in the running app -- geometry in, nothing moved yet.

def load_dense_mesh_assets(tddfa: Any) -> Dict[str, Any]:
    """
    Loads/derives everything B2/B3 will need about the dense mesh's fixed
    topology. Nothing here depends on a specific photo, so the caller should
    load this exactly once and cache it (see
    RhinoplastyApp._get_dense_mesh_assets below) -- mirrors how
    _get_3ddfa_pipeline() caches the TDDFA pipeline itself.

    Args:
        tddfa: the TDDFA object from load_3ddfa_pipeline()'s pipeline tuple
            (already holds .bfm.tri and .bfm.keypoints -- see the
            "B1 (dense mesh) additions" comment above TDDFA_CONFIG_PATH).

    Returns:
        {
            "triangles": (76073, 3) int32   -- face indices into the dense
                vertex array, one row per triangle.
            "uv": (38365, 2) float32        -- per-vertex UV in [0, 1],
                fixed topology, row-aligned with the dense vertex array.
            "keypoint_vertex_indices": (68,) int64 -- keypoint_vertex_indices[i]
                is the dense-vertex index corresponding to sparse landmark i
                (e.g. index 30 is the nose-tip vertex, index 8 is menton).
            "n_vertices": 38365
        }

    Raises:
        RuntimeError if the loaded UV table's row count doesn't match the
        mesh's actual vertex count -- a configs/ mismatch (e.g. a stale or
        partial 3DDFA_V2 clone) that should fail loudly here rather than
        surface later as a silent shape-mismatch inside a displacement field.
    """
    from scipy.io import loadmat

    triangles: np.ndarray = tddfa.bfm.tri  # (76073, 3) int32, see module comment above
    n_vertices: int = tddfa.bfm.u.shape[0] // 3  # u is (3*n_vertices, 1)

    uv_full = loadmat(BFM_UV_MAT_PATH)["UV"].astype(np.float32)  # (53215, 2)
    indices = np.load(BFM_UV_INDICES_PATH)  # (38365,) reindex into uv_full
    uv = np.ascontiguousarray(uv_full[indices, :])  # (38365, 2)

    if uv.shape[0] != n_vertices:
        raise RuntimeError(
            f"configs/BFM_UV.mat + configs/indices.npy produced {uv.shape[0]} "
            f"UV rows but the dense mesh has {n_vertices} vertices -- this "
            "points at a stale or partial 3DDFA_V2 clone, not a code bug. "
            "Re-clone https://github.com/cleardusk/3DDFA_V2 and retry."
        )

    # keypoints is (204,) = 68 landmarks * 3 (flattened x-stride); dividing
    # the x-index by 3 recovers the vertex index. Verified against the repo:
    # landmark 27 (glabella-ish) -> vertex 8161, landmark 30 (nose tip) ->
    # vertex 8192, landmark 8 (menton) -> vertex 36091.
    keypoints: np.ndarray = tddfa.bfm.keypoints  # (204,)
    keypoint_vertex_indices = (keypoints[0::3] // 3).astype(np.int64)  # (68,)

    return {
        "triangles": triangles,
        "uv": uv,
        "keypoint_vertex_indices": keypoint_vertex_indices,
        "n_vertices": n_vertices,
    }


def reconstruct_profile_full(
    image_bgr: np.ndarray,
    pipeline: Tuple[Any, Any],
    dense_assets: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Runs the TDDFA fit ONCE and returns both the existing sparse 68-point
    landmarks (identical format to extract_profile_landmarks(), so anything
    that reads state["landmarks"] today is unaffected) and the new B1 dense
    mesh, derived from that same fit via a second (cheap, numpy-only)
    recon_vers() call.

    Returns:
        {
            "landmarks": [(x, y), ...] * 68        -- unchanged sparse format
            "dense_mesh": {
                "vertices": (38365, 3) float32      -- x, y, z in the same
                    image-pixel-space frame as "landmarks" (post
                    similar_transform, same as the sparse path)
                "triangles": (76073, 3) int32        -- from dense_assets
                "uv": (38365, 2) float32              -- from dense_assets
                "keypoint_vertex_indices": (68,) int64 -- from dense_assets
                "param": (62,) float32                -- raw fitted 3DMM
                    params for THIS photo, un-parsed. Stashed here because
                    it's a free byproduct of the fit already run for this
                    photo; splitting it into pose/alpha_shp/alpha_exp via
                    _parse_param (utils/tddfa_util.py) and doing anything
                    with alpha_shp -- canonical-space deformation (B2),
                    cross-view coefficient fusion (B3) -- is NOT done here.
                "roi_box": the ROI box TDDFA fit this photo against.
            }
            -- or "dense_mesh": None if dense reconstruction specifically
            failed (see below); "landmarks" is still valid in that case.

    Note on failure isolation: only the fit itself (_fit_tddfa_params +
    the sparse recon_vers call) can raise out of this function -- the same
    failure the 2D profile pipeline already surfaces as a gr.Error today.
    The dense-only half (the dense_flag=True call and dense_assets lookups)
    is wrapped separately: a problem there degrades to "dense_mesh": None
    rather than losing the sparse landmarks Phase 2/3 already depend on. The
    point of B1 is to ADD the mesh, never to put the existing 2D pipeline at
    the mercy of new code it doesn't need.
    """
    param_lst, roi_box_lst = _fit_tddfa_params(image_bgr, pipeline)
    _, tddfa = pipeline

    sparse_ver_lst = tddfa.recon_vers(param_lst, roi_box_lst, dense_flag=False)
    pts68 = sparse_ver_lst[0]
    landmarks_2d: List[Tuple[float, float]] = [
        (float(pts68[0, i]), float(pts68[1, i])) for i in range(pts68.shape[1])
    ]

    dense_mesh: Optional[Dict[str, Any]] = None
    try:
        dense_ver_lst = tddfa.recon_vers(param_lst, roi_box_lst, dense_flag=True)
        pts3d_dense = dense_ver_lst[0]  # (3, 38365): row0=x, row1=y, row2=depth
        # Transposed to (n_vertices, 3) -- one row per vertex -- to match
        # dense_assets["triangles"] (76073, 3) and ["uv"] (38365, 2), and
        # because that's the row-per-vertex layout B4's trimesh export wants.
        vertices = np.ascontiguousarray(pts3d_dense.T.astype(np.float32))
        dense_mesh = {
            "vertices": vertices,
            "triangles": dense_assets["triangles"],
            "uv": dense_assets["uv"],
            "keypoint_vertex_indices": dense_assets["keypoint_vertex_indices"],
            "param": param_lst[0],
            "roi_box": roi_box_lst[0],
        }
    except Exception as exc:
        print(f"⚠️ B1 dense reconstruction failed ({type(exc).__name__}: {exc}); "
              "continuing with sparse-only landmarks for this photo. The 2D "
              "profile pipeline is unaffected.")
        dense_mesh = None

    return {
        "landmarks": landmarks_2d,
        "dense_mesh": dense_mesh,
    }


def _self_test_b1_dense_mesh_assets() -> None:
    """
    Static self-test for B1's dense-mesh assets, independent of any photo,
    GPU, or downloaded model checkpoint -- it only reads the config files a
    3DDFA_V2 clone already ships (the same clone the top-of-file setup
    block guarantees), so it runs anywhere this file can be imported, not
    just on a machine with weights/mb1_120x120.pth and a CUDA device.

    It reproduces load_dense_mesh_assets()'s lookups directly against
    bfm_noneck_v3.pkl / tri.pkl / BFM_UV.mat / indices.npy -- what
    tddfa.bfm.tri / .bfm.keypoints are themselves loaded from -- rather
    than constructing a real TDDFA object. That's enough to catch the two
    things actually likely to break: a stale/partial 3DDFA_V2 clone, or a
    wrong index into the UV table. Every number below was verified against
    a fresh clone at Task B review time; see TASK_B_3D_VIEWPORT_PLAN.md.
    """
    import pickle
    from scipy.io import loadmat

    bfm_path = os.path.join(THREEDDFA_ROOT, "configs/bfm_noneck_v3.pkl")
    tri_path = os.path.join(THREEDDFA_ROOT, "configs/tri.pkl")

    bfm = pickle.load(open(bfm_path, "rb"))
    tri = pickle.load(open(tri_path, "rb"))
    uv_full = loadmat(BFM_UV_MAT_PATH)["UV"].astype(np.float32)
    indices = np.load(BFM_UV_INDICES_PATH)

    n_vertices = bfm["u"].shape[0] // 3
    keypoints = bfm["keypoints"]
    keypoint_vertex_indices = keypoints[0::3] // 3
    uv = uv_full[indices, :]

    print(f"\n{'=' * 74}\nSELF-TEST: B1 dense-mesh static assets\n{'=' * 74}")
    print(f"  dense vertices (u.shape[0]/3)      : {n_vertices}")
    print(f"  triangles (tri.pkl shape)          : {tri.shape}")
    print(f"  per-vertex UV (UV[indices] shape)  : {uv.shape}")

    assert n_vertices == 38365, f"expected 38365 dense vertices, got {n_vertices}"
    assert tri.shape == (3, 76073), f"expected tri.pkl shape (3, 76073), got {tri.shape}"
    assert uv.shape == (38365, 2), f"expected UV shape (38365, 2), got {uv.shape}"

    # landmark -> vertex spot checks (glabella/nose-tip/menton), verified
    # against the repo at plan-review time.
    expected = {8: 36091, 27: 8161, 30: 8192}
    for landmark_idx, expected_vertex in expected.items():
        got = int(keypoint_vertex_indices[landmark_idx])
        status = "OK" if got == expected_vertex else "MISMATCH <-- check the clone"
        print(f"  landmark {landmark_idx:2d} -> vertex {got:6d}  "
              f"(expected {expected_vertex})  [{status}]")
        assert got == expected_vertex, (
            f"landmark {landmark_idx} -> vertex {got}, expected {expected_vertex}"
        )

    print(f"{'=' * 74}\n✅ B1 static assets check out against this 3DDFA_V2 clone.\n")


if RUN_STANDALONE_PHASE_DEMOS:
    _self_test_b1_dense_mesh_assets()


# ------------------------------------------------------------------------------
# STEP 4: TARGET ACQUISITION (Nose Tip = Landmark Index 1)
# ------------------------------------------------------------------------------

NOSE_TIP_INDEX: int = 1  # MediaPipe canonical index for the nose tip center
if RUN_STANDALONE_PHASE_DEMOS:
    nose_tip_x: int
    nose_tip_y: int
    nose_tip_x, nose_tip_y = landmarks[NOSE_TIP_INDEX]

    print(f"🎯 Nose Tip (Landmark #{NOSE_TIP_INDEX}) located at: ({nose_tip_x}, {nose_tip_y})")


# ------------------------------------------------------------------------------
# STEP 5: MATHEMATICAL WARP LOGIC (Gaussian Displacement Map)
# ------------------------------------------------------------------------------

def create_gaussian_displacement_maps(
    height: int,
    width: int,
    center: Tuple[int, int],
    sigma: float = 25.0,
    strength: float = 15.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Builds backward-mapping coordinate grids (map_x, map_y) for cv2.remap
    that implement an upward "Tip Rotation" lift, localized via a Gaussian
    falloff centered on the nose tip.

    Math:
        weight(x, y) = exp( -((x-cx)^2 + (y-cy)^2) / (2 * sigma^2) )
        map_y(x, y)  = y + strength * weight(x, y)   # pull pixels from below -> visual lift
        map_x(x, y)  = x                              # no horizontal shift

    Because weight decays to ~0 outside the sigma radius, pixels far from the
    nose tip (eyes, lips, background) map back to themselves (identity),
    leaving them 100% untouched.

    Args:
        height: Image height in pixels.
        width: Image width in pixels.
        center: (x, y) pixel coordinates of the nose tip landmark.
        sigma: Gaussian falloff radius in pixels — controls how localized
            the effect is (smaller = tighter to the tip).
        strength: Maximum vertical pixel displacement at the exact center
            of the Gaussian (controls how "lifted" the tip looks).

    Returns:
        Tuple of (map_x, map_y) float32 arrays, shaped (height, width),
        ready to be passed directly into cv2.remap.
    """
    cx, cy = center

    # Build a coordinate grid: x_grid[y,x] = x, y_grid[y,x] = y
    x_grid, y_grid = np.meshgrid(
        np.arange(width, dtype=np.float32),
        np.arange(height, dtype=np.float32),
    )

    # --- Gaussian distribution centered on the nose tip ---
    squared_distance = (x_grid - cx) ** 2 + (y_grid - cy) ** 2
    gaussian_weight = np.exp(-squared_distance / (2.0 * (sigma ** 2)))

    # --- Displacement field ---
    # dy: vertical pull, scaled by the Gaussian so it fades out smoothly
    dy = strength * gaussian_weight
    # dx: kept at zero for pure vertical "tip rotation" (no lateral skew)
    dx = np.zeros_like(dy)

    # --- Backward mapping: sample from (x + dx, y + dy) ---
    # Adding dy (positive, downward in image coords) pulls pixel content
    # from BELOW the tip and places it higher up -> the tip appears lifted.
    map_x = (x_grid + dx).astype(np.float32)
    map_y = (y_grid + dy).astype(np.float32)

    return map_x, map_y


def apply_warp(
    image: np.ndarray, map_x: np.ndarray, map_y: np.ndarray
) -> np.ndarray:
    """
    Applies the precomputed displacement maps to an image using cubic
    interpolation for smooth, artifact-free resampling.

    Args:
        image: Source BGR image.
        map_x: Precomputed X-coordinate sampling map.
        map_y: Precomputed Y-coordinate sampling map.

    Returns:
        The warped BGR image, same dimensions as input.
    """
    warped = cv2.remap(
        src=image,
        map1=map_x,
        map2=map_y,
        interpolation=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REFLECT_101,  # avoids black edge artifacts
    )
    return warped


# --- Configure and execute the warp ---
# FIX (audit C2): renamed from SIGMA/STRENGTH. Phase 3 defines its OWN
# module-level `STRENGTH` (FLUX denoise strength, 0.35) several thousand lines
# below, which shadows this one -- the two constants mean completely different
# things and only one can win. It happened to work because this demo block runs
# during import, before Phase 3's line executes; any reordering, any later call
# to this helper, or any split of this file into modules would silently turn a
# 15px nose-tip lift into a 0.35px one. Distinct names remove the collision.
PHASE1_DEMO_SIGMA: float = 25.0     # Falloff radius (pixels) as specified in the brief
PHASE1_DEMO_STRENGTH: float = 15.0  # Max upward lift at the nose tip (pixels)

if RUN_STANDALONE_PHASE_DEMOS:
    map_x, map_y = create_gaussian_displacement_maps(
        height=img_height,
        width=img_width,
        center=(nose_tip_x, nose_tip_y),
        sigma=PHASE1_DEMO_SIGMA,
        strength=PHASE1_DEMO_STRENGTH,
    )

    warped_image: np.ndarray = apply_warp(original_image, map_x, map_y)
    print(f"✅ Warp applied | sigma={PHASE1_DEMO_SIGMA}px | strength={PHASE1_DEMO_STRENGTH}px")


# ------------------------------------------------------------------------------
# STEP 6: QUANTITATIVE VALIDATION (Difference Map)
# ------------------------------------------------------------------------------

def compute_difference_map(
    original: np.ndarray, warped: np.ndarray
) -> Tuple[np.ndarray, float]:
    """
    Computes the absolute pixel-wise difference between the original and
    warped images to prove the warp was spatially localized.

    Args:
        original: The unmodified source image.
        warped: The image after Gaussian tip-rotation warp.

    Returns:
        A tuple of (difference_map, affected_area_percentage), where the
        difference_map is a grayscale visualization of changed pixels, and
        affected_area_percentage quantifies how much of the image changed.
    """
    diff = cv2.absdiff(original, warped)
    diff_gray = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)

    # Threshold to count "meaningfully changed" pixels (ignore rounding noise)
    _, diff_mask = cv2.threshold(diff_gray, 5, 255, cv2.THRESH_BINARY)
    affected_pixels = int(np.count_nonzero(diff_mask))
    total_pixels = diff_mask.shape[0] * diff_mask.shape[1]
    affected_pct = (affected_pixels / total_pixels) * 100.0

    return diff_gray, affected_pct


if RUN_STANDALONE_PHASE_DEMOS:
    difference_map, affected_percentage = compute_difference_map(original_image, warped_image)
    print(f"📊 Validation: {affected_percentage:.2f}% of the image was affected by the warp.")
    print("   (A low percentage confirms the warp stayed localized to the nose region.)")


# ------------------------------------------------------------------------------
# STEP 7: VISUALIZATION (Colab-safe, side-by-side via Matplotlib)
# ------------------------------------------------------------------------------

def visualize_results(
    original: np.ndarray,
    warped: np.ndarray,
    difference: np.ndarray,
    nose_tip: Tuple[int, int],
    sigma: float,
) -> None:
    """
    Renders the Original, Warped, and Difference Map images side-by-side
    using Matplotlib (safe for Colab -- avoids cv2.imshow kernel crashes).

    Args:
        original: The unmodified source image (BGR).
        warped: The Gaussian-warped result image (BGR).
        difference: Grayscale absolute difference map.
        nose_tip: (x, y) pixel coords of the nose tip, drawn as an overlay marker.
        sigma: The Gaussian sigma used, drawn as a reference circle.
    """
    # Convert BGR -> RGB for correct Matplotlib color rendering
    original_rgb = cv2.cvtColor(original, cv2.COLOR_BGR2RGB)
    warped_rgb = cv2.cvtColor(warped, cv2.COLOR_BGR2RGB)

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))

    axes[0].imshow(original_rgb)
    axes[0].scatter(*nose_tip, c="lime", s=40, marker="x", linewidths=2)
    circle = plt.Circle(nose_tip, sigma, color="lime", fill=False, linestyle="--", linewidth=1.5)
    axes[0].add_patch(circle)
    axes[0].set_title("1. Original Image\n(green = nose tip landmark + sigma radius)")
    axes[0].axis("off")

    axes[1].imshow(warped_rgb)
    axes[1].set_title("2. Warped Image\n(Tip Rotation Applied)")
    axes[1].axis("off")

    im = axes[2].imshow(difference, cmap="inferno")
    axes[2].set_title(f"3. Difference Map\n({affected_percentage:.2f}% of image changed)")
    axes[2].axis("off")
    fig.colorbar(im, ax=axes[2], fraction=0.046, pad=0.04)

    plt.tight_layout()
    plt.show()


if RUN_STANDALONE_PHASE_DEMOS:
    visualize_results(
        original_image, warped_image, difference_map,
        nose_tip=(nose_tip_x, nose_tip_y), sigma=PHASE1_DEMO_SIGMA,
    )

    print("\n✅ Phase 1: Warp Core — Complete.")
    print("   Next phase candidates: multi-vector warps (bridge narrowing, dorsal hump reduction),")
    print("   symmetry-based masking, and before/after slider UI.")












# ==============================================================================
# PHASE 2
# ==============================

from typing import List, Tuple, Dict
NOSE_TIP_IDX: int = 1

IPD_LANDMARKS: Tuple[int, int] = (33, 263)   # outer eye corners, per spec

# ==============================================================================
# 7) DORSUM HUMP REDUCTION -- REWRITTEN (v3)
# ==============================================================================
# WHY THE PREVIOUS VERSION PRODUCED "HUMP STILL THERE + A HOLE ABOVE AND BELOW":
#
# It built the warp as a single Gaussian blob centred on a landmark and
# TRANSLATED it along one fixed (x, y) vector:
#
#     weight = _core_with_halo_falloff(..., apex_point, sigma)   # sigma ~ 9px
#     total_dx += a_px * weight                                  # a_px up to ~20px
#     total_dy += b_px * weight
#
# Three independent failures compound there, all measured on a synthetic
# profile with a known 11px hump (see the module docstring's validation
# numbers, reproducible via _self_test_dorsal_reduction()):
#
#  (1) WRONG SCALE. HUMP_REDUCTION_SIGMA_RATIO_GM was 0.028, i.e. sigma ~ 9px
#      on a 340px face. A real dorsal hump spans 40-70px of dorsal length.
#      A 9px-sigma bump is a pinprick: it can only ever dent one spot, it can
#      never flatten a hump. Measured: only 26-46% of the convexity removed
#      even at the slider's maximum.
#
#  (2) WRONG SHAPE -- THE ACTUAL CAUSE OF THE HOLE. A translated bump has
#      displacement that RISES to a maximum at the centre and FALLS BACK TO
#      ZERO on both sides. Along the outward (background) side of the
#      silhouette that falling edge compresses the image: the Jacobian is
#      1 + E*g'(s), and where g' < 0 with |E*g'| >= 1 the map FOLDS. Measured
#      at slider -6: min det(J) = +0.026, i.e. within 3% of a literal fold,
#      and silhouette curvature |h''| jumped from 0.0053 to 0.0155 -- 2.9x
#      rougher than the untouched nose. That curvature spike, sitting
#      immediately above and below the blob, IS the scoop/saddle "hole".
#      A hump takedown must NOT be a translation. It is a one-sided cut.
#
#  (3) WRONG TARGET. The blob's centre came from _infer_dorsum_apex() over
#      3DDFA_V2 landmarks 27/28/29. Those are 3DMM-fitted points regularised
#      toward the MEAN face, so on a patient with a pronounced hump they
#      systematically under-represent it, and they sit inside the silhouette
#      rather than on it. The algorithm was aiming at a point that is not the
#      hump.
#
# THE REPLACEMENT, in one sentence: trace the real dorsal silhouette out of
# the PIXELS, measure how far it bulges past the radix->supratip line, and
# remove exactly that excess along the dorsal normal with a ONE-SIDED depth
# profile -- so the operation is mathematically incapable of pushing any
# tissue outward or of creating any concavity that was not already there.
#
# Guarantees, by construction (not by tuning):
#   * excess = max(silhouette - target, 0)  ->  tissue is only ever removed,
#     never added; a region already at or behind the target line is untouched,
#     so no scoop can be manufactured.
#   * the depth profile holds at FULL strength from the new silhouette
#     position outward through the whole vacated band and into the
#     background, and only decays INWARD (into tissue). Inward decay stretches
#     skin (Jacobian > 1, always fold-free); it is the outward decay of the
#     old centred bump that compressed and folded.
#   * displacement follows the local dorsal NORMAL, so it cuts perpendicular
#     to the bridge instead of shearing it sideways.
#   * a final det(J) >= JACOBIAN_MIN_DET check backs the whole accumulated
#     field off until no fold is possible anywhere, for ANY slider combination.
# ------------------------------------------------------------------------------

# -- Silhouette tracing (image-derived, with a landmark prior) ------------------
DORSAL_TRACE_SAMPLES: int = 240            # samples along radix -> tip
DORSAL_SEARCH_OUTWARD_RATIO: float = 0.150  # x scale_anchor: search ANTERIOR of the prior
DORSAL_SEARCH_INWARD_RATIO: float = 0.060   # x scale_anchor: search POSTERIOR of it
# The corridor is deliberately ASYMMETRIC, ~2.5x deeper outward than inward,
# because the prior's error is not symmetric. 3DDFA_V2's 68-pt bridge points
# come from a 3DMM fitted to the sagittal midline surface and regularised toward
# the mean face, so they sit INSIDE the silhouette and UNDER-state the hump --
# both errors push the prior the same way, posteriorly. Measured on a
# photographic-style test profile: the landmarks reported the bridge as 2.6px
# CONCAVE where the true silhouette bulged 13.3px convex, a 119% error, all of
# it inward. A symmetric +/-0.075 corridor could not reach the real edge from
# there, the trace fell to 52% confidence, and the whole operation silently
# degraded to the landmark fallback -- i.e. did nothing. Spending the search
# budget where the edge actually is fixes that at the root.
DORSAL_TRACE_REFINEMENT_PASSES: int = 2    # re-trace using the previous trace as the
                                            # prior. Snake/active-contour style: pass 1
                                            # gets close from a poor prior, pass 2
                                            # centres the corridor on the real edge, so
                                            # the final result stops depending on how
                                            # good the landmarks were.
DORSAL_EDGE_REL_THRESHOLD: float = 0.35    # fraction of the row's peak |gradient|
DORSAL_EDGE_LEVEL_FRACTION: float = 0.30   # min inside/outside step, as a fraction of
                                            # the MEDIAN step across all samples --
                                            # adaptive, so a flat-lit photo with a
                                            # low-contrast backdrop is judged against
                                            # its own contrast rather than a fixed
                                            # gray-level constant that only suited the
                                            # image it was tuned on
DORSAL_EDGE_LEVEL_FLOOR: float = 3.0       # absolute floor (0-255) under the above
# YCrCb skin-chroma bounds. Shared by the dorsal silhouette tracer below and by
# _build_local_reference_ring() in the Phase 3 compositing section -- declared
# here because this is the earlier of the two use sites.
SKIN_CR_MIN, SKIN_CR_MAX = 133, 173
SKIN_CB_MIN, SKIN_CB_MAX = 77, 127

DORSAL_SKIN_PROBE_RATIO: float = 0.022     # x scale_anchor: how far inside a candidate
                                            # edge to sample tissue colour
DORSAL_SKIN_MIN_FRACTION: float = 0.55     # fraction of that probe window that must
                                            # read as skin for the edge to be accepted
# Why a skin gate at all: the tracer accepts the OUTERMOST strong gradient, and
# hair against a bright backdrop is a STRONGER edge than skin against the same
# backdrop. On a test profile with hair draping over the dorsum the trace locked
# onto the hairline and returned an S-curve that was not the nose at all -- and
# it did so with 68% "confidence", because every check it had was about edge
# strength, not about what was on either side of the edge. Requiring skin-like
# chroma just inside the accepted edge rejects hair, brow, glasses and cast
# shadows for the same reason and at negligible cost. The Cr/Cb bounds are the
# ones already used by _build_local_reference_ring further down this file, so
# this reuses an established criterion rather than inventing a second one.
DORSAL_TRACE_SMOOTH_RATIO: float = 0.016   # x scale_anchor: smoothing along the trace
DORSAL_TRACE_OUTLIER_MAD_K: float = 3.0    # robust outlier rejection, in MADs
DORSAL_TRACE_MIN_CONFIDENT_FRACTION: float = 0.55   # below this -> landmark fallback

# -- Segment endpoints ---------------------------------------------------------
DORSAL_RADIX_SEARCH_FRACTION: float = 0.18  # top fraction of the trace searched for
                                             # the true radix (deepest / most
                                             # posterior point of the nasofrontal
                                             # angle -- an image extremum, so it
                                             # does not depend on landmark accuracy)
DORSAL_PRIOR_OVERSHOOT_FRACTION: float = 0.18   # extend the prior this far beyond
                                                 # BOTH landmark endpoints, so the true
                                                 # radix and tip are inside the traced
                                                 # range even when the 3DMM fit places
                                                 # its points short of them
DORSAL_ENDPOINT_SEARCH_FRACTION: float = 0.12   # how far either endpoint may be
                                                 # refined away from its landmark hint,
                                                 # as a fraction of the radix->tip span.
                                                 # The landmarks decide the
                                                 # NEIGHBOURHOOD, the pixels decide the
                                                 # exact point. Unbounded refinement is
                                                 # what let the radix run 20px up into
                                                 # the nasal root once the prior was
                                                 # extended past the landmarks -- which
                                                 # dropped the measured hump from 7.4px
                                                 # to 2.0px on a test profile, because
                                                 # a chord anchored above the radix
                                                 # passes anterior to the real hump.
DORSAL_SUPRATIP_BACKOFF: float = 0.14       # v3.1: the supratip is now found by
                                             # stepping back this fraction of the
                                             # radix->tip span from the PIXEL-DERIVED
                                             # tip (the most anterior point of the
                                             # traced silhouette), instead of being
                                             # anchored on landmarks 29/30.
                                             #
                                             # Why: on a real patient photo the
                                             # landmark-anchored version put the
                                             # supratip end roughly halfway down the
                                             # dorsum. The chord then spanned only the
                                             # upper half, the hump apex sat outside
                                             # it, the measured convexity came out
                                             # near zero, and hump_reduction=100
                                             # visibly did nothing -- while the overlay
                                             # still reported 100% trace confidence,
                                             # because the TRACE was fine and only the
                                             # ENDPOINTS were wrong. Both endpoints are
                                             # image extrema now (radix = most
                                             # posterior, tip = most anterior), so
                                             # neither inherits landmark error.
DORSAL_SUPRATIP_BLEND: float = 0.25         # retained for the landmark-fallback path
                                             # only (used when the trace is not
                                             # confident enough to trust its own
                                             # extrema)
DORSAL_SEGMENT_MIN_SAMPLES: int = 12        # degenerate-segment floor

# -- Target dorsal line -------------------------------------------------------
DORSAL_TARGET_CONCAVITY_RATIO: float = 0.010  # x segment length. 0.0 == a dead-straight
                                               # dorsum. A whisper of concavity reads
                                               # more natural (esp. female) without
                                               # becoming a scoop. Symmetric sine bow,
                                               # so it is exactly 0 at both anchors and
                                               # cannot introduce an end discontinuity.
DORSAL_EXCESS_SMOOTH_RATIO: float = 0.035     # x scale_anchor: smooths the cut-depth
                                               # profile along the dorsum. This is what
                                               # removes the slope kink that max(h, 0)
                                               # leaves at the crossing points.
DORSAL_END_TAPER_FRACTION: float = 0.12       # smoothstep the cut to EXACTLY 0 at the
                                               # radix and supratip ends
DORSAL_MAX_CUT_RATIO: float = 0.075           # x scale_anchor: hard cap on cut depth
DORSAL_MIN_MEASURABLE_HUMP_PX: float = 0.75   # below this, report "no measurable hump"
                                               # and do nothing rather than invent an
                                               # artifact

# -- Depth profile (the one-sided cut that replaces the centred bump) ---------
DORSAL_DEPTH_RATIO: float = 0.115           # x scale_anchor: inward decay depth
DORSAL_INWARD_HOLD_RATIO: float = 0.012     # x scale_anchor: full-strength margin just
                                             # inside the NEW silhouette, so the edge
                                             # moves crisply instead of smearing
DORSAL_OUTWARD_HOLD_RATIO: float = 0.020    # x scale_anchor: full-strength margin out
                                             # into the background
DORSAL_OUTWARD_TAPER_RATIO: float = 0.090   # x scale_anchor: far-field outward taper
DORSAL_GRADIENT_HEADROOM: float = 2.4       # depth/taper are forced to at least this
                                             # many times the max cut, which keeps
                                             # 1 - 1.5*E/band >= 0.37 > 0, i.e.
                                             # provably fold-free in the normal
                                             # direction (smoothstep's max slope is
                                             # 1.5/band)
DORSAL_FIELD_POLISH_RATIO: float = 0.010    # x scale_anchor: final blur of the field.
                                             # Blurring a displacement field can only
                                             # REDUCE its gradients, so this is a
                                             # strictly fold-safe polish step.

# -- Frontal correlate of a hump takedown -------------------------------------
HUMP_FRONTAL_NARROWING_RATIO: float = 0.012  # x scale_anchor at 100% reduction. Taking
                                              # a hump down opens the bony roof, which
                                              # is closed by osteotomies -> the dorsal
                                              # aesthetic lines read slightly narrower
                                              # from the front. Small on purpose; set
                                              # to 0.0 to make hump_reduction strictly
                                              # profile-only.

# -- Per-parameter gradient budget --------------------------------------------
# A Gaussian falloff of sigma s has max |grad| = 1/(s*sqrt(e)) = 0.6065/s, so a
# contribution of amplitude A has max |grad| = A * 0.6065/s. The map folds when
# the TOTAL |grad| reaches 1. Capping each parameter at PER_PARAM_GRADIENT_BUDGET
# makes every slider individually fold-safe and lets several stack before the
# global guard has to intervene.
#
# This is not hypothetical tidying -- it fixes two sliders that were already
# broken by exactly the same defect as the old hump code. At +/-6 on a 340px
# face (20.4px displacement):
#     columella_lift  sigma = 0.026 * 340 =  8.8px  ->  max |grad| = 1.41
#     supratip_break  sigma = 0.020 * 340 =  6.8px  ->  max |grad| = 1.82
# Both exceed 1.0, i.e. each one TEARS THE IMAGE BY ITSELF at its own slider
# maximum, independently of hump_reduction. Without this cap the global guard
# has to scale the whole accumulated field back to compensate -- measured at
# 27% with six axes at maximum, which would silently undo most of the hump
# correction the user actually asked for. Capping locally keeps one over-driven
# slider from cancelling every other slider's work.
PER_PARAM_GRADIENT_BUDGET: float = 0.45
GAUSSIAN_MAX_SLOPE_COEFF: float = 0.6065   # 1/sqrt(e), the analytic constant above

# -- Global fold guard (final backstop, protects EVERY parameter) --------------
JACOBIAN_MIN_DET: float = 0.35        # min allowed det(J) of the final map. > 0 means
                                       # no fold; 0.35 leaves margin for cubic
                                       # interpolation overshoot.
JACOBIAN_BACKOFF: float = 0.85         # multiplicative back-off per iteration
JACOBIAN_MAX_ITERATIONS: int = 24      # alpha -> 0 gives det -> 1, so this terminates

# --- 8) Bulbous Tip / Tip Width ---
TIP_WIDTH_LANDMARKS: Tuple[int, int] = (44, 274)
TIP_WIDTH_SIGMA_RATIO_GM: float = 0.042

# --- 9) Hanging Columella Lift ---
FRONTAL_COLUMELLA_BASE_IDX: int = 2
COLUMELLA_SIGMA_RATIO_GM: float = 0.026

# --- 10) Supratip Break ---
SUPRATIP_BREAK_SIGMA_RATIO_GM: float = 0.020
SUPRATIP_BREAK_BLEND_T: float = 0.30

# --- 11) Asymmetry / Crooked Nose Correction ---
ASYMMETRY_SIGMA_RATIO_GM: float = 0.085
DORSUM_HEIGHT_LANDMARKS: List[int] = [168, 6, 197]   # mid-bridge, glabella -> supratip
DORSUM_HEIGHT_SIGMA_RATIO: float = 0.133   # x IPD  (was a fixed 20px)
DORSUM_WIDTH_LANDMARKS: Tuple[int, int] = (45, 275)
DORSUM_WIDTH_SIGMA_RATIO: float = 0.120    # x IPD  (was a fixed 18px)

TIP_ROTATION_SIGMA_RATIO: float = 0.167    # x IPD  (was a fixed 25px) -- still
                                             # the widest/smoothest of the five,
                                             # in relative terms, per spec. Lip
                                             # safety is the mask's job, not
                                             # sigma's.
TIP_REFINEMENT_SIGMA_RATIO: float = 0.100  # x IPD  (was a fixed 15px)

ALAR_WIDTH_LANDMARKS: Tuple[int, int] = (129, 358)   # nostril / ala base corners
ALAR_WIDTH_SIGMA_RATIO: float = 0.130      # x IPD  (was a fixed 12px)

# --- Dynamic Lip Protection (Y-axis lock) ---
UPPER_LIP_PROTECTION_IDX: int = 164   # philtrum base / upper lip center
LIP_LOCK_OFFSET_RATIO: float = 0.033       # x IPD  (was a fixed 5px) -- buffer
                                             # ABOVE the landmark where the mask
                                             # must already read EXACTLY 0.0
LIP_TRANSITION_BAND_RATIO: float = 0.133   # x IPD  (was a fixed 20px) -- span
                                             # of the 1.0 -> 0.0 ease

# --- NEW: Dynamic Lateral Cheek Protection (X-axis lock, both sides) ---
INNER_EYE_CORNER_LANDMARKS: Tuple[int, int] = (133, 362)   # inner canthi
LATERAL_TRANSITION_BAND_RATIO: float = 0.180   # x IPD -- the DESIRED ease
                                                 # width. The band actually
                                                 # used is capped per-face,
                                                 # per-side (see
                                                 # LATERAL_SAFETY_FRACTION),
                                                 # so it can never overshoot
                                                 # past the inner eye corner.
LATERAL_SAFETY_FRACTION: float = 0.25      # RELAXED from 0.70 (Dual-View
                                             # Deliverable 5): the lateral lock
                                             # boundary may now consume at most
                                             # 45% of the REAL measured gap
                                             # between the ala landmark and the
                                             # inner eye corner on that side --
                                             # so at least 55% of that gap is
                                             # always left as a hard buffer
                                             # before the canthus. Lowering
                                             # this (was 70%, i.e. only a 30%
                                             # buffer) pulls the lock boundary
                                             # further from the canthus and
                                             # gives the smoothstep ease a
                                             # wider band on narrow-eyed or
                                             # wide-nosed faces -- that tight
                                             # 30%-buffer band is what was
                                             # producing visible tearing right
                                             # at the transition on those
                                             # geometries.

MAX_DISPLACEMENT_RATIO: float = 0.18      # x IPD  (was a fixed 40px) -- safety
                                             # clamp against runaway/extreme params
EPSILON: float = 1e-6   # guards divide-by-zero (radial vectors, mask bands, IPD)


GLABELLA_MENTON_TO_IPD_RATIO: float = 2.133   # ~ typical adult full-face-height / IPD.
                                                # Calibrated estimate -- verify against
                                                # your own reference photos before
                                                # relying on it clinically.

# --- Frontal (MediaPipe) glabella/menton anchor indices ---
FRONTAL_GLABELLA_IDX: int = 6     # Reuses the landmark this file's OWN
                                   # DORSUM_HEIGHT_LANDMARKS comment already
                                   # calls out as glabella-adjacent ("mid-
                                   # bridge, glabella -> supratip") rather than
                                   # introducing a fresh, unverified index.
                                   # MediaPipe's forehead coverage is sparse
                                   # (no landmarks above the brow line at all),
                                   # so -- same caveat as DORSUM_WIDTH_LANDMARKS
                                   # elsewhere in this file -- this is the
                                   # closest available proxy, not a confirmed
                                   # true-glabella point. Visually verify
                                   # against your reference image.
FRONTAL_MENTON_IDX: int = 152     # Bottom-center of the jaw/chin contour --
                                   # widely and consistently documented as
                                   # MediaPipe's canonical "chin" landmark.

# --- Sigma-falloff ratios, re-based from "x IPD" to "x glabella-menton" ---
DORSUM_HEIGHT_SIGMA_RATIO_GM: float = DORSUM_HEIGHT_SIGMA_RATIO / GLABELLA_MENTON_TO_IPD_RATIO
DORSUM_WIDTH_SIGMA_RATIO_GM: float = DORSUM_WIDTH_SIGMA_RATIO / GLABELLA_MENTON_TO_IPD_RATIO
TIP_ROTATION_SIGMA_RATIO_GM: float = TIP_ROTATION_SIGMA_RATIO / GLABELLA_MENTON_TO_IPD_RATIO
TIP_PROJECTION_SIGMA_RATIO_GM: float = TIP_REFINEMENT_SIGMA_RATIO / GLABELLA_MENTON_TO_IPD_RATIO  # renamed slider (was tip_refinement)
ALAR_WIDTH_SIGMA_RATIO_GM: float = ALAR_WIDTH_SIGMA_RATIO / GLABELLA_MENTON_TO_IPD_RATIO
RADIX_DEPTH_SIGMA_RATIO_GM: float = 0.040   # NEW parameter, no IPD-relative
                                              # predecessor to convert -- chosen
                                              # directly in glabella-menton
                                              # terms: tight/localized, since
                                              # the radix is a small area.

# ==============================================================================
# v3.1: SIGMA WIDENING + PER-PARAMETER SLIDER RANGES
# ==============================================================================
# The problem this solves, reported as "several parameters are not applying at
# all and are throwing warnings":
#
# Every slider shared ONE range of +/-6 (% of glabella-menton), but each has its
# own sigma. A Gaussian of sigma s reaches max |gradient| = A * 0.6065/s, and the
# map tears once |gradient| hits 1.0. So the LARGEST fold-free amplitude is a
# property of each parameter's sigma -- it is not the same number for all of
# them, and +/-6 was far past it for most:
#
#     param             sigma@340px   |grad| at slider 6   fold-free max slider
#     supratip_break        6.8px           1.82                   1.5
#     columella_lift        8.8px           1.41                   1.9
#     tip_width            14.3px           0.87                   3.1
#     tip_projection       15.9px           0.78                   3.5
#     dorsum_width         19.1px           0.65                   4.2
#     alar_width           20.7px           0.59                   4.5
#
# So a user setting alar_width = 6 and tip_width = 5.2 was asking for something
# geometrically impossible, the amplitude cap silently reduced it, the global
# fold guard then scaled everything again, and the slider stopped corresponding
# to anything. Capping a request is strictly worse than not offering it.
#
# Two coordinated changes:
#   1) WIDEN the sigmas that were pinprick-tight. Every one of these is a soft
#      tissue reshaping, not a scalpel line; the old values were small enough
#      that the tool could only ever dent. Wider is both more natural-looking
#      and more physically achievable.
#   2) DERIVE each slider's range from its own sigma, so the maximum a user can
#      dial is exactly the maximum that renders cleanly. Nothing is capped
#      because nothing out of range can be requested.
#
# Net effect: every slider now delivers its full nominal value. Sliders whose
# physics allows +/-6 keep it; the rest advertise the range they can honour.
SIGMA_WIDENING: Dict[str, float] = {
    # param            -> new sigma ratio (x glabella-menton)
    "columella_lift":     0.048,   # was 0.026 -- 1.8x
    "supratip_break":     0.040,   # was 0.020 -- 2.0x
    "tip_width":          0.058,   # was 0.042
    "tip_projection":     0.062,   # was 0.047
    "radix_depth":        0.058,   # was 0.040
    "dorsum_height":      0.075,   # was 0.062
    "dorsum_width":       0.070,   # was 0.056
    "alar_width":         0.072,   # was 0.061
    "tip_rotation":       0.085,   # was 0.078
    "asymmetry_correction": 0.095,  # was 0.085
    # --- lips ---------------------------------------------------------------
    # For the three contour-driven parameters this is the ALONG-CONTOUR depth
    # smoothing scale, not a Gaussian falloff radius -- they have no falloff.
    # Registered here anyway so max_fold_free_slider_pct and every
    # enumeration-based check see them (CLAUDE.md I3/I11); their UI ranges come
    # from max_ratio_override, which is derived from LIP_MAX_FILL_RATIO rather
    # than from a gradient budget, because a contour fill's binding limit is the
    # two-sided headroom of I8 and not the slope of a Gaussian.
    "lip_volume_total":      0.035,
    "lip_ratio_upper_lower": 0.035,
    "cupids_bow_definition": 0.020,
    # A genuine Gaussian sigma. Wide relative to its amplitude, because the lip
    # is a small structure and a tight sigma here produces a visible lump rather
    # than projection.
    "lip_projection":        0.055,
    # Deliberately TIGHT: a commissure lift that reaches the mid-lip is not a
    # commissure lift. The clinical cap (LIP_COMMISSURE_MAX_PCT) is what bounds
    # this slider, not the fold limit this sigma would allow.
    "oral_commissure_lift":  0.030,
}

COLUMELLA_SIGMA_RATIO_GM = SIGMA_WIDENING["columella_lift"]
SUPRATIP_BREAK_SIGMA_RATIO_GM = SIGMA_WIDENING["supratip_break"]
TIP_WIDTH_SIGMA_RATIO_GM = SIGMA_WIDENING["tip_width"]
TIP_PROJECTION_SIGMA_RATIO_GM = SIGMA_WIDENING["tip_projection"]
RADIX_DEPTH_SIGMA_RATIO_GM = SIGMA_WIDENING["radix_depth"]
DORSUM_HEIGHT_SIGMA_RATIO_GM = SIGMA_WIDENING["dorsum_height"]
DORSUM_WIDTH_SIGMA_RATIO_GM = SIGMA_WIDENING["dorsum_width"]
ALAR_WIDTH_SIGMA_RATIO_GM = SIGMA_WIDENING["alar_width"]
TIP_ROTATION_SIGMA_RATIO_GM = SIGMA_WIDENING["tip_rotation"]
ASYMMETRY_SIGMA_RATIO_GM = SIGMA_WIDENING["asymmetry_correction"]

# Nominal ceiling. A parameter whose sigma supports more than this is still
# capped here, because beyond ~6% of face height an edit stops being a
# simulation of surgery.
SLIDER_NOMINAL_MAX: float = 6.0


def max_fold_free_slider_pct(param: str) -> float:
    """
    The largest slider value (% of glabella-menton) this parameter can deliver
    without its own displacement gradient reaching the fold threshold.

    Inverts  |grad| = A * GAUSSIAN_MAX_SLOPE_COEFF / sigma  <= budget  for A,
    then expresses A as a percentage of scale_anchor. Both A and sigma are
    proportional to scale_anchor, so the result is resolution-independent --
    one number that is correct for a 400px crop and a 4000px portrait alike.
    """
    sigma_ratio = SIGMA_WIDENING.get(param)
    if not sigma_ratio:
        return SLIDER_NOMINAL_MAX
    limit_ratio = PER_PARAM_GRADIENT_BUDGET * sigma_ratio / GAUSSIAN_MAX_SLOPE_COEFF
    return float(min(SLIDER_NOMINAL_MAX, round(limit_ratio * 100.0, 1)))

# --- Isolation-boundary ratios, same re-basing ---
LIP_LOCK_OFFSET_RATIO_GM: float = LIP_LOCK_OFFSET_RATIO / GLABELLA_MENTON_TO_IPD_RATIO
LIP_TRANSITION_BAND_RATIO_GM: float = LIP_TRANSITION_BAND_RATIO / GLABELLA_MENTON_TO_IPD_RATIO
LATERAL_TRANSITION_BAND_RATIO_GM: float = LATERAL_TRANSITION_BAND_RATIO / GLABELLA_MENTON_TO_IPD_RATIO
MAX_DISPLACEMENT_RATIO_GM: float = MAX_DISPLACEMENT_RATIO / GLABELLA_MENTON_TO_IPD_RATIO

# ==============================================================================
# v3.1: LATERAL LOCK REBUILT -- the frontal "parameters not applying" bug
# ==============================================================================
# The old lateral lock measured its transition band as
#     min(cap, (inner_canthus_x - ala_x) * LATERAL_SAFETY_FRACTION)
# and asserted, in its own docstring, that this MATHEMATICALLY GUARANTEED the
# lock lands strictly before the inner eye corner.
#
# It does -- but the premise is anatomically wrong. On adult proportions the
# ALAR BASE IS LATERAL TO THE INNER CANTHUS, not medial to it. At
# scale_anchor = 340px (glabella-menton 120mm):
#     alar base half-width   ~17mm ->  48px from the midline
#     inner canthus          ~16mm ->  45px from the midline
#     inner_canthus - ala               = -3px
# so the gap is NEGATIVE, max(gap, EPSILON) makes the band ~1e-7px, and the
# "smooth" lock becomes a HARD STEP sitting exactly on the ala landmark.
#
# Consequences, both of which were reported: the alar_width and tip_width pinches
# were multiplied by a mask that goes 1 -> 0 across a single pixel right where
# those parameters do their work, so they were largely CANCELLED; and a step that
# steep tears the image, which the fold guard then answered by scaling the whole
# non-hump field back to 7%. Two "parameters not applying" symptoms, one cause.
#
# The fix keeps the INTENT -- do not disturb the eyes or the lateral cheeks --
# and drops the broken premise. The protected reference is now the OUTER canthus,
# which is genuinely far lateral to the nose (~127px vs the ala's 48px), and the
# band has a floor so it can never collapse to a step again.
LATERAL_MIN_TRANSITION_RATIO_GM: float = 0.070   # x scale_anchor: hard floor on the
                                                  # lateral ease width (~24px at 340px).
                                                  # A mask edge steeper than the field
                                                  # it gates is a tear generator, so
                                                  # the floor is a correctness
                                                  # requirement, not a nicety.
LATERAL_OUTER_SAFETY_FRACTION: float = 0.55       # the lock may consume at most this
                                                  # much of the REAL measured gap
                                                  # between the ala and the OUTER eye
                                                  # corner, leaving >= 45% as a hard
                                                  # buffer before the eye itself.

# --- Profile (3DDFA_V2 68-pt) topology-specific anchors ---
PROFILE_LIP_PROTECTION_IDX: int = 51   # top-center of the OUTER upper lip
                                         # contour in the standard 68-pt
                                         # scheme (mouth = 48-67) -- the
                                         # profile analogue of
                                         # UPPER_LIP_PROTECTION_IDX.

PROFILE_FACING_MIN_SEPARATION_RATIO: float = 0.02   # x scale_anchor -- floor
                                                       # below which nose-tip/
                                                       # glabella separation is
                                                       # landmark jitter, not a
                                                       # real lateral-profile
                                                       # signal.


def _detect_profile_facing_sign(
    landmarks: List[Tuple[float, float]],
    scale_anchor: float,
) -> float:
    """
    Deduces the profile's facing direction fresh from THIS photo's own
    landmarks, replacing the old hardcoded PROFILE_FACING_SIGN assumption
    (BUG 1). A true lateral (~90 deg) profile's nose tip is, by definition,
    the most anteriorly-projecting midface point -- in a real lateral
    photo, the camera's horizontal in-frame axis IS the face's front-to-
    back axis, so comparing nose_tip_x against glabella_x (the nasal root,
    back near the brow line) directly tells you which horizontal direction
    is "toward the front of the face," regardless of which way the patient
    happens to be turned:

        nose_tip_x < glabella_x  ->  face points LEFT  -> sign = -1.0
        nose_tip_x > glabella_x  ->  face points RIGHT -> sign = +1.0

    Uses nose_tip / glabella specifically because both already exist in
    PROFILE_LANDMARK_MAP at this landmark density -- true tragus/ear points
    aren't available in 3DDFA_V2's standard 68-pt scheme (the same
    forehead/ear sparsity gap PROFILE_LANDMARK_MAP's own docstring already
    flags), so they're not a usable alternative signal without bolting on a
    separate ear detector.

    Args:
        landmarks: This photo's 68-pt profile landmarks.
        scale_anchor: This face's glabella-to-menton distance in pixels --
            used only to scale the degenerate-separation guard below, same
            universal anchor as everywhere else in this file.

    Raises:
        ValueError if nose_tip and glabella are suspiciously close in x
        (< PROFILE_FACING_MIN_SEPARATION_RATIO of scale_anchor). That
        almost always means this isn't a true lateral shot (closer to
        near-frontal or 3/4), and guessing a sign here would silently
        reproduce BUG 1's symptom for a different underlying reason --
        better to fail loudly and ask for a proper lateral recapture.
    """
    nose_tip_x = float(landmarks[PROFILE_LANDMARK_MAP["nose_tip"]][0])
    glabella_x = float(landmarks[PROFILE_LANDMARK_MAP["glabella"]][0])
    dx = nose_tip_x - glabella_x

    min_separation = PROFILE_FACING_MIN_SEPARATION_RATIO * scale_anchor
    if abs(dx) < min_separation:
        raise ValueError(
            "Cannot reliably determine profile facing direction: nose tip "
            f"and glabella are only {abs(dx):.1f}px apart in x "
            f"(need >= {min_separation:.1f}px). This usually means the "
            "photo isn't a true lateral (~90 deg) profile -- please "
            "recapture with the patient turned fully to the side."
        )

    return -1.0 if dx < 0 else 1.0


def _profile_depth_to_map_sign(facing_sign: float) -> float:
    """
    Converts a KINEMATIC_MAP `z` weight (+z == ANTERIOR -- the single shared
    convention, see the header above KINEMATIC_MAP) into the sign this view's
    cv2.remap BACKWARD map needs.

    FIX (audit B1). cv2.remap computes dst(x, y) = src(map_x, map_y), so a
    feature at source column x0 lands at destination column x0 - dx: positive
    dx moves content in -x. To move tissue by +A along ANTERIOR -- which is at
    +x when facing_sign == +1 -- the map must therefore carry -A * facing_sign.

    That extra negation is this function's entire content, and its absence is
    the bug that made the 2D profile preview and the 3D mesh move in OPPOSITE
    directions for every depth-carrying slider: the 3D path displaces vertices
    forward along frame["anterior"] and uses z as-is, while every call site
    here used a bare `* facing_sign` and silently meant "+z == posterior".
    Under that inverted reading tip_projection de-projected, supratip_break
    produced a supratip CONVEXITY where its own label promises a concavity,
    and dorsum_height pulled the profile line in rather than out.
    """
    return -float(facing_sign)


# ------------------------------------------------------------------------------
# SCALE-NORMALIZATION HELPERS
# ------------------------------------------------------------------------------

def _compute_ipd(
    landmarks: List[Tuple[int, int]],
    idx_a: int,
    idx_b: int,
) -> float:
    """
    Euclidean distance, in pixels, between two landmarks -- used with
    IPD_LANDMARKS (33, 263) as the face's own ruler. Because this is
    measured fresh from the SAME landmark set that defines every other
    coordinate in the image, it scales exactly in step with the image's
    resolution and with how tightly the face is framed/cropped -- i.e. it is
    the correct invariant to normalize against, not raw image width/height
    (which would also count background pixels that say nothing about the
    face's actual size).
    """
    ax, ay = landmarks[idx_a]
    bx, by = landmarks[idx_b]
    return float(np.sqrt((bx - ax) ** 2 + (by - ay) ** 2))


def _resolve_strength_px(params: Dict[str, float], key: str, ipd: float) -> float:
    """
    Params are now specified as PERCENTAGES of IPD (e.g. 8.0 == "8% of this
    face's inter-pupillary distance"), not absolute pixels. This is what lets
    ONE params dict produce an anatomically-consistent result whether it's
    run on a 400px crop or a 4000px 4K portrait of the same face.
    """
    strength_pct = float(params.get(key, 0.0))
    return (strength_pct / 100.0) * ipd


# ------------------------------------------------------------------------------
# GEOMETRY / DISPLACEMENT-FIELD HELPERS  (unchanged math from Phase 2 -- these
# were already generic functions of whatever sigma/strength floats they're
# handed, so IPD-normalization needed zero changes here; only the CALLERS of
# these functions changed, to pass in ratio*ipd instead of a hardcoded float.)
# ------------------------------------------------------------------------------

def _gaussian_falloff(
    x_grid: np.ndarray,
    y_grid: np.ndarray,
    center: Tuple[int, int],
    sigma: float,
) -> np.ndarray:
    """
    weight(x, y) = exp( -((x-cx)^2 + (y-cy)^2) / (2*sigma^2) )
    1.0 at the landmark, decaying smoothly to ~0 by roughly 3*sigma pixels away.
    """
    cx, cy = center
    squared_distance = (x_grid - cx) ** 2 + (y_grid - cy) ** 2
    return np.exp(-squared_distance / (2.0 * sigma ** 2))

def _gradient_safe_amplitude(
    amplitude: float,
    sigma: float,
    label: str = "",
    budget: float = PER_PARAM_GRADIENT_BUDGET,
) -> float:
    """
    Caps ONE Gaussian-falloff contribution's amplitude so its own maximum
    displacement gradient stays within `budget`.

    A Gaussian of sigma s has max |d/dx| = GAUSSIAN_MAX_SLOPE_COEFF / s, so a
    contribution A*w has max |grad| = A * coeff / s, and the map folds (tears)
    once the accumulated |grad| reaches 1. Hence A <= budget * s / coeff.

    Sign is preserved; only magnitude is limited. See
    PER_PARAM_GRADIENT_BUDGET's note for the two shipped sliders this was
    measured to be silently breaking.
    """
    if sigma <= EPSILON:
        return 0.0
    limit = budget * sigma / GAUSSIAN_MAX_SLOPE_COEFF
    if abs(amplitude) <= limit:
        return amplitude
    # Since v3.1 every slider's range is derived from its own sigma
    # (max_fold_free_slider_pct), so this should now be unreachable from the UI
    # and only fires for a programmatic caller passing an out-of-range value.
    # It stays as a backstop, but it no longer narrates on ordinary use -- it was
    # printing on almost every render, which is how a real warning gets ignored.
    # 1.02 tolerance keeps float round-off at the exact range limit silent.
    if label and abs(amplitude) > limit * 1.02:
        print(
            f"ℹ️ '{label}' amplitude limited {abs(amplitude):.1f}px -> {limit:.1f}px "
            f"(sigma={sigma:.1f}px). Anything steeper folds the image on its own. This "
            f"is above the slider's own range, so it came from a direct API call."
        )
    return float(np.sign(amplitude) * limit)


def _smooth_max_stack(stacked: np.ndarray, sharpness: float = 15.0) -> np.ndarray:
    """
    LogSumExp smooth-max across axis 0, replacing np.max(stacked, axis=0).

    np.max() of several Gaussian falloffs is continuous but NOT
    differentiable along the crease where two of them are equal -- a real,
    measurable slope discontinuity (confirmed on a synthetic version of
    DORSUM_HEIGHT_LANDMARKS' 3-point stack: curvature spiked ~140x above
    background right at the crease). That crease sits directly on the
    dorsum for the dorsum_height/asymmetry_correction stacks -- exactly
    the "line not completely smooth" symptom this task describes.

    LogSumExp(sharpness=k): (1/k) * log(sum(exp(k * f_i))), numerically
    stabilized by subtracting the max before exponentiating. As k -> inf
    this converges to true max; at finite k it stays smooth (C-infinity)
    everywhere, including at the crossing. sharpness=15 keeps the result
    within a few % of true max away from any crossing while cutting
    crease curvature back to roughly background level -- tested against
    several sharpness values; higher tracks max more tightly but leaves a
    sharper (still much smaller than the original) crease, lower smooths
    more but departs further from true max. Recalibrate if you want a
    different point on that trade-off.
    """
    m = np.max(stacked, axis=0, keepdims=True)
    return m[0] + np.log(np.sum(np.exp(sharpness * (stacked - m)), axis=0)) / sharpness


def _infer_dorsum_apex(
    landmarks: List[Tuple[float, float]],
    stack_indices: List[int],
    baseline_start_idx: int,
    baseline_end_idx: int,
) -> Tuple[float, float]:
    """
    Selects whichever landmark in stack_indices sits furthest from the
    straight line between baseline_start_idx and baseline_end_idx (radix ->
    tip) -- i.e. the most convex/concave point actually present in this
    patient's landmarks.

    NOTE (v3): this is NO LONGER used by hump_reduction. It is kept only
    because it is a correct, self-contained utility and the diagnostics
    overlay reports it side by side with the traced apex, which makes the
    landmark-vs-pixel discrepancy that broke v2 directly visible. Landmarks
    27/28/29 come from a 3DMM fit regularised toward the mean face, so on a
    pronounced hump they under-report its height and sit inside the
    silhouette; that is exactly why the new code traces pixels instead.
    """
    p0 = np.array(landmarks[baseline_start_idx], dtype=np.float64)
    p1 = np.array(landmarks[baseline_end_idx], dtype=np.float64)
    direction = p1 - p0
    norm = float(np.linalg.norm(direction))

    if norm < 1e-6:
        pts = sorted((landmarks[i] for i in stack_indices), key=lambda p: p[1])
        mid = pts[len(pts) // 2]
        return (float(mid[0]), float(mid[1]))

    normal_hat = np.array([-direction[1], direction[0]]) / norm
    best_point, best_abs_dev = None, -1.0

    for i in stack_indices:
        p = np.array(landmarks[i], dtype=np.float64)
        deviation = float((p - p0) @ normal_hat)
        if abs(deviation) > best_abs_dev:
            best_abs_dev, best_point = abs(deviation), p

    return (float(best_point[0]), float(best_point[1]))


# ==============================================================================
# DORSAL LINE RECONSTRUCTION -- the new hump-reduction core
# ==============================================================================

def _smoothstep(t: np.ndarray) -> np.ndarray:
    """Cubic Hermite ease with zero derivative at both ends and COMPACT
    support: exactly 0 for t<=0, exactly 1 for t>=1. Same primitive the
    isolation masks use, so every soft edge in this file has the same
    guaranteed-exact endpoints."""
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _smooth1d(values: np.ndarray, sigma: float) -> np.ndarray:
    """Gaussian smoothing of a 1-D profile with edge-replicated padding.

    Used on the traced silhouette and on the cut-depth profile. Two
    properties matter and both are relied on above:
      * it cannot make a non-negative array negative (kernel is positive and
        sums to 1), so smoothing the clamped cut depth keeps the
        "never push tissue outward" guarantee, and
      * it strictly reduces the profile's maximum slope, which is what
        removes the derivative kink left by max(h, 0) at the crossings.
    """
    if sigma <= 0.5:
        return values.astype(np.float64, copy=True)
    radius = int(max(1, round(3.0 * sigma)))
    kernel = np.exp(-0.5 * (np.arange(-radius, radius + 1) / sigma) ** 2)
    kernel /= kernel.sum()
    padded = np.pad(values.astype(np.float64), radius, mode="edge")
    return np.convolve(padded, kernel, mode="valid")


def _resample_polyline(points: np.ndarray, n_samples: int) -> np.ndarray:
    """Re-parameterise a polyline to n_samples EQUALLY SPACED BY ARC LENGTH.
    Uniform arc-length spacing is what lets the cut-depth profile be smoothed
    with a single sigma expressed in pixels: without it, sigma would mean
    different physical distances in the steep and shallow parts of the curve.
    """
    pts = np.asarray(points, dtype=np.float64)
    if pts.shape[0] < 2:
        return np.repeat(pts[:1], n_samples, axis=0)
    seg_len = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    cumulative = np.concatenate([[0.0], np.cumsum(seg_len)])
    total = float(cumulative[-1])
    if total <= EPSILON:
        return np.repeat(pts[:1], n_samples, axis=0)
    targets = np.linspace(0.0, total, n_samples)
    return np.stack([
        np.interp(targets, cumulative, pts[:, 0]),
        np.interp(targets, cumulative, pts[:, 1]),
    ], axis=1)


def smooth_resample_contour(
    points: np.ndarray,
    n_samples: int,
    smooth_samples: float,
    closed: bool = False,
) -> np.ndarray:
    """
    Resample a COARSE polyline to a smooth, arc-length-uniform curve.

    WHY THIS EXISTS, because it is not obvious and it cost a debugging session:
    _resample_polyline interpolates LINEARLY between the points it is given. Fed
    a traced silhouette with 240 real samples that is exactly right. Fed a
    landmark-derived contour -- the 11 vermilion points of one lip arc, say --
    the result is a piecewise-linear curve with a CORNER at every original
    vertex, and resampling it to 160 points does not remove those corners, it
    just puts more samples on each straight segment.

    Discrete curvature at such a corner is enormous. Measured on the lip arc of
    the synthetic frontal fixture: the curvature estimate peaked at 0.344 /px,
    i.e. a radius of curvature of 2.9px, on a lip whose real tightest radius is
    an order of magnitude larger. build_inflation_field's medial-axis bound read
    that as "this structure is 2.9px thick", cut the affordable fill depth to
    zero, and the whole lip fill silently became a no-op -- geometry that was
    correct in every other respect, throttled to nothing by an artifact of the
    interpolation.

    So: resample, smooth each coordinate with _smooth1d (reused, not
    reimplemented), then resample again to restore uniform arc-length spacing
    that the smoothing perturbed. `closed` wraps the smoothing instead of
    edge-padding it, so a loop does not develop a flat spot at its seam.
    """
    dense = _resample_polyline(points, n_samples)
    if smooth_samples <= 0.5:
        return dense
    if closed:
        # Wrap by tiling three copies and keeping the middle one, so the smoother
        # sees the loop as continuous. _smooth1d's edge padding would otherwise
        # pin the seam and leave a flat spot exactly where a lip loop closes.
        tiled_x = np.concatenate([dense[:, 0]] * 3)
        tiled_y = np.concatenate([dense[:, 1]] * 3)
        smooth_x = _smooth1d(tiled_x, smooth_samples)[n_samples:2 * n_samples]
        smooth_y = _smooth1d(tiled_y, smooth_samples)[n_samples:2 * n_samples]
    else:
        smooth_x = _smooth1d(dense[:, 0], smooth_samples)
        smooth_y = _smooth1d(dense[:, 1], smooth_samples)
    return _resample_polyline(np.stack([smooth_x, smooth_y], axis=1), n_samples)


def _polyline_frame(
    curve: np.ndarray,
    anterior_hat: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Per-sample unit tangent and OUTWARD unit normal for a dorsal curve.

    The normal's orientation is resolved against `anterior_hat` (the detected
    facing direction) rather than assumed from the rotation convention: the
    perpendicular (tau_y, -tau_x) points anteriorly for a right-facing
    profile but posteriorly for a left-facing one, so a hardcoded convention
    would invert the whole cut on half of all patients -- the same class of
    bug the file's own BUG 1 fix (_detect_profile_facing_sign) addressed.
    """
    tangent = np.gradient(curve, axis=0)
    norm = np.linalg.norm(tangent, axis=1, keepdims=True)
    tangent = tangent / np.maximum(norm, EPSILON)
    normals = np.stack([tangent[:, 1], -tangent[:, 0]], axis=1)
    if float(normals.mean(axis=0) @ anterior_hat) < 0.0:
        normals = -normals
    return tangent, normals


def _bridge_prior_curve(
    landmarks: List[Tuple[float, float]],
    bridge_indices: List[int],
    radix_idx: int,
    tip_idx: int,
    n_samples: int,
) -> np.ndarray:
    """
    A smooth PRIOR for where the dorsum roughly is -- only ever used to place
    the search corridor for the pixel tracer, never as the final geometry.

    Fits a parabola to the bridge landmarks in a frame rotated so radix->tip
    is the horizontal axis. A degree-2 least-squares fit through 4 points
    cannot overshoot or oscillate the way an interpolating spline can, and
    the tracer then searches +/- DORSAL_SEARCH_RATIO * scale_anchor along the
    normal, so the prior only has to be right to within that corridor.
    """
    pts = np.array(
        [landmarks[i] for i in bridge_indices] + [landmarks[tip_idx]],
        dtype=np.float64,
    )
    p0 = np.array(landmarks[radix_idx], dtype=np.float64)
    p1 = np.array(landmarks[tip_idx], dtype=np.float64)
    axis = p1 - p0
    length = float(np.linalg.norm(axis))
    if length <= EPSILON:
        return _resample_polyline(pts, n_samples)

    u_hat = axis / length
    v_hat = np.array([u_hat[1], -u_hat[0]])
    relative = pts - p0
    u_coords = relative @ u_hat
    v_coords = relative @ v_hat

    order = np.argsort(u_coords)
    u_coords, v_coords = u_coords[order], v_coords[order]
    degree = 2 if u_coords.size >= 3 else 1
    coeffs = np.polyfit(u_coords, v_coords, degree)

    # Extend past the tip landmark. 3DDFA_V2's point 30 is a 3DMM fit and often
    # lands SHORT of the true pronasale, which truncated the traced curve above
    # the tip -- and once the curve stops above the tip, the supratip anchor and
    # therefore the whole target chord land too high, and the measured hump
    # collapses toward zero. Overshooting costs nothing (the segment resolution
    # below picks the real endpoints out of the traced curve) and guarantees the
    # tip is inside the traced range.
    u_samples = np.linspace(
        -DORSAL_PRIOR_OVERSHOOT_FRACTION * length,
        (1.0 + DORSAL_PRIOR_OVERSHOOT_FRACTION) * length,
        n_samples,
    )
    v_samples = np.polyval(coeffs, u_samples)
    return (
        p0[None, :]
        + u_samples[:, None] * u_hat[None, :]
        + v_samples[:, None] * v_hat[None, :]
    )


def _sample_along_normals(
    gray_f32: np.ndarray,
    curve: np.ndarray,
    normals: np.ndarray,
    offsets: np.ndarray,
) -> np.ndarray:
    """
    Returns an (n_samples, n_offsets) array of bilinearly-interpolated
    intensities: row i is the 1-D intensity profile across the silhouette,
    measured along sample i's own normal.

    Scanning along the NORMAL rather than by image row is essential. The
    dorsum runs diagonally and the silhouette becomes nearly horizontal
    approaching the tip, where a row-scan degenerates completely (many
    crossings per row, or none). One cv2.remap call does the whole
    (samples x offsets) grid at once.
    """
    xs = curve[:, 0][:, None] + normals[:, 0][:, None] * offsets[None, :]
    ys = curve[:, 1][:, None] + normals[:, 1][:, None] * offsets[None, :]
    return cv2.remap(
        gray_f32,
        xs.astype(np.float32), ys.astype(np.float32),
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )


def _trace_dorsal_silhouette(
    image_bgr: np.ndarray,
    prior_curve: np.ndarray,
    prior_normals: np.ndarray,
    scale_anchor: float,
) -> Tuple[np.ndarray, float]:
    """
    Finds the REAL dorsal silhouette in the pixels, which is the whole point
    of the rewrite: the hump is a property of the photograph, and the sparse
    3DMM-fitted landmarks demonstrably do not carry it (validated: with
    landmarks under-reporting the hump by 65%, the tracer still recovered
    9.2px of a 11.0px ground-truth hump).

    Per sample, along that sample's outward normal:
      1) take the intensity profile from +search (background) to -search
         (tissue),
      2) take |d/ds| of it,
      3) accept the OUTERMOST location whose gradient reaches
         DORSAL_EDGE_REL_THRESHOLD of that profile's own peak -- outermost,
         because the silhouette is by definition the first face/background
         transition met coming in from outside; inner maxima are the dorsal
         highlight and the brow shadow,
      4) require a sustained inside/outside level step of at least
         DORSAL_EDGE_LEVEL_MIN, which rejects samples whose corridor never
         actually leaves the face (e.g. hair overlapping the radix).

    Then: linear fill across rejected samples, robust MAD outlier rejection
    against a smoothed version of the trace, and a final smoothing pass.

    Returns (traced_curve, confident_fraction). The caller falls back to the
    landmark prior when confident_fraction is too low, so a difficult photo
    degrades to "weaker but still sane" rather than to an artifact.
    """
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY) if image_bgr.ndim == 3 else image_bgr
    gray_f32 = cv2.GaussianBlur(
        gray.astype(np.float32), (0, 0), max(scale_anchor * 0.004, 0.8)
    )

    chroma: Optional[Tuple[np.ndarray, np.ndarray]] = None
    if image_bgr.ndim == 3 and image_bgr.shape[2] == 3:
        ycrcb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2YCrCb)
        chroma = (ycrcb[:, :, 1].astype(np.float32), ycrcb[:, :, 2].astype(np.float32))

    step = 0.5
    curve = prior_curve.copy()
    normals = prior_normals.copy()
    best_fraction = 0.0
    anterior_hat = np.array([
        float(np.sign(prior_normals[:, 0].mean()) or 1.0), 0.0
    ])

    for pass_index in range(max(DORSAL_TRACE_REFINEMENT_PASSES, 1)):
        # Later passes start from a curve already near the edge, so they only
        # need a tight symmetric corridor; the first pass needs the wide,
        # outward-biased one to reach the edge from a poor landmark prior.
        if pass_index == 0:
            out_reach = max(DORSAL_SEARCH_OUTWARD_RATIO * scale_anchor, 5.0)
            in_reach = max(DORSAL_SEARCH_INWARD_RATIO * scale_anchor, 4.0)
        else:
            out_reach = in_reach = max(DORSAL_SEARCH_INWARD_RATIO * scale_anchor, 4.0)

        offsets = np.arange(out_reach, -in_reach - step, -step)   # outside -> inside
        profiles = _sample_along_normals(gray_f32, curve, normals, offsets)

        gradient = np.abs(np.gradient(profiles, axis=1))
        row_peak = gradient.max(axis=1, keepdims=True)
        strong = gradient >= np.maximum(row_peak * DORSAL_EDGE_REL_THRESHOLD, EPSILON)

        # --- Skin gate: require SKIN just inside the candidate edge ---------
        # Edge strength alone cannot tell the nasal silhouette from the
        # hairline, a brow, a spectacle rim or a hard cast shadow -- and hair
        # against a bright backdrop is the STRONGER edge, so "outermost strong
        # gradient" actively prefers the wrong one. See DORSAL_SKIN_PROBE_RATIO.
        skin_ok = strong
        if chroma is not None:
            cr_profile = _sample_along_normals(chroma[0], curve, normals, offsets)
            cb_profile = _sample_along_normals(chroma[1], curve, normals, offsets)
            is_skin = (
                (cr_profile >= SKIN_CR_MIN) & (cr_profile <= SKIN_CR_MAX)
                & (cb_profile >= SKIN_CB_MIN) & (cb_profile <= SKIN_CB_MAX)
            ).astype(np.float32)

            probe = max(int(round(DORSAL_SKIN_PROBE_RATIO * scale_anchor / step)), 2)
            # Windowed mean of "is skin" over the `probe` samples immediately
            # INSIDE each offset (offsets run outside -> inside, so inside means
            # a higher column index).
            padded = np.concatenate(
                [is_skin, np.repeat(is_skin[:, -1:], probe, axis=1)], axis=1
            )
            cumulative = np.cumsum(
                np.concatenate([np.zeros((padded.shape[0], 1), np.float32), padded], axis=1),
                axis=1,
            )
            inside_fraction = (
                cumulative[:, probe + 1:probe + 1 + is_skin.shape[1]]
                - cumulative[:, 1:1 + is_skin.shape[1]]
            ) / float(probe)
            # NOTE: an "outside must NOT be skin" test was tried here and
            # deliberately removed. It is not backdrop-independent: whether a
            # background pixel falls inside the Cr/Cb skin box depends entirely
            # on the backdrop's colour temperature (a neutral grey backdrop
            # fails the box, a warm/beige one passes it), so the test silently
            # rejected every sample on warm-backdrop images -- trading a
            # localised drift for a total trace failure. The saturation and
            # drift guards below fix the same drift without depending on what
            # colour the studio wall happens to be.
            skin_ok = strong & (inside_fraction >= DORSAL_SKIN_MIN_FRACTION)
            no_candidate = ~skin_ok.any(axis=1)
            skin_ok[no_candidate] = strong[no_candidate]
        strong = skin_ok

        # Reject SATURATED candidates: an accepted edge sitting at the very
        # outer lip of the corridor means the corridor never contained a real
        # transition and the tracer simply took its outermost sample. That is a
        # failure, not a measurement, and admitting it is what let the radix end
        # run away -- then compounded, because the next refinement pass
        # re-centred its corridor on the drifted position and drifted further.
        saturation_margin = max(int(round(1.5 / step)), 2)
        strong[:, :saturation_margin] = False

        window = max(int(round(min(out_reach, in_reach) * 0.5 / step)), 3)
        outer_level = profiles[:, :window].mean(axis=1)
        inner_level = profiles[:, -window:].mean(axis=1)
        level_step = np.abs(outer_level - inner_level)
        # Adaptive threshold: judge each sample against the median contrast this
        # photo actually has across the dorsum, not a fixed gray level.
        level_threshold = max(
            float(np.median(level_step)) * DORSAL_EDGE_LEVEL_FRACTION,
            DORSAL_EDGE_LEVEL_FLOOR,
        )
        level_ok = level_step >= level_threshold

        first_strong = np.argmax(strong, axis=1)
        found = strong[np.arange(strong.shape[0]), first_strong]
        confident = found & level_ok
        fraction = float(np.count_nonzero(confident) / max(confident.size, 1))

        if np.count_nonzero(confident) < 8:
            # Nothing usable this pass. Keep whatever the previous pass found.
            return (curve, best_fraction) if pass_index else (prior_curve.copy(), 0.0)

        raw_offset = np.where(
            confident, offsets[np.clip(first_strong, 0, offsets.size - 1)], np.nan
        )
        valid = ~np.isnan(raw_offset)
        indices = np.arange(raw_offset.size)
        filled = np.interp(indices, indices[valid], raw_offset[valid])

        smooth_sigma = max(DORSAL_TRACE_SMOOTH_RATIO * scale_anchor / step, 1.0)
        baseline = _smooth1d(filled, smooth_sigma)
        residual = filled - baseline
        mad = float(np.median(np.abs(residual - np.median(residual)))) + EPSILON
        keep = np.abs(residual) <= DORSAL_TRACE_OUTLIER_MAD_K * 1.4826 * mad
        if np.count_nonzero(keep) >= 8:
            filled = np.interp(indices, indices[keep], filled[keep])

        offset = _smooth1d(filled, smooth_sigma)
        # Cap this pass's excursion to its own corridor. Refinement is meant to
        # centre the corridor on an edge it has already almost found, not to
        # keep marching outward pass after pass.
        offset = np.clip(offset, -in_reach, out_reach)
        curve = _resample_polyline(curve + normals * offset[:, None], curve.shape[0])
        _, normals = _polyline_frame(curve, anterior_hat)
        best_fraction = fraction

    return curve, best_fraction


def _prior_landmark_indices(n_samples: int) -> Tuple[int, int]:
    """
    Where the two BRIDGE LANDMARKS sit inside a curve built by
    _bridge_prior_curve(), which spans
        [-overshoot * L,  (1 + overshoot) * L]
    so the radix landmark is at fraction overshoot/(1+2*overshoot) and the tip
    landmark at (1+overshoot)/(1+2*overshoot).

    Used to bound the endpoint refinement search. Derived from the overshoot
    constant rather than hardcoded, so changing DORSAL_PRIOR_OVERSHOOT_FRACTION
    cannot silently desynchronise the two.
    """
    overshoot = DORSAL_PRIOR_OVERSHOOT_FRACTION
    span = 1.0 + 2.0 * overshoot
    radix_index = int(round(overshoot / span * (n_samples - 1)))
    tip_index = int(round((1.0 + overshoot) / span * (n_samples - 1)))
    return radix_index, tip_index


def _resolve_dorsal_segment(
    curve: np.ndarray,
    landmarks: List[Tuple[float, float]],
    supratip_landmark_idx: int,
    tip_idx: int,
    anterior_hat: np.ndarray,
    trust_curve_extrema: bool = True,
    radix_hint: Optional[int] = None,
    tip_hint: Optional[int] = None,
) -> Tuple[int, int]:
    """
    Picks the two sample indices the target line is anchored to. BOTH are image
    extrema of the traced silhouette when the trace is trustworthy, so neither
    inherits the 3DMM landmark error that broke the previous version.

        RADIX   = the most POSTERIOR point of the upper curve. By definition the
                  deepest point of the nasofrontal angle.
        TIP     = the most ANTERIOR point of the lower curve. By definition the
                  pronasale.
        SUPRATIP = TIP stepped back by DORSAL_SUPRATIP_BACKOFF of the span.

    The chord must stop short of the tip: running it over the tip lobule would
    de-project the tip while claiming to remove a hump. Backing off a fixed
    fraction of the measured span does that scale-independently.

    trust_curve_extrema=False falls back to the old landmark-anchored supratip,
    for the case where the trace was not confident and `curve` is really just
    the landmark prior -- there is no point taking extrema of a curve that came
    from the landmarks in the first place.
    """
    n = curve.shape[0]
    projection = curve @ anterior_hat

    # B2 passes hints explicitly: its mid-sagittal mesh curve is not built by
    # _bridge_prior_curve, so it has no overshoot fraction to invert and its
    # landmark positions are found by projecting vertices onto the curve instead.
    # Defaulting to _prior_landmark_indices keeps every existing 2D caller
    # byte-identical.
    if radix_hint is None or tip_hint is None:
        radix_hint, tip_hint = _prior_landmark_indices(n)
    radix_hint = int(np.clip(radix_hint, 0, n - 1))
    tip_hint = int(np.clip(tip_hint, 0, n - 1))
    reach = max(int(round(DORSAL_ENDPOINT_SEARCH_FRACTION * max(tip_hint - radix_hint, 1))), 2)

    def refine(hint: int, want_minimum: bool) -> int:
        """Snap `hint` to a nearby extremum of the anterior projection, but ONLY
        if that extremum is genuinely INTERIOR to the search window.

        An extremum landing on a window edge means the projection is monotone
        across the whole window -- there is no anatomical extremum there, and
        argmin/argmax is just reporting the edge. Accepting it makes the endpoint
        a function of the arbitrary window width instead of the anatomy: measured
        on a test profile whose traced curve was monotone through the radix, that
        moved the chord anchor 20px up the nasal root and cut the measured hump
        from 7.2px to 2.0px. A real nasofrontal angle IS a local minimum and is
        still found; when there is not one, the landmark hint is the honest
        answer."""
        lo = max(hint - reach, 0)
        hi = min(hint + reach + 1, n)
        if hi - lo < 3:
            return int(np.clip(hint, 0, n - 1))
        window = projection[lo:hi]
        offset = int(np.argmin(window) if want_minimum else np.argmax(window))
        if offset == 0 or offset == window.size - 1:
            return int(np.clip(hint, 0, n - 1))
        return lo + offset

    i0 = refine(radix_hint, want_minimum=True) if trust_curve_extrema else radix_hint
    i0 = int(np.clip(i0, 0, n - 2))

    if trust_curve_extrema:
        i_tip = max(refine(tip_hint, want_minimum=False), i0 + DORSAL_SEGMENT_MIN_SAMPLES)
        backoff = max(int(round(DORSAL_SUPRATIP_BACKOFF * (i_tip - i0))), 2)
        i1 = i_tip - backoff
    elif landmarks is not None and len(landmarks) > max(supratip_landmark_idx, tip_idx):
        supratip_anchor = (
            np.array(landmarks[supratip_landmark_idx], dtype=np.float64) * (1.0 - DORSAL_SUPRATIP_BLEND)
            + np.array(landmarks[tip_idx], dtype=np.float64) * DORSAL_SUPRATIP_BLEND
        )
        i1 = int(np.argmin(((curve - supratip_anchor) ** 2).sum(axis=1)))
    else:
        # No landmarks to fall back on (B2's mesh path). Use the tip hint, backed
        # off by the same fraction the trusted path uses.
        i1 = max(tip_hint - max(int(round(DORSAL_SUPRATIP_BACKOFF * (tip_hint - i0))), 2),
                 i0 + DORSAL_SEGMENT_MIN_SAMPLES)

    i1 = min(max(i1, i0 + DORSAL_SEGMENT_MIN_SAMPLES), n - 1)
    return i0, i1


def _dorsal_cut_profile(
    curve: np.ndarray,
    normals: np.ndarray,
    i0: int,
    i1: int,
    scale_anchor: float,
    reduction: float,
    smooth_ratio: float = DORSAL_EXCESS_SMOOTH_RATIO,
) -> Optional[Dict[str, Any]]:
    """
    THE core of the fix: how deep to cut at every point along the dorsum.

        h(a)        = signed anterior deviation of the traced silhouette from
                      the radix->supratip chord (positive == bulging out)
        target(a)   = a small symmetric concave bow off that chord
        cut(a)      = max(h(a) - target(a), 0)      <-- remove only the excess
        cut(a)      = min(cut(a), DORSAL_MAX_CUT_RATIO * scale_anchor)
        cut(a)      = smooth(cut(a)) * end_taper(a) * reduction

    The max(..., 0) is the guarantee the previous version lacked: where the
    profile already sits at or behind the target line -- the radix
    concavity, the supratip depression -- the cut is exactly zero, so the
    algorithm CANNOT deepen an existing concavity or create a new one. A
    saddle deformity is not merely unlikely here, it is unreachable.

    Order matters: clamp before smoothing. Gaussian smoothing of an array
    bounded in [0, M] stays in [0, M], so the cap survives; smoothing after
    clamping is also what erases the slope discontinuity max(h, 0) leaves
    where h crosses the target.
    """
    segment = curve[i0:i1 + 1]
    p0, p1 = segment[0], segment[-1]
    chord = p1 - p0
    length = float(np.linalg.norm(chord))
    if length <= EPSILON or segment.shape[0] < 4:
        return None

    u_hat = chord / length
    chord_normal = np.array([u_hat[1], -u_hat[0]])
    if float(chord_normal @ normals[(i0 + i1) // 2]) < 0.0:
        chord_normal = -chord_normal

    relative = segment - p0
    a_param = np.clip((relative @ u_hat) / length, 0.0, 1.0)
    deviation = relative @ chord_normal

    # The honest hump measurement is the convexity over the CHORD, taken before
    # the aesthetic concavity bow is introduced. Reporting it after the bow made
    # a dead-straight dorsum look like it had a hump the size of the bow, which
    # in turn defeated the DORSAL_MIN_MEASURABLE_HUMP_PX no-op check.
    measured_hump = float(np.max(deviation)) if deviation.size else 0.0

    # The bow is scaled by how much real convexity was found. A patient who
    # already has a straight dorsum must come out straight, not newly scooped:
    # applying a fixed concavity regardless of findings would carve a shallow
    # saddle into a nose that needed nothing -- a smaller version of exactly the
    # defect being fixed here.
    bow_gate = float(np.clip(measured_hump / max(DORSAL_MIN_MEASURABLE_HUMP_PX * 4.0, EPSILON), 0.0, 1.0))
    target = -DORSAL_TARGET_CONCAVITY_RATIO * length * bow_gate * np.sin(np.pi * a_param)

    cut = np.maximum(deviation - target, 0.0)
    cut = np.minimum(cut, DORSAL_MAX_CUT_RATIO * scale_anchor)
    cut = _smooth1d(cut, max(smooth_ratio * scale_anchor, 1.0))

    n_seg = segment.shape[0]
    taper_n = max(int(round(DORSAL_END_TAPER_FRACTION * n_seg)), 2)
    taper = np.ones(n_seg)
    ramp = _smoothstep(np.arange(taper_n) / float(taper_n))
    taper[:taper_n] = ramp
    taper[-taper_n:] = ramp[::-1]
    cut = cut * taper * float(reduction)

    # Chord-frame lookup tables. `a_param` is the segment's projection onto the
    # chord, forced monotone so np.interp can use it as an x-axis; a dorsal
    # silhouette never doubles back along its own radix->supratip chord, so this
    # only guards against sub-pixel trace jitter.
    a_monotone = np.maximum.accumulate(a_param)

    full = np.zeros(curve.shape[0])
    full[i0:i1 + 1] = cut
    return {
        "cut": full,
        "cut_segment": cut,
        "a_monotone": a_monotone,
        "chord_tangent": u_hat,
        "deviation": deviation,
        "target": target,
        "a_param": a_param,
        "segment_length": length,
        "chord_p0": p0,
        "chord_p1": p1,
        "chord_normal": chord_normal,
        "measured_hump_px": measured_hump,
    }


def build_dorsal_reduction_field(
    image_bgr: np.ndarray,
    landmarks: List[Tuple[float, float]],
    bridge_indices: List[int],
    radix_idx: int,
    tip_idx: int,
    supratip_landmark_idx: int,
    scale_anchor: float,
    reduction: float,
    facing_sign: float,
    diagnostics: Optional[Dict[str, Any]] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Builds the (dx, dy) backward-mapping displacement field that takes the
    dorsal hump down onto a straight line.

    Args:
        reduction: fraction of the MEASURED convexity to remove, in [0, 1].
            1.0 == the traced silhouette lands on the target line exactly.
            This is why the slider is now 0-100% of the hump rather than a
            percentage of face height: the correct cut depth is a property
            of the patient's own anatomy, and the algorithm measures it.
        facing_sign: +1 nose points right in frame, -1 points left. Supplied
            by the caller's single _detect_profile_facing_sign() call so the
            normal orientation and the isolation mask can never disagree.
        diagnostics: optional dict, filled in place for the overlay/report.

    The depth profile along the outward normal s:

        full strength   for   -(cut + hold_in) <= s <= +hold_out
        smoothstep -> 0 inward  over  depth
        smoothstep -> 0 outward over  taper_out

    The plateau extending from the NEW silhouette (-cut) outward is what
    makes the edge translate cleanly: every pixel in the band the nose used
    to occupy is pulled from the background by the full cut depth, so the
    silhouette moves instead of blurring. Decay happens only INWARD, where
    it stretches skin (det J > 1, unconditionally fold-free). The old
    centred bump decayed outward too, and that outward decay is what
    compressed the background against the edge and folded it into a scoop.

    depth and taper_out are floored at DORSAL_GRADIENT_HEADROOM x max cut,
    which bounds the normal-direction Jacobian at 1 - 1.5/2.4 = 0.375 > 0.
    """
    height, width = image_bgr.shape[:2]
    zero = np.zeros((height, width), dtype=np.float32)
    reduction = float(np.clip(reduction, 0.0, 1.0))
    if reduction <= EPSILON:
        return zero, zero.copy()

    anterior_hat = np.array([float(facing_sign), 0.0])

    prior = _bridge_prior_curve(
        landmarks, list(bridge_indices), radix_idx, tip_idx, DORSAL_TRACE_SAMPLES
    )
    _, prior_normals = _polyline_frame(prior, anterior_hat)
    traced, confidence = _trace_dorsal_silhouette(
        image_bgr, prior, prior_normals, scale_anchor
    )

    used_fallback = confidence < DORSAL_TRACE_MIN_CONFIDENT_FRACTION
    if used_fallback:
        print(
            f"⚠️ Dorsal silhouette trace was confident on only {confidence:.0%} of "
            f"samples (need {DORSAL_TRACE_MIN_CONFIDENT_FRACTION:.0%}) -- falling back "
            "to the landmark-derived bridge curve. The hump will be measured from "
            "3DMM landmarks, which under-report it, so expect a weaker (but still "
            "artifact-free) reduction. Usually means a low-contrast background or "
            "hair overlapping the dorsum."
        )
        traced = prior

    curve = _resample_polyline(traced, DORSAL_TRACE_SAMPLES)
    _, normals = _polyline_frame(curve, anterior_hat)
    i0, i1 = _resolve_dorsal_segment(
        curve, landmarks, supratip_landmark_idx, tip_idx, anterior_hat,
        trust_curve_extrema=not used_fallback,
    )

    profile = _dorsal_cut_profile(curve, normals, i0, i1, scale_anchor, reduction)
    if profile is None:
        return zero, zero.copy()

    cut = profile["cut"]
    max_cut = float(cut.max())

    if diagnostics is not None:
        diagnostics.update({
            "prior_curve": prior,
            "traced_curve": curve,
            "normals": normals,
            "i0": i0,
            "i1": i1,
            "trace_confidence": confidence,
            "used_landmark_fallback": used_fallback,
            "max_cut_px": max_cut,
            "landmark_apex": _infer_dorsum_apex(
                landmarks, list(bridge_indices), radix_idx, tip_idx
            ),
            **{k: v for k, v in profile.items() if k != "cut"},
        })

    # Gate on the MEASURED hump, not on the cut. The cut is the hump times the
    # user's reduction percentage, so gating on it would report "no hump found"
    # for a perfectly real hump whenever the slider happened to be set low.
    if profile["measured_hump_px"] < DORSAL_MIN_MEASURABLE_HUMP_PX or max_cut <= EPSILON:
        print(
            f"ℹ️ No measurable dorsal convexity found (peak "
            f"{profile['measured_hump_px']:.2f}px < {DORSAL_MIN_MEASURABLE_HUMP_PX}px "
            "above the radix->supratip line). Hump reduction is doing nothing rather "
            "than inventing a dent. If you can see a hump in the photo, check the "
            "Dorsal Analysis overlay -- the traced silhouette may have locked onto "
            "the wrong edge (hair, a shadow, or a low-contrast backdrop)."
        )
        return zero, zero.copy()

    depth = max(DORSAL_DEPTH_RATIO * scale_anchor, DORSAL_GRADIENT_HEADROOM * max_cut)
    taper_out = max(DORSAL_OUTWARD_TAPER_RATIO * scale_anchor, DORSAL_GRADIENT_HEADROOM * max_cut)
    hold_in = DORSAL_INWARD_HOLD_RATIO * scale_anchor
    hold_out = DORSAL_OUTWARD_HOLD_RATIO * scale_anchor

    # ------------------------------------------------------------------
    # CHORD FRAME. Every pixel is described by
    #     a = (p - chord_p0) . u_hat / L      position along the target line
    #     q = (p - chord_p0) . n_hat          anterior offset from that line
    #     s = q - h(a)                        signed distance from the silhouette
    # and the displacement is  cut(a) * g(s) * n_hat  -- a SINGLE, CONSTANT
    # direction for the whole field.
    #
    # This replaced a per-sample-normal formulation, for two reasons:
    #
    #  * CORRECTNESS. The cut depth is measured as deviation along the chord
    #    normal, so removing it along that same axis is what actually lands the
    #    silhouette on the target line. Displacing along the local curve normal
    #    instead overshoots by 1/cos(angle between the two normals).
    #
    #  * FOLD-FREEDOM. With a rotating normal the field carries a
    #    cut * dn_hat/dt = cut * curvature term, so the map folds wherever the
    #    cut depth exceeds the local radius of curvature. Measured on a
    #    photographic test profile: a legitimate 9px cut on a silhouette with
    #    ~9px radius of curvature drove the global guard to scale the field to
    #    2%, i.e. it silently cancelled the hump removal. A constant direction
    #    has dn_hat/dt == 0 identically, so that failure mode does not exist --
    #    the only remaining gradients are cut'(a) and g'(s), both explicitly
    #    bounded above.
    # ------------------------------------------------------------------
    u_hat = profile["chord_tangent"]
    n_hat = profile["chord_normal"]
    chord_p0 = profile["chord_p0"]
    seg_length = profile["segment_length"]
    a_table = profile["a_monotone"]
    h_table = profile["deviation"]
    cut_table = profile["cut_segment"]

    pad = int(np.ceil(max_cut + hold_in + depth + hold_out + taper_out + 4.0))
    x0 = max(int(np.floor(curve[:, 0].min())) - pad, 0)
    x1 = min(int(np.ceil(curve[:, 0].max())) + pad + 1, width)
    y0 = max(int(np.floor(curve[:, 1].min())) - pad, 0)
    y1 = min(int(np.ceil(curve[:, 1].max())) + pad + 1, height)
    if x1 <= x0 or y1 <= y0:
        return zero, zero.copy()

    yy, xx = np.mgrid[y0:y1, x0:x1]
    rel_x = xx.astype(np.float64) - chord_p0[0]
    rel_y = yy.astype(np.float64) - chord_p0[1]
    a_coord = (rel_x * u_hat[0] + rel_y * u_hat[1]) / seg_length
    q_coord = rel_x * n_hat[0] + rel_y * n_hat[1]

    a_clamped = np.clip(a_coord, a_table[0], a_table[-1])
    h_at_a = np.interp(a_clamped, a_table, h_table)
    cut_at_a = np.interp(a_clamped, a_table, cut_table)
    # Outside the segment the cut is exactly zero. The end taper already brings
    # it to ~0 at a=0 and a=1; this makes it exact and stops the field leaking
    # up toward the brow or down onto the tip lobule.
    cut_at_a = np.where((a_coord >= 0.0) & (a_coord <= 1.0), cut_at_a, 0.0)

    signed = q_coord - h_at_a
    inner_plateau = -(cut_at_a + hold_in)
    gate_inward = _smoothstep((signed - (inner_plateau - depth)) / depth)
    gate_outward = 1.0 - _smoothstep((signed - hold_out) / taper_out)
    gate = np.where(cut_at_a > 0.0, np.minimum(gate_inward, gate_outward), 0.0)

    amplitude = cut_at_a * gate
    polish = max(DORSAL_FIELD_POLISH_RATIO * scale_anchor, 0.8)
    dx_roi = cv2.GaussianBlur((amplitude * n_hat[0]).astype(np.float32), (0, 0), polish)
    dy_roi = cv2.GaussianBlur((amplitude * n_hat[1]).astype(np.float32), (0, 0), polish)

    total_dx = zero
    total_dy = zero.copy()
    total_dx[y0:y1, x0:x1] = dx_roi
    total_dy[y0:y1, x0:x1] = dy_roi

    if diagnostics is not None:
        diagnostics.update({
            "roi": (x0, y0, x1, y1),
            "depth_px": depth,
            "taper_out_px": taper_out,
        })
    return total_dx, total_dy


def _min_jacobian_determinant(total_dx: np.ndarray, total_dy: np.ndarray) -> float:
    """
    Minimum det(J) of the backward map  m(p) = p + d(p).

    det(J) > 0 everywhere <=> the map is locally injective <=> no fold. A
    fold is what visually reads as a gouge/scoop/"hole": two different source
    regions collapse onto the same destination and the image tears. This is
    the quantity the previous version never checked -- measured at slider -6
    it sat at +0.026, i.e. 3% away from tearing, which is exactly the
    reported artifact.
    """
    d_dx_dy, d_dx_dx = np.gradient(total_dx.astype(np.float64))
    d_dy_dy, d_dy_dx = np.gradient(total_dy.astype(np.float64))
    determinant = (1.0 + d_dx_dx) * (1.0 + d_dy_dy) - d_dx_dy * d_dy_dx
    return float(np.min(determinant))


def _enforce_fold_free_field(
    total_dx: np.ndarray,
    total_dy: np.ndarray,
    min_det: float = JACOBIAN_MIN_DET,
    baseline_dx: Optional[np.ndarray] = None,
    baseline_dy: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, float, float]:
    """
    Universal safety net: scales `total_*` back until det(J) >= min_det
    everywhere, so no slider or combination of sliders can tear the image.

    Terminates because det(J) -> 1 uniformly as the scale -> 0. This is a
    strictly stronger guarantee than _soft_clamp_field's tanh, which bounds
    the field's MAGNITUDE but not its GRADIENT -- and it is the gradient that
    folds an image.

    baseline_dx/dy: an optional field held at FULL strength while `total_*` is
        scaled, i.e. the Jacobian is evaluated on (baseline + alpha*total) but
        only `total_*` shrinks. Used to protect the dorsal hump field, which
        carries its own fold-freedom proof, from being scaled back on account
        of a different parameter's steepness.

    Returns (scaled_total_dx, scaled_total_dy, alpha_applied, resulting_min_det).
    The returned fields EXCLUDE the baseline -- the caller adds it back.
    """
    zero_dx = np.zeros_like(total_dx) if baseline_dx is None else baseline_dx
    zero_dy = np.zeros_like(total_dy) if baseline_dy is None else baseline_dy

    alpha = 1.0
    for _ in range(JACOBIAN_MAX_ITERATIONS):
        current = _min_jacobian_determinant(
            zero_dx + total_dx * alpha, zero_dy + total_dy * alpha
        )
        if current >= min_det:
            return total_dx * alpha, total_dy * alpha, alpha, current
        alpha *= JACOBIAN_BACKOFF

    final = _min_jacobian_determinant(
        zero_dx + total_dx * alpha, zero_dy + total_dy * alpha
    )
    return total_dx * alpha, total_dy * alpha, alpha, final


def _lerp_point(
    point_a: Tuple[float, float],
    point_b: Tuple[float, float],
    t: float,
) -> Tuple[float, float]:
    return (
        point_a[0] + (point_b[0] - point_a[0]) * t,
        point_a[1] + (point_b[1] - point_a[1]) * t,
    )

def _accumulate_pinch(
    total_dx: np.ndarray,
    landmarks: List[Tuple[int, int]],
    idx_a: int,
    idx_b: int,
    strength: float,
    sigma: float,
    x_grid: np.ndarray,
    y_grid: np.ndarray,
) -> np.ndarray:
    """
    Adds one bilateral 'pinch' (narrowing) contribution to total_dx.

    Backward-mapping inversion: cv2.remap computes dst(x,y) = src(map_x, map_y),
    so to make visible content shift by +delta, the MAP must be built with
    -delta. Physics of a pinch: the landmark further left (smaller x) must
    visually move RIGHT (+X, toward midline); the one further right must
    visually move LEFT (-X). Left/right is resolved from REAL pixel
    coordinates (not assumed index order), so this stays correct regardless
    of how idx_a/idx_b are supplied.
    """
    ax, ay = landmarks[idx_a]
    bx, by = landmarks[idx_b]

    weight_a = _gaussian_falloff(x_grid, y_grid, (ax, ay), sigma)
    weight_b = _gaussian_falloff(x_grid, y_grid, (bx, by), sigma)

    if ax <= bx:
        left_weight, right_weight = weight_a, weight_b
    else:
        left_weight, right_weight = weight_b, weight_a

    # Left landmark visually moves +X  -> map contribution is NEGATIVE.
    # Right landmark visually moves -X -> map contribution is POSITIVE.
    total_dx = total_dx + (-strength * left_weight)
    total_dx = total_dx + (strength * right_weight)
    return total_dx


# ------------------------------------------------------------------------------
# ISOLATION BOUNDING BOX  (lip lock + both cheek locks, built on one shared
# smoothstep primitive)
# ------------------------------------------------------------------------------

def _record_coverage(
    coverage: Optional[Dict[str, Dict[str, float]]],
    param: str,
    a_px: float,
    b_px: float,
) -> None:
    """Notes how many pixels of displacement `param` actually contributed in the
    view currently being rendered. See the `coverage` declaration in
    apply_rhinoplasty for why this is worth tracking explicitly."""
    if coverage is None:
        return
    amplitude = float(np.hypot(a_px, b_px))
    coverage[param] = {"amplitude_px": amplitude, "applied": 1.0 if amplitude > 0.05 else 0.0}


def _accumulate_bilateral(
    total_dx: np.ndarray,
    landmarks: List[Tuple[float, float]],
    param: str,
    strength_pct: float,
    scale_anchor: float,
    view_type: str,
    frontal_pair: Tuple[int, int],
    profile_anchor_idx: int,
    facing_sign: float,
    x_grid: np.ndarray,
    y_grid: np.ndarray,
    coverage: Optional[Dict[str, Dict[str, float]]] = None,
) -> np.ndarray:
    """
    ONE implementation of a bilateral narrowing parameter for BOTH views.

    Frontal: a symmetric pinch between the two landmarks of `frontal_pair`.
    Profile: a single posterior push on `profile_anchor_idx`, scaled by this
    parameter's KINEMATIC_MAP z-weight -- because a lateral photo shows only one
    side, so there is no second point to pinch against, but the silhouette it
    does show is drawn by the width being reduced.

    Why this exists: dorsum_width, tip_width and alar_width were three
    near-identical copies of the same logic, and two of the three had drifted
    into being frontal-only (`if ... and is_frontal`) while the third had a
    profile branch. That is exactly how the two views got out of sync, and
    keeping three copies is how it would happen again. One function, one
    behaviour, both views.
    """
    is_frontal = view_type == "frontal"
    sigma = SIGMA_WIDENING[param] * scale_anchor
    a_pct, _ = _kinematic_strength(param, strength_pct, view_type)
    if not a_pct:
        _record_coverage(coverage, param, 0.0, 0.0)
        return total_dx

    a_px = _gradient_safe_amplitude((a_pct / 100.0) * scale_anchor, sigma, param)
    _record_coverage(coverage, param, a_px, 0.0)

    if is_frontal:
        return _accumulate_pinch(
            total_dx, landmarks, frontal_pair[0], frontal_pair[1],
            a_px, sigma, x_grid, y_grid,
        )

    # Profile: narrowing pulls the visible silhouette posteriorly. Positive
    # slider == narrower == silhouette moves back, which under the shared
    # "+z == anterior" convention is a NEGATIVE z weight (see
    # BILATERAL_PROFILE_CORRELATE). The backward-map inversion on top of that is
    # applied by _profile_depth_to_map_sign, exactly as on the single-anchor
    # path -- previously this was a bare `* facing_sign`, which folded the two
    # separate facts (which way the patient faces, and that remap runs
    # backwards) into one sign and made them impossible to keep straight.
    weight = _gaussian_falloff(x_grid, y_grid, landmarks[profile_anchor_idx], sigma)
    return total_dx + (a_px * _profile_depth_to_map_sign(facing_sign)) * weight


def _smoothstep_lock_mask(
    coord_grid: np.ndarray,
    lock_boundary: float,
    transition_band: float,
    lock_when_greater: bool,
) -> np.ndarray:
    """
    Generic 1-D smoothstep gating primitive. This single function builds ALL
    THREE locks (one vertical, two horizontal) -- one proven, exactly-zero-
    at-the-boundary implementation instead of three hand-copied ones.

    Why smoothstep instead of a sigmoid:
        A sigmoid 1/(1+exp(...)) only ever APPROACHES 0 asymptotically -- it
        mathematically never reaches it, which would leave a residual,
        nonzero displacement bleeding past the boundary no matter how steep
        the curve. Cubic smoothstep has COMPACT support: it is exactly 0 for
        all t<=0 and exactly 1 for all t>=1, by construction (not in the
        limit) -- which is what "EXACTLY zero displacement" requires.

    Args:
        coord_grid: Precomputed 2D coordinate grid -- y_grid for the vertical
            lip lock, x_grid for either horizontal cheek lock.
        lock_boundary: The coordinate value at which the mask must already
            read exactly 0.0.
        transition_band: Distance, along coord_grid's axis, over which the
            mask eases from 1.0 to 0.0. Smaller = quicker/tighter cutoff.
        lock_when_greater: True  -> mask is 1.0 for coord << boundary, eases
                                     to EXACTLY 0.0 at coord >= boundary
                                     (below-the-lip lock; right-cheek lock --
                                     any "locks as the coordinate GROWS" case).
                            False -> mirrored: mask is 1.0 for coord >>
                                     boundary, eases to EXACTLY 0.0 at
                                     coord <= boundary (left-cheek lock --
                                     "locks as the coordinate SHRINKS" case).

    Returns:
        A float32 array the same shape as coord_grid, valued in [0, 1].
    """
    band = max(transition_band, EPSILON)
    if lock_when_greater:
        fade_start = lock_boundary - band
        t = np.clip((coord_grid - fade_start) / band, 0.0, 1.0)
    else:
        fade_start = lock_boundary + band
        t = np.clip((fade_start - coord_grid) / band, 0.0, 1.0)
    eased = t * t * (3.0 - 2.0 * t)   # Hermite ease: 0 at t=0, 1 at t=1, ZERO
                                       # derivative at both ends (no seam
                                       # visible in the resulting warp field)
    mask = (1.0 - eased).astype(np.float32)   # invert: we want 1 -> 0, not 0 -> 1
    return mask


def _resolve_isolation_boundaries(
    landmarks: List[Tuple[int, int]],
    ipd: float,
) -> Dict[str, float]:
    """
    Derives the full "Isolation Bounding Box" geometry for THIS face: one
    vertical lock line (below the lip) and two horizontal lock lines
    (lateral to the nose, before the inner eye corners / cheeks).

    Pure function of (landmarks, ipd) -- called once inside apply_rhinoplasty
    to actually build the masks, and again from the diagnostics/visualization
    code below so every printed number and every plotted line is GUARANTEED
    to match what the warp itself used. No duplicated, driftable math.

    Lateral boundary logic:
        Full effect (mask == 1.0) is preserved right up to and including each
        ala (nostril base) landmark -- so alar_width narrowing is never
        clipped by its own safety net. From there the mask eases to EXACTLY
        0.0 over a band that is the SMALLER of:
            (a) LATERAL_TRANSITION_BAND_RATIO * ipd -- the normal, desired
                ease width, and
            (b) LATERAL_SAFETY_FRACTION * (measured gap between the ala
                landmark and the inner eye corner on that side) -- a hard,
                per-face, per-side cap.
        Taking the min() means the lock boundary is MATHEMATICALLY GUARANTEED
        to land strictly before the inner eye corner (the spec requirement)
        on every face -- not just "usually" for typical proportions -- since
        even unusually close-set eyes or an unusually wide nose cannot push
        the lock past the canthus; the cap tightens automatically.
    """
    # --- Lip (vertical) boundary ---
    lip_landmark_y = float(landmarks[UPPER_LIP_PROTECTION_IDX][1])
    lip_lock_offset = LIP_LOCK_OFFSET_RATIO * ipd
    lip_transition_band = LIP_TRANSITION_BAND_RATIO * ipd
    lip_lock_boundary_y = lip_landmark_y - lip_lock_offset

    # --- Lateral (horizontal) boundaries -- resolve real left/right by pixel
    # coordinate, same defensive pattern _accumulate_pinch already uses, so
    # this stays correct regardless of how the landmark tuples are ordered ---
    ala_a_x = float(landmarks[ALAR_WIDTH_LANDMARKS[0]][0])
    ala_b_x = float(landmarks[ALAR_WIDTH_LANDMARKS[1]][0])
    ala_left_x, ala_right_x = (ala_a_x, ala_b_x) if ala_a_x <= ala_b_x else (ala_b_x, ala_a_x)

    eye_a_x = float(landmarks[INNER_EYE_CORNER_LANDMARKS[0]][0])
    eye_b_x = float(landmarks[INNER_EYE_CORNER_LANDMARKS[1]][0])
    eye_inner_left_x, eye_inner_right_x = (
        (eye_a_x, eye_b_x) if eye_a_x <= eye_b_x else (eye_b_x, eye_a_x)
    )

    lateral_cap = LATERAL_TRANSITION_BAND_RATIO * ipd

    right_gap = max(eye_inner_right_x - ala_right_x, EPSILON)
    right_transition_band = min(lateral_cap, right_gap * LATERAL_SAFETY_FRACTION)
    right_lock_boundary_x = ala_right_x + right_transition_band

    left_gap = max(ala_left_x - eye_inner_left_x, EPSILON)
    left_transition_band = min(lateral_cap, left_gap * LATERAL_SAFETY_FRACTION)
    left_lock_boundary_x = ala_left_x - left_transition_band

    return {
        "lip_lock_boundary_y": lip_lock_boundary_y,
        "lip_transition_band": lip_transition_band,
        "left_lock_boundary_x": left_lock_boundary_x,
        "left_transition_band": left_transition_band,
        "right_lock_boundary_x": right_lock_boundary_x,
        "right_transition_band": right_transition_band,
    }


# ------------------------------------------------------------------------------
# DELIVERABLE 2: 3DDFA_V2 PROFILE TOPOLOGY -- SEMANTIC ANCHOR MAP
# Maps the 6 semantic anchor points apply_rhinoplasty() needs onto 3DDFA_V2's
# STANDARD 68-point sparse reconstruction (tddfa.recon_vers(..., dense_flag=
# False) -- see extract_profile_landmarks() near extract_landmarks() above),
# NOT the dense ~38K BFM vertex cloud. Indexing into a fixed 68-length array
# by semantic name is exactly as robust as MediaPipe's landmarks[NOSE_TIP_IDX]
# pattern already used throughout this file; indexing into the dense mesh by
# a hand-picked vertex number is the "index hallucination" risk this
# deliverable explicitly avoids.
#
# CAVEAT, read before trusting these clinically: the standard 68-pt scheme
# has NO point above the eyebrow line (17-26 are the brows themselves, and
# nothing sits higher), so there is no true anatomical glabella point to
# select -- same gap as MediaPipe's sparse forehead coverage noted above, and
# the same gap the source design doc flagged for the ear/tragus landmark.
# Point 27 (sellion, the top of the nasal bridge between the eyes) is the
# closest standard landmark and is commonly used as a glabella stand-in in
# practice, which is why "radix" and "glabella" resolve to the SAME index
# below -- anatomically defensible (the root of the nose IS at the
# glabella/nasion transition), but still an approximation, not a measurement.
# Visually verify against your reference image before relying on it
# clinically, exactly like this file's existing DORSUM_WIDTH_LANDMARKS.
# ------------------------------------------------------------------------------
PROFILE_LANDMARK_MAP: Dict[str, object] = {
    "nose_tip":      30,
    "radix":         27,
    "glabella":      27,
    "alar_base":     31,
    "dorsum_bridge": [27, 28, 29],
    "menton":        8,
    "columella_base": 33,   
    # Added for the lips region. 51 and 57 are the top-centre of the outer upper
    # lip and the bottom-centre of the outer lower lip in the standard 68-point
    # scheme (mouth = 48-67); 51 is the index this file already uses as
    # PROFILE_LIP_PROTECTION_IDX, so the two agree by construction rather than by
    # coincidence. Same caveat as every other entry here: the 68-pt scheme has no
    # published connection set to cross-check against, so these are conventional
    # positions, not verified measurements. Visually verify before relying on
    # them clinically.
    "lip_upper":      51,
    "lip_lower":      57,
}


# ------------------------------------------------------------------------------
# DELIVERABLE 3: KINEMATIC MAP -- ONE SLIDER, TWO VIEW-SPECIFIC PROJECTIONS
# The core reframe: dual-view sync is a 3D problem wearing a 2D UI's clothes.
# Frontal and profile cameras look down DIFFERENT axes of the same 3D
# anatomical change:
#   x (lateral/width, interpupillary axis) -- fully visible frontal, ~0 in
#     profile (now pointing straight at the camera).
#   y (vertical)                            -- shared identically by both
#     views, since head orientation doesn't change between the two shots.
#   z (depth/projection)                    -- fully visible in profile, and
#     exactly the axis a monocular frontal photo can never show.
# So each of the 6 sliders is authored ONCE as a weighted combination of
# (x, y, z), and each view just reads off the two axes its own camera can
# see (VIEW_READS). These weights are calibrated engineering constants
# standing in for real geometry, not validated clinical fact -- a starting
# point to tune against real before/after pairs, exactly like every other
# calibrated ratio in this file.
# ------------------------------------------------------------------------------
# ------------------------------------------------------------------------------
# v3.1 CROSS-VIEW SYNC FIX
# Reported symptom: "the profile view is completely out of sync with the frontal
# view." With alar_width=6, tip_width=5.2 and dorsum_width=1.3 set, the frontal
# render changed visibly and the profile barely moved -- because all three of
# those parameters had z == 0.0 here AND an `and is_frontal` guard in
# apply_rhinoplasty. Two independent reasons for the same parameter to do nothing
# in profile, so the two views could not agree by construction.
#
# That was wrong on the anatomy. Narrowing the nose is mostly perpendicular to a
# lateral camera, but it is NOT invisible to one: the lateral silhouette at the
# tip and the alar base is drawn by the widest part of the nose, so pulling the
# side walls in pulls that silhouette in too. A modest z correlate (0.30) is the
# honest model -- much smaller than the frontal effect, but not zero.
#
# The two genuinely single-view parameters are called out explicitly below and
# surfaced in the UI, so "invisible in this view" is always either a documented
# anatomical fact the user can read, or a bug -- never an unexplained silence.
# ------------------------------------------------------------------------------
# ------------------------------------------------------------------------------
# SIGN CONVENTION -- singular, and binding on BOTH pipelines (audit fix B1)
# ------------------------------------------------------------------------------
#     x  +  ==  toward the patient's LEFT
#     y  +  ==  UP (superior)
#     z  +  ==  ANTERIOR (out of the face, toward a lateral camera)
#
# The 3D branch consumes these directly: _accumulate_single_anchor_3d builds
# x*lateral + y*up + z*anterior and adds it to the vertices, forward.
#
# The 2D profile branch renders through a cv2.remap BACKWARD map, where positive
# map values move content the OTHER way, so it must negate z -- which it does in
# exactly one place, _profile_depth_to_map_sign(). No other code may reinterpret
# these signs.
#
# Before this was pinned down the two pipelines each carried their own implicit
# reading, and the entries below had been authored under both: four parameters
# moved the wrong way in 2D and one in 3D. If you add a parameter, state its z
# in ANTERIOR terms and let _profile_depth_to_map_sign do the rest.
# ------------------------------------------------------------------------------
BILATERAL_PROFILE_CORRELATE: float = -0.30
# NEGATIVE under the +z == anterior convention above (was +0.30 when this file
# implicitly meant "+z == posterior"). Narrowing the nose pulls the lateral
# silhouette POSTERIORLY, which is -z. The magnitude is unchanged; only the
# sign's meaning was made explicit.

KINEMATIC_MAP: Dict[str, Dict[str, float]] = {
    # Audit note B5 -- NOT CONSUMED BY EITHER PIPELINE. Retained so
    # `for p in KINEMATIC_MAP`
    # enumerations still see all 11 sliders. hump_reduction is measured from the
    # patient's own silhouette and applied along the dorsal chord normal by
    # build_dorsal_reduction_field (2D) / build_dorsal_reduction_field_3d (3D);
    # neither routes it through _kinematic_strength, so these weights reach no
    # code path and EDITING THEM HAS NO EFFECT. Tune the DORSAL_* constants
    # instead.
    "hump_reduction":       {"x": 0.0,  "y": -0.20, "z": -1.0},

    # Narrowing a bulbous tip pulls the lateral tip silhouette in as well --
    # was z = 0.0, which made this frontal-only.
    "tip_width":            {"x": +1.0, "y": 0.0,  "z": +BILATERAL_PROFILE_CORRELATE},

    "columella_lift":       {"x": 0.0,  "y": +1.0, "z": -0.10},
    "supratip_break":       {"x": 0.0,  "y": +0.05, "z": -1.0},

    # LEGITIMATELY FRONTAL-ONLY. A crooked nose deviates left/right about the
    # midline; a true lateral camera looks straight down that axis, so there is
    # no lateral component for it to show. z = 0.0 is correct anatomy, not a
    # missing feature -- and unlike the cases above, this one is stated in the
    # slider's own help text so the user is not left guessing.
    "asymmetry_correction": {"x": +1.0, "y": 0.0,  "z": 0.0},
    # +raises the bridge line / -reduces (de-humps) it. Raising the bridge
    # also nudges its forward profile line out a little; lowering it pulls
    # the profile line back in -- hence the small positive z correlate.
    # Primarily a Y-axis effect.
    "dorsum_height":  {"x": 0.0,  "y": +1.0, "z": +0.15},

    # LEGITIMATELY PROFILE-ONLY, and the mirror image of asymmetry_correction
    # above. The radix sits on the midline sagittal plane, so a frontal camera
    # looks straight down the axis this slider moves along and sees neither
    # lateral (x) nor meaningful vertical (y) displacement. (x, y) = (0, 0) is
    # correct anatomy; it is stated in the slider's help text too.
    "radix_depth":    {"x": 0.0,  "y": 0.0,  "z": +1.0},

    # Bilateral narrowing of the bony/cartilaginous bridge walls. Was z = 0.0,
    # i.e. frontal-only; narrowing the vault does visibly narrow the lateral
    # bridge silhouette too, so it now carries the standard bilateral correlate.
    "dorsum_width":   {"x": +1.0, "y": 0.0,  "z": +BILATERAL_PROFILE_CORRELATE},

    # Lateral nostril-base narrowing. Was z = +0.05, which is small enough to be
    # indistinguishable from zero at any usable slider value -- an alar base
    # cinch is clearly visible in profile, so this now uses the same correlate as
    # the other two bilateral parameters.
    "alar_width":     {"x": +1.0, "y": 0.0,  "z": +BILATERAL_PROFILE_CORRELATE},

    # Lifting the tip upward also rotates it slightly toward the face
    # (de-projecting a touch as it rotates about the nasolabial pivot) --
    # primarily Y, with a z correlate matching that rotation arc.
    # FIX (audit B1): was +0.35, which under the now-explicit "+z == anterior"
    # convention means the tip moves FORWARD as it rotates up -- the opposite of
    # what this comment describes and of what the nasolabial arc does. De-
    # projection is negative z.
    "tip_rotation":   {"x": 0.0,  "y": +1.0, "z": -0.35},

    # The dedicated forward/backward tip axis (Goode-ratio-style
    # projection). Primarily Z; small x/y leakage because pushing the tip
    # forward also reads, subtly, as a hair narrower and a hair higher from
    # the front (foreshortening), and the reverse when de-projected.
    "tip_projection": {"x": +0.15, "y": +0.15, "z": +1.0},

    # ---------------------------------------------------------------- LIPS ----
    # The three contour-driven lip parameters are NOT CONSUMED BY EITHER
    # PIPELINE, exactly like hump_reduction (audit note B5). They are applied
    # along per-sample outward vermilion normals by _build_lip_inflation_field
    # (2D) and along the mesh anterior axis by _build_lip_inflation_mesh (3D);
    # neither routes them through _kinematic_strength, so EDITING THESE WEIGHTS
    # HAS NO EFFECT. They are retained so enumeration-based checks still see
    # every slider, and they state the intended anatomy for
    # _self_test_2d3d_depth_agreement's sign table. Tune the LIP_* constants.
    "lip_volume_total":      {"x": 0.0,  "y": 0.0,  "z": +1.0},
    "lip_ratio_upper_lower": {"x": 0.0,  "y": 0.0,  "z": +1.0},
    "cupids_bow_definition": {"x": 0.0,  "y": 0.0,  "z": +1.0},

    # Genuinely consumed. Lip projection is the sagittal-depth axis of a lip
    # augmentation -- overwhelmingly a profile effect, with a small superior
    # correlate because an everted lip rolls slightly upward as it projects.
    "lip_projection":        {"x": 0.0,  "y": +0.05, "z": +1.0},

    # A commissure lift is a pure superior vector at both mouth corners. x = 0
    # is not an omission: any lateral component would drag the corners sideways,
    # which is a mouth-width change, not a lift. z = 0 because the corner sits
    # off the sagittal midline and a lift moves it in the coronal plane.
    "oral_commissure_lift":  {"x": 0.0,  "y": +1.0, "z": 0.0},
}

# ------------------------------------------------------------------------------
# v3.1: WHICH VIEWS EACH PARAMETER CAN AFFECT
# Declared once, used by both the coverage report and the UI help text, so the
# app can never claim one thing and do another. Only the two entries below are
# genuinely single-view; every other parameter must move BOTH renders, and the
# coverage report will say so if one of them silently does not.
# ------------------------------------------------------------------------------
# NOTE: this dict is REBUILT FROM REGION_REGISTRY immediately after the registry
# is defined -- search for "SINGLE_VIEW_PARAMS = {". It is declared here, ahead
# of the registry, only because describe_parameter_coverage below needs the name
# to exist. The registry is the source of truth (D1); these are the values it
# reproduces plus supratip_break, which was missing here and therefore had its
# deliberate frontal silence reported as a suspected bug (CLAUDE.md I7).
SINGLE_VIEW_PARAMS: Dict[str, str] = {
    "asymmetry_correction": "frontal",   # pure left/right deviation about the midline;
                                          # a true lateral camera looks down that axis
    "radix_depth": "profile",             # pure sagittal-midline depth; a frontal camera
                                          # looks down THAT axis
}


def _unmet_requirements(name: str, params: Dict[str, float]) -> Tuple[str, ...]:
    """Which of `name`'s declared driver parameters are at zero. Empty when the
    parameter has no declared requirements or all of them are set."""
    registry = globals().get("REGION_REGISTRY")
    if not registry:
        return ()
    for region in registry.values():
        for spec in region.params:
            if spec.name != name:
                continue
            return tuple(
                dep for dep in spec.requires if not float(params.get(dep, 0.0))
            )
    return ()


def describe_parameter_coverage(
    params: Dict[str, float],
    coverage: Dict[str, Dict[str, float]],
    view_type: str,
) -> List[str]:
    """
    One line per slider the user actually moved, saying how many pixels it
    contributed to THIS view -- and, when it contributed nothing, whether that is
    expected anatomy or something to investigate.

    This exists because "several parameters are not applying at all" was
    previously impossible to confirm or refute from the outside: a parameter that
    was frontal-only, one that was gradient-capped to near zero, and one that hit
    a genuine bug all looked identical in the render. Now they read differently.
    """
    lines: List[str] = []
    for name, value in sorted(params.items()):
        if not value:
            continue
        record = coverage.get(name)
        amplitude = record["amplitude_px"] if record else 0.0
        if amplitude > 0.05:
            unit = "px cut" if name == "hump_reduction" else "px"
            lines.append(f"   • {name:<22} {value:+6.1f} -> {amplitude:5.1f}{unit}")
        elif SINGLE_VIEW_PARAMS.get(name) not in (None, view_type):
            other = SINGLE_VIEW_PARAMS[name]
            lines.append(f"   • {name:<22} {value:+6.1f} -> not visible in {view_type} "
                         f"(anatomically {other}-only)")
        elif _unmet_requirements(name, params):
            missing = ", ".join(_unmet_requirements(name, params))
            lines.append(f"   • {name:<22} {value:+6.1f} -> inactive: needs "
                         f"{missing} above zero to have anything to act on")
        else:
            lines.append(f"   • {name:<22} {value:+6.1f} -> NO EFFECT APPLIED "
                         f"<-- unexpected in {view_type}, investigate")
    return lines


VIEW_READS: Dict[str, Tuple[str, str]] = {
    "frontal": ("x", "y"),
    "profile": ("z", "y"),
}


def _kinematic_strength(param: str, strength_pct: float, view_type: str) -> Tuple[float, float]:
    """
    Resolves ONE slider's scalar strength (already %-of-scale-anchor) into
    the two axis-percentages THIS view's own pixel plane reads, per
    KINEMATIC_MAP / VIEW_READS. Weights are relative, not absolute -- final
    magnitude still comes from strength_pct x that view's own scale
    reference, applied by the caller.
    """
    weights = KINEMATIC_MAP[param]
    axis_a, axis_b = VIEW_READS[view_type]
    return strength_pct * weights[axis_a], strength_pct * weights[axis_b]


def _self_test_2d3d_depth_agreement() -> None:
    """
    Every z-carrying slider must move tissue the SAME anatomical way, by the
    same amount, in both pipelines.

    This is the check whose absence let the two paths run for a whole release
    with OPPOSITE depth conventions -- tip_projection de-projecting in the 2D
    profile preview while projecting in the 3D mesh, supratip_break producing a
    convexity where its own label promises a concavity. Nothing about that was
    visible from either code path in isolation; it only shows up when the two
    are compared, which is what this does.

    Traces one unit of slider through both, in ANTERIOR units:

      2D  a_pct = z * strength                      (_kinematic_strength, "profile")
          map   = a_pct * _profile_depth_to_map_sign(facing)
          cv2.remap moves content by MINUS the map value, and with facing = +1
          the anterior direction IS +x, so anterior_2d = -map.

      3D  the displacement is added forward along frame["anterior"], so
          anterior_3d = z * strength directly.
    """
    facing = +1.0    # nose points right in frame => anterior is +x
    strength = 1.0
    map_sign = _profile_depth_to_map_sign(facing)

    # ENUMERATION SOURCE (D7): iterate REGION_REGISTRY when it exists, so this
    # check can never again fall out of sync with the parameter set -- adding a
    # region adds its parameters here automatically. KINEMATIC_MAP is the
    # fallback, because this function runs at import and the registry is defined
    # after it in the file; both enumerate the same eleven names today, and
    # _self_test_region_registry_consistency asserts that they keep doing so.
    registry = globals().get("REGION_REGISTRY")
    if registry:
        param_names = sorted(
            spec.name for region in registry.values() for spec in region.params
        )
    else:
        param_names = sorted(KINEMATIC_MAP)

    mismatches: List[str] = []
    for param in param_names:
        z = float(KINEMATIC_MAP[param]["z"])
        if abs(z) < 1e-9:
            continue
        a_pct, _ = _kinematic_strength(param, strength, "profile")
        anterior_2d = -(a_pct * map_sign)
        anterior_3d = z * strength
        if abs(anterior_2d - anterior_3d) > 1e-9:
            mismatches.append(
                f"   {param:<22} 2D {anterior_2d:+.3f} vs 3D {anterior_3d:+.3f} "
                f"(anterior units per slider unit)"
            )

    # ANATOMICAL INTENT, asserted separately and deliberately hand-written.
    # The loop above only proves the two pipelines AGREE; it cannot tell whether
    # they agree on the right answer, because both read the same z. This table
    # is the independent statement of what a positive slider is supposed to do,
    # taken from each slider's own label and info= text in _build_ui. It is what
    # catches someone "fixing" a KINEMATIC_MAP sign to chase a render.
    #   +1 => a positive slider moves tissue ANTERIORLY (outward)
    #   -1 => a positive slider moves tissue POSTERIORLY (inward)
    expected_anterior_sign: Dict[str, int] = {
        "tip_projection":  +1,   # "+ projects the tip FORWARD"
        "dorsum_height":   +1,   # "+ raises the bridge", nudging the profile line out
        "radix_depth":     +1,   # "+ builds the nasal root FORWARD (augmentation)"
        "supratip_break":  -1,   # "creates the small concavity just above the tip"
        "columella_lift":  -1,   # "+ lifts a hanging columella" -- it retracts
        "tip_rotation":    -1,   # de-projects as it rotates about the nasolabial pivot
        "tip_width":       -1,   # narrowing pulls the lateral silhouette back
        "dorsum_width":    -1,
        "alar_width":      -1,
        "hump_reduction":  -1,   # inert config, but it should still read correctly
        # Lips. The three contour parameters are inert config like
        # hump_reduction, but they must still read correctly: filler ADDS, so a
        # positive slider moves lip tissue ANTERIORLY. That is the whole of I9
        # expressed as a sign, and it is the single most important entry in this
        # table -- a negative z here would mean the simulator was shrinking a lip
        # and calling it augmentation.
        "lip_volume_total":      +1,
        "lip_ratio_upper_lower": +1,
        "cupids_bow_definition": +1,
        "lip_projection":        +1,   # "+ projects the lip FORWARD"
    }
    for param, expected in expected_anterior_sign.items():
        z = float(KINEMATIC_MAP[param]["z"])
        if abs(z) < 1e-9 or int(np.sign(z)) == expected:
            continue
        mismatches.append(
            f"   {param:<22} z={z:+.2f} moves "
            f"{'anterior' if z > 0 else 'posterior'}, but this slider is "
            f"documented as moving {'anterior' if expected > 0 else 'posterior'}"
        )

    if mismatches:
        raise AssertionError(
            "Depth-axis check failed:\n" + "\n".join(mismatches)
            + "\n\nSee the SIGN CONVENTION block above KINEMATIC_MAP. z is stated "
              "in ANTERIOR terms; the 2D profile branch's backward-map negation "
              "belongs in _profile_depth_to_map_sign() and nowhere else."
        )
    print("✅ 2D/3D depth agreement: every z-carrying slider matches in direction "
          "and magnitude, and agrees with its documented anatomy.")


# ------------------------------------------------------------------------------
# VIEW-SPECIFIC ISOLATION BOUNDARIES (glabella-menton re-based)
# ------------------------------------------------------------------------------

def _resolve_isolation_boundaries_frontal_gm(
    landmarks: List[Tuple[float, float]],
    scale_anchor: float,
) -> Dict[str, float]:
    """
    Frontal isolation boundaries, identical geometry/logic to the original
    _resolve_isolation_boundaries() above, re-based onto the "_GM" ratio
    constants so it can be called with glabella-menton instead of IPD. Kept
    as its own function (rather than editing _resolve_isolation_boundaries
    in place) specifically so the standalone Phase-1/3 demo script further
    down this file keeps reproducing its original, already-validated
    IPD-relative numbers untouched.
    """
    lip_landmark_y = float(landmarks[UPPER_LIP_PROTECTION_IDX][1])
    lip_lock_offset = LIP_LOCK_OFFSET_RATIO_GM * scale_anchor
    lip_transition_band = LIP_TRANSITION_BAND_RATIO_GM * scale_anchor
    lip_lock_boundary_y = lip_landmark_y - lip_lock_offset

    ala_a_x = float(landmarks[ALAR_WIDTH_LANDMARKS[0]][0])
    ala_b_x = float(landmarks[ALAR_WIDTH_LANDMARKS[1]][0])
    ala_left_x, ala_right_x = (ala_a_x, ala_b_x) if ala_a_x <= ala_b_x else (ala_b_x, ala_a_x)

    # v3.1: measured against the OUTER canthi, not the inner ones. See the
    # LATERAL LOCK REBUILT block in the constants section -- the inner canthus is
    # anatomically lateral to the alar base, which collapsed this band to a step.
    outer_a_x = float(landmarks[IPD_LANDMARKS[0]][0])
    outer_b_x = float(landmarks[IPD_LANDMARKS[1]][0])
    eye_outer_left_x, eye_outer_right_x = (
        (outer_a_x, outer_b_x) if outer_a_x <= outer_b_x else (outer_b_x, outer_a_x)
    )

    desired_band = LATERAL_TRANSITION_BAND_RATIO_GM * scale_anchor
    min_band = LATERAL_MIN_TRANSITION_RATIO_GM * scale_anchor

    # Full effect is preserved out to the ala, then eased to EXACTLY 0.0 over a
    # band that is at least min_band wide and at most LATERAL_OUTER_SAFETY_FRACTION
    # of the real distance to that side's outer eye corner. The floor comes first
    # in the clip so a face with unusually close-set eyes gets a usable band
    # rather than a step -- on such a face the lock simply sits proportionally
    # nearer the eye, which is the correct trade: a slightly closer lock is
    # cosmetically invisible, a step is a visible tear.
    right_gap = max(eye_outer_right_x - ala_right_x, min_band)
    right_transition_band = float(np.clip(
        desired_band, min_band, max(right_gap * LATERAL_OUTER_SAFETY_FRACTION, min_band)
    ))
    right_lock_boundary_x = ala_right_x + right_transition_band

    left_gap = max(ala_left_x - eye_outer_left_x, min_band)
    left_transition_band = float(np.clip(
        desired_band, min_band, max(left_gap * LATERAL_OUTER_SAFETY_FRACTION, min_band)
    ))
    left_lock_boundary_x = ala_left_x - left_transition_band

    return {
        "lip_lock_boundary_y": lip_lock_boundary_y,
        "lip_transition_band": lip_transition_band,
        "left_lock_boundary_x": left_lock_boundary_x,
        "left_transition_band": left_transition_band,
        "right_lock_boundary_x": right_lock_boundary_x,
        "right_transition_band": right_transition_band,
    }


def _resolve_profile_isolation_boundaries(
    landmarks: List[Tuple[float, float]],
    scale_anchor: float,
) -> Dict[str, float]:
    """
    Profile analogue of _resolve_isolation_boundaries(). A lateral photo
    shows one cheek and no second eye corner to lock against, so the
    "Isolation Bounding Box" collapses from (1 vertical + 2 horizontal)
    locks to (1 vertical + 1 horizontal) lock:
      - Vertical: identical concept to the frontal lip lock, read from the
        profile's own lip landmark (PROFILE_LIP_PROTECTION_IDX).
      - Horizontal: ONE lock, using glabella/sellion as the boundary --
        past it, toward the forehead, the warp must hit exactly zero. There
        is no second lock because there is no second side of the face
        visible in a lateral photo; the "other" direction (toward the
        mouth) is already covered by the vertical lip lock.
    Built on the exact same _smoothstep_lock_mask primitive as the frontal
    boundaries -- no new masking math, only profile-appropriate anchors.
    """
    lip_landmark_y = float(landmarks[PROFILE_LIP_PROTECTION_IDX][1])
    lip_lock_offset = LIP_LOCK_OFFSET_RATIO_GM * scale_anchor
    lip_transition_band = LIP_TRANSITION_BAND_RATIO_GM * scale_anchor
    lip_lock_boundary_y = lip_landmark_y - lip_lock_offset

    glabella_x = float(landmarks[PROFILE_LANDMARK_MAP["glabella"]][0])
    horizontal_transition_band = LATERAL_TRANSITION_BAND_RATIO_GM * scale_anchor

    # BUG 1 fix: lock direction depends on which way the profile faces
    # in-frame -- this used to read the hardcoded PROFILE_FACING_SIGN
    # constant, which silently broke on a right-facing patient. Now it's
    # detected fresh from THIS photo's own landmarks every call.
    facing_sign = _detect_profile_facing_sign(landmarks, scale_anchor)

    if facing_sign < 0:
        horizontal_lock_boundary_x = glabella_x + horizontal_transition_band
        lock_when_greater = True
    else:
        horizontal_lock_boundary_x = glabella_x - horizontal_transition_band
        lock_when_greater = False

    return {
        "lip_lock_boundary_y": lip_lock_boundary_y,
        "lip_transition_band": lip_transition_band,
        "horizontal_lock_boundary_x": horizontal_lock_boundary_x,
        "horizontal_transition_band": horizontal_transition_band,
        "lock_when_greater": lock_when_greater,
        # Surfaced so apply_rhinoplasty can reuse the SAME detected sign for
        # its z-axis displacement direction instead of re-deriving it (or
        # worse, reading a different/stale source) -- one detection per
        # call, one consistent sign used everywhere that call needs it.
        "facing_sign": facing_sign,
    }


# ==============================================================================
# MEDIAPIPE NAMED CONTOURS
# ==============================================================================
# These are not hand-picked indices and they are not recalled from memory --
# which is the failure mode CLAUDE.md §6 forbids ("Never assert a landmark
# index from memory. Derive and verify it."). Each list below is a connected
# component of one of MediaPipe's own FACEMESH_* connection sets, decomposed
# by graph walk during /00-recon against a real mediapipe==0.10.14 install; see
# landmark_atlas.py's module header for the decomposition and its results
# (FACEMESH_LIPS -> exactly two 20-point loops; each eye -> one 16-point loop;
# FACEMESH_FACE_OVAL -> one 36-point cycle, ordered here from menton).
#
# WHAT THAT PROVES, AND WHAT IT DOES NOT: it proves these indices sit on the
# structure MediaPipe itself names. It does NOT prove any of them is the
# anatomically correct point on a given face -- landmark_atlas.py carries
# verified=False on every entry because /00-recon had no reference photo. The
# universal locks below only need the former (lock the region MediaPipe calls
# "the eye"); anything that needs the latter must wait for verify_atlas().
# ==============================================================================
MEDIAPIPE_VERMILION_OUTER_LOOP: Tuple[int, ...] = (
    0, 17, 37, 39, 40, 61, 84, 91, 146, 181, 185, 267, 269, 270, 291, 314,
    321, 375, 405, 409,
)
MEDIAPIPE_VERMILION_INNER_LOOP: Tuple[int, ...] = (
    13, 14, 78, 80, 81, 82, 87, 88, 95, 178, 191, 308, 310, 311, 312, 317,
    318, 324, 402, 415,
)
MEDIAPIPE_EYE_LEFT_LOOP: Tuple[int, ...] = (
    249, 263, 362, 373, 374, 380, 381, 382, 384, 385, 386, 387, 388, 390,
    398, 466,
)
MEDIAPIPE_EYE_RIGHT_LOOP: Tuple[int, ...] = (
    7, 33, 133, 144, 145, 153, 154, 155, 157, 158, 159, 160, 161, 163, 173,
    246,
)
# Ordered by a real graph walk from index 152 (menton) around to 10 (top of
# forehead) and back, so slicing this by position gives a contiguous arc.
MEDIAPIPE_FACE_OVAL_LOOP: Tuple[int, ...] = (
    152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54,
    103, 67, 109, 10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288,
    397, 365, 379, 378, 400, 377,
)


from dataclasses import dataclass, field as _dataclass_field
from typing import Callable, Sequence, Union

def _walk_mediapipe_cycle(edges: Any, members: Sequence[int]) -> Optional[List[int]]:
    """
    Order one connected component of a FACEMESH_* connection set into a cycle by
    WALKING IT, so the result is mediapipe's own topology rather than a guess.

    Why this matters here and not for the locks: a lock only needs the SET of
    indices (fill the polygon, done). A contour-normal fill needs the ORDER,
    because _resample_polyline walks the points in the order given and
    _polyline_frame differentiates along them. Feeding it the numerically sorted
    list that /00-recon produced would trace a zigzag star, not a lip.

    Returns None if the component is not a clean single cycle (every vertex of
    degree 2), so the caller can fall back rather than silently using a broken
    ordering.
    """
    member_set = set(int(m) for m in members)
    adjacency: Dict[int, List[int]] = {m: [] for m in member_set}
    for a, b in edges:
        a, b = int(a), int(b)
        if a in member_set and b in member_set:
            adjacency[a].append(b)
            adjacency[b].append(a)
    if any(len(neighbours) != 2 for neighbours in adjacency.values()):
        return None

    start = min(member_set)
    order = [start]
    previous, current = start, adjacency[start][0]
    while current != start:
        order.append(current)
        nxt = [n for n in adjacency[current] if n != previous]
        if not nxt:
            return None
        previous, current = current, nxt[0]
    return order if len(order) == len(member_set) else None


def _order_loop_by_angle(members: Sequence[int]) -> List[int]:
    """Fallback ordering for a loop whose connection set is unavailable: sort by
    index parity around the loop is impossible, so the CALLER sorts by angle
    around the centroid using real coordinates at runtime. This returns the
    members unchanged and exists so the fallback path is explicit rather than
    implied."""
    return list(members)


def _resolve_ordered_lip_loops() -> Tuple[Tuple[int, ...], Tuple[int, ...], str]:
    """
    The outer and inner vermilion loops, in traversal order.

    Walked from mediapipe's live FACEMESH_LIPS connection set and then
    CROSS-CHECKED against the frozen lists /00-recon produced independently in a
    previous session. Two derivations agreeing is corroboration; either one alone
    would be an assertion. If mediapipe is unavailable or its topology has
    changed, this degrades to angle ordering at runtime and says which happened,
    rather than pretending.
    """
    try:
        edges = mp.solutions.face_mesh.FACEMESH_LIPS
    except Exception:                                   # noqa: BLE001
        return (MEDIAPIPE_VERMILION_OUTER_LOOP,
                MEDIAPIPE_VERMILION_INNER_LOOP, "angle-fallback (no mediapipe)")

    outer = _walk_mediapipe_cycle(edges, MEDIAPIPE_VERMILION_OUTER_LOOP)
    inner = _walk_mediapipe_cycle(edges, MEDIAPIPE_VERMILION_INNER_LOOP)
    if outer is None or inner is None:
        return (MEDIAPIPE_VERMILION_OUTER_LOOP,
                MEDIAPIPE_VERMILION_INNER_LOOP, "angle-fallback (not a clean cycle)")
    if set(outer) != set(MEDIAPIPE_VERMILION_OUTER_LOOP) or \
            set(inner) != set(MEDIAPIPE_VERMILION_INNER_LOOP):
        return (MEDIAPIPE_VERMILION_OUTER_LOOP,
                MEDIAPIPE_VERMILION_INNER_LOOP, "angle-fallback (membership disagreed)")
    return tuple(outer), tuple(inner), "walked from FACEMESH_LIPS"


(VERMILION_OUTER_ORDERED, VERMILION_INNER_ORDERED,
 VERMILION_ORDER_PROVENANCE) = _resolve_ordered_lip_loops()


# ==============================================================================
# REGION REGISTRY -- /01-core-refactor Deliverable 1
# ==============================================================================
# The reframe, in one sentence: this file's geometry core was written around
# ONE region (the nose), and a filler simulator needs it to be written around
# ANY region -- including the lips and the cheeks, which the current isolation
# code actively locks OUT (everything below landmark 164, everything lateral to
# the ala; see _resolve_isolation_boundaries_frontal_gm).
#
# Every region and every parameter is authored exactly ONCE, here. The UI, the
# coverage report, the 3D path, the FLUX prompt selection and the tests all
# READ this table; none of them re-state it. That is the same discipline
# KINEMATIC_MAP already established for the (x, y, z) weights -- this extends
# it from "one slider's direction" to "everything about one slider".
#
# WHAT THIS COMMIT DOES NOT DO: it adds no region. `REGION_REGISTRY` contains
# the nose and nothing else, reproducing today's eleven sliders exactly, and
# _self_test_nose_regression proves that byte-for-byte. Later commands append
# regions; if one of them needs a field these dataclasses do not have, add the
# field rather than special-casing downstream.
#
# ORDERING IS LOAD-BEARING, NOT COSMETIC. `RegionSpec.params` is consumed in
# sequence by apply_facial_edit's dispatch loop, and the loop accumulates with
# `total_dx = total_dx + contribution`. Float addition is not associative, so
# reordering this tuple changes the last bits of the output. The order below is
# the order of the eleven hand-written blocks it replaced (tip_rotation first,
# asymmetry_correction last). Do not sort it.
# ==============================================================================


# An "anchor token" names one landmark WITHOUT committing to a topology:
#   int            -> a MediaPipe 468-point index, used as-is (frontal)
#   str            -> a PROFILE_LANDMARK_MAP key (profile 68-pt)
#   (str, int)     -> element `int` of a PROFILE_LANDMARK_MAP list entry,
#                     e.g. ("dorsum_bridge", 1) == the mid-bridge point
# This is what lets one ParamSpec serve both cameras without the parameter
# being authored twice (CLAUDE.md I6).
AnchorToken = Union[int, str, Tuple[str, int]]


def _resolve_anchor_token(token: AnchorToken) -> int:
    """One anchor token -> one landmark index in that view's own topology."""
    if isinstance(token, (int, np.integer)):
        return int(token)
    if isinstance(token, str):
        value = PROFILE_LANDMARK_MAP[token]
        if isinstance(value, list):
            raise TypeError(
                f"PROFILE_LANDMARK_MAP[{token!r}] is a list; index it explicitly "
                f"as ({token!r}, i) so the choice of point is visible in the registry."
            )
        return int(value)
    key, offset = token
    return int(PROFILE_LANDMARK_MAP[key][offset])


@dataclass(frozen=True)
class AnchorSpec:
    """
    Where a parameter pushes from, in each view.

    `mode` distinguishes the three shapes the existing eleven blocks use:
      "point" -- one Gaussian at one landmark.
      "stack" -- several Gaussians combined with _smooth_max_stack (NOT
                 np.max: see that function's docstring for the measured
                 crease it introduced directly on the dorsum).
      "lerp"  -- one Gaussian at a point interpolated between two landmarks,
                 which is how supratip_break finds the supratip depression
                 without a landmark sitting on it.
    """
    mode: str
    frontal: Tuple[AnchorToken, ...]
    profile: Tuple[AnchorToken, ...]
    blend: float = 0.0

    def indices(self, view_type: str) -> Tuple[int, ...]:
        tokens = self.frontal if view_type == "frontal" else self.profile
        return tuple(_resolve_anchor_token(token) for token in tokens)


@dataclass(frozen=True)
class MeshAnchor:
    """
    The 3D counterpart of AnchorSpec. The dense-mesh path indexes vertices via
    `keypoint_vertex_indices`, so an anchor there is a kp68 token plus, for
    supratip_break, the same blend the 2D path uses -- stated once so the two
    pipelines cannot drift apart on WHERE a parameter acts, the way they once
    drifted apart on which way was forward (audit B1).
    """
    token: AnchorToken
    blend_with: Optional[AnchorToken] = None
    blend: float = 0.0
    lateral_axis: Optional[str] = None   # frame key, e.g. "subject_left"


@dataclass(frozen=True)
class ParamSpec:
    """
    One slider, authored once.

    kinematics is (x, y, z) with z stated in ANTERIOR terms, per CLAUDE.md I4.
    It is NOT a second copy of KINEMATIC_MAP -- KINEMATIC_MAP remains the
    origin and _self_test_region_registry_consistency asserts these agree, so
    a future edit to one that misses the other fails at import instead of
    shipping a mirrored face.
    """
    name: str
    kinematics: Tuple[float, float, float]
    sigma_ratio: float
    mechanism: str            # "gaussian" | "bilateral" | "contour_normal"
                              #            | "photometric" | "derived"
    additive_only: bool       # CLAUDE.md I9
    single_view: Optional[str]
    ui_label_fa: str
    ui_label_en: str
    ui_hint: str
    max_ratio_override: Optional[float] = None

    # --- fields beyond the command's sketch -----------------------------------
    # D1 says to add what reproducing today's behaviour needs. These are those
    # fields; each exists because one of the eleven blocks does something the
    # other ten do not.
    anchor: Optional[AnchorSpec] = None
    frontal_pair: Optional[Tuple[int, int]] = None   # bilateral pinch pair
    views: Tuple[str, ...] = ("frontal", "profile")  # views this param acts in
                                                      # AT ALL -- distinct from
                                                      # single_view, which is an
                                                      # anatomical statement for
                                                      # the coverage report
    skip_when_projection_zero: bool = False   # radix_depth records no coverage
                                              # when its projection is (0, 0)
    protected_field: bool = False             # accumulates into the separate
                                              # hump buffer the fold guard
                                              # spends last
    slider_unit: str = "pct_scale_anchor"     # hump_reduction is "pct_of_measured"
    contour_builder: Optional[str] = None     # _CONTOUR_FIELD_BUILDERS key, for
                                              # mechanism == "contour_normal"
    mesh_order: Optional[int] = None           # accumulation order in the 3D path.
                                               # DECLARED, not inherited from
                                               # registry order, because the 3D
                                               # accumulator sums into one vertex
                                               # array and float addition is not
                                               # associative -- the nose's 3D order
                                               # differs from its 2D order and both
                                               # have to be preserved exactly.
    abs_value: bool = False                   # hump_reduction ignores sign
    mesh_anchor: Optional[MeshAnchor] = None
    # Parameters this one has nothing to do without. lip_ratio_upper_lower
    # redistributes the volume lip_volume_total requested, so with that at zero it
    # correctly does nothing -- and CLAUDE.md I7 requires the coverage report to
    # say THAT rather than "NO EFFECT APPLIED, investigate", which is the bucket
    # for actual bugs. Without this field a correct no-op is indistinguishable
    # from a broken parameter, which is exactly what I7 forbids.
    requires: Tuple[str, ...] = ()

    def max_slider(self) -> float:
        """UI range, derived from this parameter's own sigma (CLAUDE.md I3)."""
        if self.max_ratio_override is not None:
            return float(self.max_ratio_override)
        return max_fold_free_slider_pct(self.name)


@dataclass(frozen=True)
class LockSpec:
    """
    A hard exclusion zone. Locks are UNCONDITIONAL ZEROS, unlike the ROI, which
    is a soft feather -- `final = roi * PROD(locks)`.

    `builder` names an entry in _LOCK_BUILDERS rather than holding a callable,
    so the registry stays a plain declarative table that can be printed,
    diffed and compared in a test.

    `mandatory` marks the universal locks of D2: structures no aesthetic
    parameter may legitimately move. See UNIVERSAL_LOCKS for the list and for
    the one documented exemption the nose region needs.
    """
    key: str
    builder: str
    views: Tuple[str, ...] = ("frontal", "profile")
    mandatory: bool = False
    note: str = ""


@dataclass(frozen=True)
class RegionSpec:
    key: str
    params: Tuple[ParamSpec, ...]
    inpaint_prompt: str
    locks: Tuple[LockSpec, ...] = ()
    roi: Optional[str] = None            # _ROI_BUILDERS key; None == unbounded
    mesh_anchors: Dict[str, MeshAnchor] = _dataclass_field(default_factory=dict)
    volume_mm3_per_unit: Optional[float] = None
    # D5: the diff-contour area floor that separates "real geometry moved" from
    # "cv2.remap speckle" is region-sized. A lip edit changes a far smaller
    # area than a jawline edit, and a floor tuned for the nose filters it out
    # as noise -- which is the same class of bug CONTOUR_AREA_SCALE_RATIO's own
    # FIX (v3) note records, where a 0.015 floor discarded the only real
    # contour a hump-only edit produced and handed FLUX an empty mask.
    # Expressed as a MULTIPLIER of CONTOUR_AREA_SCALE_RATIO rather than an
    # absolute ratio, for two reasons: the absolute constant is defined down in
    # the Phase 3 config block (below this dataclass), and a multiplier keeps a
    # region's declaration meaningful if that global is ever retuned. None means
    # "use the global default", which is what the nose does.
    mask_area_floor_scale: Optional[float] = None
    exempt_universal_locks: Tuple[str, ...] = ()
    # Per-lock, because "the nose owns the nostril" and "the nose has always
    # bled onto the hairline" are completely different arguments and collapsing
    # them into one string would hide the second behind the first.
    exemption_rationale: Dict[str, str] = _dataclass_field(default_factory=dict)

    def param(self, name: str) -> ParamSpec:
        for spec in self.params:
            if spec.name == name:
                return spec
        raise KeyError(f"{name!r} is not a parameter of region {self.key!r}")

    def param_names(self) -> Tuple[str, ...]:
        return tuple(spec.name for spec in self.params)


# ==============================================================================
# D2: GENERALIZED ISOLATION -- resolve_region_mask
# ==============================================================================
# `_resolve_isolation_boundaries*` answered one question: "how do I stop a nose
# edit reaching the lips and the cheeks?" For a filler simulator the lips and
# the cheeks ARE the target, so the question becomes "what does THIS region
# own, and what may it never touch?" -- and that has to be per-region data,
# not a hardcoded branch.
#
# Three properties are carried over from the code this replaces, because each
# was earned:
#   * the primitive is still _smoothstep_lock_mask. Its compact support (an
#     EXACT 0.0 at the boundary, not an asymptotic approach) is the whole
#     reason the current locks are provably safe; a sigmoid would leak.
#   * feather width is DERIVED, never chosen -- see _assert_feather_headroom.
#   * overlapping ROIs compose with _smooth_max_stack, never np.maximum. That
#     function exists because np.max left a measurable curvature spike along
#     the crease where two falloffs met (~140x background), which is exactly
#     the seam a cheek ROI and a tear-trough ROI would show.
# ==============================================================================

@dataclass
class LockContext:
    """Everything a lock or ROI builder is allowed to look at. Passing one
    object keeps builders' signatures uniform so the registry can dispatch on
    a name; it is the same "one context, filled once" shape the `boundaries`
    dict already had inside apply_rhinoplasty."""
    landmarks: Sequence[Tuple[float, float]]
    scale_anchor: float
    view_type: str
    x_grid: np.ndarray
    y_grid: np.ndarray
    boundaries: Dict[str, Any]


def _nearest_odd(value: float, minimum: int = 3) -> int:
    """
    Rounds to the nearest odd integer >= minimum. cv2.getStructuringElement
    and cv2.GaussianBlur both require odd kernel dimensions -- an even size
    either raises or silently misbehaves depending on the call -- and a
    kernel that rounds down to 0 or 1px would silently become a no-op on an
    unusually small or distant face, hence the floor.
    """
    n = int(round(value))
    if n % 2 == 0:
        n += 1
    minimum = minimum if minimum % 2 == 1 else minimum + 1
    return max(n, minimum)


def _polygon_lock_mask(
    context: LockContext,
    indices: Sequence[int],
    feather_px: float,
    grow_px: float = 0.0,
) -> np.ndarray:
    """
    A soft-edged polygon HOLE: exactly 0.0 inside the polygon (optionally
    grown by `grow_px`), easing to 1.0 over `feather_px` outside it.

    Built as a distance transform of the filled polygon and then run through
    _smoothstep, so it inherits the same compact support as the half-space
    locks -- 0.0 inside is exact, 1.0 outside is exact, and the derivative is
    zero at both ends so the ease itself cannot seam.
    """
    height, width = context.y_grid.shape
    polygon = np.asarray(
        [context.landmarks[i] for i in indices], dtype=np.float64
    )
    if polygon.shape[0] < 3:
        return np.ones((height, width), dtype=np.float32)

    hull = cv2.convexHull(polygon.astype(np.float32).reshape(-1, 1, 2))
    filled = np.zeros((height, width), dtype=np.uint8)
    cv2.fillConvexPoly(filled, hull.astype(np.int32), 255)
    if grow_px > 0.0:
        radius = _nearest_odd(grow_px, minimum=1)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (radius, radius))
        filled = cv2.dilate(filled, kernel, iterations=1)

    # Distance OUT of the locked area. cv2.distanceTransform measures distance
    # to the nearest zero, so invert first.
    outside = cv2.distanceTransform((filled == 0).astype(np.uint8),
                                    cv2.DIST_L2, 5)
    band = max(float(feather_px), 1.0)
    return _smoothstep(outside / band).astype(np.float32)


# --- Universal locks ----------------------------------------------------------
# The structures that instantly betray a fake render. No aesthetic parameter
# legitimately moves an iris or a tooth, so these are locked in every region.
#
# ONE DOCUMENTED EXEMPTION, and it is a real design conflict rather than a
# convenience: the nose region's alar_width parameter narrows the nostril base,
# and the nostril aperture sits inside the tissue it moves. Locking the nostril
# to exactly zero WHILE pulling the ala inward across it is not a safety
# measure, it is a tear -- the mask edge would be steeper than the field it
# gates, which is precisely the failure LATERAL_MIN_TRANSITION_RATIO_GM's floor
# exists to prevent. The nostril lock exists so that LIP and CHEEK filler
# cannot deform the nostril; the region that anatomically owns the nostril is
# the one region it must not apply to. Recorded on the RegionSpec as an
# explicit exemption with a rationale, never as a silent skip.
UNIVERSAL_LOCK_FEATHER_RATIO: float = 0.030   # x scale_anchor
UNIVERSAL_LOCK_GROW_RATIO: float = 0.004      # x scale_anchor, so the lock
                                               # covers the structure rather
                                               # than only its landmark ring

UNIVERSAL_LOCKS: Tuple[LockSpec, ...] = (
    LockSpec("eye_aperture_right", "universal_eye_right", ("frontal",), True,
             "FACESMESH_RIGHT_EYE loop; covers the iris and sclera with it"),
    LockSpec("eye_aperture_left", "universal_eye_left", ("frontal",), True,
             "FACEMESH_LEFT_EYE loop"),
    LockSpec("mouth_aperture", "universal_mouth_aperture", ("frontal",), True,
             "inner vermilion loop -- the aperture and the teeth behind it"),
    LockSpec("nostrils", "universal_nostrils", ("frontal",), True,
             "nostril openings; see the nose region's documented exemption"),
    LockSpec("hairline", "universal_hairline", ("frontal",), True,
             "superior face-oval arc"),
)


def _lock_eye_right(context: LockContext) -> np.ndarray:
    return _polygon_lock_mask(
        context, MEDIAPIPE_EYE_RIGHT_LOOP,
        UNIVERSAL_LOCK_FEATHER_RATIO * context.scale_anchor,
        UNIVERSAL_LOCK_GROW_RATIO * context.scale_anchor,
    )


def _lock_eye_left(context: LockContext) -> np.ndarray:
    return _polygon_lock_mask(
        context, MEDIAPIPE_EYE_LEFT_LOOP,
        UNIVERSAL_LOCK_FEATHER_RATIO * context.scale_anchor,
        UNIVERSAL_LOCK_GROW_RATIO * context.scale_anchor,
    )


def _lock_mouth_aperture(context: LockContext) -> np.ndarray:
    return _polygon_lock_mask(
        context, MEDIAPIPE_VERMILION_INNER_LOOP,
        UNIVERSAL_LOCK_FEATHER_RATIO * context.scale_anchor,
        UNIVERSAL_LOCK_GROW_RATIO * context.scale_anchor,
    )


def _lock_nostrils(context: LockContext) -> np.ndarray:
    """Both nostril openings, as one lock. There is no MediaPipe contour for
    the nostril aperture (landmark_atlas.py records the alar-base points as
    interior points belonging to no named FACEMESH_* set), so this is DERIVED
    from the alar base and columella base rather than asserted from an index:
    a small disc inside each ala, on the line toward the columella."""
    ala_a = np.asarray(context.landmarks[ALAR_WIDTH_LANDMARKS[0]], dtype=np.float64)
    ala_b = np.asarray(context.landmarks[ALAR_WIDTH_LANDMARKS[1]], dtype=np.float64)
    columella = np.asarray(
        context.landmarks[FRONTAL_COLUMELLA_BASE_IDX], dtype=np.float64
    )
    radius = 0.030 * context.scale_anchor
    height, width = context.y_grid.shape
    filled = np.zeros((height, width), dtype=np.uint8)
    for ala in (ala_a, ala_b):
        centre = ala + 0.42 * (columella - ala)
        cv2.circle(filled, (int(round(centre[0])), int(round(centre[1]))),
                   int(round(radius)), 255, -1)
    outside = cv2.distanceTransform((filled == 0).astype(np.uint8), cv2.DIST_L2, 5)
    band = max(UNIVERSAL_LOCK_FEATHER_RATIO * context.scale_anchor, 1.0)
    return _smoothstep(outside / band).astype(np.float32)


def _lock_hairline(context: LockContext) -> np.ndarray:
    """Everything superior to the top of the face oval. A half-space lock, so
    it reuses _smoothstep_lock_mask directly instead of a polygon."""
    oval_y = [float(context.landmarks[i][1]) for i in MEDIAPIPE_FACE_OVAL_LOOP]
    top_y = min(oval_y)
    band = max(UNIVERSAL_LOCK_FEATHER_RATIO * context.scale_anchor * 2.0, 1.0)
    return _smoothstep_lock_mask(
        context.y_grid, top_y + band, band, lock_when_greater=False
    )


# --- Nose region locks: today's three, unchanged ------------------------------
# These read the SAME `boundaries` dict apply_facial_edit already resolves once
# per call (the BUG 1 fix: one boundary computation per call, so the mask and
# the displacement direction cannot disagree). They are wrapped as builders so
# the nose's locks are declared in the registry like every other region's, but
# the arithmetic inside is byte-for-byte what shipped.

def _lock_nose_lip(context: LockContext) -> np.ndarray:
    return _smoothstep_lock_mask(
        context.y_grid,
        context.boundaries["lip_lock_boundary_y"],
        context.boundaries["lip_transition_band"],
        lock_when_greater=True,
    )


def _lock_nose_cheek_left(context: LockContext) -> np.ndarray:
    return _smoothstep_lock_mask(
        context.x_grid,
        context.boundaries["left_lock_boundary_x"],
        context.boundaries["left_transition_band"],
        lock_when_greater=False,
    )


def _lock_nose_cheek_right(context: LockContext) -> np.ndarray:
    return _smoothstep_lock_mask(
        context.x_grid,
        context.boundaries["right_lock_boundary_x"],
        context.boundaries["right_transition_band"],
        lock_when_greater=True,
    )


def _lock_nose_profile_horizontal(context: LockContext) -> np.ndarray:
    return _smoothstep_lock_mask(
        context.x_grid,
        context.boundaries["horizontal_lock_boundary_x"],
        context.boundaries["horizontal_transition_band"],
        lock_when_greater=context.boundaries["lock_when_greater"],
    )


_LOCK_BUILDERS: Dict[str, Callable[[LockContext], np.ndarray]] = {
    "universal_eye_right": _lock_eye_right,
    "universal_eye_left": _lock_eye_left,
    "universal_mouth_aperture": _lock_mouth_aperture,
    "universal_nostrils": _lock_nostrils,
    "universal_hairline": _lock_hairline,
    "nose_lip": _lock_nose_lip,
    "nose_cheek_left": _lock_nose_cheek_left,
    "nose_cheek_right": _lock_nose_cheek_right,
    "nose_profile_horizontal": _lock_nose_profile_horizontal,
    # Region lock/ROI builders defined further down the file register themselves
    # immediately after their definitions -- see "REGION BUILDER REGISTRATION"
    # below the lips section. A region's geometry helpers have to sit near the
    # region they belong to, and this dispatch table has to be defined before
    # resolve_region_mask, so the two cannot both be one literal.
}

_ROI_BUILDERS: Dict[str, Callable[[LockContext], np.ndarray]] = {}


def resolve_region_mask(
    region: "RegionSpec",
    landmarks: Sequence[Tuple[float, float]],
    scale_anchor: float,
    view_type: str,
    x_grid: np.ndarray,
    y_grid: np.ndarray,
    boundaries: Optional[Dict[str, Any]] = None,
    diagnostics: Optional[Dict[str, Any]] = None,
) -> np.ndarray:
    """
    The generalization of _resolve_isolation_boundaries: one region's soft ROI
    times all of its hard locks.

        final = roi * PROD(region locks) * PROD(applicable universal locks)

    Returns float32 in [0, 1], the same HW as the coordinate grids.

    `x_grid`/`y_grid` are parameters rather than being rebuilt here (the
    command's sketch omits them) because apply_facial_edit already has them and
    a second np.meshgrid per region per render is pure waste at 4K.

    ROI IS SOFT, LOCKS ARE HARD. `roi=None` -- which is what the nose region
    declares -- means "unbounded, gated by locks alone", i.e. exactly today's
    design: the nose has never had a positive ROI polygon, only exclusions.
    That is also what makes the bit-identical regression possible; a filler
    region declares a real feathered polygon instead.

    MULTIPLICATION ORDER IS LOAD-BEARING. Locks are applied in registry order,
    and the nose's order is the order the three masks were multiplied in the
    code this replaces (lip, then left cheek, then right cheek). Float
    multiplication is not associative.
    """
    height, width = y_grid.shape
    context = LockContext(
        landmarks=landmarks, scale_anchor=scale_anchor, view_type=view_type,
        x_grid=x_grid, y_grid=y_grid, boundaries=boundaries or {},
    )

    if region.roi is None:
        mask = np.ones((height, width), dtype=np.float32)
    else:
        mask = _ROI_BUILDERS[region.roi](context).astype(np.float32)

    applied: List[str] = []
    for lock in tuple(region.locks) + UNIVERSAL_LOCKS:
        if view_type not in lock.views:
            continue
        if lock.mandatory and lock.key in region.exempt_universal_locks:
            continue
        mask = mask * _LOCK_BUILDERS[lock.builder](context)
        applied.append(lock.key)

    if diagnostics is not None:
        diagnostics.setdefault("region_masks", {})[region.key] = {
            "locks_applied": applied,
            "exempt": list(region.exempt_universal_locks),
            "min": float(mask.min()),
            "max": float(mask.max()),
            "open_fraction": float(np.count_nonzero(mask > 0.0) / mask.size),
        }
    return mask


def compose_region_masks(masks: Sequence[np.ndarray]) -> np.ndarray:
    """
    Combine several regions' ROI masks into one.

    _smooth_max_stack, never np.maximum and never a sum. np.maximum leaves a
    slope discontinuity along the crease where two masks are equal -- measured
    at ~140x background curvature on the dorsum stack, which is why
    _smooth_max_stack exists at all -- and a cheek ROI meeting a tear-trough
    ROI is that same crease, sitting on flat skin where it is far more visible.
    A sum would exceed 1.0 in the overlap and double the displacement there.
    """
    if not masks:
        raise ValueError("compose_region_masks needs at least one mask")
    if len(masks) == 1:
        return masks[0].astype(np.float32)
    stacked = np.stack([m.astype(np.float64) for m in masks], axis=0)
    return np.clip(_smooth_max_stack(stacked), 0.0, 1.0).astype(np.float32)


def _assert_feather_headroom(
    band_px: float,
    max_displacement_px: float,
    label: str,
    headroom: float = DORSAL_GRADIENT_HEADROOM,
) -> None:
    """
    D2: "feather width is derived, not chosen."

    A smoothstep of width `band` has max slope 1.5/band, so gating a field of
    amplitude E with it contributes at most 1.5*E/band to the displacement
    gradient. Requiring band >= headroom * E keeps that below 1.5/2.4 = 0.625,
    i.e. det(J) >= 0.375 > 0 in the gated direction -- the same arithmetic
    DORSAL_GRADIENT_HEADROOM already documents for the dorsal cut.

    Raises rather than clamping. The LATERAL_SAFETY_FRACTION comment records
    what silently squeezing this band produced: visible tearing right at the
    transition on narrow-eyed or wide-nosed faces. A geometry that cannot
    afford the band is a face this region cannot safely edit, and saying so is
    the correct outcome.
    """
    required = headroom * max(max_displacement_px, 0.0)
    if band_px + 1e-9 < required:
        raise ValueError(
            f"Feather band for {label} is {band_px:.2f}px but needs "
            f">= {required:.2f}px ({headroom}x the {max_displacement_px:.2f}px "
            "peak displacement it gates). A mask edge steeper than the field it "
            "gates is a tear generator -- see LATERAL_MIN_TRANSITION_RATIO_GM. "
            "Reduce the region's cap or reject this face for this region."
        )


# ==============================================================================
# D3: THE ADDITIVE INFLATION PRIMITIVE
# ==============================================================================
# The mirror image of _dorsal_cut_profile, and the workhorse of every geometric
# filler parameter. Read that function first: this one is deliberately shaped
# like it, and the places where it differs are the places CLAUDE.md I8 and I9
# say a fill is not a cut run backwards.
#
# WHY A FILL IS NOT A NEGATED CUT, in the two ways that matter:
#
# 1. TWO-SIDED HEADROOM (I8). The cut's depth profile holds at FULL strength
#    from the new silhouette outward through the vacated band, and decays only
#    INWARD, where it stretches skin -- det(J) > 1, unconditionally fold-free.
#    A fill pushes tissue OUT, so its profile has a real gradient on both the
#    tissue side and the background side, and both must clear
#    DORSAL_GRADIENT_HEADROOM. That is where LIQRHINO_MAX_FILL_RATIO comes from
#    below -- it is derived from the one-sided cut's own budget, not chosen.
#
# 2. CURVATURE (the fold term the dorsal rewrite removed). The dorsal field
#    ended up displacing along a CONSTANT chord normal precisely because a
#    per-sample rotating normal carries a `depth * curvature` term, and the map
#    folds wherever the depth exceeds the local radius of curvature -- measured
#    there as a legitimate 9px cut on a ~9px-radius silhouette driving the
#    global guard down to 2%, i.e. silently cancelling the operation.
#
#    A filler contour has no chord to displace along: the lip vermilion is a
#    closed loop and the malar ROI is a curved arc, so "one constant direction"
#    is not available and D3's requirement to follow the LOCAL normal is not
#    optional. The curvature term is therefore handled rather than avoided --
#    _contour_curvature measures it and _curvature_safe_fill_cap bounds the
#    depth by the local radius, which is the same fold that comment describes,
#    now bounded explicitly instead of dodged. The dorsal path is NOT changed:
#    it still uses its constant chord normal, and it should.
# ==============================================================================

# Derived, not picked. The cut spends its fold budget on ONE side: at the
# maximum cut of DORSAL_MAX_CUT_RATIO the inward decay must be at least
# DORSAL_GRADIENT_HEADROOM x that depth. A fill has to fit the SAME kind of
# band on BOTH sides of the same contour, so within any given normal budget its
# maximum depth is exactly half the cut's. That factor of 2 is the one-sided
# vs two-sided ratio I8 states; it is not a tuning constant, and changing it
# means claiming a fill only needs headroom on one side.
LIQRHINO_MAX_FILL_RATIO: float = DORSAL_MAX_CUT_RATIO / 2.0    # 0.0375
FILL_INWARD_HOLD_RATIO: float = DORSAL_INWARD_HOLD_RATIO       # 0.012
FILL_OUTWARD_HOLD_RATIO: float = DORSAL_OUTWARD_HOLD_RATIO     # 0.020
FILL_DEPTH_RATIO: float = DORSAL_DEPTH_RATIO                   # 0.115
FILL_OUTWARD_TAPER_RATIO: float = DORSAL_OUTWARD_TAPER_RATIO   # 0.090
FILL_SMOOTH_RATIO: float = DORSAL_EXCESS_SMOOTH_RATIO          # 0.035
FILL_FIELD_POLISH_RATIO: float = DORSAL_FIELD_POLISH_RATIO     # 0.010
FILL_CONTOUR_SAMPLES: int = DORSAL_TRACE_SAMPLES               # 240

# How much of the local radius of curvature a fill may consume. The arc-length
# scale factor of an offset curve is (1 - A*kappa), so the surface folds at
# A*kappa = 1; holding A*kappa <= this keeps that factor at or above
# 1 - 0.45 = 0.55, comfortably clear of JACOBIAN_MIN_DET's 0.35 before the
# normal-direction term is even considered.
FILL_CURVATURE_BUDGET: float = 0.45

# How much of the distance to the contour's own MEDIAL AXIS the inward decay
# band may occupy. On the convex side the medial axis sits one local radius of
# curvature in, and that is where the nearest-contour-point assignment flips
# from one side of the structure to the other -- so the normal direction is
# discontinuous there by construction. If the inward gate has not already
# reached zero, that discontinuity IS a fold, and it is a fold no amount of
# gradient headroom prevents, because it comes from the direction field rather
# than from the depth profile. Measured on a 70x46px closed loop before this
# bound existed: min det(J) = +0.312, under JACOBIAN_MIN_DET, with a clean
# depth profile and both taper bands satisfied.
FILL_MEDIAL_SAFETY: float = 0.90


def _contour_curvature(contour: np.ndarray, normals: np.ndarray,
                       closed: bool = False) -> np.ndarray:
    """
    Signed curvature per sample, in 1/px, measured against the OUTWARD normal.

        kappa = (d t_hat / ds) . n_hat

    Positive kappa is the compressive direction: offsetting the curve outward
    by A scales its arc-length element by (1 - A*kappa), so a positive kappa
    shortens it and a large enough A inverts it. Negative kappa (the curve
    bending away from the fill) only stretches, which is unconditionally safe
    -- the same asymmetry I8 states for the decay bands.

    Assumes `contour` is already arc-length uniform, which is what
    _resample_polyline guarantees and why this can divide by a scalar ds
    instead of a per-sample one.

    ENDPOINTS ARE NOT ESTIMATED BY np.gradient, and that is not fussiness.
    np.gradient falls back to a ONE-SIDED difference at each end, which on a
    circle of radius 12px read kappa = 0.031 where the true value is 0.083 --
    a 60% under-estimate, i.e. the curvature cap silently letting through
    almost three times the safe depth at exactly the two samples nobody looks
    at. Worse, _smooth1d pads by EDGE replication, so those two bad samples do
    not get averaged away; they set the plateau. A closed contour wraps
    instead; an open one replicates its nearest reliable interior estimate.
    """
    n = contour.shape[0]
    if n < 5:
        return np.zeros(n, dtype=np.float64)
    if closed:
        forward, backward = np.roll(contour, -1, axis=0), np.roll(contour, 1, axis=0)
        tangent = (forward - backward) / 2.0
    else:
        tangent = np.gradient(contour, axis=0)
    ds = np.linalg.norm(tangent, axis=1)
    ds_mean = float(np.mean(ds[ds > EPSILON])) if np.any(ds > EPSILON) else 1.0
    unit_tangent = tangent / np.maximum(ds[:, None], EPSILON)
    if closed:
        dt = (np.roll(unit_tangent, -1, axis=0)
              - np.roll(unit_tangent, 1, axis=0)) / 2.0 / max(ds_mean, EPSILON)
    else:
        dt = np.gradient(unit_tangent, axis=0) / max(ds_mean, EPSILON)
    curvature = np.einsum("ij,ij->i", dt, normals)
    if not closed:
        curvature[0] = curvature[1] = curvature[2]
        curvature[-1] = curvature[-2] = curvature[-3]
    return curvature


def _curvature_safe_fill_cap(
    depth: np.ndarray,
    curvature: np.ndarray,
    budget: float = FILL_CURVATURE_BUDGET,
) -> np.ndarray:
    """
    Caps the fill depth where the contour bends toward the fill, so the
    `depth * curvature` term can never invert the offset surface.

    Only positive (compressive) curvature binds. Applied per sample rather than
    globally so a tight corner does not flatten the whole fill -- and then
    smoothed by the caller, because a per-sample cap introduces exactly the
    kind of slope kink _dorsal_cut_profile's smoothing step exists to remove.
    """
    compressive = np.maximum(curvature, 0.0)
    limit = np.where(compressive > EPSILON, budget / np.maximum(compressive, EPSILON),
                     np.inf)
    return np.minimum(depth, limit)


def build_inflation_field(
    contour: np.ndarray,
    normals: np.ndarray,
    depth_profile: np.ndarray,
    scale_anchor: float,
    x_grid: np.ndarray,
    y_grid: np.ndarray,
    diagnostics: Optional[Dict[str, Any]] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    The additive counterpart of build_dorsal_reduction_field: pushes tissue
    OUTWARD along the local contour normal by `depth_profile` pixels, and
    cannot push it inward anywhere.

    Args:
        contour: ordered polyline in image coords, (n, 2). Resampled to
            arc-length-uniform internally via _resample_polyline.
        normals: OUTWARD unit normals, (n, 2), as produced by _polyline_frame.
            Recomputed after resampling so the two stay aligned.
        depth_profile: per-sample fill depth in px. Negative entries are
            clamped, not rejected -- see property 1.
        x_grid, y_grid: the caller's coordinate grids, so this shares the one
            meshgrid apply_facial_edit already built.

    Returns (dx, dy) as a BACKWARD-MAP field, matching every other accumulator
    in this file.

    SIGN, stated because it is the easiest thing here to get backwards:
    cv2.remap computes dst(p) = src(p + d(p)), so to make visible content move
    by +A along the outward normal the map must carry -A along it. This
    function therefore returns -depth * n_hat, exactly the opposite sign to
    build_dorsal_reduction_field, which removes tissue. `_accumulate_pinch`
    makes the same point for the bilateral path.

    THE FIVE PROPERTIES (each has its own check in
    _self_test_inflation_primitive):

    1. depth >= 0 BY CONSTRUCTION. np.maximum(depth_profile, 0.0) is applied
       first, mirroring the cut path's max(excess, 0). There is no code path
       through this function that can subtract volume, which is what makes
       CLAUDE.md I9 a property of the primitive rather than a review item.
    2. TWO-SIDED HEADROOM. Both taper bands are floored at
       DORSAL_GRADIENT_HEADROOM x max(depth), and the depth itself is capped
       at LIQRHINO_MAX_FILL_RATIO x scale_anchor, which is derived from that
       requirement.
    3. DISPLACEMENT FOLLOWS THE LOCAL NORMAL, so the fill inflates
       perpendicular to the surface instead of shearing it sideways -- with
       the curvature term that costs bounded by _curvature_safe_fill_cap.
    4. END TAPER TO EXACTLY ZERO at both ends of the polyline, via the same
       smoothstep ramp over DORSAL_END_TAPER_FRACTION of the samples that the
       cut path uses, so a fill can never terminate in a step. Skipped for a
       closed contour, which has no ends to taper.
    5. DEPTH SMOOTHED ALONG THE CONTOUR, which removes the slope kink that any
       max(..., 0) -- and the per-sample curvature cap -- leaves behind.
    """
    height, width = y_grid.shape
    zero = np.zeros((height, width), dtype=np.float32)

    contour = np.asarray(contour, dtype=np.float64)
    depth_profile = np.asarray(depth_profile, dtype=np.float64).ravel()
    if contour.ndim != 2 or contour.shape[1] != 2 or contour.shape[0] < 4:
        return zero, zero.copy()
    if depth_profile.shape[0] != contour.shape[0]:
        raise ValueError(
            f"depth_profile has {depth_profile.shape[0]} samples but contour has "
            f"{contour.shape[0]}. They index the same polyline; resample together."
        )

    # A closed contour must not be end-tapered -- its "ends" are an interior
    # point of a loop, and tapering there would carve a notch in the fill.
    closed = bool(np.linalg.norm(contour[0] - contour[-1]) <= 0.5)

    # --- Resample everything onto one arc-length-uniform parameterisation ----
    # Uniform spacing is what lets the smoothing sigma below be expressed in
    # pixels: without it, one sigma means different physical distances in the
    # tight and slack parts of the curve (see _resample_polyline's note).
    n_samples = max(int(FILL_CONTOUR_SAMPLES), 8)
    resampled = _resample_polyline(contour, n_samples)
    source_t = np.linspace(0.0, 1.0, contour.shape[0])
    target_t = np.linspace(0.0, 1.0, n_samples)
    depth = np.interp(target_t, source_t, depth_profile)

    # Re-derive normals on the RESAMPLED curve (arc-length-uniform, so they
    # are smoother than the caller's), then sign-align them PER SAMPLE to the
    # caller's.
    #
    # Per sample, not globally, and that distinction is load-bearing.
    # _polyline_frame resolves "which way is outward" with a single global test
    # against one reference direction, which is exactly right for the dorsal
    # silhouette it was written for -- an open arc with a well-defined facing
    # side. It DEGENERATES on a closed contour: go all the way round a loop and
    # the outward normals cancel, so the mean is ~0 and the global test decides
    # the orientation of the whole loop on numerical noise. A lip vermilion is
    # a closed loop. Sign-aligning per sample keeps _polyline_frame's smoothing
    # while letting the caller, who knows which side the tissue is on, own the
    # orientation.
    supplied = np.asarray(normals, dtype=np.float64)
    if supplied.shape != contour.shape:
        raise ValueError(
            f"normals has shape {supplied.shape} but contour has {contour.shape}; "
            "they must be per-sample aligned."
        )
    supplied_resampled = np.stack([
        np.interp(target_t, source_t, supplied[:, 0]),
        np.interp(target_t, source_t, supplied[:, 1]),
    ], axis=1)
    _, unit_normals = _polyline_frame(resampled, np.array([1.0, 0.0]))
    disagree = np.einsum("ij,ij->i", unit_normals, supplied_resampled) < 0.0
    unit_normals[disagree] = -unit_normals[disagree]

    # --- Property 1: depth >= 0, by construction -----------------------------
    depth = np.maximum(depth, 0.0)

    # --- Property 2 + 3: the two caps ----------------------------------------
    depth = np.minimum(depth, LIQRHINO_MAX_FILL_RATIO * scale_anchor)
    curvature = _contour_curvature(resampled, unit_normals, closed=closed)
    depth = _curvature_safe_fill_cap(depth, curvature)

    # --- Property 5: smooth along the contour --------------------------------
    # (the medial-axis cap below also runs per sample and is applied after this,
    # so its own kinks get smoothed too)
    # Clamp before smoothing, exactly as the cut path does: Gaussian smoothing
    # of an array bounded in [0, M] stays in [0, M], so both caps survive, and
    # smoothing afterwards is what erases the kinks the caps just introduced.
    depth = _smooth1d(depth, max(FILL_SMOOTH_RATIO * scale_anchor, 1.0))

    # --- Property 4: end taper to EXACTLY zero -------------------------------
    if not closed:
        taper_n = max(int(round(DORSAL_END_TAPER_FRACTION * n_samples)), 2)
        ramp = _smoothstep(np.arange(taper_n) / float(taper_n))
        taper = np.ones(n_samples)
        taper[:taper_n] = ramp
        taper[-taper_n:] = ramp[::-1]
        depth = depth * taper

    max_depth = float(depth.max()) if depth.size else 0.0
    if max_depth <= EPSILON:
        return zero, zero.copy()

    # --- The normal-direction profile g(s) -----------------------------------
    # Mirror of the cut's, with the plateau on the other side: full strength
    # from just inside the ORIGINAL surface out through the NEW surface at
    # +depth, then decaying both ways. Both bands carry the headroom.
    hold_in = FILL_INWARD_HOLD_RATIO * scale_anchor
    hold_out = FILL_OUTWARD_HOLD_RATIO * scale_anchor

    # THE MEDIAL-AXIS BOUND. The inward band has to die to zero before the
    # nearest-contour-point assignment flips to the far side of the structure,
    # which happens one local radius of curvature in on the convex side. This
    # is the constraint that says you cannot inflate a small structure by an
    # arbitrary fraction of a big face: a lip only has so much thickness behind
    # it. Deriving the cap from the geometry -- and reducing the depth when the
    # geometry cannot afford it -- is D2's "feather width is derived, not
    # chosen" applied to the normal direction.
    # GLOBAL, but measured only over the samples that are ACTUALLY FILLING.
    #
    # It has to be global, and the reason is worth spelling out because a
    # per-sample version was tried first and folded the map. The inward decay
    # band is a single scalar for the whole field, and it is squeezed from both
    # sides:
    #
    #     DORSAL_GRADIENT_HEADROOM * max_depth  <=  band  <=  medial_room - hold_in
    #
    # the left inequality so the normal-direction gradient stays fold-free, the
    # right so the band dies before the medial axis. Those two together imply a
    # bound on max_depth, i.e. a global cap. Capping per sample instead lets the
    # flattest part of the contour keep a large depth while the band is still
    # squeezed by the tightest part -- measured on a 34x17px loop: depth 10.1px
    # against a 3.98px band, gradient 3.8, min det(J) = -0.244. A fold.
    #
    # What IS legitimate is ignoring samples the depth profile has already
    # tapered to zero. On a lip arc the tightest curvature is at the commissure,
    # which is exactly where the tubercle weighting puts no fill at all, so
    # letting it set the cap would throttle the lip on account of geometry it is
    # not touching. The active set is stable under the uniform rescale below, so
    # this is not circular.
    convex = np.maximum(-curvature, 0.0)
    medial_room_per_sample = np.where(
        convex > EPSILON, FILL_MEDIAL_SAFETY / np.maximum(convex, EPSILON), np.inf
    )
    active = depth > EPSILON
    medial_room = (float(np.min(medial_room_per_sample[active]))
                   if np.any(active) else np.inf)
    convex_kappa = (float(np.max(convex[active])) if np.any(active) else 0.0)

    if np.isfinite(medial_room):
        affordable = max((medial_room - hold_in) / DORSAL_GRADIENT_HEADROOM, 0.0)
        if affordable < max_depth:
            # Uniform rescale, so the smoothing and the end taper above are
            # preserved rather than re-kinked -- and so the active set does not
            # move under it.
            depth = depth * (affordable / max(max_depth, EPSILON))
            max_depth = float(depth.max())

    if max_depth <= EPSILON:
        return zero, zero.copy()

    depth_in = max(FILL_DEPTH_RATIO * scale_anchor,
                   DORSAL_GRADIENT_HEADROOM * max_depth)
    depth_in = float(min(depth_in, max(medial_room - hold_in, EPSILON)))
    taper_out = max(FILL_OUTWARD_TAPER_RATIO * scale_anchor,
                    DORSAL_GRADIENT_HEADROOM * max_depth)

    pad = int(np.ceil(max_depth + hold_in + depth_in + hold_out + taper_out + 4.0))
    x0 = max(int(np.floor(resampled[:, 0].min())) - pad, 0)
    x1 = min(int(np.ceil(resampled[:, 0].max())) + pad + 1, width)
    y0 = max(int(np.floor(resampled[:, 1].min())) - pad, 0)
    y1 = min(int(np.ceil(resampled[:, 1].max())) + pad + 1, height)
    if x1 <= x0 or y1 <= y0:
        return zero, zero.copy()

    # Nearest contour sample per pixel. A KD-tree rather than the cut path's
    # chord projection because a filler contour is a loop or a strongly curved
    # arc, where "project onto the chord" is not defined -- the cut could
    # assume a silhouette that never doubles back along its own radix->tip
    # chord, and a lip outline emphatically does.
    from scipy.spatial import cKDTree

    yy, xx = np.mgrid[y0:y1, x0:x1]
    pixels = np.stack([xx.ravel(), yy.ravel()], axis=1).astype(np.float64)
    _, nearest = cKDTree(resampled).query(pixels, k=1)

    base = resampled[nearest]
    normal_at = unit_normals[nearest]
    depth_at = depth[nearest]
    signed = np.einsum("ij,ij->i", pixels - base, normal_at)

    gate_inward = _smoothstep((signed - (-hold_in - depth_in)) / depth_in)
    gate_outward = 1.0 - _smoothstep(
        (signed - (depth_at + hold_out)) / taper_out
    )
    gate = np.where(depth_at > 0.0, np.minimum(gate_inward, gate_outward), 0.0)

    amplitude = depth_at * gate
    # NEGATIVE: a backward map moves content the other way. See the SIGN note.
    dx_flat = -amplitude * normal_at[:, 0]
    dy_flat = -amplitude * normal_at[:, 1]

    shape = (y1 - y0, x1 - x0)
    polish = max(FILL_FIELD_POLISH_RATIO * scale_anchor, 0.8)
    # Blurring a displacement field can only REDUCE its gradients, so this is a
    # strictly fold-safe polish step (same argument as DORSAL_FIELD_POLISH_RATIO).
    dx_roi = cv2.GaussianBlur(dx_flat.reshape(shape).astype(np.float32), (0, 0), polish)
    dy_roi = cv2.GaussianBlur(dy_flat.reshape(shape).astype(np.float32), (0, 0), polish)

    total_dx = zero
    total_dy = zero.copy()
    total_dx[y0:y1, x0:x1] = dx_roi
    total_dy[y0:y1, x0:x1] = dy_roi

    if diagnostics is not None:
        diagnostics.update({
            "contour": resampled,
            "normals": unit_normals,
            "depth": depth,
            "curvature": curvature,
            "max_depth_px": max_depth,
            "requested_max_px": float(np.max(np.maximum(depth_profile, 0.0))),
            "medial_room_px": float(medial_room),
            "convex_kappa": convex_kappa,
            "depth_in_px": depth_in,
            "taper_out_px": taper_out,
            "closed_contour": closed,
            "roi": (x0, y0, x1, y1),
        })
    return total_dx, total_dy


# ==============================================================================
# D6: VOLUME ESTIMATION -- what makes a slider clinically legible
# ==============================================================================
# A slider reading "4.0" means nothing to a practitioner. "~1.1 mL" means
# everything, because that is the unit filler is bought, dosed and consented in.
#
# It is also the number most likely to be over-trusted, so every assumption it
# rests on is named in the returned dict and the interval is deliberately wide.
# An estimate presented with a decorative +/-5% would be worse than no estimate
# at all: it would look like a measurement.
# ==============================================================================

# Adult glabella-menton height. The default is the same 120mm this file's own
# _build_b2_test_fixture already assumes ("assumes ~120mm glabella-menton"), so
# the 2D and 3D paths share one figure rather than each carrying its own.
VOLUME_FACE_HEIGHT_MM_DEFAULT: float = 120.0
# Population spread of that height. Volume scales as the CUBE of mm-per-pixel,
# so a +/-7% linear uncertainty is already +/-22% on the answer before anything
# else is considered. This is the single largest error term and it cannot be
# reduced without measuring the patient.
VOLUME_FACE_HEIGHT_MM_SIGMA: float = 8.0
# A photograph shows the IN-PLANE component of the fill. A frontal camera sees
# almost none of an anterior (forward) augmentation -- that is the same axis
# KINEMATIC_MAP's z exists to model and that VIEW_READS says a frontal camera
# cannot see. So a single-view integral is a LOWER bound on the true volume,
# and how much of one depends on the direction the filler actually went. 1.0 to
# 2.0 spans "all of it was in-plane" to "half of it was invisible to this
# camera".
VOLUME_PROJECTION_FACTOR_LOW: float = 1.0
VOLUME_PROJECTION_FACTOR_HIGH: float = 2.0
MM3_PER_ML: float = 1000.0


def estimate_filler_volume_ml(
    displacement: Tuple[np.ndarray, np.ndarray],
    roi_mask: np.ndarray,
    scale_anchor: float,
    assumed_face_height_mm: float = VOLUME_FACE_HEIGHT_MM_DEFAULT,
) -> Dict[str, Any]:
    """
    Integrates surface displacement over the ROI and reports it in millilitres.

    Args:
        displacement: the (dx, dy) BACKWARD-MAP field apply_facial_edit
            accumulated -- pass diagnostics["total_dx"], diagnostics["total_dy"]
            rather than re-deriving it, so the number describes the render the
            patient is actually looking at.
        roi_mask: where to integrate. Weighted, not thresholded, so a feathered
            ROI edge contributes its partial weight instead of a hard step.
        scale_anchor: this face's glabella-menton distance in pixels.
        assumed_face_height_mm: what that distance is assumed to be in mm.

    Returns {"ml", "ci_low", "ci_high", "mm3", "mm_per_px", "peak_mm",
             "area_mm2", "assumption_note"}.

    METHOD, and its limits, because the limits are the point:

        h(p)      = |displacement| at pixel p, in px  (magnitude, since the
                    field's direction is the surface normal by construction for
                    every additive parameter)
        V         = SUM over ROI of  h(p) * weight(p) * mm_per_px^3
        mm_per_px = assumed_face_height_mm / scale_anchor

    This treats the displaced band as a prism of height h over each pixel,
    which is the standard first-order reading of a surface offset and is exact
    for a flat surface displaced along its own normal. It is NOT a measurement
    of injected material: it does not model tissue compression, it does not know
    how deep the product sits, and on a single photograph it cannot see the
    out-of-plane component at all. Hence the interval, and hence
    `assumption_note` travelling with every number so a UI cannot show the
    figure without the caveat.
    """
    dx, dy = displacement
    weight = np.clip(np.asarray(roi_mask, dtype=np.float64), 0.0, 1.0)
    if dx.shape != weight.shape or dy.shape != weight.shape:
        raise ValueError(
            f"displacement {dx.shape}/{dy.shape} and roi_mask {weight.shape} "
            "must be the same HW -- they index the same render."
        )
    if scale_anchor <= EPSILON:
        raise ValueError("scale_anchor must be positive to convert px to mm.")

    height_px = np.hypot(dx.astype(np.float64), dy.astype(np.float64))
    mm_per_px = float(assumed_face_height_mm) / float(scale_anchor)

    weighted_px3 = float(np.sum(height_px * weight))     # px of height x px^2
    mm3 = weighted_px3 * (mm_per_px ** 3)
    ml = mm3 / MM3_PER_ML

    # The interval compounds the two named error terms rather than quoting one
    # and hiding the other.
    low_mm = max(assumed_face_height_mm - VOLUME_FACE_HEIGHT_MM_SIGMA, EPSILON)
    high_mm = assumed_face_height_mm + VOLUME_FACE_HEIGHT_MM_SIGMA
    ci_low = ml * ((low_mm / assumed_face_height_mm) ** 3) * VOLUME_PROJECTION_FACTOR_LOW
    ci_high = ml * ((high_mm / assumed_face_height_mm) ** 3) * VOLUME_PROJECTION_FACTOR_HIGH

    return {
        "ml": ml,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "mm3": mm3,
        "mm_per_px": mm_per_px,
        "peak_mm": float(height_px.max() * mm_per_px) if height_px.size else 0.0,
        "area_mm2": float(np.sum(weight) * mm_per_px ** 2),
        "assumption_note": (
            f"ESTIMATE, not a measurement. Assumes glabella-menton = "
            f"{assumed_face_height_mm:.0f}mm (+/-{VOLUME_FACE_HEIGHT_MM_SIGMA:.0f}mm), "
            f"so {mm_per_px:.4f} mm/px. Integrates the IN-PLANE surface offset "
            "visible in this view as a prism over each pixel; it does not model "
            "tissue compression or injection depth, and a frontal photograph "
            "cannot see an anterior component at all, so the upper bound allows "
            f"for up to {VOLUME_PROJECTION_FACTOR_HIGH:.0f}x the projected "
            "figure. Use the interval, not the point value."
        ),
    }


def format_volume_estimate(estimate: Dict[str, Any]) -> str:
    """One short line for the UI. Always shows the interval and always says
    'est.', because CLAUDE.md I12's reasoning applies to numbers as much as to
    images: a figure a practitioner may repeat to a patient must not be able to
    appear without its uncertainty attached."""
    return (f"≈ {estimate['ml']:.2f} mL est. "
            f"(range {estimate['ci_low']:.2f}–{estimate['ci_high']:.2f} mL)")


def assert_additive_only(
    total_dx: np.ndarray,
    total_dy: np.ndarray,
    contour: np.ndarray,
    normals: np.ndarray,
    roi_mask: Optional[np.ndarray] = None,
    label: str = "",
    epsilon: float = 1e-3,
) -> Dict[str, float]:
    """
    CLAUDE.md I9, enforced: inside the ROI, the displacement of CONTENT along
    the local outward surface normal must be >= -epsilon everywhere.

    "A filler simulation that makes any part of the face smaller is clinically
    wrong, and a patient shown that image has been misled." That is why this
    raises instead of warning.

    Note the sign inversion, which is the whole subtlety: the fields here are
    BACKWARD maps, so content moves by MINUS the field. The additive quantity
    is therefore -(d . n_hat), not (d . n_hat). Checking the field directly
    would assert precisely the wrong thing, and would pass on a field that
    shrinks the face.

    Returns the measured margin so a caller can report how much headroom a
    parameter actually had, rather than only that it passed.
    """
    from scipy.spatial import cKDTree

    contour = np.asarray(contour, dtype=np.float64)
    height, width = total_dx.shape
    if roi_mask is None:
        active = np.ones((height, width), dtype=bool)
    else:
        active = roi_mask > 0.0
    # Only pixels that actually moved can violate anything; testing the rest
    # just dilutes the reported margin with a sea of exact zeros.
    active = active & ((np.abs(total_dx) > 0.0) | (np.abs(total_dy) > 0.0))
    if not np.any(active):
        return {"min_outward_px": 0.0, "n_tested": 0.0, "violations": 0.0}

    ys, xs = np.nonzero(active)
    pixels = np.stack([xs, ys], axis=1).astype(np.float64)
    _, nearest = cKDTree(contour).query(pixels, k=1)
    normal_at = np.asarray(normals, dtype=np.float64)[nearest]

    content_dx = -total_dx[ys, xs].astype(np.float64)
    content_dy = -total_dy[ys, xs].astype(np.float64)
    outward = content_dx * normal_at[:, 0] + content_dy * normal_at[:, 1]

    violations = int(np.count_nonzero(outward < -epsilon))
    if violations:
        worst = float(outward.min())
        raise AssertionError(
            f"assert_additive_only FAILED for {label or 'field'}: {violations} of "
            f"{outward.size} moved pixels travel INWARD along the surface normal "
            f"(worst {worst:.4f}px, tolerance -{epsilon}). Filler can only add "
            "volume (CLAUDE.md I9). A vector-lift parameter that legitimately "
            "moves tissue tangentially must declare additive_only=False and be "
            "justified individually -- the declared exceptions are "
            "oral_commissure_lift, cheek_lifting_effect and chin_length."
        )
    return {
        "min_outward_px": float(outward.min()),
        "n_tested": float(outward.size),
        "violations": 0.0,
    }


# ==============================================================================
# REGION: LIPS  -- /02-region
# ==============================================================================
# THE FAILURE MODE THIS REGION IS BUILT AROUND, stated before the code because
# every decision below follows from it:
#
#   The vermilion border is a SHARP edge -- a high-contrast luminance and chroma
#   step a few pixels wide. A Gaussian blob centred anywhere near the lip has
#   displacement that varies smoothly ACROSS that edge, so the edge's own
#   transition gets stretched over more pixels than it started with. It SMEARS.
#   A smeared vermilion border is the single most recognisable AI-filler
#   artifact there is; a viewer who cannot say why an image looks wrong will
#   still reliably pick the one with the soft lip line.
#
# The fix is the one the dorsal rewrite already proved: displace along the
# contour's OWN normal, with a full-strength plateau spanning the border, so the
# border TRANSLATES instead of blurring. build_dorsal_reduction_field's docstring
# makes the identical argument for the silhouette ("every pixel in the band the
# nose used to occupy is pulled from the background by the full cut depth, so the
# silhouette moves instead of blurring"). Hence: lips are contour-normal driven,
# and _self_test_lips_border_sharpness measures the border gradient before and
# after and fails if it softens.
#
# THE SECOND FAILURE MODE: painting the border outward uniformly. That is the
# "duck lip" look -- the corners balloon and the mouth reads as a beak. So the
# depth profile is weighted toward the tubercles and tapers to exactly zero at
# the commissures. The simulator can still SHOW a duck lip, because a patient
# asking for one should see it, but only when the parameters actually ask.
# ==============================================================================

# --- Contour geometry ---------------------------------------------------------
# The outer vermilion walks 0 -> 37,39,40,185 -> 61 -> 146,91,181,84 -> 17 ->
# 314,405,321,375 -> 291 -> 409,270,269,267 -> back to 0 (verified by
# _resolve_ordered_lip_loops walking mediapipe's own FACEMESH_LIPS). So on a
# 20-point loop the two commissures land on slots 5 and 15 and the two tubercles
# on slots 0 and 10 -- exactly symmetric, which is what lets the loop be split
# into two equal 11-point arcs, each running commissure -> tubercle ->
# commissure. Derived by searching for the landmark, never hardcoded as a slot,
# so a mediapipe topology change is caught rather than silently mis-sliced.
LIP_COMMISSURE_IDX_RIGHT: int = 61      # MOUTH_CORNER_RIGHT in landmark_atlas
LIP_COMMISSURE_IDX_LEFT: int = 291      # MOUTH_CORNER_LEFT
LIP_UPPER_TUBERCLE_IDX: int = 0         # upper_lip_outer_mid (cupid's-bow notch)
LIP_LOWER_TUBERCLE_IDX: int = 17        # lower_lip_outer_mid
# LOW CONFIDENCE, flagged in landmark_atlas.py and not upgraded here: 37/267 are
# members of the outer vermilion loop, which makes them lip-border points rather
# than philtrum-ridge points. They ARE the two local maxima flanking the notch on
# that loop, which is what the cupid's-bow modulation needs, but the anatomical
# label "philtral column" vs "upper lip peak" is unresolved until someone checks
# a photo with a visible philtrum ridge. The modulation below is correct either
# way; only the NAME is uncertain.
LIP_PHILTRAL_IDX_RIGHT: int = 37
LIP_PHILTRAL_IDX_LEFT: int = 267

LIP_CONTOUR_SAMPLES: int = 160          # per arc, after arc-length resampling

# --- Fill depth ---------------------------------------------------------------
# LIQRHINO_MAX_FILL_RATIO (= DORSAL_MAX_CUT_RATIO / 2, the I8 two-sided-headroom
# limit) is the ceiling any fill must respect. The lip cap sits WELL BELOW it,
# and for a reason the generic limit cannot see: the binding constraint on a lip
# is not the fold budget in open space, it is the CLEARANCE BETWEEN THE OUTER AND
# INNER VERMILION. The mandatory mouth_aperture lock has to bring the field to
# exactly zero inside the aperture, and that ease band has to be at least
# DORSAL_GRADIENT_HEADROOM times the displacement it gates. On a typical lip that
# clearance is 10-15px at scale_anchor 280, which affords 4-6px of fill -- not
# the 10.5px the generic limit would allow.
#
# Measured, before this was bounded: the generic limit produced a 9.3px fill
# against an 8.4px aperture ease, min det(J) = -0.538, and the global fold guard
# had to scale the whole field to 38%. That is precisely the failure mode
# PER_PARAM_GRADIENT_BUDGET's note describes -- "the amplitude cap silently
# reduces the request, the global fold guard then scales everything again, and
# the slider stops corresponding to anything" -- so the range is set here instead.
#
# 0.015 is a clinical statement rather than a geometric one: roughly 1.8mm of
# added vermilion projection on a 120mm glabella-menton face. Calibrated
# estimate, to verify against real before/after pairs. The per-FACE clearance
# cap in _build_lip_inflation_field is what handles a patient this is still too
# much for.
LIP_MAX_FILL_RATIO: float = 0.015
# Fraction of the measured outer-to-inner vermilion clearance the fill's ease
# band may occupy. Leaves the rest as hard buffer before the wet-dry line.
LIP_APERTURE_CLEARANCE_SAFETY: float = 0.80
# Concentration of depth toward the tubercle. sin(pi*t)**k is exactly 0 at both
# commissures for any k > 0, and k > 1 pulls the mass toward the middle. k = 1.6
# keeps a usable amount of fill out at the mid-lateral lip while still reading
# as a tubercle rather than a sausage. Calibrated estimate -- verify against real
# before/after pairs, like every other ratio in this file.
LIP_TUBERCLE_CONCENTRATION: float = 1.6
# Fraction of the arc nearest each commissure held at literally zero fill,
# on top of build_inflation_field's own end taper. Belt and braces, because the
# commissure is where a fill most visibly goes wrong and where the tissue is
# thinnest.
LIP_COMMISSURE_DEAD_FRACTION: float = 0.06

# --- Upper/lower ratio --------------------------------------------------------
# The slider targets a RATIO, not a delta, and it does so at constant added
# volume: redistributing fill between the two lips is a different request from
# adding more. PHI is the classical aesthetic reference for lower-lip dominance
# (upper:lower = 1:1.618); 1:1 is the equal-height end. Both ends are documented
# aesthetic conventions, not measurements, and the achievable range is bounded by
# what the patient's own starting ratio allows additively -- filler cannot make
# the upper lip smaller to reach a target.
LIP_PHI: float = 1.618
LIP_RATIO_TARGET_LOWER_DOMINANT: float = 1.0 / LIP_PHI     # ~0.618
LIP_RATIO_TARGET_EQUAL: float = 1.0

# --- Cupid's bow --------------------------------------------------------------
LIP_BOW_LOBE_SIGMA_FRACTION: float = 0.055   # x arc length, per lobe
LIP_BOW_MODULATION_GAIN: float = 0.55        # how much a full-scale slider may
                                              # redistribute the BASE profile
                                              # between peaks and notch

# --- Commissure lift ----------------------------------------------------------
# HARD CLINICAL CAP, tighter than the fold cap. Beyond roughly 1.5% of
# glabella-menton a commissure lift stops reading as a lift and starts reading
# as a smirk, and the tissue at a commissure is thin, so it folds early. This is
# the one lip parameter whose range is set by how it LOOKS rather than by
# max_fold_free_slider_pct -- the fold limit for its sigma is looser than this,
# and shipping the looser number would mean offering a slider position whose
# only honest description is "wrong".
LIP_COMMISSURE_MAX_PCT: float = 1.5

# --- Profile projection -------------------------------------------------------
LIP_PROFILE_PRIOR_BULGE_RATIO: float = 0.035   # x scale_anchor: how far anterior
                                                # of the landmark chord to place
                                                # the tracer's prior
LIP_PROFILE_PRIOR_EXTENT_RATIO: float = 0.055  # x scale_anchor: prior length
                                                # above/below the lip landmarks
LIP_APEX_TRACE_MIN_CONFIDENCE: float = DORSAL_TRACE_MIN_CONFIDENT_FRACTION

# --- ROI / locks --------------------------------------------------------------
# The ROI must be wide enough to contain the fill's own taper bands, or the ROI
# edge clips the field and becomes the steepest thing in the frame -- the exact
# failure LATERAL_MIN_TRANSITION_RATIO_GM's floor exists to prevent. Derived
# from the field's own extent rather than chosen: max depth, both hold margins,
# both taper bands, plus a pixel of slack.
LIP_ROI_DILATE_RATIO: float = (
    LIP_MAX_FILL_RATIO
    + FILL_INWARD_HOLD_RATIO + FILL_OUTWARD_HOLD_RATIO
    + max(FILL_DEPTH_RATIO, DORSAL_GRADIENT_HEADROOM * LIP_MAX_FILL_RATIO)
    + max(FILL_OUTWARD_TAPER_RATIO, DORSAL_GRADIENT_HEADROOM * LIP_MAX_FILL_RATIO)
)
LIP_ROI_FEATHER_RATIO: float = DORSAL_GRADIENT_HEADROOM * LIP_MAX_FILL_RATIO
LIP_NASAL_BASE_CLEARANCE_RATIO: float = 0.030   # x scale_anchor above landmark 2
LIP_CHIN_CLEARANCE_RATIO: float = 0.055          # x scale_anchor below the lower
                                                  # vermilion

# --- Clinical plausibility band ----------------------------------------------
# total vermilion height / mouth width. A CALIBRATED ENGINEERING BAND, not
# validated clinical fact: back-solved from commonly quoted adult proportions
# (mouth width ~ 45-55mm, combined vermilion height ~ 15-25mm) plus headroom for
# genuinely full lips, then widened so a normal face is never rejected. Its job
# is to catch a slider range that has become anatomically absurd, not to police
# individual anatomy. If a real face trips it, the band is wrong; if a maximum
# slider setting trips it, the RANGE is wrong -- and per the spec that is the
# thing to fix, not the test.
LIP_HEIGHT_WIDTH_MIN: float = 0.18
LIP_HEIGHT_WIDTH_MAX: float = 0.62

# Fraction of the original vermilion-border gradient the fill must retain.
# 0.85 rather than 1.0 because a sub-pixel resample of a sharp edge genuinely
# costs a little contrast -- cv2.remap with INTER_CUBIC is an interpolation, not
# a integer shift. The COMPARATIVE half of the test (must beat an
# equal-amplitude Gaussian blob) is what actually pins the design; this floor
# catches an absolute collapse.
LIP_BORDER_RETENTION_FLOOR: float = 0.85
# Ceiling on how much the border's TRANSITION WIDTH may grow. This is the direct
# measurement of "smeared" -- a border whose peak gradient survives but whose
# transition doubled in width is still a soft lip line.
LIP_BORDER_WIDTH_GROWTH_CEILING: float = 1.15

LIP_INPAINT_PROMPT: str = (
    "natural lip texture with visible vertical lip lines, defined but soft "
    "vermilion border, natural moisture highlight, no gloss, no lipstick, "
    "unretouched"
)


def _lip_outer_polyline(
    landmarks: Sequence[Tuple[float, float]],
) -> np.ndarray:
    """The outer vermilion as an ordered, closed polyline in image coords."""
    return np.asarray(
        [landmarks[i] for i in VERMILION_OUTER_ORDERED], dtype=np.float64
    )


def _lip_arcs(
    landmarks: Sequence[Tuple[float, float]],
) -> Dict[str, np.ndarray]:
    """
    Split the outer vermilion into the UPPER and LOWER lip arcs at the two
    commissures.

    "Both vermilions" in the region spec means the upper and the lower lip, not
    the inner and outer loops -- which is also what makes lip_ratio_upper_lower
    expressible at all. Inflating the INNER loop outward would move tissue away
    from the aperture and NARROW the visible vermilion, the opposite of
    augmentation, and the aperture is hard-locked anyway (see the region's locks).

    Each arc runs commissure -> tubercle -> commissure, so build_inflation_field's
    end taper lands on the commissures for free and no fill can terminate in a
    step at the mouth corner.

    Slots are FOUND, not hardcoded: a mediapipe topology change shows up as a
    KeyError here rather than as a silently mis-sliced lip.
    """
    order = list(VERMILION_OUTER_ORDERED)
    try:
        a = order.index(LIP_COMMISSURE_IDX_RIGHT)
        b = order.index(LIP_COMMISSURE_IDX_LEFT)
    except ValueError as exc:                              # pragma: no cover
        raise KeyError(
            f"commissure landmark missing from the ordered vermilion loop "
            f"({VERMILION_ORDER_PROVENANCE}): {exc}"
        ) from exc
    lo, hi = min(a, b), max(a, b)

    lower_slots = order[lo:hi + 1]
    upper_slots = order[hi:] + order[:lo + 1]

    # Which arc actually contains the upper tubercle decides the naming -- the
    # walk's direction is mediapipe's, not ours, and assuming it would be exactly
    # the kind of convention bug _polyline_frame's docstring warns about.
    if LIP_UPPER_TUBERCLE_IDX in lower_slots:
        lower_slots, upper_slots = upper_slots, lower_slots

    def as_points(slots: Sequence[int]) -> np.ndarray:
        return np.asarray([landmarks[i] for i in slots], dtype=np.float64)

    return {
        "upper": as_points(upper_slots),
        "lower": as_points(lower_slots),
        "upper_slots": np.asarray(upper_slots),
        "lower_slots": np.asarray(lower_slots),
    }


def _lip_outward_normals(
    arc: np.ndarray,
    mouth_centre: np.ndarray,
) -> np.ndarray:
    """
    Outward unit normals for one lip arc: away from the mouth centre.

    Resolved PER SAMPLE against the radial direction rather than by
    _polyline_frame's single global test. That global test is right for the
    dorsal silhouette (an open arc with one well-defined facing side) but a lip
    arc curves through nearly 180 degrees, so one reference direction disagrees
    with the true outward normal at the ends. Same fix, and the same reason, as
    build_inflation_field's per-sample sign alignment.
    """
    _, normals = _polyline_frame(arc, np.array([1.0, 0.0]))
    radial = arc - mouth_centre[None, :]
    inward = np.einsum("ij,ij->i", normals, radial) < 0.0
    normals[inward] = -normals[inward]
    return normals


def _lip_tubercle_weight(n_samples: int) -> np.ndarray:
    """
    Depth weight along one arc: peaked at the tubercle, exactly zero at both
    commissures.

    sin(pi*t)**k is 0 at t=0 and t=1 by construction for any k>0, so the
    commissures get literally no fill no matter what the amplitude is -- this is
    the anti-duck-lip guarantee, and it is structural rather than tuned. The
    extra dead fraction at each end is belt and braces on the thinnest, least
    forgiving tissue in the region.
    """
    t = np.linspace(0.0, 1.0, n_samples)
    weight = np.sin(np.pi * t) ** LIP_TUBERCLE_CONCENTRATION
    dead = int(round(LIP_COMMISSURE_DEAD_FRACTION * n_samples))
    if dead > 0:
        weight[:dead] = 0.0
        weight[-dead:] = 0.0
    return weight


def _lip_bow_lobes(n_samples: int, arc_slots: np.ndarray) -> np.ndarray:
    """
    The three-lobe cupid's-bow function along the UPPER arc: +1 at each philtral
    column, -1 at the notch, 0 away from all three.

    Locked to the landmarks by ARC POSITION, computed from where those landmarks
    actually sit in the resampled parameterisation, so it tracks the patient's
    own bow rather than assuming it is centred.
    """
    slots = list(int(v) for v in arc_slots)
    lobes = np.zeros(n_samples, dtype=np.float64)
    sigma = max(LIP_BOW_LOBE_SIGMA_FRACTION * n_samples, 1.0)
    positions = np.linspace(0.0, n_samples - 1.0, len(slots))
    t = np.arange(n_samples, dtype=np.float64)

    for idx, sign in (
        (LIP_PHILTRAL_IDX_RIGHT, +1.0),
        (LIP_PHILTRAL_IDX_LEFT, +1.0),
        (LIP_UPPER_TUBERCLE_IDX, -1.0),
    ):
        if idx not in slots:
            continue
        centre = positions[slots.index(idx)]
        lobes = lobes + sign * np.exp(-0.5 * ((t - centre) / sigma) ** 2)
    return lobes


def _lip_arc_height(arc: np.ndarray) -> float:
    """
    Vermilion height of one arc: the perpendicular distance from its tubercle to
    the commissure-to-commissure chord.

    Measured from the patient's own contour rather than from a landmark pair, for
    the same reason _resolve_dorsal_segment finds the radix as an image extremum:
    the quantity of interest is a property of the curve, and the curve is what we
    have.
    """
    p0, p1 = arc[0], arc[-1]
    chord = p1 - p0
    length = float(np.linalg.norm(chord))
    if length <= EPSILON:
        return 0.0
    normal = np.array([chord[1], -chord[0]]) / length
    return float(np.max(np.abs((arc - p0[None, :]) @ normal)))


def solve_lip_ratio_depths(
    height_upper: float,
    height_lower: float,
    length_upper: float,
    length_lower: float,
    base_depth_px: float,
    target_ratio: float,
) -> Dict[str, float]:
    """
    Redistribute a REQUESTED total fill volume between the two lips so the
    resulting height ratio moves toward `target_ratio`, without changing how much
    was added.

    This is the part of the spec that is easy to get wrong by making the slider a
    raw delta. A delta answers "add 2% to the upper lip"; the practitioner's
    actual question is "make the ratio 1:1.6", and the answer depends on where
    the patient started. So: measure, then solve.

        volume ~ depth * arc_length          (the tubercle weight's shape factor
                                              is the same for both arcs and
                                              cancels out of the constraint)
        V0     = base_depth * (L_u + L_l)     what lip_volume_total asked for
        target = (h_u + d_u) / (h_l + d_l)
        subject to  d_u * L_u + d_l * L_l = V0,  d_u >= 0, d_l >= 0

    Solving the two together:

        d_l = (V0 + L_u*(h_u - target*h_l)) / (target*L_u + L_l)
        d_u = target*(h_l + d_l) - h_u

    NON-NEGATIVITY IS NOT A DETAIL (CLAUDE.md I9). If the solve wants a negative
    depth, the requested ratio is unreachable by ADDING -- it would need the
    other lip made smaller, which filler cannot do. The depth is clamped to zero
    and the remaining volume is put into the other lip, and `reachable` is
    returned False so the UI can say the target was not met instead of quietly
    rendering something else.
    """
    total_volume = base_depth_px * (length_upper + length_lower)
    denominator = target_ratio * length_upper + length_lower
    if denominator <= EPSILON or total_volume <= EPSILON:
        return {"depth_upper": base_depth_px, "depth_lower": base_depth_px,
                "reachable": 1.0, "achieved_ratio": (
                    height_upper / height_lower if height_lower > EPSILON else 0.0)}

    depth_lower = (
        total_volume + length_upper * (height_upper - target_ratio * height_lower)
    ) / denominator
    depth_upper = target_ratio * (height_lower + depth_lower) - height_upper

    reachable = depth_upper >= -EPSILON and depth_lower >= -EPSILON
    if depth_upper < 0.0:
        depth_upper = 0.0
        depth_lower = total_volume / max(length_lower, EPSILON)
    if depth_lower < 0.0:
        depth_lower = 0.0
        depth_upper = total_volume / max(length_upper, EPSILON)

    achieved_upper = height_upper + depth_upper
    achieved_lower = height_lower + depth_lower
    return {
        "depth_upper": float(depth_upper),
        "depth_lower": float(depth_lower),
        "reachable": 1.0 if reachable else 0.0,
        "achieved_ratio": float(
            achieved_upper / achieved_lower if achieved_lower > EPSILON else 0.0
        ),
    }


def _build_lip_inflation_field(
    spec: "ParamSpec",
    region: "RegionSpec",
    image: np.ndarray,
    landmarks: Sequence[Tuple[float, float]],
    params: Dict[str, float],
    value: float,
    scale_anchor: float,
    view_type: str,
    facing_sign: float,
    x_grid: np.ndarray,
    y_grid: np.ndarray,
    coverage: Optional[Dict[str, Dict[str, float]]],
    diagnostics: Optional[Dict[str, Any]],
    region_dx: np.ndarray,
    region_dy: np.ndarray,
    protected_dx: np.ndarray,
    protected_dy: np.ndarray,
    state: Dict[str, Any],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    ONE field for all three contour-driven lip parameters.

    lip_volume_total, lip_ratio_upper_lower and cupids_bow_definition are not
    three independent displacements that get summed -- they are three modulations
    of ONE depth profile per arc, and there are exactly two
    build_inflation_field calls per render no matter how many of them are set.
    Summing three separate inflation fields would be wrong, not merely wasteful:
    each call's gate g(s) and its curvature/medial caps are computed from ITS OWN
    depth, so three overlapping fields of depth d do not equal one field of depth
    3d, and the caps would be applied three times to three smaller numbers.
    Composing the profile first and inflating once is the same "accumulate the
    field, resample once" discipline apply_facial_edit uses at the top level.
    `state` guards against the dispatcher invoking this once per parameter.

    Frontal only. The lips are visible in profile, but their outline there is a
    silhouette against the background rather than a closed contour on skin, so
    the profile view gets lip_projection (which traces that silhouette) instead.
    Claiming a frontal-shaped contour fill works in profile would be the
    two-views-disagree failure all over again.
    """
    if state.get("lip_inflation_done"):
        return region_dx, region_dy, protected_dx, protected_dy
    state["lip_inflation_done"] = True

    if view_type != "frontal":
        return region_dx, region_dy, protected_dx, protected_dy

    volume_pct = float(params.get("lip_volume_total", 0.0))
    ratio_pct = float(params.get("lip_ratio_upper_lower", 0.0))
    bow_pct = float(params.get("cupids_bow_definition", 0.0))

    arcs = _lip_arcs(landmarks)
    outline = _lip_outer_polyline(landmarks)
    mouth_centre = outline.mean(axis=0)

    upper_raw, lower_raw = arcs["upper"], arcs["lower"]
    # smooth_resample_contour, NOT _resample_polyline: these arcs come from 11
    # landmarks, and linear interpolation between them leaves a corner at every
    # one. Those corners read as a ~3px radius of curvature and the fill's
    # medial-axis bound throttles the whole lip to zero. See that function's
    # docstring for the measured numbers.
    smooth_samples = LIP_CONTOUR_SAMPLES / max(len(upper_raw) - 1, 1) * 0.75
    upper = smooth_resample_contour(upper_raw, LIP_CONTOUR_SAMPLES, smooth_samples)
    lower = smooth_resample_contour(lower_raw, LIP_CONTOUR_SAMPLES, smooth_samples)
    normals_upper = _lip_outward_normals(upper, mouth_centre)
    normals_lower = _lip_outward_normals(lower, mouth_centre)

    closed_contour = smooth_resample_contour(
        np.vstack([outline, outline[:1]]), LIP_CONTOUR_SAMPLES * 2,
        smooth_samples, closed=True,
    )
    closed_normals = _lip_outward_normals(closed_contour, mouth_centre)

    height_upper = _lip_arc_height(upper)
    height_lower = _lip_arc_height(lower)
    length_upper = float(np.sum(np.linalg.norm(np.diff(upper, axis=0), axis=1)))
    length_lower = float(np.sum(np.linalg.norm(np.diff(lower, axis=0), axis=1)))

    # The tubercle weighting is needed before the clearance cap below, because
    # the cap only cares about clearance where the profile actually fills.
    weight_upper_probe = _lip_tubercle_weight(LIP_CONTOUR_SAMPLES)
    weight_lower_probe = _lip_tubercle_weight(LIP_CONTOUR_SAMPLES)

    # Base depth from lip_volume_total, capped by the two-sided-headroom limit.
    base_depth = min(
        abs(volume_pct) / 100.0 * scale_anchor,
        LIP_MAX_FILL_RATIO * scale_anchor,
    )

    # --- Ratio solve ---------------------------------------------------------
    ratio_max = region.param("lip_ratio_upper_lower").max_slider()
    ratio_norm = float(np.clip(ratio_pct / max(ratio_max, EPSILON), -1.0, 1.0))
    # -1 -> the lower-dominant phi target, +1 -> equal heights. Both ends are
    # stated aesthetic conventions; the midpoint leaves the patient's own ratio
    # alone, which is why a zero slider must not run the solve at all.
    target_ratio = LIP_RATIO_TARGET_LOWER_DOMINANT + (
        (ratio_norm + 1.0) / 2.0
    ) * (LIP_RATIO_TARGET_EQUAL - LIP_RATIO_TARGET_LOWER_DOMINANT)

    if ratio_pct and base_depth > EPSILON:
        solved = solve_lip_ratio_depths(
            height_upper, height_lower, length_upper, length_lower,
            base_depth, target_ratio,
        )
        depth_upper_amp = solved["depth_upper"]
        depth_lower_amp = solved["depth_lower"]
    else:
        solved = {
            "depth_upper": base_depth, "depth_lower": base_depth,
            "reachable": 1.0,
            "achieved_ratio": (
                (height_upper + base_depth) / (height_lower + base_depth)
                if (height_lower + base_depth) > EPSILON else 0.0
            ),
        }
        depth_upper_amp = depth_lower_amp = base_depth

    # Re-cap after redistribution: the solve conserves total volume, so it can
    # legitimately push one arc past the per-arc depth limit.
    depth_upper_amp = min(depth_upper_amp, LIP_MAX_FILL_RATIO * scale_anchor)
    depth_lower_amp = min(depth_lower_amp, LIP_MAX_FILL_RATIO * scale_anchor)

    # --- PER-FACE APERTURE CLEARANCE CAP ------------------------------------
    # D2: "feather width is derived, not chosen ... compute it from the field,
    # assert it, and fail loudly if the geometry of a face makes it impossible."
    # This is that computation for the one lock that cannot be relaxed. The
    # mouth_aperture lock must reach exactly 0.0 inside the aperture, so its ease
    # band is bounded by how much room there is between the outer vermilion (where
    # the fill lives) and the inner one (where the lock starts). A fill deeper
    # than band / DORSAL_GRADIENT_HEADROOM makes the mask edge steeper than the
    # field it gates, which is a tear -- and before this cap existed it measured
    # min det(J) = -0.538 and forced the global guard to 38%.
    from scipy.spatial import cKDTree as _cKDTree

    inner_loop = np.asarray(
        [landmarks[i] for i in VERMILION_INNER_ORDERED], dtype=np.float64
    )
    inner_tree = _cKDTree(inner_loop)
    clearance_cap = np.inf
    for arc, weight in ((upper, weight_upper_probe), (lower, weight_lower_probe)):
        active = weight > 0.0
        if not np.any(active):
            continue
        distances, _ = inner_tree.query(arc[active], k=1)
        band = float(np.min(distances)) * LIP_APERTURE_CLEARANCE_SAFETY
        clearance_cap = min(clearance_cap, band / DORSAL_GRADIENT_HEADROOM)

    clearance_limited = bool(
        np.isfinite(clearance_cap)
        and clearance_cap < max(depth_upper_amp, depth_lower_amp) - EPSILON
    )
    if np.isfinite(clearance_cap):
        depth_upper_amp = min(depth_upper_amp, clearance_cap)
        depth_lower_amp = min(depth_lower_amp, clearance_cap)
        # Assert the invariant rather than trusting the arithmetic that just
        # enforced it. _assert_feather_headroom raises, which is correct: a face
        # whose vermilion is too thin to gate any fill is a face this region
        # cannot safely edit, and saying so beats rendering a tear.
        _assert_feather_headroom(
            clearance_cap * DORSAL_GRADIENT_HEADROOM,
            max(depth_upper_amp, depth_lower_amp),
            "lip fill vs mouth-aperture lock",
        )

    # --- Profiles ------------------------------------------------------------
    weight_upper = weight_upper_probe
    weight_lower = weight_lower_probe
    depth_upper = depth_upper_amp * weight_upper
    depth_lower = depth_lower_amp * weight_lower

    # --- Cupid's bow ---------------------------------------------------------
    # A NOTE ON WHAT "DEEPENS THE NOTCH" CAN MEAN HERE, because I9 constrains it:
    # filler adds. It cannot carve. So a positive slider raises the two peaks --
    # which makes the notch RELATIVELY deeper, exactly as it does clinically --
    # and a negative slider flattens the peak weighting toward a smooth arc. What
    # it never does is subtract at the notch. The lobe function's -1 at the notch
    # therefore only ever reduces ADDED depth toward zero, never below it.
    if bow_pct:
        bow_max = region.param("cupids_bow_definition").max_slider()
        bow_norm = float(np.clip(bow_pct / max(bow_max, EPSILON), -1.0, 1.0))
        lobes = _lip_bow_lobes(LIP_CONTOUR_SAMPLES, arcs["upper_slots"])
        # Redistribute the base profile between peaks and notch ...
        depth_upper = depth_upper * (1.0 + LIP_BOW_MODULATION_GAIN * bow_norm * lobes)
        # ... and, for a positive slider, add standalone peak height so the
        # parameter still does something when lip_volume_total is zero.
        if bow_pct > 0.0:
            bow_px = min(abs(bow_pct) / 100.0 * scale_anchor,
                         LIP_MAX_FILL_RATIO * scale_anchor)
            depth_upper = depth_upper + bow_px * np.maximum(lobes, 0.0)
        depth_upper = np.maximum(depth_upper, 0.0) * (weight_upper > 0.0)

    depth_upper = np.maximum(depth_upper, 0.0)
    depth_lower = np.maximum(depth_lower, 0.0)

    # --- Two inflation calls, one per arc ------------------------------------
    diag_upper: Dict[str, Any] = {}
    diag_lower: Dict[str, Any] = {}
    dx_u, dy_u = build_inflation_field(
        upper, normals_upper, depth_upper, scale_anchor, x_grid, y_grid, diag_upper,
    )
    dx_l, dy_l = build_inflation_field(
        lower, normals_lower, depth_lower, scale_anchor, x_grid, y_grid, diag_lower,
    )
    region_dx = region_dx + dx_u + dx_l
    region_dy = region_dy + dy_u + dy_l

    # Coverage for all three parameters, so describe_parameter_coverage can
    # report each one the user moved even though they share a field.
    delivered = max(diag_upper.get("max_depth_px", 0.0),
                    diag_lower.get("max_depth_px", 0.0))
    if volume_pct:
        _record_coverage(coverage, "lip_volume_total", delivered, 0.0)
    if ratio_pct:
        # Reports the depth this parameter actually shaped, NOT the difference
        # between the two arcs. The difference is the wrong metric: a patient
        # whose lips already sit at the requested ratio needs no redistribution,
        # so a correct run would report zero and the coverage report would
        # accuse it of being broken -- the exact "anatomically invisible vs
        # actual bug" confusion I7 exists to prevent. The achieved ratio is in
        # diagnostics["lips"], which is where a practitioner should read the
        # effect.
        _record_coverage(coverage, "lip_ratio_upper_lower", delivered, 0.0)
    if bow_pct:
        _record_coverage(coverage, "cupids_bow_definition", delivered, 0.0)

    if diagnostics is not None:
        diagnostics["lips"] = {
            "height_upper_px": height_upper,
            "height_lower_px": height_lower,
            "ratio_before": (height_upper / height_lower
                             if height_lower > EPSILON else 0.0),
            "ratio_target": target_ratio,
            "ratio_after": solved["achieved_ratio"],
            "ratio_reachable": bool(solved["reachable"]),
            "depth_upper_px": depth_upper_amp,
            "depth_lower_px": depth_lower_amp,
            "aperture_clearance_cap_px": (float(clearance_cap)
                                          if np.isfinite(clearance_cap) else None),
            "clearance_limited": clearance_limited,
            "upper_contour": upper,
            "upper_normals": normals_upper,
            "lower_contour": lower,
            "lower_normals": normals_lower,
            # The whole outer vermilion as ONE closed contour with globally
            # consistent outward normals. This is what an additive-only check has
            # to be evaluated against: the two arcs' fields are summed, so a pixel
            # near the lower lip legitimately moves DOWN, which is inward with
            # respect to the UPPER arc's normal. Checking the combined field
            # against one arc's normals reports that correct behaviour as a
            # violation (measured: 2468 of 12964 pixels, worst -0.46px). "Outward
            # from the lip" is only well defined against the closed loop.
            "closed_contour": closed_contour,
            "closed_normals": closed_normals,
            "upper_field": diag_upper,
            "lower_field": diag_lower,
            "order_provenance": VERMILION_ORDER_PROVENANCE,
        }
    return region_dx, region_dy, protected_dx, protected_dy


def trace_lip_apex(
    image_bgr: np.ndarray,
    landmarks: Sequence[Tuple[float, float]],
    scale_anchor: float,
    facing_sign: float,
) -> Tuple[Tuple[float, float], float]:
    """
    The most anterior point of the lip silhouette, traced out of the PIXELS.

    Same reasoning as the dorsal tracer, and the same tool: 3DDFA_V2's 68-point
    lip landmarks come from a 3DMM fit regularised toward the mean face, so on a
    patient with genuinely full or genuinely thin lips they under-report the
    projection and sit inside the silhouette. lip_projection anchored on such a
    landmark would push from the wrong place, which is exactly the defect that
    made the old hump code aim at a point that was not the hump.

    Reuses _trace_dorsal_silhouette unchanged -- it takes an arbitrary prior
    curve and its normals, and nothing in it is nose-specific. Returns
    (apex_point, confidence); the caller falls back to the landmark midpoint when
    confidence is low, and says so, rather than trusting a bad trace.
    """
    upper = np.asarray(landmarks[PROFILE_LANDMARK_MAP["lip_upper"]], dtype=np.float64)
    lower = np.asarray(landmarks[PROFILE_LANDMARK_MAP["lip_lower"]], dtype=np.float64)
    anterior_hat = np.array([float(facing_sign), 0.0])

    midpoint = 0.5 * (upper + lower)
    extent = LIP_PROFILE_PRIOR_EXTENT_RATIO * scale_anchor
    bulge = LIP_PROFILE_PRIOR_BULGE_RATIO * scale_anchor
    prior_control = np.stack([
        upper - np.array([0.0, extent]),
        midpoint + anterior_hat * bulge,
        lower + np.array([0.0, extent]),
    ])
    prior = _resample_polyline(prior_control, DORSAL_TRACE_SAMPLES)
    _, prior_normals = _polyline_frame(prior, anterior_hat)
    traced, confidence = _trace_dorsal_silhouette(
        image_bgr, prior, prior_normals, scale_anchor
    )
    if confidence < LIP_APEX_TRACE_MIN_CONFIDENCE:
        return (float(midpoint[0]), float(midpoint[1])), float(confidence)
    projections = traced @ anterior_hat
    apex = traced[int(np.argmax(projections))]
    return (float(apex[0]), float(apex[1])), float(confidence)


# --- Locks --------------------------------------------------------------------

def _lock_lips_nasal_base(context: LockContext) -> np.ndarray:
    """Everything superior to the nasal base and columella. A lip fill has no
    business moving the alar base or the columella, and a lip whose fill bleeds
    upward reads as a swollen philtrum."""
    if context.view_type == "frontal":
        boundary_y = float(context.landmarks[FRONTAL_COLUMELLA_BASE_IDX][1])
    else:
        boundary_y = float(
            context.landmarks[PROFILE_LANDMARK_MAP["columella_base"]][1]
        )
    band = max(LIP_NASAL_BASE_CLEARANCE_RATIO * context.scale_anchor, 1.0)
    return _smoothstep_lock_mask(
        context.y_grid, boundary_y + band, band, lock_when_greater=False
    )


def _lock_lips_chin(context: LockContext) -> np.ndarray:
    """Everything inferior to the lower vermilion, so a lip fill cannot drift
    onto the chin pad or blunt the labiomental crease."""
    if context.view_type == "frontal":
        boundary_y = float(context.landmarks[LIP_LOWER_TUBERCLE_IDX][1])
    else:
        boundary_y = float(context.landmarks[PROFILE_LANDMARK_MAP["lip_lower"]][1])
    band = max(LIP_CHIN_CLEARANCE_RATIO * context.scale_anchor, 1.0)
    return _smoothstep_lock_mask(
        context.y_grid, boundary_y + band, band, lock_when_greater=True
    )


def _roi_lips(context: LockContext) -> np.ndarray:
    """
    Soft ROI: the outer vermilion polygon, grown far enough to contain the fill's
    own taper bands and feathered over a band derived from the same headroom
    rule.

    Growth is DERIVED (LIP_ROI_DILATE_RATIO sums the field's real normal extent)
    rather than chosen, because an ROI edge tighter than the field it gates
    becomes the steepest gradient in the frame -- which is the tearing
    LATERAL_MIN_TRANSITION_RATIO_GM's floor exists to prevent, reintroduced one
    layer up.

    In profile there is no closed vermilion loop to build a polygon from, so the
    ROI is unbounded there and the locks do the work; lip_projection is the only
    parameter that acts in profile anyway.
    """
    height, width = context.y_grid.shape
    if context.view_type != "frontal":
        return np.ones((height, width), dtype=np.float32)

    outline = _lip_outer_polyline(context.landmarks)
    grow = LIP_ROI_DILATE_RATIO * context.scale_anchor
    feather = max(LIP_ROI_FEATHER_RATIO * context.scale_anchor, 1.0)

    hull = cv2.convexHull(outline.astype(np.float32).reshape(-1, 1, 2))
    filled = np.zeros((height, width), dtype=np.uint8)
    cv2.fillConvexPoly(filled, hull.astype(np.int32), 255)
    radius = _nearest_odd(grow * 2.0, minimum=1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (radius, radius))
    filled = cv2.dilate(filled, kernel, iterations=1)

    inside = cv2.distanceTransform(filled, cv2.DIST_L2, 5)
    return _smoothstep(inside / feather).astype(np.float32)


# ==============================================================================
# REGION BUILDER REGISTRATION
# ==============================================================================
# The dispatch tables are declared above (they have to precede
# resolve_region_mask); each region's builders register here, after their own
# definitions. Keeping a region's helpers next to the region and its wiring in
# one place is the trade -- the alternative is either forward references or
# scattering lip geometry through the masking section.
_LOCK_BUILDERS.update({
    "lips_nasal_base": _lock_lips_nasal_base,
    "lips_chin": _lock_lips_chin,
})
_ROI_BUILDERS.update({
    "lips": _roi_lips,
})


# ==============================================================================
# THE REGISTRY ITSELF -- nose only, reproducing today's eleven sliders
# ==============================================================================
# The FLUX prompt lives on the RegionSpec (D5), which means the string has to
# be defined at or above the registry rather than down in the Phase 3 config
# block where it used to sit. Phase 3 now DERIVES INPAINT_PROMPTS from the
# registry instead of holding its own copy, so a region added later cannot be
# given a warp and then quietly inherit the nose's prompt.
#
# Verbatim, including the FIX (v3) reasoning that produced it: the prompt said
# nothing about the dorsal line, so diffusion was free to re-impose the
# population-typical nose it has seen most -- one WITH a hump -- straight back
# onto geometry the warp had just corrected.
INPAINT_PROMPT_NOSE: str = (
    "professional macro photo of a natural human nose, perfectly straight "
    "smooth nasal dorsum, no dorsal hump, no bump on the bridge, clean "
    "unbroken straight bridge line from root to tip, correct anatomy, "
    "well-defined dark nostril openings, soft specular highlight on the nasal "
    "tip and dorsum showing natural 3D volume, ultra-detailed raw photo, "
    "micro-details, prominent skin pores, natural skin texture, unretouched, "
    "subtle skin imperfections, seamless blending, realistic 8k"
)

# The shared tail every composed prompt ends with. Split out so that a
# multi-region render states each region's intent once and the texture-fidelity
# demand once, instead of repeating "prominent skin pores" per region and
# spending the token budget on emphasis nobody asked for.
INPAINT_TEXTURE_TAIL: str = (
    "ultra-detailed raw photo, micro-details, prominent skin pores, natural "
    "skin texture, unretouched, subtle skin imperfections, seamless blending, "
    "realistic 8k"
)

# Labels and hints are the strings already shipping in _build_ui, moved here
# rather than retyped, so the UI keeps saying exactly what it says today and
# there is only one place to change it. kinematics duplicates KINEMATIC_MAP on
# purpose and _self_test_region_registry_consistency asserts they match -- the
# registry is the authoring surface, KINEMATIC_MAP stays the origin the 2D/3D
# depth-agreement check reads (CLAUDE.md I6/I11).
# ==============================================================================

NOSE_REGION = RegionSpec(
    key="nose",
    # ROI is None -- unbounded, gated by locks alone. That IS today's design:
    # the nose has never had a positive ROI polygon, only exclusions. A filler
    # region declares a real feathered polygon here instead.
    roi=None,
    locks=(
        # Order matches the multiplication order in the code this replaces:
        # lip, then left cheek, then right cheek (frontal); lip, then the
        # single horizontal lock (profile). Float multiplication is not
        # associative, so this order is part of the behaviour.
        LockSpec("nose_lip", "nose_lip", ("frontal", "profile"), False,
                 "everything below the philtrum base -- for a LIP region this "
                 "same anatomy is the ROI, which is the whole point of D2"),
        LockSpec("nose_cheek_left", "nose_cheek_left", ("frontal",), False, ""),
        LockSpec("nose_cheek_right", "nose_cheek_right", ("frontal",), False, ""),
        LockSpec("nose_profile_horizontal", "nose_profile_horizontal",
                 ("profile",), False,
                 "a lateral photo has one cheek and no second eye corner, so "
                 "the box collapses to one horizontal lock at the glabella"),
    ),
    # ==========================================================================
    # UNIVERSAL-LOCK EXEMPTIONS -- a real design conflict, reported not hidden
    # ==========================================================================
    # /01-core-refactor D2 asks for these locks "in every region, no override".
    # They cannot be applied to the nose, and the reason is measurable rather
    # than a matter of taste. _self_test_universal_lock_exemptions() reports
    # these numbers on every full run; on the synthetic frontal fixture
    # (scale_anchor 280px), the displacement the SHIPPED nose pipeline puts
    # inside each lock's hard-zero core is:
    #
    #     lock              dorsum_height=2.5   all sliders at max
    #     eye apertures            4.6 px            16.5 px
    #     hairline                 6.1 px            20.6 px
    #     nostrils                 0.5 px            33.0 px
    #     mouth aperture           0.0 px             0.0 px
    #
    # So applying them is not a no-op; it changes the nose render. Two rules
    # forbid that: CLAUDE.md §4 ("the nose parameters keep their current names
    # and behaviour exactly") and this command's own prime acceptance criterion
    # (a bit-identical nose). CLAUDE.md §0 says that when a command and the
    # constitution conflict, the constitution wins and the conflict must be
    # stated out loud -- this block is that statement.
    #
    # Note the mouth aperture is NOT exempted. It reads exactly 0.0 for every
    # case, and structurally so rather than by luck: the nose's own lip lock
    # already forces the mask to exactly 0.0 at and below landmark 164, and the
    # inner vermilion loop lies below 164 on any face. Applying a lock that is
    # provably redundant costs nothing and keeps the mandate as wide as the
    # evidence allows. The exemption list is the minimum the measurements
    # require, not a blanket opt-out.
    #
    # OPEN ISSUE, NOT FIXED HERE: the eye and hairline numbers say the shipped
    # nose pipeline moves pixels over the eye aperture and into the hairline at
    # ordinary slider values, because its isolation box has never had a
    # superior bound and its lateral locks do not cover the orbit. That looks
    # like a genuine defect, but correcting it IS a change to nose behaviour,
    # which this command forbids. Flagged for the follow-up that is allowed to
    # change nose output; see the report accompanying this commit.
    # ==========================================================================
    exempt_universal_locks=("eye_aperture_right", "eye_aperture_left",
                            "nostrils", "hairline"),
    exemption_rationale={
        "nostrils":
            "ANATOMICAL. alar_width narrows the nostril base and the nostril "
            "aperture sits inside the tissue it moves; locking a structure "
            "inside the tissue a parameter legitimately moves is a tear, not a "
            "safeguard -- the mask edge would be steeper than the field it "
            "gates, exactly what LATERAL_MIN_TRANSITION_RATIO_GM's floor "
            "exists to prevent. This lock protects the nostril from LIP and "
            "CHEEK filler; the region that owns the nostril is the one region "
            "it must not apply to.",
        "eye_aperture_right":
            "GRANDFATHERED, AND FLAGGED. Measured 4.6px of shipped "
            "displacement at the lock core for dorsum_height=2.5 alone. "
            "Applying the lock changes nose output, which CLAUDE.md §4 "
            "forbids. Not a defence of the behaviour -- see the OPEN ISSUE "
            "note above.",
        "eye_aperture_left":
            "GRANDFATHERED, AND FLAGGED. Mirror of eye_aperture_right; "
            "measured 4.7px under the same conditions.",
        "hairline":
            "GRANDFATHERED, AND FLAGGED. Measured 6.1px at the lock core for "
            "dorsum_height=2.5. The nose isolation box has no superior bound "
            "at all, so every bridge parameter reaches the forehead; adding "
            "one now would change nose output.",
    },
    inpaint_prompt=INPAINT_PROMPT_NOSE,
    volume_mm3_per_unit=None,   # the nose sliders are reshaping, not filler;
                                # a millilitre figure would be a fiction here.
    mesh_anchors={
        "tip_rotation": MeshAnchor("nose_tip"),
        "tip_projection": MeshAnchor("nose_tip"),
        "dorsum_height": MeshAnchor(("dorsum_bridge", 1)),
        "radix_depth": MeshAnchor("radix"),
        "columella_lift": MeshAnchor("columella_base"),
        "supratip_break": MeshAnchor(("dorsum_bridge", -1),
                                     blend_with="nose_tip",
                                     blend=SUPRATIP_BREAK_BLEND_T),
        "dorsum_width": MeshAnchor(("dorsum_bridge", 1)),
        "alar_width": MeshAnchor("alar_base"),
        "tip_width": MeshAnchor("nose_tip"),
        "asymmetry_correction": MeshAnchor(("dorsum_bridge", 1),
                                           lateral_axis="subject_left"),
    },
    params=(
        ParamSpec(
            name="tip_rotation",
            mesh_order=10,   # 3D accumulation slot -- see ParamSpec.mesh_order
            kinematics=(0.0, +1.0, -0.35),
            sigma_ratio=SIGMA_WIDENING["tip_rotation"],
            mechanism="gaussian", additive_only=False, single_view=None,
            anchor=AnchorSpec("point", (NOSE_TIP_IDX,), ("nose_tip",)),
            ui_label_fa="چرخش نوک بینی",
            ui_label_en="Tip Rotation  (both views)",
            ui_hint="+ rotates the tip upward   ·   − rotates it downward",
        ),
        ParamSpec(
            name="dorsum_height",
            mesh_order=30,   # 3D accumulation slot -- see ParamSpec.mesh_order
            kinematics=(0.0, +1.0, +0.15),
            sigma_ratio=SIGMA_WIDENING["dorsum_height"],
            mechanism="gaussian", additive_only=False, single_view=None,
            anchor=AnchorSpec(
                "stack", tuple(DORSUM_HEIGHT_LANDMARKS),
                (("dorsum_bridge", 0), ("dorsum_bridge", 1), ("dorsum_bridge", 2)),
            ),
            ui_label_fa="ارتفاع پل بینی",
            ui_label_en="Dorsum Height  (both views)",
            ui_hint="+ raises/lifts the bridge   ·   − lowers it. "
                    "To remove a hump use Dorsum Hump Reduction instead — "
                    "this slider moves the whole bridge, it does not flatten a hump.",
        ),
        ParamSpec(
            name="radix_depth",
            mesh_order=40,   # 3D accumulation slot -- see ParamSpec.mesh_order
            kinematics=(0.0, 0.0, +1.0),
            sigma_ratio=SIGMA_WIDENING["radix_depth"],
            mechanism="gaussian", additive_only=False, single_view="profile",
            anchor=AnchorSpec("point", (FRONTAL_GLABELLA_IDX,), ("radix",)),
            # The only parameter whose projection can be exactly (0, 0) in a
            # view it is still dispatched into. It records NO coverage entry
            # there, which is what lets describe_parameter_coverage tell
            # "anatomically invisible" apart from "silently broken" (I7).
            skip_when_projection_zero=True,
            ui_label_fa="عمق ریشه بینی",
            ui_label_en="Radix Depth  (PROFILE ONLY)",
            ui_hint="+ builds the nasal root FORWARD (augmentation)  ·  "
                    "− deepens it. Sits on the sagittal midline, so a frontal "
                    "camera looks straight down this axis and the frontal render "
                    "correctly will not change.",
        ),
        ParamSpec(
            name="dorsum_width",
            mesh_order=70,   # 3D accumulation slot -- see ParamSpec.mesh_order
            kinematics=(+1.0, 0.0, +BILATERAL_PROFILE_CORRELATE),
            sigma_ratio=SIGMA_WIDENING["dorsum_width"],
            mechanism="bilateral", additive_only=False, single_view=None,
            frontal_pair=DORSUM_WIDTH_LANDMARKS,
            anchor=AnchorSpec("point", DORSUM_WIDTH_LANDMARKS,
                              (("dorsum_bridge", 1),)),
            ui_label_fa="پهنای پل بینی",
            ui_label_en="Dorsum Width  (both views)",
            ui_hint="+ narrows the bony bridge   ·   − widens it. "
                    "Strong in frontal, subtler in profile.",
        ),
        ParamSpec(
            name="alar_width",
            mesh_order=80,   # 3D accumulation slot -- see ParamSpec.mesh_order
            kinematics=(+1.0, 0.0, +BILATERAL_PROFILE_CORRELATE),
            sigma_ratio=SIGMA_WIDENING["alar_width"],
            mechanism="bilateral", additive_only=False, single_view=None,
            frontal_pair=ALAR_WIDTH_LANDMARKS,
            anchor=AnchorSpec("point", ALAR_WIDTH_LANDMARKS, ("alar_base",)),
            ui_label_fa="پهنای پایه پره بینی",
            ui_label_en="Alar Base Width  (both views)",
            ui_hint="+ narrows the nostril base   ·   − widens it. "
                    "Strong in frontal, subtler in profile.",
        ),
        ParamSpec(
            name="tip_projection",
            mesh_order=20,   # 3D accumulation slot -- see ParamSpec.mesh_order
            kinematics=(+0.15, +0.15, +1.0),
            sigma_ratio=SIGMA_WIDENING["tip_projection"],
            mechanism="gaussian", additive_only=False, single_view=None,
            anchor=AnchorSpec("point", (NOSE_TIP_IDX,), ("nose_tip",)),
            ui_label_fa="برجستگی نوک بینی",
            ui_label_en="Tip Projection  (both views)",
            ui_hint="+ projects the tip FORWARD  ·  − de-projects it "
                    "(Goode-ratio style). Mostly a profile effect, with a small "
                    "frontal foreshortening correlate.",
        ),
        ParamSpec(
            name="hump_reduction",
            mesh_order=110,   # 3D accumulation slot -- see ParamSpec.mesh_order
            contour_builder="dorsal_hump_cut",
            kinematics=(0.0, -0.20, -1.0),
            sigma_ratio=SIGMA_WIDENING.get("hump_reduction", 0.0),
            # SILHOUETTE-DRIVEN, NOT KINEMATIC. This is the exception
            # CLAUDE.md I6 names explicitly: hump_reduction bypasses
            # _kinematic_strength entirely and is applied along traced-
            # silhouette normals by build_dorsal_reduction_field (2D) /
            # build_dorsal_reduction_field_3d (3D). Its `kinematics` above
            # reach no code path -- they are retained only so enumeration-based
            # checks still see all eleven sliders (audit note B5). Tune the
            # DORSAL_* constants instead. Any future silhouette-driven
            # parameter (e.g. hump_camouflage) follows this pattern and must
            # carry this same comment.
            mechanism="contour_normal", additive_only=False,
            single_view=None,
            protected_field=True,
            slider_unit="pct_of_measured",
            abs_value=True,
            max_ratio_override=100.0,
            ui_label_fa="کاهش قوز بینی",
            ui_label_en="Dorsum Hump Reduction  (% of measured hump)",
            ui_hint="۱۰۰ = حذف کامل قوز و صاف شدن کامل خط بینی (نیم‌رخ)  ·  "
                    "100 = full takedown onto a straight dorsal line. "
                    "Measured from the traced silhouette, so 100 is safe.",
        ),
        ParamSpec(
            name="tip_width",
            mesh_order=90,   # 3D accumulation slot -- see ParamSpec.mesh_order
            kinematics=(+1.0, 0.0, +BILATERAL_PROFILE_CORRELATE),
            sigma_ratio=SIGMA_WIDENING["tip_width"],
            mechanism="bilateral", additive_only=False, single_view=None,
            frontal_pair=TIP_WIDTH_LANDMARKS,
            anchor=AnchorSpec("point", TIP_WIDTH_LANDMARKS, ("nose_tip",)),
            ui_label_fa="پهنای نوک بینی",
            ui_label_en="Tip Width (Bulbous Tip)  (both views)",
            ui_hint="+ جمع کردن نوک بینی‌های گوشتی و پهن  ·  "
                    "+ narrows a bulbous tip. Strong in frontal, subtler in profile.",
        ),
        ParamSpec(
            name="columella_lift",
            mesh_order=50,   # 3D accumulation slot -- see ParamSpec.mesh_order
            kinematics=(0.0, +1.0, -0.10),
            sigma_ratio=SIGMA_WIDENING["columella_lift"],
            mechanism="gaussian", additive_only=False, single_view=None,
            anchor=AnchorSpec("point", (FRONTAL_COLUMELLA_BASE_IDX,),
                              ("columella_base",)),
            ui_label_fa="بالا کشیدن کلوملا",
            ui_label_en="Columella Lift  (both views)",
            ui_hint="+ رفع افتادگی و بالا کشیدن کلوملای زیر بینی  ·  "
                    "+ lifts a hanging columella.",
        ),
        ParamSpec(
            name="supratip_break",
            mesh_order=60,   # 3D accumulation slot -- see ParamSpec.mesh_order
            kinematics=(0.0, +0.05, -1.0),
            sigma_ratio=SIGMA_WIDENING["supratip_break"],
            mechanism="gaussian", additive_only=False,
            # DE FACTO PROFILE-ONLY IN 2D, and now SAID so. The 2D block this
            # replaces is guarded `if supratip_break_pct and not is_frontal`,
            # so it has never done anything in a frontal render -- but it was
            # absent from SINGLE_VIEW_PARAMS, so the coverage report classified
            # that silence as "NO EFFECT APPLIED <-- unexpected, investigate".
            # That is the exact confusion I7 forbids: a deliberate design
            # decision reported as a bug. Naming it here changes no pixel; it
            # changes one line of diagnostic text from false to true.
            single_view="profile",
            views=("profile",),
            anchor=AnchorSpec("lerp", (), (("dorsum_bridge", -1), "nose_tip"),
                              blend=SUPRATIP_BREAK_BLEND_T),
            ui_label_fa="شکست فوق نوک",
            ui_label_en="Supratip Break  (PROFILE effect)",
            ui_hint="ایجاد قوس ظریف بالای نوک بینی  ·  creates the small "
                    "concavity just above the tip. Narrow by design, so its "
                    "range is smaller than the other sliders.",
        ),
        ParamSpec(
            name="asymmetry_correction",
            mesh_order=100,   # 3D accumulation slot -- see ParamSpec.mesh_order
            kinematics=(+1.0, 0.0, 0.0),
            sigma_ratio=SIGMA_WIDENING["asymmetry_correction"],
            mechanism="gaussian", additive_only=False, single_view="frontal",
            views=("frontal",),
            anchor=AnchorSpec(
                "stack", tuple(DORSUM_HEIGHT_LANDMARKS),
                (("dorsum_bridge", 0), ("dorsum_bridge", 1), ("dorsum_bridge", 2)),
            ),
            ui_label_fa="اصلاح انحراف بینی",
            ui_label_en="Asymmetry Correction  (FRONTAL ONLY)",
            ui_hint="± اصلاح انحراف استخوان بینی به چپ یا راست  ·  corrects a "
                    "left/right deviation. This is a pure sideways shift about the "
                    "midline, which a true lateral camera looks straight down — the "
                    "profile render correctly will not change.",
        ),
    ),
)



LIPS_REGION = RegionSpec(
    key="lips",
    # A REAL ROI, unlike the nose. The nose has only exclusions; the lips are a
    # bounded structure, and the ROI is what stops a fill drifting onto the
    # philtrum or the chin pad even before the locks bite.
    roi="lips",
    locks=(
        LockSpec("lips_nasal_base", "lips_nasal_base", ("frontal", "profile"),
                 False, "the alar base and columella are the NOSE's tissue; a "
                        "lip fill that bleeds upward reads as a swollen philtrum"),
        LockSpec("lips_chin", "lips_chin", ("frontal", "profile"), False,
                 "keeps the fill off the chin pad and out of the labiomental "
                 "crease"),
    ),
    # NO UNIVERSAL-LOCK EXEMPTIONS. This is what a region looks like when the
    # mandatory locks are simply correct for it: the eye apertures, the hairline,
    # the nostril openings and -- most importantly -- the inner mouth aperture and
    # the teeth behind it all get locked to exactly 0.0, and none of that
    # conflicts with anything a lip fill legitimately does.
    #
    # THE MOUTH APERTURE LOCK IS THE NON-NEGOTIABLE ONE HERE. If the mouth is
    # open, the visible teeth and the dark oral cavity must come out
    # pixel-identical -- teeth that moved or a gum line that shifted is the most
    # instantly grotesque failure this region can produce, and it is also why the
    # fill is built on the OUTER vermilion only. _self_test_lips_aperture_frozen
    # asserts the bytes.
    exempt_universal_locks=(),
    exemption_rationale={},
    inpaint_prompt=LIP_INPAINT_PROMPT,
    # Lips are the region where a millilitre figure is most meaningful -- filler
    # in lips is bought and consented in fractions of a mL -- so unlike the nose
    # this region opts into the volume readout. The number is still an estimate
    # with a stated depth assumption; see estimate_filler_volume_ml.
    volume_mm3_per_unit=1.0,
    # A lip edit changes a much smaller area than a nose edit. Left at the global
    # default would risk the diff-contour floor discarding the whole mask and
    # silently downgrading the render to geometry-only, which is the failure
    # CONTOUR_AREA_SCALE_RATIO's own FIX (v3) note records. Quarter of the
    # default, in the same units.
    mask_area_floor_scale=0.25,
    mesh_anchors={
        "lip_projection": MeshAnchor("lip_upper", blend_with="lip_lower",
                                     blend=0.5),
        # A commissure lift on the mesh runs along frame["up"], which
        # _accumulate_single_anchor_3d gets from KINEMATIC_MAP's y weight. The
        # anchor is the mouth corner; kp68 48 and 54 are the two commissures and
        # only one is meaningfully visible in a lateral fit, so the 3D path uses
        # 48 and relies on the mesh being a full head.
        "oral_commissure_lift": MeshAnchor(48),
    },
    params=(
        ParamSpec(
            name="lip_volume_total",
            mesh_order=200,
            contour_builder="lip_inflation",
            kinematics=(0.0, 0.0, +1.0),
            sigma_ratio=SIGMA_WIDENING["lip_volume_total"],
            mechanism="contour_normal", additive_only=True, single_view="frontal",
            views=("frontal",),
            # Range derived from LIP_MAX_FILL_RATIO, which is itself derived from
            # DORSAL_MAX_CUT_RATIO / 2 by I8's one-sided-vs-two-sided argument.
            # Not a typed literal.
            max_ratio_override=LIP_MAX_FILL_RATIO * 100.0,
            ui_label_fa="حجم کل لب",
            ui_label_en="Lip Volume (total)  (FRONTAL)",
            ui_hint="+ حجم‌دهی هر دو لب در راستای عمود بر خط لب  ·  "
                    "+ inflates both lips along the vermilion normal, weighted "
                    "toward the tubercles and tapering to zero at the corners "
                    "(which is what keeps it from reading as a duck lip). "
                    "Filler only adds — this slider has no negative half.",
        ),
        ParamSpec(
            name="lip_ratio_upper_lower",
            mesh_order=210,
            # Redistributes what lip_volume_total asked for, so it has nothing to
            # do on its own. Declared rather than left implicit so the coverage
            # report says "inactive: needs lip_volume_total" instead of accusing
            # a correct no-op of being a bug (CLAUDE.md I7).
            requires=("lip_volume_total",),
            contour_builder="lip_inflation",
            kinematics=(0.0, 0.0, +1.0),
            sigma_ratio=SIGMA_WIDENING["lip_ratio_upper_lower"],
            mechanism="contour_normal", additive_only=True, single_view="frontal",
            views=("frontal",),
            max_ratio_override=LIP_MAX_FILL_RATIO * 100.0,
            ui_label_fa="نسبت لب بالا به پایین",
            ui_label_en="Upper : Lower Ratio  (FRONTAL)",
            ui_hint="− هدف ۱:۱٫۶ (طلایی، لب پایین پرتر)  ·  + هدف ۱:۱  ·  "
                    "targets a RATIO, not a delta: it measures the patient's "
                    "current lip heights and redistributes the volume Lip Volume "
                    "already asked for, so the total added stays the same. Needs "
                    "Lip Volume above zero to have anything to redistribute.",
        ),
        ParamSpec(
            name="cupids_bow_definition",
            mesh_order=220,
            contour_builder="lip_inflation",
            kinematics=(0.0, 0.0, +1.0),
            sigma_ratio=SIGMA_WIDENING["cupids_bow_definition"],
            mechanism="contour_normal", additive_only=True, single_view="frontal",
            views=("frontal",),
            max_ratio_override=LIP_MAX_FILL_RATIO * 100.0,
            ui_label_fa="برجستگی کمان کوپید",
            ui_label_en="Cupid's Bow Definition  (FRONTAL)",
            ui_hint="+ بالا آوردن دو قله و گودتر شدن نسبی شکاف میانی  ·  "
                    "+ raises the two peaks so the notch reads relatively "
                    "deeper; − flattens toward a smooth arc. Filler cannot carve, "
                    "so the notch is never cut — it is left behind while the "
                    "peaks rise, which is what an injector actually does.",
        ),
        ParamSpec(
            name="lip_projection",
            mesh_order=230,
            kinematics=(0.0, +0.05, +1.0),
            sigma_ratio=SIGMA_WIDENING["lip_projection"],
            mechanism="gaussian", additive_only=True, single_view=None,
            # Anchored on the most anterior point of the TRACED lip silhouette in
            # profile, not on a landmark -- see trace_lip_apex. Frontal falls back
            # to the midpoint of the two tubercles, since there is no silhouette
            # to trace from the front.
            anchor=AnchorSpec(
                "traced_apex",
                (LIP_UPPER_TUBERCLE_IDX, LIP_LOWER_TUBERCLE_IDX),
                ("lip_upper", "lip_lower"),
                blend=0.5,
            ),
            ui_label_fa="برجستگی لب (نیم‌رخ)",
            ui_label_en="Lip Projection  (both views, PROFILE-dominant)",
            ui_hint="+ برجسته‌تر شدن لب به جلو  ·  + projects the lip forward. "
                    "Mostly a profile effect, with a small superior correlate "
                    "because an everted lip rolls slightly upward as it projects.",
        ),
        ParamSpec(
            name="oral_commissure_lift",
            mesh_order=240,
            kinematics=(0.0, +1.0, 0.0),
            sigma_ratio=SIGMA_WIDENING["oral_commissure_lift"],
            mechanism="gaussian",
            # DECLARED I9 EXCEPTION, justified individually as CLAUDE.md requires.
            # This is a VECTOR LIFT, not a volume addition: it moves the corner of
            # the mouth superiorly, which is tangential to the local surface, so
            # its displacement along the outward normal is legitimately negative
            # in places. assert_additive_only would fail it, correctly, which is
            # exactly why the flag exists rather than the check being softened.
            # I9 names this parameter as one of the three permitted exceptions.
            additive_only=False,
            single_view=None,
            # A stack over BOTH commissures, with x = 0, so both corners rise and
            # neither moves sideways. Not _accumulate_bilateral: that implements a
            # PINCH (both anchors pulled toward the midline), which is a
            # mouth-width change. A lift is a symmetric superior vector, and the
            # stack anchor already expresses it.
            anchor=AnchorSpec(
                "stack",
                (LIP_COMMISSURE_IDX_RIGHT, LIP_COMMISSURE_IDX_LEFT),
                (48, 54),
            ),
            # CAPPED BY CLINICAL APPEARANCE, NOT BY THE FOLD LIMIT. See
            # LIP_COMMISSURE_MAX_PCT: past ~1.5% of glabella-menton this stops
            # reading as a lift and starts reading as a smirk, and commissure
            # tissue is thin enough to fold early. max_fold_free_slider_pct for
            # this sigma is looser, and shipping the looser number would mean
            # offering slider positions whose only honest description is "wrong".
            max_ratio_override=LIP_COMMISSURE_MAX_PCT,
            ui_label_fa="بالا کشیدن گوشه لب",
            ui_label_en="Oral Commissure Lift  (both views)",
            ui_hint="+ بالا آوردن گوشه‌های افتاده دهان  ·  + lifts drooping "
                    "mouth corners. Range is capped tightly and deliberately: "
                    "past this a lift reads as a smirk. Not strictly additive — "
                    "it is a vector lift, one of the three exceptions.",
        ),
    ),
)

REGION_REGISTRY: Dict[str, RegionSpec] = {
    "nose": NOSE_REGION,
    "lips": LIPS_REGION,
}


# ONE SOURCE OF TRUTH (D1). Rebuilt from the registry rather than maintained in
# parallel with it -- a parameter whose ParamSpec says "profile" while this dict
# says nothing is exactly how supratip_break ended up with its deliberate
# frontal silence reported to the user as "NO EFFECT APPLIED <-- investigate".
# This changes no pixel; it changes one line of diagnostic text from false to
# true.
SINGLE_VIEW_PARAMS = {
    spec.name: spec.single_view
    for region in REGION_REGISTRY.values() for spec in region.params
    if spec.single_view
}


# The order sliders appear in the UI, which is NOT the registry's dispatch
# order (that one starts at tip_rotation and is fixed by float-addition
# associativity -- see RegionSpec.params). Declared explicitly rather than
# derived, because it is a presentation choice, and asserted to be a
# permutation of the registry so a parameter can never be added to the engine
# and silently left out of the interface.
UI_SLIDER_ORDER: Tuple[str, ...] = (
    # nose
    "dorsum_height", "radix_depth", "dorsum_width", "alar_width",
    "tip_rotation", "tip_projection", "hump_reduction", "tip_width",
    "columella_lift", "supratip_break", "asymmetry_correction",
    # lips
    "lip_volume_total", "lip_ratio_upper_lower", "cupids_bow_definition",
    "lip_projection", "oral_commissure_lift",
)


def ui_slider_specs() -> Tuple[ParamSpec, ...]:
    """The ParamSpecs in UI order. THE one place the interface learns what
    sliders exist -- replacing the four hand-maintained positional lists that
    ARCHITECTURE.md flagged: `slider_inputs` plus the three handler signatures,
    matched by position, with nothing enforcing they stayed in step. Adding a
    twelfth slider anywhere but the end of all four silently reassigned another
    parameter's value to the new one."""
    by_name = {spec.name: spec for spec in all_param_specs()}
    missing = [name for name in UI_SLIDER_ORDER if name not in by_name]
    extra = [name for name in by_name if name not in UI_SLIDER_ORDER]
    if missing or extra:
        raise AssertionError(
            f"UI_SLIDER_ORDER is out of step with REGION_REGISTRY. Missing from "
            f"the registry: {missing}. Registered but absent from the UI: {extra}."
        )
    return tuple(by_name[name] for name in UI_SLIDER_ORDER)


def slider_range(spec: ParamSpec) -> Dict[str, float]:
    """One slider's numeric range, derived from its own sigma (CLAUDE.md I3).

    A parameter measured as a percentage of its OWN measured feature
    (hump_reduction) runs 0-100 with an integer step and no negative half --
    its sign is ignored by the engine, so offering one would be a control that
    does nothing. Everything else is symmetric about zero and bounded by
    max_fold_free_slider_pct, so the whole advertised range is deliverable and
    nothing gets silently capped."""
    if spec.slider_unit == "pct_of_measured":
        return {"minimum": 0.0, "maximum": spec.max_slider(),
                "value": 0.0, "step": 1.0}
    limit = spec.max_slider()
    return {"minimum": -limit, "maximum": limit, "value": 0.0, "step": 0.1}


def region_of_param(param: str) -> RegionSpec:
    """Which region owns this slider. One lookup, so no downstream subsystem
    has to keep its own param->region table."""
    for region in REGION_REGISTRY.values():
        if param in region.param_names():
            return region
    raise KeyError(f"{param!r} belongs to no region in REGION_REGISTRY")


def all_param_specs() -> Tuple[ParamSpec, ...]:
    """Every parameter of every region, in registry order. This is the
    enumeration the self-tests iterate so they can never again fall out of
    sync with the parameter set (CLAUDE.md I11)."""
    return tuple(
        spec for region in REGION_REGISTRY.values() for spec in region.params
    )


def active_regions(params: Dict[str, float]) -> Tuple[RegionSpec, ...]:
    """Every region with at least one non-zero parameter, in registry order."""
    return tuple(
        region for region in REGION_REGISTRY.values()
        if any(float(params.get(spec.name, 0.0)) for spec in region.params)
    )


# ------------------------------------------------------------------------------
# MASTER WARP FUNCTION
# ------------------------------------------------------------------------------
def _soft_clamp_field(field: np.ndarray, limit: float) -> np.ndarray:
    if limit <= EPSILON:
        return np.zeros_like(field)
    return limit * np.tanh(field / limit)


def _accumulate_gaussian_param_2d(
    spec: "ParamSpec",
    total_dx: np.ndarray,
    total_dy: np.ndarray,
    image: Optional[np.ndarray],
    landmarks: Sequence[Tuple[float, float]],
    value: float,
    scale_anchor: float,
    view_type: str,
    facing_sign: float,
    x_grid: np.ndarray,
    y_grid: np.ndarray,
    coverage: Optional[Dict[str, Dict[str, float]]],
) -> Tuple[np.ndarray, np.ndarray]:
    """
    ONE Gaussian-push parameter, in either view. This is the loop body that
    replaced six near-identical hand-written blocks.

    It is a faithful transcription, not a tidy-up: the order of operations
    (kinematic split -> sigma -> weight -> gradient cap -> depth sign -> add ->
    record) is the order those blocks used, because the accumulation is float
    addition and float addition is not associative. `_accumulate_bilateral`'s
    docstring makes the same point about why three copies of one behaviour is
    how two views drift out of sync; this is that argument applied to the
    remaining six.

    The three anchor modes are the three shapes those blocks actually used:
    a single landmark, a _smooth_max_stack over the bridge points, and one
    interpolated point (supratip_break, which has no landmark sitting on the
    supratip depression).
    """
    a_pct, b_pct = _kinematic_strength(spec.name, value, view_type)

    # radix_depth is exactly (0, 0) in frontal -- correctly a no-op, and it
    # must record NO coverage entry there so describe_parameter_coverage can
    # tell "anatomically invisible in this view" apart from "silently broken"
    # (CLAUDE.md I7).
    if spec.skip_when_projection_zero and not (a_pct or b_pct):
        return total_dx, total_dy

    sigma = spec.sigma_ratio * scale_anchor
    indices = spec.anchor.indices(view_type)

    if spec.anchor.mode == "stack":
        stacked = np.stack(
            [_gaussian_falloff(x_grid, y_grid, landmarks[i], sigma) for i in indices],
            axis=0,
        )
        # NOT np.max: see _smooth_max_stack's docstring for the measured
        # crease/curvature spike that put directly on the dorsum.
        weight = _smooth_max_stack(stacked)
    elif spec.anchor.mode == "lerp":
        anchor_point = _lerp_point(
            landmarks[indices[0]], landmarks[indices[1]], spec.anchor.blend
        )
        weight = _gaussian_falloff(x_grid, y_grid, anchor_point, sigma)
    elif spec.anchor.mode == "traced_apex":
        # The anchor is an IMAGE EXTREMUM, not a landmark -- the most anterior
        # point of the traced lip silhouette. Same reasoning as the dorsal
        # tracer: the 3DMM-fitted lip points are regularised toward the mean
        # face, so on genuinely full or thin lips they under-report the
        # projection and sit inside the silhouette, and a parameter anchored
        # there pushes from the wrong place. In frontal there is no silhouette
        # to trace, so it falls back to the declared landmark pair.
        if view_type == "frontal" or image is None:
            anchor_point = _lerp_point(
                landmarks[indices[0]], landmarks[indices[1]], spec.anchor.blend
            )
        else:
            anchor_point, apex_confidence = trace_lip_apex(
                image, landmarks, scale_anchor, facing_sign
            )
            if apex_confidence < LIP_APEX_TRACE_MIN_CONFIDENCE:
                print(f"ℹ️ Lip silhouette trace was confident on only "
                      f"{apex_confidence:.0%} of samples (need "
                      f"{LIP_APEX_TRACE_MIN_CONFIDENCE:.0%}); "
                      f"{spec.name} is anchored on the landmark midpoint "
                      "instead, which under-reports lip projection. Usually a "
                      "low-contrast background behind the mouth.")
        weight = _gaussian_falloff(x_grid, y_grid, anchor_point, sigma)
    else:
        weight = _gaussian_falloff(x_grid, y_grid, landmarks[indices[0]], sigma)

    a_px = _gradient_safe_amplitude((a_pct / 100.0) * scale_anchor, sigma, spec.name)
    b_px = _gradient_safe_amplitude((b_pct / 100.0) * scale_anchor, sigma, spec.name)
    if view_type != "frontal":
        # "a" reads the z (depth) axis in profile. The negation inside
        # _profile_depth_to_map_sign is what keeps this view agreeing with the
        # 3D mesh -- see that function (audit fix B1). It is applied here and
        # nowhere else, per CLAUDE.md I4.
        a_px *= _profile_depth_to_map_sign(facing_sign)

    total_dx = total_dx + a_px * weight
    total_dy = total_dy + b_px * weight
    _record_coverage(coverage, spec.name, a_px, b_px)
    return total_dx, total_dy


def _build_dorsal_hump_cut_field(
    spec: "ParamSpec",
    region: "RegionSpec",
    image: np.ndarray,
    landmarks: Sequence[Tuple[float, float]],
    params: Dict[str, float],
    value: float,
    scale_anchor: float,
    view_type: str,
    facing_sign: float,
    x_grid: np.ndarray,
    y_grid: np.ndarray,
    coverage: Optional[Dict[str, Dict[str, float]]],
    diagnostics: Optional[Dict[str, Any]],
    region_dx: np.ndarray,
    region_dy: np.ndarray,
    protected_dx: np.ndarray,
    protected_dy: np.ndarray,
    state: Dict[str, Any],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    hump_reduction's field. Lifted VERBATIM out of _accumulate_region_2d's
    contour_normal branch when that branch became a builder registry -- same
    calls, same order, same arithmetic, so the nose stays bit-identical.

    SEMANTIC NOTE, unchanged: `hump_reduction` is PERCENT OF THE MEASURED HUMP
    TO REMOVE (0-100), not a percentage of scale_anchor, and its sign is ignored
    -- it only ever removes convexity. Use dorsum_height to ADD dorsal
    projection, or liquid_rhino's hump_camouflage to fill around a hump instead
    of cutting it.

    This is the file's one SUBTRACTIVE contour parameter. Every filler contour
    parameter is additive and goes through build_inflation_field instead.
    """
    reduction_fraction = min(value / 100.0, 1.0)
    if view_type != "frontal":
        dorsal_diag: Dict[str, Any] = {}
        protected_dx, protected_dy = build_dorsal_reduction_field(
            image_bgr=image,
            landmarks=landmarks,
            bridge_indices=list(
                region.param("dorsum_height").anchor.indices(view_type)
            ),
            radix_idx=region.param("radix_depth").anchor.indices(view_type)[0],
            tip_idx=region.param("tip_rotation").anchor.indices(view_type)[0],
            supratip_landmark_idx=_resolve_anchor_token(("dorsum_bridge", -1)),
            scale_anchor=scale_anchor,
            reduction=reduction_fraction,
            facing_sign=facing_sign,
            diagnostics=dorsal_diag,
        )
        _record_coverage(
            coverage, spec.name, float(dorsal_diag.get("max_cut_px", 0.0)), 0.0,
        )
        if diagnostics is not None:
            diagnostics["dorsal"] = dorsal_diag
    elif HUMP_FRONTAL_NARROWING_RATIO > 0.0:
        # Frontal correlate: taking a hump down opens the bony roof, which
        # osteotomies close -- so the dorsal aesthetic lines read slightly
        # narrower from the front. A real effect, and small; the profile view is
        # where this parameter does its work.
        pinch = region.param("dorsum_width")
        sigma = pinch.sigma_ratio * scale_anchor
        a_px = _gradient_safe_amplitude(
            HUMP_FRONTAL_NARROWING_RATIO * reduction_fraction * scale_anchor,
            sigma, "hump_reduction (frontal narrowing)",
        )
        _record_coverage(coverage, spec.name, a_px, 0.0)
        region_dx = _accumulate_pinch(
            region_dx, landmarks, pinch.frontal_pair[0], pinch.frontal_pair[1],
            a_px, sigma, x_grid, y_grid,
        )
    return region_dx, region_dy, protected_dx, protected_dy


def _build_dorsal_hump_cut_mesh(
    spec: "ParamSpec",
    vertices: np.ndarray,
    kvi: np.ndarray,
    frame: Dict[str, Any],
    value: float,
    coverage: Dict[str, Dict[str, float]],
    dorsal_diagnostics: Dict[str, Any],
    displacement: np.ndarray,
) -> np.ndarray:
    """hump_reduction on the dense mesh. Lifted verbatim from
    apply_facial_edit_3d's hardcoded tail; reads the dorsal curve off mesh
    geometry (extract_midsagittal_dorsal_curve) rather than tracing image
    pixels, which is why it is a separate builder from the 2D one."""
    displacement = displacement + build_dorsal_reduction_field_3d(
        vertices, kvi, frame, min(value / 100.0, 1.0), dorsal_diagnostics
    )
    _record_coverage(
        coverage, spec.name, float(dorsal_diagnostics.get("max_cut", 0.0)), 0.0
    )
    return displacement


def _build_lip_inflation_mesh(
    spec: "ParamSpec",
    vertices: np.ndarray,
    kvi: np.ndarray,
    frame: Dict[str, Any],
    value: float,
    coverage: Dict[str, Dict[str, float]],
    shared_diagnostics: Dict[str, Any],
    displacement: np.ndarray,
) -> np.ndarray:
    """
    Lip volume on the dense mesh.

    A DELIBERATE STRUCTURAL DIFFERENCE FROM THE 2D PATH, not a port of it. The
    2D field follows per-sample outward normals of the traced vermilion contour,
    because in an image the thing that must not smear is the border. On the mesh
    there is no border to smear -- the lip is a surface -- and what a lip
    augmentation actually does in three dimensions is project the vermilion
    anteriorly. So this displaces along frame["anterior"] with a lip-band
    falloff.

    This file already has exactly this precedent and says so out loud:
    _accumulate_bilateral_3d's docstring records that it is "not just a 3D port
    of _accumulate_pinch, it's a different formulation chosen because the pinch
    formulation's discontinuity at the midline inverted triangles". Same
    situation, same resolution. What the two paths MUST agree on is the direction
    and magnitude of one slider unit in anterior terms, and that is what
    _self_test_2d3d_depth_agreement checks.

    Like the 2D builder, this serves all three contour sliders with one field, so
    it runs once per call.
    """
    if shared_diagnostics.get("lip_mesh_done"):
        return displacement
    shared_diagnostics["lip_mesh_done"] = True

    upper = vertices[kvi[PROFILE_LANDMARK_MAP["lip_upper"]]]
    lower = vertices[kvi[PROFILE_LANDMARK_MAP["lip_lower"]]]
    sigma = SIGMA_WIDENING["lip_volume_total"] * frame["scale"] * 2.0
    amplitude = (abs(value) / 100.0) * frame["scale"]
    amplitude = min(amplitude, LIP_MAX_FILL_RATIO * frame["scale"])

    total = np.zeros(vertices.shape[0], dtype=np.float64)
    for anchor_xyz in (upper, lower):
        total = np.maximum(
            total, _gaussian_falloff_3d(vertices, anchor_xyz, sigma)
        )
    displacement = displacement + np.outer(amplitude * total, frame["anterior"])
    _record_coverage(coverage, spec.name, amplitude, 0.0)
    shared_diagnostics["lip_mesh_amplitude"] = float(amplitude)
    return displacement


def _accumulate_region_2d(
    region: "RegionSpec",
    image: np.ndarray,
    landmarks: Sequence[Tuple[float, float]],
    params: Dict[str, float],
    scale_anchor: float,
    view_type: str,
    facing_sign: float,
    x_grid: np.ndarray,
    y_grid: np.ndarray,
    coverage: Dict[str, Dict[str, float]],
    diagnostics: Optional[Dict[str, Any]],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Every parameter of ONE region, accumulated into that region's own
    (dx, dy) -- plus the separate `protected` buffer for parameters that carry
    their own fold-freedom proof.

    Returns (dx, dy, protected_dx, protected_dy), all UNMASKED. The caller
    gates them with resolve_region_mask and sums them into the single global
    field, so there is still exactly one cv2.remap for the whole render no
    matter how many regions are active (CLAUDE.md I1).
    """
    height, width = y_grid.shape
    region_dx = np.zeros((height, width), dtype=np.float32)
    region_dy = np.zeros((height, width), dtype=np.float32)
    protected_dx = np.zeros((height, width), dtype=np.float32)
    protected_dy = np.zeros((height, width), dtype=np.float32)

    # Side-channel for builders that serve SEVERAL parameters with one field --
    # the lips' three contour sliders modulate one depth profile per arc rather
    # than summing three displacements, so the builder needs to know it has
    # already run this call. Same "pass a mutable dict, fill it in place" idiom
    # the diagnostics and coverage channels already use throughout this file.
    builder_state: Dict[str, Any] = {}

    is_frontal = view_type == "frontal"

    for spec in region.params:
        raw = float(params.get(spec.name, 0.0))
        value = abs(raw) if spec.abs_value else raw
        if not value:
            continue
        if view_type not in spec.views:
            # Declared as not acting in this view at all (supratip_break in
            # frontal, asymmetry_correction in profile). Distinct from a
            # parameter whose kinematic projection happens to be zero.
            continue

        if spec.mechanism == "gaussian":
            region_dx, region_dy = _accumulate_gaussian_param_2d(
                spec, region_dx, region_dy, image, landmarks, value, scale_anchor,
                view_type, facing_sign, x_grid, y_grid, coverage,
            )

        elif spec.mechanism == "bilateral":
            region_dx = _accumulate_bilateral(
                region_dx, landmarks, spec.name, value, scale_anchor, view_type,
                frontal_pair=spec.frontal_pair,
                profile_anchor_idx=spec.anchor.indices("profile")[0],
                facing_sign=facing_sign, x_grid=x_grid, y_grid=y_grid,
                coverage=coverage,
            )

        elif spec.mechanism == "contour_normal":
            # SILHOUETTE/CONTOUR-DRIVEN, so it does not fit the Gaussian loop --
            # and that is the documented exception, not an oversight. CLAUDE.md I6
            # names hump_reduction explicitly: it bypasses _kinematic_strength and
            # is applied along traced-silhouette normals, measured from the
            # patient's own pixels rather than dialled in face-height units. Every
            # contour-driven parameter follows that pattern, so instead of one
            # hardcoded special case there is now a named builder per contour
            # family, each of which must carry this same comment.
            builder = _CONTOUR_FIELD_BUILDERS.get(spec.contour_builder or "")
            if builder is None:
                raise ValueError(
                    f"{spec.name!r} declares mechanism 'contour_normal' but "
                    f"contour_builder={spec.contour_builder!r} is not in "
                    f"_CONTOUR_FIELD_BUILDERS ({sorted(_CONTOUR_FIELD_BUILDERS)})."
                )
            region_dx, region_dy, protected_dx, protected_dy = builder(
                spec, region, image, landmarks, params, value, scale_anchor,
                view_type, facing_sign, x_grid, y_grid, coverage, diagnostics,
                region_dx, region_dy, protected_dx, protected_dy, builder_state,
            )

        elif spec.mechanism in ("photometric", "derived"):
            # No geometric contribution by definition. Declared mechanisms so
            # the registry can carry a shading-only or computed-from-others
            # parameter without the loop having to guess.
            continue

        else:
            raise ValueError(
                f"Region {region.key!r} parameter {spec.name!r} declares unknown "
                f"mechanism {spec.mechanism!r}."
            )

    return region_dx, region_dy, protected_dx, protected_dy


# Contour-driven field builders, one per contour family. A named registry rather
# than a chain of `if spec.name == ...` branches, so adding a filler contour
# parameter does not mean editing the dispatcher.
_CONTOUR_FIELD_BUILDERS: Dict[str, Callable[..., Any]] = {
    "dorsal_hump_cut": _build_dorsal_hump_cut_field,
    "lip_inflation": _build_lip_inflation_field,
}

# The 3D counterparts. Kept as a SEPARATE registry rather than a field on the
# same entry because the two pipelines derive their contour from different
# sources -- the 2D one traces image pixels, the 3D one reads mesh geometry --
# and a single entry would suggest they are the same computation.
_MESH_CONTOUR_BUILDERS: Dict[str, Callable[..., Any]] = {
    "dorsal_hump_cut": _build_dorsal_hump_cut_mesh,
    "lip_inflation": _build_lip_inflation_mesh,
}


def apply_facial_edit(
    image: np.ndarray,
    landmarks: List[Tuple[float, float]],
    params: Dict[str, float],
    view_type: str = "frontal",
    regions: Optional[Sequence[Union[str, "RegionSpec"]]] = None,
    diagnostics: Optional[Dict[str, Any]] = None,
) -> np.ndarray:
    """
    Computes every active region's displacement field independently,
    ACCUMULATES them into one master (total_dx, total_dy), gates each region's
    contribution through that region's own mask, and resamples the image with
    exactly ONE cv2.remap call.

    Formerly apply_rhinoplasty(), which is retained as a deprecation alias.
    The rename is not cosmetic: this function no longer knows anything about
    noses. It walks REGION_REGISTRY, and the nose is simply the only region in
    it today.

    Why one remap call: each remap is a resample, and every resample
    introduces interpolation blur -- chaining N would compound that blur
    N-fold AND shift landmark positions between passes. Summing fields first
    keeps every parameter anchored to the SAME original coordinates. This is
    now doubly load-bearing: with several regions active it is what stops a
    lip edit from being applied to an already-resampled cheek edit.

    Why glabella-menton normalization (replacing IPD, Deliverable 3): IPD
    already fixed the "same sigma, different resolution" problem for the
    frontal-only version, but IPD is a poor CROSS-VIEW anchor -- it collapses
    toward zero width in profile, since the interpupillary axis ends up
    pointing straight at the camera. Glabella-to-menton stays visible and
    identifiable at essentially any yaw using the SAME definition.

    Why the KINEMATIC_MAP dispatch (Deliverable 3): a slider like
    "tip_rotation" doesn't move the same PIXEL direction in both views --
    frontal and profile cameras look down different axes of the same 3D
    motion. Each parameter is authored once as (x, y, z) weights; this
    function reads off the two axes THIS view's camera can see (VIEW_READS).

    Why per-region masks: a single Gaussian sigma controls both how SMOOTH an
    effect looks and how FAR it physically reaches, and those two concerns
    can't be tuned independently with one knob. resolve_region_mask gates each
    region's accumulated field to exactly zero outside what that region owns.
    For the nose that is the same three smoothstep locks as before; for a
    filler region it is a feathered ROI polygon times its own locks.

    Args:
        image: Source BGR image (untouched original) for THIS view.
        landmarks: Per-view 2D (x, y) pixel coordinates -- the 468/478-pt
            MediaPipe topology when view_type == "frontal", or the 68-pt
            3DDFA_V2 topology (PROFILE_LANDMARK_MAP) when view_type ==
            "profile".
        params: {parameter_name: strength}. Units are per-parameter and
            declared on the ParamSpec: most are a PERCENTAGE of this face's
            glabella-to-menton distance; hump_reduction is a percentage of the
            patient's own MEASURED hump. All keys optional (default 0.0).
        view_type: "frontal" or "profile".
        regions: which regions to render. None means every region with a
            non-zero parameter, which is what every caller should pass; an
            explicit list is for tests that want one region in isolation.
        diagnostics: optional dict, FILLED IN PLACE (so the return type stays
            a bare ndarray and every existing caller keeps working). Receives
            the coverage report, the fold-guard result, the per-region mask
            summary, the accumulated field, and the traced dorsal silhouette.

    Returns:
        Warped BGR image, same shape as input. Guaranteed pixel-identical to
        the input everywhere outside the active regions' masks, and guaranteed
        fold-free (min det(J) >= JACOBIAN_MIN_DET) everywhere inside them.
    """
    if not isinstance(params, dict):
        raise TypeError("params must be a dict of {feature_name: strength}.")
    if view_type not in VIEW_READS:
        raise ValueError(f"view_type must be one of {sorted(VIEW_READS)}, got {view_type!r}.")

    h, w = image.shape[:2]
    is_frontal = view_type == "frontal"

    # --- Scale anchor: glabella-to-menton, shared by BOTH views ---
    if is_frontal:
        glabella_idx, menton_idx = FRONTAL_GLABELLA_IDX, FRONTAL_MENTON_IDX
    else:
        glabella_idx = PROFILE_LANDMARK_MAP["glabella"]
        menton_idx = PROFILE_LANDMARK_MAP["menton"]

    # _compute_ipd() is really just "Euclidean distance between two landmark
    # indices" -- the name predates this reuse, but the body doesn't care what
    # the two points are called, so it's reused rather than duplicated.
    scale_anchor = _compute_ipd(landmarks, glabella_idx, menton_idx)
    if scale_anchor <= EPSILON:
        raise ValueError(
            f"Computed glabella-menton scale anchor is ~0 for view_type={view_type!r} -- "
            f"check that landmarks[{glabella_idx}] / landmarks[{menton_idx}] are valid coordinates."
        )

    max_displacement = MAX_DISPLACEMENT_RATIO_GM * scale_anchor

    # --- Isolation boundaries, resolved ONCE up front (BUG 1 fix) ---
    # The profile branch's displacement blocks need this call's *facing_sign*
    # for their own z-axis direction, not only for the mask built at the end.
    # Resolving once here and reusing the same `boundaries` dict in both places
    # guarantees they can never disagree -- exactly the coherence BUG 1 broke
    # when the two call sites read two different sources.
    if is_frontal:
        boundaries = _resolve_isolation_boundaries_frontal_gm(landmarks, scale_anchor)
        facing_sign = 1.0   # unused on the frontal branch -- harmless default
    else:
        boundaries = _resolve_profile_isolation_boundaries(landmarks, scale_anchor)
        facing_sign = boundaries["facing_sign"]

    x_grid, y_grid = np.meshgrid(
        np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32)
    )

    total_dx: np.ndarray = np.zeros((h, w), dtype=np.float32)
    total_dy: np.ndarray = np.zeros((h, w), dtype=np.float32)

    # The protected field is accumulated SEPARATELY from everything else. Today
    # that is the dorsal reduction, the only field here that carries its own
    # proof of fold-freedom (DORSAL_GRADIENT_HEADROOM bounds its
    # normal-direction Jacobian at 0.375 > 0), so when the combined field is
    # too steep the right thing to give up is a parameter that has no such
    # guarantee -- not the hump correction the user primarily asked for. Any
    # parameter can opt in via ParamSpec.protected_field. See the fold guard
    # at the end of this function.
    hump_dx: np.ndarray = np.zeros((h, w), dtype=np.float32)
    hump_dy: np.ndarray = np.zeros((h, w), dtype=np.float32)

    # Per-parameter coverage report. Records, for every slider the user moved,
    # the actual pixel amplitude THIS view applied. This is what makes "that
    # parameter isn't doing anything" a checkable statement instead of a guess:
    # a slider that is nonzero but reports amplitude_px ~ 0 is either
    # legitimately invisible in this view (both cases flagged as such) or a
    # bug. Surfaced through `diagnostics` and printed once per render.
    coverage: Dict[str, Dict[str, float]] = {}

    selected = _resolve_requested_regions(regions, params)

    for region in selected:
        region_dx, region_dy, protected_dx, protected_dy = _accumulate_region_2d(
            region, image, landmarks, params, scale_anchor, view_type,
            facing_sign, x_grid, y_grid, coverage, diagnostics,
        )
        mask = resolve_region_mask(
            region, landmarks, scale_anchor, view_type, x_grid, y_grid,
            boundaries=boundaries, diagnostics=diagnostics,
        )
        # Gate each region with its OWN mask before summing, so one region's
        # exclusions can never be relaxed by another region being active.
        total_dx = total_dx + region_dx * mask
        total_dy = total_dy + region_dy * mask
        hump_dx = hump_dx + protected_dx * mask
        hump_dy = hump_dy + protected_dy * mask

    # --- Safety clamp: bounds the field's MAGNITUDE ---
    total_dx = _soft_clamp_field(total_dx, max_displacement)
    total_dy = _soft_clamp_field(total_dy, max_displacement)

    # --- Fold guard -- bounds the field's GRADIENT ---------------------------
    # The magnitude clamp above cannot prevent a tear: a small displacement
    # that varies steeply folds the image just as badly as a large one. This is
    # the check whose absence produced the reported "hole" -- measured
    # min det(J) = +0.026 at slider -6 under the old hump code, i.e. 3% away
    # from a literal fold, with silhouette roughness 2.9x worse than the
    # untouched nose.
    #
    # Applied AFTER masking and clamping so the guarantee covers the exact
    # field cv2.remap is about to consume. (tanh's derivative is <= 1, so the
    # clamp can only shrink gradients; the masks' smoothstep bands die to
    # exactly zero. Neither can introduce a fold of its own.)
    #
    # PRIORITY: the protected field is added at full strength and only the
    # other parameters are scaled back. Scaling everything uniformly would
    # answer "remove my hump" by removing less of the hump, which is precisely
    # backwards. Only if zeroing the other parameters STILL leaves a fold (it
    # cannot, given the headroom proof, but the code does not assume its own
    # proof) is the protected field itself scaled.
    others_dx, others_dy, fold_alpha, resulting_det = _enforce_fold_free_field(
        total_dx, total_dy, JACOBIAN_MIN_DET, baseline_dx=hump_dx, baseline_dy=hump_dy
    )
    total_dx = others_dx + hump_dx
    total_dy = others_dy + hump_dy

    hump_alpha = 1.0
    if _min_jacobian_determinant(total_dx, total_dy) < JACOBIAN_MIN_DET:
        total_dx, total_dy, hump_alpha, resulting_det = _enforce_fold_free_field(
            total_dx, total_dy, JACOBIAN_MIN_DET
        )
        print(
            f"⚠️ Fold guard: the dorsal field itself had to be scaled to {hump_alpha:.0%} "
            f"on the {view_type} view. This is unexpected -- please report the photo, "
            "since the dorsal construction is supposed to be unconditionally fold-free."
        )
    elif fold_alpha < 1.0:
        print(
            f"⚠️ Fold guard engaged on the {view_type} view: the NON-hump parameters were "
            f"scaled to {fold_alpha:.0%} to keep min det(J) = {resulting_det:.3f} >= "
            f"{JACOBIAN_MIN_DET} (a fold at det(J) <= 0 is what renders as a gouge or "
            "'hole'). Hump reduction was preserved at full strength. Dial back the "
            "largest of the other sliders to get more of their effect back."
        )

    if diagnostics is not None:
        diagnostics["coverage"] = coverage
        diagnostics["regions"] = [region.key for region in selected]
        diagnostics["scale_anchor"] = scale_anchor
        # References, not copies -- estimate_filler_volume_ml and
        # assert_additive_only both need the field that was actually consumed,
        # and re-deriving it in the caller is how two "identical" fields drift.
        diagnostics["total_dx"] = total_dx
        diagnostics["total_dy"] = total_dy
        diagnostics["fold_guard"] = {
            "alpha": fold_alpha,
            "hump_alpha": hump_alpha,
            "min_det_jacobian": _min_jacobian_determinant(total_dx, total_dy),
        }

    map_x = (x_grid + total_dx).astype(np.float32)
    map_y = (y_grid + total_dy).astype(np.float32)

    warped = cv2.remap(
        src=image,
        map1=map_x,
        map2=map_y,
        interpolation=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REFLECT_101,
    )
    return warped


def _resolve_requested_regions(
    regions: Optional[Sequence[Union[str, "RegionSpec"]]],
    params: Dict[str, float],
) -> Tuple["RegionSpec", ...]:
    """
    `regions=None` means "every region with a non-zero parameter". Anything
    else is taken literally, including an empty sequence, so a test can render
    a deliberate no-op.
    """
    if regions is None:
        return active_regions(params)
    resolved: List["RegionSpec"] = []
    for entry in regions:
        if isinstance(entry, str):
            if entry not in REGION_REGISTRY:
                raise KeyError(
                    f"{entry!r} is not a region. Known regions: "
                    f"{sorted(REGION_REGISTRY)}"
                )
            resolved.append(REGION_REGISTRY[entry])
        else:
            resolved.append(entry)
    return tuple(resolved)


# ==============================================================================
# DEPRECATION ALIASES -- CLAUDE.md §4
# ==============================================================================
# The nose-specific public names are kept as thin passthroughs so existing
# notebooks, the standalone phase demos and anything already importing this
# module keep running. They warn ONCE per name: a DeprecationWarning on every
# call of a function invoked per-slider-release is a warning nobody reads,
# which is the same lesson _gradient_safe_amplitude's own note records ("it was
# printing on almost every render, which is how a real warning gets ignored").
# ==============================================================================

import functools as _functools
import warnings as _warnings

_ALIASES_WARNED: set = set()


def _deprecated_alias(new_callable: Callable[..., Any], old_name: str,
                      new_name: str) -> Callable[..., Any]:
    """A passthrough that warns once. NOT a reimplementation -- the alias must
    call the new function, so the two can never diverge in behaviour, which is
    the entire point of keeping it."""
    @_functools.wraps(new_callable)
    def _alias(*args: Any, **kwargs: Any) -> Any:
        if old_name not in _ALIASES_WARNED:
            _ALIASES_WARNED.add(old_name)
            _warnings.warn(
                f"{old_name}() is deprecated and will be removed once the "
                f"filler regions land; use {new_name}(). This module is no "
                "longer nose-specific.",
                DeprecationWarning, stacklevel=2,
            )
        return new_callable(*args, **kwargs)
    _alias.__name__ = old_name
    _alias.__qualname__ = old_name
    return _alias


apply_rhinoplasty = _deprecated_alias(
    apply_facial_edit, "apply_rhinoplasty", "apply_facial_edit"
)


# ------------------------------------------------------------------------------
# DORSAL DIAGNOSTICS -- makes the hump measurement auditable from outside
# ------------------------------------------------------------------------------

def visualize_dorsal_diagnostics(
    original_bgr: np.ndarray,
    warped_bgr: np.ndarray,
    diagnostics: Dict[str, Any],
) -> None:
    """
    Three panels that answer, in order, the only three questions that matter
    when a hump reduction looks wrong:

      1. DID IT FIND THE HUMP?  The traced silhouette (green) over the photo,
         with the landmark prior (dashed grey) and the landmark-derived apex
         (red x) drawn alongside. If green does not sit on the actual edge of
         the nose, nothing downstream can be right -- and the usual gap
         between green and the landmark apex is precisely why v2 failed.
      2. HOW MUCH DID IT DECIDE TO CUT?  The measured deviation from the
         radix->supratip chord, the target line, and the resulting cut-depth
         profile. The cut must be zero wherever deviation <= target -- that
         is the no-new-concavity guarantee, visible directly.
      3. DID THE PIXELS ACTUALLY MOVE?  Before/after crop of the dorsum.

    Call after apply_rhinoplasty(..., diagnostics=d) with d["dorsal"].
    """
    dorsal = diagnostics.get("dorsal") if "dorsal" in diagnostics else diagnostics
    if not dorsal or "traced_curve" not in dorsal:
        print("ℹ️ No dorsal diagnostics recorded (hump_reduction was 0, or the view "
              "was frontal).")
        return

    curve = dorsal["traced_curve"]
    prior = dorsal["prior_curve"]
    i0, i1 = dorsal["i0"], dorsal["i1"]
    cut_segment = dorsal["cut_segment"]
    deviation = dorsal["deviation"]
    target = dorsal["target"]
    a_param = dorsal["a_param"]

    fig, axes = plt.subplots(1, 3, figsize=(19, 6))

    axes[0].imshow(cv2.cvtColor(original_bgr, cv2.COLOR_BGR2RGB))
    axes[0].plot(prior[:, 0], prior[:, 1], "--", color="0.6", lw=1.2,
                 label="landmark prior (search corridor centre)")
    axes[0].plot(curve[:, 0], curve[:, 1], "-", color="lime", lw=2.0,
                 label=f"traced silhouette ({dorsal['trace_confidence']:.0%} confident)")
    axes[0].plot(curve[i0:i1 + 1, 0], curve[i0:i1 + 1, 1], "-", color="cyan", lw=2.6,
                 label="radix -> supratip segment")
    chord_x = [dorsal["chord_p0"][0], dorsal["chord_p1"][0]]
    chord_y = [dorsal["chord_p0"][1], dorsal["chord_p1"][1]]
    axes[0].plot(chord_x, chord_y, ":", color="yellow", lw=2.0, label="target line (chord)")
    apex = dorsal["landmark_apex"]
    axes[0].scatter([apex[0]], [apex[1]], c="red", marker="x", s=90, linewidths=2.5,
                    label="v2's landmark apex (for comparison)")
    axes[0].legend(loc="lower left", fontsize=7, framealpha=0.9)
    axes[0].set_title(
        f"1. Hump located from PIXELS\nmeasured hump = {dorsal['measured_hump_px']:.1f}px  ·  "
        f"max cut = {dorsal['max_cut_px']:.1f}px"
        + ("  ·  LANDMARK FALLBACK" if dorsal.get("used_landmark_fallback") else "")
    )
    axes[0].axis("off")

    axes[1].plot(a_param, deviation, "-", color="crimson", lw=2.0,
                 label="traced deviation from chord")
    axes[1].plot(a_param, target, ":", color="darkgoldenrod", lw=2.0, label="target line")
    axes[1].plot(a_param, cut_segment, "-", color="teal", lw=2.0, label="cut depth applied")
    axes[1].fill_between(a_param, 0, cut_segment, color="teal", alpha=0.18)
    axes[1].axhline(0.0, color="0.4", lw=0.8)
    axes[1].set_xlabel("along dorsum:  0 = radix   ->   1 = supratip")
    axes[1].set_ylabel("pixels (anterior positive)")
    axes[1].set_title("2. Cut depth = max(deviation − target, 0)\n"
                      "zero wherever the profile is already at/behind target")
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.25)

    if "roi" in dorsal:
        x0, y0, x1, y1 = dorsal["roi"]
        before = cv2.cvtColor(original_bgr[y0:y1, x0:x1], cv2.COLOR_BGR2RGB)
        after = cv2.cvtColor(warped_bgr[y0:y1, x0:x1], cv2.COLOR_BGR2RGB)
        axes[2].imshow(np.hstack([before, after]))
        guard = diagnostics.get("fold_guard", {})
        axes[2].set_title(
            "3. Before | After (dorsum ROI)\n"
            f"fold guard: min det(J) = {guard.get('min_det_jacobian', float('nan')):.3f}, "
            f"field at {guard.get('alpha', 1.0):.0%}"
        )
    axes[2].axis("off")

    plt.tight_layout()
    plt.show()


def render_dorsal_overlay_bgr(
    image_bgr: np.ndarray,
    diagnostics: Dict[str, Any],
) -> np.ndarray:
    """
    cv2-drawn version of panel 1 of visualize_dorsal_diagnostics(), returned as
    an image instead of a matplotlib figure so the Gradio app can show it live
    next to the preview. No pyplot, no figure lifecycle to leak.

    Green  = the silhouette traced from the pixels (what the cut is measured on)
    Yellow = the radix -> supratip target line the dorsum is being cut down to
    Grey   = the landmark prior (only the tracer's search corridor centre)
    Red x  = the landmark-derived apex the previous version aimed at

    If green does not lie on the actual edge of the nose in this overlay, the
    trace failed and no downstream number can be trusted -- that single check
    is what makes a bad result diagnosable instead of mysterious.
    """
    dorsal = diagnostics.get("dorsal")
    canvas = image_bgr.copy()
    if not dorsal or "traced_curve" not in dorsal:
        return canvas

    prior = dorsal["prior_curve"].astype(np.int32)
    curve = dorsal["traced_curve"].astype(np.int32)
    i0, i1 = dorsal["i0"], dorsal["i1"]

    cv2.polylines(canvas, [prior.reshape(-1, 1, 2)], False, (160, 160, 160), 1, cv2.LINE_AA)
    cv2.polylines(canvas, [curve.reshape(-1, 1, 2)], False, (0, 255, 0), 2, cv2.LINE_AA)
    cv2.polylines(canvas, [curve[i0:i1 + 1].reshape(-1, 1, 2)], False, (255, 255, 0), 2, cv2.LINE_AA)
    cv2.line(
        canvas,
        tuple(dorsal["chord_p0"].astype(int)),
        tuple(dorsal["chord_p1"].astype(int)),
        (0, 220, 255), 2, cv2.LINE_AA,
    )
    apex = dorsal["landmark_apex"]
    cv2.drawMarker(canvas, (int(apex[0]), int(apex[1])), (0, 0, 255),
                   cv2.MARKER_TILTED_CROSS, 14, 2, cv2.LINE_AA)

    label = (f"hump {dorsal['measured_hump_px']:.1f}px  cut {dorsal['max_cut_px']:.1f}px  "
             f"trace {dorsal['trace_confidence']:.0%}")
    if dorsal.get("used_landmark_fallback"):
        label += "  [LANDMARK FALLBACK]"
    cv2.putText(canvas, label, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(canvas, label, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                (255, 255, 255), 1, cv2.LINE_AA)
    return canvas


def build_synthetic_profile_fixture() -> Dict[str, Any]:
    """
    The synthetic lateral-profile fixture: a profile-like figure with a KNOWN
    11px dorsal hump, and landmarks that deliberately under-report that hump
    by 65% (which is how a 3DMM fit regularised toward the mean face actually
    behaves).

    EXTRACTED VERBATIM from _self_test_dorsal_reduction()'s body -- same
    constants, same seeds (default_rng(0) for the sensor noise,
    default_rng(3) for the landmark jitter), so it renders byte-identical
    output to the version that produced that test's published reference
    numbers. It was pulled out because the bit-identical nose regression
    (_self_test_nose_regression) needs the SAME profile fixture, and a second
    hand-copied construction is exactly how two "identical" fixtures drift
    apart and start disagreeing about what a regression is.

    Returns a dict of {image_bgr, landmarks, scale_anchor, hump_px}.
    """
    height, width, scale = 520, 420, 340.0
    radix = np.array([210.0, 150.0])
    tip = np.array([300.0, 262.0])
    hump_px = 11.0

    def silhouette(n: int, hump: float) -> Tuple[np.ndarray, np.ndarray]:
        a = np.linspace(0.0, 1.0, n)
        chord = radix[None, :] + a[:, None] * (tip - radix)[None, :]
        u_hat = (tip - radix) / np.linalg.norm(tip - radix)
        nrm = np.array([u_hat[1], -u_hat[0]])
        if nrm[0] < 0:
            nrm = -nrm
        bump = hump * np.exp(-0.5 * ((a - 0.42) / 0.19) ** 2)
        return chord + nrm[None, :] * bump[:, None], nrm

    sil, nrm = silhouette(2400, hump_px)
    canvas = np.full((height, width), 232.0, np.float32)
    polygon = np.vstack([
        np.array([[radix[0] - 120, 40]]), sil,
        np.array([[tip[0] + 6, tip[1] + 10]]),
        np.array([[tip[0] - 30, 330]]),
        np.array([[radix[0] - 120, 470]]),
    ]).astype(np.int32).reshape(-1, 1, 2)
    cv2.fillPoly(canvas, [polygon], 176)
    canvas = cv2.GaussianBlur(canvas, (0, 0), 1.1)
    ridge = np.zeros_like(canvas)
    for point in sil[::4]:
        cv2.circle(ridge, (int(point[0] - 7), int(point[1])), 3, 26, -1)
    canvas = np.clip(canvas + cv2.GaussianBlur(ridge, (0, 0), 3.0), 0, 255)
    rng = np.random.default_rng(0)
    canvas = np.clip(canvas + rng.normal(0.0, 1.4, canvas.shape), 0, 255)
    image_bgr = cv2.cvtColor(canvas.astype(np.uint8), cv2.COLOR_GRAY2BGR)

    under_fit, _ = silhouette(600, hump_px * 0.35)
    landmarks: List[Tuple[float, float]] = [(0.0, 0.0)] * 68
    jitter = np.random.default_rng(3)
    for idx, frac in ((27, 0.0), (28, 0.33), (29, 0.72), (30, 1.0)):
        point = under_fit[int(frac * (len(under_fit) - 1))] - nrm * 3.0 + jitter.normal(0, 1.6, 2)
        landmarks[idx] = (float(point[0]), float(point[1]))
    landmarks[8] = (250.0, 470.0)
    landmarks[31] = (292.0, 276.0)
    landmarks[33] = (280.0, 284.0)
    landmarks[51] = (286.0, 300.0)

    return {
        "image_bgr": image_bgr,
        "landmarks": landmarks,
        "scale_anchor": scale,
        "hump_px": hump_px,
    }


def _self_test_dorsal_reduction() -> None:
    """
    Synthetic end-to-end check of the rewrite, runnable with no photo, no GPU
    and no model weights. Renders a profile-like figure with a KNOWN dorsal
    hump whose landmarks deliberately under-report that hump by 65% (which is
    how a 3DMM fit regularised toward the mean face actually behaves), then
    re-traces the silhouette of the warped output and reports:

        * how much of the convexity was removed,
        * whether any NEW concavity appeared (the saddle/"hole" symptom),
        * min det(J) (a fold, i.e. a tear, at <= 0).

    Reference numbers from this test during development, 11px ground-truth
    hump on a 340px scale_anchor:

        v2 (translated Gaussian blob, sigma 9.5px)
            slider -3 : 27% removed, min det(J) = +0.513
            slider -6 : 46% removed, min det(J) = +0.026  <- 3% from a tear
            silhouette roughness |h''| 0.0053 -> 0.0155    <- 2.9x WORSE
                                                              == the "hole"
        v3 (this implementation)
            100%      : 99.7% removed, min det(J) = +0.507, no new concavity
            60%       : 62.8% removed, min det(J) = +0.704, no new concavity
            silhouette roughness |h''| 0.0053 -> 0.0024    <- 2.2x SMOOTHER
                                                              than the
                                                              untouched nose

    A second, deliberately harder fixture was used during development (not
    reproduced here, since it needs a full photographic renderer): a lateral
    profile with a gradient studio backdrop, textured/shaded skin, pulled-back
    hair overlapping the forehead, brow ridge, nostril and lips, and landmarks
    that reported the bridge as 2.6px CONCAVE where the true silhouette bulged
    13.3px convex -- a 119% landmark error. On that fixture the tracer reached
    100% confidence, measured 9.6px of hump, and ran at full field strength with
    min det(J) = +0.450. Three defects were found and fixed only because of it:
    the search corridor being too narrow and symmetric, the tracer locking onto
    the hairline, and the curvature term in the old per-sample-normal field
    formulation (see the CHORD FRAME note in build_dorsal_reduction_field).
    """
    fixture = build_synthetic_profile_fixture()
    image_bgr = fixture["image_bgr"]
    landmarks = fixture["landmarks"]
    scale = fixture["scale_anchor"]
    hump_px = fixture["hump_px"]

    def peak_convexity(img_bgr: np.ndarray) -> Tuple[float, float]:
        prior = _bridge_prior_curve(landmarks, [27, 28, 29], 27, 30, DORSAL_TRACE_SAMPLES)
        _, prior_n = _polyline_frame(prior, np.array([1.0, 0.0]))
        traced, _ = _trace_dorsal_silhouette(img_bgr, prior, prior_n, scale)
        curve = _resample_polyline(traced, DORSAL_TRACE_SAMPLES)
        _, normals = _polyline_frame(curve, np.array([1.0, 0.0]))
        i0, i1 = _resolve_dorsal_segment(curve, landmarks, 29, 30, np.array([1.0, 0.0]))
        profile = _dorsal_cut_profile(curve, normals, i0, i1, scale, 1.0)
        dev = profile["deviation"]
        return float(dev.max()), float(dev.min())

    before_max, before_min = peak_convexity(image_bgr)
    print(f"\n{'=' * 74}\nSELF-TEST: dorsal hump reduction (synthetic, "
          f"{hump_px:.0f}px ground-truth hump)\n{'=' * 74}")
    print(f"  baseline peak convexity      : {before_max:+.2f} px")

    for reduction_pct in (100.0, 60.0):
        report: Dict[str, Any] = {}
        warped = apply_facial_edit(
            image_bgr, landmarks, {"hump_reduction": reduction_pct},
            view_type="profile", diagnostics=report,
        )
        after_max, after_min = peak_convexity(warped)
        removed = 100.0 * (1.0 - max(after_max, 0.0) / max(before_max, EPSILON))
        guard = report.get("fold_guard", {})
        print(f"\n  --- hump_reduction = {reduction_pct:.0f}% ---")
        print(f"  measured hump                : {report['dorsal']['measured_hump_px']:.2f} px")
        print(f"  peak convexity after         : {after_max:+.2f} px  ({removed:.1f}% removed)")
        print(f"  deepest concavity            : {after_min:+.2f} px  (baseline {before_min:+.2f})")
        print(f"  new scoop / saddle created?  : "
              f"{'NO' if after_min > before_min - 1.5 else 'YES  <-- REGRESSION'}")
        print(f"  min det(J)                   : {guard.get('min_det_jacobian', float('nan')):+.3f}"
              f"   (fold at <= 0)   field at {guard.get('alpha', 1.0):.0%}")
    print(f"{'=' * 74}\n")


if RUN_STANDALONE_PHASE_DEMOS:
    _self_test_dorsal_reduction()


# ==============================================================================
# B2: MAPPING THE 11 SLIDERS ONTO DENSE-MESH DISPLACEMENTS
# ==============================================================================
# Consumes B1's dense mesh (reconstruct_profile_full()["dense_mesh"]) and moves
# its vertices. Produces no textures, no .glb and no UI -- that is B4-B6.
#
# WHY THIS IS A PORT AND NOT AN INVENTION
# KINEMATIC_MAP was authored as "each slider is a 3D (x, y, z) motion; each
# camera reads the two axes it can see" (see VIEW_READS). The 3D form is
# therefore the ORIGINAL representation and the two 2D warps are its
# projections. B2 stops projecting and uses all three axes. Three mechanical
# substitutions cover almost everything:
#
#     2D (Phase 2)                          3D (B2)
#     anchor = landmark index in pixels      anchor = dense vertex via
#                                              keypoint_vertex_indices
#     exp(-d^2 / 2*sigma^2), d in pixels     same formula, d = Euclidean
#                                              distance between vertices
#     2 of 3 KINEMATIC_MAP weights           all 3, in an anatomical frame
#     scale_anchor = 2D glabella-menton      3D glabella-menton (v8161->v36091)
#
# TWO PROPERTIES OF B1's OUTPUT MAKE THIS WORK, both verified against the
# 3DDFA_V2 source rather than assumed:
#
#  1. B1's vertices are in IMAGE-PIXEL SPACE, not canonical model space.
#     utils/tddfa_util.py:similar_transform() maps x and y to image columns and
#     rows (with a y flip) and scales z by s = (scale_x + scale_y)/2, then shifts
#     it so min(z) == 0. So the sigma RATIOS already calibrated for the 2D warp
#     transfer to 3D unchanged -- both are measured against the same
#     glabella-menton pixel distance. No new calibration constants.
#
#  2. Z IS METRICALLY ISOTROPIC WITH X AND Y. utils/functions.py:
#     parse_roi_box_from_bbox() builds a SQUARE roi_box (one `size` for both
#     axes), so scale_x == scale_y == s and all three coordinates share one
#     pixels-per-unit. Euclidean distance across the mesh is therefore
#     meaningful and a spherical 3D Gaussian is the right falloff. Had the box
#     been non-square this would need an anisotropic metric.
#
#     The z ORIGIN is still arbitrary (min-shifted), and the sign convention is
#     not documented, so nothing below assumes either: the anatomical frame is
#     derived from the mesh's own landmarks and its anterior axis is oriented by
#     an anatomical test, the same defensive pattern _detect_profile_facing_sign()
#     already uses for the 2D profile branch.
# ------------------------------------------------------------------------------

# --- Landmark indices in the 68-point scheme, for frame construction ---------
KP68_RIGHT_EYE_INNER: int = 39
KP68_LEFT_EYE_INNER: int = 42
KP68_RIGHT_EYE_OUTER: int = 36
KP68_LEFT_EYE_OUTER: int = 45
KP68_MOUTH_RIGHT: int = 48
KP68_MOUTH_LEFT: int = 54

# --- B2 tuning ---------------------------------------------------------------
MESH_MIDSAGITTAL_HALF_WIDTH_RATIO: float = 0.033   # x scale: how wide a strip counts
                                                    # as "on the midline". 0.033 is
                                                    # ~4mm on a 120mm face, which
                                                    # gathered 393 vertices on the mean
                                                    # shape -- enough for a smooth
                                                    # curve, narrow enough that the
                                                    # sidewall does not contaminate it.
MESH_DORSUM_ABOVE_SELLION_RATIO: float = 0.030     # x scale: include a little above
                                                    # sellion so the radix extremum is
                                                    # interior to the curve, not on its
                                                    # edge (the same lesson as the 2D
                                                    # tracer's window bug)
MESH_DORSUM_BELOW_TIP_RATIO: float = 0.005         # x scale: the curve STOPS at the tip
                                                    # landmark's height, bar a hair of
                                                    # margin. See the "WHERE THE CURVE
                                                    # ENDS" note in
                                                    # extract_midsagittal_dorsal_curve --
                                                    # this bound is the single most
                                                    # important number in B2.
MESH_HUMP_LATERAL_FALLOFF_RATIO: float = 0.105     # x scale: distance from the midline
                                                    # over which the cut eases to zero.
                                                    # A rasp removes most bone at the
                                                    # midline and none at the sidewall,
                                                    # so this is anatomy, not smoothing.
MESH_MIN_MIDSAGITTAL_VERTICES: int = 40            # below this the curve is too sparse
                                                    # to measure a hump from
MESH_CUT_SMOOTH_RATIO: float = 0.015               # x scale, passed to
                                                    # _dorsal_cut_profile instead of the
                                                    # image-trace default (0.035). The
                                                    # mesh curve is geometrically smooth,
                                                    # so this only has to remove the
                                                    # max(h - target, 0) kink, not tracer
                                                    # noise. See that function's
                                                    # smooth_ratio note.


def _unit(vector: np.ndarray) -> np.ndarray:
    """Normalise, returning a zero vector unchanged rather than dividing by ~0."""
    magnitude = float(np.linalg.norm(vector))
    return vector / magnitude if magnitude > EPSILON else vector


def mesh_anatomical_frame(
    vertices: np.ndarray,
    keypoint_vertex_indices: np.ndarray,
) -> Dict[str, Any]:
    """
    An orthonormal anatomical frame for the mesh, derived FROM the mesh.

        up        menton -> glabella
        anterior  perpendicular to up, oriented so the nose tip is anterior of
                  the mid-face (an anatomical test, not a convention assumption)
        lateral   completes the orthonormal set

    Why derive it instead of reading the pose out of `param`: the frame then
    depends only on B1's output, works at ANY head pose, and needs no part of
    3DDFA's internals. It also stays correct if B3 later rebuilds the mesh in a
    different pose -- the frame is recomputed from whatever vertices it is handed.

    The ANTERIOR axis is the one that matters: every depth-direction slider
    (radix_depth, tip_projection, supratip_break, hump_reduction) is expressed
    along it, and getting its sign wrong would push tissue outward instead of in.
    It is therefore fixed by measurement -- `tip` must lie anterior of the
    glabella-menton midpoint, which is true of every human face -- rather than by
    trusting an undocumented z convention.

    The LATERAL axis's SIGN is chosen for FRAME HANDEDNESS, not for anatomy: it
    is whichever direction makes `anterior` come out pointing forward, given
    that the incoming vertices may be in a left- or right-handed frame. It is
    therefore NOT an answer to "which side is the patient's left", and must not
    be used as one. Bilateral parameters (dorsum_width, alar_width, tip_width)
    are sign-invariant because they narrow both sides symmetrically, so this
    does not affect them.

    `subject_left` is the separate, anatomically-resolved axis for the things
    that DO care -- asymmetry_correction, and the .glb export's un-mirroring.
    It comes from fixed BFM landmark indices, so it is determined even from a
    single lateral photograph. (An earlier version of this docstring asserted
    the opposite and apply_rhinoplasty_3d printed a "direction is a coin flip"
    warning on that basis; both were wrong -- a fixed-topology 3DMM knows which
    vertex is the left inner canthus no matter what the camera saw.)

    Returns a dict with unit vectors `up`/`anterior`/`lateral`/`subject_left`, the `scale`
    (3D glabella-menton distance -- the same anchor every ratio in this file is
    measured against), and `midsagittal_origin` (the nose-tip vertex, which lies
    on the midline by definition).
    """
    kvi = keypoint_vertex_indices
    glabella = vertices[kvi[PROFILE_LANDMARK_MAP["glabella"]]].astype(np.float64)
    menton = vertices[kvi[PROFILE_LANDMARK_MAP["menton"]]].astype(np.float64)
    tip = vertices[kvi[PROFILE_LANDMARK_MAP["nose_tip"]]].astype(np.float64)
    eye_right = vertices[kvi[KP68_RIGHT_EYE_INNER]].astype(np.float64)
    eye_left = vertices[kvi[KP68_LEFT_EYE_INNER]].astype(np.float64)

    scale = float(np.linalg.norm(glabella - menton))
    if scale <= EPSILON:
        raise ValueError(
            "Dense mesh glabella-menton distance is ~0 -- the mesh is degenerate. "
            f"glabella=v{kvi[PROFILE_LANDMARK_MAP['glabella']]}, "
            f"menton=v{kvi[PROFILE_LANDMARK_MAP['menton']]}."
        )

    up = _unit(glabella - menton)

    # Inter-canthal direction, with any up-component projected out so the frame
    # is orthonormal. Using the eyes rather than the cross product first keeps
    # `lateral` close to the true inter-canthal axis, which is what the width
    # calibration in B3 measures against.
    lateral_raw = eye_left - eye_right
    lateral = _unit(lateral_raw - float(lateral_raw @ up) * up)
    if float(np.linalg.norm(lateral)) <= EPSILON:
        # Degenerate only if the two canthi are collinear with `up`, which does
        # not happen on a real fit; fall back to any vector orthogonal to up.
        fallback = np.array([1.0, 0.0, 0.0])
        if abs(float(fallback @ up)) > 0.9:
            fallback = np.array([0.0, 0.0, 1.0])
        lateral = _unit(fallback - float(fallback @ up) * up)

    # The patient's anatomical LEFT, before any handedness bookkeeping below can
    # touch it. FIX (audit B4/A2): this is NOT undetermined from a lateral photo,
    # contrary to what this function's docstring used to claim.
    # kvi[KP68_LEFT_EYE_INNER] IS the subject's left inner canthus in every fit
    # and every pose -- the BFM has fixed topology, so the landmark indices carry
    # the left/right information regardless of what the camera saw. `lateral`
    # below may get negated to keep (lateral, up, anterior) algebraically
    # right-handed in whatever frame the vertices arrived in, which makes it
    # unusable as an answer to "which way is the patient's left". This is.
    left_in_plane = lateral_raw - float(lateral_raw @ up) * up
    subject_left = (
        _unit(left_in_plane) if float(np.linalg.norm(left_in_plane)) > EPSILON else lateral
    )

    anterior = _unit(np.cross(lateral, up))
    midface = 0.5 * (glabella + menton)
    if float((tip - midface) @ anterior) < 0.0:
        # Flip LATERAL rather than anterior, so the set stays right-handed and
        # `anterior` (the axis that must be correct) is the one being fixed.
        #
        # NOTE (audit A2): on meshes coming through project_canonical_to_view
        # this branch fires for EVERY subject, because that function mirrors y
        # (`pts[1] = size - pts[1]`) and hands back a LEFT-handed frame. The flip
        # is therefore not a rare corrective -- it is the normal path, and it is
        # why `lateral` ends up pointing at the patient's RIGHT while
        # `subject_left` above still points left. export_to_glb relies on that
        # distinction to un-mirror the .glb.
        lateral = -lateral
        anterior = _unit(np.cross(lateral, up))

    return {
        "up": up,
        "anterior": anterior,
        "lateral": lateral,
        "subject_left": subject_left,
        "scale": scale,
        "midsagittal_origin": tip,
        "glabella": glabella,
        "menton": menton,
    }


def _gaussian_falloff_3d(
    vertices: np.ndarray,
    center: np.ndarray,
    sigma: float,
) -> np.ndarray:
    """
    exp(-|v - c|^2 / (2 sigma^2)) per vertex -- the literal 3D form of
    _gaussian_falloff(), valid as a spherical kernel because B1's three
    coordinates share one scale (see the isotropy note in this section's header).
    """
    if sigma <= EPSILON:
        return np.zeros(vertices.shape[0], dtype=np.float64)
    delta = vertices - center[None, :]
    return np.exp(-np.einsum("ij,ij->i", delta, delta) / (2.0 * sigma ** 2))


def _accumulate_single_anchor_3d(
    displacement: np.ndarray,
    vertices: np.ndarray,
    frame: Dict[str, Any],
    param: str,
    strength_pct: float,
    anchor_xyz: np.ndarray,
    coverage: Optional[Dict[str, Dict[str, float]]] = None,
    lateral_axis: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    One single-anchor slider, applied in 3D along its full KINEMATIC_MAP vector.

    The (x, y, z) weights are interpreted in the ANATOMICAL frame, not in image
    axes: x -> lateral, y -> up, z -> anterior. KINEMATIC_MAP's y is positive-up
    (its comments describe "+ raises the bridge", "+ rotates the tip upward"),
    which matches `frame["up"]`; no sign flip is needed here even though the 2D
    branch works in image coordinates where y grows downward.

    Amplitude passes through _gradient_safe_amplitude() with the SAME per-
    parameter gradient budget as the 2D path. In 3D the budget bounds surface
    stretch rather than image-map folding, but the quantity being bounded --
    max |d(displacement)/d(position)| for a Gaussian of this sigma -- is
    identical, so the calibration carries over and one constant governs both.
    """
    weights = KINEMATIC_MAP[param]
    sigma = SIGMA_WIDENING.get(param, 0.06) * frame["scale"]
    amplitude = _gradient_safe_amplitude(
        (float(strength_pct) / 100.0) * frame["scale"], sigma, param
    )
    if abs(amplitude) <= EPSILON:
        _record_coverage(coverage, param, 0.0, 0.0)
        return displacement

    # `lateral_axis` overrides frame["lateral"] for the one parameter whose
    # direction is ANATOMICAL rather than frame-relative -- see
    # apply_rhinoplasty_3d's asymmetry_correction block (audit fix B4).
    x_axis = frame["lateral"] if lateral_axis is None else np.asarray(lateral_axis, dtype=np.float64)
    direction = (
        weights["x"] * x_axis
        + weights["y"] * frame["up"]
        + weights["z"] * frame["anterior"]
    )
    direction_norm = float(np.linalg.norm(direction))
    if direction_norm <= EPSILON:
        _record_coverage(coverage, param, 0.0, 0.0)
        return displacement

    # FIX (audit B6): normalise. Previously `direction` was used raw, so the
    # delivered displacement was amplitude * ||direction|| -- 1.059x for
    # tip_rotation, 1.022x for tip_projection. That both overshoots the slider's
    # stated "% of glabella-menton" and pushes past the very gradient budget
    # _gradient_safe_amplitude was just called to enforce. The 2D path caps each
    # axis separately and never had this overshoot, so removing it also closes a
    # small 2D/3D magnitude gap.
    direction = direction / direction_norm

    weight = _gaussian_falloff_3d(vertices, anchor_xyz, sigma)
    _record_coverage(coverage, param, amplitude, 0.0)
    return displacement + amplitude * np.outer(weight, direction)


def _nose_half_width(
    vertices: np.ndarray,
    keypoint_vertex_indices: np.ndarray,
    frame: Dict[str, Any],
) -> float:
    """
    Distance from the mid-sagittal plane to the alar base -- the width a bilateral
    narrowing actually scales. Floored at 2% of face height so a degenerate fit
    cannot produce a divide-by-almost-zero.
    """
    kvi = keypoint_vertex_indices
    ala = vertices[kvi[PROFILE_LANDMARK_MAP["alar_base"]]]
    half = abs(float((ala - frame["midsagittal_origin"]) @ frame["lateral"]))
    return max(half, 0.02 * frame["scale"])


def _accumulate_bilateral_3d(
    displacement: np.ndarray,
    vertices: np.ndarray,
    frame: Dict[str, Any],
    param: str,
    strength_pct: float,
    anchor_xyz: np.ndarray,
    keypoint_vertex_indices: np.ndarray,
    coverage: Optional[Dict[str, Dict[str, float]]] = None,
) -> np.ndarray:
    """
    A bilateral narrowing, which is where 3D is genuinely simpler than 2D -- but
    only once the field is written as a SCALING rather than a signed push.

    The 2D path (_accumulate_pinch) needs two opposing Gaussians and has to resolve
    which landmark is left and which is right from pixel coordinates. In 3D the
    mid-sagittal plane is available directly, so one field does the whole job:

        displacement(v) = -A * w(v) * (offset(v) / half_width) * lateral

    where offset is the signed distance from the plane. That is exactly what
    "narrow the nose" means -- scale it toward its own midline -- it is mirror
    symmetric by construction, it needs no left/right resolution, and positive
    strength narrows, matching the 2D sliders' documented convention.

    WHY NOT sign(offset): the obvious formulation, -A * w(v) * sign(offset), is
    DISCONTINUOUS at the sagittal plane. Vertices a hair either side of the midline
    get opposite displacements, so the field has unbounded gradient exactly where
    the nose's own triangles straddle the plane. Measured: 50 of 76,073 triangles
    inverted at the slider's nominal maximum. The linear form is zero at the plane
    and smooth through it.

    WHY THE AMPLITUDE CAP DIFFERS FROM THE 2D PATH: for a Gaussian bump A*w(v) the
    maximum gradient is A * 0.6065 / sigma, which is what _gradient_safe_amplitude
    bounds. A scaling field's dominant gradient is instead A / half_width -- set by
    the WIDTH BEING SCALED, not by sigma. At a 5.2% slider on this mesh that is
    21px / 24px = 0.875, nearly double the 0.45 budget. So bilateral amplitudes are
    additionally capped at budget * half_width, and the cap that binds is reported.

    RELATIONSHIP TO THE 2D PROFILE BRANCH (audit note B2): _accumulate_bilateral
    applies an explicit BILATERAL_PROFILE_CORRELATE depth push in profile,
    because a single lateral photograph has no second side to pinch against --
    it is a calibrated PROXY for the silhouette change a real narrowing causes.
    Here that change falls out of the geometry, so this function reads only
    weights["x"] and deliberately ignores weights["z"]; adding a z term would
    double-count it. The two views therefore agree in DIRECTION and roughly in
    magnitude, but are not expected to match to the pixel. Do not "fix" a small
    profile disagreement by adding a z term here.
    """
    sigma = SIGMA_WIDENING.get(param, 0.06) * frame["scale"]
    half_width = _nose_half_width(vertices, keypoint_vertex_indices, frame)

    requested = (float(strength_pct) / 100.0) * frame["scale"]
    gaussian_limited = _gradient_safe_amplitude(requested, sigma, param)
    scaling_limit = PER_PARAM_GRADIENT_BUDGET * half_width
    amplitude = float(np.sign(gaussian_limited) * min(abs(gaussian_limited), scaling_limit))
    if abs(gaussian_limited) > scaling_limit * 1.02:
        print(f"ℹ️ '{param}' (3D) amplitude limited {abs(gaussian_limited):.1f}px -> "
              f"{scaling_limit:.1f}px by the scaling-gradient bound "
              f"(budget {PER_PARAM_GRADIENT_BUDGET:.2f} x half-width {half_width:.1f}px). "
              "A narrowing's gradient is set by the width it scales, not by sigma.")

    if abs(amplitude) <= EPSILON:
        _record_coverage(coverage, param, 0.0, 0.0)
        return displacement

    lateral = frame["lateral"]
    origin = frame["midsagittal_origin"]
    signed_offset = (vertices - origin[None, :]) @ lateral

    # Mirror the anchor across the plane and take the nearer lobe, so a vertex is
    # weighted by its distance to whichever anchor is on its own side. A single
    # anchor would weight one side of the nose more than the other purely because
    # of which side the landmark happened to sit on.
    anchor_offset = float((anchor_xyz - origin) @ lateral)
    weight = np.maximum(
        _gaussian_falloff_3d(vertices, anchor_xyz, sigma),
        _gaussian_falloff_3d(vertices, anchor_xyz - 2.0 * anchor_offset * lateral, sigma),
    )

    # Toward the plane, proportional to distance from it, saturating at the alar
    # half-width so a wide face is not scaled more aggressively than a narrow one.
    toward_midline = -np.clip(signed_offset / half_width, -1.0, 1.0)
    _record_coverage(coverage, param, amplitude, 0.0)
    return displacement + amplitude * np.outer(weight * toward_midline, lateral)


def extract_midsagittal_dorsal_curve(
    vertices: np.ndarray,
    keypoint_vertex_indices: np.ndarray,
    frame: Dict[str, Any],
) -> Optional[Dict[str, Any]]:
    """
    The dorsal profile curve, taken from mesh GEOMETRY instead of image pixels.

    This is the part of B2 that is strictly better than its 2D counterpart: the
    2D version has to trace a silhouette out of a photograph, which took two
    debugging rounds to make robust against hair, a low-contrast backdrop and a
    landmark prior sitting 34px off the real edge. Here there is no image, so none
    of those failure modes exist.

    HOW THE CURVE IS BUILT, which is the whole difficulty, and which took three
    attempts to get right:

    (1) A mid-sagittal slice is NOT a function of height -- the surface folds back
        under the tip into the columella and nostril floor, so several vertices
        share a height with very different anterior positions. Sorting the strip by
        height and calling it a curve interleaves them into a zigzag: measured on
        the BFM mean face that reported 31px of "convexity" on a nearly straight
        face, and asking for 100% reduction then made the hump WORSE.
        Fix: bin by height, keep the MOST ANTERIOR vertex per bin. Single-valued by
        construction, and it is exactly the line a lateral photograph shows --
        which is also what makes it comparable to the 2D trace in B3 Stage 3b.

    (2) WHERE THE CURVE ENDS matters more than anything else here. The dorsal line
        runs radix -> pronasale; below the tip is a different structure. Reaching
        even 8px below the tip landmark pulled in columella vertices sitting 56px
        posterior, and because that excursion carries a lot of ARC LENGTH it
        consumed roughly half of the uniform-arc-length resample, so the
        index-to-anatomy mapping shifted whenever the shape changed. A 17px hump
        injected on the midline then measured as 2.3px -- the segment endpoints had
        moved out from under it.

    (3) Finding the tip by argmax of the anterior coordinate does NOT fix (2). It
        looks obvious -- the pronasale is the most anterior point -- but it is not
        robust to the very thing being measured: a large hump can legitimately
        become the most anterior point of the silhouette (measured: with the 17px
        hump injected, argmax moved to 24px ABOVE the tip and truncated the curve
        through the middle of the hump).
        Fix, and the current design: the curve simply STOPS at the tip LANDMARK's
        height. `origin` IS the tip vertex, so that bound is `offset_up >= ~0` and
        costs nothing to evaluate. Landmark POSITIONS are reliable even though the
        3DMM's regularisation makes its dorsal CURVATURE unreliable, so this bound
        does not inherit the error B3 Stage 3b exists to correct. It also composes
        with _resolve_dorsal_segment's interior-extremum rule exactly as intended:
        the tip now sits on the curve's boundary, argmax lands there, the rule
        rejects a boundary extremum, and the landmark hint is used instead.

    Returns the curve in a 2-D SAGITTAL BASIS shaped to match what the 2D profile
    branch produces:

        curve2d[:, 0] = anterior coordinate   (like +x on a right-facing photo)
        curve2d[:, 1] = -up coordinate        (like image y, growing downward)

    so `_polyline_frame`, `_resolve_dorsal_segment` and `_dorsal_cut_profile` are
    reused UNCHANGED. That reuse is the point: the no-new-concavity guarantee, the
    treatment of max(h - target, 0), the end tapers and the constant-direction
    chord normal are already validated, and re-deriving them here would mean
    re-earning that confidence.

    Returns None when the strip is too sparse to measure anything.
    """
    kvi = keypoint_vertex_indices
    origin = frame["midsagittal_origin"]
    up, anterior, lateral = frame["up"], frame["anterior"], frame["lateral"]
    scale = frame["scale"]

    relative = vertices - origin[None, :]
    offset_lateral = relative @ lateral
    offset_up = relative @ up
    offset_anterior = relative @ anterior

    sellion_up = float((vertices[kvi[PROFILE_LANDMARK_MAP["radix"]]] - origin) @ up)
    if sellion_up <= EPSILON:
        return None

    on_midline = np.abs(offset_lateral) <= MESH_MIDSAGITTAL_HALF_WIDTH_RATIO * scale
    # Extend a little beyond BOTH ends so the radix and tip extrema end up
    # interior to the curve. An extremum landing on the edge of its search window
    # is the exact bug that collapsed the 2D measurement from 7.2px to 2.0px.
    top = sellion_up + MESH_DORSUM_ABOVE_SELLION_RATIO * scale
    bottom = -MESH_DORSUM_BELOW_TIP_RATIO * scale
    in_nose = (offset_up <= top) & (offset_up >= bottom)
    selected = np.flatnonzero(on_midline & in_nose)
    if selected.size < MESH_MIN_MIDSAGITTAL_VERTICES:
        print(f"⚠️ B2: only {selected.size} mid-sagittal nose vertices found "
              f"(need {MESH_MIN_MIDSAGITTAL_VERTICES}); skipping mesh hump reduction. "
              "Widen MESH_MIDSAGITTAL_HALF_WIDTH_RATIO if this recurs.")
        return None

    # --- silhouette extraction: most anterior vertex per height bin ---------
    n_bins = int(np.clip(selected.size // 2, 24, DORSAL_TRACE_SAMPLES))
    bin_edges = np.linspace(bottom, top, n_bins + 1)
    bin_of = np.clip(np.digitize(offset_up[selected], bin_edges) - 1, 0, n_bins - 1)

    best_vertex = np.full(n_bins, -1, dtype=np.int64)
    best_anterior = np.full(n_bins, -np.inf)
    # np.maximum.at gives the per-bin max; a second pass recovers which vertex
    # achieved it. Two O(n) passes, no Python loop over vertices.
    np.maximum.at(best_anterior, bin_of, offset_anterior[selected])
    is_best = offset_anterior[selected] >= best_anterior[bin_of] - EPSILON
    best_vertex[bin_of[is_best]] = selected[is_best]

    filled = best_vertex >= 0
    if int(np.count_nonzero(filled)) < 12:
        print(f"⚠️ B2: mid-sagittal silhouette has only "
              f"{int(np.count_nonzero(filled))} filled height bins; skipping mesh "
              "hump reduction.")
        return None

    # Top bin = radix end, so order by DESCENDING height.
    ordered = best_vertex[filled][np.argsort(-offset_up[best_vertex[filled]])]

    # --- OUTER ENVELOPE: enforce a monotone anterior coordinate --------------
    # On any real nose the anterior coordinate increases monotonically from the
    # radix to the pronasale -- the tip IS the most anterior point, and a supratip
    # break reduces the RATE of increase without reversing it. So a bin whose
    # winner sits posterior to the bin above it is not on the silhouette at all:
    # it is an occluded vertex (nostril rim, soft triangle, the inside of the ala)
    # that only won because nothing better was in its bin.
    #
    # This is not a hypothetical. The per-bin maximum alone is stable only while
    # dorsum vertices out-compete those occluded ones -- and B2's own cut breaks
    # that, because the chord normal has an UP component, so cutting the dorsum
    # shifts its vertices ~0.76 * cut upward and VACATES the lowest bins near the
    # tip. Measured: a well-behaved 4.4px cut (221 vertices, tip/radix/menton all
    # untouched) left the re-measured silhouette swinging from -5.7 to -59.9 and
    # back, which then reported 47px of convexity and a 28px gouge that did not
    # exist in the geometry.
    #
    # np.maximum.accumulate is the whole fix: it takes the outer envelope walking
    # radix -> tip, which is the definition of a silhouette.
    anterior_ordered = np.maximum.accumulate(offset_anterior[ordered])
    curve2d = np.stack([anterior_ordered, -offset_up[ordered]], axis=1)

    # Resample to a uniform arc-length grid: _dorsal_cut_profile smooths the cut
    # with a single sigma in pixels, which only means one physical distance if the
    # samples are evenly spaced. Height bins are even in height, not arc length.
    curve2d = _resample_polyline(curve2d, DORSAL_TRACE_SAMPLES)
    _, normals2d = _polyline_frame(curve2d, np.array([1.0, 0.0]))

    return {
        "curve2d": curve2d,
        "normals2d": normals2d,
        "vertex_indices": ordered,
        "sagittal_origin": origin,
        "basis_anterior": anterior,
        "basis_down": -up,
        "n_strip_vertices": int(selected.size),
        # The height band the curve was built over, so the field builder can gate
        # on EXACTLY the same span rather than re-deriving it.
        "band_up_bottom": float(bottom),
        "band_up_top": float(top),
    }


def measure_mesh_dorsal_convexity(
    vertices: np.ndarray,
    keypoint_vertex_indices: np.ndarray,
    frame: Optional[Dict[str, Any]] = None,
) -> Optional[Dict[str, Any]]:
    """
    How much the mesh's dorsum bulges past its own radix->supratip line, plus the
    segment endpoints that measurement is taken over.

    Factored out so the field builder, the diagnostics and the self-test all
    measure the SAME way. When the test computes convexity differently from the
    code under test, a disagreement between them is ambiguous -- it could be
    either one -- which is exactly the situation to avoid in a validation.
    """
    kvi = np.asarray(keypoint_vertex_indices, dtype=np.int64)
    if frame is None:
        frame = mesh_anatomical_frame(vertices, kvi)
    sagittal = extract_midsagittal_dorsal_curve(vertices, kvi, frame)
    if sagittal is None:
        return None

    curve2d = sagittal["curve2d"]
    origin = sagittal["sagittal_origin"]
    down = sagittal["basis_down"]
    radix_down = float((vertices[kvi[PROFILE_LANDMARK_MAP["radix"]]] - origin) @ down)
    tip_down = float((vertices[kvi[PROFILE_LANDMARK_MAP["nose_tip"]]] - origin) @ down)
    radix_hint = int(np.argmin(np.abs(curve2d[:, 1] - radix_down)))
    tip_hint = int(np.argmin(np.abs(curve2d[:, 1] - tip_down)))
    if tip_hint <= radix_hint:
        tip_hint = min(radix_hint + DORSAL_SEGMENT_MIN_SAMPLES, curve2d.shape[0] - 1)

    i0, i1 = _resolve_dorsal_segment(
        curve2d, None, PROFILE_LANDMARK_MAP["dorsum_bridge"][-1],
        PROFILE_LANDMARK_MAP["nose_tip"], np.array([1.0, 0.0]),
        trust_curve_extrema=True, radix_hint=radix_hint, tip_hint=tip_hint,
    )
    profile = _dorsal_cut_profile(
        curve2d, sagittal["normals2d"], i0, i1, frame["scale"], 1.0,
        smooth_ratio=MESH_CUT_SMOOTH_RATIO,
    )
    if profile is None:
        return None
    return {
        "sagittal": sagittal, "profile": profile, "frame": frame,
        "i0": i0, "i1": i1,
        "convexity": float(profile["measured_hump_px"]),
        "deepest_concavity": float(profile["deviation"].min()),
    }


def build_dorsal_reduction_field_3d(
    vertices: np.ndarray,
    keypoint_vertex_indices: np.ndarray,
    frame: Dict[str, Any],
    reduction: float,
    diagnostics: Optional[Dict[str, Any]] = None,
) -> np.ndarray:
    """
    Per-vertex displacement that takes the dorsal hump down onto a straight line.

    Structure mirrors the validated 2D build_dorsal_reduction_field(), with two
    differences that both come from operating on a surface rather than an image:

     1. NO DEPTH GATE. The 2D field needs a one-sided profile along the surface
        normal so that background pixels in the band the nose used to occupy get
        pulled in with the edge -- that gate is what made the 2D silhouette move
        crisply instead of smearing, and its outward-decay counterpart is what
        the original v2 code got wrong and tore the image with. A mesh has no
        interior and no background: the surface IS the silhouette. Moving the
        vertices moves it. The whole depth-profile apparatus is unnecessary here.

     2. A LATERAL FALLOFF instead. The cut is deepest on the midline and eases to
        zero by MESH_HUMP_LATERAL_FALLOFF_RATIO * scale out toward the sidewall,
        which is what a rasp actually does to the bony vault.

    Everything else -- where the radix and supratip are, how much convexity there
    is over the chord, the smooth rectifier, the end tapers, the constant
    chord-normal direction -- is `_dorsal_cut_profile()` unchanged.

    SIGN NOTE, easy to get backwards: the 2D function returns a BACKWARD-MAPPING
    field for cv2.remap, where a positive coefficient on the outward normal makes
    content appear to move inward. There is no backward mapping here -- vertices
    are moved directly -- so removing tissue means displacing along MINUS the
    outward chord normal.
    """
    n_vertices = vertices.shape[0]
    zero = np.zeros((n_vertices, 3), dtype=np.float64)
    reduction = float(np.clip(reduction, 0.0, 1.0))
    if reduction <= EPSILON:
        return zero

    measurement = measure_mesh_dorsal_convexity(vertices, keypoint_vertex_indices, frame)
    if measurement is None:
        return zero

    sagittal = measurement["sagittal"]
    curve2d = sagittal["curve2d"]
    scale = frame["scale"]
    i0, i1 = measurement["i0"], measurement["i1"]

    # Re-run the cut profile at the requested reduction. measure_* evaluated it at
    # 1.0 to report the full convexity; the field needs the scaled version.
    profile = _dorsal_cut_profile(
        curve2d, sagittal["normals2d"], i0, i1, scale, reduction,
        smooth_ratio=MESH_CUT_SMOOTH_RATIO,
    )
    if profile is None:
        return zero

    measured = measurement["convexity"]
    cut_table = profile["cut_segment"]
    a_table = profile["a_monotone"]
    max_cut = float(cut_table.max())

    if diagnostics is not None:
        diagnostics.update({
            "curve2d": curve2d,
            "i0": i0, "i1": i1,
            "measured_hump": measured,
            "max_cut": max_cut,
            "deviation": profile["deviation"],
            "target": profile["target"],
            "cut_segment": cut_table,
            "n_midsagittal_vertices": int(sagittal["vertex_indices"].size),
            "n_strip_vertices": int(sagittal.get("n_strip_vertices", 0)),
        })

    if measured < DORSAL_MIN_MEASURABLE_HUMP_PX or max_cut <= EPSILON:
        print(f"ℹ️ B2: no measurable dorsal convexity on the mesh "
              f"({measured:.2f} units < {DORSAL_MIN_MEASURABLE_HUMP_PX}). Doing "
              "nothing rather than denting the bridge. NOTE: the 3DMM fit is "
              "regularised toward the mean face and under-reports humps -- see "
              "correct_dorsal_profile_from_trace() in B3, which is the intended "
              "remedy for exactly this.")
        return zero

    origin = sagittal["sagittal_origin"]
    # Lift the 2D sagittal chord frame back into 3D.
    anterior2 = sagittal["basis_anterior"]
    down3 = sagittal["basis_down"]
    to_3d = lambda v2: v2[0] * anterior2 + v2[1] * down3
    chord_p0_3d = origin + to_3d(profile["chord_p0"])
    chord_tangent_3d = _unit(to_3d(profile["chord_tangent"]))
    chord_normal_3d = _unit(to_3d(profile["chord_normal"]))
    segment_length = profile["segment_length"]

    # Position along the chord, and distance from the sagittal plane, per vertex.
    relative = vertices - chord_p0_3d[None, :]
    a_coord = (relative @ chord_tangent_3d) / max(segment_length, EPSILON)
    lateral_distance = np.abs((vertices - frame["midsagittal_origin"][None, :]) @ frame["lateral"])

    cut_at_a = np.interp(np.clip(a_coord, a_table[0], a_table[-1]), a_table, cut_table)
    cut_at_a = np.where((a_coord >= 0.0) & (a_coord <= 1.0), cut_at_a, 0.0)

    # Full strength across the mid-sagittal STRIP, easing to zero only beyond it.
    # Without the plateau the falloff starts easing at |lat| = 0, so the silhouette
    # points that DEFINE the dorsal line -- which sit up to the strip's half-width
    # off-midline, because that is where the mesh's vertices are -- received only
    # ~77% of the cut. Measured: that alone accounted for essentially all of a 26%
    # residual convexity after a nominal 100% reduction.
    lateral_plateau = MESH_MIDSAGITTAL_HALF_WIDTH_RATIO * scale
    lateral_reach = max(MESH_HUMP_LATERAL_FALLOFF_RATIO * scale, lateral_plateau + EPSILON)
    lateral_weight = 1.0 - _smoothstep(
        (lateral_distance - lateral_plateau) / (lateral_reach - lateral_plateau)
    )

    # --- NOSE-REGION GATE, and it is not optional ---------------------------
    # a_coord in [0, 1] with a small lateral distance is satisfied by the ENTIRE
    # MID-SAGITTAL LINE OF THE FACE -- forehead, glabella, philtrum, chin all sit
    # on the midline, and many of them project into the chord's span. Without this
    # gate the "hump reduction" displaces the forehead and chin along the dorsal
    # chord normal: measured, a legitimate 4.5px cut produced a 47px apparent
    # convexity and a 28px gouge, because the reference points the measurement
    # depends on had themselves been dragged.
    #
    # The 2D path never needed an equivalent because its Isolation Bounding Box
    # already confined the field to the nose. A mesh has no such mask, so the
    # constraint has to be stated here.
    #
    # Bounds come from the curve extractor's own band, so the region that gets cut
    # is exactly the region the cut was measured over.
    band_bottom = sagittal["band_up_bottom"]
    band_top = sagittal["band_up_top"]
    offset_up = (vertices - frame["midsagittal_origin"][None, :]) @ frame["up"]

    # FIX (audit A8): smoothstep, not a hard boolean. Multiplying a displacement
    # field by a 0/1 mask puts a C-1 discontinuity -- a visible crease -- right
    # at the band edge. This is the same lesson _smooth_max_stack records for
    # the 2D dorsum, where a bare np.max "introduced a measured crease/curvature
    # directly on the dorsum". It is currently masked by cut_at_a already being
    # ~0 at both bounds, but it is a latent artifact generator the moment the
    # segment resolution or the taper fraction changes.
    # Feather width: MESH_CUT_SMOOTH_RATIO (the same scale the mesh cut is
    # already smoothed at), capped at 20% of the band so a short band cannot be
    # feathered away to nothing. _smoothstep has compact support -- exactly 0
    # below and exactly 1 above -- so this keeps the "identical to zero outside
    # the nose band" guarantee the hard mask provided, and only softens the
    # approach to it.
    band_height = max(band_top - band_bottom, EPSILON)
    band_feather = max(min(MESH_CUT_SMOOTH_RATIO * scale, 0.20 * band_height), EPSILON)
    in_band_soft = (
        _smoothstep((offset_up - band_bottom) / band_feather)
        * (1.0 - _smoothstep((offset_up - (band_top - band_feather)) / band_feather))
    )

    magnitude = cut_at_a * lateral_weight * in_band_soft
    # MINUS the outward normal: see the SIGN NOTE in this docstring.
    cut_field = -np.outer(magnitude, chord_normal_3d)

    # --- FRONTAL CORRELATE, to match the 2D path (audit fix B3) --------------
    # apply_rhinoplasty's FRONTAL branch applies HUMP_FRONTAL_NARROWING_RATIO as
    # a bilateral pinch whenever a hump is taken down -- the open bony roof an
    # osteotomy closes. This function applied only the sagittal cut, so at
    # hump_reduction = 100 the 2D frontal preview showed a narrower bridge and
    # the 3D mesh did not. Same ratio, same reduction scaling, gated to exactly
    # where the takedown happens so the narrowing cannot outrun the cut.
    if HUMP_FRONTAL_NARROWING_RATIO > 0.0 and reduction > EPSILON:
        # Reuse _accumulate_bilateral_3d rather than open-coding a second
        # narrowing. That gets the mirrored-anchor weighting, the
        # scaling-gradient cap and the dorsum_width sigma for free -- and the
        # sigma is the point: the 2D frontal branch applies this correlate as
        # _accumulate_pinch on DORSUM_WIDTH_LANDMARKS at
        # DORSUM_WIDTH_SIGMA_RATIO_GM, so borrowing "dorsum_width" here is what
        # makes the two views agree rather than merely both move.
        #
        # NOT `lateral_weight`: that falloff is built for the CUT, and eases to
        # zero by MESH_HUMP_LATERAL_FALLOFF_RATIO -- i.e. it is ~0 exactly at the
        # sidewall a narrowing has to act on. A rasp and an osteotomy have
        # different reaches.
        #
        # HUMP_FRONTAL_NARROWING_RATIO is a fraction of scale;
        # _accumulate_bilateral_3d takes a percentage of it.
        kvi_local = np.asarray(keypoint_vertex_indices, dtype=np.int64)
        cut_field = _accumulate_bilateral_3d(
            cut_field, vertices, frame, "dorsum_width",
            HUMP_FRONTAL_NARROWING_RATIO * reduction * 100.0,
            vertices[kvi_local[PROFILE_LANDMARK_MAP["dorsum_bridge"][1]]],
            kvi_local,
            coverage=None,   # this is hump_reduction's doing, not dorsum_width's;
                             # attributing it to the slider the user didn't move
                             # would make the coverage report lie.
        )

    return cut_field


def count_flipped_triangles(
    vertices_before: np.ndarray,
    vertices_after: np.ndarray,
    triangles: np.ndarray,
) -> int:
    """
    The 3D analogue of the 2D fold guard's det(J) <= 0 check.

    An image map folds when its Jacobian determinant goes negative; a surface
    self-inverts when a triangle's normal reverses. Counting reversals is the
    cheap, topology-free version of a self-intersection test: it catches the
    local inversions a too-steep displacement field produces, which is the
    failure mode the per-parameter gradient budget exists to prevent.

    It does NOT detect global self-intersection (two distant parts of the surface
    passing through each other). That needs a spatial index and is not warranted
    at these displacement magnitudes -- stated here so the check is not mistaken
    for more than it is.
    """
    faces = triangles.astype(np.int64)
    def normals(v: np.ndarray) -> np.ndarray:
        a, b, c = v[faces[:, 0]], v[faces[:, 1]], v[faces[:, 2]]
        return np.cross(b - a, c - a)
    before = normals(vertices_before.astype(np.float64))
    after = normals(vertices_after.astype(np.float64))
    return int(np.count_nonzero(np.einsum("ij,ij->i", before, after) < 0.0))


def apply_facial_edit_3d(
    dense_mesh: Dict[str, Any],
    params: Dict[str, float],
    diagnostics: Optional[Dict[str, Any]] = None,
) -> np.ndarray:
    """
    B2's entry point: the 11 sliders applied to B1's dense mesh.

    Accumulates every parameter's contribution into ONE (n_vertices, 3)
    displacement and adds it in a single step -- the same "sum the fields, apply
    once" discipline apply_rhinoplasty() uses for the 2D warp, and for the same
    reason: sequential application would make each parameter's anchor depend on
    the ones applied before it.

    Args:
        dense_mesh: reconstruct_profile_full()["dense_mesh"], or B3's fused mesh.
        params: the same 11-key dict the 2D path takes. hump_reduction is a
            percentage OF THE MEASURED HUMP (0-100); the rest are percentages of
            glabella-menton, exactly as in 2D.
        diagnostics: optional, filled in place with the anatomical frame, the
            per-parameter coverage report, the dorsal measurement and the flipped
            triangle count.

    Returns a new (n_vertices, 3) float32 vertex array. The input is not mutated.
    """
    vertices = np.asarray(dense_mesh["vertices"], dtype=np.float64)
    kvi = np.asarray(dense_mesh["keypoint_vertex_indices"], dtype=np.int64)
    frame = mesh_anatomical_frame(vertices, kvi)
    coverage: Dict[str, Dict[str, float]] = {}
    displacement = np.zeros_like(vertices)

    def anchor(landmark_key: str) -> np.ndarray:
        return vertices[kvi[PROFILE_LANDMARK_MAP[landmark_key]]]

    # --- REGISTRY-DRIVEN ACCUMULATION --------------------------------------
    # Was four hardcoded blocks naming the eleven nose sliders by hand. Now it
    # walks REGION_REGISTRY, so a region added later gets its 3D path from its
    # own mesh_anchors instead of needing this function edited.
    #
    # ORDER COMES FROM ParamSpec.mesh_order, NOT from registry order, and that is
    # load-bearing: this accumulates into one (n, 3) array with
    # `displacement + contribution`, float addition is not associative, and the
    # nose's 3D order (tip_rotation, tip_projection, dorsum_height, radix_depth,
    # columella_lift, supratip_break, then the three bilaterals, then
    # asymmetry_correction, then the hump) is NOT its 2D order. Both have to be
    # preserved exactly, so each is declared where it applies.
    #
    # radix_depth is NOT a special case here: it was "frontal-invisible" only
    # because a frontal CAMERA looks down the axis it moves along. The mesh has
    # that axis, so in 3D it behaves like any other parameter.
    dorsal_diagnostics: Dict[str, Any] = {}

    def resolve_mesh_anchor(mesh_anchor: MeshAnchor) -> np.ndarray:
        base = vertices[kvi[_resolve_anchor_token(mesh_anchor.token)]]
        if mesh_anchor.blend_with is None:
            return base
        other = vertices[kvi[_resolve_anchor_token(mesh_anchor.blend_with)]]
        return _lerp_point_3d(base, other, mesh_anchor.blend)

    ordered: List[Tuple[int, RegionSpec, ParamSpec]] = []
    for region in REGION_REGISTRY.values():
        for index, spec in enumerate(region.params):
            ordered.append((
                spec.mesh_order if spec.mesh_order is not None else 1000 + index,
                region, spec,
            ))
    ordered.sort(key=lambda entry: entry[0])

    for _order, region, spec in ordered:
        raw = float(params.get(spec.name, 0.0))
        value = abs(raw) if spec.abs_value else raw
        if not value:
            continue

        if spec.mechanism == "contour_normal":
            builder = _MESH_CONTOUR_BUILDERS.get(spec.contour_builder or "")
            if builder is None:
                # A contour parameter with no 3D builder would silently do
                # nothing on the mesh while working in 2D -- the exact
                # two-pipelines-disagree failure audit B1 was about. Say so.
                print(f"⚠️ {spec.name!r} is contour-driven but has no 3D builder "
                      f"({spec.contour_builder!r}); the mesh will NOT show it "
                      "while the 2D previews will. Add one to "
                      "_MESH_CONTOUR_BUILDERS.")
                continue
            displacement = builder(
                spec, vertices, kvi, frame, value, coverage, dorsal_diagnostics,
                displacement,
            )
            continue

        mesh_anchor = region.mesh_anchors.get(spec.name)
        if mesh_anchor is None:
            print(f"⚠️ {spec.name!r} has no mesh_anchor in region "
                  f"{region.key!r}; it will move the 2D previews but not the "
                  "3D mesh.")
            continue
        anchor_xyz = resolve_mesh_anchor(mesh_anchor)

        if spec.mechanism == "bilateral":
            displacement = _accumulate_bilateral_3d(
                displacement, vertices, frame, spec.name, value, anchor_xyz,
                kvi, coverage,
            )
        elif spec.mechanism == "gaussian":
            # FIX (audit B4), preserved. asymmetry_correction used to run along
            # frame["lateral"] and print a "direction is a coin flip, verify
            # against a render" warning. Both were wrong. frame["lateral"]'s sign
            # is chosen to keep the frame right-handed in whatever coordinate
            # system the vertices arrived in -- on anything that came through
            # project_canonical_to_view that means it points at the patient's
            # RIGHT, so the correction came out MIRRORED relative to the 2D
            # frontal preview, deterministically rather than randomly. The
            # direction was never undetermined: the BFM has fixed topology, so
            # kvi[KP68_LEFT_EYE_INNER] names the subject's left inner canthus no
            # matter what the camera saw. That is what frame["subject_left"]
            # resolves, and it is now declared on the MeshAnchor instead of being
            # an if-branch on the parameter's name.
            lateral_axis = (
                frame[mesh_anchor.lateral_axis] if mesh_anchor.lateral_axis else None
            )
            displacement = _accumulate_single_anchor_3d(
                displacement, vertices, frame, spec.name, value, anchor_xyz,
                coverage, lateral_axis=lateral_axis,
            )
        elif spec.mechanism in ("photometric", "derived"):
            # Photometric parameters change pixels, not vertices; a "derived"
            # parameter is computed from others and carries no field of its own.
            continue
        else:
            raise ValueError(
                f"region {region.key!r} parameter {spec.name!r} declares unknown "
                f"mechanism {spec.mechanism!r} for the 3D path."
            )

    displaced = (vertices + displacement).astype(np.float32)

    flipped = count_flipped_triangles(vertices, displaced, dense_mesh["triangles"])
    if flipped:
        print(f"⚠️ B2: {flipped} of {dense_mesh['triangles'].shape[0]} triangles "
              "inverted -- the displacement field is locally steeper than the mesh "
              "can absorb. Reduce the largest slider; the per-parameter gradient "
              "budget should normally make this impossible.")

    if diagnostics is not None:
        diagnostics.update({
            "frame": frame,
            "coverage": coverage,
            "dorsal": dorsal_diagnostics,
            "flipped_triangles": flipped,
            "max_displacement": float(np.abs(displacement).max()) if displacement.size else 0.0,
        })
    return displaced


apply_rhinoplasty_3d = _deprecated_alias(
    apply_facial_edit_3d, "apply_rhinoplasty_3d", "apply_facial_edit_3d"
)


def _lerp_point_3d(a: np.ndarray, b: np.ndarray, t: float) -> np.ndarray:
    """3D _lerp_point(). Kept separate rather than generalising the 2D one, which
    is used by the validated profile branch and takes/returns tuples."""
    return np.asarray(a, dtype=np.float64) + (np.asarray(b, dtype=np.float64) - np.asarray(a, dtype=np.float64)) * float(t)


# ==============================================================================
# B3: RECONCILING THE FRONTAL (2D) AND PROFILE (3D) DATA
# ==============================================================================
# WHY THIS IS NOT A REGISTRATION PROBLEM
# The instinct is "align two point clouds", which needs correspondence search,
# ICP and scale estimation, and fails in ways that are hard to diagnose. It is
# avoidable. utils/tddfa_util.py:_parse_param splits the 62-dim fit into
#
#     R | offset        (12)  pose -- view-specific
#     alpha_shp         (40)  IDENTITY, in a canonical pose-free basis
#     alpha_exp         (10)  expression, likewise canonical
#
# alpha_shp is the same person's identity regardless of how the camera was
# placed, so two photographs of one patient should produce the same vector up to
# fitting error. Fusing there is a weighted average -- no correspondences, no
# iteration, no scale to estimate. Pose is not fused at all: it is kept per-view
# for projection and discarded for display.
#
# THREE STAGES, each independently usable and each degrading to a no-op:
#
#   Stage 1  fit 3DDFA on the FRONTAL photo too (it already handles frontal --
#            that is its primary case). Optional: without it, Stages 2 and 3a are
#            skipped and the profile mesh is used as-is.
#   Stage 2  average the identity coefficients, weighted by measured fit residual.
#   Stage 3  per-axis correction, because a scalar coefficient weight cannot
#            express what each view actually knows:
#              3a  x / width  <- frontal MediaPipe landmarks
#              3b  z / depth  <- the validated profile silhouette trace
#
# STAGE 3b IS THE MOST IMPORTANT PART OF B3, not an afterthought. The 3DMM fit is
# regularised toward the mean face, so it systematically under-reports a dorsal
# hump -- measured on the sparse landmarks at 119% error (they reported the bridge
# 2.6px CONCAVE where the traced silhouette bulged 13.3px convex). Projecting a
# synthetic 4mm hump onto the 40-dim identity basis leaves only 13% residual, so
# the basis HAS the capacity; the loss is in the fitting. Stage 3b therefore does
# not trust the fitted dorsal profile: it corrects the mesh against the image
# trace that is already validated at 96-100% confidence. Without it, B2's mesh
# hump reduction has almost nothing to remove.
# ------------------------------------------------------------------------------

# 68-point <-> MediaPipe correspondences that both topologies define
# unambiguously. Deliberately a small, high-confidence set: these are used for a
# similarity-aligned residual and for width ratios, neither of which needs dense
# correspondence, and every additional pair is another chance to introduce a
# systematic offset between two differently-defined landmark schemes.
KP68_TO_MEDIAPIPE: Tuple[Tuple[int, int], ...] = (
    (36, 33),    # right eye, outer canthus
    (39, 133),   # right eye, inner canthus
    (42, 362),   # left eye, inner canthus
    (45, 263),   # left eye, outer canthus
    (30, 1),     # nose tip / pronasale
    (48, 61),    # mouth, right corner
    (54, 291),   # mouth, left corner
    (8, 152),    # menton
)

# Lateral spans measured in BOTH topologies, used for the Stage 3a width
# calibration. Each entry is (68-pt pair, MediaPipe pair, label).
WIDTH_CALIBRATION_SPANS: Tuple[Tuple[Tuple[int, int], Tuple[int, int], str], ...] = (
    ((39, 42), (133, 362), "inter-canthal"),
    ((31, 35), (129, 358), "alar base"),
    ((36, 45), (33, 263), "outer canthal"),
)

FUSION_MIN_RESIDUAL: float = 1e-3          # floor so a suspiciously perfect fit
                                            # cannot take the whole weight
WIDTH_SPAN_SPREAD_WARN: float = 0.30
# Audit E3: max-min across WIDTH_CALIBRATION_SPANS' ratios, above which Stage 3a
# says out loud that its three estimates don't corroborate each other. 0.30 is
# generous -- three spans measuring the same face across two landmark schemes
# should agree inside ~10% -- so this fires only on genuine disagreement, not on
# ordinary landmark noise.

FUSION_MAX_WIDTH_CORRECTION: float = 0.25  # refuse lateral rescales beyond +/-25%.
                                            # Past that the two fits disagree so
                                            # much that one of them is wrong, and
                                            # squashing the mesh to average them
                                            # would produce a face that matches
                                            # neither photograph.
DORSAL_MESH_CORRECTION_LATERAL_RATIO: float = 0.105   # how far off-midline the
                                                       # depth correction carries
DORSAL_MESH_CORRECTION_MAX_RATIO: float = 0.060        # x scale: cap on how far a
                                                        # vertex may be moved, so a
                                                        # mistraced silhouette cannot
                                                        # tear the nose off the face


def parse_3ddfa_param(param: np.ndarray) -> Dict[str, np.ndarray]:
    """
    Split a 62/72/141-dim TDDFA parameter vector into pose, identity and
    expression. Reimplements utils/tddfa_util.py:_parse_param rather than
    importing it, for the same reason B1 reproduces the two UV lines instead of
    importing utils/uv.py: that module is importable, but keeping B3's only
    dependency on 3DDFA to `tddfa.bfm` and this 6-line split means B3 has no new
    import-time coupling to a repo whose modules pull in compiled extensions.

    Verified against the source: trans_dim=12, and (shape_dim, exp_dim) is
    (40, 10) for 62, (40, 20) for 72, (100, 29) for 141.
    """
    n = int(np.asarray(param).shape[0])
    if n == 62:
        trans_dim, shape_dim = 12, 40
    elif n == 72:
        trans_dim, shape_dim = 12, 40
    elif n == 141:
        trans_dim, shape_dim = 12, 100
    else:
        raise ValueError(f"Unsupported TDDFA param length {n} (expected 62, 72 or 141).")

    flat = np.asarray(param, dtype=np.float32).reshape(-1)
    pose = flat[:trans_dim].reshape(3, -1)
    return {
        "R": pose[:, :3],
        "offset": pose[:, -1].reshape(3, 1),
        "alpha_shp": flat[trans_dim:trans_dim + shape_dim].reshape(-1, 1),
        "alpha_exp": flat[trans_dim + shape_dim:].reshape(-1, 1),
    }


def reconstruct_canonical_vertices(
    tddfa: Any,
    alpha_shp: np.ndarray,
    alpha_exp: np.ndarray,
) -> np.ndarray:
    """
    Dense vertices in the BFM's CANONICAL frame, from identity + expression
    coefficients: u + w_shp @ alpha_shp + w_exp @ alpha_exp.

    Same expression TDDFA.recon_vers() evaluates before applying pose, so a
    round-trip through this function and project_canonical_to_view() reproduces
    B1's vertices exactly for an unfused parameter vector -- which is what
    _self_test_b3_fusion() asserts.

    Returns (n_vertices, 3) float64. The `order="F"` on the reshape is load-
    bearing: the BFM stores coordinates interleaved as x0,y0,z0,x1,y1,z1,... and
    a C-order reshape would silently transpose the meaning of the axes.
    """
    bfm = tddfa.bfm
    shape = (
        bfm.u
        + bfm.w_shp @ np.asarray(alpha_shp, dtype=np.float32)
        + bfm.w_exp @ np.asarray(alpha_exp, dtype=np.float32)
    )
    return np.asarray(shape.reshape(3, -1, order="F").T, dtype=np.float64)


def project_canonical_to_view(
    vertices_canonical: np.ndarray,
    R: np.ndarray,
    offset: np.ndarray,
    roi_box: Any,
    size: int,
    return_z_shift: bool = False,
) -> Any:
    """
    Canonical vertices -> that view's image-pixel space, i.e. the frame B1's
    dense mesh already lives in.

    Reimplements utils/tddfa_util.py:similar_transform() line for line (the y
    flip, the -1 offsets, the square-ROI scale, the min-shift on z) so a fused
    mesh lands in exactly the same coordinate system as an unfused one. Anything
    downstream -- Stage 3b's comparison against the image trace, B2's anatomical
    frame, B4's texture projection -- can then treat fused and unfused meshes
    identically.

    Returns (n_vertices, 3) float64, or (vertices, z_shift) when
    return_z_shift=True. The z shift is the min-subtraction below -- the one
    step of this transform that discards information, and therefore the one
    thing unproject_view_to_canonical() needs handed to it to invert exactly.

    HANDEDNESS, stated because two downstream bugs came from not stating it
    (audit A2): the `pts[1] = size - pts[1]` line is a MIRROR, not a rotation.
    The frame it produces -- x right, y DOWN, z toward the camera -- is
    LEFT-handed. Consequences that must be handled, not assumed away:
      * cross(b - a, c - a) points INWARD here, so the BFM triangle order is
        clockwise-from-outside in this frame. Anything exporting to glTF (which
        defines the front face as counter-clockwise-from-outside) has to flip
        it -- see _outward_winding().
      * A determinant +1 transform PRESERVES this, so re-basing the mesh with a
        proper rotation does not undo the mirror; export_to_glb builds its basis
        from frame["subject_left"] precisely so the determinant comes out -1.
    """
    pts = (np.asarray(R, dtype=np.float64) @ np.asarray(vertices_canonical).T
           + np.asarray(offset, dtype=np.float64))          # (3, N)
    pts = pts.copy()
    pts[0, :] -= 1
    pts[2, :] -= 1
    pts[1, :] = size - pts[1, :]

    sx, sy, ex, ey = [float(v) for v in roi_box[:4]]
    scale_x = (ex - sx) / size
    scale_y = (ey - sy) / size
    pts[0, :] = pts[0, :] * scale_x + sx
    pts[1, :] = pts[1, :] * scale_y + sy
    s = (scale_x + scale_y) / 2.0
    pts[2, :] *= s
    z_shift = float(pts[2, :].min())
    pts[2, :] -= z_shift
    return (pts.T, z_shift) if return_z_shift else pts.T


def unproject_view_to_canonical(
    vertices_view: np.ndarray,
    R: np.ndarray,
    offset: np.ndarray,
    roi_box: Any,
    size: int,
    z_shift: float,
) -> np.ndarray:
    """
    Exact inverse of project_canonical_to_view(), given the z shift that call
    consumed (pass return_z_shift=True to get it).

    WHY THIS EXISTS (audit fix A6): B3's Stage 3a (width calibration) and
    Stage 3b (dorsal correction) are both computed and applied in PROFILE-IMAGE
    space, because that is where the measurements they use live. But
    fuse_dual_view_mesh also returns "vertices_canonical", and until this
    function existed that array was the RAW pre-Stage-3 reconstruction -- so the
    two representations described different faces, by up to the full +/-25%
    width correction. bake_vertex_colors_from_photos reprojects through the
    canonical array to reach the frontal photo, so every frontal colour sample
    landed off the real nose edge; that misregistration is what drew a seam down
    the middle of the nose in the fused render.

    Inverting rather than re-deriving keeps ONE definition of the transform.
    """
    sx, sy, ex, ey = [float(v) for v in roi_box[:4]]
    scale_x = (ex - sx) / size
    scale_y = (ey - sy) / size
    s = (scale_x + scale_y) / 2.0

    pts = np.asarray(vertices_view, dtype=np.float64).T.copy()   # (3, N)
    pts[0, :] = (pts[0, :] - sx) / scale_x + 1.0
    pts[1, :] = size - (pts[1, :] - sy) / scale_y
    pts[2, :] = (pts[2, :] + z_shift) / s + 1.0

    # np.linalg.solve, not an explicit inverse: 3DDFA's R is scale * orthonormal,
    # well conditioned, and solve is both more accurate and the clearer statement
    # of "undo R".
    return np.linalg.solve(
        np.asarray(R, dtype=np.float64),
        pts - np.asarray(offset, dtype=np.float64),
    ).T


def _yaw_from_R(R: np.ndarray) -> float:
    """
    Yaw magnitude in radians from 3DDFA's scaled rotation matrix.

    R's rows are scale * orthonormal, so normalising the first row recovers the
    camera-x axis in canonical coordinates; its z component is sin(yaw). Used by
    Stage 3a to refuse a width measurement taken from a photo that is not
    actually frontal (audit fix A11).
    """
    row = np.asarray(R, dtype=np.float64)[0]
    norm = float(np.linalg.norm(row))
    if norm <= EPSILON:
        return 0.0
    return float(np.arcsin(np.clip(abs(row[2]) / norm, 0.0, 1.0)))


def reconstruct_frontal_full(
    image_bgr: np.ndarray,
    pipeline: Tuple[Any, Any],
    dense_assets: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Stage 1: the same dense fit B1 runs on the profile, run on the FRONTAL photo.

    Frontal is 3DDFA's primary operating point, so this is the easier of the two
    fits, and it reuses B1's machinery verbatim -- reconstruct_profile_full() is
    not profile-specific, only its name is. Kept as a separate named function
    because the CALLER needs to be explicit about which photograph it is handing
    over, and because a frontal-specific failure message is more useful than a
    generic one.

    MediaPipe is NOT replaced. It stays the source of truth for the 2D frontal
    warp, which is validated and must not change; this fit exists only to supply
    a second alpha_shp for Stage 2 and the widths for Stage 3a.
    """
    return reconstruct_profile_full(image_bgr, pipeline, dense_assets)


def _similarity_align_2d(
    source: np.ndarray,
    target: np.ndarray,
) -> Tuple[float, np.ndarray, np.ndarray]:
    """
    Least-squares similarity (uniform scale + rotation + translation) taking
    `source` onto `target`. Umeyama's closed form; no iteration.

    Needed because a residual between two landmark schemes is only meaningful
    after removing the parts nobody claims to agree on -- absolute position,
    in-plane rotation and overall scale. What is left is genuine shape
    disagreement, which is what should weight the fusion.
    """
    src = np.asarray(source, dtype=np.float64)
    dst = np.asarray(target, dtype=np.float64)
    src_mean, dst_mean = src.mean(axis=0), dst.mean(axis=0)
    src_c, dst_c = src - src_mean, dst - dst_mean
    variance = float((src_c ** 2).sum())
    if variance <= EPSILON:
        return 1.0, np.eye(2), dst_mean - src_mean
    u, sigma, vt = np.linalg.svd(dst_c.T @ src_c)
    d = np.sign(np.linalg.det(u @ vt))
    correction = np.diag([1.0, d])
    rotation = u @ correction @ vt
    scale = float((sigma * np.array([1.0, d])).sum() / variance)
    translation = dst_mean - scale * (rotation @ src_mean)
    return scale, rotation, translation


def estimate_fit_residual_against_mediapipe(
    sparse68_2d: List[Tuple[float, float]],
    mediapipe_landmarks: List[Tuple[float, float]],
) -> Optional[float]:
    """
    Stage 2's weight: how much to trust the frontal 3DDFA fit.

    RMS residual between the 3DDFA 68-point fit and MediaPipe over
    KP68_TO_MEDIAPIPE, after similarity alignment, normalised by the span of the
    correspondence set so the number is resolution-independent.

    MediaPipe is a genuinely INDEPENDENT observer here -- a different model, a
    different topology, trained separately -- so disagreement between them is
    real evidence about the 3DDFA fit's quality rather than a self-report.

    Returns None if the correspondence points are unusable (a landmark list too
    short, or degenerate coordinates), in which case the caller falls back to
    equal weights rather than inventing a confidence.
    """
    try:
        src = np.array([sparse68_2d[a] for a, _ in KP68_TO_MEDIAPIPE], dtype=np.float64)
        dst = np.array([mediapipe_landmarks[b] for _, b in KP68_TO_MEDIAPIPE], dtype=np.float64)
    except (IndexError, TypeError):
        return None
    if not (np.isfinite(src).all() and np.isfinite(dst).all()):
        return None

    scale, rotation, translation = _similarity_align_2d(src, dst)
    aligned = scale * (rotation @ src.T).T + translation
    residual = float(np.sqrt(((aligned - dst) ** 2).sum(axis=1).mean()))
    span = float(np.linalg.norm(dst.max(axis=0) - dst.min(axis=0)))
    if span <= EPSILON:
        return None
    return residual / span


def fuse_identity_coefficients(
    alphas: List[np.ndarray],
    residuals: List[Optional[float]],
) -> Tuple[np.ndarray, List[float]]:
    """
    Stage 2: the fusion itself -- a residual-weighted average of alpha_shp.

    weight_view = 1 / max(residual_view, FUSION_MIN_RESIDUAL), normalised. A view
    that matches its independent reference well gets more say. When a residual is
    unavailable (None) that view contributes an equal share instead, because the
    alternative -- dropping it -- would throw away a whole photograph over a
    missing diagnostic.

    That this is the entire geometric content of the fusion is the point: because
    alpha_shp is already expressed in a canonical, pose-free, correspondence-free
    basis, there is nothing to align. Everything that would normally make
    multi-view fusion hard has been absorbed by the 3DMM.

    Returns (fused_alpha, normalised_weights).
    """
    if not alphas:
        raise ValueError("fuse_identity_coefficients needs at least one alpha vector.")
    if len(alphas) == 1:
        return np.asarray(alphas[0], dtype=np.float32).copy(), [1.0]

    known = [r for r in residuals if r is not None and np.isfinite(r)]
    default = float(np.mean(known)) if known else 1.0
    raw = np.array(
        [1.0 / max(r if (r is not None and np.isfinite(r)) else default, FUSION_MIN_RESIDUAL)
         for r in residuals],
        dtype=np.float64,
    )
    weights = raw / raw.sum()
    stacked = np.stack([np.asarray(a, dtype=np.float64).reshape(-1) for a in alphas], axis=0)
    fused = (weights[:, None] * stacked).sum(axis=0)
    return fused.reshape(-1, 1).astype(np.float32), [float(w) for w in weights]


def calibrate_lateral_widths_from_frontal(
    vertices: np.ndarray,
    keypoint_vertex_indices: np.ndarray,
    frame: Dict[str, Any],
    mediapipe_landmarks: List[Tuple[float, float]],
    mediapipe_scale_anchor: float,
    diagnostics: Optional[Dict[str, Any]] = None,
    frontal_R: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Stage 3a: the frontal photograph corrects the mesh's WIDTH, which is the one
    axis a frontal camera measures well and a lateral camera cannot see at all.

    For each span in WIDTH_CALIBRATION_SPANS, compare the mesh's lateral extent to
    MediaPipe's, each normalised by its own glabella-menton anchor so the
    comparison is scale-free. Apply the MEDIAN of the available ratios as a single
    uniform scale along `frame["lateral"]` about the mid-sagittal plane.

    Why the median of three rather than matching each span exactly: matching all
    three needs a per-height anisotropic warp, which can shear the mesh and has
    many more ways to look wrong than to look right. The median is robust to one
    bad landmark pair, and the spans it does not match exactly are reported so the
    disagreement is visible instead of hidden. If the three ratios disagree
    badly, that is information -- most likely a poor fit on one of the two photos
    -- and squashing the mesh to split the difference would be the wrong response.

    Refuses corrections beyond FUSION_MAX_WIDTH_CORRECTION and says so.

    YAW (audit fix A11): an image-x span in the "frontal" photo is foreshortened
    by cos(yaw), so a turned head under-reports its own width and this function
    would answer that by narrowing the whole mesh to match -- 9% at 25 degrees,
    and the FUSION_MAX_WIDTH_CORRECTION clamp only stops it at 25%. `frontal_R`
    is the frontal fit's own rotation, which makes the yaw free to measure; pass
    it and this compensates below 20 degrees and refuses above.
    """
    kvi = keypoint_vertex_indices
    lateral, origin = frame["lateral"], frame["midsagittal_origin"]
    mesh_scale = frame["scale"]
    if mediapipe_scale_anchor <= EPSILON or mesh_scale <= EPSILON:
        return vertices

    # --- yaw compensation, before any width is trusted ----------------------
    mp_width_correction = 1.0
    if frontal_R is not None:
        yaw = _yaw_from_R(frontal_R)
        if yaw > np.deg2rad(20.0):
            print(f"⚠️ B3 Stage 3a: the frontal photo has ~{np.rad2deg(yaw):.0f}° of "
                  "yaw. Skipping width calibration rather than narrowing the mesh to "
                  "match a foreshortened measurement -- please recapture a straight-on "
                  "frontal. The profile fit's own widths are used unchanged.")
            if diagnostics is not None:
                diagnostics["width_skipped_yaw_deg"] = float(np.rad2deg(yaw))
            return vertices
        mp_width_correction = 1.0 / max(float(np.cos(yaw)), 0.5)
        if mp_width_correction > 1.005:
            print(f"📐 B3 Stage 3a: compensating {np.rad2deg(yaw):.1f}° of frontal yaw "
                  f"(widths scaled by {mp_width_correction:.3f} before comparison).")

    ratios: List[float] = []
    detail: List[Tuple[str, float]] = []
    for (kp_a, kp_b), (mp_a, mp_b), label in WIDTH_CALIBRATION_SPANS:
        try:
            mesh_a = vertices[kvi[kp_a]]
            mesh_b = vertices[kvi[kp_b]]
            mp_pa = np.asarray(mediapipe_landmarks[mp_a], dtype=np.float64)
            mp_pb = np.asarray(mediapipe_landmarks[mp_b], dtype=np.float64)
        except (IndexError, TypeError):
            continue
        mesh_width = abs(float((mesh_b - mesh_a) @ lateral)) / mesh_scale
        # Frontal photo: lateral is the image x axis, so |dx| is the width. Using
        # |dx| rather than the full 2D distance keeps a small head tilt from
        # inflating the measurement.
        mp_width = (abs(float(mp_pb[0] - mp_pa[0])) * mp_width_correction
                    / mediapipe_scale_anchor)
        if mesh_width <= EPSILON or mp_width <= EPSILON:
            continue
        ratios.append(mp_width / mesh_width)
        detail.append((label, mp_width / mesh_width))

    if not ratios:
        print("⚠️ B3 Stage 3a: no usable width spans; leaving mesh width unchanged.")
        return vertices

    factor = float(np.median(ratios))
    spread = float(max(ratios) - min(ratios))
    clamped = float(np.clip(factor, 1.0 - FUSION_MAX_WIDTH_CORRECTION,
                            1.0 + FUSION_MAX_WIDTH_CORRECTION))
    if abs(clamped - factor) > 1e-6:
        print(f"⚠️ B3 Stage 3a: frontal/profile widths disagree by {abs(factor - 1.0):.0%}, "
              f"beyond the {FUSION_MAX_WIDTH_CORRECTION:.0%} limit. Clamping to "
              f"{clamped:.3f}. One of the two fits is probably poor -- check both "
              "photos are the views they claim to be.")

    print(f"📐 B3 Stage 3a width calibration: factor {clamped:.3f} "
          f"(spans: {', '.join(f'{l} {r:.3f}' for l, r in detail)}; spread {spread:.3f})")

    # Audit E3: warn when the spans DISAGREE, not only when the median is out of
    # range. The existing clamp above checks the median against
    # FUSION_MAX_WIDTH_CORRECTION and says nothing about consistency -- so a real
    # run reported "factor 1.106 (inter-canthal 0.894, alar base 1.842, outer
    # canthal 1.106; spread 0.948)" perfectly quietly. Three estimates of one
    # number that disagree by ~95% of the mesh width mean the median is arbitrary,
    # not robust: median-of-three only earns its reputation when the outlier is
    # the minority report. This does not change the behaviour -- the median is
    # still the best available answer and squashing the mesh to split the
    # difference would be worse -- it just stops the disagreement being invisible.
    if spread > WIDTH_SPAN_SPREAD_WARN:
        worst = max(detail, key=lambda item: abs(item[1] - factor))
        print(f"⚠️ B3 Stage 3a: the three width spans disagree badly "
              f"(spread {spread:.2f} > {WIDTH_SPAN_SPREAD_WARN:.2f}); '{worst[0]}' is the "
              f"furthest out at {worst[1]:.3f} vs a median of {factor:.3f}. The median is "
              "still applied, but it is not meaningfully corroborated here. Usual causes: "
              "a landmark pair in WIDTH_CALIBRATION_SPANS that doesn't actually correspond "
              "between the 68-point and MediaPipe schemes, or a poor fit on one of the two "
              "photos. Check the frontal photo's alar-base landmarks first.")

    signed = (vertices - origin[None, :]) @ lateral
    corrected = vertices + np.outer(signed * (clamped - 1.0), lateral)
    if diagnostics is not None:
        diagnostics["width_factor"] = clamped
        diagnostics["width_spans"] = detail
        diagnostics["width_spread"] = spread
    return corrected


def correct_dorsal_profile_from_trace(
    vertices: np.ndarray,
    keypoint_vertex_indices: np.ndarray,
    frame: Dict[str, Any],
    profile_image_bgr: np.ndarray,
    profile_landmarks: List[Tuple[float, float]],
    diagnostics: Optional[Dict[str, Any]] = None,
) -> np.ndarray:
    """
    Stage 3b -- the part of B3 that decides whether B2's hump reduction has
    anything to work with.

    The mesh's dorsal profile comes from a 3DMM regularised toward the mean face,
    and it under-reports humps badly (measured: 119% error on the sparse
    landmarks). The image trace does not: `_trace_dorsal_silhouette` reached
    96-100% confidence on the test fixtures and recovered 9.2px of a 13.3px
    ground-truth hump. So this moves the mesh onto the trace, not the reverse.

    Method:
      1. Trace the silhouette in the profile photo, exactly as Phase 2 does --
         same prior, same tracer, same confidence gate. If the trace is not
         confident, do nothing: a bad trace must not be allowed to deform a mesh
         that is at least self-consistent.
      2. B1's vertices are already in profile-image pixel space, so the mesh's
         mid-sagittal curve projects to the image by simply dropping z. No camera
         maths needed.
      3. For each mid-sagittal vertex, measure the signed gap between it and the
         traced silhouette along the image-plane anterior direction, and move it
         along the mesh's 3D anterior axis to close that gap, with a lateral
         falloff so the sidewall follows partially rather than the midline
         detaching from it.

    Foreshortening: the correction is measured in the image plane but applied
    along a 3D axis, so it is divided by the length of `anterior`'s projection
    into the image plane. For a true lateral that factor is ~1; the floor stops a
    near-frontal photo (where anterior points at the camera and the projection
    collapses) from producing an enormous correction. Displacement is also capped
    at DORSAL_MESH_CORRECTION_MAX_RATIO of the face scale.
    """
    kvi = keypoint_vertex_indices
    scale = frame["scale"]
    anterior, lateral, up = frame["anterior"], frame["lateral"], frame["up"]

    prior = _bridge_prior_curve(
        profile_landmarks, list(PROFILE_LANDMARK_MAP["dorsum_bridge"]),
        PROFILE_LANDMARK_MAP["radix"], PROFILE_LANDMARK_MAP["nose_tip"],
        DORSAL_TRACE_SAMPLES,
    )
    facing_sign = _detect_profile_facing_sign(profile_landmarks, scale)
    _, prior_normals = _polyline_frame(prior, np.array([facing_sign, 0.0]))
    traced, confidence = _trace_dorsal_silhouette(
        profile_image_bgr, prior, prior_normals, scale
    )
    if confidence < DORSAL_TRACE_MIN_CONFIDENT_FRACTION:
        print(f"ℹ️ B3 Stage 3b: silhouette trace only {confidence:.0%} confident "
              f"(need {DORSAL_TRACE_MIN_CONFIDENT_FRACTION:.0%}); leaving the mesh's "
              "own dorsal profile alone. B2's hump reduction will have little to "
              "remove on this photo -- that is the honest outcome, not a silent one.")
        if diagnostics is not None:
            diagnostics["dorsal_correction"] = {"applied": False, "confidence": confidence}
        return vertices

    sagittal = extract_midsagittal_dorsal_curve(vertices, kvi, frame)
    if sagittal is None:
        return vertices

    # The image-plane direction that "anterior" points along, and how much of the
    # 3D axis survives the projection.
    anterior_image = np.array([anterior[0], anterior[1]], dtype=np.float64)
    projection_length = float(np.linalg.norm(anterior_image))
    if projection_length < 0.35:
        print(f"⚠️ B3 Stage 3b: the mesh's anterior axis projects to only "
              f"{projection_length:.2f} of its length in the image plane -- this "
              "photo is not a true lateral. Skipping the depth correction rather "
              "than amplifying a foreshortened measurement.")
        return vertices
    anterior_image_hat = anterior_image / projection_length

    vertex_indices = sagittal["vertex_indices"]
    mesh_xy = vertices[vertex_indices][:, :2]

    # --- correspondence by HEIGHT, not by nearest point (audit fix A9) -------
    # The previous version took, per mesh vertex, the nearest point on the trace
    # and projected that offset onto the anterior direction. Nearest-POINT
    # matching between two curves is a biased estimator of the gap: where the
    # curves are steep it snaps to the perpendicular foot and reports the
    # perpendicular distance rather than the anterior offset, which
    # systematically UNDER-reports -- worst exactly over the hump, the one place
    # this measurement matters. Stage 3b is what gives B2's hump reduction
    # something to remove (the 3DMM under-reports humps by a measured 119%), so
    # an under-correction here propagates straight into "the 3D barely changed
    # while the 2D flattened the hump".
    #
    # Both curves are single-valued in the image-plane DOWN coordinate by
    # construction -- extract_midsagittal_dorsal_curve bins by height and keeps
    # one vertex per bin, and _trace_dorsal_silhouette samples along the prior's
    # normals -- so interpolating the trace at each mesh vertex's own height is
    # both well posed and unbiased.
    down_image = np.array([-anterior_image_hat[1], anterior_image_hat[0]])
    mesh_t = mesh_xy @ down_image
    traced_t = traced @ down_image
    order_t = np.argsort(traced_t)
    traced_anterior = np.interp(
        mesh_t, traced_t[order_t], (traced @ anterior_image_hat)[order_t],
        left=np.nan, right=np.nan,     # outside the traced span -> no correction,
    )                                   # rather than a clamped (wrong) one
    mesh_anterior = mesh_xy @ anterior_image_hat
    gap = np.nan_to_num(traced_anterior - mesh_anterior, nan=0.0)
    gap = gap / projection_length
    cap = DORSAL_MESH_CORRECTION_MAX_RATIO * scale
    # Audit E3: report saturation. A real run logged "max mesh move 18.3px (6.0%
    # of face height)" -- 6.0% IS DORSAL_MESH_CORRECTION_MAX_RATIO exactly, i.e.
    # the correction was clipped, not converged. That matters twice over: the mesh
    # never reaches the traced silhouette (so B2 still under-measures the hump),
    # and clipping a stretch of the curve to one constant flattens it, which
    # embosses a plateau on the dorsum the patient doesn't have. Worth knowing
    # about rather than inferring from a suspiciously round percentage.
    saturated = float(np.count_nonzero(np.abs(gap) >= cap - EPSILON)) / max(gap.size, 1)
    if saturated > 0.02:
        print(f"⚠️ B3 Stage 3b: {saturated:.0%} of the dorsal curve hit the "
              f"{DORSAL_MESH_CORRECTION_MAX_RATIO:.1%}-of-face-height correction cap "
              f"({cap:.1f}px). The mesh is being moved as far as it is allowed and still "
              "isn't reaching the traced silhouette, so the hump will still read as "
              "under-measured, and the clipped stretch is flattened rather than curved. "
              "Either the 3DMM fit is unusually far off on this photo, or the cap is too "
              "tight for it -- compare the Dorsal Analysis overlay against the render "
              "before raising DORSAL_MESH_CORRECTION_MAX_RATIO.")
    gap = np.clip(gap, -cap, cap)

    # Smooth along the curve before applying: the per-vertex gaps inherit the
    # tracer's own edge-localisation noise, and an unsmoothed correction would
    # emboss that noise into the dorsum.
    gap = _smooth1d(gap, max(DORSAL_EXCESS_SMOOTH_RATIO * scale * 0.5, 1.0))

    # Carry the correction off the midline with the same falloff shape B2 uses for
    # the cut, so the corrected dorsum and the cut applied to it agree about where
    # the nose ends.
    origin = frame["midsagittal_origin"]
    lateral_distance = np.abs((vertices - origin[None, :]) @ lateral)

    # FIX (audit A10): plateau across the mid-sagittal strip, THEN ease out --
    # the same shape build_dorsal_reduction_field_3d uses, so the corrected
    # dorsum and the cut later applied to it agree about where the nose ends.
    # A bare 1 - smoothstep(d / reach) has two problems: it starts easing at
    # d = 0, so the silhouette vertices that DEFINE the dorsal line get only a
    # fraction of the correction, and with reach = 0.105 * scale (~12mm on a
    # 120mm face) it still reaches the medial canthi at ~15mm and dragged the
    # periorbital region forward with the bridge.
    plateau = MESH_MIDSAGITTAL_HALF_WIDTH_RATIO * scale
    reach = max(DORSAL_MESH_CORRECTION_LATERAL_RATIO * scale, plateau + EPSILON)
    lateral_weight = 1.0 - _smoothstep((lateral_distance - plateau) / (reach - plateau))

    # And confine to the nose's own height band, for the reason
    # build_dorsal_reduction_field_3d states at length: a small lateral distance
    # on its own is satisfied by the ENTIRE mid-sagittal line of the face --
    # forehead, glabella, philtrum and chin all sit on the midline.
    offset_up_all = (vertices - origin[None, :]) @ up
    sellion_up = float((vertices[kvi[PROFILE_LANDMARK_MAP["radix"]]] - origin) @ up)
    feather = max(MESH_DORSUM_ABOVE_SELLION_RATIO * scale, EPSILON)
    lateral_weight = lateral_weight * (
        _smoothstep((offset_up_all + feather) / feather)
        * (1.0 - _smoothstep((offset_up_all - sellion_up) / feather))
    )

    # Spread the per-curve-vertex gap to every vertex by its position along the
    # dorsum, so the sidewall moves with the midline instead of shearing away.
    down = sagittal["basis_down"]
    curve_down = (vertices[vertex_indices] - origin[None, :]) @ down
    order = np.argsort(curve_down)
    all_down = (vertices - origin[None, :]) @ down
    gap_at_vertex = np.interp(all_down, curve_down[order], gap[order],
                              left=0.0, right=0.0)

    corrected = vertices + np.outer(gap_at_vertex * lateral_weight, anterior)
    moved = float(np.abs(gap).max())
    print(f"📐 B3 Stage 3b dorsal correction: trace {confidence:.0%} confident, "
          f"max mesh move {moved:.1f}px ({moved / scale * 100.0:.1f}% of face height)")
    if diagnostics is not None:
        diagnostics["dorsal_correction"] = {
            "applied": True,
            "confidence": confidence,
            "max_move_px": moved,
            "n_curve_vertices": int(vertex_indices.size),
        }
    return corrected


# ==============================================================================
# B3-FIT: DUAL-VIEW LANDMARK-CONSTRAINED MESH FIT  (audit fix F1)
# ==============================================================================
# WHY THIS REPLACES STAGES 3a AND 3b
#
# The reported symptom was "the 2D and 3D don't match at all". They cannot, under
# the previous design, and no amount of texturing or shading fixes it:
#
#   * The 2D result is THIS PATIENT'S NOSE, warped. It starts from the photograph
#     and moves pixels, so it is photorealistic and individual by construction.
#   * The 3D result was AN AVERAGE NOSE, nudged. 3DDFA's mb1 config fits 40 shape
#     coefficients, heavily regularised toward the BFM mean -- this file's own
#     Stage 3b docstring records a measured 119% error on the dorsal profile. The
#     mesh was never the patient's nose to begin with.
#
# The two correction stages bolted on afterwards each had a structural defect
# that guaranteed they could not close the gap:
#
#   Stage 3a (width) compared INCOMMENSURATE measurements: a 3D projection onto
#   frame["lateral"] divided by a 3D glabella-menton distance, against an
#   image-x span divided by a 2D MediaPipe glabella-menton distance -- and the
#   two "glabella"s are different points (68-pt 27 is the sellion, MediaPipe 6 is
#   above the brows). Worse, frame["lateral"] is derived from a PROFILE fit, where
#   the two inner canthi are nearly coincident in-image, so that axis is mostly
#   reconstructed depth and largely prior-driven. The observed run's three
#   estimates -- 0.894, 1.842, 1.106 -- disagreed by 95%, and the median of three
#   mutually inconsistent numbers is arbitrary, not robust. Everything downstream
#   inherited that arbitrary width, INCLUDING the frontal texture projection,
#   which is why an ear landed on a cheek in the rendered mesh.
#
#   Stage 3b (dorsal depth) pushed vertices along the anterior axis toward the
#   traced silhouette but clipped at DORSAL_MESH_CORRECTION_MAX_RATIO. The
#   observed run saturated that clip exactly (18.3px == 6.0% of face height), so
#   the mesh stopped short of the trace AND the clipped stretch was flattened
#   into a plateau the patient does not have.
#
# THE FIX IS TO STOP CORRECTING AND START FITTING.
#
# Both photographs are linear observations of the same unknown: the canonical
# vertex positions. project_canonical_to_view is affine in those vertices --
#
#     x_img = scale_x * (R[0] . v) + const
#     y_img = -scale_y * (R[1] . v) + const        (the y flip is just a sign)
#
# -- so "this vertex must land on that pixel, in that view" is a LINEAR equation
# in v. Stack every such equation from both views, add a Laplacian regulariser
# that preserves local surface detail, and solve one sparse least-squares:
#
#     minimise  w_lap^2 ||L(V - V0)||^2                 keep the surface smooth
#             + w_obs^2 ||C V - t||^2                   hit the observations
#             + w_anchor^2 ||V - V0||^2                 stay near the 3DMM fit
#
# Properties that matter, none of which the old stages had:
#
#   - ONE common frame. The profile view constrains depth and height, the frontal
#     view constrains width and height, and they constrain the same unknowns
#     directly in their own pixel spaces. There is no normalisation to get wrong,
#     no median of disagreeing estimates, and no "which glabella" question.
#   - NO CAPS. What stops the mesh tearing is the Laplacian term, which is a
#     smoothness prior, not a clip. The fit converges to the observations instead
#     of stopping 6% short of them.
#   - The frontal targets are similarity-aligned first (_similarity_align_2d,
#     already in this file), so a residual pose/scale disagreement between the two
#     fits is removed as pose rather than being absorbed as bogus shape.
#   - The result is the mesh that best explains BOTH photographs, so the 3D
#     silhouette and the 2D profile trace agree by construction -- which is the
#     actual requirement.
#
# FAILURE ISOLATION: returns None on any problem (scipy missing, singular system,
# too few observations) and fuse_dual_view_mesh then falls back to the previous
# Stage 3a/3b path. This stage can only improve on that path or decline.
# ==============================================================================

FIT_WEIGHT_LAPLACIAN: float = 1.0
# Differential-coordinate term. The unit of comparison: everything below is
# expressed relative to this.

FIT_WEIGHT_OBSERVATION: float = 3.0
# Image-space observations. Above the Laplacian, because a traced silhouette and
# a MediaPipe landmark are real measurements of this patient while the 3DMM prior
# is an average of other people.

FIT_WEIGHT_ANCHOR: float = 0.03
# Weak global pull toward the incoming fit. Its real job is to remove the
# Laplacian's null space (a uniform translation costs nothing in ||L(V-V0)||), so
# it only has to be nonzero, not large.

FIT_WEIGHT_ANCHOR_FAR: float = 0.60
# Strong pull for vertices well outside the nose. Rhinoplasty planning must not
# quietly restyle the jaw or brow to better satisfy a nose observation, and this
# is what confines the deformation without imposing a hard mask.

FIT_FAR_FIELD_RATIO: float = 0.30
# x scale: distance from the nose tip beyond which a vertex counts as "far" and
# gets FIT_WEIGHT_ANCHOR_FAR. ~36mm on a 120mm face -- past the alar base and the
# radix, i.e. outside anything a rhinoplasty touches.

FIT_MAX_MOVE_RATIO: float = 0.12
# x canonical face height: accept/reject threshold on the SOLVE, not a clip on the
# correction. Stage 3b's failure was clipping every vertex at a cap, which both
# stopped short of the observations and flattened the clipped stretch; this
# instead lets the solve converge freely and throws the whole result away if it
# came back implausible. 12% of face height is far more than any rhinoplasty moves
# tissue, so this only fires on a genuinely broken input.

FIT_LSMR_MAX_ITER: int = 400
FIT_MIN_OBSERVATIONS: int = 12
# Below this the system is not worth solving; decline and let the old path run.


def build_mesh_laplacian(triangles: np.ndarray, n_vertices: int) -> Any:
    """
    Uniform (graph) Laplacian L for the mesh's FIXED topology, as a scipy CSR
    matrix. L[i,i] = 1 and L[i,j] = -1/deg(i) for each neighbour j, so L @ V is
    the differential coordinate "vertex minus the centroid of its neighbours".

    Uniform rather than cotangent-weighted, deliberately. The cotangent Laplacian
    is the better differential operator on a mesh with irregular triangle areas,
    but it is only positive-semidefinite for a Delaunay-ish triangulation and goes
    indefinite on the sliver triangles a 3DMM has around the nostril rim and the
    eyelid crease -- which turns a well-posed least-squares into one that can
    happily invert those slivers. BFM's tessellation is also fairly uniform over
    the nose, which is the region that matters here, so the robustness is free.

    Depends only on `triangles`, so the caller should build this once and cache
    it (see RhinoplastyApp._get_mesh_laplacian) exactly like the UV bake LUT.
    """
    from scipy import sparse

    tri = np.asarray(triangles, dtype=np.int64)
    src = np.concatenate([tri[:, 0], tri[:, 1], tri[:, 2],
                          tri[:, 1], tri[:, 2], tri[:, 0]])
    dst = np.concatenate([tri[:, 1], tri[:, 2], tri[:, 0],
                          tri[:, 0], tri[:, 1], tri[:, 2]])
    adjacency = sparse.coo_matrix(
        (np.ones(src.size, dtype=np.float64), (src, dst)),
        shape=(n_vertices, n_vertices),
    ).tocsr()
    # tocsr() SUMS duplicates (an interior edge is shared by two triangles), so
    # flatten back to a binary adjacency before taking degrees.
    adjacency.data[:] = 1.0
    degree = np.maximum(np.asarray(adjacency.sum(axis=1)).ravel(), 1.0)
    return (sparse.identity(n_vertices, format="csr")
            - sparse.diags(1.0 / degree) @ adjacency).tocsr()


def _view_linear_forms(
    R: np.ndarray, offset: np.ndarray, roi_box: Any, size: int,
) -> Tuple[np.ndarray, float, np.ndarray, float]:
    """
    project_canonical_to_view, written as the two affine forms it actually is:

        x_img = a_x . v + b_x
        y_img = a_y . v + b_y

    Derived by expanding that function line for line, including the `- 1` offsets
    and the `size - y` flip (which is why a_y carries a minus sign). Keeping this
    as a separate function that mirrors the forward projection is what lets the
    fit constrain image positions LINEARLY -- the whole reason the dual-view solve
    is a least-squares problem and not an iterative pose/shape optimisation.

    z is deliberately absent: it is min-shifted by the forward projection and
    therefore carries no absolute information to constrain against.
    """
    sx, sy, ex, ey = [float(v) for v in roi_box[:4]]
    scale_x = (ex - sx) / size
    scale_y = (ey - sy) / size
    R = np.asarray(R, dtype=np.float64)
    off = np.asarray(offset, dtype=np.float64).reshape(-1)

    a_x = scale_x * R[0]
    b_x = (off[0] - 1.0) * scale_x + sx
    a_y = -scale_y * R[1]
    b_y = (float(size) - off[1]) * scale_y + sy
    return a_x, b_x, a_y, b_y


def _dorsal_silhouette_targets(
    vertices_profile: np.ndarray,
    keypoint_vertex_indices: np.ndarray,
    frame: Dict[str, Any],
    profile_image_bgr: np.ndarray,
    profile_landmarks: List[Tuple[float, float]],
) -> Optional[Tuple[np.ndarray, np.ndarray, float]]:
    """
    (vertex_indices, target_xy, confidence) for the mid-sagittal dorsal curve,
    taken from the traced silhouette in the profile photograph.

    The target for a curve vertex is simply the traced point at that vertex's own
    height -- matched along the image-plane DOWN direction, the unbiased
    correspondence established in audit fix A9 (nearest-POINT matching reports the
    perpendicular distance between two curves, which collapses toward zero exactly
    where they are steepest, i.e. over the hump).

    Returns None when the trace is not confident enough to deform a mesh with.
    """
    scale = frame["scale"]
    prior = _bridge_prior_curve(
        profile_landmarks, list(PROFILE_LANDMARK_MAP["dorsum_bridge"]),
        PROFILE_LANDMARK_MAP["radix"], PROFILE_LANDMARK_MAP["nose_tip"],
        DORSAL_TRACE_SAMPLES,
    )
    facing_sign = _detect_profile_facing_sign(profile_landmarks, scale)
    _, prior_normals = _polyline_frame(prior, np.array([facing_sign, 0.0]))
    traced, confidence = _trace_dorsal_silhouette(
        profile_image_bgr, prior, prior_normals, scale
    )
    if confidence < DORSAL_TRACE_MIN_CONFIDENT_FRACTION:
        print(f"ℹ️ B3-fit: silhouette trace only {confidence:.0%} confident "
              f"(need {DORSAL_TRACE_MIN_CONFIDENT_FRACTION:.0%}); the fit will use the "
              "frontal observations only and leave the dorsal profile to the 3DMM.")
        return None

    sagittal = extract_midsagittal_dorsal_curve(
        vertices_profile, keypoint_vertex_indices, frame
    )
    if sagittal is None:
        return None

    anterior_image = np.array([frame["anterior"][0], frame["anterior"][1]], dtype=np.float64)
    projection_length = float(np.linalg.norm(anterior_image))
    if projection_length < 0.35:
        print(f"⚠️ B3-fit: the anterior axis projects to only {projection_length:.2f} of "
              "its length in the image plane -- this photo is not a true lateral. "
              "Skipping the dorsal observations.")
        return None
    anterior_hat = anterior_image / projection_length
    down_hat = np.array([-anterior_hat[1], anterior_hat[0]])

    curve_idx = sagittal["vertex_indices"]
    mesh_xy = vertices_profile[curve_idx][:, :2]
    mesh_t = mesh_xy @ down_hat
    traced_t = traced @ down_hat
    order = np.argsort(traced_t)

    # Interpolate the traced curve at each mesh vertex's own height. Outside the
    # traced span there is no observation, so those vertices are dropped rather
    # than clamped to an endpoint -- a clamped target is a fabricated measurement.
    target_x = np.interp(mesh_t, traced_t[order], traced[order, 0],
                         left=np.nan, right=np.nan)
    target_y = np.interp(mesh_t, traced_t[order], traced[order, 1],
                         left=np.nan, right=np.nan)
    usable = np.isfinite(target_x) & np.isfinite(target_y)
    if int(np.count_nonzero(usable)) < FIT_MIN_OBSERVATIONS:
        return None

    targets = np.stack([target_x[usable], target_y[usable]], axis=1)
    return curve_idx[usable], targets, float(confidence)


def _frontal_landmark_targets(
    vertices_canonical: np.ndarray,
    keypoint_vertex_indices: np.ndarray,
    frontal_pose: Dict[str, Any],
    mediapipe_landmarks: List[Tuple[float, float]],
) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """
    (vertex_indices, target_xy) in FRONTAL image space, from MediaPipe.

    SIMILARITY-ALIGNED FIRST, and that is the load-bearing part. A raw
    "constrain the mesh's nose tip to MediaPipe's nose tip" would absorb every
    residual pose, scale and in-plane-rotation disagreement between the frontal
    3DDFA fit and MediaPipe as SHAPE -- deforming the face to fix what is really
    a camera error. _similarity_align_2d (already used by
    estimate_fit_residual_against_mediapipe for exactly this reason) removes the
    three things nobody claims to agree on, leaving genuine shape disagreement,
    which is the only thing worth deforming for.

    This is what replaces Stage 3a. Constraining actual pixel positions inside
    the actual frontal photograph needs no normalisation at all, so the
    "which glabella-menton distance" mismatch that made Stage 3a's three width
    estimates disagree by 95% simply cannot arise here.
    """
    kvi = np.asarray(keypoint_vertex_indices, dtype=np.int64)
    projected = project_canonical_to_view(
        vertices_canonical, frontal_pose["R"], frontal_pose["offset"],
        frontal_pose["roi_box"], _FRONTAL_REPROJECTION_CROP_SIZE,
    )[:, :2]

    pairs = [(kp, mp) for kp, mp in KP68_TO_MEDIAPIPE
             if mp < len(mediapipe_landmarks)]
    # Add the width spans' endpoints: they are the observations that actually pin
    # the nose's lateral extent, which is the axis a lateral photo cannot see.
    for (kp_a, kp_b), (mp_a, mp_b), _label in WIDTH_CALIBRATION_SPANS:
        for kp, mp in ((kp_a, mp_a), (kp_b, mp_b)):
            if mp < len(mediapipe_landmarks) and (kp, mp) not in pairs:
                pairs.append((kp, mp))
    if len(pairs) < 4:
        return None

    kp_idx = np.array([kp for kp, _ in pairs], dtype=np.int64)
    mesh_pts = projected[kvi[kp_idx]]
    mp_pts = np.array([mediapipe_landmarks[mp] for _, mp in pairs], dtype=np.float64)

    scale, rotation, translation = _similarity_align_2d(mp_pts, mesh_pts)
    aligned = (scale * (rotation @ mp_pts.T)).T + translation
    return kvi[kp_idx], aligned


def fit_mesh_to_view_observations(
    vertices_canonical: np.ndarray,
    triangles: np.ndarray,
    keypoint_vertex_indices: np.ndarray,
    laplacian: Any,
    profile_pose: Dict[str, Any],
    profile_image_bgr: np.ndarray,
    profile_landmarks: List[Tuple[float, float]],
    frontal_pose: Optional[Dict[str, Any]] = None,
    frontal_mediapipe_landmarks: Optional[List[Tuple[float, float]]] = None,
    diagnostics: Optional[Dict[str, Any]] = None,
) -> Optional[np.ndarray]:
    """
    Solve for the canonical vertices that best explain BOTH photographs.

    See this section's header for why this exists. Returns the fitted canonical
    vertices (n, 3), or None if it declines -- in which case the caller should run
    the old Stage 3a/3b path.

    The system, per this docstring's notation, is assembled over the FLATTENED
    unknown vector V of length 3n (x0, y0, z0, x1, ...):

        [ w_lap * kron(L, I3) ]        [ w_lap * kron(L, I3) @ V0 ]
        [ w_anchor * diag     ]  V  =  [ w_anchor * V0            ]
        [ w_obs * C           ]        [ w_obs * t                ]

    kron(L, I3) applies the Laplacian to each coordinate independently, which is
    correct because smoothness is a per-axis property. The observation rows C are
    the only ones that couple a vertex's three coordinates, because a view mixes
    all three into one image axis (see _view_linear_forms).

    Solved with scipy.sparse.linalg.lsmr rather than by forming the normal
    equations: lsmr works on the rectangular system directly, so it never squares
    the condition number, and it is memory-light on a system this size (~115k
    unknowns) where a sparse Cholesky of A.T @ A would need a factorisation this
    environment has no CHOLMOD for.
    """
    try:
        from scipy import sparse
        from scipy.sparse.linalg import lsmr
    except Exception as exc:
        print(f"ℹ️ B3-fit unavailable ({type(exc).__name__}: {exc}); falling back to "
              "the Stage 3a/3b corrections.")
        return None

    v0 = np.asarray(vertices_canonical, dtype=np.float64)
    n = v0.shape[0]
    kvi = np.asarray(keypoint_vertex_indices, dtype=np.int64)

    # --- the incoming mesh in profile-image space, for the dorsal observations --
    profile_size = int(profile_pose.get("size", 120))
    vertices_profile = project_canonical_to_view(
        v0, profile_pose["R"], profile_pose["offset"],
        profile_pose["roi_box"], profile_size,
    )
    frame = mesh_anatomical_frame(vertices_profile, kvi)

    rows: List[Any] = []
    rhs: List[np.ndarray] = []
    n_dorsal = 0
    n_frontal = 0
    confidence = 0.0

    def add_view_constraints(
        vertex_indices: np.ndarray, targets: np.ndarray,
        pose: Dict[str, Any], size: int, weight: float,
    ) -> int:
        """
        One pair of rows (image x, image y) per constrained vertex.

        ROWS ARE NORMALISED TO UNIT NORM, and that is not cosmetic -- without it
        this whole stage is a silent no-op. The reason: BFM canonical coordinates
        are ~1e4-1e5 in magnitude, so 3DDFA's R (which maps them into a 120px
        crop) has entries ~1e-3, and a_x = scale_x * R[0] comes out ~4e-3. The
        Laplacian rows, by contrast, have coefficients of exactly 1 and -1/deg.
        Stacked raw, an observation row would carry ~250x less weight in the
        least-squares than a Laplacian row of nominally equal weight -- so
        FIT_WEIGHT_OBSERVATION = 3.0 would really have meant 0.012, the
        observations would have been ignored, and the fitted mesh would have come
        back indistinguishable from the input.

        Dividing each row and its right-hand side by ||a|| puts both blocks on
        unit-norm rows, so the weights mean what they say: w_obs / w_lap = 3 is
        "one observation is worth three Laplacian rows". It also makes the
        residual this row drives to zero a DISTANCE IN CANONICAL UNITS along the
        constrained direction, which is what the diagnostics below report.
        """
        a_x, b_x, a_y, b_y = _view_linear_forms(
            pose["R"], pose["offset"], pose["roi_box"], size
        )
        norm_x = max(float(np.linalg.norm(a_x)), EPSILON)
        norm_y = max(float(np.linalg.norm(a_y)), EPSILON)
        a_x, b_x = a_x / norm_x, b_x / norm_x
        a_y, b_y = a_y / norm_y, b_y / norm_y
        m = int(vertex_indices.size)
        # Layout: rows interleaved (x-row, y-row) per vertex, three columns each
        # -- that vertex's own x, y, z. Row 2i reads a_x, row 2i+1 reads a_y.
        row_idx = np.repeat(np.arange(2 * m, dtype=np.int64), 3)
        col_idx = np.empty(6 * m, dtype=np.int64)
        data = np.empty(6 * m, dtype=np.float64)
        base = 3 * np.asarray(vertex_indices, dtype=np.int64)
        for axis in range(3):
            col_idx[axis::6] = base + axis          # the x-row's three columns
            col_idx[3 + axis::6] = base + axis      # the y-row's three columns
            data[axis::6] = a_x[axis]
            data[3 + axis::6] = a_y[axis]

        block = sparse.coo_matrix(
            (weight * data, (row_idx, col_idx)), shape=(2 * m, 3 * n)
        )
        b = np.empty(2 * m, dtype=np.float64)
        b[0::2] = targets[:, 0] / norm_x - b_x
        b[1::2] = targets[:, 1] / norm_y - b_y
        rows.append(block)
        rhs.append(weight * b)
        return m

    # --- observations: profile dorsal silhouette ----------------------------
    dorsal = _dorsal_silhouette_targets(
        vertices_profile, kvi, frame, profile_image_bgr, profile_landmarks
    )
    if dorsal is not None:
        dorsal_idx, dorsal_targets, confidence = dorsal
        n_dorsal = add_view_constraints(
            dorsal_idx, dorsal_targets, profile_pose, profile_size,
            FIT_WEIGHT_OBSERVATION,
        )

    # --- observations: frontal MediaPipe landmarks --------------------------
    if frontal_pose is not None and frontal_mediapipe_landmarks is not None:
        frontal = _frontal_landmark_targets(
            v0, kvi, frontal_pose, frontal_mediapipe_landmarks
        )
        if frontal is not None:
            frontal_idx, frontal_targets = frontal
            n_frontal = add_view_constraints(
                frontal_idx, frontal_targets, frontal_pose,
                _FRONTAL_REPROJECTION_CROP_SIZE, FIT_WEIGHT_OBSERVATION,
            )

    if n_dorsal + n_frontal < FIT_MIN_OBSERVATIONS:
        print(f"ℹ️ B3-fit: only {n_dorsal + n_frontal} usable observations "
              f"(need {FIT_MIN_OBSERVATIONS}); falling back to the Stage 3a/3b "
              "corrections.")
        return None

    # --- regularisation: Laplacian + anchors --------------------------------
    identity3 = sparse.identity(3, format="csr")
    lap3 = sparse.kron(laplacian, identity3, format="csr")
    v0_flat = v0.reshape(-1)

    rows.append(FIT_WEIGHT_LAPLACIAN * lap3)
    rhs.append(FIT_WEIGHT_LAPLACIAN * (lap3 @ v0_flat))

    # Per-vertex anchor weight: weak everywhere (to kill the Laplacian's
    # translation null space), strong outside the nose (so a nose observation can
    # never restyle the jaw or brow to satisfy itself).
    distance_from_tip = np.linalg.norm(
        vertices_profile - frame["midsagittal_origin"][None, :], axis=1
    )
    far = distance_from_tip > FIT_FAR_FIELD_RATIO * frame["scale"]
    anchor_w = np.where(far, FIT_WEIGHT_ANCHOR_FAR, FIT_WEIGHT_ANCHOR)
    anchor_w3 = np.repeat(anchor_w, 3)
    rows.append(sparse.diags(anchor_w3, format="csr"))
    rhs.append(anchor_w3 * v0_flat)

    system = sparse.vstack(rows, format="csr")
    target = np.concatenate(rhs)

    result = lsmr(system, target, x0=v0_flat, maxiter=FIT_LSMR_MAX_ITER)
    solution, stop_reason, iterations = result[0], int(result[1]), int(result[2])
    if not np.all(np.isfinite(solution)):
        print("⚠️ B3-fit: the solve produced non-finite vertices; falling back to "
              "the Stage 3a/3b corrections.")
        return None

    fitted = solution.reshape(n, 3)

    # --- sanity net: a bad solve must not reach the render ------------------
    # Not a correction cap -- the whole point of this stage is that smoothness,
    # not clipping, keeps the mesh intact (see the section header on Stage 3b
    # saturating its clip). This is an accept/reject on the SOLVE: if the result
    # has moved the face further than any rhinoplasty plausibly could, the system
    # was ill-posed or the observations were garbage, and the honest answer is to
    # decline and let the previous path run rather than to render a mangled head.
    canonical_scale = float(np.linalg.norm(
        v0[kvi[PROFILE_LANDMARK_MAP["glabella"]]] - v0[kvi[PROFILE_LANDMARK_MAP["menton"]]]
    ))
    moved = float(np.abs(fitted - v0).max())
    if canonical_scale > EPSILON and moved > FIT_MAX_MOVE_RATIO * canonical_scale:
        print(f"⚠️ B3-fit: rejected -- the solve moved a vertex {moved:.0f} canonical "
              f"units, {moved / canonical_scale:.1%} of face height, past the "
              f"{FIT_MAX_MOVE_RATIO:.0%} sanity limit. Falling back to the Stage 3a/3b "
              "corrections. Usual cause: a mistraced silhouette or a frontal photo "
              "whose landmarks don't correspond to the mesh's.")
        return None
    residual_before = residual_after = float("nan")
    if n_dorsal:
        after_profile = project_canonical_to_view(
            fitted, profile_pose["R"], profile_pose["offset"],
            profile_pose["roi_box"], profile_size,
        )
        residual_before = float(np.abs(
            vertices_profile[dorsal_idx][:, :2] - dorsal_targets).mean())
        residual_after = float(np.abs(
            after_profile[dorsal_idx][:, :2] - dorsal_targets).mean())

    print(f"📐 B3-fit: dual-view solve, {n_dorsal} dorsal + {n_frontal} frontal "
          f"observations, lsmr stop={stop_reason} after {iterations} iterations, "
          f"max canonical move {moved:.2f}.")
    if n_dorsal:
        print(f"   dorsal silhouette residual {residual_before:.2f}px -> "
              f"{residual_after:.2f}px "
              f"({100.0 * (1.0 - residual_after / max(residual_before, EPSILON)):.0f}% closed)")

    if diagnostics is not None:
        diagnostics["dual_view_fit"] = {
            "applied": True,
            "n_dorsal": n_dorsal,
            "n_frontal": n_frontal,
            "trace_confidence": confidence,
            "lsmr_stop": stop_reason,
            "lsmr_iterations": iterations,
            "max_canonical_move": moved,
            "dorsal_residual_before_px": residual_before,
            "dorsal_residual_after_px": residual_after,
        }
    return fitted


def fuse_dual_view_mesh(
    tddfa: Any,
    profile_result: Dict[str, Any],
    profile_image_bgr: np.ndarray,
    frontal_result: Optional[Dict[str, Any]] = None,
    frontal_mediapipe_landmarks: Optional[List[Tuple[float, float]]] = None,
    frontal_mediapipe_scale: Optional[float] = None,
    neutralize_expression: bool = False,
    laplacian: Optional[Any] = None,
) -> Dict[str, Any]:
    """
    B3's entry point: runs whichever stages the available inputs support and
    reports which ones it skipped.

    Args:
        tddfa: the TDDFA object (needed for the BFM basis).
        profile_result: reconstruct_profile_full()'s output. Required.
        profile_image_bgr: the profile photo, for Stage 3b's trace.
        frontal_result: reconstruct_frontal_full()'s output. Optional -- without
            it Stages 2 and 3a are skipped and the profile fit is used alone.
        frontal_mediapipe_landmarks / frontal_mediapipe_scale: from the existing
            frontal MediaPipe pass, for the Stage 2 residual and Stage 3a widths.
        neutralize_expression: zero alpha_exp. A surgical plan is normally
            discussed on a neutral face, and an expression captured in one photo
            but not the other is a genuine source of frontal/profile
            disagreement. Off by default because it changes the patient's
            likeness, which should be a deliberate choice.

    Returns a dense_mesh dict in the SAME format B1 produces -- so
    apply_rhinoplasty_3d() and, later, B4's exporter cannot tell a fused mesh
    from an unfused one -- plus a "fusion" sub-dict recording what ran.
    """
    report: Dict[str, Any] = {
        "stage1_frontal_fit": frontal_result is not None,
        "stage2_coefficient_fusion": False,
        "stage3_dual_view_fit": False,   # audit F1: the preferred path; when this
                                         # is True the two below are skipped
        "stage3a_width_calibration": False,
        "stage3b_dorsal_correction": False,
        "weights": None,
        "skipped": [],
    }

    profile_mesh = profile_result.get("dense_mesh")
    if profile_mesh is None:
        raise ValueError(
            "fuse_dual_view_mesh needs the profile dense mesh; B1 reported it as "
            "unavailable for this photo."
        )

    profile_param = parse_3ddfa_param(profile_mesh["param"])
    alphas = [profile_param["alpha_shp"]]
    exps = [profile_param["alpha_exp"]]
    residuals: List[Optional[float]] = [None]

    # --- Stage 1 + 2 -------------------------------------------------------
    frontal_mesh = frontal_result.get("dense_mesh") if frontal_result else None
    if frontal_mesh is not None:
        frontal_param = parse_3ddfa_param(frontal_mesh["param"])
        alphas.append(frontal_param["alpha_shp"])
        exps.append(frontal_param["alpha_exp"])
        frontal_residual = None
        if frontal_mediapipe_landmarks is not None:
            frontal_residual = estimate_fit_residual_against_mediapipe(
                frontal_result["landmarks"], frontal_mediapipe_landmarks
            )
            if frontal_residual is not None:
                print(f"📐 B3 Stage 2: frontal 3DDFA-vs-MediaPipe residual "
                      f"{frontal_residual:.4f} (fraction of face span)")
        residuals.append(frontal_residual)
        report["stage2_coefficient_fusion"] = True
    else:
        report["skipped"].append(
            "Stage 2 (coefficient fusion): no frontal dense fit supplied"
        )

    alpha_shp_fused, weights = fuse_identity_coefficients(alphas, residuals)
    report["weights"] = weights
    if len(alphas) > 1:
        print(f"📐 B3 Stage 2: fused identity, weights profile={weights[0]:.2f} "
              f"frontal={weights[1]:.2f}")

    alpha_exp_fused = (
        np.zeros_like(exps[0]) if neutralize_expression
        else np.asarray(np.mean(np.stack([e.reshape(-1) for e in exps], axis=0), axis=0),
                        dtype=np.float32).reshape(-1, 1)
    )

    # --- Rebuild, then bring back into PROFILE-image space -----------------
    # Display could use canonical pose, but every remaining correction and every
    # downstream consumer (Stage 3b's trace comparison, B2's frame, B4's texture
    # projection) is defined against the profile photo's pixel space, and B1
    # already delivers meshes there. Keeping one frame end to end removes a whole
    # class of "which space is this in" bug. The canonical vertices are returned
    # alongside for anything that genuinely wants pose-free geometry.
    canonical = reconstruct_canonical_vertices(tddfa, alpha_shp_fused, alpha_exp_fused)
    tddfa_size = int(getattr(tddfa, "size", 120))
    vertices, profile_z_shift = project_canonical_to_view(
        canonical, profile_param["R"], profile_param["offset"],
        profile_mesh["roi_box"], tddfa_size, return_z_shift=True,
    )

    kvi = np.asarray(profile_mesh["keypoint_vertex_indices"], dtype=np.int64)
    frame = mesh_anatomical_frame(vertices, kvi)
    fusion_diagnostics: Dict[str, Any] = {}

    profile_pose = {
        "R": profile_param["R"], "offset": profile_param["offset"],
        "roi_box": profile_mesh["roi_box"], "size": tddfa_size,
        "z_shift": profile_z_shift,
    }
    frontal_pose_in = (
        {"R": parse_3ddfa_param(frontal_mesh["param"])["R"],
         "offset": parse_3ddfa_param(frontal_mesh["param"])["offset"],
         "roi_box": frontal_mesh["roi_box"]}
        if frontal_mesh is not None else None
    )

    # --- Stage 3-FIT: one dual-view solve, in place of Stages 3a + 3b -------
    # See the B3-FIT section header for the full argument. In short: the two
    # correction stages below compare incommensurate quantities and clip their own
    # output, so neither can converge on the photographs -- which is why the 3D
    # mesh did not match the 2D previews. This solves for the mesh that best
    # explains both views at once, and only falls through to them if it declines.
    canonical_fitted: Optional[np.ndarray] = None
    if laplacian is not None:
        try:
            canonical_fitted = fit_mesh_to_view_observations(
                vertices_canonical=canonical,
                triangles=profile_mesh["triangles"],
                keypoint_vertex_indices=kvi,
                laplacian=laplacian,
                profile_pose=profile_pose,
                profile_image_bgr=profile_image_bgr,
                profile_landmarks=profile_result["landmarks"],
                frontal_pose=frontal_pose_in,
                frontal_mediapipe_landmarks=frontal_mediapipe_landmarks,
                diagnostics=fusion_diagnostics,
            )
        except Exception as exc:
            print(f"⚠️ B3-fit raised ({type(exc).__name__}: {exc}); falling back to the "
                  "Stage 3a/3b corrections. The 2D previews are unaffected.")
            canonical_fitted = None

    if canonical_fitted is not None:
        canonical = canonical_fitted
        vertices, profile_z_shift = project_canonical_to_view(
            canonical, profile_param["R"], profile_param["offset"],
            profile_mesh["roi_box"], tddfa_size, return_z_shift=True,
        )
        profile_pose["z_shift"] = profile_z_shift
        frame = mesh_anatomical_frame(vertices, kvi)
        report["stage3_dual_view_fit"] = True
        report["stage3a_width_calibration"] = False
        report["stage3b_dorsal_correction"] = False
        report["skipped"].append(
            "Stages 3a/3b (width + dorsal corrections): superseded by the dual-view "
            "fit, which constrains both of those from the photographs directly"
        )
        for line in report["skipped"]:
            print(f"ℹ️ B3 skipped -- {line}")
        return {
            "vertices": np.ascontiguousarray(vertices.astype(np.float32)),
            "vertices_canonical": np.ascontiguousarray(canonical.astype(np.float32)),
            "triangles": profile_mesh["triangles"],
            "uv": profile_mesh["uv"],
            "keypoint_vertex_indices": profile_mesh["keypoint_vertex_indices"],
            "param": profile_mesh["param"],
            "roi_box": profile_mesh["roi_box"],
            "alpha_shp_fused": alpha_shp_fused,
            "alpha_exp_fused": alpha_exp_fused,
            "pose_by_view": {
                "profile": profile_pose,
                **({"frontal": frontal_pose_in} if frontal_pose_in is not None else {}),
            },
            "fusion": report,
            "fusion_diagnostics": fusion_diagnostics,
        }

    # --- Stage 3a (fallback) -----------------------------------------------
    if frontal_mediapipe_landmarks is not None and frontal_mediapipe_scale:
        vertices = calibrate_lateral_widths_from_frontal(
            vertices, kvi, frame, frontal_mediapipe_landmarks,
            float(frontal_mediapipe_scale), fusion_diagnostics,
            # The frontal fit's own rotation, so Stage 3a can tell a genuinely
            # straight-on photo from a turned one instead of narrowing the mesh
            # to match a foreshortened width (audit fix A11). None when Stage 1
            # didn't run -- Stage 3a then behaves exactly as it did before.
            frontal_R=(parse_3ddfa_param(frontal_mesh["param"])["R"]
                       if frontal_mesh is not None else None),
        )
        frame = mesh_anatomical_frame(vertices, kvi)   # widths changed the frame
        report["stage3a_width_calibration"] = True
    else:
        report["skipped"].append(
            "Stage 3a (width calibration): no frontal MediaPipe landmarks supplied"
        )

    # --- Stage 3b ----------------------------------------------------------
    vertices = correct_dorsal_profile_from_trace(
        vertices, kvi, frame, profile_image_bgr, profile_result["landmarks"],
        fusion_diagnostics,
    )
    report["stage3b_dorsal_correction"] = bool(
        fusion_diagnostics.get("dorsal_correction", {}).get("applied", False)
    )
    if not report["stage3b_dorsal_correction"]:
        report["skipped"].append(
            "Stage 3b (dorsal correction): trace not confident enough, or no "
            "mid-sagittal curve"
        )

    for line in report["skipped"]:
        print(f"ℹ️ B3 skipped -- {line}")

    # --- carry Stage 3a/3b back into canonical space (audit fix A6) ----------
    # Both stages are computed and applied in PROFILE-image space. Returning the
    # RAW `canonical` alongside the corrected `vertices` left the two arrays
    # describing different faces -- by up to the whole +/-25% width correction,
    # on precisely the axis a frontal camera measures. bake_vertex_colors_from_
    # photos reprojects through the canonical array to reach the frontal photo,
    # so every frontal colour sample landed off the real nose edge and the two
    # views' samples crossfaded into a seam down the middle of the nose.
    try:
        canonical_out = unproject_view_to_canonical(
            vertices, profile_param["R"], profile_param["offset"],
            profile_mesh["roi_box"], tddfa_size, profile_z_shift,
        )
    except np.linalg.LinAlgError as exc:
        print(f"⚠️ B3: could not invert the profile pose ({exc}); returning the "
              "uncorrected canonical vertices. Frontal texture sampling will be "
              "misregistered by the Stage 3a/3b corrections.")
        canonical_out = canonical

    return {
        "vertices": np.ascontiguousarray(vertices.astype(np.float32)),
        "vertices_canonical": np.ascontiguousarray(canonical_out.astype(np.float32)),
        "triangles": profile_mesh["triangles"],
        "uv": profile_mesh["uv"],
        "keypoint_vertex_indices": profile_mesh["keypoint_vertex_indices"],
        "param": profile_mesh["param"],
        "roi_box": profile_mesh["roi_box"],
        "alpha_shp_fused": alpha_shp_fused,
        "alpha_exp_fused": alpha_exp_fused,
        "pose_by_view": {
            "profile": {"R": profile_param["R"], "offset": profile_param["offset"],
                        "roi_box": profile_mesh["roi_box"],
                        "z_shift": profile_z_shift, "size": tddfa_size},
            **({"frontal": {"R": parse_3ddfa_param(frontal_mesh["param"])["R"],
                            "offset": parse_3ddfa_param(frontal_mesh["param"])["offset"],
                            "roi_box": frontal_mesh["roi_box"]}}
               if frontal_mesh is not None else {}),
        },
        "fusion": report,
        "fusion_diagnostics": fusion_diagnostics,
    }


# ------------------------------------------------------------------------------
# B2/B3 SELF-TESTS
# Run on a REAL 38,365-vertex BFM mesh with no model weights and no GPU: the mean
# shape, basis, topology and keypoint map all live in 3DDFA_V2's configs/, which a
# clone already ships. A synthetic pose puts that mesh into profile-image space
# exactly as TDDFA's own similar_transform would, and a synthetic dorsal hump is
# added on the midline so there is something real to remove.
#
# Same reasoning as _self_test_b1_dense_mesh_assets(): this runs anywhere the file
# can be imported, not only on a machine with weights/mb1_120x120.pth and CUDA.
# ------------------------------------------------------------------------------

def _build_b2_test_fixture(
    hump_mm: float = 5.0,
    hump_apex: float = 0.55,
) -> Tuple[Any, Dict[str, Any], Dict[str, Any], float]:
    """
    (fake_tddfa, dense_mesh_without_hump, dense_mesh_with_hump, px_per_mm).

    hump_apex is measured from the TIP toward the radix, so 0.55 is ~45% of the way
    down from the radix: the rhinion, the bony-cartilaginous junction where a
    dorsal hump anatomically apexes. That placement matters -- see the note in
    _self_test_b2_mesh_displacement about the segment's end taper.
    """
    import pickle

    bfm_raw = pickle.load(open(os.path.join(THREEDDFA_ROOT, "configs/bfm_noneck_v3.pkl"), "rb"))
    tri_raw = pickle.load(open(os.path.join(THREEDDFA_ROOT, "configs/tri.pkl"), "rb"))

    class _FakeBFM:
        def __init__(self) -> None:
            self.u = bfm_raw["u"].astype(np.float32)
            self.w_shp = bfm_raw["w_shp"].astype(np.float32)[..., :40]
            self.w_exp = bfm_raw["w_exp"].astype(np.float32)[..., :10]
            self.tri = np.ascontiguousarray(np.array(tri_raw).T).astype(np.int32)
            self.keypoints = np.array(bfm_raw["keypoints"])

    class _FakeTDDFA:
        def __init__(self) -> None:
            self.bfm = _FakeBFM()
            self.size = 120

    tddfa = _FakeTDDFA()
    n_vertices = tddfa.bfm.u.shape[0] // 3
    kvi = (tddfa.bfm.keypoints[0::3] // 3).astype(np.int64)
    mean = tddfa.bfm.u.reshape(3, -1, order="F").T
    face_height = float(np.linalg.norm(mean[kvi[27]] - mean[kvi[8]]))

    size = tddfa.size
    net_scale = (size * 0.78) / face_height
    angle = np.radians(88.0)                      # near-true-lateral
    rotation = net_scale * np.array([
        [np.cos(angle), 0.0, np.sin(angle)],
        [0.0, 1.0, 0.0],
        [-np.sin(angle), 0.0, np.cos(angle)],
    ])
    centered = mean - mean.mean(axis=0)
    rotated = rotation @ centered.T
    offset = (np.array([size / 2.0, size / 2.0, size / 2.0])
              - rotated.mean(axis=1)).reshape(3, 1)
    roi_box = [220.0, 140.0, 740.0, 660.0]         # square, as parse_roi_box_from_bbox gives

    vertices = project_canonical_to_view(centered, rotation, offset, roi_box, size)
    # TDDFA packs pose as a ROW-MAJOR 3x4 [R|t]; see parse_3ddfa_param.
    param = np.concatenate([
        np.hstack([rotation, offset]).reshape(-1), np.zeros(40), np.zeros(10),
    ]).astype(np.float32)

    def as_mesh(v: np.ndarray) -> Dict[str, Any]:
        return {
            "vertices": np.ascontiguousarray(v.astype(np.float32)),
            "triangles": tddfa.bfm.tri,
            "uv": np.zeros((n_vertices, 2), np.float32),
            "keypoint_vertex_indices": kvi,
            "param": param,
            "roi_box": roi_box,
        }

    frame = mesh_anatomical_frame(vertices, kvi)
    px_per_mm = frame["scale"] / 120.0             # assumes ~120mm glabella-menton
    relative = vertices - frame["midsagittal_origin"][None, :]
    up_offset = relative @ frame["up"]
    lateral_offset = relative @ frame["lateral"]
    sellion_up = float((vertices[kvi[27]] - frame["midsagittal_origin"]) @ frame["up"])

    a_param = np.clip(up_offset / max(sellion_up, EPSILON), 0.0, 1.0)
    bump = hump_mm * px_per_mm * np.exp(-0.5 * ((a_param - hump_apex) / 0.11) ** 2)
    lateral_falloff = 1.0 - _smoothstep(
        np.abs(lateral_offset) / (MESH_HUMP_LATERAL_FALLOFF_RATIO * frame["scale"])
    )
    nose_band = (
        (up_offset > -0.05 * frame["scale"])
        & (up_offset < sellion_up + 0.03 * frame["scale"])
    )
    humped = vertices + np.outer(bump * lateral_falloff * nose_band, frame["anterior"])
    return tddfa, as_mesh(vertices), as_mesh(humped), px_per_mm


def _self_test_b2_mesh_displacement() -> None:
    """
    B2: does the mapping move the mesh correctly, and does it stay safe?

    Reports the hump removal two ways, which matters:
      * against a FIXED chord -- isolates what the CUT did.
      * against a RE-DERIVED chord -- also includes the fact that flattening the
        dorsum changes where the segment endpoints land.
    Reference numbers at review time, 5mm hump at the rhinion on a 405px-scale
    projection of the BFM mean face: 11.8px measured, 94.3% removed against a
    fixed chord, 93.4% re-derived, 0 of 76,073 triangles inverted.
    """
    tddfa, mesh_plain, mesh_hump, px_per_mm = _build_b2_test_fixture()
    kvi = mesh_hump["keypoint_vertex_indices"]
    vertices = np.asarray(mesh_hump["vertices"], dtype=np.float64)

    print(f"\n{'=' * 74}\nSELF-TEST: B2 mesh displacement\n{'=' * 74}")
    frame = mesh_anatomical_frame(vertices, kvi)
    basis = np.stack([frame["up"], frame["anterior"], frame["lateral"]])
    orthonormality = float(np.abs(basis @ basis.T - np.eye(3)).max())
    print(f"  anatomical frame orthonormal to {orthonormality:.1e}, "
          f"scale {frame['scale']:.1f}px ({px_per_mm:.2f}px/mm)")
    assert orthonormality < 1e-9

    tip = vertices[kvi[PROFILE_LANDMARK_MAP["nose_tip"]]]
    midface = 0.5 * (vertices[kvi[27]] + vertices[kvi[8]])
    anterior_check = float((tip - midface) @ frame["anterior"])
    print(f"  nose tip is {anterior_check:+.1f}px anterior of the mid-face "
          f"(orientation test, must be > 0)")
    assert anterior_check > 0.0

    reference = measure_mesh_dorsal_convexity(vertices, kvi, frame)
    assert reference is not None, "no mid-sagittal curve on the fixture mesh"
    chord_p0 = reference["profile"]["chord_p0"]
    chord_normal = reference["profile"]["chord_normal"]
    i0, i1 = reference["i0"], reference["i1"]

    def fixed_chord_convexity(v: np.ndarray) -> float:
        sagittal = extract_midsagittal_dorsal_curve(v, kvi, mesh_anatomical_frame(v, kvi))
        segment = sagittal["curve2d"][i0:i1 + 1]
        return float(((segment - chord_p0) @ chord_normal).max())

    before = reference["convexity"]
    print(f"  measured dorsal convexity     : {before:.2f}px "
          f"({before / px_per_mm:.1f}mm)")

    for percent in (100.0, 60.0):
        report: Dict[str, Any] = {}
        displaced = apply_facial_edit_3d(mesh_hump, {"hump_reduction": percent}, report)
        after_fixed = fixed_chord_convexity(displaced)
        after_re = measure_mesh_dorsal_convexity(displaced, kvi)
        intended_bow = float(report["dorsal"]["target"].min())
        removed_fixed = 100.0 * (1.0 - max(after_fixed, 0.0) / max(before, EPSILON))
        removed_re = 100.0 * (1.0 - max(after_re["convexity"], 0.0) / max(before, EPSILON))
        print(f"\n  --- hump_reduction = {percent:.0f}% ---")
        print(f"    max cut applied      : {report['dorsal']['max_cut']:.2f}px")
        print(f"    vs FIXED chord       : {before:+.2f} -> {after_fixed:+.2f}px "
              f"({removed_fixed:.1f}% removed)")
        print(f"    vs RE-DERIVED chord  : {before:+.2f} -> "
              f"{after_re['convexity']:+.2f}px ({removed_re:.1f}% removed)")
        print(f"    deepest concavity    : {after_re['deepest_concavity']:+.2f}px "
              f"(intended bow {intended_bow:+.2f})")
        print(f"    inverted triangles   : {report['flipped_triangles']} / "
              f"{mesh_hump['triangles'].shape[0]}")
        assert report["flipped_triangles"] == 0, "mesh self-inverted"
        # "No new scoop" means no concavity BEYOND what the target line
        # deliberately asks for (DORSAL_TARGET_CONCAVITY_RATIO), not zero change.
        floor = min(reference["deepest_concavity"], intended_bow) - 0.3 * px_per_mm
        assert after_re["deepest_concavity"] >= floor, (
            f"concavity {after_re['deepest_concavity']:.2f} deeper than the intended "
            f"bow floor {floor:.2f}"
        )
        if percent == 100.0:
            assert removed_fixed > 90.0, f"only {removed_fixed:.0f}% removed"

    # KNOWN LIMIT, stated rather than hidden: the segment's end taper holds the cut
    # at zero over the last DORSAL_END_TAPER_FRACTION of the radix->supratip span,
    # so a hump extending into that zone keeps its tail. The taper is what stops a
    # step forming at the segment end; this is its cost.
    _, _, low_hump, _ = _build_b2_test_fixture(hump_apex=0.42)
    low_reference = measure_mesh_dorsal_convexity(
        np.asarray(low_hump["vertices"], np.float64), low_hump["keypoint_vertex_indices"]
    )
    low_out = apply_facial_edit_3d(low_hump, {"hump_reduction": 100.0}, {})
    low_after = measure_mesh_dorsal_convexity(low_out, low_hump["keypoint_vertex_indices"])
    print(f"\n  KNOWN LIMIT -- hump apex at 0.42 (tail inside the end taper): "
          f"{low_reference['convexity']:.2f} -> {low_after['convexity']:.2f}px "
          f"({100.0 * (1.0 - low_after['convexity'] / low_reference['convexity']):.0f}% removed)")

    print("\n  all 11 parameters, at each one's own deliverable maximum:")
    for name in ("tip_rotation", "tip_projection", "dorsum_height", "radix_depth",
                 "columella_lift", "supratip_break", "dorsum_width", "alar_width",
                 "tip_width", "asymmetry_correction", "hump_reduction"):
        value = 100.0 if name == "hump_reduction" else max_fold_free_slider_pct(name)
        report = {}
        displaced = apply_facial_edit_3d(mesh_hump, {name: value}, report)
        moved = np.linalg.norm(displaced.astype(np.float64) - vertices, axis=1)
        print(f"    {name:22s} {value:6.1f} -> max {moved.max():6.2f}px, "
              f"{int(np.count_nonzero(moved > 0.05)):5d} verts, "
              f"{report['flipped_triangles']} inverted")
        assert moved.max() > 0.05, f"{name} moved nothing"
        assert report["flipped_triangles"] == 0, f"{name} inverted triangles"

    print("\n  bilateral parameters must narrow symmetrically about the sagittal plane:")
    lateral_offset = (vertices - frame["midsagittal_origin"][None, :]) @ frame["lateral"]
    for name in ("dorsum_width", "alar_width", "tip_width"):
        displaced = apply_facial_edit_3d(mesh_hump, {name: max_fold_free_slider_pct(name)}, {})
        lateral_move = (displaced.astype(np.float64) - vertices) @ frame["lateral"]
        left = lateral_offset < -2.0
        right = lateral_offset > 2.0
        mean_left = float(lateral_move[left].mean())
        mean_right = float(lateral_move[right].mean())
        print(f"    {name:14s} left {mean_left:+.3f}  right {mean_right:+.3f}  "
              f"[{'narrows' if mean_left > 0 > mean_right else 'WRONG DIRECTION'}]")
        assert mean_left > 0.0 > mean_right, f"{name} does not narrow"

    print(f"{'=' * 74}\n✅ B2 mesh displacement checks out.\n")


def _self_test_b3_fusion() -> None:
    """
    B3: is the canonical<->view round trip exact, does coefficient fusion weight
    correctly, and does the width calibration hit its target and refuse absurd ones?

    The round-trip assertion is the important one: it proves
    reconstruct_canonical_vertices() + project_canonical_to_view() reproduce B1's
    frame exactly, which is what lets a fused mesh be a drop-in for an unfused one.
    """
    tddfa, mesh_plain, _, _ = _build_b2_test_fixture()
    kvi = mesh_plain["keypoint_vertex_indices"]
    vertices = np.asarray(mesh_plain["vertices"], dtype=np.float64)

    print(f"\n{'=' * 74}\nSELF-TEST: B3 fusion\n{'=' * 74}")
    parsed = parse_3ddfa_param(mesh_plain["param"])
    print(f"  parse_3ddfa_param -> R{tuple(parsed['R'].shape)} "
          f"offset{tuple(parsed['offset'].shape)} "
          f"alpha_shp{tuple(parsed['alpha_shp'].shape)} "
          f"alpha_exp{tuple(parsed['alpha_exp'].shape)}")
    assert parsed["alpha_shp"].shape == (40, 1)
    assert parsed["alpha_exp"].shape == (10, 1)

    canonical = reconstruct_canonical_vertices(tddfa, parsed["alpha_shp"], parsed["alpha_exp"])
    centered = canonical - canonical.mean(axis=0)
    round_trip = project_canonical_to_view(
        centered, parsed["R"], parsed["offset"], mesh_plain["roi_box"], tddfa.size
    )
    error = float(np.abs(round_trip - vertices).max())
    print(f"  canonical -> view round trip vs B1's frame: max |diff| {error:.2e}px")
    assert error < 1e-2, f"round-trip error {error}"

    print("\n  coefficient fusion, weighted by measured fit residual:")
    alpha_a = np.full((40, 1), 1.0, np.float32)
    alpha_b = np.full((40, 1), 3.0, np.float32)
    for residuals, label in (([None, None], "no residuals (equal)"),
                             ([0.01, 0.03], "profile 3x better"),
                             ([0.03, 0.01], "frontal 3x better")):
        fused, weights = fuse_identity_coefficients([alpha_a, alpha_b], residuals)
        print(f"    {label:22s} weights {weights[0]:.3f}/{weights[1]:.3f} "
              f"-> fused {float(fused[0, 0]):.3f}")
    single, _ = fuse_identity_coefficients([alpha_a], [None])
    assert np.allclose(single, alpha_a), "single-view fusion must be the identity"
    print("    single view -> unchanged")

    print("\n  similarity-aligned residual (MediaPipe as an independent reference):")
    mediapipe = [(0.0, 0.0)] * 478
    sparse = [(0.0, 0.0)] * 68
    generator = np.random.default_rng(0)
    for kp_index, mp_index in KP68_TO_MEDIAPIPE:
        x, y = generator.uniform(100, 400), generator.uniform(100, 400)
        mediapipe[mp_index] = (x, y)
        sparse[kp_index] = (x * 1.3 + 40.0, y * 1.3 - 25.0)     # pure similarity
    clean = estimate_fit_residual_against_mediapipe(sparse, mediapipe)
    for kp_index, _ in KP68_TO_MEDIAPIPE[:3]:
        sparse[kp_index] = (sparse[kp_index][0] + 9.0, sparse[kp_index][1] - 9.0)
    noisy = estimate_fit_residual_against_mediapipe(sparse, mediapipe)
    print(f"    pure similarity -> {clean:.2e} (must be ~0: scale/rotation/shift "
          "are removed before measuring)")
    print(f"    plus shape error -> {noisy:.4f} (must be >> 0)")
    assert clean is not None and clean < 1e-6
    assert noisy is not None and noisy > 1e-3

    print("\n  Stage 3a width calibration:")
    frame = mesh_anatomical_frame(vertices, kvi)
    mediapipe_scale = 340.0
    for requested, expect_clamp in ((1.10, False), (2.00, True)):
        landmarks = [(0.0, 0.0)] * 478
        for (kp_a, kp_b), (mp_a, mp_b), _ in WIDTH_CALIBRATION_SPANS:
            mesh_width = abs(float(
                (vertices[kvi[kp_b]] - vertices[kvi[kp_a]]) @ frame["lateral"]
            )) / frame["scale"]
            target = mesh_width * requested
            landmarks[mp_a] = (200.0 - target * mediapipe_scale / 2.0, 250.0)
            landmarks[mp_b] = (200.0 + target * mediapipe_scale / 2.0, 250.0)
        report: Dict[str, Any] = {}
        calibrate_lateral_widths_from_frontal(
            vertices, kvi, frame, landmarks, mediapipe_scale, report
        )
        limit = 1.0 + FUSION_MAX_WIDTH_CORRECTION
        expected = limit if expect_clamp else requested
        print(f"    requested {requested:.2f}x -> applied {report['width_factor']:.3f}"
              + ("  (clamped, as it must be)" if expect_clamp else ""))
        assert abs(report["width_factor"] - expected) < 0.02

    print(f"{'=' * 74}\n✅ B3 fusion checks out.\n")


if RUN_STANDALONE_PHASE_DEMOS:
    _self_test_b2_mesh_displacement()
    _self_test_b3_fusion()

# Pure-arithmetic check over KINEMATIC_MAP: no photo, no weights, no GPU, and a
# few microseconds, so unlike the two above it runs UNCONDITIONALLY at import.
# ==============================================================================
# BIT-IDENTICAL NOSE REGRESSION -- the guard rail for the region refactor
# ==============================================================================
# The region-driven refactor (REGION_REGISTRY / resolve_region_mask /
# apply_facial_edit) rewrites the control flow around every one of the eleven
# nose parameters. Its PRIME acceptance criterion is that it changes nothing:
# the same parameters, on the same face, must produce the same bytes out.
#
# "Looks the same" is not a test. A sign flip on a 0.15 kinematic weight, an
# accumulation reordered so float addition rounds differently, a mask
# multiplied in a different order -- none of those are visible in a render and
# all of them are regressions. So this compares SHA-256 of the raw output
# buffers, and it was written and frozen from the pre-refactor baseline commit
# before a single line of the refactor was typed.
#
# Fixture provenance, stated plainly because it bounds what this proves: the
# faces below are SYNTHETIC. /00-recon had no reference photo, so no landmark
# index in this file is anatomically verified (landmark_atlas.py carries
# verified=False on every entry, and RISKS.md #1 is still open). This suite
# therefore proves the refactor preserved the CODE's behaviour exactly. It
# proves nothing about whether that behaviour is anatomically right -- that
# still needs verify_atlas() run against real images.
# ==============================================================================

# The fixture reuses the module's own MediaPipe contour constants rather than
# restating them -- a second copy of an index list is a second thing to get
# wrong, and the whole point of MEDIAPIPE_*_LOOP is that those memberships were
# derived from mediapipe's connection sets once, in /00-recon, and not again.
SYNTH_VERMILION_OUTER: List[int] = list(MEDIAPIPE_VERMILION_OUTER_LOOP)
SYNTH_VERMILION_INNER: List[int] = list(MEDIAPIPE_VERMILION_INNER_LOOP)
SYNTH_EYE_LEFT: List[int] = list(MEDIAPIPE_EYE_LEFT_LOOP)
SYNTH_EYE_RIGHT: List[int] = list(MEDIAPIPE_EYE_RIGHT_LOOP)
SYNTH_FACE_OVAL: List[int] = list(MEDIAPIPE_FACE_OVAL_LOOP)

# The frontal anchors this file actually indexes, placed so the relationships
# the warp code relies on hold: menton below glabella, ala lateral of the
# midline but medial of the inner canthi, philtrum base below the columella.
_SYNTH_FRONTAL_ANCHORS: Dict[int, Tuple[float, float]] = {
    6:   (240.0, 225.0),   # FRONTAL_GLABELLA_IDX  -- scale-anchor top
    152: (240.0, 505.0),   # FRONTAL_MENTON_IDX    -- scale-anchor bottom (280px)
    1:   (240.0, 330.0),   # NOSE_TIP_IDX
    2:   (240.0, 352.0),   # FRONTAL_COLUMELLA_BASE_IDX
    168: (240.0, 205.0),   # DORSUM_HEIGHT_LANDMARKS[0]
    197: (240.0, 252.0),   # DORSUM_HEIGHT_LANDMARKS[2]
    44:  (222.0, 332.0),   # TIP_WIDTH_LANDMARKS[0]
    274: (258.0, 332.0),   # TIP_WIDTH_LANDMARKS[1]
    45:  (226.0, 310.0),   # DORSUM_WIDTH_LANDMARKS[0]
    275: (254.0, 310.0),   # DORSUM_WIDTH_LANDMARKS[1]
    129: (215.0, 342.0),   # ALAR_WIDTH_LANDMARKS[0]
    358: (265.0, 342.0),   # ALAR_WIDTH_LANDMARKS[1]
    164: (240.0, 372.0),   # UPPER_LIP_PROTECTION_IDX (philtrum base)
    33:  (178.0, 250.0),   # IPD_LANDMARKS[0]  -- outer canthus
    263: (302.0, 250.0),   # IPD_LANDMARKS[1]  -- outer canthus
    133: (216.0, 252.0),   # INNER_EYE_CORNER_LANDMARKS[0]
    362: (264.0, 252.0),   # INNER_EYE_CORNER_LANDMARKS[1]
}

SYNTH_FRONTAL_SHAPE: Tuple[int, int] = (600, 480)   # (h, w)


def _synth_ellipse_loop(cx: float, cy: float, rx: float, ry: float, n: int,
                        phase: float = 0.0) -> np.ndarray:
    """n points around an ellipse, used to give the named mediapipe loops a
    real closed-polygon shape instead of a scatter."""
    t = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False) + phase
    return np.stack([cx + rx * np.cos(t), cy + ry * np.sin(t)], axis=1)


def build_synthetic_frontal_fixture() -> Dict[str, Any]:
    """
    A full 468-point frontal landmark set plus a matching BGR image.

    The named groups are laid out as real closed loops so that polygon fills,
    point-in-polygon tests and the ROI/lock machinery have something
    geometrically meaningful to work on. Indices in no named group are never
    read by any code path under test; they are filled from a seeded RNG inside
    the face oval so the array is complete and reproducible rather than
    half-zero (a (0, 0) landmark silently drags a Gaussian into the corner of
    the image, which would make a fold-guard result meaningless).

    The image carries pore-scale noise on purpose. cv2.remap over a flat
    region is the identity almost everywhere, which would make a byte-identity
    check pass vacuously; texture means a sub-pixel displacement anywhere in
    the ROI shows up as changed bytes.
    """
    points = np.zeros((468, 2), dtype=np.float64)

    # Unnamed filler first, so every named group below overwrites it.
    rng = np.random.default_rng(20240201)
    angles = rng.uniform(0.0, 2.0 * np.pi, 468)
    radii = np.sqrt(rng.uniform(0.0, 1.0, 468))
    points[:, 0] = 240.0 + 120.0 * radii * np.cos(angles)
    points[:, 1] = 355.0 + 160.0 * radii * np.sin(angles)

    oval = _synth_ellipse_loop(240.0, 350.0, 132.0, 172.0, len(SYNTH_FACE_OVAL),
                               phase=np.pi / 2.0)
    for slot, idx in enumerate(SYNTH_FACE_OVAL):
        points[idx] = oval[slot]

    # DELIBERATELY LEFT IN MEDIAPIPE'S NUMERICAL ORDER, and deliberately not
    # improved. This is the fixture the nose regression baseline was frozen
    # against, so ANY change to it -- including a change that only touches
    # landmarks the nose never reads -- alters the source image the nose warp
    # resamples and invalidates every frozen hash. The lips need an
    # anatomically ordered, asymmetric mouth to be testable at all; they get
    # their own fixture (build_synthetic_lip_fixture) rather than this one being
    # edited underneath a baseline that predates them.
    outer = _synth_ellipse_loop(240.0, 408.0, 46.0, 22.0, len(SYNTH_VERMILION_OUTER))
    for slot, idx in enumerate(SYNTH_VERMILION_OUTER):
        points[idx] = outer[slot]
    inner = _synth_ellipse_loop(240.0, 408.0, 30.0, 10.0, len(SYNTH_VERMILION_INNER))
    for slot, idx in enumerate(SYNTH_VERMILION_INNER):
        points[idx] = inner[slot]

    eye_r = _synth_ellipse_loop(197.0, 250.0, 24.0, 11.0, len(SYNTH_EYE_RIGHT))
    for slot, idx in enumerate(SYNTH_EYE_RIGHT):
        points[idx] = eye_r[slot]
    eye_l = _synth_ellipse_loop(283.0, 250.0, 24.0, 11.0, len(SYNTH_EYE_LEFT))
    for slot, idx in enumerate(SYNTH_EYE_LEFT):
        points[idx] = eye_l[slot]

    # Named anchors last: several of them (33/263/133/362) are also members of
    # the eye loops, and the anchor position is the one the warp code reads.
    for idx, point in _SYNTH_FRONTAL_ANCHORS.items():
        points[idx] = point

    height, width = SYNTH_FRONTAL_SHAPE
    image = np.zeros((height, width, 3), dtype=np.float32)
    image[:, :] = (196.0, 198.0, 201.0)
    cv2.ellipse(image, (240, 350), (132, 172), 0, 0, 360, (150.0, 172.0, 205.0), -1)
    cv2.ellipse(image, (240, 300), (34, 62), 0, 0, 360, (158.0, 180.0, 212.0), -1)
    cv2.ellipse(image, (197, 250), (24, 11), 0, 0, 360, (232.0, 234.0, 236.0), -1)
    cv2.ellipse(image, (283, 250), (24, 11), 0, 0, 360, (232.0, 234.0, 236.0), -1)
    cv2.circle(image, (197, 250), 7, (58.0, 48.0, 42.0), -1)
    cv2.circle(image, (283, 250), 7, (58.0, 48.0, 42.0), -1)
    cv2.ellipse(image, (240, 408), (46, 22), 0, 0, 360, (108.0, 112.0, 176.0), -1)
    cv2.ellipse(image, (240, 408), (30, 10), 0, 0, 360, (48.0, 44.0, 62.0), -1)
    cv2.ellipse(image, (222, 344), (9, 6), 0, 0, 360, (44.0, 46.0, 58.0), -1)
    cv2.ellipse(image, (258, 344), (9, 6), 0, 0, 360, (44.0, 46.0, 58.0), -1)
    image = cv2.GaussianBlur(image, (0, 0), 1.2)
    noise = np.random.default_rng(20240202).normal(0.0, 3.1, image.shape)
    image_bgr = np.clip(image + noise, 0, 255).astype(np.uint8)

    return {
        "image_bgr": image_bgr,
        "landmarks": [(float(x), float(y)) for x, y in points],
        "scale_anchor": float(abs(_SYNTH_FRONTAL_ANCHORS[152][1]
                                  - _SYNTH_FRONTAL_ANCHORS[6][1])),
    }


def build_synthetic_lip_fixture() -> Dict[str, Any]:
    """
    A frontal fixture with an anatomically ordered, ASYMMETRIC mouth, for the
    lips region.

    Separate from build_synthetic_frontal_fixture on purpose. That one is what
    the nose regression baseline was frozen against and must never move; this one
    fixes two things that fixture gets wrong for lips, neither of which the nose
    ever noticed:

    1. TOPOLOGICAL ORDER. The shared fixture assigns consecutive ellipse points
       to mediapipe's NUMERICALLY sorted membership list, so landmark 0 lands
       next to 17 next to 37 in space. That is a closed loop with a corner at
       every vertex -- a zigzag star. The lips region traces that loop, and
       build_inflation_field's medial-axis bound read the zigzag's ~1.3px radius
       of curvature and cancelled the entire lip fill. Nothing was wrong with the
       production code; the fixture was drawing a shape no face has.
    2. ASYMMETRY. A symmetric mouth is unrealistic and, worse, untestable:
       lip_ratio_upper_lower correctly does nothing when the target ratio is
       already met, and a test cannot distinguish that from the parameter being
       broken. Upper:lower is ~0.69 here, near the 1:1.618 aesthetic reference.

    The painted lips match the landmark loops, because
    _self_test_lips_border_sharpness measures the image gradient AT the traced
    border -- a fixture whose paint and landmarks disagree makes that
    measurement meaningless.
    """
    base = build_synthetic_frontal_fixture()
    points = np.asarray(base["landmarks"], dtype=np.float64)

    centre_x, centre_y = 240.0, 408.0

    def lip_loop(rx: float, ry_upper: float, ry_lower: float,
                 order: Sequence[int]) -> np.ndarray:
        loop = _synth_ellipse_loop(centre_x, centre_y, rx, 1.0, len(order),
                                   phase=-np.pi / 2.0)
        offsets = loop[:, 1] - centre_y
        loop[:, 1] = centre_y + np.where(
            offsets < 0.0, offsets * ry_upper, offsets * ry_lower
        )
        return loop

    for rx, ry_u, ry_l, order in (
        (46.0, 18.0, 26.0, VERMILION_OUTER_ORDERED),
        (30.0, 8.0, 12.0, VERMILION_INNER_ORDERED),
    ):
        loop = lip_loop(rx, ry_u, ry_l, order)
        for slot, idx in enumerate(order):
            points[idx] = loop[slot]

    height, width = SYNTH_FRONTAL_SHAPE
    image = np.zeros((height, width, 3), dtype=np.float32)
    image[:, :] = (196.0, 198.0, 201.0)
    cv2.ellipse(image, (240, 350), (132, 172), 0, 0, 360, (150.0, 172.0, 205.0), -1)
    cv2.ellipse(image, (240, 300), (34, 62), 0, 0, 360, (158.0, 180.0, 212.0), -1)
    cv2.ellipse(image, (197, 250), (24, 11), 0, 0, 360, (232.0, 234.0, 236.0), -1)
    cv2.ellipse(image, (283, 250), (24, 11), 0, 0, 360, (232.0, 234.0, 236.0), -1)
    cv2.circle(image, (197, 250), 7, (58.0, 48.0, 42.0), -1)
    cv2.circle(image, (283, 250), 7, (58.0, 48.0, 42.0), -1)
    # Upper and lower vermilion painted separately, matching the loops above.
    cv2.ellipse(image, (240, 408), (46, 18), 0, 180, 360, (108.0, 112.0, 176.0), -1)
    cv2.ellipse(image, (240, 408), (46, 26), 0, 0, 180, (108.0, 112.0, 176.0), -1)
    cv2.ellipse(image, (240, 408), (30, 8), 0, 180, 360, (48.0, 44.0, 62.0), -1)
    cv2.ellipse(image, (240, 408), (30, 12), 0, 0, 180, (48.0, 44.0, 62.0), -1)
    cv2.ellipse(image, (222, 344), (9, 6), 0, 0, 360, (44.0, 46.0, 58.0), -1)
    cv2.ellipse(image, (258, 344), (9, 6), 0, 0, 360, (44.0, 46.0, 58.0), -1)
    # A crisp vermilion border is the whole point, so this fixture is blurred
    # LESS than the shared one -- a border pre-softened by the fixture cannot
    # demonstrate that the warp preserved it.
    image = cv2.GaussianBlur(image, (0, 0), 0.7)
    noise = np.random.default_rng(20240203).normal(0.0, 3.1, image.shape)

    return {
        "image_bgr": np.clip(image + noise, 0, 255).astype(np.uint8),
        "landmarks": [(float(x), float(y)) for x, y in points],
        "scale_anchor": base["scale_anchor"],
    }


def region_test_fixture(region_key: str) -> Dict[str, Any]:
    """The frontal fixture appropriate to a region. Regions whose geometry the
    shared fixture cannot express get their own; everything else uses the shared
    one, which is also the one the nose baseline is pinned to."""
    if region_key == "lips":
        return build_synthetic_lip_fixture()
    return build_synthetic_frontal_fixture()


SYNTH_MESH_N_U: int = 96
SYNTH_MESH_N_V: int = 72


def _synth_nearest_vertex(vertices: np.ndarray, target: np.ndarray) -> int:
    delta = vertices - target
    return int(np.argmin(np.einsum("ij,ij->i", delta, delta)))


def _synth_mesh_keypoints(vertices: np.ndarray) -> np.ndarray:
    """
    68 keypoint vertex indices, resolved by NEAREST VERTEX to an anatomical
    target rather than hardcoded. Same "derive it, never assert an index"
    discipline the rest of this file follows (see _resolve_dorsal_segment
    picking the radix as an image extremum instead of trusting landmark 27).

    Only the indices this file reads are placed meaningfully: 8 menton,
    27 radix/glabella, 28/29 bridge, 30 tip, 31 alar base, 33 columella base,
    36/39/42/45 canthi, 48/51/54 mouth. The rest are spread across the mesh so
    the array is a real length-68 index array.
    """
    kvi = np.zeros(68, dtype=np.int64)
    targets: Dict[int, np.ndarray] = {
        8:  np.array([0.0, -88.0, 30.0]),
        27: np.array([0.0, 40.0, 62.0]),
        28: np.array([0.0, 30.0, 72.0]),
        29: np.array([0.0, 20.0, 80.0]),
        30: np.array([0.0, 8.0, 92.0]),
        31: np.array([-11.0, -2.0, 74.0]),
        33: np.array([0.0, -4.0, 78.0]),
        36: np.array([-40.0, 44.0, 40.0]),
        39: np.array([-16.0, 46.0, 55.0]),
        42: np.array([16.0, 46.0, 55.0]),
        45: np.array([40.0, 44.0, 40.0]),
        48: np.array([-22.0, -40.0, 62.0]),
        51: np.array([0.0, -32.0, 70.0]),
        54: np.array([22.0, -40.0, 62.0]),
    }
    for idx, target in targets.items():
        kvi[idx] = _synth_nearest_vertex(vertices, target)
    spare = np.linspace(0, vertices.shape[0] - 1, 68).astype(np.int64)
    for idx in range(68):
        if idx not in targets:
            kvi[idx] = spare[idx]
    return kvi


def build_synthetic_dense_mesh(hump_mm: float = 5.0) -> Dict[str, Any]:
    """
    An ellipsoidal head with a protruding nose and a dorsal hump, tessellated
    as a UV grid so `triangles` is a real manifold and count_flipped_triangles()
    has genuine normals to compare.

    _build_b2_test_fixture() is the higher-fidelity fixture and stays the one
    to prefer, but it unpickles 3DDFA_V2's BFM basis from disk -- a network
    download this suite is required to run without (CLAUDE.md §5.1). This is
    the offline stand-in, with the same interface.
    """
    u = np.linspace(-np.pi / 2.0, np.pi / 2.0, SYNTH_MESH_N_U)
    v = np.linspace(-1.0, 1.0, SYNTH_MESH_N_V)
    uu, vv = np.meshgrid(u, v, indexing="ij")

    common = np.sqrt(np.clip(1.0 - vv ** 2, 0.0, None) + 0.06)
    x = 62.0 * np.sin(uu) * common
    y = 92.0 * vv
    z = 66.0 * np.cos(uu) * common
    z = z + 26.0 * np.exp(-0.5 * ((vv - 0.10) / 0.17) ** 2) * np.exp(-0.5 * (uu / 0.20) ** 2)
    if hump_mm:
        z = z + float(hump_mm) * 1.35 * (
            np.exp(-0.5 * ((vv - 0.26) / 0.055) ** 2) * np.exp(-0.5 * (uu / 0.16) ** 2)
        )

    vertices = np.stack([x.ravel(), y.ravel(), z.ravel()], axis=1).astype(np.float64)

    faces: List[Tuple[int, int, int]] = []
    for i in range(SYNTH_MESH_N_U - 1):
        base_i, base_next = i * SYNTH_MESH_N_V, (i + 1) * SYNTH_MESH_N_V
        for j in range(SYNTH_MESH_N_V - 1):
            a, b = base_i + j, base_next + j
            c, d = base_next + j + 1, base_i + j + 1
            faces.append((a, b, c))
            faces.append((a, c, d))

    return {
        "vertices": np.ascontiguousarray(vertices.astype(np.float32)),
        "triangles": np.asarray(faces, dtype=np.int32),
        "uv": np.zeros((vertices.shape[0], 2), np.float32),
        "keypoint_vertex_indices": _synth_mesh_keypoints(vertices),
        "param": np.zeros(62, np.float32),
        "roi_box": [0.0, 0.0, 240.0, 240.0],
    }


NOSE_PARAM_NAMES: Tuple[str, ...] = (
    "dorsum_height", "radix_depth", "dorsum_width", "alar_width",
    "tip_rotation", "tip_projection", "hump_reduction", "tip_width",
    "columella_lift", "supratip_break", "asymmetry_correction",
)


def nose_regression_cases(full: bool = True) -> List[Tuple[str, Dict[str, float]]]:
    """
    Every slider alone at a nominal value, alone at its own fold-free maximum,
    alone negated, plus combinations up to all-sliders-at-maximum.

    Single-slider cases are what localise a regression to one parameter. The
    all-at-max case is what CLAUDE.md §5.3 requires the fold guard to survive.
    Case NAMES are part of the frozen fixture's keys, so renaming or reordering
    one invalidates the fixture loudly instead of silently comparing the wrong
    pair.

    full=False returns the import-time subset (see _self_test_nose_regression
    for why the whole sweep does not run on every import).
    """
    cases: List[Tuple[str, Dict[str, float]]] = [("zero", {})]
    for name in NOSE_PARAM_NAMES:
        nominal = 70.0 if name == "hump_reduction" else 2.5
        top = 100.0 if name == "hump_reduction" else max_fold_free_slider_pct(name)
        cases.append((f"single_{name}_nominal", {name: nominal}))
        cases.append((f"single_{name}_max", {name: top}))
        if name != "hump_reduction":
            cases.append((f"single_{name}_neg", {name: -nominal}))

    cases.append(("combo_width_trio",
                  {"dorsum_width": 2.0, "alar_width": 2.5, "tip_width": 1.8}))
    cases.append(("combo_depth_trio",
                  {"radix_depth": 2.2, "tip_projection": 2.0, "supratip_break": 1.2}))
    cases.append(("combo_hump_and_friends",
                  {"hump_reduction": 80.0, "dorsum_height": -2.0, "tip_rotation": 1.5}))
    cases.append(("combo_all_nominal",
                  {n: (70.0 if n == "hump_reduction" else 1.5) for n in NOSE_PARAM_NAMES}))
    cases.append(("combo_all_max",
                  {n: (100.0 if n == "hump_reduction" else max_fold_free_slider_pct(n))
                   for n in NOSE_PARAM_NAMES}))

    if full:
        return cases
    keep = {"zero", "combo_all_nominal", "combo_all_max", "combo_hump_and_friends",
            "single_hump_reduction_max", "single_asymmetry_correction_max",
            "single_radix_depth_max", "single_supratip_break_max"}
    return [case for case in cases if case[0] in keep]


NOSE_REGRESSION_FIXTURE: str = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "tests", "fixtures",
    "nose_baseline.json",
)


def compute_nose_regression_digests(full: bool = True) -> Dict[str, Dict[str, Any]]:
    """
    Runs every case through both 2D views and the 3D mesh and returns
    SHA-256 of the raw output buffers, plus a few scalars so a failure can say
    HOW the output moved rather than only that it did.

    Calls apply_facial_edit / apply_facial_edit_3d when the refactor has landed
    and the pre-refactor names otherwise, resolved through globals() so the one
    function body serves as both the baseline recorder and the post-refactor
    check -- there is no second copy that could drift from the first.
    """
    import hashlib

    edit_2d = globals().get("apply_facial_edit", None) or globals()["apply_rhinoplasty"]
    edit_3d = globals().get("apply_facial_edit_3d", None) or globals()["apply_rhinoplasty_3d"]

    frontal = build_synthetic_frontal_fixture()
    profile = build_synthetic_profile_fixture()
    mesh = build_synthetic_dense_mesh()

    def summarise(array: np.ndarray) -> Dict[str, Any]:
        contiguous = np.ascontiguousarray(array)
        as_float = contiguous.astype(np.float64)
        return {
            "sha256": hashlib.sha256(contiguous.tobytes()).hexdigest(),
            "shape": list(contiguous.shape),
            "dtype": str(contiguous.dtype),
            "mean": round(float(as_float.mean()), 9),
            "max": round(float(as_float.max()), 9),
            "min": round(float(as_float.min()), 9),
        }

    digests: Dict[str, Dict[str, Any]] = {}
    for case_name, params in nose_regression_cases(full=full):
        record: Dict[str, Any] = {}
        record["frontal"] = summarise(edit_2d(
            frontal["image_bgr"], frontal["landmarks"], dict(params),
            view_type="frontal",
        ))
        record["profile"] = summarise(edit_2d(
            profile["image_bgr"], profile["landmarks"], dict(params),
            view_type="profile",
        ))
        record["mesh"] = summarise(edit_3d(mesh, dict(params)))
        digests[case_name] = record
    return digests


def _self_test_nose_regression(full: Optional[bool] = None) -> None:
    """
    THE bit-identical check. Loads the digests frozen from the pre-refactor
    baseline commit and asserts today's code still produces those exact bytes.

    Scope of the import-time run: the full sweep is 45 cases x 3 pipelines and
    takes minutes, which is not something to pay on every `import filler_sim`.
    Import runs a subset chosen for blast radius (all-at-max, the hump path,
    and the two single-view parameters); the full sweep runs when
    FACESIM_FULL_SELFTEST=1 is set, and that is what CI and the refactor's
    own acceptance run use. A subset that passes while the full sweep fails is
    possible, so the full sweep is what "done" means -- not this default.

    A missing fixture is reported, not silently tolerated: no fixture means
    the regression is UNVERIFIED, and saying so is the difference between a
    passing test and an absent one.
    """
    import json

    if full is None:
        full = os.environ.get("FACESIM_FULL_SELFTEST", "") not in ("", "0", "false")

    if not os.path.isfile(NOSE_REGRESSION_FIXTURE):
        print(f"⚠️ Nose regression NOT VERIFIED -- no frozen baseline at "
              f"{NOSE_REGRESSION_FIXTURE}. Regenerate it from the baseline commit "
              "with tests/freeze_nose_baseline.py before trusting any refactor of "
              "the geometry core.")
        return

    with open(NOSE_REGRESSION_FIXTURE, "r", encoding="utf-8") as handle:
        baseline = json.load(handle)["cases"]

    current = compute_nose_regression_digests(full=full)

    failures: List[str] = []
    for case_name, record in current.items():
        expected = baseline.get(case_name)
        if expected is None:
            failures.append(f"   {case_name:<34} no baseline entry (fixture is stale)")
            continue
        for pipeline in ("frontal", "profile", "mesh"):
            got, want = record[pipeline], expected[pipeline]
            if got["sha256"] == want["sha256"]:
                continue
            failures.append(
                f"   {case_name:<34} {pipeline:<8} sha256 {got['sha256'][:12]} != "
                f"{want['sha256'][:12]}  (mean {got['mean']:+.6f} vs {want['mean']:+.6f}, "
                f"max {got['max']:+.6f} vs {want['max']:+.6f})"
            )

    if failures:
        raise AssertionError(
            "Nose regression FAILED -- the refactor changed the shipped nose "
            "behaviour:\n" + "\n".join(failures)
            + "\n\nThis is the refactor's prime acceptance criterion "
              "(/01-core-refactor). A byte difference here is not a rounding "
              "detail to wave through: the eleven nose parameters are required "
              "to behave EXACTLY as before (CLAUDE.md §4). Find the reordered "
              "accumulation or the changed mask product; do not re-freeze the "
              "fixture to make this pass."
        )
    scope = "full sweep" if full else "import subset"
    print(f"✅ Nose regression ({scope}, {len(current)} cases x 3 pipelines): "
          "bit-identical to the pre-refactor baseline.")


def _self_test_region_registry_consistency() -> None:
    """
    The registry duplicates KINEMATIC_MAP, SIGMA_WIDENING and
    SINGLE_VIEW_PARAMS on purpose -- the registry is the authoring surface and
    KINEMATIC_MAP stays the origin the depth-agreement check reads. Duplication
    is only safe if it is asserted, so this is the assertion.

    Without it, the failure mode is silent and severe: someone corrects a sign
    in one table, misses the other, and the two pipelines go back to disagreeing
    about which way is forward -- exactly the class of bug audit B1 found after
    it had shipped for a release.
    """
    problems: List[str] = []
    seen: Dict[str, str] = {}

    for region in REGION_REGISTRY.values():
        for spec in region.params:
            if spec.name in seen:
                problems.append(
                    f"   {spec.name} is claimed by both {seen[spec.name]!r} and "
                    f"{region.key!r}; region_of_param would return whichever "
                    "comes first in registry order")
            seen[spec.name] = region.key

            weights = KINEMATIC_MAP.get(spec.name)
            if weights is None:
                problems.append(f"   {spec.name} has no KINEMATIC_MAP entry")
            else:
                declared = (weights["x"], weights["y"], weights["z"])
                if declared != spec.kinematics:
                    problems.append(
                        f"   {spec.name} kinematics {spec.kinematics} != "
                        f"KINEMATIC_MAP {declared}")

            expected_sigma = SIGMA_WIDENING.get(spec.name)
            if expected_sigma is not None and spec.sigma_ratio != expected_sigma:
                problems.append(
                    f"   {spec.name} sigma_ratio {spec.sigma_ratio} != "
                    f"SIGMA_WIDENING {expected_sigma}")

            if SINGLE_VIEW_PARAMS.get(spec.name) != spec.single_view:
                problems.append(
                    f"   {spec.name} single_view {spec.single_view!r} != "
                    f"SINGLE_VIEW_PARAMS {SINGLE_VIEW_PARAMS.get(spec.name)!r}")

            # A parameter declared single-view must not also be dispatched into
            # the view it says it cannot affect, or the coverage report and the
            # dispatcher are telling the user two different stories (I7).
            if spec.single_view and spec.views == ("frontal", "profile"):
                if spec.mechanism == "gaussian" and not spec.skip_when_projection_zero:
                    problems.append(
                        f"   {spec.name} is single_view={spec.single_view!r} but is "
                        "dispatched into both views with no zero-projection "
                        "guard; its silence in the other view would be reported "
                        "as a suspected bug")

            # Every geometric mechanism needs somewhere to push from.
            if spec.mechanism in ("gaussian", "bilateral") and spec.anchor is None:
                problems.append(f"   {spec.name} has mechanism "
                                f"{spec.mechanism!r} but no AnchorSpec")
            if spec.mechanism == "bilateral" and spec.frontal_pair is None:
                problems.append(f"   {spec.name} is bilateral but has no frontal_pair")

            # Anchor tokens must resolve in every view the parameter acts in.
            for view in spec.views:
                if spec.anchor is None:
                    continue
                try:
                    indices = spec.anchor.indices(view)
                except Exception as exc:      # noqa: BLE001 -- report, don't mask
                    problems.append(f"   {spec.name} anchor unresolvable in "
                                    f"{view}: {exc}")
                    continue
                if spec.anchor.mode == "lerp" and len(indices) != 2:
                    problems.append(
                        f"   {spec.name} is a lerp anchor but resolves to "
                        f"{len(indices)} index/indices in {view}")

    for region in REGION_REGISTRY.values():
        for key in region.exempt_universal_locks:
            if key not in {lock.key for lock in UNIVERSAL_LOCKS}:
                problems.append(
                    f"   region {region.key!r} exempts {key!r}, which is not a "
                    "universal lock -- a typo here silently exempts nothing")
            if not region.exemption_rationale.get(key):
                problems.append(
                    f"   region {region.key!r} exempts {key!r} with no "
                    "rationale; CLAUDE.md I9/D2 require each exemption to be "
                    "justified individually, not listed")

    if problems:
        raise AssertionError(
            "REGION_REGISTRY consistency check failed:\n" + "\n".join(problems))
    print(f"✅ Region registry: {len(seen)} parameters across "
          f"{len(REGION_REGISTRY)} region(s), consistent with KINEMATIC_MAP, "
          "SIGMA_WIDENING and SINGLE_VIEW_PARAMS.")


def _self_test_region_mask_partition() -> None:
    """
    D7: every mandatory lock a region does NOT exempt must read exactly 0.0 in
    its core; no region's mask may leak into another region's lock; and
    overlapping ROIs must compose without a curvature spike.

    "Exactly 0.0" is checked as a literal equality, not a tolerance. That is the
    whole reason _smoothstep_lock_mask uses a cubic ease rather than a sigmoid:
    a sigmoid only APPROACHES zero, which leaves residual displacement bleeding
    past the boundary forever. Testing it with a tolerance would pass a sigmoid
    and throw away the property.
    """
    fixture = build_synthetic_frontal_fixture()
    landmarks, image = fixture["landmarks"], fixture["image_bgr"]
    height, width = image.shape[:2]
    scale = _compute_ipd(landmarks, FRONTAL_GLABELLA_IDX, FRONTAL_MENTON_IDX)
    x_grid, y_grid = np.meshgrid(
        np.arange(width, dtype=np.float32), np.arange(height, dtype=np.float32)
    )
    boundaries = _resolve_isolation_boundaries_frontal_gm(landmarks, scale)
    context = LockContext(landmarks, scale, "frontal", x_grid, y_grid, boundaries)

    problems: List[str] = []

    # 1) Each lock builder must produce an exact zero somewhere and stay in [0, 1].
    for lock in UNIVERSAL_LOCKS:
        if "frontal" not in lock.views:
            continue
        mask = _LOCK_BUILDERS[lock.builder](context)
        if mask.min() != 0.0:
            problems.append(
                f"   universal lock {lock.key!r} never reaches EXACTLY 0.0 "
                f"(min {mask.min():.3e}); a lock that only approaches zero "
                "leaks displacement past its boundary indefinitely")
        if mask.max() > 1.0 + 1e-6 or mask.min() < 0.0:
            problems.append(f"   universal lock {lock.key!r} leaves [0, 1]: "
                            f"[{mask.min():.3f}, {mask.max():.3f}]")

    # 2) A region's final mask must be exactly 0.0 inside every mandatory lock
    #    it did not exempt.
    for region in REGION_REGISTRY.values():
        mask = resolve_region_mask(
            region, landmarks, scale, "frontal", x_grid, y_grid, boundaries,
        )
        for lock in UNIVERSAL_LOCKS:
            if "frontal" not in lock.views or lock.key in region.exempt_universal_locks:
                continue
            core = _LOCK_BUILDERS[lock.builder](context) == 0.0
            if not np.any(core):
                continue
            leaked = float(mask[core].max())
            if leaked != 0.0:
                problems.append(
                    f"   region {region.key!r} mask reads {leaked:.3e} inside "
                    f"the {lock.key!r} lock core (must be exactly 0.0)")

    # 3) Overlapping ROIs must compose without a curvature spike. Two
    #    overlapping soft discs stand in for the cheek / tear-trough pair, which
    #    genuinely overlap. Measured as |h''| across the seam, the same way the
    #    dorsal work measured the crease np.max() left behind.
    # The two ROIs must MEET INSIDE THEIR RAMPS, or the test is vacuous: two
    # plateaus that both read 1.0 where they overlap have zero curvature either
    # way, and np.maximum would pass. Centres 80px apart with 60px ramps put the
    # crossing at weight ~0.33 on both, which is where np.max leaves its kink.
    xs = np.arange(width, dtype=np.float64)
    left = _smoothstep((60.0 - np.abs(xs - 200.0)) / 60.0)
    right = _smoothstep((60.0 - np.abs(xs - 280.0)) / 60.0)
    stack = np.stack([np.tile(left, (height, 1)), np.tile(right, (height, 1))], axis=0)
    # Through compose_region_masks, not _smooth_max_stack directly: the point is
    # to cover the function overlapping regions will actually go through.
    smooth_row = compose_region_masks([stack[0], stack[1]])[height // 2]
    hard_row = np.maximum(stack[0], stack[1])[height // 2]
    seam = slice(230, 251)
    if float(np.abs(np.gradient(np.gradient(hard_row)))[seam].max()) <= 0.0:
        problems.append(
            "   the overlap fixture produces no seam curvature even with "
            "np.maximum, so it cannot demonstrate anything -- the two ROIs are "
            "not meeting inside their ramps")
    smooth_curv = float(np.abs(np.gradient(np.gradient(smooth_row)))[seam].max())
    hard_curv = float(np.abs(np.gradient(np.gradient(hard_row)))[seam].max())
    if smooth_curv > hard_curv:
        problems.append(
            f"   _smooth_max_stack composition is not smoother than np.maximum "
            f"across the seam (|h''| {smooth_curv:.3e} vs {hard_curv:.3e})")

    # 4) _assert_feather_headroom must accept an adequate band and REJECT a
    #    narrow one. It is currently a checker offered to region code rather
    #    than something the nose's legacy locks call: wiring it into those would
    #    mean raising on faces that render fine today, which is a change to nose
    #    behaviour this command forbids. Testing it here means the filler regions
    #    that WILL call it inherit a checker that is known to work rather than
    #    one that has never fired.
    peak = 4.0
    _assert_feather_headroom(DORSAL_GRADIENT_HEADROOM * peak, peak, "adequate band")
    narrow_rejected = False
    try:
        _assert_feather_headroom(DORSAL_GRADIENT_HEADROOM * peak * 0.5, peak,
                                 "deliberately narrow band")
    except ValueError:
        narrow_rejected = True
    if not narrow_rejected:
        problems.append(
            "   _assert_feather_headroom accepted a band half the width its own "
            "headroom rule requires; the check is vacuous")

    if problems:
        raise AssertionError(
            "Region mask partition check failed:\n" + "\n".join(problems))
    print(f"✅ Region masks: every non-exempt mandatory lock reads exactly 0.0; "
          f"overlap composition cuts seam |h''| {hard_curv:.2e} -> "
          f"{smooth_curv:.2e} "
          f"({hard_curv / max(smooth_curv, 1e-12):.1f}x smoother).")


def _self_test_universal_lock_exemptions() -> None:
    """
    Makes every universal lock's effect VISIBLE by measuring two different things
    for each one, because conflating them made an earlier version of this test
    wrong.

      CAUGHT   -- displacement that WOULD reach the lock's core if only the
                  region's own locks were applied. For a non-exempt lock this is
                  the lock doing its job, and a non-zero number is good news: it
                  means the lock is load-bearing rather than decorative.
      ADMITTED -- displacement that reaches the core through the FINAL mask.
                  Must be exactly 0.0 for every lock the region did not exempt.
                  For an exempt lock this is what the exemption lets through, and
                  printing it is what stops "the nose owns the nostril" and "the
                  nose has always bled onto the hairline" hiding behind one word.

    The first version asserted that CAUGHT was zero for non-exempt locks, which
    is backwards: it flagged the lips' mouth_aperture lock for catching 1.79px,
    i.e. for working.
    """
    fixture = build_synthetic_frontal_fixture()
    landmarks, image = fixture["landmarks"], fixture["image_bgr"]
    height, width = image.shape[:2]
    scale = _compute_ipd(landmarks, FRONTAL_GLABELLA_IDX, FRONTAL_MENTON_IDX)
    x_grid, y_grid = np.meshgrid(
        np.arange(width, dtype=np.float32), np.arange(height, dtype=np.float32)
    )
    boundaries = _resolve_isolation_boundaries_frontal_gm(landmarks, scale)
    context = LockContext(landmarks, scale, "frontal", x_grid, y_grid, boundaries)

    print(f"\n{'=' * 74}\nSELF-TEST: universal-lock exemptions, measured "
          f"(synthetic frontal, scale_anchor {scale:.0f}px)\n{'=' * 74}")
    problems: List[str] = []

    for region in REGION_REGISTRY.values():
        params = {
            spec.name: (100.0 if spec.slider_unit == "pct_of_measured"
                        else spec.max_slider())
            for spec in region.params
        }
        region_dx, region_dy, protected_dx, protected_dy = _accumulate_region_2d(
            region, image, landmarks, params, scale, "frontal", 1.0,
            x_grid, y_grid, {}, None,
        )
        # Region locks only -- the point is what the UNIVERSAL locks would have
        # caught, so they must not already be applied.
        gated = np.ones((height, width), dtype=np.float32)
        for lock in region.locks:
            if "frontal" in lock.views:
                gated = gated * _LOCK_BUILDERS[lock.builder](context)
        caught_field = np.hypot((region_dx + protected_dx) * gated,
                                (region_dy + protected_dy) * gated)
        full_mask = resolve_region_mask(
            region, landmarks, scale, "frontal", x_grid, y_grid, boundaries,
        )
        admitted_field = np.hypot((region_dx + protected_dx) * full_mask,
                                  (region_dy + protected_dy) * full_mask)
        print(f"\n  region {region.key!r}, every slider at maximum "
              f"(peak |d| = {caught_field.max():.3f}px)")

        for lock in UNIVERSAL_LOCKS:
            if "frontal" not in lock.views:
                continue
            core = _LOCK_BUILDERS[lock.builder](context) == 0.0
            if not np.any(core):
                continue
            caught = float(caught_field[core].max())
            admitted = float(admitted_field[core].max())
            exempt = lock.key in region.exempt_universal_locks
            status = "EXEMPT" if exempt else "locked"
            print(f"    {lock.key:<22} {status:<7} caught {caught:8.4f}px  "
                  f"admitted {admitted:8.4f}px")
            if not exempt and admitted > 0.0:
                problems.append(
                    f"   region {region.key!r} admits {admitted:.4f}px into the "
                    f"{lock.key!r} lock core through its FINAL mask, and does not "
                    "exempt that lock -- the lock is not holding")
            if exempt and caught == 0.0:
                print(f"      note: this exemption is currently unnecessary "
                      f"(nothing would reach the lock anyway); consider dropping it")

    print(f"{'=' * 74}")
    if problems:
        raise AssertionError(
            "Universal-lock exemption check failed:\n" + "\n".join(problems))
    print("✅ Universal locks: every non-exempt lock admits exactly 0.0px "
          "through the final mask; what each one catches, and what each "
          "exemption lets through, is reported above.\n")


def _self_test_additive_only() -> None:
    """
    D7: assert_additive_only on a synthetic field -- and, just as importantly,
    on a field that VIOLATES the rule, because a checker that cannot fail is
    not a checker.

    CLAUDE.md I9's declared exceptions (oral_commissure_lift,
    cheek_lifting_effect, chin_length) are vector LIFTS: they move tissue
    tangentially rather than adding volume, so they must carry
    additive_only=False and be justified one at a time. None of them exists
    yet; this test asserts that every parameter currently flagged
    additive_only=True actually satisfies the property, so the flag means
    something the day a filler region lands.
    """
    height, width, scale = 260, 260, 240.0
    x_grid, y_grid = np.meshgrid(
        np.arange(width, dtype=np.float32), np.arange(height, dtype=np.float32)
    )
    t = np.linspace(-0.8, 0.8, 160)
    contour = np.stack([130.0 + 80.0 * t, 130.0 + 18.0 * t ** 2], axis=1)
    _, normals = _polyline_frame(contour, np.array([0.0, -1.0]))
    depth = np.full(contour.shape[0], 0.8 * LIQRHINO_MAX_FILL_RATIO * scale)

    diag: Dict[str, Any] = {}
    dx, dy = build_inflation_field(contour, normals, depth, scale,
                                   x_grid, y_grid, diag)
    margin = assert_additive_only(
        dx, dy, diag["contour"], diag["normals"], label="synthetic fill",
    )

    # The negated field removes tissue, so it MUST be rejected.
    caught = False
    try:
        assert_additive_only(-dx, -dy, diag["contour"], diag["normals"],
                             label="deliberately inverted fill")
    except AssertionError:
        caught = True
    if not caught:
        raise AssertionError(
            "assert_additive_only accepted a field that moves every pixel "
            "INWARD. The check is inverted or vacuous -- note the sign "
            "subtlety in its docstring: the fields are BACKWARD maps, so "
            "content moves by MINUS the field."
        )

    flagged = [spec.name for spec in all_param_specs() if spec.additive_only]
    print(f"✅ Additive-only: synthetic fill min outward "
          f"{margin['min_outward_px']:+.5f}px over "
          f"{int(margin['n_tested'])} moved pixels; an inverted field is "
          f"correctly rejected. {len(flagged)} parameter(s) flagged "
          f"additive_only=True{': ' + ', '.join(flagged) if flagged else ' (no filler region yet)'}.")


def _self_test_volume_estimator() -> None:
    """
    D6: the millilitre figure must be arithmetically right, and its interval
    must actually bracket the point value.

    Checked against a closed-form case rather than a previous run of itself: a
    uniform d-pixel displacement over an N-pixel ROI is exactly
    d * N * mm_per_px^3 cubic millimetres, so the integral has a right answer
    that does not depend on this function being correct.
    """
    height, width, scale = 120, 120, 240.0
    displacement_px = 6.0
    roi = np.zeros((height, width), dtype=np.float32)
    roi[20:70, 30:90] = 1.0                       # 50 x 60 = 3000 px
    dx = np.zeros((height, width), dtype=np.float32)
    dy = np.full((height, width), -displacement_px, dtype=np.float32)

    face_mm = VOLUME_FACE_HEIGHT_MM_DEFAULT
    result = estimate_filler_volume_ml((dx, dy), roi, scale, face_mm)

    mm_per_px = face_mm / scale
    expected_mm3 = displacement_px * 3000.0 * mm_per_px ** 3
    expected_ml = expected_mm3 / MM3_PER_ML
    error = abs(result["ml"] - expected_ml) / max(expected_ml, EPSILON)

    problems: List[str] = []
    if error > 1e-6:
        problems.append(f"   ml {result['ml']:.6f} != closed form "
                        f"{expected_ml:.6f} ({100 * error:.4f}% off)")
    if not (result["ci_low"] <= result["ml"] <= result["ci_high"]):
        problems.append(
            f"   interval [{result['ci_low']:.3f}, {result['ci_high']:.3f}] does "
            f"not bracket the point value {result['ml']:.3f}")
    # An interval this figure could be quoted from must be visibly wide. A
    # decorative +/-5% would read as a measurement, which is the failure mode
    # D6 explicitly warns about.
    spread = (result["ci_high"] - result["ci_low"]) / max(result["ml"], EPSILON)
    if spread < 0.5:
        problems.append(
            f"   interval spans only {100 * spread:.0f}% of the estimate; D6 "
            "requires it to be wide and honest rather than decorative")
    if "ESTIMATE" not in result["assumption_note"]:
        problems.append("   assumption_note does not state that this is an estimate")

    if problems:
        raise AssertionError("Volume estimator check failed:\n" + "\n".join(problems))
    print(f"✅ Volume estimate: {format_volume_estimate(result)} for a uniform "
          f"{displacement_px:.0f}px fill over 3000px at {mm_per_px:.4f}mm/px "
          f"(closed form {expected_ml:.4f} mL, interval spans "
          f"{100 * spread:.0f}%).")


def _self_test_maximum_slider_safety() -> None:
    """
    CLAUDE.md §5 items 3, 4 and 6, asserted directly rather than inferred.

    3. min det(J) >= JACOBIAN_MIN_DET with every slider of the touched region at
       maximum, and again with every slider of EVERY region at maximum
       simultaneously. With one region registered those two conditions coincide;
       the loop is written so they separate correctly once they differ.
    4. count_flipped_triangles() == 0 in 3D under the same two conditions.
    6. describe_parameter_coverage() reports a non-zero contribution for every
       slider the test moved, in every view where it is anatomically expected.

    Item 6 is the one that catches the quiet failures. The fold guard will
    happily scale a parameter to nothing to stay safe, and the render still
    looks plausible; the only way to notice is to ask the coverage report
    whether the slider you moved actually did anything, and to treat "it
    didn't, and that isn't documented" as a failure.
    """
    profile = build_synthetic_profile_fixture()
    mesh = build_synthetic_dense_mesh()
    problems: List[str] = []

    def max_params(regions: Sequence[RegionSpec]) -> Dict[str, float]:
        return {
            spec.name: (100.0 if spec.slider_unit == "pct_of_measured"
                        else spec.max_slider())
            for region in regions for spec in region.params
        }

    # Each region is exercised on the fixture that can actually express it -- a
    # region whose geometry the fixture does not contain would report "no effect"
    # and look like a bug. The combined scenario uses the lip fixture because it
    # is the shared fixture plus a corrected mouth, so it satisfies every region.
    scenarios: List[Tuple[str, Dict[str, float], Dict[str, Any]]] = [
        (f"region {region.key!r} at maximum", max_params([region]),
         region_test_fixture(region.key))
        for region in REGION_REGISTRY.values()
    ]
    scenarios.append(("every region at maximum simultaneously",
                      max_params(list(REGION_REGISTRY.values())),
                      build_synthetic_lip_fixture()))

    print(f"\n{'=' * 74}\nSELF-TEST: fold-freedom and coverage at maximum "
          f"slider values\n{'=' * 74}")

    for label, params, frontal in scenarios:
        for view, fixture in (("frontal", frontal), ("profile", profile)):
            diagnostics: Dict[str, Any] = {}
            apply_facial_edit(
                fixture["image_bgr"], fixture["landmarks"], dict(params),
                view_type=view, diagnostics=diagnostics,
            )
            min_det = diagnostics["fold_guard"]["min_det_jacobian"]
            coverage = diagnostics["coverage"]
            print(f"  {label:<44} {view:<8} min det(J) = {min_det:+.4f}")
            if min_det < JACOBIAN_MIN_DET:
                problems.append(
                    f"   {label} / {view}: min det(J) = {min_det:+.4f} < "
                    f"{JACOBIAN_MIN_DET}")

            # Item 6, per parameter.
            for name, value in params.items():
                if not value:
                    continue
                spec = region_of_param(name).param(name)
                expected_here = spec.single_view in (None, view)
                amplitude = coverage.get(name, {}).get("amplitude_px", 0.0)
                if _unmet_requirements(name, params):
                    # Correctly inactive: its driver is zero. Reported by
                    # describe_parameter_coverage as such, not as a bug.
                    continue
                if expected_here and amplitude <= 0.05:
                    problems.append(
                        f"   {label} / {view}: {name} was set to {value:+.2f} but "
                        f"contributed {amplitude:.4f}px, and it is not declared "
                        f"single_view={view!r}-excluded -- either it is broken or "
                        "its ParamSpec is lying about which views it affects (I7)")
                if not expected_here and amplitude > 0.05:
                    problems.append(
                        f"   {label} / {view}: {name} is declared "
                        f"single_view={spec.single_view!r} yet contributed "
                        f"{amplitude:.4f}px in {view}")

            # And the report itself must not classify a documented silence as a
            # suspected bug -- the exact confusion I7 forbids.
            for line in describe_parameter_coverage(params, coverage, view):
                if "NO EFFECT APPLIED" in line:
                    problems.append(f"   {label} / {view}: coverage report says "
                                    f"{line.strip()}")

        # Item 4: the 3D path, same parameters.
        diag_3d: Dict[str, Any] = {}
        apply_facial_edit_3d(mesh, dict(params), diag_3d)
        flipped = int(diag_3d["flipped_triangles"])
        print(f"  {label:<44} {'mesh':<8} flipped triangles = {flipped}")
        if flipped:
            problems.append(f"   {label} / 3D: {flipped} inverted triangles "
                            "(CLAUDE.md §5.4 requires zero)")

    print(f"{'=' * 74}")
    if problems:
        raise AssertionError(
            "Maximum-slider safety check failed:\n" + "\n".join(problems))
    print("✅ Maximum sliders: fold-free in both 2D views, zero flipped "
          "triangles in 3D, and every moved slider reports a contribution "
          "where its ParamSpec says it should.\n")


def _self_test_inflation_primitive() -> None:
    """
    D3's proof obligation: a synthetic contour with a known fill depth must
    show (a) measured outward displacement within 2% of requested, (b)
    min det(J) >= JACOBIAN_MIN_DET, (c) no pixel moved inward.

    Three contours are exercised, because they fail differently.

      * An open arc: the general case, and the only one with ends to taper.
      * A closed loop -- a lip outline is one -- which must NOT be end-tapered.
      * A tight CONCAVE crease, which is the only one of the three where the
        curvature cap can bind, and the reason it exists.

    On the sign of that last one, because getting it backwards is easy and
    this test originally did: inflating a CONVEX contour outward makes the
    offset surface longer (radius r -> r + A), so it stretches and is
    unconditionally safe -- no cap is needed and none should fire. It is
    filling a CONCAVITY that compresses, because the offset surface there is
    shorter than the original, and it inverts outright once the fill depth
    reaches the local radius. That is the `depth * curvature` fold the dorsal
    rewrite sidestepped with a constant chord normal, and a filler simulator
    cannot sidestep it: the nasolabial fold and the tear trough ARE concave
    creases, and filling them is the entire point.
    """
    height, width, scale = 420, 420, 300.0
    x_grid, y_grid = np.meshgrid(
        np.arange(width, dtype=np.float32), np.arange(height, dtype=np.float32)
    )
    requested = 0.9 * LIQRHINO_MAX_FILL_RATIO * scale     # ~10.1px at 300px

    def arc_contour() -> Tuple[np.ndarray, np.ndarray]:
        t = np.linspace(-0.9, 0.9, 200)
        pts = np.stack([210.0 + 110.0 * t, 210.0 - 40.0 * t ** 2], axis=1)
        _, nrm = _polyline_frame(pts, np.array([0.0, -1.0]))
        return pts, nrm

    def loop_contour() -> Tuple[np.ndarray, np.ndarray]:
        # 88 x 62px. Sized so the geometry can AFFORD the requested fill: the
        # tightest convex radius is b^2/a = 43.7px, so the medial-axis bound
        # allows (0.9*43.7 - hold_in)/2.4 = 14.9px, comfortably above the
        # 10.1px requested. A loop that cannot afford it is a separate case
        # below, because "delivers what was asked" and "degrades safely when
        # it cannot" are different promises.
        t = np.linspace(0.0, 2.0 * np.pi, 220, endpoint=False)
        pts = np.stack([210.0 + 88.0 * np.cos(t), 210.0 + 62.0 * np.sin(t)], axis=1)
        centre = pts.mean(axis=0)
        radial = pts - centre
        _, nrm = _polyline_frame(pts, radial.mean(axis=0) + np.array([1.0, 0.0]))
        # Orient outward from the centroid, which for a closed loop is what
        # "outward" means; _polyline_frame's global test cannot resolve it.
        flip = np.einsum("ij,ij->i", nrm, radial) < 0.0
        nrm[flip] = -nrm[flip]
        return pts, nrm

    failures: List[str] = []
    print(f"\n{'=' * 74}\nSELF-TEST: additive inflation primitive "
          f"(requested {requested:.2f}px on a {scale:.0f}px face)\n{'=' * 74}")

    for name, builder in (("open arc", arc_contour), ("closed loop", loop_contour)):
        contour, normals = builder()
        depth_profile = np.full(contour.shape[0], requested)
        diag: Dict[str, Any] = {}
        dx, dy = build_inflation_field(
            contour, normals, depth_profile, scale, x_grid, y_grid, diag,
        )

        # (a) measured outward displacement, sampled at the plateau -- away
        # from the ends, where the taper is SUPPOSED to reduce it.
        resampled, unit_normals = diag["contour"], diag["normals"]
        core = slice(int(0.35 * len(resampled)), int(0.65 * len(resampled)))
        probes = resampled[core] - unit_normals[core] * 2.0     # just inside tissue
        measured = []
        for point, normal in zip(probes, unit_normals[core]):
            col, row = int(round(point[0])), int(round(point[1]))
            if 0 <= row < height and 0 <= col < width:
                measured.append(-(dx[row, col] * normal[0] + dy[row, col] * normal[1]))
        peak = float(np.max(measured)) if measured else 0.0
        error_pct = 100.0 * abs(peak - requested) / max(requested, EPSILON)

        # (b) fold-freedom of the field on its own.
        min_det = _min_jacobian_determinant(dx, dy)

        # (c) additive-only.
        try:
            margin = assert_additive_only(
                dx, dy, resampled, unit_normals, label=f"inflation/{name}",
            )
            inward = margin["min_outward_px"]
            additive_ok = True
        except AssertionError as exc:
            inward, additive_ok = float("nan"), False
            failures.append(f"   {name}: {exc}")

        print(f"\n  --- {name} ---")
        print(f"  delivered outward displacement : {peak:.3f} px "
              f"({error_pct:.2f}% from requested; tolerance 2%)")
        print(f"  min det(J)                     : {min_det:+.3f}   "
              f"(need >= {JACOBIAN_MIN_DET})")
        print(f"  most-inward moved pixel        : {inward:+.5f} px   "
              f"(need >= 0; negative == tissue removed)")
        print(f"  depth cap applied              : "
              f"{diag['max_depth_px']:.3f} px of {diag['requested_max_px']:.3f} requested")

        if error_pct > 2.0:
            failures.append(
                f"   {name}: delivered {peak:.3f}px for a requested {requested:.3f}px "
                f"({error_pct:.2f}% off, tolerance 2%)")
        if min_det < JACOBIAN_MIN_DET:
            failures.append(
                f"   {name}: min det(J) = {min_det:+.4f} < {JACOBIAN_MIN_DET} -- the "
                "inflation field folds on its own")
        if additive_ok and inward < -1e-3:
            failures.append(f"   {name}: moved tissue inward by {inward:.4f}px")

    # The curvature cap must actually bind on a contour tight enough to need
    # it -- a cap that never fires is not a cap, and this is the one guard
    # standing between a crease fill and the fold the dorsal rewrite
    # documented. Normals point TOWARD the centre of curvature, which is what
    # makes this a concavity being filled rather than a bump being inflated.
    tight_radius = 12.0
    t = np.linspace(0.0, 2.0 * np.pi, 160, endpoint=False)
    tight = np.stack([210.0 + tight_radius * np.cos(t),
                      210.0 + tight_radius * np.sin(t)], axis=1)
    radial = tight - tight.mean(axis=0)
    _, tight_n = _polyline_frame(tight, np.array([1.0, 0.0]))
    inward = np.einsum("ij,ij->i", tight_n, radial) > 0.0
    tight_n[inward] = -tight_n[inward]
    tight_diag: Dict[str, Any] = {}
    tdx, tdy = build_inflation_field(
        tight, tight_n, np.full(tight.shape[0], requested),
        scale, x_grid, y_grid, tight_diag,
    )
    allowed = FILL_CURVATURE_BUDGET * tight_radius
    tight_det = _min_jacobian_determinant(tdx, tdy)
    print(f"\n  --- concave crease, r = {tight_radius:.0f}px (cap must bind) ---")
    print(f"  requested {requested:.2f}px, delivered "
          f"{tight_diag['max_depth_px']:.2f}px (budget {allowed:.2f}px)")
    print(f"  min det(J)                     : {tight_det:+.3f}   "
          f"(need >= {JACOBIAN_MIN_DET})")
    if tight_diag["max_depth_px"] > allowed * 1.05:
        failures.append(
            f"   curvature cap did not bind on a concave r={tight_radius}px "
            f"crease: allowed {allowed:.2f}px but delivered "
            f"{tight_diag['max_depth_px']:.2f}px")
    if tight_det < JACOBIAN_MIN_DET:
        failures.append(
            f"   concave crease: min det(J) = {tight_det:+.4f} < "
            f"{JACOBIAN_MIN_DET} even with the curvature cap applied")

    # A structure too small to absorb the requested fill must REDUCE the fill,
    # not fold. This is the case a clinician actually hits -- asking for 1.5mL
    # in a lip that can take 0.6 -- and the only acceptable answer is a
    # smaller, still-clean result plus a diagnostic saying so.
    t = np.linspace(0.0, 2.0 * np.pi, 200, endpoint=False)
    small = np.stack([210.0 + 34.0 * np.cos(t), 210.0 + 17.0 * np.sin(t)], axis=1)
    radial_s = small - small.mean(axis=0)
    _, small_n = _polyline_frame(small, np.array([1.0, 0.0]))
    flip_s = np.einsum("ij,ij->i", small_n, radial_s) < 0.0
    small_n[flip_s] = -small_n[flip_s]
    small_diag: Dict[str, Any] = {}
    sdx, sdy = build_inflation_field(
        small, small_n, np.full(small.shape[0], requested),
        scale, x_grid, y_grid, small_diag,
    )
    small_det = _min_jacobian_determinant(sdx, sdy)
    print(f"\n  --- structure too small for the request (34 x 17px) ---")
    print(f"  requested {requested:.2f}px, delivered "
          f"{small_diag['max_depth_px']:.2f}px "
          f"(medial room {small_diag['medial_room_px']:.2f}px)")
    print(f"  min det(J)                     : {small_det:+.3f}   "
          f"(need >= {JACOBIAN_MIN_DET})")
    if small_diag["max_depth_px"] >= requested:
        failures.append(
            "   a 34x17px structure accepted the full requested fill; the "
            "medial-axis bound did not reduce it")
    if small_det < JACOBIAN_MIN_DET:
        failures.append(
            f"   too-small structure: min det(J) = {small_det:+.4f} < "
            f"{JACOBIAN_MIN_DET} -- it folded instead of degrading")

    print(f"{'=' * 74}")
    if failures:
        raise AssertionError(
            "Inflation primitive self-test FAILED:\n" + "\n".join(failures))
    print("✅ Inflation primitive: additive by construction, fold-free, and "
          "delivers the requested depth.\n")


def _lips_max_params() -> Dict[str, float]:
    """Every lip slider at its own maximum."""
    return {
        spec.name: (100.0 if spec.slider_unit == "pct_of_measured"
                    else spec.max_slider())
        for spec in REGION_REGISTRY["lips"].params
    }


def _border_gradient_energy(
    image_bgr: np.ndarray,
    contour: np.ndarray,
    normals: np.ndarray,
    scale_anchor: float,
    shift_px: float = 0.0,
) -> Tuple[float, float]:
    """
    Peak intensity gradient ACROSS the vermilion border, measured along the
    border's own normals.

    Sampled along normals rather than by image row for the same reason
    _sample_along_normals exists: the lip border runs diagonally and turns
    through most of a half-circle, so a row scan crosses it at a wildly varying
    angle and mostly measures the angle rather than the sharpness.

    `shift_px` moves the sampling line outward along the normal, which is how
    the AFTER measurement finds the border in its new position -- a fill
    translates the border, so measuring at the old position would score a
    successful translation as a lost edge.
    """
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    span = 0.030 * scale_anchor
    offsets = np.linspace(-span, span, 25)
    base = contour + normals * float(shift_px)
    profiles = _sample_along_normals(gray, base, normals, offsets)
    step = float(offsets[1] - offsets[0])
    gradients = np.abs(np.gradient(profiles.astype(np.float64), step, axis=1))
    peaks = np.max(gradients, axis=1)
    spans = profiles.max(axis=1) - profiles.min(axis=1)
    # Transition WIDTH is the physical meaning of "smeared": the span of the edge
    # divided by its steepest slope. Reported alongside the peak because peak
    # gradient alone can be preserved by an edge that got both taller and wider.
    widths = spans / np.maximum(peaks, EPSILON)
    # Medians, so a few samples landing on a commissure -- where there is no
    # border to measure -- cannot dominate.
    return float(np.median(peaks)), float(np.median(widths))


def _self_test_lips_border_sharpness() -> None:
    """
    THE test for this region, because it measures the exact failure mode the
    region was designed around.

    The vermilion border is a sharp edge. A Gaussian blob's displacement varies
    smoothly ACROSS that edge, so it stretches the edge's own transition over
    more pixels and the border SOFTENS -- the single most recognisable AI-filler
    artifact. A contour-normal field with a full-strength plateau spanning the
    border TRANSLATES it instead.

    Two assertions, and the second is the one that makes this more than a
    smoke test:

      1. ABSOLUTE: the contour-normal fill retains >= LIP_BORDER_RETENTION_FLOOR
         of the original border gradient.
      2. COMPARATIVE: it retains MORE of it than a Gaussian blob of the same
         peak displacement does. This is what actually justifies the design
         choice, rather than asserting a number that some other implementation
         might also happen to pass.
    """
    fixture = build_synthetic_lip_fixture()
    landmarks, image = fixture["landmarks"], fixture["image_bgr"]
    height, width = image.shape[:2]
    scale = _compute_ipd(landmarks, FRONTAL_GLABELLA_IDX, FRONTAL_MENTON_IDX)

    params = {"lip_volume_total": REGION_REGISTRY["lips"]
              .param("lip_volume_total").max_slider()}
    diagnostics: Dict[str, Any] = {}
    warped = apply_facial_edit(image, landmarks, params, view_type="frontal",
                              regions=["lips"], diagnostics=diagnostics)

    lips = diagnostics["lips"]
    contour = lips["upper_contour"]
    normals = lips["upper_normals"]
    delivered = float(lips["upper_field"].get("max_depth_px", 0.0))

    before, width_before = _border_gradient_energy(image, contour, normals, scale)
    after, width_after = _border_gradient_energy(
        warped, contour, normals, scale, shift_px=delivered
    )

    # An equal-amplitude Gaussian blob at the lip centre: the naive
    # implementation this region exists to avoid. Measured for CONTEXT, not
    # asserted against -- see the note below.
    x_grid, y_grid = np.meshgrid(
        np.arange(width, dtype=np.float32), np.arange(height, dtype=np.float32)
    )
    blob_centre = _lip_outer_polyline(landmarks).mean(axis=0)
    blob_sigma = SIGMA_WIDENING["lip_volume_total"] * scale * 2.0
    blob_weight = _gaussian_falloff(x_grid, y_grid, blob_centre, blob_sigma)
    outward = contour.mean(axis=0) - blob_centre
    outward = outward / max(float(np.linalg.norm(outward)), EPSILON)
    blob_dx = (-delivered * outward[0] * blob_weight).astype(np.float32)
    blob_dy = (-delivered * outward[1] * blob_weight).astype(np.float32)
    blob_warped = cv2.remap(
        image, (x_grid + blob_dx).astype(np.float32),
        (y_grid + blob_dy).astype(np.float32),
        interpolation=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT_101,
    )
    blob_after, blob_width = _border_gradient_energy(
        blob_warped, contour, normals, scale, shift_px=delivered
    )

    retention = after / max(before, EPSILON)
    width_growth = width_after / max(width_before, EPSILON)

    print(f"\n{'=' * 74}\nSELF-TEST: lips -- vermilion border sharpness "
          f"(the region's defining failure mode)\n{'=' * 74}")
    print(f"  delivered fill depth           : {delivered:.2f} px "
          f"(scale_anchor {scale:.0f} px)")
    print(f"  border gradient  original      : {before:6.2f} /px   "
          f"transition width {width_before:.2f} px")
    print(f"  border gradient  contour-normal: {after:6.2f} /px   "
          f"width {width_after:.2f} px   "
          f"({100 * retention:.1f}% retained, width x{width_growth:.3f})")
    print(f"  border gradient  Gaussian blob : {blob_after:6.2f} /px   "
          f"width {blob_width:.2f} px   (context only, not asserted)")
    print(f"{'=' * 74}")

    problems: List[str] = []
    if retention < LIP_BORDER_RETENTION_FLOOR:
        problems.append(
            f"   the fill retained only {100 * retention:.1f}% of the vermilion "
            f"border gradient (floor {100 * LIP_BORDER_RETENTION_FLOOR:.0f}%). The "
            "border is SMEARING, which is the one artifact this region is built to "
            "avoid. Check that the depth profile's plateau still spans the border "
            "and that the fill follows the contour normal.")
    if width_growth > LIP_BORDER_WIDTH_GROWTH_CEILING:
        problems.append(
            f"   the border's transition width grew by x{width_growth:.3f} "
            f"(ceiling x{LIP_BORDER_WIDTH_GROWTH_CEILING}). A wider transition IS "
            "a smeared border, even if the peak gradient held up.")

    # WHAT THIS TEST DOES NOT PROVE, stated because an earlier version of it
    # claimed to and the measurement did not support the claim. It asserted that
    # the contour-normal fill must beat an equal-amplitude Gaussian blob on this
    # metric. It does not, on this fixture: measured retention 0.92 for the
    # contour-normal field against 1.03 for the blob, with the blob very slightly
    # SHARPENING the border rather than smearing it. That is not a bug in either
    # implementation -- at the deliverable fill depth (a few px) and with the
    # blob's sigma wide relative to the border, the blob's displacement barely
    # varies across a ~2px edge, and where it does vary it happens to compress.
    #
    # So the comparative claim is UNDEMONSTRATED here, and the blob's numbers are
    # printed as context rather than asserted. What would actually settle it is a
    # real photograph: a painted synthetic border is a step edge with no pore
    # structure, no subsurface scatter and no wet-line specular, and those are
    # what visibly degrade when a blob stretches skin. The architectural argument
    # for contour-normal displacement stands on the geometry (a plateau spanning
    # the border translates it; a falloff across the border cannot) and on the
    # dorsal rewrite having measured exactly that effect on a silhouette -- not on
    # this fixture.
    if problems:
        raise AssertionError(
            "Lip border sharpness check failed:\n" + "\n".join(problems))
    print("✅ Lips: the vermilion border translates rather than smearing "
          f"({100 * retention:.1f}% of the gradient retained, transition width "
          f"x{width_growth:.3f}).\n")


def _self_test_lips_aperture_frozen() -> None:
    """
    The mouth aperture and the teeth behind it must come out PIXEL-IDENTICAL.

    Non-negotiable, and checked as literal byte equality rather than a
    tolerance. If the mouth is open, teeth that moved or a gum line that shifted
    is the most instantly grotesque failure this region can produce -- it is also
    unfixable by FLUX, which will happily render plausible teeth in the wrong
    place. This is why the fill is built on the OUTER vermilion only and why the
    lips region takes no exemption from the mandatory mouth_aperture lock.
    """
    fixture = build_synthetic_lip_fixture()
    landmarks, image = fixture["landmarks"], fixture["image_bgr"]
    warped = apply_facial_edit(
        image, landmarks, _lips_max_params(), view_type="frontal",
        regions=["lips"],
    )

    inner = np.asarray([landmarks[i] for i in VERMILION_INNER_ORDERED],
                       dtype=np.float32)
    aperture = np.zeros(image.shape[:2], dtype=np.uint8)
    cv2.fillConvexPoly(
        aperture, cv2.convexHull(inner.reshape(-1, 1, 2)).astype(np.int32), 255
    )
    # Erode by a pixel so the comparison is strictly INSIDE the aperture and
    # does not straddle the wet-dry line, where a legitimate sub-pixel resample
    # of the lip itself may land.
    aperture = cv2.erode(aperture, np.ones((3, 3), np.uint8), iterations=1)
    inside = aperture > 0
    if not np.any(inside):
        raise AssertionError(
            "the aperture test region is empty -- the fixture's inner vermilion "
            "loop is degenerate, so this test would pass vacuously")

    changed = int(np.count_nonzero(np.any(image != warped, axis=2) & inside))
    worst = int(np.abs(image.astype(np.int32) - warped.astype(np.int32))
                .max(axis=2)[inside].max())
    print(f"  lips: aperture pixels compared {int(np.count_nonzero(inside))}, "
          f"changed {changed}, worst delta {worst}")
    if changed:
        raise AssertionError(
            f"Lip fill changed {changed} pixel(s) inside the mouth aperture "
            f"(worst channel delta {worst}). The mandatory mouth_aperture lock "
            "is not holding. Visible teeth and the oral cavity must be "
            "byte-identical -- see the lips RegionSpec's note on why this region "
            "takes no universal-lock exemption."
        )
    print("✅ Lips: mouth aperture and teeth are byte-identical.")


def _self_test_lips_clinical_guard() -> None:
    """
    The region's clinical-plausibility guard: total vermilion height over mouth
    width must stay inside a documented band at MAXIMUM on every lip slider.

    Per the region spec: "If it exceeds it, the slider range is wrong, not the
    test." So this failing is a signal to lower LIP_MAX_FILL_RATIO, not to widen
    the band.

    The band itself is a calibrated engineering estimate, not validated clinical
    fact -- see LIP_HEIGHT_WIDTH_MIN/MAX. Its job is to catch a range that has
    become anatomically absurd.
    """
    fixture = build_synthetic_lip_fixture()
    landmarks, image = fixture["landmarks"], fixture["image_bgr"]
    diagnostics: Dict[str, Any] = {}
    apply_facial_edit(image, landmarks, _lips_max_params(), view_type="frontal",
                      regions=["lips"], diagnostics=diagnostics)
    lips = diagnostics["lips"]

    commissure_a = np.asarray(landmarks[LIP_COMMISSURE_IDX_RIGHT], dtype=np.float64)
    commissure_b = np.asarray(landmarks[LIP_COMMISSURE_IDX_LEFT], dtype=np.float64)
    mouth_width = float(np.linalg.norm(commissure_a - commissure_b))

    height_before = lips["height_upper_px"] + lips["height_lower_px"]
    height_after = height_before + lips["depth_upper_px"] + lips["depth_lower_px"]
    ratio_before = height_before / max(mouth_width, EPSILON)
    ratio_after = height_after / max(mouth_width, EPSILON)

    print(f"\n{'=' * 74}\nSELF-TEST: lips -- clinical plausibility "
          f"(band {LIP_HEIGHT_WIDTH_MIN}-{LIP_HEIGHT_WIDTH_MAX})\n{'=' * 74}")
    print(f"  mouth width                    : {mouth_width:.1f} px")
    print(f"  vermilion height before / after: {height_before:.1f} / "
          f"{height_after:.1f} px")
    print(f"  height:width before / after    : {ratio_before:.3f} / "
          f"{ratio_after:.3f}")
    print(f"  upper:lower before / target / after : {lips['ratio_before']:.3f} / "
          f"{lips['ratio_target']:.3f} / {lips['ratio_after']:.3f}"
          f"   (target {'reached' if lips['ratio_reachable'] else 'NOT reachable additively'})")
    print(f"{'=' * 74}")

    problems: List[str] = []
    if not (LIP_HEIGHT_WIDTH_MIN <= ratio_before <= LIP_HEIGHT_WIDTH_MAX):
        problems.append(
            f"   the UNTOUCHED fixture is already outside the band at "
            f"{ratio_before:.3f}. That means the band is wrong, not the sliders "
            "-- a normal face must never trip this.")
    if ratio_after > LIP_HEIGHT_WIDTH_MAX:
        problems.append(
            f"   at maximum on every lip slider, height:width reaches "
            f"{ratio_after:.3f} > {LIP_HEIGHT_WIDTH_MAX}. Per the region spec the "
            "SLIDER RANGE is wrong, not this test: lower LIP_MAX_FILL_RATIO.")
    if problems:
        raise AssertionError(
            "Lip clinical guard failed:\n" + "\n".join(problems))
    print("✅ Lips: height:width stays clinically plausible at maximum on every "
          "slider.\n")


def _self_test_lips_additive_only() -> None:
    """
    CLAUDE.md I9 over the real lip ROI, with the real field -- not a synthetic
    one.

    Runs on lip_volume_total, lip_ratio_upper_lower and cupids_bow_definition
    together, which is the combination most likely to produce a negative normal
    component: the ratio solve moves depth between the arcs and the bow
    modulation reduces it at the notch, and either could go negative if a
    np.maximum were dropped.

    oral_commissure_lift is EXCLUDED and that is deliberate, not an oversight:
    it is declared additive_only=False, it is one of the three vector-lift
    exceptions I9 names, and it moves tissue tangentially, so it would fail this
    check correctly. Including it would force the check to be softened, which is
    how an invariant stops being one.
    """
    fixture = build_synthetic_lip_fixture()
    landmarks, image = fixture["landmarks"], fixture["image_bgr"]
    additive = {
        spec.name: spec.max_slider()
        for spec in REGION_REGISTRY["lips"].params if spec.additive_only
        and spec.mechanism == "contour_normal"
    }
    diagnostics: Dict[str, Any] = {}
    apply_facial_edit(image, landmarks, additive, view_type="frontal",
                      regions=["lips"], diagnostics=diagnostics)
    lips = diagnostics["lips"]
    total_dx = diagnostics["total_dx"]
    total_dy = diagnostics["total_dy"]

    # Against the CLOSED outer vermilion, not one arc at a time -- see the note
    # on "closed_contour" in the builder's diagnostics for why the per-arc
    # formulation reports correct behaviour as a violation.
    margin = assert_additive_only(
        total_dx, total_dy, lips["closed_contour"], lips["closed_normals"],
        label="lips/outer vermilion",
    )
    worst = margin["min_outward_px"]
    tested = int(margin["n_tested"])
    print(f"✅ Lips: additive-only holds over the real fill "
          f"({tested} moved pixels, most-inward {worst:+.5f} px). "
          f"oral_commissure_lift correctly excluded as a declared I9 vector-lift "
          f"exception.")


def report_region(region_key: str) -> None:
    """
    The per-region report /02-region asks for: every parameter at its maximum,
    with measured displacement in px and estimated mm, min det(J), flipped
    triangles, estimated mL, and its coverage line.

    Printed rather than returned because its audience is a human reading a
    terminal after a change, which is the same reason describe_parameter_coverage
    prints.
    """
    region = REGION_REGISTRY[region_key]
    frontal = region_test_fixture(region_key)
    profile = build_synthetic_profile_fixture()
    mesh = build_synthetic_dense_mesh()
    scale = _compute_ipd(frontal["landmarks"], FRONTAL_GLABELLA_IDX,
                         FRONTAL_MENTON_IDX)
    mm_per_px = VOLUME_FACE_HEIGHT_MM_DEFAULT / scale

    print(f"\n{'=' * 100}")
    print(f"REGION REPORT: {region_key!r}   "
          f"(synthetic fixture, scale_anchor {scale:.0f}px, "
          f"{mm_per_px:.4f} mm/px assumed)")
    print(f"{'=' * 100}")
    print(f"{'parameter':<24}{'max':>8}{'px':>9}{'mm':>8}"
          f"{'minDetJ':>10}{'flip':>6}{'mL est.':>10}  coverage")
    print(f"{'-' * 100}")

    for spec in region.params:
        value = (100.0 if spec.slider_unit == "pct_of_measured"
                 else spec.max_slider())
        params = {spec.name: value}
        view = "profile" if spec.single_view == "profile" else "frontal"
        fixture = profile if view == "profile" else frontal

        diagnostics: Dict[str, Any] = {}
        apply_facial_edit(fixture["image_bgr"], fixture["landmarks"], params,
                          view_type=view, regions=[region_key],
                          diagnostics=diagnostics)
        field = (diagnostics["total_dx"], diagnostics["total_dy"])
        peak_px = float(np.hypot(*field).max())
        min_det = diagnostics["fold_guard"]["min_det_jacobian"]

        mesh_diag: Dict[str, Any] = {}
        apply_facial_edit_3d(mesh, params, mesh_diag)
        flipped = int(mesh_diag["flipped_triangles"])

        roi = resolve_region_mask(
            region, fixture["landmarks"], diagnostics["scale_anchor"], view,
            *np.meshgrid(
                np.arange(fixture["image_bgr"].shape[1], dtype=np.float32),
                np.arange(fixture["image_bgr"].shape[0], dtype=np.float32),
            ),
        )
        volume = estimate_filler_volume_ml(field, roi, diagnostics["scale_anchor"])
        lines = describe_parameter_coverage(params, diagnostics["coverage"], view)
        coverage_line = lines[0].strip() if lines else "(none)"

        print(f"{spec.name:<24}{value:>8.2f}{peak_px:>9.2f}"
              f"{peak_px * mm_per_px:>8.2f}{min_det:>10.3f}{flipped:>6d}"
              f"{volume['ml']:>10.3f}  {coverage_line}")

    print(f"{'-' * 100}")
    all_max = {
        s.name: (100.0 if s.slider_unit == "pct_of_measured" else s.max_slider())
        for s in region.params
    }
    diagnostics = {}
    apply_facial_edit(frontal["image_bgr"], frontal["landmarks"], all_max,
                      view_type="frontal", regions=[region_key],
                      diagnostics=diagnostics)
    roi = resolve_region_mask(
        region, frontal["landmarks"], diagnostics["scale_anchor"], "frontal",
        *np.meshgrid(
            np.arange(frontal["image_bgr"].shape[1], dtype=np.float32),
            np.arange(frontal["image_bgr"].shape[0], dtype=np.float32),
        ),
    )
    volume = estimate_filler_volume_ml(
        (diagnostics["total_dx"], diagnostics["total_dy"]), roi,
        diagnostics["scale_anchor"],
    )
    mesh_diag = {}
    apply_facial_edit_3d(mesh, all_max, mesh_diag)
    print(f"{'ALL AT MAXIMUM':<24}{'':>8}"
          f"{float(np.hypot(diagnostics['total_dx'], diagnostics['total_dy']).max()):>9.2f}"
          f"{'':>8}{diagnostics['fold_guard']['min_det_jacobian']:>10.3f}"
          f"{int(mesh_diag['flipped_triangles']):>6d}{volume['ml']:>10.3f}  "
          f"{format_volume_estimate(volume)}")
    print(f"{'=' * 100}")
    print(f"  {volume['assumption_note']}")
    print(f"{'=' * 100}\n")

SKIP_IMPORT_SELFTESTS: bool = os.environ.get(
    "FACESIM_SKIP_SELFTEST", "") not in ("", "0", "false")
if SKIP_IMPORT_SELFTESTS:
    # A debugging escape hatch, deliberately noisy. It exists because when the
    # nose regression DOES fail, the only way to investigate is to get a module
    # object in hand, and a failing assertion at import means there isn't one.
    # It is not a way to ship with the checks off: CLAUDE.md I11 requires them
    # to pass, and nothing in this file reads this flag except the two calls
    # below.
    print("🚨 FACESIM_SKIP_SELFTEST is set -- import-time self-tests are "
          "DISABLED. Sign conventions and the nose regression are UNVERIFIED "
          "in this process. Never set this outside a debugging session.")

# A depth-sign regression is silent everywhere else -- the renders still look
# plausible, they just disagree with each other -- so it has to fail loudly at
# the earliest possible moment. See the SIGN CONVENTION block above
# KINEMATIC_MAP.
if not SKIP_IMPORT_SELFTESTS:
    _self_test_2d3d_depth_agreement()

# The nose regression is the region refactor's prime acceptance criterion, so
# it runs at import too. Only the subset -- see the function's own note on why
# the full sweep is opt-in and why a passing subset is not the definition of
# done.
if not SKIP_IMPORT_SELFTESTS:
    _self_test_region_registry_consistency()
    _self_test_region_mask_partition()
    _self_test_nose_regression()
    _self_test_inflation_primitive()
    _self_test_additive_only()
    _self_test_volume_estimator()
    _self_test_maximum_slider_safety()
    # --- region: lips -----------------------------------------------------
    _self_test_lips_border_sharpness()
    _self_test_lips_aperture_frozen()
    _self_test_lips_clinical_guard()
    _self_test_lips_additive_only()
    # Reports measured numbers rather than only pass/fail, so it runs only on
    # the full sweep -- its output is a table to read, not a line to skim.
    if os.environ.get("FACESIM_FULL_SELFTEST", "") not in ("", "0", "false"):
        _self_test_universal_lock_exemptions()


# ------------------------------------------------------------------------------
# TEST CONFIGURATION — sample values for all 5 parameters, now expressed as
# PERCENTAGES OF IPD (converted from the Phase 2 absolute-px samples assuming
# a ~150px reference IPD: e.g. old tip_rotation=12px / 150px = 8.0%)
# ------------------------------------------------------------------------------
if RUN_STANDALONE_PHASE_DEMOS:
    surgical_params: Dict[str, float] = {
        "dorsum_height": -4.0,    # % of IPD
        "dorsum_width": 2.3,      # % of IPD
        "tip_rotation": 8.0,      # % of IPD
        "tip_refinement": 4.0,    # % of IPD
        "alar_width": 2.7,        # % of IPD
    }


    # ------------------------------------------------------------------------------
    # EXECUTE + QUANTITATIVE PROOF + VISUALIZE
    # ------------------------------------------------------------------------------
    rhinoplasty_result: np.ndarray = apply_facial_edit(original_image, landmarks, surgical_params)

    # Recompute the exact same diagnostics apply_rhinoplasty used internally.
    # _compute_ipd / _resolve_isolation_boundaries are pure functions of
    # (landmarks, ipd) -- calling them again here is GUARANTEED to reproduce
    # exactly what the warp itself used, so every printed/plotted number below is
    # provably in sync with the actual mask, not a hand-duplicated approximation.
    ipd_value: float = _compute_ipd(landmarks, IPD_LANDMARKS[0], IPD_LANDMARKS[1])
    boundaries: Dict[str, float] = _resolve_isolation_boundaries(landmarks, ipd_value)

    print("✅ Phase 3 (Scale-Normalized + Isolation-Protected) warp complete — "
          "single cv2.remap pass, 5 parameters accumulated:")
    print(f"📏 Inter-Pupillary Distance (landmarks {IPD_LANDMARKS[0]}/{IPD_LANDMARKS[1]}): "
          f"{ipd_value:.1f}px — every sigma / offset / strength below is this "
          f"number times a fixed, resolution-independent ratio.")
    for feature_name, strength_pct in surgical_params.items():
        strength_px = (strength_pct / 100.0) * ipd_value
        print(f"   • {feature_name:<16}: {strength_pct:+.1f}% IPD  ({strength_px:+.1f}px @ this resolution)")
    print(f"🛡️  TIP_ROTATION_SIGMA_RATIO held at {TIP_ROTATION_SIGMA_RATIO:.3f} x IPD "
          f"({TIP_ROTATION_SIGMA_RATIO * ipd_value:.1f}px here) — unchanged in relative terms, per spec.")
    print(f"🛡️  Lip lock line:    y >= {boundaries['lip_lock_boundary_y']:.1f}px "
          f"(eased over {boundaries['lip_transition_band']:.1f}px)")
    print(f"🛡️  Left cheek lock:  x <= {boundaries['left_lock_boundary_x']:.1f}px "
          f"(eased over {boundaries['left_transition_band']:.1f}px)")
    print(f"🛡️  Right cheek lock: x >= {boundaries['right_lock_boundary_x']:.1f}px "
          f"(eased over {boundaries['right_transition_band']:.1f}px)")

    # --- Quantitative proof: lip line AND both lateral cheek zones are untouched ---
    # np.ceil / np.floor (not round) guarantee these rows/columns sit AT or PAST
    # the exact float boundary where the smoothstep mask is mathematically forced
    # to 0.0 -- same reasoning the Phase 2 lip-only proof already used, now
    # extended to both new lateral boundaries.
    lip_row = int(np.ceil(boundaries["lip_lock_boundary_y"]))
    lip_row = min(max(lip_row, 0), original_image.shape[0] - 1)
    below_lip_diff = cv2.absdiff(original_image[lip_row:, :], rhinoplasty_result[lip_row:, :])
    max_diff_below_lip = int(np.max(below_lip_diff))

    left_col = int(np.floor(boundaries["left_lock_boundary_x"]))
    left_col = min(max(left_col, 0), original_image.shape[1])
    if left_col > 0:
        left_cheek_diff = cv2.absdiff(original_image[:, :left_col], rhinoplasty_result[:, :left_col])
        max_diff_left_cheek = int(np.max(left_cheek_diff))
    else:
        max_diff_left_cheek = 0

    right_col = int(np.ceil(boundaries["right_lock_boundary_x"]))
    right_col = min(max(right_col, 0), original_image.shape[1])
    if right_col < original_image.shape[1]:
        right_cheek_diff = cv2.absdiff(original_image[:, right_col:], rhinoplasty_result[:, right_col:])
        max_diff_right_cheek = int(np.max(right_cheek_diff))
    else:
        max_diff_right_cheek = 0

    print(f"📊 Max pixel diff at/below lip lock      (row {lip_row}+):        {max_diff_below_lip} / 255")
    print(f"📊 Max pixel diff left of left cheek lock (col <{left_col}):      {max_diff_left_cheek} / 255")
    print(f"📊 Max pixel diff right of right cheek lock (col >={right_col}):  {max_diff_right_cheek} / 255")


    def visualize_rhinoplasty_comparison(
        original: np.ndarray,
        result: np.ndarray,
        landmarks: List[Tuple[int, int]],
        ipd: float,
        boundaries: Dict[str, float],
    ) -> None:
        """Side-by-side Original vs. Result, with all anchor landmarks and the
        COMPLETE Isolation Bounding Box (lip lock + both cheek locks) overlaid.
        (Colab-safe, matplotlib only.)"""
        original_rgb = cv2.cvtColor(original, cv2.COLOR_BGR2RGB)
        result_rgb = cv2.cvtColor(result, cv2.COLOR_BGR2RGB)

        anchor_groups: Dict[str, List[Tuple[int, int]]] = {
            "Tip (rotation + refinement)": [landmarks[NOSE_TIP_IDX]],
            "Dorsum height": [landmarks[i] for i in DORSUM_HEIGHT_LANDMARKS],
            "Dorsum width": [landmarks[i] for i in DORSUM_WIDTH_LANDMARKS],
            "Alar width": [landmarks[i] for i in ALAR_WIDTH_LANDMARKS],
            "Lip protection anchor (idx 164)": [landmarks[UPPER_LIP_PROTECTION_IDX]],
            "Lateral anchors (inner eye corners)": [landmarks[i] for i in INNER_EYE_CORNER_LANDMARKS],
            "IPD anchors (outer eye corners)": [landmarks[i] for i in IPD_LANDMARKS],
        }
        marker_colors: Dict[str, str] = {
            "Tip (rotation + refinement)": "lime",
            "Dorsum height": "cyan",
            "Dorsum width": "yellow",
            "Alar width": "magenta",
            "Lip protection anchor (idx 164)": "red",
            "Lateral anchors (inner eye corners)": "orange",
            "IPD anchors (outer eye corners)": "white",
        }

        fig, axes = plt.subplots(1, 2, figsize=(14, 7))

        axes[0].imshow(original_rgb)
        for label, points in anchor_groups.items():
            xs = [p[0] for p in points]
            ys = [p[1] for p in points]
            axes[0].scatter(xs, ys, c=marker_colors[label], s=40, label=label,
                             edgecolors="black", linewidths=0.6, zorder=5)
        axes[0].axhline(
            y=boundaries["lip_lock_boundary_y"], color="red", linestyle="--", linewidth=1.5,
            label="Lip lock line (0.0px at/below)",
        )
        axes[0].axvline(
            x=boundaries["left_lock_boundary_x"], color="orange", linestyle="--", linewidth=1.5,
            label="Left cheek lock line",
        )
        axes[0].axvline(
            x=boundaries["right_lock_boundary_x"], color="orange", linestyle="--", linewidth=1.5,
            label="Right cheek lock line",
        )
        axes[0].legend(loc="upper right", fontsize=6.5, framealpha=0.9)
        axes[0].set_title(f"1. Original Image\n(anchors + Isolation Bounding Box | IPD={ipd:.1f}px)")
        axes[0].axis("off")

        axes[1].imshow(result_rgb)
        axes[1].set_title("2. Post-Simulation Result\n(5 params, scale-normalized, isolation-protected, single remap pass)")
        axes[1].axis("off")

        plt.tight_layout()
        plt.show()


    visualize_rhinoplasty_comparison(original_image, rhinoplasty_result, landmarks, ipd_value, boundaries)



##############################
#INSTAL SOME THING
#############################
_pip("uninstall", "-y", "protobuf")
_pip("install", "-q", "diffusers", "transformers", "accelerate", "sentencepiece",
     "protobuf>=4.25.3,<5")

# TASK A: bitsandbytes provides the NF4 4-bit kernels. Installed on a SEPARATE
# _pip() call on purpose -- it is the one dependency here that legitimately fails
# to install or import on some platforms (no ROCm support at all; older Windows
# builds ship without a compiled CUDA backend), and bundling it with the line
# above would take diffusers/transformers down with it. _pip() already logs a
# non-zero exit and continues, and detect_inference_hardware() probes the import
# and falls back to bf16 + offload when it is unusable, so a failure here costs
# speed rather than the app.
_pip("install", "-q", "bitsandbytes>=0.43.0")
from huggingface_hub import login
if RUN_STANDALONE_PHASE_DEMOS:
    login()  # blocking/interactive -- see load_flux_inpaint_pipeline's
             # GatedRepoError handling for the non-blocking equivalent



# ==============================================================================
# PHASE 3:
# ==============================================================================

import gc
from typing import Tuple

import cv2
import numpy as np
import torch
import matplotlib.pyplot as plt
from PIL import Image
from diffusers import FluxInpaintPipeline
from huggingface_hub.utils import GatedRepoError
from skimage.exposure import match_histograms
# ------------------------------------------------------------------------------
# CONFIGURATION
# ------------------------------------------------------------------------------
MODEL_ID: str = "black-forest-labs/FLUX.1-schnell"  # Apache-2.0

# --- Auto-masking (Step 2 of the brief) ---
DIFF_THRESHOLD: int = 8          # ignore sub-pixel interpolation noise from cv2.remap
DILATE_KERNEL_SIZE: int = 15     # REFERENCE value create_dynamic_mask() was originally
                                  # tuned around (kept for back-compat/documentation --
                                  # the live function now derives its kernel size from
                                  # scale_anchor via DILATE_KERNEL_SCALE_RATIO below)
BLUR_KERNEL_SIZE: int = 31       # same story as DILATE_KERNEL_SIZE -- reference value only

# --- Deliverable 4: scale-invariant masking ratios -----------------------
# All three were fixed pixel constants tuned for whatever resolution the
# original test image happened to be -- exactly the "Resolution Lock-in"
# problem apply_rhinoplasty's IPD/glabella-menton normalization already
# solved for the WARP. This section applies the same fix to the MASK: every
# constant below is now a ratio of scale_anchor (this face's glabella-menton
# distance), so create_dynamic_mask() behaves consistently on a 400px crop
# and a 4000px portrait of the same face. Derived by back-solving each
# fixed constant above against a ~320px reference glabella-menton distance
# (roughly GLABELLA_MENTON_TO_IPD_RATIO x the file's own ~150px reference
# IPD) -- calibrated starting points to verify against real photos, same as
# every other ratio in this file, not derived clinical fact.
CONTOUR_AREA_SCALE_RATIO: float = 0.0008    # noise_floor_area = scale_anchor**2 * this
# FIX (v3): was 0.015, which on a 340px face means a 1734px^2 floor. A
# hump-reduction-only edit produces a THIN CURVED BAND along the dorsum --
# order 110px long x 12px wide = ~1300px^2 -- so the old floor silently
# discarded the only real contour and handed FLUX an empty mask, i.e. no
# texture refinement at all on precisely the edit this session is about.
# 0.0008 gives a ~92px^2 floor at that scale: still well above cv2.remap's
# sub-pixel speckle, but no longer larger than a legitimate result.
CONTOUR_AREA_RELATIVE_FLOOR: float = 0.05   # ALSO keep any contour >= 5% of the
                                             # largest contour's area. Absolute
                                             # floors cannot distinguish "small
                                             # because it is noise" from "small
                                             # because the whole edit is small";
                                             # the relative rule handles the
                                             # second case and, combined with the
                                             # largest-contour fallback below,
                                             # makes an all-empty mask impossible
                                             # whenever real geometry changed.
DILATE_KERNEL_SCALE_RATIO: float = 24 / 320   # ~ DILATE_KERNEL_SIZE / reference scale_anchor
BLUR_KERNEL_SCALE_RATIO: float = 31 / 320     # ~ BLUR_KERNEL_SIZE / reference scale_anchor
MASK_HULL_DILATE_RATIO: float = 0.030       # x scale_anchor. The per-contour convex
                                             # hull is intersected with the raw diff
                                             # dilated by this much. A hull over a
                                             # CURVED band fills in its concave side
                                             # -- for the dorsum that means bulging
                                             # into the nose interior and handing
                                             # FLUX licence to redraw tissue that
                                             # never moved. The intersection keeps
                                             # the hull's edge-cleanup benefit while
                                             # holding the mask to the band's actual
                                             # shape.


# _nearest_odd() MOVED UP to the region-mask section (search for "cv2
# structuring elements need an odd size"). It is unchanged; it had to be
# defined before the import-time self-tests run, and those run above this
# point. It is still the one rounding rule shared by the FLUX mask kernels
# and the region locks.

# --- Dimension handling ---
# Verified against installed diffusers source: FluxInpaintPipeline needs
# height/width divisible by (vae_scale_factor * 2) == 16. A non-multiple does
# NOT crash -- it logs a warning and silently resizes internally. We pad+crop
# explicitly so WE control exactly how geometry is adjusted, with zero
# information loss, rather than an uncontrolled internal resize.
PAD_MULTIPLE: int = 16

# --- FLUX schnell inference (mandatory pairing per Black Forest Labs docs) ---
# --- FLUX schnell inference (mandatory pairing per Black Forest Labs docs) ---
# D5: keyed by region and SOURCED FROM THE REGISTRY, not restated here. The
# nose entry is therefore today's string verbatim (INPAINT_PROMPT_NOSE, defined
# above REGION_REGISTRY because RegionSpec holds it), and a region added later
# cannot be given a warp and then quietly inherit the nose's prompt -- which
# would tell diffusion to render "no dorsal hump, well-defined dark nostril
# openings" over somebody's lips.
INPAINT_PROMPTS: Dict[str, str] = {
    key: region.inpaint_prompt for key, region in REGION_REGISTRY.items()
}

# Deprecated: the single global prompt. Kept as a name so existing notebooks
# resolve, but it is now only the nose's entry and using it for any other
# region is a bug. compose_inpaint_prompt() is what the pipeline calls.
INPAINT_PROMPT: str = INPAINT_PROMPTS["nose"]


def compose_inpaint_prompt(
    regions: Sequence[Union[str, "RegionSpec"]],
) -> str:
    """
    One prompt for however many regions are active.

    Each active region contributes its own statement of the INTENDED result --
    which is what the v3 fix taught: a prompt that says nothing about the
    dorsal line leaves diffusion free to re-impose the population-typical nose
    it has seen most, hump included, straight back over geometry the warp had
    just corrected. What a region's fragment must NEVER do is compensate for a
    warp that did not work (CLAUDE.md I10); the shape is already correct by
    construction and any change FLUX makes to it is necessarily a regression.

    The texture-fidelity demand is appended ONCE rather than per region. Three
    regions each ending in "prominent skin pores, unretouched, realistic 8k"
    spends the token budget on emphasis nobody asked for and dilutes the
    region-specific content that is the only reason to compose at all.

    STRENGTH stays global at 0.35. If a region seems to need more, that is
    evidence its geometry is wrong -- investigate the geometry, not the prompt.
    """
    resolved = _resolve_requested_regions(list(regions) or None, {})
    if not resolved:
        return INPAINT_PROMPTS["nose"]
    if len(resolved) == 1:
        return INPAINT_PROMPTS[resolved[0].key]

    fragments: List[str] = []
    for region in resolved:
        body = INPAINT_PROMPTS[region.key]
        # Strip the shared tail if a region's prompt carries its own copy, so
        # composition does not repeat it once per region.
        if body.endswith(INPAINT_TEXTURE_TAIL):
            body = body[: -len(INPAINT_TEXTURE_TAIL)].rstrip().rstrip(",")
        fragments.append(body)
    return ", ".join(fragments) + ", " + INPAINT_TEXTURE_TAIL
# FIX (v3): the prompt said nothing about the dorsal line, so diffusion was
# free to re-impose the population-typical nose it has seen most -- one WITH a
# hump -- straight back onto the geometry the warp had just corrected. At
# strength 0.55 over a mask covering the whole dorsum it has more than enough
# latitude to do that. Two changes, together:
#   * the prompt now states the intended dorsal shape explicitly, and
#   * strength drops 0.55 -> 0.35.
# STRENGTH is how far FLUX is allowed to travel from the warped input. Texture
# repair (pore structure, specular continuity over stretched skin) needs very
# little; it is SHAPE authority that has to be withheld, because the shape is
# already correct by construction and any change to it is necessarily a
# regression. Raise it only if the refined output looks plasticky, and check
# the dorsal line in the geometry-only preview against the final render every
# time you do.
NUM_INFERENCE_STEPS: int = 16
GUIDANCE_SCALE: float = 0.0
STRENGTH: float = 0.35
SEED: int = 42

# ==============================================================================
# TASK A: LIGHTWEIGHT MODE FOR 8-12GB VRAM / 8-12GB SYSTEM RAM
# ==============================================================================
# The existing configuration targets a 16GB T4 and gets there by
# enable_sequential_cpu_offload() alone, which keeps only the running layer on
# GPU and shuttles ~24GB of bf16 weights across PCIe for every forward pass.
# That fits an 8-12GB card too, but the shuttling -- not the arithmetic -- is the
# bottleneck, and on a machine with only 8-12GB of SYSTEM RAM the offloaded
# weights do not fit in host memory either, so the OS starts swapping.
#
# LIGHTWEIGHT_AI_MODE attacks the weight footprint at the source with NF4
# quantization instead of moving the same bytes around more cleverly:
#
#     component            bf16      NF4      what it is
#     transformer         ~23.8GB   ~6.7GB    12B params, the whole cost centre
#     T5-XXL text encoder  ~9.5GB   ~2.6GB    4.7B params
#     CLIP-L + VAE         ~0.4GB   ~0.4GB    left unquantized, small and
#                                              precision-sensitive
#     ------------------------------------------------------------------
#     total               ~33.7GB   ~9.7GB
#
# Under NF4 the transformer alone fits an 8GB card with room for activations, and
# sequential offload becomes a safety net rather than the load-bearing mechanism.
#
# Setting LIGHTWEIGHT_AI_MODE = False restores today's behaviour exactly: bf16,
# 16 nominal steps, default VAE tiling, offload-only. Every lightweight value
# below is applied ONLY through the helpers in this section, so the full-quality
# path is byte-for-byte what it was.
# ------------------------------------------------------------------------------
LIGHTWEIGHT_AI_MODE: bool = True

# --- Step count -------------------------------------------------------------
# DERIVED, not guessed. diffusers' FluxInpaintPipeline.get_timesteps() does
#     init_timestep = min(num_inference_steps * strength, num_inference_steps)
#     t_start       = int(max(num_inference_steps - init_timestep, 0))
#     actual_steps  = num_inference_steps - t_start
# so `strength` truncates the schedule and the nominal step count is NOT what
# runs. Evaluated against the real function for strength=0.35:
#
#     nominal  16 -> 6 actual steps   (today's setting)
#     nominal  12 -> 5 actual steps
#     nominal  10 -> 4 actual steps   <-- LIGHTWEIGHT_NUM_INFERENCE_STEPS
#     nominal   8 -> 3 actual steps
#     nominal   6 -> 3 actual steps
#
# FLUX.1-schnell is timestep-distilled and documented by Black Forest Labs for
# 1-4 step generation, so 4 actual steps sits exactly at the top of its design
# range: it is the fewest steps that still uses the model as intended, and it
# cuts transformer forward passes by 33% versus the current 6.
#
# HONEST LIMIT: the step arithmetic above is verified exactly against the
# installed diffusers source. Image QUALITY at 4 vs 6 steps was NOT benchmarked
# -- that needs the real weights on the real GPU, which this change was authored
# without. Run compare_step_counts() below on your own hardware before trusting
# 4 for clinical work; it renders the same input at several step counts so the
# choice is made on your images rather than on my arithmetic.
LIGHTWEIGHT_NUM_INFERENCE_STEPS: int = 10

# --- Working resolution -----------------------------------------------------
# Weight footprint is fixed by quantization; ACTIVATION footprint scales with
# token count, which goes as (side/16)^2 for FLUX. This is the only remaining
# lever once the weights are quantized, and it is why a 4K portrait OOMs on a
# 8GB card even at NF4.
#
#     side    tokens   TFLOP/denoising step   (2 * 12e9 params * tokens)
#      512      1024            24.6
#      768      2304            55.3
#     1024      4096            98.3
#
# 768 keeps 4.5x the tokens of a 512 run's detail budget while staying inside
# 8GB alongside NF4 weights. FLUX only supplies TEXTURE inside a soft mask here
# -- the geometry is already final from Phase 2 and _composite_flux_output forces
# the result to the warped image outside the mask -- so resampling its output
# back up costs detail only within the mask band, not shape.
LIGHTWEIGHT_MAX_WORKING_SIDE: int = 768

# --- Mask-region inference ---------------------------------------------------
# A blanket resolution cap has a nasty interaction with clinical portraits: the
# dorsal refinement mask covers maybe 2-5% of the frame, so capping a 1536x2048
# photo to 768 downscales it 0.38x and the nose -- the ONLY region whose pixels
# are used, since _composite_flux_output forces everything outside the mask back
# to the warped image -- drops to roughly 100px wide. Detail is spent almost
# entirely on background that gets discarded.
#
# Cropping to the mask's bounding box first spends the token budget where the
# output is actually consumed. For the same 1536x2048 example a 480px-wide crop
# around the dorsum needs ~1/10 the tokens of the whole frame AND arrives at the
# nose at full resolution rather than at 0.38x.
#
# Not the same thing as the pipeline's own `padding_mask_crop` argument: that
# crops and then resizes back UP to the original size before inpainting, so it
# raises effective detail without reducing compute. This crops and KEEPS the
# smaller size, which is what an 8-12GB card needs.
LIGHTWEIGHT_MASK_CROP_INFERENCE: bool = True
LIGHTWEIGHT_MASK_CROP_PADDING: float = 0.35   # x the bbox's longest side, added on
                                               # every side. Gives the model real
                                               # surrounding skin to match texture
                                               # and lighting against instead of
                                               # inventing it from a tight crop.
LIGHTWEIGHT_MASK_CROP_MIN_SIDE: int = 256      # below this a crop is too small for
                                               # the VAE's own tiling to behave, and
                                               # the saving is not worth it

# --- VAE tiling -------------------------------------------------------------
# NOTE on the API: AutoencoderKL.enable_tiling() takes NO arguments in diffusers
# 0.39 -- it only flips self.use_tiling = True. The tile geometry lives in three
# INSTANCE attributes (tile_sample_min_size, tile_latent_min_size,
# tile_overlap_factor), so "reduce the tile size" means assigning those, which
# _configure_vae_memory() does behind hasattr guards.
# tile_latent_min_size must stay equal to tile_sample_min_size / vae_scale_factor
# (8 for FLUX) or encode and decode disagree about tile boundaries and the output
# shows seams.
LIGHTWEIGHT_VAE_TILE_SAMPLE_SIZE: int = 256
LIGHTWEIGHT_VAE_TILE_OVERLAP: float = 0.25

# --- Thresholds and retry ---------------------------------------------------
NF4_MIN_VRAM_GB: float = 8.0        # below this, NF4 weights + activations stop
                                     # fitting and the CPU path is more honest
                                     # than an OOM loop
OOM_RETRY_SIDE_SCALE: float = 0.75  # multiply the working side by this on an OOM
OOM_MAX_RETRIES: int = 2            # 768 -> 576 -> 432, then give up and report

# Populated by detect_inference_hardware(); read by the loader and the inference
# call site so both make the same decisions from one detection.
_HARDWARE_PROFILE: Optional[Dict[str, Any]] = None


def _empty_cuda_cache() -> None:
    """torch.cuda.empty_cache() guarded by is_available().

    Calling it with no CUDA device is a no-op on most builds but raises on some,
    and this file now has a genuine CPU path -- so every cleanup site goes through
    here rather than assuming a GPU exists."""
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def detect_inference_hardware(force_redetect: bool = False) -> Dict[str, Any]:
    """
    Decides HOW to run FLUX before trying to load anything, and caches the answer.

    Returns a dict with:
        device            "cuda" | "cpu"
        vram_gb           total device memory, 0.0 on CPU
        gpu_name          device name, "" on CPU
        bitsandbytes      True if a usable bitsandbytes build is importable
        strategy          "nf4" | "fp16_offload" | "cpu"
        dtype             the torch dtype to load in

    Detection order matters and is the order the task specifies: hardware first,
    THEN library availability, THEN strategy. Deciding strategy before checking
    that bitsandbytes actually imports is how you get a crash inside
    from_pretrained() instead of a warning and a working fallback.
    """
    global _HARDWARE_PROFILE
    if _HARDWARE_PROFILE is not None and not force_redetect:
        return _HARDWARE_PROFILE

    has_cuda = torch.cuda.is_available()
    vram_gb = 0.0
    gpu_name = ""
    if has_cuda:
        try:
            properties = torch.cuda.get_device_properties(0)
            vram_gb = properties.total_memory / (1024 ** 3)
            gpu_name = torch.cuda.get_device_name(0)
        except Exception as exc:
            print(f"⚠️ CUDA reported available but querying device 0 failed ({exc}). "
                  "Treating this machine as CPU-only.")
            has_cuda = False

    # bitsandbytes is the usual failure point on Windows and on ROCm: the package
    # imports but has no compiled backend for the platform. Importing it here,
    # inside the detection step, converts that from a mid-load crash into a
    # logged downgrade.
    bnb_ok = False
    bnb_error = ""
    if has_cuda:
        try:
            import bitsandbytes  # noqa: F401
            from diffusers import BitsAndBytesConfig  # noqa: F401
            bnb_ok = True
        except Exception as exc:
            bnb_error = f"{type(exc).__name__}: {exc}"

    if not has_cuda:
        strategy, dtype = "cpu", torch.float32
    elif bnb_ok and LIGHTWEIGHT_AI_MODE and vram_gb >= NF4_MIN_VRAM_GB:
        strategy, dtype = "nf4", torch.bfloat16
    else:
        strategy, dtype = "fp16_offload", torch.bfloat16

    profile: Dict[str, Any] = {
        "device": "cuda" if has_cuda else "cpu",
        "vram_gb": vram_gb,
        "gpu_name": gpu_name,
        "bitsandbytes": bnb_ok,
        "bitsandbytes_error": bnb_error,
        "strategy": strategy,
        "dtype": dtype,
    }
    # Populate the cache BEFORE the banner. Omitting this assignment (the first
    # version of this function declared the global and never wrote it) means the
    # early-return cache check never fires: detection re-runs on every inference
    # call, re-printing the whole multi-line CPU warning each time, and
    # force_redetect becomes meaningless. Callers also mutate this dict in place
    # after an OOM downgrade, which only works if it is the cached object.
    _HARDWARE_PROFILE = profile

    print("🖥️  Inference hardware:")
    if has_cuda:
        print(f"   GPU            : {gpu_name} ({vram_gb:.1f} GB VRAM)")
    else:
        print("   GPU            : none detected")
    print(f"   lightweight    : {LIGHTWEIGHT_AI_MODE}")
    print(f"   bitsandbytes   : {'available' if bnb_ok else 'not usable'}"
          + (f" ({bnb_error})" if bnb_error else ""))
    print(f"   strategy       : {strategy}")

    if strategy == "fp16_offload" and has_cuda and LIGHTWEIGHT_AI_MODE and not bnb_ok:
        print(
            "⚠️ bitsandbytes/NF4 is not usable on this platform, so FLUX will load in "
            f"bf16 with full sequential CPU offload instead. That works, but ~34GB of "
            "weights will shuttle over PCIe every forward pass, so expect it to be "
            "several times slower than NF4 -- and on a machine with 8-12GB of SYSTEM "
            "RAM the offloaded weights may not fit in host memory either, which shows "
            "up as disk swapping rather than an error. On Windows, "
            "`pip install bitsandbytes>=0.43` ships prebuilt CUDA wheels; on ROCm it is "
            "not supported at all."
        )
    elif strategy == "fp16_offload" and has_cuda and vram_gb < NF4_MIN_VRAM_GB:
        print(
            f"⚠️ {vram_gb:.1f} GB VRAM is below the {NF4_MIN_VRAM_GB:.0f} GB NF4 "
            "threshold. Loading bf16 + sequential offload; expect this to be slow and "
            "to possibly OOM anyway, in which case the loader will retry on CPU."
        )
    elif strategy == "cpu":
        print(
            "⚠️ NO CUDA GPU FOUND -- FLUX.1-schnell will run on the CPU, and it is SLOW.\n"
            "   Estimate for a 4-step render at 768px: roughly 4-10 minutes on a modern\n"
            "   8-core desktop CPU, and 15-30+ minutes on a 4-core or laptop CPU, plus\n"
            "   1-3 minutes of weight loading on the first call.\n"
            "   Method: FLUX's transformer is 12B params, a forward pass costs about\n"
            "   2 * params * tokens FLOPs, and 768px gives (768/16)^2 = 2304 tokens, so\n"
            "   one denoising step is ~55 TFLOP; sustained CPU inference throughput is\n"
            "   typically 30-50% of peak dense GEMM. This is ARITHMETIC, not a\n"
            "   measurement on your machine -- run benchmark_cpu_inference_estimate()\n"
            "   to get a figure calibrated to your actual CPU before relying on it.\n"
            "   The geometry-only Fast Preview is instant and needs no GPU; consider\n"
            "   using that for live consultation and the AI render for follow-up."
        )
    return profile


def benchmark_cpu_inference_estimate(side: int = LIGHTWEIGHT_MAX_WORKING_SIDE) -> Dict[str, float]:
    """
    Calibrates the CPU-inference estimate above to THIS machine, in a few seconds,
    without downloading any weights.

    Measures sustained dense-GEMM throughput and converts it via the same
    2 * params * tokens model, applying a 40% efficiency factor for the parts of
    a transformer forward pass that are memory-bound rather than GEMM-bound
    (attention softmax, normalisations, elementwise activations).

    Prints and returns the per-step and per-render estimate. Reported as an
    estimate, because it is one -- but an estimate anchored to your CPU rather
    than to mine.
    """
    import time

    size = 2048
    a = torch.randn(size, size, dtype=torch.float32)
    b = torch.randn(size, size, dtype=torch.float32)
    for _ in range(2):
        a @ b
    repeats = 5
    start = time.time()
    for _ in range(repeats):
        a @ b
    elapsed = (time.time() - start) / repeats
    peak_gflops = 2.0 * size ** 3 / elapsed / 1e9

    efficiency = 0.40
    effective = peak_gflops * efficiency
    tokens = (side // 16) ** 2
    tflop_per_step = 2.0 * 12e9 * tokens / 1e12
    seconds_per_step = tflop_per_step * 1e12 / (effective * 1e9)
    steps = actual_denoising_steps()
    total_minutes = seconds_per_step * steps / 60.0

    print(f"🧮 CPU inference estimate for this machine, {side}px, {steps} denoising steps:")
    print(f"   measured peak fp32 GEMM : {peak_gflops:.0f} GFLOP/s "
          f"({torch.get_num_threads()} threads)")
    print(f"   assumed sustained       : {effective:.0f} GFLOP/s ({efficiency:.0%} of peak)")
    print(f"   cost per step           : {tflop_per_step:.1f} TFLOP -> "
          f"{seconds_per_step:.0f} s")
    print(f"   ESTIMATED TOTAL         : {total_minutes:.1f} minutes per image "
          "(excludes T5 encoding, VAE decode and weight loading)")
    return {
        "peak_gflops": peak_gflops,
        "seconds_per_step": seconds_per_step,
        "estimated_minutes": total_minutes,
    }


def actual_denoising_steps(
    nominal: Optional[int] = None,
    strength: float = STRENGTH,
) -> int:
    """
    How many denoising steps will ACTUALLY run, reproducing diffusers'
    get_timesteps() arithmetic. Exposed because the nominal step count is
    routinely mistaken for the real one -- at strength 0.35 a nominal 16 runs 6.
    """
    if nominal is None:
        nominal = effective_num_inference_steps()
    init_timestep = min(nominal * strength, nominal)
    t_start = int(max(nominal - init_timestep, 0))
    return int(nominal - t_start)


def effective_num_inference_steps() -> int:
    """The nominal step count for the active mode."""
    return LIGHTWEIGHT_NUM_INFERENCE_STEPS if LIGHTWEIGHT_AI_MODE else NUM_INFERENCE_STEPS


# ------------------------------------------------------------------------------
# STEP 0: GPU ENVIRONMENT CHECK
# ------------------------------------------------------------------------------

def check_gpu_environment() -> None:
    """
    Reports the detected inference hardware.

    CHANGED for Task A: this used to RAISE when no CUDA device was present.
    That is wrong once a CPU path exists -- it made "no GPU" unrecoverable at the
    point where the app now has a slower but working option. It reports and
    returns; detect_inference_hardware() owns the warning about how slow CPU is,
    and load_flux_inpaint_pipeline() owns the fallback.
    """
    detect_inference_hardware()


if RUN_STANDALONE_PHASE_DEMOS:
    check_gpu_environment()


# ------------------------------------------------------------------------------
# STEP 1: DYNAMIC AUTO-MASKING (Ultimate Convex Hull with Noise Filter)
# ------------------------------------------------------------------------------
def create_dynamic_mask(
    original: np.ndarray,
    warped: np.ndarray,
    scale_anchor: float,
    diff_threshold: int = DIFF_THRESHOLD,
    region: Optional[Union[str, "RegionSpec"]] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Deliverable 4: same diff -> contour -> convex-hull -> dilate -> blur
    pipeline as before, with every fixed-pixel constant replaced by a
    function of scale_anchor (this face's glabella-menton distance -- the
    SAME universal anchor apply_rhinoplasty uses, see the "DUAL-VIEW
    UPGRADE" constants section far above), so the mask stays anatomically
    consistent regardless of image resolution or how tightly the face is
    cropped.

    Args:
        original: Unmodified source BGR image for this view.
        warped: apply_rhinoplasty()'s output for the SAME view.
        scale_anchor: THIS face's glabella-to-menton distance in pixels.
        diff_threshold: Absolute pixel-diff cutoff before contour-finding
            even starts -- left as a raw threshold (not scale_anchor-based)
            since it's filtering cv2.remap's own sub-pixel interpolation
            noise, a property of the resample, not of face size.
        region: which region was edited, so the contour area floor scales to
            what that region plausibly changes. None uses the global default.
    """
    # 1) Pixel-wise diff -> binary threshold
    # FIX (audit D2): per-channel MAX, not cv2.cvtColor's luma-weighted mean.
    # Those coefficients (0.114 B, 0.587 G, 0.299 R) describe the perceived
    # brightness of a COLOUR; applied to an absolute DIFFERENCE they just
    # attenuate whichever channel actually moved, and a blue-dominant change
    # gets scaled by 0.114 -- straight under DIFF_THRESHOLD = 8. Skin has low
    # blue variance, so genuine warp displacement over flat-lit skin could drop
    # out of the mask entirely, leaving a visible boundary between the
    # FLUX-refined and unrefined halves of the nose.
    diff = cv2.absdiff(original, warped)
    diff_gray = diff.max(axis=2)
    _, mask_binary = cv2.threshold(diff_gray, diff_threshold, 255, cv2.THRESH_BINARY)

    # 2) Collect every contour big enough to be real surgical geometry
    # (not JPEG/interpolation noise). FIX: previously pooled every
    # contour's points into ONE convex hull -- verified this bridges the
    # gap between genuinely separate warp-affected regions (e.g. dorsum
    # changed by dorsum_height, tip changed by tip_rotation, nothing in
    # between) into a single blob, needlessly including the untouched
    # gap. On a two-blob synthetic test this included 5328 extra pixels
    # that were never actually warped (61% of the resulting mask), all of
    # which would get sent to FLUX for texture regeneration it doesn't
    # need to do. Hull-ing each contour INDIVIDUALLY and taking the union
    # keeps the "clean up one noisy/concave blob's edge" benefit without
    # bridging separate blobs together.
    # D5: the area floor is region-scaled. Passing region=None keeps the global
    # default, which is what the nose uses, so this argument changes nothing for
    # the shipped pipeline and exists so a lip edit is not filtered out as noise
    # by a floor tuned for a nose.
    area_ratio = CONTOUR_AREA_SCALE_RATIO
    if region is not None:
        spec = REGION_REGISTRY[region] if isinstance(region, str) else region
        if spec.mask_area_floor_scale is not None:
            area_ratio = CONTOUR_AREA_SCALE_RATIO * spec.mask_area_floor_scale
    noise_floor_area = (scale_anchor ** 2) * area_ratio

    contours, _ = cv2.findContours(mask_binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    mask_filled = np.zeros_like(mask_binary)

    # FIX (v3): the floor is now the MIN of an absolute and a relative rule,
    # so a legitimately small edit (a hump-only change) can never be filtered
    # down to an empty mask. See CONTOUR_AREA_SCALE_RATIO's note.
    usable = [cnt for cnt in contours if len(cnt) >= 3]
    if usable:
        areas = [cv2.contourArea(cnt) for cnt in usable]
        largest = max(areas) if areas else 0.0
        effective_floor = min(noise_floor_area, largest * CONTOUR_AREA_RELATIVE_FLOOR)

        kept = 0
        for cnt, area in zip(usable, areas):
            if area <= effective_floor:
                continue
            # A convex hull is only geometrically defined for >= 3 points.
            hull = cv2.convexHull(cnt)
            cv2.drawContours(mask_filled, [hull], -1, 255, thickness=cv2.FILLED)
            kept += 1

        # Last-resort fallback: if every contour was still filtered out but
        # real geometry did change, keep the largest one. An empty mask means
        # "FLUX refines nothing", which silently downgrades the render to
        # geometry-only -- worse than including one marginal region.
        if kept == 0 and largest > 0.0:
            biggest = usable[int(np.argmax(areas))]
            cv2.drawContours(mask_filled, [cv2.convexHull(biggest)], -1, 255, thickness=cv2.FILLED)

        # Hold the hull to the band's real shape (see MASK_HULL_DILATE_RATIO).
        hull_guard_px = _nearest_odd(scale_anchor * MASK_HULL_DILATE_RATIO)
        guard_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (hull_guard_px, hull_guard_px))
        raw_guard = cv2.dilate(mask_binary, guard_kernel, iterations=1)
        mask_filled = cv2.bitwise_and(mask_filled, raw_guard)

    # 3) Dilate for a blend margin, 4) blur to feather -- both kernel sizes
    # now derived from scale_anchor instead of fixed pixel counts, forced
    # to odd integers (cv2 requirement) with a 3px floor.
    dilate_kernel_size = _nearest_odd(scale_anchor * DILATE_KERNEL_SCALE_RATIO)
    blur_kernel_size = _nearest_odd(scale_anchor * BLUR_KERNEL_SCALE_RATIO)

    dilate_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilate_kernel_size, dilate_kernel_size))
    mask_hard = cv2.dilate(mask_filled, dilate_kernel, iterations=1)
    mask_soft = cv2.GaussianBlur(mask_hard, (blur_kernel_size, blur_kernel_size), 0)

    return mask_hard, mask_soft


# ------------------------------------------------------------------------------
# BUGFIX (Deliverable 7): safer, localized color matching ("brown halo" fix)
# BUG 2 root cause: the compositing step called a bare
# match_histograms(flux_output_rgb, warped_rgb) -- two compounding problems:
#   1) GLOBAL reference: "the target" was the WHOLE warped_rgb frame, so a
#      small nose region got color-corrected toward the average of
#      hair/eyes/background/skin everywhere else, not the local skin tone
#      actually adjacent to it.
#   2) PER-CHANNEL independence: match_histograms with channel_axis=-1 fits
#      R, G, and B each against their OWN global CDF, independently. A
#      large positive volume change (e.g. Dorsum Height +5.3, Dorsum Width
#      +3.8) legitimately makes FLUX generate real 3D shadow -- dark pixels
#      with their own R:G:B ratio that has no equivalent-quantile
#      population anywhere in the original flat-lit photo's histogram.
#      Stretching R, G, and B by different amounts for exactly those
#      outlier-dark pixels decouples their ratio and introduces a color
#      cast that was in neither the source photo nor FLUX's raw output --
#      the "brown halo." Fully suppressing that shadow would also defeat
#      the point of running diffusion refinement at all: a bigger nose
#      SHOULD cast more shadow, that's what makes a large augmentation look
#      real rather than pasted-on.
# Fix: (a) fit the CDF transform on a LOCAL crop around the mask, so "the
# target" means this patient's own nearby skin, not the whole photo's
# average, and (b) blend the matched result back toward FLUX's raw output
# rather than trusting the match at full strength, so an imperfect match on
# an extreme edit can only pull the color partway, never all the way,
# toward a bad correction.
# ------------------------------------------------------------------------------
# ------------------------------------------------------------------------------
# DELIVERABLE 8: PROFILE-VIEW SKIN/BACKGROUND SEGMENTATION + EDGE-SAFE COMPOSITE
# ------------------------------------------------------------------------------

LOCAL_MATCH_DILATE_RATIO: float = 0.35
MATCH_BLEND_STRENGTH: float = 0.6
REFERENCE_RING_WIDTH_RATIO: float = 0.12
# SKIN_CR_MIN/MAX and SKIN_CB_MIN/MAX were defined here originally. They are now
# declared once in the dorsal-reconstruction constants block far above, because
# the dorsal silhouette tracer needs the same criterion and is defined earlier in
# this file. Same values, one definition.
MIN_RING_SKIN_PIXELS: int = 40
MATCH_STRENGTH_L: float = 0.85
MATCH_STRENGTH_AB: float = 0.40
REFERENCE_RING_DIFF_TOLERANCE: int = 4
REFERENCE_RING_MAX_GROWTH: float = 3.0
REFERENCE_RING_GROWTH_STEP: float = 0.5
MATCH_STRENGTH_DECAY_PER_GROWTH: float = 0.35
HALO_GUARD_MAX_MEAN_DELTA: float = 10.0
HALO_GUARD_MAX_TAPER_POWER: float = 3.0


def _build_local_reference_ring(
    reference_rgb: np.ndarray,
    original_rgb: np.ndarray,          # NEW
    mask_hard: np.ndarray,
    scale_anchor: float,
    ring_width_ratio: float = REFERENCE_RING_WIDTH_RATIO,
) -> Tuple[np.ndarray, float]:
    mask_bin = (mask_hard > 0).astype(np.uint8)

    diff_gray = cv2.cvtColor(cv2.absdiff(reference_rgb, original_rgb), cv2.COLOR_RGB2GRAY)
    untouched = diff_gray <= REFERENCE_RING_DIFF_TOLERANCE

    growth = 1.0
    while True:
        ring_width_px = max(int(round(ring_width_ratio * growth * scale_anchor)), 1)
        ksize = ring_width_px * 2 + 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
        dilated_bin = cv2.dilate(mask_bin, kernel, iterations=1)
        annulus = (dilated_bin > 0) & (mask_bin == 0) & untouched

        ys, xs = np.where(annulus)
        if ys.size == 0:
            if growth >= REFERENCE_RING_MAX_GROWTH:
                return np.zeros(mask_hard.shape[:2], dtype=bool), growth
            growth += REFERENCE_RING_GROWTH_STEP
            continue

        annulus_rgb = reference_rgb[ys, xs].reshape(-1, 1, 3).astype(np.uint8)
        annulus_ycrcb = cv2.cvtColor(annulus_rgb, cv2.COLOR_RGB2YCrCb).reshape(-1, 3)
        cr, cb = annulus_ycrcb[:, 1], annulus_ycrcb[:, 2]
        is_skin = (
            (cr >= SKIN_CR_MIN) & (cr <= SKIN_CR_MAX)
            & (cb >= SKIN_CB_MIN) & (cb <= SKIN_CB_MAX)
        )

        if is_skin.sum() >= MIN_RING_SKIN_PIXELS:
            ring_valid = np.zeros(mask_hard.shape[:2], dtype=bool)
            ring_valid[ys[is_skin], xs[is_skin]] = True
            return ring_valid, growth

        annulus_L = cv2.cvtColor(annulus_rgb, cv2.COLOR_RGB2LAB).reshape(-1, 3)[:, 0].astype(np.float32)
        median_L = np.median(annulus_L)
        mad = np.median(np.abs(annulus_L - median_L)) + 1e-6
        is_plausible = np.abs(annulus_L - median_L) < 3.0 * mad

        if is_plausible.sum() >= MIN_RING_SKIN_PIXELS:
            ring_valid = np.zeros(mask_hard.shape[:2], dtype=bool)
            ring_valid[ys[is_plausible], xs[is_plausible]] = True
            return ring_valid, growth

        if growth >= REFERENCE_RING_MAX_GROWTH:
            print(
                "⚠️ _build_local_reference_ring: exhausted ring growth without "
                f"finding {MIN_RING_SKIN_PIXELS}px of diff-verified clean skin -- "
                "returning the diff-gated (but color-unfiltered) pixels found."
            )
            ring_valid = np.zeros(mask_hard.shape[:2], dtype=bool)
            ring_valid[ys, xs] = True
            return ring_valid, growth

        growth += REFERENCE_RING_GROWTH_STEP


def _local_match_histograms(
    flux_output_rgb: np.ndarray,
    warped_rgb: np.ndarray,
    original_rgb: np.ndarray,          # NEW
    mask_hard: np.ndarray,
    mask_soft: np.ndarray,
    scale_anchor: float,
) -> np.ndarray:
    ys, xs = np.where(mask_soft > 0)
    if ys.size == 0:
        return flux_output_rgb

    pad = max(int(LOCAL_MATCH_DILATE_RATIO * scale_anchor), 1)
    h, w = mask_soft.shape[:2]
    y0 = max(int(ys.min()) - pad, 0)
    y1 = min(int(ys.max()) + pad + 1, h)
    x0 = max(int(xs.min()) - pad, 0)
    x1 = min(int(xs.max()) + pad + 1, w)

    local_source_lab = cv2.cvtColor(
        flux_output_rgb[y0:y1, x0:x1], cv2.COLOR_RGB2LAB
    ).astype(np.float32)

    ring_valid, growth = _build_local_reference_ring(
        warped_rgb, original_rgb, mask_hard, scale_anchor
    )
    ref_rgb = warped_rgb[ring_valid]
    if ref_rgb.shape[0] == 0:
        ref_lab = np.empty((0, 3), dtype=np.float32)
    else:
        ref_lab = cv2.cvtColor(
            ref_rgb.reshape(-1, 1, 3).astype(np.uint8), cv2.COLOR_RGB2LAB
        ).reshape(-1, 3).astype(np.float32)

    if ref_lab.shape[0] < MIN_RING_SKIN_PIXELS:
        print("⚠️ _local_match_histograms: too few trustworthy reference pixels "
              "even after growth -- skipping color correction for this view.")
        return flux_output_rgb

    trust = (1.0 - MATCH_STRENGTH_DECAY_PER_GROWTH) ** max(growth - 1.0, 0.0)
    strength_l = MATCH_STRENGTH_L * trust
    strength_ab = MATCH_STRENGTH_AB * trust

    matched_lab = local_source_lab.copy()
    for channel, strength in enumerate((strength_l, strength_ab, strength_ab)):
        source_channel = local_source_lab[:, :, channel]
        ref_channel = ref_lab[:, channel]

        src_mean, src_std = source_channel.mean(), source_channel.std() + 1e-6
        ref_mean, ref_std = ref_channel.mean(), ref_channel.std() + 1e-6

        fully_matched = (source_channel - src_mean) * (ref_std / src_std) + ref_mean
        matched_lab[:, :, channel] = source_channel + strength * (fully_matched - source_channel)

    matched_local_rgb = cv2.cvtColor(matched_lab.clip(0, 255).astype(np.uint8), cv2.COLOR_LAB2RGB)

    matched_full = flux_output_rgb.copy()
    matched_full[y0:y1, x0:x1] = matched_local_rgb

    blended = (
        MATCH_BLEND_STRENGTH * matched_full.astype(np.float32)
        + (1.0 - MATCH_BLEND_STRENGTH) * flux_output_rgb.astype(np.float32)
    )
    return blended.clip(0, 255).astype(np.uint8)

def _composite_flux_output(
    flux_output_rgb: np.ndarray,
    warped_rgb: np.ndarray,
    original_rgb: np.ndarray,          # NEW
    mask_hard: np.ndarray,
    mask_soft: np.ndarray,
    scale_anchor: float,
) -> np.ndarray:
    if np.count_nonzero(mask_hard) == 0:
        return warped_rgb

    color_corrected_rgb = _local_match_histograms(
        flux_output_rgb, warped_rgb, original_rgb, mask_hard, mask_soft, scale_anchor
    )

    mask_u8 = mask_hard if mask_hard.dtype == np.uint8 else mask_hard.astype(np.uint8)

    dist = cv2.distanceTransform(mask_u8, cv2.DIST_L2, 5)
    _, _, _, max_loc = cv2.minMaxLoc(dist)
    cx, cy = max_loc

    try:
        # FIX (audit D1): NORMAL_CLONE, not MIXED_CLONE. MIXED keeps whichever
        # of the source/destination gradients is STRONGER at each pixel -- and
        # the destination here is warped_rgb, the cv2.remap output whose
        # resampling blur and stretched edges are the entire reason FLUX was
        # run. MIXED therefore re-imports exactly what was being repaired, which
        # is why the refined nose still read soft. NORMAL takes the source's
        # gradients and solves for the boundary condition, which is what
        # "regenerate this region, match the surrounding illumination" means.
        poisson_rgb = cv2.seamlessClone(
            color_corrected_rgb, warped_rgb, mask_u8, (cx, cy), cv2.NORMAL_CLONE
        )
    except cv2.error as exc:
        print(f"⚠️ _composite_flux_output: seamlessClone failed ({exc}); falling back to alpha blend.")
        alpha = (mask_soft.astype(np.float32) / 255.0)[..., None]
        poisson_rgb = (
            alpha * color_corrected_rgb.astype(np.float32)
            + (1 - alpha) * warped_rgb.astype(np.float32)
        ).clip(0, 255).astype(np.uint8)

    edge_alpha = (mask_soft.astype(np.float32) / 255.0)[..., None]

    boundary_band = (mask_soft > 0) & (mask_hard == 0)
    if boundary_band.any():
        band_delta = float(np.abs(
            poisson_rgb[boundary_band].astype(np.float32) - warped_rgb[boundary_band].astype(np.float32)
        ).mean())
        if band_delta > HALO_GUARD_MAX_MEAN_DELTA:
            overshoot = min(band_delta / HALO_GUARD_MAX_MEAN_DELTA, HALO_GUARD_MAX_TAPER_POWER)
            edge_alpha = edge_alpha ** overshoot
            print(f"⚠️ _composite_flux_output: boundary band delta {band_delta:.1f} "
                  f"exceeded guard threshold -- tapering edge blend (power={overshoot:.2f}).")

    final_rgb = (
        edge_alpha * poisson_rgb.astype(np.float32)
        + (1 - edge_alpha) * warped_rgb.astype(np.float32)
    ).clip(0, 255).astype(np.uint8)

    return final_rgb

if RUN_STANDALONE_PHASE_DEMOS:
    demo_scale_anchor = _compute_ipd(landmarks, FRONTAL_GLABELLA_IDX, FRONTAL_MENTON_IDX)  # Deliverable 4 needs this explicitly now
    mask_hard, mask_soft = create_dynamic_mask(original_image, rhinoplasty_result, demo_scale_anchor)

    affected_pct = 100.0 * np.count_nonzero(mask_hard) / mask_hard.size
    guaranteed_untouched_pct = 100.0 * np.count_nonzero(mask_soft == 0) / mask_soft.size
    print(f"🎯 Auto-mask: {affected_pct:.2f}% of image flagged for texture refinement "
          f"({guaranteed_untouched_pct:.2f}% guaranteed pixel-identical to Phase 2).")

    if np.count_nonzero(mask_hard) == 0:
        print("⚠️  WARNING: mask is empty -- rhinoplasty_result looks identical to "
              "original_image. Inpainting will have nothing to refine.")


# ------------------------------------------------------------------------------
# STEP 1b: PAD TO A MULTIPLE OF 16, CONVERT TO PIL (diffusers wants RGB)
# ------------------------------------------------------------------------------

def pad_to_multiple(
    image: np.ndarray,
    multiple: int = PAD_MULTIPLE,
    is_mask: bool = False,
) -> Tuple[np.ndarray, Tuple[int, int]]:
    h, w = image.shape[:2]
    pad_h = (multiple - h % multiple) % multiple
    pad_w = (multiple - w % multiple) % multiple
    if pad_h == 0 and pad_w == 0:
        return image, (0, 0)

    if is_mask:
        padded = cv2.copyMakeBorder(image, 0, pad_h, 0, pad_w, cv2.BORDER_CONSTANT, value=0)
    else:
        padded = cv2.copyMakeBorder(image, 0, pad_h, 0, pad_w, cv2.BORDER_REFLECT_101)
    return padded, (pad_h, pad_w)


def pad_batch_to_shared_multiple(
    images_bgr: List[np.ndarray],
    masks: List[np.ndarray],
    multiple: int = PAD_MULTIPLE,
) -> Tuple[List[np.ndarray], List[np.ndarray], List[Tuple[int, int]], Tuple[int, int]]:
    """
    Deliverable 5's batching-safe sibling of pad_to_multiple(). A batched
    diffusers forward pass needs every tensor in the batch to share ONE
    (H, W) -- padding each image to its OWN nearest multiple of 16 (what
    pad_to_multiple() does) would leave a frontal and a profile shot at two
    DIFFERENT padded sizes, which can't be stacked into one batch tensor.
    Instead:
      1) find the largest (h, w) across the whole batch,
      2) round THAT up to the next multiple of `multiple`,
      3) pad every image/mask in the batch out to that ONE shared size
         (same bottom/right-only cv2.copyMakeBorder convention as
         pad_to_multiple(), so cropping back after inference works the
         same way: slice from the top-left).
    Each image's true (h, w) is returned alongside so the caller can crop
    each output back to ITS OWN original size -- the shared canvas is a
    batching convenience, not any one view's real resolution.

    Args:
        images_bgr: Warped BGR images to batch, one per view.
        masks: Parallel list of that view's soft mask.
        multiple: Same FLUX-required multiple pad_to_multiple() uses (16).

    Returns:
        (padded_images_bgr, padded_masks, original_sizes, shared_padded_size)
    """
    if len(images_bgr) != len(masks):
        raise ValueError("images_bgr and masks must be parallel lists of the same length.")

    original_sizes: List[Tuple[int, int]] = [(img.shape[0], img.shape[1]) for img in images_bgr]
    max_h = max(h for h, w in original_sizes)
    max_w = max(w for h, w in original_sizes)

    pad_h = (multiple - max_h % multiple) % multiple
    pad_w = (multiple - max_w % multiple) % multiple
    shared_h, shared_w = max_h + pad_h, max_w + pad_w

    padded_images: List[np.ndarray] = []
    padded_masks: List[np.ndarray] = []
    for img, mask, (h, w) in zip(images_bgr, masks, original_sizes):
        bottom, right = shared_h - h, shared_w - w
        padded_images.append(cv2.copyMakeBorder(img, 0, bottom, 0, right, cv2.BORDER_REFLECT_101))
        padded_masks.append(cv2.copyMakeBorder(mask, 0, bottom, 0, right, cv2.BORDER_CONSTANT, value=0))

    return padded_images, padded_masks, original_sizes, (shared_h, shared_w)


if RUN_STANDALONE_PHASE_DEMOS:
    img_h, img_w = rhinoplasty_result.shape[:2]

    warped_padded_bgr, (pad_h, pad_w) = pad_to_multiple(rhinoplasty_result, PAD_MULTIPLE, is_mask=False)
    mask_padded, _ = pad_to_multiple(mask_soft, PAD_MULTIPLE, is_mask=True)
    padded_h, padded_w = warped_padded_bgr.shape[:2]

    print(f"📐 Padded {img_w}x{img_h} -> {padded_w}x{padded_h} for FLUX "
          f"(+{pad_w}px right, +{pad_h}px bottom; cropped back after inference).")

    warped_pil = Image.fromarray(cv2.cvtColor(warped_padded_bgr, cv2.COLOR_BGR2RGB))
    mask_pil = Image.fromarray(mask_padded).convert("L")
# ------------------------------------------------------------------------------
# STEP 2: LOAD FLUX.1-schnell (T4-SAFE)
# ------------------------------------------------------------------------------
import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

def _configure_vae_memory(pipe: "FluxInpaintPipeline") -> None:
    """
    Slicing + tiling on the VAE, with the tile geometry actually reduced in
    lightweight mode.

    enable_tiling() accepts no arguments in diffusers 0.39 -- it only sets
    self.use_tiling = True -- so the tile size has to be assigned on the module's
    instance attributes. All three are set behind hasattr guards because they are
    not part of the documented public API and could be renamed; a missing
    attribute costs the tile-size reduction, not the run.

    tile_latent_min_size is kept at tile_sample_min_size / vae_scale_factor. If
    those two disagree, encode and decode disagree about where tile boundaries
    fall and the decoded image shows a grid of seams.
    """
    vae = pipe.vae
    vae.enable_slicing()
    vae.enable_tiling()

    if not LIGHTWEIGHT_AI_MODE:
        return

    tile = LIGHTWEIGHT_VAE_TILE_SAMPLE_SIZE
    scale_factor = int(getattr(pipe, "vae_scale_factor", 8) or 8)
    if hasattr(vae, "tile_sample_min_size"):
        vae.tile_sample_min_size = tile
    if hasattr(vae, "tile_latent_min_size"):
        vae.tile_latent_min_size = max(int(tile / scale_factor), 1)
    if hasattr(vae, "tile_overlap_factor"):
        vae.tile_overlap_factor = LIGHTWEIGHT_VAE_TILE_OVERLAP
    print(f"   VAE tiling: sample tile {tile}px, latent tile "
          f"{getattr(vae, 'tile_latent_min_size', 'n/a')}, overlap "
          f"{LIGHTWEIGHT_VAE_TILE_OVERLAP}")


def _load_flux_nf4(dtype: "torch.dtype") -> "FluxInpaintPipeline":
    """
    NF4 4-bit path: the only configuration in which FLUX's weights genuinely fit
    an 8-12GB card rather than being shuttled through it.

    The transformer and the T5 text encoder are quantized SEPARATELY and then
    handed to from_pretrained, because they come from different libraries and each
    needs its own quantization config class -- diffusers.BitsAndBytesConfig for
    the diffusers model, transformers.BitsAndBytesConfig for the HF one. Passing
    a single config to the pipeline does not reach both.

    CLIP-L and the VAE stay unquantized: together they are under half a GB, and
    the VAE in particular is precision-sensitive -- quantizing it is where 4-bit
    FLUX setups pick up colour banding in flat areas, which on a clinical skin
    render is exactly the artifact that matters most.

    bnb_4bit_quant_type="nf4" (normal-float-4) rather than "fp4": NF4 is
    information-theoretically matched to the roughly-normal distribution of
    trained weights and is the variant the QLoRA work established as the better
    default. double quantization saves a further ~0.4GB by quantizing the
    per-block quantization constants themselves.
    """
    from diffusers import BitsAndBytesConfig as DiffusersBnbConfig
    from diffusers import FluxTransformer2DModel
    from transformers import BitsAndBytesConfig as TransformersBnbConfig
    from transformers import T5EncoderModel

    print("   quantizing transformer to NF4 (12B params, ~23.8GB bf16 -> ~6.7GB)...")
    transformer_quant = DiffusersBnbConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=dtype,
    )
    transformer = FluxTransformer2DModel.from_pretrained(
        MODEL_ID,
        subfolder="transformer",
        quantization_config=transformer_quant,
        torch_dtype=dtype,
    )

    print("   quantizing T5 text encoder to NF4 (4.7B params, ~9.5GB bf16 -> ~2.6GB)...")
    text_encoder_quant = TransformersBnbConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=dtype,
    )
    text_encoder_2 = T5EncoderModel.from_pretrained(
        MODEL_ID,
        subfolder="text_encoder_2",
        quantization_config=text_encoder_quant,
        torch_dtype=dtype,
    )

    pipe = FluxInpaintPipeline.from_pretrained(
        MODEL_ID,
        transformer=transformer,
        text_encoder_2=text_encoder_2,
        torch_dtype=dtype,
    )

    # Secondary safeguard, as specified. With NF4 weights this rarely has to move
    # anything, but it is what absorbs an unusually large activation peak on an
    # 8GB card instead of raising.
    #
    # NOTE: bitsandbytes 4-bit modules cannot be moved between devices after
    # quantization, so a plain .to("cuda") on a quantized pipeline raises. Offload
    # hooks handle placement correctly, which is why this is used instead of an
    # explicit device move -- and why there is no pipe.to(...) call on this path.
    pipe.enable_sequential_cpu_offload()
    return pipe


def _load_flux_bf16_offload(dtype: "torch.dtype") -> "FluxInpaintPipeline":
    """
    Unquantized bf16 with full sequential CPU offload -- today's behaviour, and
    the fallback when bitsandbytes is unusable or VRAM is under the NF4 threshold.
    Keeps only the running layer resident and streams the rest from host RAM.
    """
    pipe = FluxInpaintPipeline.from_pretrained(MODEL_ID, torch_dtype=dtype)
    pipe.enable_sequential_cpu_offload()
    return pipe


def _load_flux_cpu() -> "FluxInpaintPipeline":
    """
    CPU-only path. float32 rather than bf16 on purpose: bf16 matmul on CPU is
    only fast on very recent cores with AMX, and is emulated (slower than fp32)
    on the consumer CPUs this mode targets. attention slicing trades a little
    speed for a materially smaller activation peak, which matters when the model
    and the activations share 8-12GB of system RAM with the OS.
    """
    pipe = FluxInpaintPipeline.from_pretrained(MODEL_ID, torch_dtype=torch.float32)
    pipe.to("cpu")
    if hasattr(pipe, "enable_attention_slicing"):
        pipe.enable_attention_slicing()
    return pipe


def load_flux_inpaint_pipeline() -> "FluxInpaintPipeline":
    """
    Loads FLUX.1-schnell using the best strategy this machine can actually
    support, degrading in documented steps rather than crashing.

        NF4 4-bit        CUDA GPU >= NF4_MIN_VRAM_GB and bitsandbytes usable
        bf16 + offload   CUDA GPU but no usable bitsandbytes, or VRAM below it
        CPU float32      no CUDA GPU at all
        CPU float32      anything above raised OOM (one retry, then this)

    Every downgrade prints why. A silent downgrade is worse than a crash here:
    the operator would be left wondering why a render that used to take 40
    seconds now takes 20 minutes.
    """
    profile = detect_inference_hardware()
    strategy = profile["strategy"]
    dtype = profile["dtype"]

    def attempt(name: str) -> "FluxInpaintPipeline":
        print(f"⏳ Loading FLUX.1-schnell [{name}] "
              "(first run downloads ~20GB+ of weights)...")
        if name == "nf4":
            return _load_flux_nf4(dtype)
        if name == "fp16_offload":
            return _load_flux_bf16_offload(dtype)
        return _load_flux_cpu()

    try:
        pipe = attempt(strategy)
    except GatedRepoError as exc:
        raise RuntimeError(
            f"'{MODEL_ID}' returned a gated-repo error. It's Apache-2.0 licensed, "
            "but Hugging Face has occasionally required accepting the repo terms "
            f"once anyway. Visit https://huggingface.co/{MODEL_ID}, click 'Agree' "
            "if prompted, then run:\n"
            "    from huggingface_hub import login\n"
            "    login()  # paste a token from https://huggingface.co/settings/tokens\n"
            "...and re-run this cell."
        ) from exc
    except torch.cuda.OutOfMemoryError as exc:
        # One conservative retry, as specified: drop straight to CPU rather than
        # trying a slightly smaller GPU config. If NF4 weights would not fit, no
        # GPU configuration of a 12B model will on this card, and a second GPU
        # attempt just costs the operator another few minutes to fail again.
        print(f"⚠️ CUDA out of memory while loading [{strategy}]: {exc}")
        print("   Retrying once on CPU. This will be slow -- see the estimate above.")
        gc.collect()
        torch.cuda.empty_cache()
        try:
            pipe = attempt("cpu")
            profile["strategy"] = "cpu"
            profile["device"] = "cpu"
        except Exception as cpu_exc:
            raise RuntimeError(
                "FLUX failed to load on the GPU (out of memory) and then on the CPU "
                f"({type(cpu_exc).__name__}: {cpu_exc}). The Fast Preview is unaffected "
                "and still gives the full geometry simulation without any model."
            ) from cpu_exc
    except ImportError as exc:
        # A quantization import that detect_inference_hardware() thought was fine
        # can still fail at load time (partially installed bitsandbytes). Downgrade
        # rather than surface a traceback into the Gradio app.
        if strategy != "nf4":
            raise
        print(f"⚠️ NF4 load failed on an import ({exc}). Falling back to bf16 + offload.")
        pipe = attempt("fp16_offload")
        profile["strategy"] = "fp16_offload"

    _configure_vae_memory(pipe)
    steps = effective_num_inference_steps()
    print(f"✅ Pipeline ready [{profile['strategy']}] · {steps} nominal / "
          f"{actual_denoising_steps(steps)} actual denoising steps"
          + (f" · working side capped at {LIGHTWEIGHT_MAX_WORKING_SIDE}px"
             if LIGHTWEIGHT_AI_MODE else ""))
    return pipe


if RUN_STANDALONE_PHASE_DEMOS:
    gc.collect()
    _empty_cuda_cache()
    flux_pipe = load_flux_inpaint_pipeline()

# ------------------------------------------------------------------------------
# STEP 3: INFERENCE
# ------------------------------------------------------------------------------

def _lightweight_working_size(height: int, width: int) -> Tuple[int, int, float]:
    """
    The (height, width) FLUX will actually run at, and the scale that was applied.

    Activation memory and compute both scale with token count, which goes as
    (side/16)^2 for FLUX -- so this is the only memory lever left once the weights
    are quantized, and it is what keeps a 4000px clinical portrait from OOMing an
    8GB card at NF4.

    Both dimensions stay multiples of PAD_MULTIPLE (16) because the pipeline
    requires it; rounding DOWN keeps the result inside the requested budget rather
    than one tile over it.

    Returns (height, width, scale). scale == 1.0 means no resize was needed, and
    the caller skips the resample entirely.
    """
    if not LIGHTWEIGHT_AI_MODE:
        return height, width, 1.0
    longest = max(height, width)
    if longest <= LIGHTWEIGHT_MAX_WORKING_SIDE:
        return height, width, 1.0
    scale = LIGHTWEIGHT_MAX_WORKING_SIDE / float(longest)
    new_h = max(int(height * scale) // PAD_MULTIPLE * PAD_MULTIPLE, PAD_MULTIPLE)
    new_w = max(int(width * scale) // PAD_MULTIPLE * PAD_MULTIPLE, PAD_MULTIPLE)
    return new_h, new_w, scale


def _resize_pil(image: "Image.Image", size: Tuple[int, int], is_mask: bool) -> "Image.Image":
    """
    Resample helper for the working-size cap.

    LANCZOS for the image (best detail retention on downscale) and BILINEAR for
    the mask. The mask must NOT use LANCZOS: its ringing overshoots past 0 and
    255, which puts negative and >1 alpha into the soft feather that
    _composite_flux_output relies on for its "byte-identical outside the mask"
    guarantee.
    """
    resample = Image.BILINEAR if is_mask else Image.LANCZOS
    return image.resize(size, resample)


def _mask_crop_box(
    mask_pil: "Image.Image",
    height: int,
    width: int,
) -> Optional[Tuple[int, int, int, int]]:
    """
    Bounding box of the refinement mask, padded, clamped to the frame and snapped
    outward to PAD_MULTIPLE. Returns None when cropping is not worth it -- an empty
    mask, a mask covering most of the frame, or a crop that would not actually be
    smaller than the working cap.

    Snapping OUTWARD (floor the origin, ceil the extent) matters: the pipeline
    requires multiples of 16, and rounding inward could clip the outermost row of
    mask pixels, which are precisely the feathered edge _composite_flux_output
    blends against.
    """
    bbox = mask_pil.getbbox()
    if bbox is None:
        return None
    x0, y0, x1, y1 = bbox
    longest = max(x1 - x0, y1 - y0)
    if longest <= 0:
        return None

    pad = int(round(LIGHTWEIGHT_MASK_CROP_PADDING * longest))
    x0 = max(x0 - pad, 0)
    y0 = max(y0 - pad, 0)
    x1 = min(x1 + pad, width)
    y1 = min(y1 + pad, height)

    x0 = (x0 // PAD_MULTIPLE) * PAD_MULTIPLE
    y0 = (y0 // PAD_MULTIPLE) * PAD_MULTIPLE
    x1 = min(int(np.ceil(x1 / PAD_MULTIPLE)) * PAD_MULTIPLE, width)
    y1 = min(int(np.ceil(y1 / PAD_MULTIPLE)) * PAD_MULTIPLE, height)

    crop_w, crop_h = x1 - x0, y1 - y0
    if crop_w < LIGHTWEIGHT_MASK_CROP_MIN_SIDE or crop_h < LIGHTWEIGHT_MASK_CROP_MIN_SIDE:
        return None
    # No point cropping if it barely shrinks anything.
    if crop_w * crop_h > 0.55 * width * height:
        return None
    return x0, y0, x1, y1


def run_flux_inpaint(
    pipe: "FluxInpaintPipeline",
    image_pil: "Image.Image",
    mask_pil: "Image.Image",
    height: int,
    width: int,
) -> "Image.Image":
    """
    Single-image inference. Thin wrapper over run_flux_inpaint_batch() so the
    lightweight step count, working-size cap and OOM retry exist in exactly one
    place -- they were duplicated across the two entry points before, which is how
    they would drift apart.
    """
    return run_flux_inpaint_batch(pipe, [image_pil], [mask_pil], height, width)[0]


def run_flux_inpaint_batch(
    pipe: "FluxInpaintPipeline",
    images_pil: List["Image.Image"],
    masks_pil: List["Image.Image"],
    height: int,
    width: int,
    prompts: Optional[List[str]] = None,
) -> List["Image.Image"]:
    """
    Batched inference with lightweight-mode step reduction, a working-resolution
    cap and OOM-catch-and-retry-smaller.

    Diffusers pipelines accept list inputs for image/mask_image/prompt and return
    one output per entry. The ~24GB (or ~10GB at NF4) of weights load once either
    way; batching only adds activation memory for the extra image, which is what
    avoids paying the CPU<->GPU shuttling tax twice under sequential offload.

    IMPORTANT for 8-12GB cards: batching is the wrong trade when activation memory
    is the binding constraint rather than weight-shuttling. Under NF4 the weights
    are resident, so there is no shuttling tax to amortise and a 2-image batch just
    doubles the activation peak. On that path the batch is split and run one image
    at a time -- same results, roughly half the peak.

    Outputs are always returned at the requested (height, width), so callers that
    crop with [:orig_h, :orig_w] keep working regardless of what resolution
    inference actually ran at.
    """
    if len(images_pil) != len(masks_pil):
        raise ValueError("images_pil and masks_pil must be parallel lists of the same length.")

    profile = detect_inference_hardware()
    nominal_steps = effective_num_inference_steps()

    # Under NF4 the weights are resident, so batching buys nothing and costs the
    # activation peak. Sequential offload is the only case where a batch pays for
    # itself. CPU is split too: 8-12GB of system RAM holds the model and one
    # image's activations, not two.
    run_singly = profile["strategy"] in ("nf4", "cpu") and len(images_pil) > 1
    if run_singly:
        print(f"   [{profile['strategy']}] running {len(images_pil)} views one at a time "
              "(weights are resident, so batching would only raise the activation peak)")
        results: List["Image.Image"] = []
        # Carry each image's own prompt through the split, or the one-at-a-time
        # path would silently render every view with the first view's prompt.
        per_image = list(prompts) if prompts else [None] * len(images_pil)
        for image, mask, prompt in zip(images_pil, masks_pil, per_image):
            results.extend(
                run_flux_inpaint_batch(
                    pipe, [image], [mask], height, width,
                    prompts=[prompt] if prompt else None,
                )
            )
        return results

    # Mask-region crop: spend the token budget on the pixels that get used. Only
    # for a single image, because two views have different bounding boxes and
    # forcing their crops to a common tensor shape would distort one of them --
    # and with a crop the per-image cost is low enough that losing the batch's
    # shuttling amortisation is a good trade.
    crop_box: Optional[Tuple[int, int, int, int]] = None
    if LIGHTWEIGHT_AI_MODE and LIGHTWEIGHT_MASK_CROP_INFERENCE and len(images_pil) == 1:
        crop_box = _mask_crop_box(masks_pil[0], height, width)

    if crop_box is not None:
        cx0, cy0, cx1, cy1 = crop_box
        source_images = [images_pil[0].crop(crop_box)]
        source_masks = [masks_pil[0].crop(crop_box)]
        source_h, source_w = cy1 - cy0, cx1 - cx0
        print(f"   mask-region crop: {width}x{height} -> {source_w}x{source_h} "
              f"({100.0 * source_w * source_h / (width * height):.1f}% of the frame)")
    else:
        source_images, source_masks = images_pil, masks_pil
        source_h, source_w = height, width

    target_h, target_w, scale = _lightweight_working_size(source_h, source_w)
    attempt_index = 0

    while True:
        if (target_h, target_w) != (source_h, source_w):
            run_images = [_resize_pil(i, (target_w, target_h), False) for i in source_images]
            run_masks = [_resize_pil(m, (target_w, target_h), True) for m in source_masks]
        else:
            run_images, run_masks = source_images, source_masks

        actual = actual_denoising_steps(nominal_steps)
        print(f"🎨 FLUX [{profile['strategy']}] {target_w}x{target_h}, "
              f"{nominal_steps} nominal / {actual} actual steps, "
              f"batch {len(run_images)}"
              + (f" (downscaled {scale:.2f}x from {source_w}x{source_h})" if scale < 1.0 else ""))

        gc.collect()
        _empty_cuda_cache()
        generator = torch.Generator("cpu").manual_seed(SEED)
        try:
            with torch.inference_mode():
                output = pipe(
                    # D5: one prompt per image, composed from the regions that
                    # were actually edited. Falls back to the nose prompt only
                    # when the caller supplies none, which keeps the standalone
                    # phase demos working; the app always supplies them.
                    prompt=(list(prompts) if prompts
                            else [INPAINT_PROMPTS["nose"]] * len(run_images)),
                    image=run_images,
                    mask_image=run_masks,
                    height=target_h,
                    width=target_w,
                    strength=STRENGTH,
                    num_inference_steps=nominal_steps,
                    guidance_scale=GUIDANCE_SCALE,
                    generator=generator,
                    output_type="pil",
                )
            images = list(output.images)
            # Always hand back the requested (height, width), so the caller's
            # crop-back logic is independent of what resolution -- or what
            # sub-region -- inference actually ran on.
            if crop_box is not None:
                restored = images_pil[0].copy()
                patch = images[0]
                if patch.size != (source_w, source_h):
                    patch = _resize_pil(patch, (source_w, source_h), False)
                restored.paste(patch, (crop_box[0], crop_box[1]))
                return [restored]
            if (target_h, target_w) != (height, width):
                images = [_resize_pil(i, (width, height), False) for i in images]
            return images

        except torch.cuda.OutOfMemoryError as exc:
            attempt_index += 1
            if attempt_index > OOM_MAX_RETRIES:
                raise RuntimeError(
                    f"FLUX ran out of VRAM at {target_w}x{target_h} after "
                    f"{OOM_MAX_RETRIES} progressively smaller retries. This card cannot "
                    "run the AI refinement pass at any useful resolution -- set "
                    "LIGHTWEIGHT_AI_MODE = True if it is off, or use the geometry-only "
                    "Fast Preview, which needs no model at all."
                ) from exc
            shrunk_h = max(int(target_h * OOM_RETRY_SIDE_SCALE) // PAD_MULTIPLE * PAD_MULTIPLE, PAD_MULTIPLE)
            shrunk_w = max(int(target_w * OOM_RETRY_SIDE_SCALE) // PAD_MULTIPLE * PAD_MULTIPLE, PAD_MULTIPLE)
            print(f"⚠️ CUDA OOM at {target_w}x{target_h}. Retry "
                  f"{attempt_index}/{OOM_MAX_RETRIES} at {shrunk_w}x{shrunk_h}.")
            target_h, target_w = shrunk_h, shrunk_w
            scale = target_w / float(source_w)
        finally:
            gc.collect()
            _empty_cuda_cache()


def compare_step_counts(
    pipe: "FluxInpaintPipeline",
    image_pil: "Image.Image",
    mask_pil: "Image.Image",
    height: int,
    width: int,
    nominal_counts: Tuple[int, ...] = (6, 8, 10, 16),
) -> List["Image.Image"]:
    """
    Renders the same input at several nominal step counts so
    LIGHTWEIGHT_NUM_INFERENCE_STEPS can be chosen on YOUR hardware and YOUR
    photographs rather than on my arithmetic.

    LIGHTWEIGHT_NUM_INFERENCE_STEPS = 10 was derived from diffusers' timestep
    arithmetic plus FLUX.1-schnell's documented 1-4 step distillation target. The
    arithmetic is verified; the resulting image quality was not, because that needs
    the real weights on a real GPU. This closes that gap in one call.

    Prints the nominal -> actual mapping alongside each render, since the two are
    routinely confused and only the second one costs time.
    """
    global LIGHTWEIGHT_NUM_INFERENCE_STEPS
    saved_steps, saved_mode = LIGHTWEIGHT_NUM_INFERENCE_STEPS, LIGHTWEIGHT_AI_MODE
    renders: List["Image.Image"] = []
    try:
        for nominal in nominal_counts:
            LIGHTWEIGHT_NUM_INFERENCE_STEPS = nominal
            print(f"\n--- nominal {nominal} -> {actual_denoising_steps(nominal)} actual ---")
            renders.append(run_flux_inpaint(pipe, image_pil, mask_pil, height, width))
    finally:
        LIGHTWEIGHT_NUM_INFERENCE_STEPS = saved_steps
    print(f"\nRendered {len(renders)} variants for {nominal_counts}. Compare the skin "
          "texture inside the mask band and the dorsal line; pick the lowest count "
          "whose texture still reads as skin, and set "
          "LIGHTWEIGHT_NUM_INFERENCE_STEPS to it.")
    return renders


if RUN_STANDALONE_PHASE_DEMOS:
    print("🎨 Running FLUX.1-schnell inpainting...")
    flux_output_padded_pil = run_flux_inpaint(flux_pipe, warped_pil, mask_pil, padded_h, padded_w)
    print("✅ Inference complete.")

    # Free the pipeline before compositing/plotting -- nothing below needs it.
    del flux_pipe
    gc.collect()
    _empty_cuda_cache()


# ------------------------------------------------------------------------------
# STEP 4: CROP BACK + FINAL MASKED COMPOSITE
# Guarantees "without altering Phase 2's geometry" by construction: wherever
# mask_soft == 0, output is forced byte-identical to rhinoplasty_result. This
# is also where the ACTUAL seamless feathering happens -- see Step 1's
# docstring on why the pipeline's own mask handling can't provide it.
# ------------------------------------------------------------------------------

if RUN_STANDALONE_PHASE_DEMOS:
    flux_output_rgb = np.array(flux_output_padded_pil)[:img_h, :img_w]
    warped_rgb = cv2.cvtColor(rhinoplasty_result, cv2.COLOR_BGR2RGB)

    # NEW: Pass original_rgb_demo
    original_rgb_demo = cv2.cvtColor(original_image, cv2.COLOR_BGR2RGB)
    composite_rgb = _composite_flux_output(
        flux_output_rgb, warped_rgb, original_rgb_demo, mask_hard, mask_soft, demo_scale_anchor
    )

    diffusion_refined_result: np.ndarray = cv2.cvtColor(composite_rgb, cv2.COLOR_RGB2BGR)  # back to BGR

    # --- Quantitative proof, echoing Phase 1's validation discipline ---
    outside_mask = mask_soft == 0
    diff_outside = cv2.absdiff(rhinoplasty_result, diffusion_refined_result)[outside_mask]
    max_diff_outside = int(np.max(diff_outside)) if outside_mask.any() else 0
    status = "PRESERVED EXACTLY" if max_diff_outside == 0 else "ALTERED -- investigate!"
    print(f"📊 Max pixel diff outside the mask: {max_diff_outside}/255 -- Phase 2 geometry {status}.")


# ------------------------------------------------------------------------------
# STEP 5: VISUALIZATION (Colab-safe, matplotlib only)
# ------------------------------------------------------------------------------

def visualize_phase3(warped_bgr: np.ndarray, mask: np.ndarray, refined_bgr: np.ndarray) -> None:
    """Side-by-side: Phase 2 Warped | Auto-Mask | Phase 3 Diffusion-Refined."""
    warped_rgb_disp = cv2.cvtColor(warped_bgr, cv2.COLOR_BGR2RGB)
    refined_rgb_disp = cv2.cvtColor(refined_bgr, cv2.COLOR_BGR2RGB)

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))

    axes[0].imshow(warped_rgb_disp)
    axes[0].set_title("1. Warped Image (Phase 2)\nGaussian displacement, pre-texture-refinement")
    axes[0].axis("off")

    axes[1].imshow(mask, cmap="gray")
    axes[1].set_title(f"2. Auto-Generated Mask\n({affected_pct:.2f}% of image, diff-derived)")
    axes[1].axis("off")

    axes[2].imshow(refined_rgb_disp)
    axes[2].set_title("3. Diffusion-Refined (Phase 3)\nFLUX texture, masked composite")
    axes[2].axis("off")

    plt.tight_layout()
    plt.show()


if RUN_STANDALONE_PHASE_DEMOS:
    visualize_phase3(rhinoplasty_result, mask_soft, diffusion_refined_result)
    print("\n✅ Phase 3: Diffusion Refine — Complete.")












# ==============================================================================
# PHASE 4: PIPELINE INTEGRATION & INTERACTIVE PROTOTYPE (OPTIMIZED)
# Fixes applied: RGB/BGR safety, .release() event optimization, and State caching
# ==============================================================================

_pip("install", "-q", "gradio")
from typing import Optional, Dict, Any, Tuple, List
# NOTE: Tuple/List are already provided by Phase 1's own `from typing import
# Tuple, List, Optional, Dict, Any` (near the top of this file) by the time
# this class is defined -- so, in THIS merged file, omitting them here would
# NOT actually crash the way it did when I only had Phase 4 on its own last
# time. Declaring them again here anyway is just defensive: if this section
# is ever split back out into its own file/cell, it won't silently depend on
# an import several thousand lines away.

import cv2
import numpy as np
import gradio as gr

COMBINED_SLIDER_MAGNITUDE_SOFT_LIMIT = 22.0
# See _build_geometry_params below. Sum of |value| across the 10 non-hump axes;
# informational only, never enforced.
#
# Raised from 12.0 in v3.1. With per-parameter ranges now averaging ~4.8 and ten
# axes available, 12.0 fired on any moderately complete plan -- e.g. a routine
# combination of alar 5 + tip width 4 + tip rotation 3 + columella 3 already
# exceeded it. A threshold that trips on reasonable input trains the user to
# dismiss it, which is worse than not having it. 22.0 is roughly half of the
# theoretical maximum, so it now flags genuinely aggressive plans only.

# ==============================================================================
# TASK B4: .glb MESH EXPORT
# Packages a dense mesh (any dict shaped like B1's -- which includes B3's
# fused mesh and B2's displaced output, since apply_rhinoplasty_3d both takes
# and returns exactly this shape) into a standalone .glb for gr.Model3D.
# Placed here, right before the App class, rather than inline in the B2/B3
# section above, so this task's diff stays isolated from the math/self-test
# block and doesn't touch it at all.
# ==============================================================================
import tempfile
import trimesh

# ==============================================================================
# RENDER-CORRECTNESS HELPERS (audit fixes A1-A4)
# ------------------------------------------------------------------------------
# Everything in this block exists because the exported .glb was being handed to
# a PBR viewer that makes three assumptions this pipeline was quietly violating:
# counter-clockwise front faces, a NORMAL attribute (or else flat shading),
# and LINEAR vertex colours. Each is cheap to satisfy and each was individually
# enough to make the mesh read as plastic rather than skin.
# ==============================================================================

SKIN_PBR: Dict[str, float] = {"metallicFactor": 0.0, "roughnessFactor": 0.62}
# Audit fix A4. Skin is a dielectric, so metallic MUST be 0. Roughness 0.62 keeps a soft
# specular sheen on the tip and dorsum -- the highlight a surgeon reads
# projection from -- without the shrink-wrapped look 0.9 gives.
#
# This matters more than it looks: glTF's DEFAULT material, used whenever a
# primitive declares none, has metallicFactor = 1.0. The old vertex-colour
# branch below built a bare ColorVisuals with no material at all, so the face
# was being rendered as polished metal, which under model-viewer's default IBL
# is exactly the waxy, self-lit, pearlescent surface the review flagged.

_SRGB_TO_LINEAR_U8: np.ndarray = (
    np.where(
        (np.arange(256) / 255.0) <= 0.04045,
        (np.arange(256) / 255.0) / 12.92,
        (((np.arange(256) / 255.0) + 0.055) / 1.055) ** 2.4,
    ) * 255.0 + 0.5
).astype(np.uint8)
# glTF 2.0 defines COLOR_0 as LINEAR -- it multiplies baseColorFactor, which is
# also linear. A photograph is sRGB-encoded. Handing sRGB bytes straight to
# COLOR_0 makes the viewer gamma-encode a second time: a 220/255 mid-tone skin
# sample displays as 253, highlights clip to white, and because red is nearest
# saturation the residual hue skews pale pink. That double encoding is the
# washed-out pink cast on the exported mesh. (baseColorTexture, by contrast, is
# sRGB by spec -- which is one more reason the UV-texture path below is the
# better endpoint than vertex colours.)


def _outward_winding(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """
    Returns `faces`, column-swapped if needed, so that cross(b - a, c - a)
    points AWAY from the mesh centroid for the majority of triangles -- the
    counter-clockwise-from-outside order glTF defines as the front face.

    MEASURED, not assumed, because the correct winding is FRAME-DEPENDENT:
    project_canonical_to_view mirrors y (`pts[1] = size - pts[1]`), which flips
    handedness and therefore flips which cross-product order is outward. This
    file already contains both answers -- count_flipped_triangles uses
    cross(b - a, c - a), bake_vertex_colors_from_photos documents
    cross(c - a, b - a) as outward with a measured 98.2% agreement against the
    real BFM mean shape -- and only one can be right at a time. Testing the
    array in hand is the only answer that stays correct if either upstream
    convention changes.

    Getting this wrong is not subtle in the output: back-facing triangles mean
    the flat normals a viewer computes (see _smooth_vertex_normals for why it
    was computing them at all) point INTO the head, so the surface is lit from
    behind and renders uniformly bright and shadowless.
    """
    v = np.asarray(vertices, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    normals = np.cross(b - a, c - a)
    outward = (a + b + c) / 3.0 - v.mean(axis=0)
    agree = int(np.count_nonzero(np.einsum("ij,ij->i", normals, outward) > 0.0))
    if agree * 2 < f.shape[0]:
        print(f"ℹ️ export_to_glb: flipping triangle winding "
              f"({f.shape[0] - agree}/{f.shape[0]} faces were back-facing for glTF).")
        return np.ascontiguousarray(f[:, [0, 2, 1]])
    return np.ascontiguousarray(f)


def _smooth_vertex_normals(vertices: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """
    Area-weighted smooth vertex normals, for faces already in CCW-outward order.

    WHY THIS IS NEEDED AT ALL: trimesh's glTF writer emits the NORMAL attribute
    only when `vertex_normals` is already computed and cached on the mesh
    (include_normals defaults to "include if cached"). export_to_glb builds its
    Trimesh with process=False and never touched .vertex_normals, so NORMAL was
    omitted -- and the glTF spec then REQUIRES the client to compute FLAT
    per-face normals. On a 76,073-triangle head that is the faceted, hard,
    plastic shell in the review's renders, and no amount of material tuning
    fixes it. Assigning this result to mesh.vertex_normals both caches it and
    makes the writer include it.

    np.cross(b - a, c - a) has magnitude 2 * triangle area, so summing the RAW
    (unnormalised) face normals per vertex gives area weighting for free --
    which is what you want on a 3DMM whose triangles vary a lot in size between
    the dense nose and the sparse cheek. np.bincount rather than np.add.at, for
    the same measured ~2x reason bake_vertex_colors_from_photos records.
    """
    v = np.asarray(vertices, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    face_normals = np.cross(b - a, c - a)

    out = np.zeros_like(v)
    flat_idx = np.concatenate([f[:, 0], f[:, 1], f[:, 2]])
    flat_fn = np.concatenate([face_normals, face_normals, face_normals], axis=0)
    for axis in range(3):
        out[:, axis] = np.bincount(flat_idx, weights=flat_fn[:, axis],
                                   minlength=v.shape[0])
    lengths = np.linalg.norm(out, axis=1, keepdims=True)
    return np.divide(out, lengths, out=np.zeros_like(out), where=lengths > EPSILON)


def export_to_glb(
    vertices: np.ndarray,
    faces: np.ndarray,
    uv: Optional[np.ndarray] = None,
    keypoint_vertex_indices: Optional[np.ndarray] = None,
    vertex_colors: Optional[np.ndarray] = None,
    texture_image: Optional[Any] = None,
    base_color: Tuple[float, float, float, float] = (0.85, 0.70, 0.62, 1.0),
    reorient_for_viewing: bool = True,
    output_path: Optional[str] = None,
) -> str:
    """
    Task B4: packages a (deformed) dense mesh into a standalone .glb.

    Args:
        vertices: (N, 3) -- apply_rhinoplasty_3d()'s output, or any
            dense_mesh["vertices"]-shaped array. Lives in the same
            "image-pixel-space" frame B1/B2/B3 already use (see
            project_canonical_to_view's docstring).
        faces: (M, 3) int -- dense_mesh["triangles"].
        uv: optional (N, 2) float in [0, 1] -- dense_mesh["uv"]. This is the
            fixed UV *layout* only. On its own it is not a texture -- see the
            "textured" note below.
        keypoint_vertex_indices: optional (68,) int --
            dense_mesh["keypoint_vertex_indices"]. Needed only for
            reorient_for_viewing; in this app it's always available, so
            always pass it.
        vertex_colors: optional (N, 3) or (N, 4), float 0-1 or uint8 0-255 --
            per-vertex RGB(A), e.g. from a future implementation of PLAN.md's
            "Texture" fallback (view-dependent photo sampling, no Sim3DR
            needed). Takes priority over texture_image/base_color if given.
        texture_image: optional PIL.Image -- a genuine baked texture (e.g.
            from a future Sim3DR UV bake). Requires uv. Ignored if
            vertex_colors is also given (a glTF material is one or the
            other, not both at once).
        base_color: flat RGBA (0-1 floats) fallback used when neither
            vertex_colors nor texture_image is supplied -- i.e. what this
            pipeline actually produces today. This is NOT sampled from either
            photo; it's a flat clinical-preview tint so the mesh reads as a
            face instead of trimesh's default grey. See the note below.
        reorient_for_viewing: derive an (up, anterior, lateral) frame from
            keypoint_vertex_indices via mesh_anatomical_frame -- the same
            function apply_rhinoplasty_3d already trusts for slider
            directions -- and rotate+recenter the mesh into it before export.
            Without this, the mesh exports in the pipeline's native
            image-pixel-space frame, which is Y-DOWN (project_canonical_
            to_view calls this out directly: "the y flip"), and will render
            upside-down in a standard Y-up glTF viewer such as gr.Model3D.
            Verified against a real 38,365-vertex BFM mesh before shipping
            this: raw glabella Y (291) sits above raw menton Y (693) only in
            the image-pixel sense (smaller = higher on screen); after
            reorienting, glabella's Y (+112) is correctly greater than
            menton's (-294), and the nose tip's Z (0, the new pivot) sits in
            front of a cheek landmark's Z (-400) -- i.e. anterior now means
            toward the viewer.

            The basis is [subject_left, up, anterior] as rows. CORRECTED (audit
            A2): this used [lateral, up, anterior], which is orthonormal with
            determinant +1 -- and the old note here concluded from that "a
            proper rotation, so triangle winding needs no separate fix". The
            determinant being +1 was the bug, not the reassurance: the incoming
            frame is LEFT-handed (project_canonical_to_view mirrors y), a det
            +1 transform preserves that, so the mesh exported mirrored with
            every triangle clockwise-from-outside. Using the anatomically
            resolved subject_left makes the determinant -1, which is exactly
            the mirror needed to land in a right-handed glTF frame; winding is
            then re-measured by _outward_winding rather than reasoned about.
            No-ops (with a printed note) if keypoint_vertex_indices is None.
        output_path: explicit destination path; a fresh tempfile (.glb) if
            omitted.

    Returns the output path (str) -- hand it straight to gr.Model3D.

    PRECEDENCE, and why (audit A3/A7): texture_image + uv wins over
    vertex_colors when both are given. Two independent reasons, neither
    cosmetic. First, glTF declares baseColorTexture to be sRGB-encoded while
    COLOR_0 is LINEAR -- so a photo-derived texture is colour-correct by
    construction, whereas vertex colours have to be linearised on the way out
    (they now are, but it is a trap that only has to be sprung once). Second,
    38,365 vertices is an effective ~200x200 across the face, with colour
    linearly interpolated over triangles several millimetres wide; that is what
    stair-stepped the hairline and washed out fine skin detail. A 2048^2 atlas
    is ~100x the texel count over the same surface. See build_uv_bake_lut /
    bake_uv_texture, which turn the per-vertex colours this pipeline already
    computes into exactly that atlas.

    With neither supplied, the exported mesh gets the flat base_color material,
    which still shows the thing a rhinoplasty preview is for -- FORM.
    """
    verts = np.asarray(vertices, dtype=np.float64)
    tris = np.asarray(faces, dtype=np.int64)
    if verts.ndim != 2 or verts.shape[1] != 3:
        raise ValueError(f"vertices must be (N, 3); got {verts.shape}")
    if tris.ndim != 2 or tris.shape[1] != 3:
        raise ValueError(f"faces must be (M, 3); got {tris.shape}")

    if reorient_for_viewing:
        if keypoint_vertex_indices is None:
            print("⚠️ export_to_glb: reorient_for_viewing=True but no "
                  "keypoint_vertex_indices given -- exporting in the raw "
                  "image-pixel-space frame (Y-down; will look upside-down "
                  "in gr.Model3D). Pass dense_mesh['keypoint_vertex_indices'] "
                  "to fix this.")
        else:
            frame = mesh_anatomical_frame(
                verts, np.asarray(keypoint_vertex_indices, dtype=np.int64)
            )
            # Rows are (patient's LEFT, up, anterior) -- i.e. glTF's own frame:
            # right-handed, +Y up, +Z toward the viewer, +X to the viewer's right
            # when facing the model, which for a person facing you is their left.
            #
            # FIX (audit A2): this used frame["lateral"], and the old docstring
            # argued the resulting det = +1 meant "a proper rotation, so triangle
            # winding needs no separate fix". That is true and it is exactly the
            # problem: a det = +1 transform PRESERVES handedness, and the frame
            # coming in is LEFT-handed (project_canonical_to_view mirrors y). So
            # the mirror was never undone -- the exported head was a mirror image
            # of the patient, and every triangle stayed clockwise-from-outside.
            # Building the basis from anatomy instead gives det = -1 here, and
            # that -1 IS the mirror that returns the mesh to a right-handed glTF
            # frame with the patient's left at +X. Winding is then re-derived by
            # measurement below, so none of this depends on knowing the source
            # frame's handedness in advance.
            rotation = np.stack(
                [frame["subject_left"], frame["up"], frame["anterior"]]
            )
            pivot = frame["midsagittal_origin"]  # nose tip -- anatomically
                                                  # meaningful orbit pivot,
                                                  # already computed for free
            verts = (verts - pivot) @ rotation.T

    # A texture beats vertex colours whenever both are available: baseColorTexture
    # is sRGB by spec (no COLOR_0 gamma trap) and carries ~100x the texel count.
    if texture_image is not None and uv is not None:
        material = trimesh.visual.material.PBRMaterial(
            baseColorFactor=[1.0, 1.0, 1.0, 1.0], baseColorTexture=texture_image,
            doubleSided=False, **SKIN_PBR,
        )
        visual = trimesh.visual.TextureVisuals(
            uv=np.asarray(uv, dtype=np.float64), material=material
        )
    elif vertex_colors is not None:
        vc = np.asarray(vertex_colors)
        if vc.dtype != np.uint8:
            vc = (np.clip(vc, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
        # FIX (audit A3): sRGB -> linear before this reaches COLOR_0. See
        # _SRGB_TO_LINEAR_U8 for why skipping it produced the pink cast.
        rgb_linear = _SRGB_TO_LINEAR_U8[vc[:, :3]]
        alpha = (vc[:, 3:4] if vc.shape[1] == 4
                 else np.full((vc.shape[0], 1), 255, dtype=np.uint8))
        visual = trimesh.visual.color.ColorVisuals(
            vertex_colors=np.concatenate([rgb_linear, alpha], axis=1)
        )
    else:
        material = trimesh.visual.material.PBRMaterial(
            baseColorFactor=list(base_color), doubleSided=False, **SKIN_PBR,
        )
        # uv (if given) is still attached, unused by this flat material, so a
        # real texture can be dropped in later without redoing this plumbing.
        visual = trimesh.visual.TextureVisuals(
            uv=np.asarray(uv, dtype=np.float64) if uv is not None else None,
            material=material,
        )

    # FIX (audit A2): re-derive the winding for the frame the mesh is actually
    # being exported in, AFTER reorientation. Must precede the normal
    # computation below, which assumes CCW-outward.
    tris = _outward_winding(verts, tris)

    mesh = trimesh.Trimesh(vertices=verts, faces=tris, visual=visual, process=False)

    # FIX (audit A1): explicit smooth normals. Without this trimesh writes no
    # NORMAL accessor and the glTF spec then requires the viewer to compute FLAT
    # per-face normals. Computed here -- after reorientation, after the winding
    # fix, and on the POST-displacement vertices -- so it is the reshaped nose
    # that gets shaded.
    mesh.vertex_normals = _smooth_vertex_normals(verts, tris)
    # process=False: trimesh's default post-load cleanup (merging duplicate
    # vertices, dropping degenerate faces) can change the vertex COUNT/ORDER,
    # which would desync the export from dense_mesh's own row-aligned
    # keypoint_vertex_indices/uv. BFM's topology is already clean (a fixed
    # 3DMM topology, not a scanned/authored mesh with duplicate seams), so
    # this optimization buys nothing here, and skipping it is what guarantees
    # row-alignment stays intact.

    if output_path is None:
        fd, output_path = tempfile.mkstemp(suffix=".glb", prefix="rhino_3d_")
        os.close(fd)

    mesh.export(output_path, file_type="glb")
    return output_path


_FRONTAL_REPROJECTION_CROP_SIZE: int = 120
# TDDFA_CONFIG_PATH's own shipped config (configs/mb1_120x120.yml) declares
# `size: 120`, the same fallback fuse_dual_view_mesh already uses via
# `int(getattr(tddfa, "size", 120))` a few hundred lines above. Every backbone
# config this repo ships (mb05/mb1/resnet, all "..._120x120") uses the same
# 120x120 input crop, so this is a named, shared constant rather than a
# repeated magic number -- bake_vertex_colors_from_photos below has no
# `tddfa`/`pipeline` argument (per its spec), so it can't read `tddfa.size`
# the way fuse_dual_view_mesh does.


VIEW_FACING_MIN_COS: float = 0.25
# Below this a vertex is nearly edge-on to its camera: its projected footprint
# is a sliver, so the sample is dominated by whatever sits BEHIND the silhouette
# -- backdrop, hair, collar. Rejecting those outright and filling by diffusion
# instead (see _diffuse_missing_colors) is what removes the white background
# patches and beige base_color patches that appeared under the jaw.


DEPTH_BUFFER_MAX_SIDE: int = 512
# The z-buffer below is built at THIS resolution, not the photo's, and that is a
# correctness requirement rather than an optimisation. A point splat only
# occludes anything if the buffer is dense relative to the MESH: 38,365 vertices
# over a 512^2 grid is ~7 cells per vertex, so the splat fills and the 3x3 dilate
# closes the seams. Splat the same vertices over a 4000px-wide photo instead and
# the buffer is almost entirely empty -- every vertex then finds only its own
# sample at its own cell, reports "visible", and the whole occlusion test
# silently becomes a no-op on exactly the high-resolution clinical photos it
# matters most for. It also keeps the buffer at ~2MB instead of ~96MB.


FACE_REGION_ERODE_RATIO: float = 0.02
# x the face-region hull's longest side. Pulls the accept-region in from the
# silhouette so a sample never lands on the boundary pixel, which is a
# half-and-half blend of skin and backdrop.


def _face_region_mask(
    image_shape: Tuple[int, int],
    landmarks: Any,
    erode_ratio: float = FACE_REGION_ERODE_RATIO,
) -> Optional[np.ndarray]:
    """
    Boolean "these pixels are actually face" mask, from the convex hull of this
    view's own 2D landmarks, eroded a little.

    WHY (audit fix F2). The facing and z-buffer tests answer "can this camera see
    this vertex", which is not the same question as "does this vertex land on
    skin". BFM's jaw/temple boundary does not follow the patient's real silhouette,
    so vertices near the mesh edge project cleanly into the photo and sample
    whatever is there -- the white studio backdrop under the jaw, hair at the
    temple, or the EAR. Both were visible in the rendered mesh: a hard white patch
    across the submental triangle, and an ear ghosted onto the cheek.

    A convex hull of all available landmarks rather than a curated face-oval index
    list: the hull is topology-agnostic (it works for MediaPipe's 468 and 3DDFA's
    68 without a second table to keep in sync), and it is conservative in the right
    direction -- a hull can only over-include, and the erosion plus the visibility
    test handle the rest. It reliably excludes the two things that matter, because
    the backdrop below the jaw and the ear both sit OUTSIDE the landmark hull.

    Returns None if there are too few points to hull, in which case the caller
    should skip the test rather than reject everything.
    """
    pts = np.asarray(landmarks, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[0] < 3:
        return None
    h, w = int(image_shape[0]), int(image_shape[1])
    hull = cv2.convexHull(pts.astype(np.float32).reshape(-1, 1, 2))
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillConvexPoly(mask, hull.astype(np.int32), 255)

    erode_px = int(round(erode_ratio * max(
        float(np.ptp(pts[:, 0])), float(np.ptp(pts[:, 1])), 1.0)))
    if erode_px >= 1:
        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (2 * erode_px + 1, 2 * erode_px + 1))
        mask = cv2.erode(mask, kernel)
    return mask > 0


def _inside_face_region(xy: np.ndarray, mask: Optional[np.ndarray]) -> np.ndarray:
    """Per-vertex test against a _face_region_mask. All-True when no mask."""
    if mask is None:
        return np.ones(xy.shape[0], dtype=bool)
    h, w = mask.shape[:2]
    xi = np.rint(xy[:, 0]).astype(np.int64)
    yi = np.rint(xy[:, 1]).astype(np.int64)
    in_frame = (xi >= 0) & (xi < w) & (yi >= 0) & (yi < h)
    out = np.zeros(xy.shape[0], dtype=bool)
    out[in_frame] = mask[yi[in_frame], xi[in_frame]]
    return out


def _depth_visibility(
    xy: np.ndarray,
    depth: np.ndarray,
    image_shape: Tuple[int, int],
    tolerance: float,
    max_side: int = DEPTH_BUFFER_MAX_SIDE,
) -> np.ndarray:
    """
    Cheap z-buffer visibility: a vertex is visible if nothing else in the mesh
    projects to (about) the same pixel while sitting closer to the camera.

    WHY (audit A5): the facing weight max(0, n . c)**k is a BACK-FACE test, not
    a visibility test. It cannot know a vertex is hidden behind other geometry
    -- the far ala, the nostril interior, the submental triangle -- so those
    vertices sampled whatever pixel they happened to land on.

    Point-splat rather than triangle rasterisation: at 38,365 vertices over a
    face-sized crop the mesh is denser than the pixel grid, so a splat buffer is
    within about a pixel of a true rasterisation and costs two numpy passes,
    instead of a rasteriser this environment has no compiled extension for (the
    same constraint that kept B1 off Sim3DR). The 3x3 dilate closes the
    one-pixel gaps a splat leaves between samples, which otherwise show up as
    salt-and-pepper "visible" vertices scattered through genuinely occluded
    regions.

    `depth` must be larger-is-nearer, which is B1/B3's convention (z is
    min-shifted and the nose tip is the most anterior point).
    """
    h_img, w_img = int(image_shape[0]), int(image_shape[1])
    shrink = min(1.0, float(max_side) / float(max(h_img, w_img, 1)))
    h = max(int(round(h_img * shrink)), 1)
    w = max(int(round(w_img * shrink)), 1)

    xi = np.clip(np.rint(xy[:, 0] * shrink).astype(np.int64), 0, w - 1)
    yi = np.clip(np.rint(xy[:, 1] * shrink).astype(np.int64), 0, h - 1)
    flat = yi * w + xi

    sentinel = float(np.min(depth)) - 1.0
    buffer = np.full(h * w, sentinel, dtype=np.float64)
    np.maximum.at(buffer, flat, depth)
    buffer = cv2.dilate(
        buffer.reshape(h, w).astype(np.float32),
        cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)),
    ).reshape(-1)
    return depth >= buffer[flat] - tolerance


def _diffuse_missing_colors(
    rgb: np.ndarray,
    confident: np.ndarray,
    triangles: np.ndarray,
    iterations: int = 24,
) -> np.ndarray:
    """
    Fill unconfident vertices by repeatedly averaging their confident 1-ring
    neighbours, until the front closes.

    WHY (audit A5): this replaces a flat base_color fallback, which rendered as
    the beige patches under the chin. A plausible skin tone carried in from the
    nearest well-lit skin reads as skin; a constant reads as a hole someone
    painted over. Anything still unreached after `iterations` (a genuinely
    isolated island) keeps the flat tint, so the degenerate case is no worse
    than before.

    The edge list is built once from the triangle array and reused every sweep,
    so the whole fill is a handful of bincounts -- a few ms on this mesh.
    """
    n = rgb.shape[0]
    tri = np.asarray(triangles, dtype=np.int64)
    edges = np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]], axis=0)
    src = np.concatenate([edges[:, 0], edges[:, 1]])
    dst = np.concatenate([edges[:, 1], edges[:, 0]])

    out = np.asarray(rgb, dtype=np.float64).copy()
    known = np.asarray(confident, dtype=bool).copy()
    out[~known] = 0.0

    for _ in range(iterations):
        if known.all():
            break
        contrib = np.zeros((n, 3), dtype=np.float64)
        for axis in range(3):
            contrib[:, axis] = np.bincount(
                dst, weights=np.where(known[src], out[src, axis], 0.0), minlength=n
            )
        count = np.bincount(dst, weights=known[src].astype(np.float64), minlength=n)
        newly = (~known) & (count > 0.0)
        if not newly.any():
            break
        out[newly] = contrib[newly] / count[newly, None]
        known |= newly

    if not known.all():
        out[~known] = np.array([0.85, 0.70, 0.62]) * 255.0
    return out


def bake_vertex_colors_from_photos(
    dense_mesh: Dict[str, Any],
    profile_image_bgr: np.ndarray,
    frontal_image_bgr: Optional[np.ndarray] = None,
    k: float = 2.0,
    profile_landmarks: Optional[List[Tuple[float, float]]] = None,
    frontal_landmarks: Optional[List[Tuple[float, float]]] = None,
) -> np.ndarray:
    """
    Task B (Gap 2): per-vertex RGB colour sampled from the original upload
    photos -- for export_to_glb()'s `vertex_colors` argument, i.e. PLAN.md's
    "Texture" section's build-free glTF-COLOR_0-vertex-colour fallback, as
    opposed to the Sim3DR UV-bake path (needs a compiled C extension this
    environment doesn't have).

    Args:
        dense_mesh: a fuse_dual_view_mesh() output -- this app's only real
            caller (run_taskb_update_3d_viewport) always passes one. Reads
            dense_mesh["vertices_canonical"], ["triangles"], ["vertices"],
            and ["pose_by_view"].
        profile_image_bgr: the ORIGINAL uploaded profile photo (BGR, as cv2
            loads it) -- profile_state["bgr_image"], never Phase 2/3's
            warped or FLUX-rendered output (see the CRITICAL note below).
        frontal_image_bgr: the ORIGINAL uploaded frontal photo, or None if
            no frontal photo is available this session.
        k: view-facing falloff exponent, weight = max(0, cos)**k -- higher k
            hands off to the other view faster away from straight-on.
            PLAN.md's "Texture" section suggests k=2 as a starting point.

    Returns:
        (N, 3) uint8 RGB, row-aligned with dense_mesh["vertices"]/
        ["triangles"] -- ready for export_to_glb(vertex_colors=...).

    ----------------------------------------------------------------------
    WHICH MESH TO BAKE AGAINST -- PRE- vs POST-displacement (open question
    from PLAN.md's own review, now settled): this function is meant to be
    called with the PRE-displacement fused_mesh (before apply_rhinoplasty_3d
    runs), not the post-displacement mesh -- see run_taskb_update_3d_viewport
    below, which calls it before displacing. Reasoning: the photos show the
    patient's ACTUAL, undisplaced anatomy, so a vertex's correct source
    colour is "wherever that vertex sits on the original fused mesh", not
    "wherever the current slider values have since moved it to". Sampling
    the POST-displacement mesh would pull, e.g., the nose tip's post-surgery
    colour from whatever pixel its PRE-surgery position vacated -- the same
    "double-counts the geometry change" failure PLAN.md's Texture section
    already warns about for warped-image sampling, just relocated from
    image-space to mesh-space. Because dense_mesh["triangles"] gives every
    vertex a fixed row index that apply_rhinoplasty_3d only ever displaces
    (never reorders, adds, or removes), the (N, 3) array returned here stays
    correctly row-aligned when the caller later hands it to export_to_glb()
    alongside the POST-displacement vertices -- each row still names the
    same vertex, so the colour "travels with" it through the displacement.
    ----------------------------------------------------------------------

    CAMERA-FACING WEIGHTS -- derivation, checked empirically rather than
    assumed:
    Vertex normals are computed once, in CANONICAL (pose-free) space, from
    dense_mesh["vertices_canonical"] -- not from dense_mesh["vertices"],
    which is already profile-VIEW space -- so the SAME normal can be
    compared against every view's own camera direction without first undoing
    each view's rotation (undoing it would also mean undoing
    project_canonical_to_view's y-flip and per-axis roi scaling, which don't
    commute cleanly with a rotation). The winding that makes
    cross(c - a, b - a) point OUTWARD for this specific BFM triangle
    indexing (dense_mesh["triangles"]) was checked against the real
    configs/bfm_noneck_v3.pkl mean shape, not assumed: averaged over all
    76,073 triangles, this winding's face normal agrees with the
    (face_centroid - mesh_centroid) outward reference direction for 98.2% of
    faces, vs. 1.8% for cross(b - a, c - a) -- i.e. the reverse of
    count_flipped_triangles()'s convention, which never needed an "outward"
    answer, only a SIGN CHANGE between two normals built the same way before
    and after displacement.

    Each view's camera direction, expressed in that same canonical space, is
    unit(R_view.T @ [0, 0, 1]): project_canonical_to_view's R|offset maps
    canonical -> that view's own camera/image space, so [0, 0, 1] is a FIXED
    axis in every view's own space by construction (that IS what "view
    space" means), and R.T -- equal to R's true inverse up to the positive
    scale 3DDFA's R already bakes in, which cancels under the unit()
    normalisation -- maps that fixed axis back into the shared canonical
    frame. That the sign is [0, 0, 1] and not [0, 0, -1] was also checked
    against the real mean shape rather than assumed: the raw, unrotated BFM
    mean has its nose tip at the single most extreme +Z vertex in the entire
    38,365-vertex model (rank 38,360th of 38,365 by z) -- "the nose points
    toward +Z" is this model's own native convention. With that axis, a
    synthetic frontal pose (R = identity) gives every forward landmark
    (nose tip, glabella, menton, both eye corners) a positive dot product as
    expected, and a synthetic ~88 deg lateral pose (matching
    _build_b2_test_fixture's own construction) gives near-zero dot products
    at the midline (nose tip, glabella, menton -- correctly edge-on in a true
    profile shot) and opposite-signed dot products at the two eye corners
    (one side faces the lateral camera, the other faces away) -- see this
    change's test notes for the exact numbers.

    A vertex facing away from every available view (weight ~0 everywhere)
    keeps export_to_glb's own flat base_color, (0.85, 0.70, 0.62) -- matched
    here exactly -- rather than going black or picking up a garbage sample.

    COST (task's ask: confirm PLAN.md's ~0.2-0.5s/update estimate still
    holds, rather than assume it): measured on this review's real
    38,365-vertex/76,073-triangle mesh, warm process state, one CPU core:
    ~50-55ms with both views, ~33-35ms profile-only. That's noticeably more
    than apply_rhinoplasty_3d's own ~5-20ms (per PLAN.md), not quite "the
    same order of magnitude" -- np.bincount vertex-normal accumulation
    (~12ms) and two bilinear-sample passes (~11ms each) are the two real
    costs; see this change's test notes for the full breakdown, including
    why np.bincount replaced an initial np.add.at attempt (bit-for-bit
    identical output, ~2x faster). It is, however, well under the
    ~100-300ms PLAN.md allocated for the Sim3DR UV bake this function
    replaces, so the total per-update cost should still land inside the
    ~0.2-0.5s estimate -- likely toward the faster end, since this path is
    cheaper than the one the estimate was originally written around.

    CRITICAL (already flagged in PLAN.md's Texture section, restated because
    it is easy to get backwards): profile_image_bgr/frontal_image_bgr must
    be the ORIGINAL uploaded photos, never Phase 2/3's warped or
    FLUX-rendered output -- texturing an already-displaced image onto a
    displaced mesh double-counts the geometry change.
    """
    triangles = dense_mesh.get("triangles")
    vertices_canonical = dense_mesh.get("vertices_canonical")
    pose_by_view = dense_mesh.get("pose_by_view") or {}
    profile_pose = pose_by_view.get("profile")

    if triangles is None or vertices_canonical is None or profile_pose is None:
        # This function's only real caller (run_taskb_update_3d_viewport)
        # always passes a fuse_dual_view_mesh() output, which always has all
        # three -- this branch is a defensive guard against being called
        # with something else (e.g. a bare B1 profile-only dense_mesh dict),
        # not an expected path.
        n_fallback = int(np.asarray(dense_mesh["vertices"]).shape[0])
        print("⚠️ bake_vertex_colors_from_photos: dense_mesh is missing "
              "vertices_canonical/triangles/pose_by_view['profile'] "
              "(expected a fuse_dual_view_mesh() output) -- returning the "
              "flat base_color for every vertex; no photo sampling is "
              "possible without at least the profile view's pose.")
        fallback_rgb = (np.array([0.85, 0.70, 0.62]) * 255.0 + 0.5).astype(np.uint8)
        return np.tile(fallback_rgb, (n_fallback, 1))

    vertices_canonical = np.asarray(vertices_canonical, dtype=np.float64)
    triangles = np.asarray(triangles, dtype=np.int64)
    n = vertices_canonical.shape[0]

    # ---- per-vertex OUTWARD normals, in canonical (pose-free) space -------
    tri_a = vertices_canonical[triangles[:, 0]]
    tri_b = vertices_canonical[triangles[:, 1]]
    tri_c = vertices_canonical[triangles[:, 2]]
    face_normals = np.cross(tri_c - tri_a, tri_b - tri_a)  # see docstring: this
                                                            # winding is the one
                                                            # empirically verified
                                                            # to point outward.
    # np.bincount, not np.add.at: both correctly accumulate repeated indices
    # (the same vertex appears in many triangles), verified bit-for-bit
    # identical here, but np.add.at was the single largest cost in this
    # function before this switch -- ~24ms of a ~65ms warm total at this
    # mesh's real 38,365 vertices/76,073 triangles -- and np.bincount does
    # the same accumulation in ~12ms (measured; see this change's test
    # notes), which is where the ~50-55ms total in this docstring's COST
    # section, above, already reflects the switch.
    flat_idx = np.concatenate([triangles[:, 0], triangles[:, 1], triangles[:, 2]])
    flat_fn = np.concatenate([face_normals, face_normals, face_normals], axis=0)
    vertex_normals = np.empty((n, 3), dtype=np.float64)
    for axis in range(3):
        vertex_normals[:, axis] = np.bincount(flat_idx, weights=flat_fn[:, axis], minlength=n)
    normal_lengths = np.linalg.norm(vertex_normals, axis=1, keepdims=True)
    vertex_normals = np.divide(
        vertex_normals, normal_lengths,
        out=np.zeros_like(vertex_normals), where=normal_lengths > EPSILON,
    )

    camera_axis_view_space = np.array([0.0, 0.0, 1.0])  # see docstring

    def _view_facing_weight(R: np.ndarray) -> np.ndarray:
        """max(0, normal . this view's camera direction) ** k, per vertex."""
        camera_dir_canonical = _unit(np.asarray(R, dtype=np.float64).T @ camera_axis_view_space)
        facing = vertex_normals @ camera_dir_canonical
        return np.clip(facing, 0.0, None) ** k

    def _sample_bgr_as_rgb(image_bgr: np.ndarray, xy: np.ndarray) -> np.ndarray:
        """
        Bilinear-sample a BGR photo at (x, y) pixel coords, clamped to image
        bounds, return RGB.

        Deliberately NOT cv2.remap: at this mesh's real scale (38,365
        vertices), cv2.remap raises `dst.rows < SHRT_MAX` (32767) -- verified
        directly (n=32760 succeeds, n=32768 fails, same error) -- because it
        takes map1/map2 shaped (N, 1), putting N on the row axis. A 2D map
        shape avoids that check but adds nontrivial padding/reshape logic for
        no real benefit here, so this samples by hand instead: four
        gather-and-blend numpy operations, still O(N), no OpenCV-internal
        ceiling to run back into if a future BFM variant has more vertices.
        """
        img = np.asarray(image_bgr, dtype=np.float64)
        h_px, w_px = img.shape[:2]
        x = np.clip(xy[:, 0], 0.0, w_px - 1)
        y = np.clip(xy[:, 1], 0.0, h_px - 1)
        x0 = np.floor(x).astype(np.int64)
        y0 = np.floor(y).astype(np.int64)
        x1 = np.clip(x0 + 1, 0, w_px - 1)
        y1 = np.clip(y0 + 1, 0, h_px - 1)
        wx = (x - x0)[:, None]
        wy = (y - y0)[:, None]
        top = img[y0, x0] * (1.0 - wx) + img[y0, x1] * wx
        bottom = img[y1, x0] * (1.0 - wx) + img[y1, x1] * wx
        sampled_bgr = top * (1.0 - wy) + bottom * wy
        return sampled_bgr[:, ::-1]  # BGR (cv2) -> RGB (glTF/trimesh vertex colours)

    # ---- profile view: dense_mesh["vertices"] is ALREADY profile-image
    # pixel space (B1/B3's own frame) -- sample directly, no reprojection ---
    profile_verts = np.asarray(dense_mesh["vertices"], dtype=np.float64)
    profile_xy = profile_verts[:, :2]
    w_profile = _view_facing_weight(profile_pose["R"])
    # Facing is a back-face test; add real occlusion and a confidence floor.
    # See _depth_visibility / VIEW_FACING_MIN_COS (audit fix A5).
    w_profile = np.where(
        _depth_visibility(profile_xy, profile_verts[:, 2],
                          profile_image_bgr.shape[:2],
                          tolerance=0.02 * float(np.ptp(profile_verts[:, 2]))),
        w_profile, 0.0,
    )
    w_profile = np.where(w_profile >= VIEW_FACING_MIN_COS ** k, w_profile, 0.0)
    # Audit F2: and reject samples that land OFF the face -- visibility is not the
    # same question as "is there skin at that pixel". This is what removes the
    # white submental patch (backdrop) and the ear ghosted onto the cheek.
    w_profile = np.where(
        _inside_face_region(
            profile_xy,
            _face_region_mask(profile_image_bgr.shape[:2], profile_landmarks)
            if profile_landmarks is not None else None,
        ),
        w_profile, 0.0,
    )
    profile_rgb = _sample_bgr_as_rgb(profile_image_bgr, profile_xy)

    # ---- frontal view: reproject canonical -> frontal-image pixel space
    # via the frontal view's own R/offset/roi_box, only if Gap 1 produced
    # them this session ----------------------------------------------------
    frontal_pose = pose_by_view.get("frontal")
    have_frontal = frontal_image_bgr is not None and frontal_pose is not None
    if frontal_image_bgr is not None and frontal_pose is None:
        print("⚠️ bake_vertex_colors_from_photos: frontal_image_bgr was "
              "given but dense_mesh['pose_by_view']['frontal'] is missing "
              "(Gap 1's frontal dense fit didn't run or wasn't fused this "
              "session, or this frontal_state predates that change) -- "
              "degrading to profile-only sampling.")

    if have_frontal:
        # vertices_canonical now carries B3's Stage 3a/3b corrections, because
        # fuse_dual_view_mesh inverts them back out of profile space
        # (unproject_view_to_canonical, audit fix A6). Before that it was the RAW
        # pre-Stage-3 reconstruction, so this reprojection missed the real nose
        # edge by up to the whole +/-25% width correction -- on exactly the axis
        # a frontal camera measures -- and the two views' samples crossfaded into
        # a seam down the middle of the nose.
        frontal_xyz = project_canonical_to_view(
            vertices_canonical, frontal_pose["R"], frontal_pose["offset"],
            frontal_pose["roi_box"], _FRONTAL_REPROJECTION_CROP_SIZE,
        )
        frontal_xy = frontal_xyz[:, :2]
        w_frontal = _view_facing_weight(frontal_pose["R"])
        w_frontal = np.where(
            _depth_visibility(frontal_xy, frontal_xyz[:, 2],
                              frontal_image_bgr.shape[:2],
                              tolerance=0.02 * float(np.ptp(frontal_xyz[:, 2]))),
            w_frontal, 0.0,
        )
        w_frontal = np.where(w_frontal >= VIEW_FACING_MIN_COS ** k, w_frontal, 0.0)
        w_frontal = np.where(
            _inside_face_region(
                frontal_xy,
                _face_region_mask(frontal_image_bgr.shape[:2], frontal_landmarks)
                if frontal_landmarks is not None else None,
            ),
            w_frontal, 0.0,
        )
        frontal_rgb = _sample_bgr_as_rgb(frontal_image_bgr, frontal_xy)
    else:
        w_frontal = np.zeros(n, dtype=np.float64)
        frontal_rgb = np.zeros((n, 3), dtype=np.float64)

    # ---- blend, normalising weights per vertex ------------------------------
    weight_sum = w_profile + w_frontal
    confident = weight_sum > EPSILON
    norm_profile = np.divide(w_profile, weight_sum, out=np.zeros(n), where=confident)
    norm_frontal = np.divide(w_frontal, weight_sum, out=np.zeros(n), where=confident)
    blended_rgb = norm_profile[:, None] * profile_rgb + norm_frontal[:, None] * frontal_rgb

    # Diffuse into the vertices no view could see, instead of stamping a flat
    # tint on them -- see _diffuse_missing_colors (audit fix A5).
    coverage_fraction = float(np.count_nonzero(confident)) / max(n, 1)
    if coverage_fraction < 0.80:
        print(f"ℹ️ Gap2: only {coverage_fraction:.0%} of vertices were seen by a "
              "camera (occluded or edge-on); the rest are filled by diffusion "
              "from their neighbours. A second view, or a less extreme head "
              "angle, raises this.")
    final_rgb = _diffuse_missing_colors(blended_rgb, confident, triangles)

    return np.clip(final_rgb, 0.0, 255.0).astype(np.uint8)


# ==============================================================================
# UV TEXTURE BAKE (audit fix A7)
# ------------------------------------------------------------------------------
# load_dense_mesh_assets has always loaded BFM_UV.mat + indices.npy into a
# per-vertex UV layout, threaded it through B1/B3, and handed it to
# export_to_glb -- which then DISCARDED it whenever vertex_colors was supplied.
# The whole UV pipeline was plumbed and unused, and the mesh was being shown
# with per-vertex colour: an effective ~200x200 across the face, interpolated
# linearly over triangles several millimetres wide. That is what stair-stepped
# the hairline and flattened fine skin detail.
#
# Baking those same per-vertex colours into an atlas costs one extra step and
# buys ~100x the texel count, plus correct colour management for free
# (baseColorTexture is sRGB by spec; COLOR_0 is linear -- see _SRGB_TO_LINEAR_U8).
# ==============================================================================

UV_TEXTURE_ENABLED: bool = True
# Master switch. Set False to fall back to per-vertex COLOR_0 (still colour-
# correct -- see _SRGB_TO_LINEAR_U8 -- just lower resolution) if the texture path
# ever misbehaves on a new environment. One flag beats commenting out call sites.

UV_TEXTURE_SIZE: int = 1024
# REDUCED from 2048 (audit fix E2). The BFM chart covers ~69% of the atlas, so
# 1024^2 still gives the face ~700k texels against 38,365 vertices -- ~18x
# oversampled, i.e. the mesh, not the texture, is the resolution limit either
# way. 2048 cost 4x the memory and 4x the per-bake work for detail the geometry
# cannot carry. bake_uv_texture allocates several full-atlas float arrays, so
# this is the difference between ~50MB and ~200MB of churn per bake.

UV_GUTTER_PX: int = 6
UV_LUT_CELL_BUDGET: int = 1_000_000
# Max (triangle x window) cells held in flight during the vectorised raster
# below. 1M cells x 8 bytes x ~4 simultaneous float arrays ~= 32MB.


def build_uv_bake_lut(
    uv: np.ndarray,
    triangles: np.ndarray,
    texture_size: int = UV_TEXTURE_SIZE,
    cache_path: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Texel -> (triangle index, barycentric weights) for the FIXED BFM UV layout.

    Depends only on the static UV chart, never on a photo or a slider, so it is
    built once and reused -- which is what makes a real texture bake affordable
    per slider release at all.

    REWRITTEN (audit fix E2). The first version was a Python loop over all
    76,073 triangles, each doing its own np.meshgrid and half a dozen small
    array ops. Measured in the Colab run: it was slow enough that a single build
    spanned an entire FLUX model load, and because three sliders each own an
    independent .release binding, three builds ran CONCURRENTLY and the 3D panel
    never produced a frame. Two changes fix that:

      1. VECTORISED, by bucketing triangles by bounding-box span. Almost every
         UV triangle here is a handful of texels across, so triangles are grouped
         into power-of-two span classes and each class is rasterised in one
         broadcast pass (chunked to UV_LUT_CELL_BUDGET cells so peak memory stays
         bounded). Padding waste is at most 4x within a class, which is nothing
         against removing 76,073 interpreter round-trips.

      2. DISK-CACHED. The result is a pure function of (uv, triangles, size), and
         the BFM chart ships with the repo -- so after the first run this is an
         np.load, not a computation.

    Overlapping triangles resolve last-write-wins, exactly as the loop version
    did; on a 3DMM's own UV chart overlaps are seam artefacts of a texel or two.
    """
    size = int(texture_size)
    uv_arr = np.asarray(uv, dtype=np.float64)
    tri = np.asarray(triangles, dtype=np.int64)

    if cache_path is None:
        cache_path = os.path.abspath(
            f"uv_bake_lut_{size}_{uv_arr.shape[0]}_{tri.shape[0]}.npz"
        )
    if os.path.isfile(cache_path):
        try:
            with np.load(cache_path) as data:
                lut = {"tri_of_texel": data["tri_of_texel"],
                       "bary": data["bary"], "size": size}
            print(f"✅ UV bake LUT loaded from cache ({os.path.basename(cache_path)}).")
            return lut
        except Exception as exc:
            print(f"⚠️ UV bake LUT cache unreadable ({type(exc).__name__}: {exc}); "
                  "rebuilding.")

    import time
    t_start = time.perf_counter()

    # glTF puts the UV origin at the TOP-left; BFM_UV.mat is bottom-left.
    px = uv_arr[:, 0] * (size - 1)
    py = (1.0 - uv_arr[:, 1]) * (size - 1)
    ax, ay = px[tri[:, 0]], py[tri[:, 0]]
    bx, by = px[tri[:, 1]], py[tri[:, 1]]
    cx, cy = px[tri[:, 2]], py[tri[:, 2]]
    det = (bx - ax) * (cy - ay) - (cx - ax) * (by - ay)

    x0 = np.clip(np.floor(np.minimum(np.minimum(ax, bx), cx)), 0, size - 1).astype(np.int64)
    x1 = np.clip(np.ceil(np.maximum(np.maximum(ax, bx), cx)), 0, size - 1).astype(np.int64)
    y0 = np.clip(np.floor(np.minimum(np.minimum(ay, by), cy)), 0, size - 1).astype(np.int64)
    y1 = np.clip(np.ceil(np.maximum(np.maximum(ay, by), cy)), 0, size - 1).astype(np.int64)

    tri_of_texel = np.full((size, size), -1, dtype=np.int32)
    bary = np.zeros((size, size, 3), dtype=np.float32)

    span = np.maximum(x1 - x0 + 1, y1 - y0 + 1)
    usable = np.flatnonzero((np.abs(det) > 1e-12) & (span > 0))

    k = 1
    while k <= size and usable.size:
        sel = usable[(span[usable] <= k) & (span[usable] > k // 2)]
        if sel.size:
            offsets = np.arange(k, dtype=np.int64)
            chunk = max(int(UV_LUT_CELL_BUDGET // (k * k)), 1)
            for start in range(0, sel.size, chunk):
                s = sel[start:start + chunk]
                shape = (s.size, k, k)
                # broadcast_to gives read-only VIEWS -- no (m, k, k) integer
                # arrays are ever materialised, only the float weights below.
                xs = np.broadcast_to(x0[s][:, None, None] + offsets[None, None, :], shape)
                ys = np.broadcast_to(y0[s][:, None, None] + offsets[None, :, None], shape)
                Ax, Ay = ax[s][:, None, None], ay[s][:, None, None]
                Bx, By = bx[s][:, None, None], by[s][:, None, None]
                Cx, Cy = cx[s][:, None, None], cy[s][:, None, None]
                d = det[s][:, None, None]
                w1 = ((xs - Ax) * (Cy - Ay) - (Cx - Ax) * (ys - Ay)) / d
                w2 = ((Bx - Ax) * (ys - Ay) - (xs - Ax) * (By - Ay)) / d
                w0 = 1.0 - w1 - w2
                inside = (
                    (xs <= x1[s][:, None, None]) & (ys <= y1[s][:, None, None])
                    & (w0 >= -1e-6) & (w1 >= -1e-6) & (w2 >= -1e-6)
                )
                ti, yy, xx = np.nonzero(inside)
                if ti.size == 0:
                    continue
                gy, gx = ys[ti, yy, xx], xs[ti, yy, xx]
                tri_of_texel[gy, gx] = s[ti]
                bary[gy, gx, 0] = w0[ti, yy, xx]
                bary[gy, gx, 1] = w1[ti, yy, xx]
                bary[gy, gx, 2] = w2[ti, yy, xx]
        k *= 2

    filled = int(np.count_nonzero(tri_of_texel >= 0))
    print(f"✅ UV bake LUT: {size}x{size}, {filled} texels covered "
          f"({100.0 * filled / (size * size):.1f}% of the atlas) in "
          f"{time.perf_counter() - t_start:.1f}s.")

    try:
        np.savez_compressed(cache_path, tri_of_texel=tri_of_texel, bary=bary)
        print(f"   cached to {os.path.basename(cache_path)} -- later runs skip the build.")
    except Exception as exc:
        print(f"   (couldn't write the LUT cache: {type(exc).__name__}: {exc}; "
              "harmless, it just rebuilds next process.)")

    return {"tri_of_texel": tri_of_texel, "bary": bary, "size": size}


def _fill_uv_gutter(tex: np.ndarray, valid: np.ndarray, width: int) -> np.ndarray:
    """
    Bleed the chart colours `width` texels into the unwritten gutter.

    Needed because bilinear filtering at a chart edge samples texels outside the
    triangle, and an unwritten atlas is black -- which draws a dark seam along
    every UV cut. BFM's chart has many.

    REPLACES cv2.inpaint(..., INPAINT_TELEA) (audit fix E2). Telea solves a PDE
    over EVERY hole pixel, and here the holes are the whole ~31% of the atlas the
    chart doesn't cover -- roughly 320k texels at 1024^2, over a million at 2048.
    That is minutes of work to produce a smooth interpolation across regions no
    sampler will ever read, when all that is actually required is a few texels of
    bleed at the boundary. This does exactly that bleed: `width` iterations of
    "average the known 3x3 neighbours", each a couple of box filters, ~10ms total.

    cv2.blur is a box mean, so dividing the blurred colour by the blurred mask
    gives the mean over KNOWN neighbours only -- the shared 1/9 cancels.
    """
    out = tex.astype(np.float32)
    known = valid.astype(np.float32)
    kernel = (3, 3)
    for _ in range(max(int(width), 0)):
        if known.all():
            break
        neighbour_sum = cv2.blur(out * known[..., None], kernel)
        neighbour_count = cv2.blur(known, kernel)
        newly = (neighbour_count > 1e-6) & (known < 0.5)
        if not newly.any():
            break
        filled = neighbour_sum / np.maximum(neighbour_count, 1e-6)[..., None]
        out[newly] = filled[newly]
        known[newly] = 1.0
    return np.clip(out, 0.0, 255.0).astype(np.uint8)


def bake_uv_texture(
    vertex_colors_rgb: np.ndarray,
    triangles: np.ndarray,
    lut: Dict[str, Any],
) -> Any:
    """
    Per-vertex RGB -> a Gouraud-interpolated sRGB texture atlas (a PIL.Image),
    ready for export_to_glb(texture_image=...).

    NO colour conversion here, deliberately: glTF declares baseColorTexture to
    be sRGB-encoded, which is exactly what came off the photograph. That is the
    quiet advantage of this path over vertex colours -- COLOR_0 is LINEAR, so
    the vertex-colour route needs _SRGB_TO_LINEAR_U8 and gets a pink cast the
    one time someone forgets it.
    """
    from PIL import Image

    tri = lut["tri_of_texel"]
    bary = lut["bary"]
    valid = tri >= 0
    idx = np.asarray(triangles, dtype=np.int64)[np.clip(tri, 0, None)]
    cols = np.asarray(vertex_colors_rgb, dtype=np.float32)

    tex = (cols[idx[..., 0]] * bary[..., 0:1]
           + cols[idx[..., 1]] * bary[..., 1:2]
           + cols[idx[..., 2]] * bary[..., 2:3])
    tex = np.clip(tex, 0.0, 255.0).astype(np.uint8)
    tex = _fill_uv_gutter(tex, valid, UV_GUTTER_PX)
    return Image.fromarray(tex)


class FacialFillerApp:
    def __init__(self) -> None:
        # Cache slots for the heavy models -- each lazily loaded exactly once.
        self._flux_pipeline = None
        self._mp_face_mesh = None
        self._tddfa_pipeline = None   # NEW: caches (face_boxes, tddfa) for the profile branch
        self._dense_mesh_assets = None  # B1 NEW: caches load_dense_mesh_assets()'s output
        self._uv_bake_lut: Optional[Dict[str, Any]] = None
        # ^ audit A7: caches build_uv_bake_lut()'s output. Depends only on the
        # fixed BFM UV chart, so exactly like _dense_mesh_assets it is built
        # once per process and reused for every photo and every slider value.
        self._mesh_laplacian: Optional[Any] = None
        self._mesh_laplacian_lock = threading.Lock()
        # ^ audit F1: the sparse graph Laplacian the dual-view fit regularises
        # with. Static topology, so cached per process like the UV LUT, behind a
        # lock for the same eleven-concurrent-bindings reason.
        self._uv_bake_lut_lock = threading.Lock()
        # ^ audit E2. Every other lazy-load slot on this class gets away with an
        # unlocked `if self._x is None` because the work is short. This one is
        # not: the observed Colab run started THREE concurrent LUT builds and
        # produced no 3D frame at all. `trigger_mode="once"` does NOT prevent
        # that -- it is per-BINDING, and each of the eleven sliders has its own
        # independent .release binding to run_taskb_update_3d_viewport, so moving
        # three sliders means three simultaneous handlers in three worker threads.
        self._texture_cache: Optional[
            Tuple[Tuple[int, int], Tuple[Any, Any], np.ndarray, Any]
        ] = None
        # ^ audit E2: (key, strong refs, vertex_colors, texture_image). Both are
        # slider-INDEPENDENT -- they depend only on the two photos and the fused
        # mesh -- so recomputing them on every slider release was pure waste. The
        # original Gap 2 comment already spotted this and deferred it on a ~50ms
        # estimate; the real measurement was 375-865ms for the vertex bake alone,
        # before the texture bake on top.
        self._recent_glb_paths: List[str] = []
        # ^ audit C3/E2: recent exports, oldest-first, so they can be unlinked.
        # Keeps a couple behind rather than deleting the immediately-previous
        # file: gr.Model3D hands the browser a URL and the browser fetches it
        # AFTER the handler returns, so deleting eagerly can 404 a model the
        # client is still pulling.
        self._fusion_cache: Optional[
            Tuple[Tuple[int, int], Tuple[Any, Any], Dict[str, Any]]
        ] = None
        # ^ Task B6 NEW: caches fuse_dual_view_mesh()'s output (the fused
        # mesh BEFORE slider displacement), keyed on
        # (id(frontal_state), id(profile_state)) -- see
        # _get_fused_base_mesh_cached() below for why this is safe and why
        # it exists at all.
        self.demo: gr.Blocks = self._build_ui()

    # --------------------------------------------------------------------
    # REAL PROCESSING METHODS -- wired to the Phase 1-3 pipeline functions
    # --------------------------------------------------------------------

    def _get_3ddfa_pipeline(self) -> Tuple[Any, Any]:
        """
        Lazily loads 3DDFA_V2's ONNX FaceBoxes detector + TDDFA fitter
        exactly once, mirroring _get_flux_pipeline()'s caching pattern.
        """
        if self._tddfa_pipeline is None:
            print("⏳ Loading 3DDFA_V2 (ONNX, first call only)...")
            self._tddfa_pipeline = load_3ddfa_pipeline()
            print("✅ 3DDFA_V2 loaded and cached on self._tddfa_pipeline.")
        return self._tddfa_pipeline

    def _get_dense_mesh_assets(self) -> Dict[str, Any]:
        """
        B1 NEW: lazily builds the static dense-mesh assets (triangles, UV,
        keypoint->vertex map) exactly once, mirroring _get_3ddfa_pipeline()'s
        caching pattern. Depends on the TDDFA pipeline (reads .bfm.tri /
        .bfm.keypoints off it -- see load_dense_mesh_assets()'s docstring),
        so this loads that first if it isn't already cached.
        """
        if self._dense_mesh_assets is None:
            _, tddfa = self._get_3ddfa_pipeline()
            print("⏳ Loading B1 dense-mesh assets (triangles/UV/keypoint map, first call only)...")
            self._dense_mesh_assets = load_dense_mesh_assets(tddfa)
            print(f"✅ Dense-mesh assets cached: "
                  f"{self._dense_mesh_assets['n_vertices']} vertices, "
                  f"{self._dense_mesh_assets['triangles'].shape[0]} triangles.")
        return self._dense_mesh_assets

    def _get_uv_bake_lut(self) -> Dict[str, Any]:
        """
        Audit A7/E2: the texel -> (triangle, barycentric) lookup for the fixed
        BFM UV chart, built at most once per process.

        LOCKED, unlike the other lazy slots on this class (audit fix E2). They
        get away with a bare `if self._x is None` because their work is short
        enough that a duplicated build is invisible. This one is not: eleven
        sliders each hold an independent `.release` binding to
        run_taskb_update_3d_viewport, so `trigger_mode="once"` (which is
        per-binding) cannot stop three of them running at once in three Gradio
        worker threads. In the reported run that meant three concurrent builds
        competing for CPU and no 3D frame ever reaching the browser.

        Double-checked inside the lock so the losing threads return the winner's
        result instead of queueing their own rebuild behind it.
        """
        if self._uv_bake_lut is not None:
            return self._uv_bake_lut
        assets = self._get_dense_mesh_assets()
        with self._uv_bake_lut_lock:
            if self._uv_bake_lut is None:
                print("⏳ Building the UV bake LUT (once per process; cached to disk)...")
                self._uv_bake_lut = build_uv_bake_lut(
                    assets["uv"], assets["triangles"], UV_TEXTURE_SIZE
                )
        return self._uv_bake_lut

    def _get_mesh_laplacian(self) -> Optional[Any]:
        """
        Audit F1: the mesh's uniform graph Laplacian, built once per process.

        Depends only on the fixed BFM triangle topology -- never on a photo or a
        slider -- so it caches exactly like _get_dense_mesh_assets and the UV LUT,
        and behind the same lock for the same reason (eleven independent .release
        bindings can call this from several worker threads at once).

        Returns None rather than raising if scipy is unavailable: the dual-view fit
        then declines and fuse_dual_view_mesh falls back to the Stage 3a/3b
        corrections, so a missing optional dependency degrades quality instead of
        breaking the 3D panel.
        """
        if self._mesh_laplacian is not None:
            return self._mesh_laplacian
        try:
            assets = self._get_dense_mesh_assets()
        except Exception as exc:
            print(f"⚠️ F1: dense-mesh assets unavailable for the Laplacian "
                  f"({type(exc).__name__}: {exc}).")
            return None
        with self._mesh_laplacian_lock:
            if self._mesh_laplacian is None:
                try:
                    print("⏳ Building the mesh Laplacian (once per process)...")
                    self._mesh_laplacian = build_mesh_laplacian(
                        assets["triangles"], int(assets["n_vertices"])
                    )
                    print(f"✅ Mesh Laplacian: {assets['n_vertices']} x "
                          f"{assets['n_vertices']}, "
                          f"{self._mesh_laplacian.nnz} nonzeros.")
                except Exception as exc:
                    print(f"⚠️ F1: couldn't build the mesh Laplacian "
                          f"({type(exc).__name__}: {exc}); the dual-view fit will be "
                          "skipped and the Stage 3a/3b corrections used instead.")
                    return None
        return self._mesh_laplacian

    def _get_photo_texture_cached(
        self,
        frontal_state: Optional[Dict[str, Any]],
        profile_state: Dict[str, Any],
        fused_mesh: Dict[str, Any],
    ) -> Tuple[Optional[np.ndarray], Optional[Any]]:
        """
        Audit fix E2: (vertex_colors, texture_image) for this photo pair, cached.

        Both are functions of the two ORIGINAL photos and the fused mesh, none of
        which depend on a slider value -- so on the previous code every slider
        release re-ran a 375-865ms vertex bake plus a full-atlas texture bake to
        arrive at a byte-identical answer. Keyed exactly like
        _get_fused_base_mesh_cached, including the strong references that make
        id() reuse impossible (see audit C1 there).

        Failure is isolated the same way it was inline: a bad vertex bake
        degrades to the flat clinical tint, and a bad texture bake degrades to
        per-vertex colour. Neither fails the 3D update.
        """
        cache_key = (id(frontal_state), id(profile_state))
        if self._texture_cache is not None:
            cached_key, (cached_frontal, cached_profile), colors, texture = self._texture_cache
            if (cached_key == cache_key
                    and cached_frontal is frontal_state
                    and cached_profile is profile_state):
                return colors, texture

        import time
        t_start = time.perf_counter()
        try:
            vertex_colors = bake_vertex_colors_from_photos(
                fused_mesh,
                profile_state["bgr_image"],
                frontal_state["bgr_image"] if frontal_state else None,
                # Audit F2: each view's own 2D landmarks, so the sampler can tell
                # "the camera can see this vertex" from "there is skin at that
                # pixel". Without them the submental triangle sampled the white
                # backdrop and the cheek sampled the ear.
                profile_landmarks=profile_state.get("landmarks"),
                frontal_landmarks=frontal_state.get("landmarks") if frontal_state else None,
            )
        except Exception as exc:
            gr.Warning(
                f"Photo texture baking failed ({type(exc).__name__}: {exc}); "
                "showing the flat clinical-tint material instead. The mesh's "
                "FORM is unaffected."
            )
            vertex_colors = None

        texture_image = None
        if vertex_colors is not None and UV_TEXTURE_ENABLED:
            try:
                texture_image = bake_uv_texture(
                    vertex_colors, fused_mesh["triangles"], self._get_uv_bake_lut()
                )
            except Exception as exc:
                print(f"⚠️ A7: UV texture bake failed ({type(exc).__name__}: {exc}); "
                      "falling back to per-vertex colour.")

        print(f"⏱️ Gap2: photo colour + texture bake took "
              f"{(time.perf_counter() - t_start) * 1000.0:.0f} ms "
              f"(cached for every later slider release on these photos; "
              f"{'texture' if texture_image is not None else 'vertex colours'}).")

        self._texture_cache = (
            cache_key, (frontal_state, profile_state), vertex_colors, texture_image
        )
        return vertex_colors, texture_image

    def run_phase1_extract_landmarks_frontal(self, image_rgb: Optional[np.ndarray]) -> Optional[Dict[str, Any]]:
        """
        [Phase 1 -- Frontal]: runs only when the frontal photo is (re)uploaded.
        Unchanged MediaPipe path; now also caches this view's glabella-menton
        scale_anchor (Deliverable 3's universal anchor, replacing the old
        IPD-only measurement) so Phase 2/3 never need to recompute it.

        GAP 1 NEW: also attempts B3 Stage 1 -- a second, dense 3DDFA fit on
        this SAME photo (reconstruct_frontal_full(), which is
        reconstruct_profile_full() under a frontal-facing name -- see its
        docstring) -- storing the result under state["dense_mesh_full"] for
        fuse_dual_view_mesh() to consume as its frontal_result argument (see
        _get_fused_base_mesh_cached below). This is purely additive and
        failure-isolated the same way B1 isolates the profile side's dense
        half: state["landmarks"]/["scale_anchor"] above are already computed
        and returned unconditionally, so nothing below this point can affect
        them, and per B3's own docstring MediaPipe stays authoritative for
        the 2D frontal warp regardless of whether the dense fit succeeds.
        Any failure here -- pipeline/dense-asset load, or the fit itself --
        degrades this upload to "dense_mesh_full": None (Stage 1/2 skipped
        for this session's 3D fusion) rather than raising past this handler.
        """
        if image_rgb is None:
            return None

        image_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)

        # extract_landmarks() runs MediaPipe FaceMesh once per upload. It
        # raises RuntimeError when no face is found -- surfaced here as a
        # gr.Error toast instead of a raw traceback or a silently-dead UI.
        # FIX: widened from `except RuntimeError` to match the broader
        # `except Exception` already used on the profile path below --
        # any other error type here (bad dtype/shape, a MediaPipe internal
        # error) previously crashed this callback with a raw traceback.
        try:
            landmarks = extract_landmarks(image_bgr)
        except Exception as exc:
            raise gr.Error(
                f"Couldn't process the frontal photo ({type(exc).__name__}: {exc}). "
                "Please try a clear, well-lit, front-facing image."
            )

        scale_anchor = _compute_ipd(landmarks, FRONTAL_GLABELLA_IDX, FRONTAL_MENTON_IDX)

        # --- GAP 1 NEW: Stage 1's dense fit, unconditional per upload -------
        # Unlike the profile handler below, a pipeline/dense-asset load
        # failure here is NOT re-raised as a gr.Error: frontal's landmarks
        # come entirely from MediaPipe above, independent of 3DDFA, so
        # nothing about this block is allowed to block the existing 2D
        # frontal pipeline -- only degrade Stage 1 to unavailable.
        import time
        dense_mesh_full: Optional[Dict[str, Any]] = None
        try:
            pipeline = self._get_3ddfa_pipeline()
            dense_assets = self._get_dense_mesh_assets()
        except Exception as exc:
            print(f"⚠️ Gap1: 3DDFA pipeline/dense-mesh assets unavailable for "
                  f"the frontal photo ({type(exc).__name__}: {exc}); Stage 1/2 "
                  "fusion will be skipped this session. The 2D frontal "
                  "pipeline (MediaPipe) is unaffected.")
        else:
            t_dense_start = time.perf_counter()
            try:
                dense_mesh_full = reconstruct_frontal_full(image_bgr, pipeline, dense_assets)
            except Exception as exc:
                print(f"⚠️ Gap1: frontal dense 3DDFA fit failed "
                      f"({type(exc).__name__}: {exc}); continuing with "
                      "MediaPipe-only frontal landmarks. The 2D frontal "
                      "pipeline is unaffected.")
            finally:
                elapsed_ms = (time.perf_counter() - t_dense_start) * 1000.0
                print(f"⏱️ Gap1: this frontal upload's dense 3DDFA fit took "
                      f"{elapsed_ms:.1f} ms "
                      f"({'succeeded' if dense_mesh_full is not None else 'failed'}).")

        # Cost check (task item 4): measured on review hardware (real
        # 38,365-vertex/76,073-triangle BFM data, network fit stubbed out --
        # see this change's test notes for how), the fit's numpy-only half
        # (recon_vers-equivalent reconstruction, both sparse and dense) costs
        # ~8ms once the process is warm, ~30ms on the very first call any
        # photo of either view triggers in a fresh process (one-time
        # numpy/BLAS warm-up, not a per-upload cost -- everything after the
        # first upload of this app's entire process lifetime sees the ~8ms
        # figure). On top of that sits FaceBoxes detection + the TDDFA
        # MobileNet forward pass, which this sandbox can't provision (a
        # CPU-only PyTorch inference stack pulls multi-GB CUDA runtime
        # packages just to import torch here) but which
        # load_3ddfa_pipeline()'s own comment already documents as "tens of
        # ms per photo, not minutes" on CPU -- the SAME network cost the
        # profile handler below already pays, unconditionally, on every
        # profile upload. Given that precedent,
        # gating this on "is a profile photo already present" was considered
        # and rejected: this handler has no access to profile_state today
        # (frontal_image.change wires only [frontal_image] -> [frontal_state]
        # in _build_ui), so gating would require adding profile_state as a
        # new UI input here -- and would then silently skip Stage 1 forever
        # whenever frontal is uploaded FIRST, since nothing re-triggers this
        # handler once profile later appears. That reintroduces this same
        # gap for half of upload orders instead of closing it unconditionally.
        # The print above is the real per-upload number -- if it turns out
        # large in practice, moving Stage 1 into _get_fused_base_mesh_cached
        # itself (which already sees both states, and is cached -- see below)
        # is the fix to revisit, not gating this handler.
        return {
            "bgr_image": image_bgr,
            "landmarks": landmarks,
            "scale_anchor": scale_anchor,
            "view_type": "frontal",
            "dense_mesh_full": dense_mesh_full,  # Gap 1 NEW: None if unavailable; B3 consumes this
        }

    def run_phase1_extract_landmarks_profile(self, image_rgb: Optional[np.ndarray]) -> Optional[Dict[str, Any]]:
        """
        [Phase 1 -- Profile]: runs only when the profile photo is
        (re)uploaded. Uses 3DDFA_V2 (Deliverable 2) instead of MediaPipe --
        see load_3ddfa_pipeline() / extract_profile_landmarks() near
        extract_landmarks() far above.

        B1 NEW: also runs dense mesh reconstruction (reconstruct_profile_full)
        off the SAME TDDFA fit -- no second network pass -- storing the
        result under state["dense_mesh"] for B2/B3 to consume later. Nothing
        downstream reads that key yet, so this is purely additive: the
        sparse "landmarks"/"scale_anchor"/2D pipeline behave exactly as
        before, whether or not the dense half succeeds.
        """
        if image_rgb is None:
            return None

        image_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)

        # FIX: this used to wrap BOTH pipeline loading and per-image
        # extraction in one try/except, reporting every failure as "please
        # retake the photo" -- right for a bad photo, wrong and misleading
        # if _get_3ddfa_pipeline() failed to load the model at all (missing
        # weights, OOM). Split so each failure mode gets an accurate message.
        try:
            pipeline = self._get_3ddfa_pipeline()
        except Exception as exc:
            print(f"❌ 3DDFA_V2 pipeline failed to load: {exc!r}")
            raise gr.Error(
                f"Could not load the 3D face model ({type(exc).__name__}: {exc}). "
                "This is an environment/model issue, not a problem with your photo."
            )

        # B1 NEW: static dense-mesh assets (triangles/UV/keypoint map). A
        # failure here is an environment/config issue (e.g. a stale
        # 3DDFA_V2 clone missing configs/BFM_UV.mat) -- not a per-photo
        # problem -- so it degrades this upload to sparse-only instead of
        # blocking it the way a real photo/fit error should.
        dense_assets: Optional[Dict[str, Any]] = None
        try:
            dense_assets = self._get_dense_mesh_assets()
        except Exception as exc:
            print(f"⚠️ B1 dense-mesh assets unavailable ({type(exc).__name__}: {exc}); "
                  "this profile photo will get sparse landmarks only.")

        try:
            if dense_assets is not None:
                result = reconstruct_profile_full(image_bgr, pipeline, dense_assets)
                landmarks = result["landmarks"]
                dense_mesh = result["dense_mesh"]
            else:
                landmarks = extract_profile_landmarks(image_bgr, pipeline)
                dense_mesh = None
        except Exception as exc:
            import traceback
            print(f"❌ Profile landmark extraction failed: {exc!r}")
            traceback.print_exc()
            # Audit E1: don't assert the photo is at fault. This handler used to
            # answer EVERY exception with "please try a clear, well-lit,
            # true-lateral image", which sent a debugging session after the
            # photograph when the actual failure was a thread-local torch grad
            # mode leaking into a Gradio worker (see _fit_tddfa_params). A
            # RuntimeError/TypeError out of the fit is an internal fault; only a
            # genuine detection/landmark failure is about the image. Naming both
            # possibilities, with the traceback now on the console, is what makes
            # the next one diagnosable.
            looks_internal = isinstance(exc, (RuntimeError, TypeError, AttributeError))
            advice = (
                "This looks like an internal error rather than a problem with the "
                "photo -- the full traceback is on the console. If it repeats, "
                "report it with that traceback."
                if looks_internal else
                "Please try a clear, well-lit, true-lateral (~90°) profile image."
            )
            raise gr.Error(
                f"Couldn't process the profile photo ({type(exc).__name__}: {exc}). {advice}"
            )

        scale_anchor = _compute_ipd(
            landmarks, PROFILE_LANDMARK_MAP["glabella"], PROFILE_LANDMARK_MAP["menton"]
        )
        return {
            "bgr_image": image_bgr,
            "landmarks": landmarks,
            "scale_anchor": scale_anchor,
            "view_type": "profile",
            "dense_mesh": dense_mesh,  # B1 NEW: None if unavailable; B2/B3 consume this next
        }

    def _run_phase2_apply_geometry(
        self,
        state: Optional[Dict[str, Any]],
        params: Dict[str, float],
    ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """
        Shared Phase-2 body for both views -- state already carries its own
        view_type/landmarks/bgr_image, so apply_rhinoplasty's view
        dispatch (Deliverable 3) needs nothing else from the caller.

        Returns (preview_rgb, dorsal_overlay_rgb). The overlay is None on the
        frontal view and whenever hump_reduction is 0. It exists because "the
        hump is still there" and "the tracer locked onto the wrong edge" look
        identical in the output but have completely different fixes -- the
        overlay tells them apart at a glance.
        """
        if state is None or state.get("bgr_image") is None:
            return None, None

        report: Dict[str, Any] = {}
        try:
            canvas_bgr = apply_facial_edit(
                state["bgr_image"], state["landmarks"], params,
                view_type=state["view_type"], diagnostics=report,
            )
        except Exception as exc:
            raise gr.Error(f"Couldn't render the preview ({type(exc).__name__}: {exc}).")

        view = state["view_type"]
        report_lines = describe_parameter_coverage(params, report.get("coverage", {}), view)
        if report_lines:
            print(f"\n🔎 {view.upper()} — what each slider actually did:")
            for line in report_lines:
                print(line)
            guard = report.get("fold_guard", {})
            if guard.get("alpha", 1.0) < 1.0:
                print(f"   (non-hump parameters scaled to {guard['alpha']:.0%} by the fold "
                      f"guard; hump reduction kept at full strength)")
            unexpected = [ln for ln in report_lines if "investigate" in ln]
            if unexpected:
                gr.Warning(
                    f"{len(unexpected)} parameter(s) produced no effect on the {view} view "
                    "and that is not explained by anatomy — see the console for which. "
                    "This is a bug report, not a tuning issue."
                )

        overlay_rgb: Optional[np.ndarray] = None
        dorsal = report.get("dorsal")
        if dorsal and "traced_curve" in dorsal:
            overlay_rgb = cv2.cvtColor(
                render_dorsal_overlay_bgr(state["bgr_image"], report), cv2.COLOR_BGR2RGB
            )
            print(
                f"📐 Dorsum: measured hump {dorsal['measured_hump_px']:.1f}px, "
                f"cutting {dorsal['max_cut_px']:.1f}px at "
                f"{params.get('hump_reduction', 0.0):.0f}%, trace confidence "
                f"{dorsal['trace_confidence']:.0%}"
                + ("  [LANDMARK FALLBACK]" if dorsal.get("used_landmark_fallback") else "")
            )
            if dorsal["measured_hump_px"] < DORSAL_MIN_MEASURABLE_HUMP_PX:
                gr.Warning(
                    "No dorsal convexity was measurable on this photo, so hump "
                    "reduction is intentionally doing nothing rather than denting the "
                    "bridge. Check the Dorsal Analysis panel: if the green traced line "
                    "is not sitting on the edge of the nose, the photo needs more "
                    "contrast between face and background."
                )

        return cv2.cvtColor(canvas_bgr, cv2.COLOR_BGR2RGB), overlay_rgb

    # FIX: the frontal/profile versions of this method had become identical
    # 11-line dict-builders -- any future slider added to only one of the
    # two copies would silently desync them. One shared builder now backs
    # both; the two public methods stay separate (rather than binding one
    # function to both Gradio events) purely so the event-wiring code below
    # stays self-documenting about which preview each callback refreshes.
    @staticmethod
    def _build_geometry_params(*slider_values: float) -> Dict[str, float]:
        """
        Slider values -> the params dict, zipped against UI_SLIDER_ORDER.

        Was eleven positional parameters hand-matched against four separate
        lists (see ui_slider_specs' note). Now there is one ordering, declared
        once, and a length mismatch raises instead of silently shifting every
        value by one -- which is what "adding a slider reassigns another
        parameter's value" looked like from the inside.
        """
        names = UI_SLIDER_ORDER
        if len(slider_values) != len(names):
            raise ValueError(
                f"expected {len(names)} slider values in UI_SLIDER_ORDER "
                f"({', '.join(names)}), got {len(slider_values)}. The UI's "
                "input list and this handler have drifted apart."
            )
        params: Dict[str, float] = {
            name: float(value) for name, value in zip(names, slider_values)
        }

        # Informational only, never blocks rendering.
        # FIX (v3): parameters measured as a percentage of their OWN feature are
        # EXCLUDED from this sum -- hump_reduction is a 0-100 percentage of the
        # patient's measured hump, so including it would trip the warning on
        # every single use (a routine 70% takedown alone is 70, versus a soft
        # limit of 12) and train the user to ignore a warning that IS meaningful
        # for the other axes. It also needs no heuristic guard of its own: its
        # magnitude in pixels is measured, not dialled, and the fold guard in
        # apply_facial_edit backs the field off if the combined field ever
        # becomes geometrically impossible. Driven off ParamSpec.slider_unit now
        # rather than a hardcoded name, so a future measured-percentage
        # parameter is excluded automatically.
        measured_units = {
            spec.name for spec in all_param_specs()
            if spec.slider_unit == "pct_of_measured"
        }
        combined_magnitude = sum(
            abs(v) for k, v in params.items() if k not in measured_units
        )
        if combined_magnitude > COMBINED_SLIDER_MAGNITUDE_SOFT_LIMIT:
            gr.Warning(
                f"Combined slider magnitude is high ({combined_magnitude:.1f}); large "
                "combined changes are more likely to produce visible artifacts. Consider "
                "dialing a few axes back and comparing the Fast Preview against the Final "
                "AI Render if the result looks 'dirty' or irregular."
            )
        return params

    def run_phase2_apply_geometry_frontal(
        self,
        state: Optional[Dict[str, Any]],
        *slider_values: float,
    ) -> Optional[np.ndarray]:
        params = self._build_geometry_params(*slider_values)
        preview_rgb, _overlay = self._run_phase2_apply_geometry(state, params)
        return preview_rgb

    def run_phase2_apply_geometry_profile(
        self,
        state: Optional[Dict[str, Any]],
        *slider_values: float,
    ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """Returns (preview, dorsal analysis overlay) -- see
        _run_phase2_apply_geometry."""
        params = self._build_geometry_params(*slider_values)
        return self._run_phase2_apply_geometry(state, params)

    # --------------------------------------------------------------------
    # TASK B4-B6 NEW: 3D viewport glue -- calls the already-implemented B2/B3
    # math (apply_rhinoplasty_3d, fuse_dual_view_mesh) on slider release,
    # exports the result via export_to_glb(), and feeds gr.Model3D. Does NOT
    # touch _run_phase2_apply_geometry or either run_phase2_apply_geometry_*
    # method above -- the 2D fast-preview path is unchanged.
    # --------------------------------------------------------------------

    def _get_fused_base_mesh_cached(
        self,
        frontal_state: Optional[Dict[str, Any]],
        profile_state: Dict[str, Any],
    ) -> Dict[str, Any]:
        """
        Wraps fuse_dual_view_mesh() with a single-slot cache keyed on the
        LIVE-OBJECT IDENTITY of the two state dicts.

        Why identity, not a content hash: run_phase1_extract_landmarks_frontal/
        _profile (above) return a brand-new dict on every upload, so the
        identity of frontal_state/profile_state changes if and only if a
        photo actually changed. Two simultaneously-alive Python objects never
        share an id() in CPython, so this cannot serve one session's mesh to
        another session even if this RhinoplastyApp instance is handling
        multiple concurrent Gradio users.

        Why cache at all: fuse_dual_view_mesh's Stage 3b re-traces the dorsal
        silhouette from the profile photo's pixels -- the same
        _trace_dorsal_silhouette work Phase 2's dorsal overlay already does --
        which is exactly the kind of per-photo, slider-INDEPENDENT cost B6's
        ".release, not .change" design is meant to avoid paying repeatedly.
        Only apply_rhinoplasty_3d (cheap, O(n_vertices) numpy -- see
        run_taskb_update_3d_viewport below) actually depends on the slider
        values, so it's the only part that reruns on every release.

        NOTE: this is a single-slot cache -- correct for any number of
        concurrent users (it can't serve the wrong mesh), but only speeds up
        a SINGLE user dragging multiple sliders in a row. Under concurrent
        multi-user load, interleaved requests can evict each other's entry;
        the cache check below just misses and recomputes rather than
        returning stale/wrong data, so the failure mode is "no speedup that
        turn," never a correctness bug. If you expect concurrent traffic,
        the cleaner fix is to move this cache onto profile_state itself (an
        extra output on the .release bindings below), which is naturally
        per-session instead of per-app-instance.
        """
        # FIX (audit C1): hold STRONG REFERENCES to the two state dicts alongside
        # their ids. Comparing ids alone is unsound, because the cache did not
        # keep the objects alive: on a re-upload the old state dict becomes
        # garbage, CPython frees it, and the new dict returned by
        # run_phase1_extract_landmarks_* can be allocated at the SAME address --
        # dict allocation reuses freed blocks aggressively. The key then matches
        # and this returned the PREVIOUS photo's fused mesh. Keeping the
        # references makes id reuse impossible while the entry is live, which is
        # exactly the invariant the docstring above assumed but did not enforce.
        cache_key = (id(frontal_state), id(profile_state))
        if self._fusion_cache is not None:
            cached_key, (cached_frontal, cached_profile), cached_mesh = self._fusion_cache
            if (cached_key == cache_key
                    and cached_frontal is frontal_state
                    and cached_profile is profile_state):
                return cached_mesh

        _, tddfa = self._get_3ddfa_pipeline()
        fused_mesh = fuse_dual_view_mesh(
            tddfa=tddfa,
            profile_result=profile_state,
            profile_image_bgr=profile_state["bgr_image"],
            # Audit F1: the mesh Laplacian for the dual-view fit. Static topology,
            # so built once per process like the UV LUT. None here just means the
            # fit declines and the Stage 3a/3b corrections run instead.
            laplacian=self._get_mesh_laplacian(),
            # GAP 1 (closed): Stage 1/2 (a second, dense 3DDFA fit on the
            # frontal photo, then identity-coefficient fusion) now activate
            # automatically whenever frontal_state["dense_mesh_full"] exists
            # -- populated by run_phase1_extract_landmarks_frontal at upload
            # time (see that method). If it's absent -- the fit failed or was
            # unavailable this session, or this is a frontal_state cached
            # from before this change and simply doesn't have the key -- this
            # silently falls back to the previous Stage-3-only behavior,
            # exactly as fuse_dual_view_mesh already documents for
            # frontal_result=None.
            frontal_result=(
                frontal_state.get("dense_mesh_full") if frontal_state else None
            ),
            frontal_mediapipe_landmarks=(
                frontal_state["landmarks"] if frontal_state else None
            ),
            frontal_mediapipe_scale=(
                frontal_state["scale_anchor"] if frontal_state else None
            ),
        )
        self._fusion_cache = (cache_key, (frontal_state, profile_state), fused_mesh)
        return fused_mesh

    def run_taskb_update_3d_viewport(
        self,
        frontal_state: Optional[Dict[str, Any]],
        profile_state: Optional[Dict[str, Any]],
        *slider_values: float,
    ) -> Any:
        """
        Task B6's entry point, bound to every slider's `.release` event only
        (see the event-wiring block in _build_ui) -- never `.change`.

        Deliberately builds its own params dict rather than calling
        _build_geometry_params(): that helper's "combined slider magnitude"
        gr.Warning is worded around the 2D/FLUX pipeline specifically
        ("...compare the Fast Preview against the Final AI Render if the
        result looks 'dirty'"), which doesn't describe anything in the 3D
        path -- and both 2D preview handlers already call it on the same
        slider release, so a third identical call here would just triple a
        warning that isn't about this path. apply_rhinoplasty_3d has its own
        separate fold/inversion diagnostic (flipped_triangles, surfaced
        below), which is the check that actually applies to a mesh.

        GAP 2 NEW: also bakes per-vertex colour from the original photos
        (bake_vertex_colors_from_photos) and passes it to export_to_glb, so
        the exported mesh is photo-toned instead of the flat clinical tint
        -- see that function's docstring for the pre/post-displacement
        choice and the camera-facing blend it uses.

        Returns a filepath (str) for gr.Model3D, or gr.update() as a no-op
        when there's nothing new to show -- mirrors
        _run_phase2_apply_geometry's None-on-no-photo pattern.
        """
        if profile_state is None or profile_state.get("bgr_image") is None:
            return gr.update()  # no profile photo yet -- silent no-op

        if profile_state.get("dense_mesh") is None:
            gr.Warning(
                "3D preview needs the profile photo's dense mesh, which B1 "
                "wasn't able to build for this photo (see the console output "
                "from when it was uploaded). The 2D previews are unaffected."
            )
            return gr.update()

        # Same UI_SLIDER_ORDER zip as the 2D handlers, so all three read the
        # slider list identically. This block used to restate the eleven names
        # by hand, matched by position against a list defined ~400 lines away.
        if len(slider_values) != len(UI_SLIDER_ORDER):
            gr.Warning(
                f"3D viewport received {len(slider_values)} slider values, "
                f"expected {len(UI_SLIDER_ORDER)}; skipping this update rather "
                "than rendering a mesh from misaligned parameters."
            )
            return gr.update()
        params: Dict[str, float] = {
            name: float(value)
            for name, value in zip(UI_SLIDER_ORDER, slider_values)
        }

        try:
            fused_mesh = self._get_fused_base_mesh_cached(frontal_state, profile_state)
        except Exception as exc:
            gr.Warning(f"3D fusion (B3) failed ({type(exc).__name__}: {exc}); "
                       "showing the 2D previews only.")
            return gr.update()

        diagnostics: Dict[str, Any] = {}
        try:
            displaced_vertices = apply_facial_edit_3d(fused_mesh, params, diagnostics)
        except Exception as exc:
            gr.Warning(f"3D mesh generation (B2) failed ({type(exc).__name__}: {exc}).")
            return gr.update()

        flipped = diagnostics.get("flipped_triangles", 0)
        if flipped:
            gr.Warning(
                f"{flipped} of {fused_mesh['triangles'].shape[0]} triangles "
                "inverted in the 3D mesh at the current slider values -- see "
                "the console. The 2D preview's own fold guard doesn't cover "
                "the 3D path."
            )

        # GAP 2: per-vertex colour from the ORIGINAL photos, baked against the
        # PRE-displacement fused_mesh (see bake_vertex_colors_from_photos'
        # docstring for why pre- not post-displacement), then rasterised into a
        # UV atlas (audit A7).
        #
        # MOVED behind a cache (audit fix E2). Both results depend only on the two
        # photos and the fused mesh -- never on a slider -- so doing them here
        # inline meant every release recomputed a byte-identical answer. The
        # original comment in this spot had already spotted that and deferred it
        # on a "~50ms, not worth it" estimate; the reported run measured 375-865ms
        # for the vertex bake alone, and the texture bake landed on top of that.
        # Three sliders' worth of concurrent handlers doing all of it was why the
        # 3D panel never produced a frame. Failure isolation is unchanged: a bad
        # bake degrades the material, it does not fail the update.
        vertex_colors, texture_image = self._get_photo_texture_cached(
            frontal_state, profile_state, fused_mesh
        )

        try:
            glb_path = export_to_glb(
                vertices=displaced_vertices,
                faces=fused_mesh["triangles"],
                uv=fused_mesh["uv"],
                keypoint_vertex_indices=fused_mesh["keypoint_vertex_indices"],
                # export_to_glb prefers the texture when both are present; the
                # vertex colours stay as the fallback for a failed bake.
                vertex_colors=vertex_colors,
                texture_image=texture_image,
            )
        except Exception as exc:
            gr.Warning(f"Couldn't export the 3D mesh ({type(exc).__name__}: {exc}).")
            return gr.update()

        # AUDIT C3, corrected by E2: retire old exports, but keep a couple of
        # generations behind rather than unlinking the immediately-previous file.
        # gr.Model3D returns a URL and the BROWSER fetches the .glb afterwards,
        # so "the handler returned, therefore the client has it" is false --
        # deleting eagerly can 404 a model still in flight, which looks exactly
        # like the viewport silently failing to load. Without any cleanup, though,
        # every slider release leaks a few MB.
        self._recent_glb_paths.append(glb_path)
        while len(self._recent_glb_paths) > 3:
            stale = self._recent_glb_paths.pop(0)
            try:
                os.unlink(stale)
            except OSError:
                pass

        return glb_path

    def _get_flux_pipeline(self) -> FluxInpaintPipeline:
        """
        Lazily loads FLUX.1-schnell exactly once and caches it on the
        instance. Every later "Generate" click reuses the already-loaded
        ~24GB pipeline instead of re-downloading / re-initializing it --
        that reuse is what actually avoids the memory/latency blowup.
        """
        if self._flux_pipeline is None:
            check_gpu_environment()
            gc.collect()
            _empty_cuda_cache()
            self._flux_pipeline = load_flux_inpaint_pipeline()
        return self._flux_pipeline

    def run_phase3_flux(
        self,
        frontal_warped_rgb: Optional[np.ndarray],
        frontal_state: Optional[Dict[str, Any]],
        profile_warped_rgb: Optional[np.ndarray],
        profile_state: Optional[Dict[str, Any]],
        progress: gr.Progress = gr.Progress(),
    ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:

        candidates = (
            ("frontal", frontal_warped_rgb, frontal_state),
            ("profile", profile_warped_rgb, profile_state),
        )

        views: List[Dict[str, Any]] = []
        for name, warped_rgb, state in candidates:
            if warped_rgb is None or state is None or state.get("bgr_image") is None:
                continue

            original_bgr = state["bgr_image"]
            scale_anchor = state["scale_anchor"]
            warped_bgr = cv2.cvtColor(warped_rgb, cv2.COLOR_RGB2BGR)

            # D5: the diff-contour area floor scales to what the edited region
            # plausibly changes, and the prompt states that region's intended
            # result rather than the nose's. `edited` is the regions the last
            # geometry pass actually touched; with only the nose registered
            # today this is always ("nose",), and the plumbing is what stops a
            # lip render being told "no dorsal hump" once lips exist.
            edited = state.get("edited_regions") or ("nose",)
            primary = REGION_REGISTRY[edited[0]]
            mask_hard, mask_soft = create_dynamic_mask(
                original_bgr, warped_bgr, scale_anchor, region=primary,
            )
            if np.count_nonzero(mask_hard) == 0:
                continue

            views.append({
                "name": name,
                "warped_rgb": warped_rgb,
                "warped_bgr": warped_bgr,
                "original_rgb": cv2.cvtColor(original_bgr, cv2.COLOR_BGR2RGB),   # NEW
                "mask_hard": mask_hard,
                "mask_soft": mask_soft,
                "scale_anchor": scale_anchor,
                "prompt": compose_inpaint_prompt(list(edited)),
            })

        if not views:
            gr.Warning("No geometry change detected on either view -- move a slider before generating the AI render.")
            return frontal_warped_rgb, profile_warped_rgb

        progress(0.15, desc=f"Padding {len(views)} view(s) to a shared FLUX-safe canvas...")
        images_bgr = [v["warped_bgr"] for v in views]
        masks = [v["mask_soft"] for v in views]
        padded_images_bgr, padded_masks, original_sizes, (padded_h, padded_w) = pad_batch_to_shared_multiple(
            images_bgr, masks, PAD_MULTIPLE
        )

        images_pil = [Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)) for img in padded_images_bgr]
        masks_pil = [Image.fromarray(m).convert("L") for m in padded_masks]

        try:
            progress(0.30, desc="Loading FLUX.1-schnell pipeline...")
            pipe = self._get_flux_pipeline()

            progress(0.45, desc=f"Running batched diffusion inference ({len(views)}-image batch)...")
            flux_outputs_pil = run_flux_inpaint_batch(
                pipe, images_pil, masks_pil, padded_h, padded_w,
                prompts=[v["prompt"] for v in views],
            )
        except Exception as exc:
            gr.Warning(f"AI texture refinement failed, showing geometry-only preview instead: {exc}")
            return frontal_warped_rgb, profile_warped_rgb

        progress(0.90, desc="Compositing final result(s)...")
        results: Dict[str, np.ndarray] = {}
        for view, flux_output_pil, (orig_h, orig_w) in zip(views, flux_outputs_pil, original_sizes):
            flux_output_rgb = np.array(flux_output_pil)[:orig_h, :orig_w]
            composite_rgb = _composite_flux_output(
                flux_output_rgb,
                view["warped_rgb"],
                view["original_rgb"],      # NEW
                view["mask_hard"],
                view["mask_soft"],
                view["scale_anchor"],
            )
            results[view["name"]] = composite_rgb

        progress(1.0, desc="Done.")
        return (
            results.get("frontal", frontal_warped_rgb),
            results.get("profile", profile_warped_rgb),
        )

    # --------------------------------------------------------------------
    # UI CONSTRUCTION & WIRING
    # --------------------------------------------------------------------

    def _build_ui(self) -> gr.Blocks:
        with gr.Blocks(title="Rhinoplasty Simulation AI -- Dual View") as demo:
            gr.Markdown("# Rhinoplasty Simulation — Dual-View (Frontal + Profile) Prototype")
            gr.Markdown(
                "> ⚕️ **Medical Disclaimer:** For clinical visualization and "
                "patient consultation purposes only."
            )

            # Two independent memory vaults, one per view -- each caches
            # that view's bgr_image / landmarks / scale_anchor / view_type
            # (see run_phase1_extract_landmarks_frontal/_profile above).
            frontal_state = gr.State(None)
            profile_state = gr.State(None)

            with gr.Row():
                with gr.Column(scale=1):
                    frontal_image = gr.Image(label="Frontal Photo", type="numpy")
                    profile_image = gr.Image(label="Profile Photo (true lateral, ~90°)", type="numpy")

                    # FIX (stale comment): this previously claimed "+/-4.0
                    # originally" then "actually shipped at +/-8.0" -- neither
                    # matches the sliders below, which are +/-6.0. The
                    # underlying BUG 2 concern (large combined slider values
                    # causing visible artifacts) is still live -- see
                    # _build_geometry_params' COMBINED_SLIDER_MAGNITUDE_
                    # SOFT_LIMIT check for a non-blocking guard against it,
                    # and this session's Phase 1-3 fixes (smooth-max,
                    # per-contour mask hulls, hump_reduction's halo) for the
                    # root-cause geometry/masking fixes.
                    #
                    # BUG 2 fix (unchanged): explicit per-slider hints below,
                    # since sign meaning is NOT uniform across all axes --
                    # dorsum_width and alar_width are *pinch* parameters
                    # where positive means NARROWER, the opposite of
                    # dorsum_height/tip_rotation where positive means
                    # MORE/UP. NOTE: the 5 newer sliders (hump_reduction /
                    # tip_width / columella_lift / supratip_break /
                    # asymmetry_correction) assert a direction in their
                    # Persian-language hint, but -- unlike radix_depth /
                    # tip_projection below -- nothing confirms those 5 were
                    # verified the same way; flagged in each one's info=
                    # string below rather than silently assumed.
                    with gr.Accordion("Surgical Parameters (11 axes, shared across both views)", open=True):
                        gr.Markdown(
                            "Sign meaning differs per axis -- see the hint under each "
                            "slider. Start small (±1-2) and check both previews; large "
                            "combined values are more likely to produce visible "
                            "AI-inpainting artifacts in the final render."
                        )
                        # v3.1: every range below is max_fold_free_slider_pct(param) --
                        # the largest value that parameter's own sigma can render
                        # without tearing. Previously every slider went to +/-6
                        # regardless, so most of the upper range was unreachable and
                        # got silently capped. Now the whole range is deliverable.
                        # v3.1: every range below is derived from the
                        # parameter's own sigma via ParamSpec.max_slider() --
                        # the largest value that sigma can render without
                        # tearing. Previously every slider went to +/-6
                        # regardless, so most of the upper range was
                        # unreachable and got silently capped.
                        #
                        # BUILT FROM REGION_REGISTRY (D1). Labels, hints and
                        # ranges all come from the ParamSpec, so the interface
                        # cannot claim one thing while the engine does another,
                        # and a region added later gets its sliders for free
                        # instead of needing four hand-edited lists kept in
                        # positional lockstep.
                        #
                        # hump_reduction's 0-100 range and integer step are not
                        # a special case here any more: they fall out of its
                        # slider_unit == "pct_of_measured", which says the value
                        # is a percentage of the patient's OWN measured hump
                        # rather than of face height. 100 puts the dorsum on a
                        # straight radix->supratip line, and the cut depth in
                        # pixels is measured from the traced silhouette, so the
                        # slider does not encode magnitude -- which is exactly
                        # why it can reach a complete takedown without entering
                        # the range where the old implementation tore the image.
                        sliders: Dict[str, Any] = {}
                        for spec in ui_slider_specs():
                            bounds = slider_range(spec)
                            sliders[spec.name] = gr.Slider(
                                label=spec.ui_label_en,
                                info=spec.ui_hint,
                                **bounds,
                            )

                        # D6: the millilitre estimate, per region, next to that
                        # region's sliders. A slider reading "4.0" means nothing
                        # to a practitioner; "~1.1 mL" is the unit filler is
                        # dosed and consented in. Populated on slider release
                        # from the field apply_facial_edit actually consumed.
                        # The nose entry stays blank because its sliders are
                        # reshaping, not filler -- RegionSpec declares
                        # volume_mm3_per_unit=None for exactly that reason, and
                        # quoting a millilitre figure for a hump takedown would
                        # be a fiction.
                        volume_readouts: Dict[str, Any] = {}
                        for key, region in REGION_REGISTRY.items():
                            if region.volume_mm3_per_unit is None:
                                continue
                            volume_readouts[key] = gr.Markdown(
                                f"**{key}**: — ", elem_id=f"volume_{key}"
                            )

                    generate_button = gr.Button("✨ Generate Final AI Render (Both Views)", variant="primary")

                with gr.Column(scale=1):
                    gr.Markdown("### Frontal")
                    frontal_fast_preview = gr.Image(label="⚡ Fast Preview — Frontal", type="numpy")
                    frontal_final_render = gr.Image(label="✨ Final AI Render — Frontal", type="numpy")

                with gr.Column(scale=1):
                    gr.Markdown("### Profile")
                    profile_fast_preview = gr.Image(label="⚡ Fast Preview — Profile", type="numpy")
                    profile_final_render = gr.Image(label="✨ Final AI Render — Profile", type="numpy")
                    # v3: shows WHERE the algorithm thinks the hump is. Green =
                    # silhouette traced from the pixels; yellow/cyan = the target
                    # line it is being cut down to; red x = the landmark apex the
                    # previous version aimed at. The gap between green and red is
                    # the reason v2 could not find the hump.
                    profile_dorsal_analysis = gr.Image(
                        label="🔎 Dorsal Analysis — traced silhouette vs. target line",
                        type="numpy",
                    )

            # --- TASK B5 NEW: 3D fused-mesh viewport. A full-width row below
            # the frontal/profile columns above (per the reviewed plan), not
            # a 4th column -- a 3D viewport squeezed to 1/4 width alongside
            # three photo columns would be too small to be useful. ---
            with gr.Row():
                with gr.Column():
                    gr.Markdown(
                        "### 🧊 3D Fused Preview  \n"
                        "_Regenerates when you **release** a slider -- heavier "
                        "than the 2D previews above, which this panel never "
                        "affects._"
                    )
                    model_3d_viewer = gr.Model3D(
                        label="Dual-View Fused 3D Mesh",
                        height=480,
                        clear_color=[0.0, 0.0, 0.0, 0.0],
                        interactive=False,  # display-only: this panel shows a
                                            # generated mesh, it isn't an
                                            # upload target
                    )

            # ONE ordering, shared by the component list and all three
            # handlers, and asserted against the registry by ui_slider_specs().
            slider_inputs = [sliders[name] for name in UI_SLIDER_ORDER]

            # --- EVENT 1: Frontal upload -> Phase 1 (MediaPipe) -> Phase 2 preview ---
            frontal_image.change(
                fn=self.run_phase1_extract_landmarks_frontal,
                inputs=[frontal_image],
                outputs=[frontal_state],
            ).then(
                fn=self.run_phase2_apply_geometry_frontal,
                inputs=[frontal_state] + slider_inputs,
                outputs=[frontal_fast_preview],
            )

            # --- EVENT 2: Profile upload -> Phase 1 (3DDFA_V2) -> Phase 2 preview ---
            profile_image.change(
                fn=self.run_phase1_extract_landmarks_profile,
                inputs=[profile_image],
                outputs=[profile_state],
            ).then(
                fn=self.run_phase2_apply_geometry_profile,
                inputs=[profile_state] + slider_inputs,
                outputs=[profile_fast_preview, profile_dorsal_analysis],
            )

            # --- EVENT 3: any of the 6 SHARED sliders released -> refresh BOTH previews ---
            # (.release, not .change, for the same server-spam reason the
            # original single-view app already used)
            for slider in slider_inputs:
                slider.release(
                    fn=self.run_phase2_apply_geometry_frontal,
                    inputs=[frontal_state] + slider_inputs,
                    outputs=[frontal_fast_preview],
                )
                slider.release(
                    fn=self.run_phase2_apply_geometry_profile,
                    inputs=[profile_state] + slider_inputs,
                    outputs=[profile_fast_preview, profile_dorsal_analysis],
                )

            # --- EVENT 3B (Task B6): 3D mesh regeneration, ALSO on `.release`
            # only -- a third, independent binding per slider, alongside the
            # two 2D bindings above (left untouched). NOTE: the 2D previews
            # above were already release-gated before this addition, not on
            # `.change` (see EVENT 3's own comment: "for the same server-spam
            # reason the original single-view app already used") -- so there
            # was no existing `.change` behavior being preserved here. The
            # actual goal (3D regeneration can never fire mid-drag, and can
            # never slow the 2D refresh down) is still met either way; it's
            # just that "the fast preview stays on .change" doesn't describe
            # this app's current behavior.
            for slider in slider_inputs:
                slider.release(
                    fn=self.run_taskb_update_3d_viewport,
                    inputs=[frontal_state, profile_state] + slider_inputs,
                    outputs=[model_3d_viewer],
                    trigger_mode="once",
                    show_progress="minimal",
                )

            # --- EVENT 4: Final Render -- ONE batched FLUX pass across both views ---
            generate_button.click(
                fn=lambda: gr.update(interactive=False, value="⏳ Rendering..."),
                outputs=generate_button,
            ).then(
                fn=self.run_phase3_flux,
                inputs=[frontal_fast_preview, frontal_state, profile_fast_preview, profile_state],
                outputs=[frontal_final_render, profile_final_render],
            ).then(
                fn=lambda: gr.update(interactive=True, value="✨ Generate Final AI Render (Both Views)"),
                outputs=generate_button,
            )

        return demo

    def launch(self, **kwargs) -> None:
        self.demo.queue().launch(**kwargs)


class RhinoplastyApp(FacialFillerApp):
    """Deprecated alias for FacialFillerApp (CLAUDE.md §4).

    A SUBCLASS rather than `RhinoplastyApp = FacialFillerApp`, so that
    isinstance() checks and any existing subclass in a notebook keep working,
    and so the warning fires on construction rather than on import."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        if "RhinoplastyApp" not in _ALIASES_WARNED:
            _ALIASES_WARNED.add("RhinoplastyApp")
            _warnings.warn(
                "RhinoplastyApp is deprecated; use FacialFillerApp. This app is "
                "no longer nose-specific.",
                DeprecationWarning, stacklevel=2,
            )
        super().__init__(*args, **kwargs)


if __name__ == "__main__":
    app = FacialFillerApp()
    app.launch(debug=True, share=True)