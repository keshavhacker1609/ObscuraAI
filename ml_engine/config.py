"""
Global configuration for ObscuraAI: paths, dataset generation, probe and
mitigation hyperparameters, and reproducibility seeds.
"""

from pathlib import Path

# ─── Paths ────────────────────────────────────────────────────────────────────
ROOT_DIR        = Path(__file__).parent
DATA_DIR        = ROOT_DIR / "data"
RESULTS_DIR     = ROOT_DIR / "results"
STATIC_DIR      = ROOT_DIR / "static"
PLOTS_DIR       = STATIC_DIR / "plots"
MODELS_DIR      = ROOT_DIR / "saved_models"

for _d in [DATA_DIR, RESULTS_DIR, STATIC_DIR, PLOTS_DIR, MODELS_DIR]:
    _d.mkdir(parents=True, exist_ok=True)

# ─── Reproducibility ──────────────────────────────────────────────────────────
RANDOM_SEED     = 42
BENCHMARK_SEEDS = [0, 1, 2, 3, 4]

# ─── Dataset ──────────────────────────────────────────────────────────────────
DATASET_NAME    = "synthetic"          # "synthetic" | "uploaded" | "real"
EMBEDDING_DIM   = 512
TEST_SIZE       = 0.20

# Synthetic testbed (see data/synthetic.py). Values chosen so baseline leakage
# is high but not trivially perfect, and verification is non-trivial.
SYNTHETIC = {
    "n_samples":         12_000,
    "imgs_per_identity": 8,
    "a_lin":             0.03,   # linearly decodable attribute signal
    "a_nl":              0.12,   # sign-flipped (non-linear) attribute signal
    "sigma_intra":       1.20,   # within-identity variation
    "identity_dim":      64,     # intrinsic dimension of identity variation
}
SYNTHETIC_N     = SYNTHETIC["n_samples"]   # backwards compatibility

# ─── Sensitive Attributes ─────────────────────────────────────────────────────
ATTRIBUTES = {
    "gender":    {"n_classes": 2, "labels": ["Female", "Male"]},
    "age_group": {"n_classes": 4, "labels": ["0-18", "19-35", "36-60", "60+"]},
    "ethnicity": {"n_classes": 5, "labels": ["White", "Black", "Asian", "Indian", "Other"]},
}

# INLP baseline (Ravfogel et al., 2020): linear classifiers removed per attribute
INLP_ITERS      = 10


def attribute_schema(ds: dict) -> dict:
    """Attributes a dataset carries: {name: {"n_classes", "labels"}}.

    Real datasets store their own schema (CelebA: gender, age; RFW: ethnicity);
    the synthetic testbed uses ATTRIBUTES.
    """
    schema = (ds.get("meta") or {}).get("attributes")
    if schema:
        return schema
    return {a: c for a, c in ATTRIBUTES.items() if a in ds}


# ─── Attacker Probes ──────────────────────────────────────────────────────────
LR_MAX_ITER     = 2000
MLP_HIDDEN      = (256, 128)
MLP_EPOCHS      = 40
MLP_LR          = 1e-3
MLP_BATCH_SIZE  = 256

# ─── Adversarial Mitigation (GRL) ─────────────────────────────────────────────
ADV_EPOCHS      = 40
ADV_LR          = 1e-3
ADV_LAMBDA      = 1.0               # attribute adversary weight
ADV_LAMBDA_GRID = [0.0, 0.5, 1.0, 2.0, 4.0]

# ─── Noise Injection ──────────────────────────────────────────────────────────
NOISE_SIGMA     = 1.0               # expected noise norm relative to the unit embedding
NOISE_SIGMA_GRID = [0.0, 0.5, 1.0, 2.0]

# ─── Verification utility ─────────────────────────────────────────────────────
FAR_TARGETS     = [1e-3, 1e-2]
N_IMPOSTOR_PAIRS = 200_000

# ─── Risk Thresholds (best-probe AUC) ─────────────────────────────────────────
RISK_THRESHOLDS = {
    "CRITICAL": 0.90,
    "HIGH":     0.75,
    "MEDIUM":   0.60,
    "LOW":      0.55,
}

# ─── Plotting ─────────────────────────────────────────────────────────────────
PLOT_DPI        = 150
PLOT_STYLE      = "dark_background"
PALETTE         = {
    "primary":   "#6366f1",
    "secondary": "#a78bfa",
    "accent":    "#22d3ee",
    "success":   "#34d399",
    "warning":   "#f59e0b",
    "danger":    "#f43f5e",
    "bg":        "#0f172a",
    "surface":   "#1e293b",
    "text":      "#e2e8f0",
}

# ─── API ──────────────────────────────────────────────────────────────────────
API_HOST        = "0.0.0.0"
API_PORT        = 8000
