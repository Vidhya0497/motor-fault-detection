"""
Read-only research and system metadata helpers for Admin dashboard pages.

This module only loads existing files. It does not train, adapt, resample,
recalculate research metrics, or modify model artifacts.
"""

from pathlib import Path
import re
import sys

import pandas as pd
import torch

from src import config
from src.adaptation import AdaptationError, validate_prediction_bundle


def load_csv_if_present(path, required_columns=None):
    """Load a result CSV or return an empty frame and a clear status."""

    file_path = Path(path)
    if not file_path.is_file():
        return pd.DataFrame(), f"Missing file: {file_path.name}"

    try:
        frame = pd.read_csv(file_path)
    except (pd.errors.EmptyDataError, pd.errors.ParserError, UnicodeDecodeError, OSError) as exc:
        return pd.DataFrame(), f"Unreadable file: {file_path.name}"
    except Exception as exc:
        return pd.DataFrame(), f"Unreadable file: {file_path.name}"

    if required_columns:
        missing = [
            column
            for column in required_columns
            if column not in frame.columns
        ]
        if missing:
            return frame, "Missing metrics: " + ", ".join(missing)

    return frame, "Loaded"


def load_validation_sources():
    """Load existing consolidated and external/self-adaptation summaries."""

    consolidated, consolidated_status = load_csv_if_present(
        config.CONSOLIDATED_RESULTS_PATH,
    )
    n09, n09_status = load_csv_if_present(
        config.RESULTS_DIR / "n09_self_adapted_summary.csv",
    )
    mfpt_external, mfpt_external_status = load_csv_if_present(
        config.RESULTS_DIR / "mfpt_external_summary.csv",
    )
    mfpt_self, mfpt_self_status = load_csv_if_present(
        config.RESULTS_DIR / "mfpt_self_adapted_summary.csv",
    )

    return {
        "consolidated": consolidated,
        "consolidated_status": consolidated_status,
        "n09": n09,
        "n09_status": n09_status,
        "mfpt_external": mfpt_external,
        "mfpt_external_status": mfpt_external_status,
        "mfpt_self": mfpt_self,
        "mfpt_self_status": mfpt_self_status,
    }


def known_failure_visibility(sources):
    """Report whether the existing result files expose known failure evidence."""

    consolidated = sources["consolidated"]
    n09 = sources["n09"]
    mfpt_external = sources["mfpt_external"]
    mfpt_self = sources["mfpt_self"]

    n09_failure = False
    if not consolidated.empty:
        n09_mask = (
            consolidated.astype(str).apply(
                lambda row: "N09_M07_F10" in " ".join(row.astype(str)),
                axis=1,
            )
        )
        n09_failure = bool(n09_mask.any())

    mfpt_failure = False
    if not mfpt_external.empty:
        mfpt_failure = bool(
            mfpt_external.astype(str).apply(
                lambda row: "External cross-rig evaluation" in " ".join(row.astype(str)),
                axis=1,
            ).any()
        )

    n09_adaptation = (
        not n09.empty
        or (
            not consolidated.empty
            and "N09 self-adapted" in consolidated.astype(str).to_string()
        )
    )

    return {
        "n09_frozen_failure": n09_failure,
        "n09_adaptation_improvement": n09_adaptation,
        "mfpt_frozen_failure": mfpt_failure,
        "mfpt_self_adaptation": (
            not mfpt_self.empty
        ),
    }


def parse_benchmark_report(path=None):
    """Read numeric values from the existing benchmark text report."""

    report_path = Path(path) if path else config.DEPLOYMENT_BENCHMARK_PATH
    if not report_path.is_file():
        return {}, f"Missing file: {report_path.name}"

    try:
        text = report_path.read_text(encoding="utf-8")
    except (UnicodeDecodeError, OSError):
        return {}, f"Unreadable file: {report_path.name}"

    patterns = {
        "bundle_size_mb": r"Bundle size:\s*([0-9.]+)\s*MB",
        "total_parameters": r"Total parameters:\s*([0-9,]+)",
        "trainable_parameters": r"Trainable parameters:\s*([0-9,]+)",
        "cnn_mean_ms": r"SINGLE-WINDOW CNN INFERENCE\s*-+\s*Mean:\s*([0-9.]+)\s*ms",
        "cnn_median_ms": r"SINGLE-WINDOW CNN INFERENCE\s*-+\s*Median:\s*([0-9.]+)\s*ms",
        "cnn_p95_ms": r"SINGLE-WINDOW CNN INFERENCE\s*-+\s*95th percentile:\s*([0-9.]+)\s*ms",
        "anomaly_mean_ms": r"ANOMALY SCORING\s*-+\s*Mean:\s*([0-9.]+)\s*ms",
        "combined_mean_ms": r"COMBINED FEATURE \+ SCORING LATENCY\s*-+\s*Mean:\s*([0-9.]+)\s*ms",
        "combined_median_ms": r"COMBINED FEATURE \+ SCORING LATENCY\s*-+\s*Median:\s*([0-9.]+)\s*ms",
    }

    values = {}
    for key, pattern in patterns.items():
        match = re.search(pattern, text)
        if not match:
            continue
        raw = match.group(1).replace(",", "")
        values[key] = float(raw) if "." in raw else int(raw)

    return values, "Loaded"


def load_bundle_metadata(bundle_path=None):
    """Load and validate existing bundle metadata without changing it."""

    path = (
        Path(bundle_path).resolve()
        if bundle_path
        else config.DEFAULT_BUNDLE_PATH.resolve()
    )
    if not path.is_file():
        return None, f"Missing bundle: {path.name}"

    try:
        bundle = torch.load(
            path,
            map_location="cpu",
            weights_only=False,
        )
    except Exception:
        return None, f"Unreadable bundle: {path.name}"

    if not isinstance(bundle, dict):
        return None, f"Incompatible bundle: {path.name}"

    try:
        validate_prediction_bundle(bundle)
    except AdaptationError as exc:
        return bundle, f"Incompatible bundle: {exc}"

    return bundle, "Compatible"


def list_motor_bundles():
    """List existing motor-specific application bundles."""

    root = config.BUNDLES_DIR
    if not root.is_dir():
        return []

    rows = []
    for bundle_path in sorted(root.glob("*/*.pth")):
        bundle, status = load_bundle_metadata(bundle_path)
        rows.append(
            {
                "Motor folder": bundle_path.parent.name,
                "Operating condition": bundle_path.stem,
                "File": bundle_path.name,
                "Size (MB)": round(
                    bundle_path.stat().st_size / (1024 * 1024),
                    6,
                ),
                "Compatibility": status,
                "Bundle name": (
                    bundle.get("bundle_name")
                    if isinstance(bundle, dict)
                    else "—"
                ),
            }
        )
    return rows


def system_metadata():
    """Collect actual model, bundle and runtime metadata."""

    python_version = sys.version.split()[0]

    try:
        import numpy
        numpy_version = numpy.__version__
    except Exception:
        numpy_version = "Unavailable"

    try:
        import pandas
        pandas_version = pandas.__version__
    except Exception:
        pandas_version = "Unavailable"

    try:
        import streamlit
        streamlit_version = streamlit.__version__
    except Exception:
        streamlit_version = "Unavailable"

    try:
        import scipy
        scipy_version = scipy.__version__
    except Exception:
        scipy_version = "Unavailable"

    try:
        import sklearn
        sklearn_version = sklearn.__version__
    except Exception:
        sklearn_version = "Unavailable"

    torch_version = torch.__version__
    cuda_available = torch.cuda.is_available()

    bundle, bundle_status = load_bundle_metadata()
    benchmark, benchmark_status = parse_benchmark_report()

    source_exists = config.SOURCE_MODEL_PATH.is_file()
    healthy_reference_exists = config.HEALTHY_REFERENCE_PATH.is_file()
    default_bundle_exists = config.DEFAULT_BUNDLE_PATH.is_file()

    return {
        "application_name": "Bearing Intelligence",
        "application_version": "Not declared",
        "python": python_version,
        "numpy": numpy_version,
        "pandas": pandas_version,
        "streamlit": streamlit_version,
        "scipy": scipy_version,
        "sklearn": sklearn_version,
        "torch": torch_version,
        "device": "CUDA" if cuda_available else "CPU",
        "bundle": bundle,
        "bundle_status": bundle_status,
        "benchmark": benchmark,
        "benchmark_status": benchmark_status,
        "source_model_exists": source_exists,
        "healthy_reference_exists": healthy_reference_exists,
        "default_bundle_exists": default_bundle_exists,
    }
