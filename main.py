"""
main.py - Master Pipeline Runner
Quantum-Inspired Deep Learning Models for Mapping of Groundwater Potential
Study Area: Anantapur District, Andhra Pradesh, India

Usage:
    python main.py                  # Default: full pipeline execution
    python main.py --mode resume    # Fast run: uses checkpoints/saved models for mapping & GIS
    python main.py --mode test      # Run full pytest suite (121 tests)
    python main.py --step <step>    # Run a specific stage
"""

import sys
import os
import time
import argparse
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PYTHON = sys.executable

STEPS = [
    ("1. ENVIRONMENT & DATA VALIDATION", [
        [PYTHON, "-m", "pytest", "tests/test_environment.py", "-q"],
        [PYTHON, "src/validation/validate_vectors.py"],
        [PYTHON, "src/validation/validate_rasters.py"],
        [PYTHON, "src/validation/verify_cnn_stack.py"]
    ]),
    ("2. FEATURE GENERATION & CNN STACK", [
        [PYTHON, "src/features/build_final_feature_dataset.py"],
        [PYTHON, "src/features/build_cnn_8band_stack.py"]
    ]),
    ("3. SPATIAL CV FOLD GENERATION", [
        [PYTHON, "src/validation/spatial_cv.py"]
    ]),
    ("4. BASELINE MODEL TRAINING (SPATIAL CV)", [
        [PYTHON, "src/models/step17_run_cv.py"]
    ]),
    ("5. QUANTUM-INSPIRED OPTIMIZATION (QI-CNN)", [
        [PYTHON, "src/models/step17_run_qi_cnn.py"]
    ]),
    ("6. CGWB DEPTH EXPERIMENT (BENCHMARK)", [
        [PYTHON, "src/models/cgwb_depth_experiment.py"]
    ]),
    ("7. MODEL EVALUATION & COMPARISON", [
        [PYTHON, "src/validation/step17_evaluate.py"],
        [PYTHON, "src/validation/data_quality.py"]
    ]),
    ("8. EXPLAINABILITY & UNCERTAINTY", [
        [PYTHON, "src/validation/step21_explainability.py"],
        [PYTHON, "src/validation/step21_sensitivity.py"],
        [PYTHON, "src/validation/step21_uncertainty.py"]
    ]),
    ("9. GROUNDWATER POTENTIAL MAPPING", [
        [PYTHON, "src/visualization/step17_map_resume.py"]
    ]),
    ("10. GIS READY DELIVERABLES", [
        [PYTHON, "src/visualization/step22_final_map_outputs.py"]
    ]),
    ("11. FINAL TEST SUITE VALIDATION", [
        [PYTHON, "-m", "pytest", "tests/", "-q"]
    ])
]

STEP_MAP = {
    "validate": 0,
    "features": 1,
    "cv": 2,
    "train": 3,
    "qi": 4,
    "cgwb": 5,
    "evaluate": 6,
    "explain": 7,
    "map": 8,
    "gis": 9,
    "test": 10
}


def run_command(cmd, step_name):
    print(f"\n>>> Running: {' '.join(cmd)}")
    t0 = time.time()
    res = subprocess.run(cmd, cwd=str(ROOT))
    elapsed = time.time() - t0
    if res.returncode != 0:
        print(f"\n[ERROR] Step '{step_name}' failed with return code {res.returncode}")
        sys.exit(res.returncode)
    print(f"[OK] Completed in {elapsed:.1f}s")
    return elapsed


def main():
    parser = argparse.ArgumentParser(description="Groundwater Quantum Project - Pipeline Runner")
    parser.add_argument("--mode", choices=["full", "resume", "test"], default="full",
                        help="Execution mode: full (retrain/recompute), resume (fast checkpoint-based), or test")
    parser.add_argument("--step", choices=list(STEP_MAP.keys()), default=None,
                        help="Execute a specific pipeline step only")
    args = parser.parse_args()

    print("=" * 80)
    print(" GROUNDWATER POTENTIAL MAPPING - QUANTUM-INSPIRED DEEP LEARNING")
    print(" Study Area: Anantapur District, Andhra Pradesh, India")
    print(f" Execution Mode: {args.mode.upper()}")
    print("=" * 80)

    total_start = time.time()

    if args.step:
        idx = STEP_MAP[args.step]
        step_name, cmds = STEPS[idx]
        print(f"\nExecuting Single Step: {step_name}")
        for cmd in cmds:
            run_command(cmd, step_name)
        print(f"\nStep completed in {time.time() - total_start:.1f}s")
        return

    if args.mode == "test":
        print("\nRunning automated test suite...")
        run_command([PYTHON, "-m", "pytest", "tests/", "-v"], "Test Suite")
        print(f"\nAll tests completed in {time.time() - total_start:.1f}s")
        return

    selected_steps = STEPS.copy()
    if args.mode == "resume":
        # In resume mode, skip heavy QIEA/CV refitting if checkpoints and models already exist
        print("\n[INFO] Fast Resume Mode: using existing trained models and checkpoints where available.")
        # Retain validation, feature check, evaluation, explainability, mapping, GIS, and test
        skip_indices = {3, 4}  # skip full CV retraining & QI search
        selected_steps = [s for i, s in enumerate(STEPS) if i not in skip_indices]

    for step_title, cmds in selected_steps:
        print(f"\n{'=' * 60}")
        print(f" {step_title}")
        print(f"{'=' * 60}")
        for cmd in cmds:
            run_command(cmd, step_title)

    total_elapsed = time.time() - total_start
    print("\n" + "=" * 80)
    print(f" PIPELINE RUN COMPLETE - ALL STEPS SUCCESSFUL ({total_elapsed:.1f}s)")
    print(" Deliverables available in:")
    print("   - GIS GeoTIFFs & Vectors:  gis/outputs/ & results/maps/")
    print("   - QGIS Project File:       gis/Anantapur_Groundwater_Potential.qgs")
    print("   - High-Res Figures:        outputs/figures/")
    print("   - Quantitative Metrics:    outputs/metrics/")
    print("=" * 80)


if __name__ == "__main__":
    main()
