import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile


def _synthetic_gel(path: Path) -> None:
    height = 220
    width = 360
    image = np.full((height, width), 12, dtype=np.float32)
    centers = np.linspace(35, 325, 12).astype(int)
    y = np.arange(height)
    for i, center in enumerate(centers):
        lane_profile = np.exp(-((np.arange(width) - center) ** 2) / (2 * 5.0**2))
        image += 15 * lane_profile[None, :]
        upper_amp = 130 if i % 3 == 0 else 70
        lower_amp = 60 if i % 3 == 0 else 125
        if i in {1, 4}:
            bands = [(150, 110)]
        else:
            bands = [(95, upper_amp), (150, lower_amp)]
        for row, amp in bands:
            band_profile = np.exp(-((y - row) ** 2) / (2 * 2.8**2))
            image += amp * band_profile[:, None] * lane_profile[None, :]

    rgb = np.stack([image, image, image], axis=-1)
    rgb = np.clip(rgb, 0, 255).astype(np.uint8)
    tifffile.imwrite(path, rgb)


def test_cli_writes_csv_png_and_json_for_single_tif(tmp_path):
    input_path = tmp_path / "synthetic.tif"
    output_dir = tmp_path / "out"
    _synthetic_gel(input_path)

    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "codex_gel_analyzer.gel_band_analyzer",
            "--input",
            str(input_path),
            "--output-dir",
            str(output_dir),
            "--n-lanes",
            "12",
            "--no-interactive",
        ],
        cwd=Path(__file__).resolve().parents[2],
        text=True,
        encoding="utf-8",
        errors="replace",
        capture_output=True,
        check=False,
    )

    assert completed.returncode == 0, completed.stderr + completed.stdout
    csv_path = output_dir / "synthetic_results.csv"
    png_path = output_dir / "synthetic_annotated.png"
    json_path = output_dir / "synthetic_analysis.json"
    assert csv_path.exists()
    assert png_path.exists()
    assert json_path.exists()

    df = pd.read_csv(csv_path, encoding="utf-8-sig")
    assert list(df.columns) == [
        "泳道编号",
        "样本名称",
        "条带数",
        "上条带位置",
        "上条带亮度",
        "下条带位置",
        "下条带亮度",
        "得分",
        "需复核",
        "备注",
    ]
    assert len(df) == 12

    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert len(payload["lanes"]) == 12
    assert "1" in payload["bands_by_lane"]
    assert "group_references" in payload


def test_cli_ignores_previous_analysis_when_estimating_band_references(tmp_path):
    input_path = tmp_path / "shifted.tif"
    output_dir = tmp_path / "out"
    output_dir.mkdir()
    (output_dir / "other_analysis.json").write_text(
        '{"group_references":{"1":{"upper_ref":10,"lower_ref":20}}}',
        encoding="utf-8",
    )

    height = 260
    width = 360
    image = np.full((height, width), 12, dtype=np.float32)
    centers = np.linspace(35, 325, 12).astype(int)
    y = np.arange(height)
    for center in centers:
        lane_profile = np.exp(-((np.arange(width) - center) ** 2) / (2 * 5.0**2))
        image += 15 * lane_profile[None, :]
        for row, amp in [(130, 120), (190, 90)]:
            band_profile = np.exp(-((y - row) ** 2) / (2 * 2.8**2))
            image += amp * band_profile[:, None] * lane_profile[None, :]
    tifffile.imwrite(input_path, np.clip(np.stack([image, image, image], axis=-1), 0, 255).astype(np.uint8))

    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "codex_gel_analyzer.gel_band_analyzer",
            "--input",
            str(input_path),
            "--output-dir",
            str(output_dir),
            "--n-lanes",
            "12",
            "--no-interactive",
        ],
        cwd=Path(__file__).resolve().parents[2],
        text=True,
        encoding="utf-8",
        errors="replace",
        capture_output=True,
        check=False,
    )

    assert completed.returncode == 0, completed.stderr + completed.stdout
    payload = json.loads((output_dir / "shifted_analysis.json").read_text(encoding="utf-8"))
    refs = payload["group_references"]["1"]
    assert payload["analysis_scope"] == "per_image"
    assert refs["upper_ref"] > 100
    assert refs["lower_ref"] > 160

def test_test_tif_marks_uncertain_brightness_for_review_with_manual_boundaries(tmp_path):
    repo = Path(__file__).resolve().parents[2]
    input_path = repo / "test.tif"
    output_dir = tmp_path / "review_needed"

    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "codex_gel_analyzer.gel_band_analyzer",
            "--input",
            str(input_path),
            "--output-dir",
            str(output_dir),
            "--n-lanes",
            "12",
            "--lane-boundaries",
            "125,1530",
            "--no-interactive",
        ],
        cwd=repo,
        text=True,
        encoding="utf-8",
        errors="replace",
        capture_output=True,
        check=False,
    )

    assert completed.returncode == 0, completed.stderr + completed.stdout
    df = pd.read_csv(output_dir / "test_results.csv", encoding="utf-8-sig")
    review_lanes = set(df.loc[df["需复核"] == "是", "泳道编号"].astype(int))
    assert {2, 3, 6, 8, 12}.issubset(review_lanes)
    assert df.loc[df["泳道编号"].isin(review_lanes), "得分"].isna().all()
    assert "[复核]" in completed.stdout


def test_cli_accepts_manual_band_reference_rows_without_interactive_window(tmp_path):
    repo = Path(__file__).resolve().parents[2]
    input_path = repo / "test.tif"
    output_dir = tmp_path / "manual_refs"

    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "codex_gel_analyzer.gel_band_analyzer",
            "--input",
            str(input_path),
            "--output-dir",
            str(output_dir),
            "--n-lanes",
            "12",
            "--lane-boundaries",
            "125,1530",
            "--band-refs",
            "450,510",
            "--no-interactive",
        ],
        cwd=repo,
        text=True,
        encoding="utf-8",
        errors="replace",
        capture_output=True,
        check=False,
    )

    assert completed.returncode == 0, completed.stderr + completed.stdout
    payload = json.loads((output_dir / "test_analysis.json").read_text(encoding="utf-8"))
    refs = payload["group_references"]["1"]
    assert refs == {"upper_ref": 450.0, "lower_ref": 510.0}


def test_source_has_no_mojibake_question_mark_prompts():
    repo = Path(__file__).resolve().parents[2]
    source = (repo / "codex_gel_analyzer" / "gel_band_analyzer.py").read_text(encoding="utf-8")

    assert "???" not in source
