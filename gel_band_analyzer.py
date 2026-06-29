#!/usr/bin/env python3
"""Agarose gel lane and band analyzer.

This module provides a small command line tool for one TIFF gel image at a
time. It detects lanes, detects bands per lane, scores lanes with the requested
3/1/2/4/0 rules, and writes CSV, PNG, and JSON outputs.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable, Sequence

import matplotlib

try:
    matplotlib.use("Qt5Agg")
except Exception:
    pass

import matplotlib.font_manager as fm
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tifffile
from scipy.ndimage import gaussian_filter1d, uniform_filter1d
from scipy.signal import find_peaks, peak_widths


@dataclass
class Config:
    lanes_per_group: int = 12
    empty_lanes_between_groups: int = 1
    lane_smooth_sigma: float = 8.0
    lane_half_width_ratio: float = 0.38
    band_baseline_window: int = 101
    band_min_distance: int = 25
    band_min_width: int = 3
    band_prominence_factor: float = 1.6
    band_prominence_min: float = 5.0
    position_tolerance: float = 30.0
    brightness_ratio_upper: float = 1.2
    brightness_ratio_lower: float = 0.8
    max_bands_per_lane: int = 2


@dataclass
class Band:
    row: float
    height: float
    prominence: float = 0.0
    width: float = 0.0
    manual: bool = False


@dataclass
class Lane:
    lane_num: int
    center: int
    left: int
    right: int
    group_index: int


@dataclass
class ScoreResult:
    score: int | None
    note: str
    needs_review: bool


@dataclass
class LaneResult:
    lane_num: int
    sample_name: str
    bands: list[Band]
    score: int | None
    note: str
    needs_review: bool
    upper_ref: float
    lower_ref: float


def configure_stdout() -> None:
    if sys.platform == "win32":
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    plt.rcParams["axes.unicode_minus"] = False
    available_fonts = {font.name for font in fm.fontManager.ttflist}
    for name in ("Microsoft YaHei", "SimHei", "SimSun", "KaiTi", "FangSong"):
        if name in available_fonts:
            plt.rcParams["font.sans-serif"] = [name, "DejaVu Sans"]
            plt.rcParams["font.family"] = "sans-serif"
            break


def sample_name_for_lane(lane_num: int, lanes_per_group: int = 12) -> str:
    """Return the fixed interleaved sample name for a lane."""
    if lane_num < 1:
        raise ValueError("lane_num must be >= 1")
    if lanes_per_group % 2 != 0:
        raise ValueError("lanes_per_group must be even for interleaved naming")

    group = (lane_num - 1) // lanes_per_group
    lane_in_group = (lane_num - 1) % lanes_per_group
    half = lanes_per_group // 2
    if lane_in_group % 2 == 0:
        sample_in_group = lane_in_group // 2 + 1
    else:
        sample_in_group = half + lane_in_group // 2 + 1
    sample_num = group * lanes_per_group + sample_in_group
    return f"样本{sample_num}"


def score_lane(
    bands: Sequence[Band],
    upper_ref: float,
    lower_ref: float,
    *,
    tolerance: float = 30.0,
    ratio_upper: float = 1.2,
    ratio_lower: float = 0.8,
) -> ScoreResult:
    """Score one lane with the requested rules."""
    ordered = sorted(bands, key=lambda b: b.row)
    if len(ordered) == 0:
        return ScoreResult(None, "异常：未检测到条带", True)

    if len(ordered) == 1:
        band = ordered[0]
        upper_distance = abs(band.row - upper_ref)
        lower_distance = abs(band.row - lower_ref)
        if upper_distance <= tolerance and upper_distance <= lower_distance:
            return ScoreResult(4, "单条带（上方位置）", False)
        if lower_distance <= tolerance:
            return ScoreResult(0, "单条带（下方位置）", False)
        return ScoreResult(
            None,
            f"异常：单条带位置不匹配（pos={band.row:.0f}, upper={upper_ref:.0f}, lower={lower_ref:.0f}）",
            True,
        )

    if len(ordered) == 2:
        upper, lower = ordered
        if lower.height > 0:
            ratio = upper.height / lower.height
        elif upper.height > 0:
            ratio = math.inf
        else:
            ratio = 1.0

        min_height = min(upper.height, lower.height)
        max_height = max(upper.height, lower.height)
        weak_fraction = min_height / max_height if max_height > 0 else 1.0
        if weak_fraction < 0.18:
            return ScoreResult(
                None,
                f"亮度需复核：检测到极弱带/副带（ratio={ratio:.2f}）",
                True,
            )

        equal_lower = 0.95
        equal_upper = 1.05
        if equal_lower <= ratio <= equal_upper:
            return ScoreResult(2, f"双条带（亮度相当，ratio={ratio:.2f}）", False)

        review_lower = ratio_lower * 0.9
        review_upper = ratio_upper * 1.1
        if review_lower <= ratio <= review_upper:
            return ScoreResult(
                None,
                f"亮度需复核：双条带亮度接近判定边界（ratio={ratio:.2f}）",
                True,
            )

        if ratio > review_upper:
            return ScoreResult(3, f"双条带（上方更亮，ratio={ratio:.2f}）", False)
        if ratio < review_lower:
            return ScoreResult(1, f"双条带（下方更亮，ratio={ratio:.2f}）", False)
        return ScoreResult(None, f"亮度需复核：无法稳定判定（ratio={ratio:.2f}）", True)

    return ScoreResult(None, f"异常：检测到{len(ordered)}条条带", True)


def load_image(path: Path) -> tuple[np.ndarray, np.ndarray]:
    img = tifffile.imread(str(path))
    if img.ndim == 2:
        gray = img.astype(np.float64)
        rgb = np.stack([img, img, img], axis=-1)
    elif img.ndim == 3:
        rgb = img[..., :3]
        if rgb.shape[-1] == 1:
            gray = rgb[..., 0].astype(np.float64)
            rgb = np.repeat(rgb, 3, axis=-1)
        else:
            rgb_float = rgb.astype(np.float64)
            gray = (
                0.299 * rgb_float[..., 0]
                + 0.587 * rgb_float[..., 1]
                + 0.114 * rgb_float[..., 2]
            )
    else:
        raise ValueError(f"Unsupported image shape: {img.shape}")

    if rgb.dtype != np.uint8:
        rgb = normalize_to_uint8(rgb)
    elif rgb.shape[-1] != 3:
        rgb = rgb[..., :3]
    return gray, rgb


def normalize_to_uint8(image: np.ndarray) -> np.ndarray:
    arr = image.astype(np.float64)
    lo = float(np.nanmin(arr))
    hi = float(np.nanmax(arr))
    if hi <= lo:
        return np.zeros(arr.shape, dtype=np.uint8)
    return np.clip((arr - lo) / (hi - lo) * 255.0, 0, 255).astype(np.uint8)


def background_correct(gray: np.ndarray) -> np.ndarray:
    """Suppress broad background while keeping bright bands and lanes."""
    h, w = gray.shape
    size_y = max(31, (h // 20) | 1)
    size_x = max(31, (w // 20) | 1)
    background = uniform_filter1d(gray, size=size_y, axis=0, mode="nearest")
    background = uniform_filter1d(background, size=size_x, axis=1, mode="nearest")
    corrected = gray - background
    if abs(float(corrected.min())) > abs(float(corrected.max())):
        corrected = -corrected
    corrected = corrected - np.percentile(corrected, 2)
    return np.maximum(corrected, 0.0)


def compute_grouped_centers(
    first_center: int,
    last_center: int,
    n_lanes: int,
    lanes_per_group: int,
    empty_between: int,
) -> list[int]:
    if n_lanes <= 0:
        raise ValueError("n_lanes must be positive")
    if n_lanes <= lanes_per_group:
        return [int(round(x)) for x in np.linspace(first_center, last_center, n_lanes)]

    n_groups = math.ceil(n_lanes / lanes_per_group)
    total_slots = n_lanes + (n_groups - 1) * empty_between
    pitch = (last_center - first_center) / max(1, total_slots - 1)
    centers: list[int] = []
    slot = 0
    for group in range(n_groups):
        lanes_this_group = min(lanes_per_group, n_lanes - len(centers))
        for _ in range(lanes_this_group):
            centers.append(int(round(first_center + slot * pitch)))
            slot += 1
        if group < n_groups - 1:
            slot += empty_between
    return centers


def centers_from_lane_boundaries(
    left_boundary: int,
    right_boundary: int,
    n_lanes: int,
    lanes_per_group: int,
    empty_between: int,
) -> list[int]:
    """Compute lane centers from manually selected outer lane boundaries."""
    if n_lanes <= 0:
        raise ValueError("n_lanes must be positive")
    left, right = sorted((int(left_boundary), int(right_boundary)))
    if right <= left:
        raise ValueError("right boundary must be greater than left boundary")
    n_groups = math.ceil(n_lanes / lanes_per_group)
    total_slots = n_lanes + (n_groups - 1) * empty_between
    pitch = (right - left) / total_slots
    centers: list[int] = []
    slot = 0
    for group in range(n_groups):
        lanes_this_group = min(lanes_per_group, n_lanes - len(centers))
        for _ in range(lanes_this_group):
            centers.append(int(round(left + (slot + 0.5) * pitch)))
            slot += 1
        if group < n_groups - 1:
            slot += empty_between
    return centers


def choose_lane_centers(
    auto_centers: Sequence[int],
    n_lanes: int,
    config: Config,
    lane_boundaries: tuple[int, int] | None = None,
) -> list[int]:
    """Select lane centers from manual boundaries when provided, otherwise keep automatic centers."""
    if lane_boundaries is None:
        return list(auto_centers)
    return centers_from_lane_boundaries(
        lane_boundaries[0],
        lane_boundaries[1],
        n_lanes,
        config.lanes_per_group,
        config.empty_lanes_between_groups,
    )


def lanes_from_centers(
    centers: Sequence[int],
    image_width: int,
    lanes_per_group: int,
    lane_half_width_ratio: float,
) -> list[Lane]:
    if not centers:
        return []
    if len(centers) == 1:
        pitch = max(10, image_width // 12)
    else:
        diffs = np.diff(sorted(centers))
        pitch = int(np.percentile(diffs, 25))
    half_width = max(4, int(pitch * lane_half_width_ratio))

    lanes = []
    for index, center in enumerate(centers):
        lanes.append(
            Lane(
                lane_num=index + 1,
                center=int(center),
                left=max(0, int(center) - half_width),
                right=min(image_width - 1, int(center) + half_width),
                group_index=index // lanes_per_group,
            )
        )
    return lanes


def detect_lane_centers(
    gray: np.ndarray,
    n_lanes: int,
    config: Config,
) -> list[int]:
    """Detect lanes with the same gap-midpoint strategy used by gel_analyzer.py."""
    return detect_lane_centers_legacy(gray, n_lanes, config)


def detect_lane_centers_legacy(gray: np.ndarray, n_lanes: int, config: Config) -> list[int]:
    """Legacy lane detection: horizontal projection, gap peaks, then gap midpoints."""
    h, w = gray.shape
    h_profile = np.mean(gray, axis=0)
    h_smooth = gaussian_filter1d(h_profile, sigma=config.lane_smooth_sigma)

    gaps, _ = find_peaks(h_smooth, prominence=1.0, distance=30)
    gap_positions = sorted(int(gap) for gap in gaps)

    if len(gap_positions) >= n_lanes - 1:
        diffs = np.diff(gap_positions)
        margin = int(np.median(diffs) * 0.5) if len(diffs) else max(1, w // max(n_lanes, 1) // 2)
        all_gaps = [max(0, gap_positions[0] - margin)] + gap_positions + [min(w - 1, gap_positions[-1] + margin)]
        midpoints = [(all_gaps[i] + all_gaps[i + 1]) / 2 for i in range(len(all_gaps) - 1)]
        if len(midpoints) >= n_lanes:
            start_idx = (len(midpoints) - n_lanes) // 2
            return [int(midpoints[i]) for i in range(start_idx, start_idx + n_lanes)]
        lane_width = (all_gaps[-1] - all_gaps[0]) / n_lanes
        return [int(all_gaps[0] + lane_width * (i + 0.5)) for i in range(n_lanes)]

    col_std = np.std(gray, axis=0)
    gel_cols = np.where(col_std > np.percentile(col_std, 5))[0]
    gel_left, gel_right = (int(gel_cols[0]), int(gel_cols[-1])) if len(gel_cols) > 0 else (0, w - 1)
    lane_width = (gel_right - gel_left) / n_lanes
    return [int(gel_left + lane_width * (i + 0.5)) for i in range(n_lanes)]


def estimate_even_lane_centers(profile: np.ndarray, n_lanes: int, config: Config) -> list[int]:
    """Estimate evenly spaced lane centers from the central active span."""
    if n_lanes <= 0:
        return []
    smooth = gaussian_filter1d(np.maximum(profile, 0.0), sigma=config.lane_smooth_sigma)
    if smooth.max() <= 0:
        return []
    width = len(smooth)
    margin = max(5, int(width * 0.04))
    central = smooth.copy()
    central[:margin] = 0
    central[width - margin :] = 0
    threshold = max(np.percentile(central[central > 0], 55) if np.any(central > 0) else 0, central.max() * 0.12)
    active = np.where(central >= threshold)[0]
    if len(active) < n_lanes:
        return []
    first = int(np.percentile(active, 3))
    last = int(np.percentile(active, 97))
    if last <= first:
        return []
    return compute_grouped_centers(
        first,
        last,
        n_lanes,
        config.lanes_per_group,
        config.empty_lanes_between_groups,
    )


def fallback_lane_centers(profile: np.ndarray, n_lanes: int, config: Config) -> list[int]:
    """Estimate lane centers from the active horizontal signal span."""
    if n_lanes == 1:
        return [int(np.argmax(profile))]

    smooth = gaussian_filter1d(np.maximum(profile, 0.0), sigma=config.lane_smooth_sigma)
    if smooth.max() <= 0:
        margin = int(len(profile) * 0.08)
        return [int(round(x)) for x in np.linspace(margin, len(profile) - margin, n_lanes)]

    threshold = max(np.percentile(smooth, 70), smooth.max() * 0.12)
    active = np.where(smooth >= threshold)[0]
    if len(active) < 2:
        margin = int(len(profile) * 0.08)
        return [int(round(x)) for x in np.linspace(margin, len(profile) - margin, n_lanes)]

    first = int(np.percentile(active, 1))
    last = int(np.percentile(active, 99))
    return compute_grouped_centers(
        first, last, n_lanes, config.lanes_per_group, config.empty_lanes_between_groups
    )


def move_nearest_lane_center(centers: Sequence[int], click_x: float) -> list[int]:
    """Return centers with the lane nearest to click_x moved to click_x."""
    if not centers:
        return []
    moved = list(centers)
    nearest_index = min(range(len(moved)), key=lambda index: abs(moved[index] - click_x))
    moved[nearest_index] = int(round(click_x))
    return moved


def lane_confirmation_decision(event: str) -> str:
    """Small state helper for lane preview confirmation."""
    decisions = {
        "manual_boundaries_selected": "preview_manual",
        "enter_on_manual_preview": "accept_manual",
        "r_on_manual_preview": "restart_manual",
    }
    return decisions.get(event, "continue")


def confirm_or_correct_lane_centers(
    rgb: np.ndarray,
    initial_centers: Sequence[int],
    n_lanes: int,
    config: Config,
) -> list[int]:
    """Preview lanes; manual boundary changes require a second Enter confirmation."""
    current_centers = list(initial_centers)
    mode = "auto"

    while True:
        fig, ax = plt.subplots(figsize=(16, 8))
        ax.imshow(rgb, aspect="auto", cmap="gray")
        if mode == "auto":
            title = "检查自动泳道：Enter=接受；点击最左泳道左边界和最右泳道右边界=重算后预览；关闭窗口=接受自动结果"
            line_color = "yellow"
        else:
            title = "检查重算后的泳道：点击某条泳道的新中心可单独调整；Enter=确认；R=重新点击边界"
            line_color = "lime"
        ax.set_title(title, fontsize=12)
        clicked: list[int] = []
        action = {"value": "closed"}

        def redraw_manual_preview():
            ax.clear()
            ax.imshow(rgb, aspect="auto", cmap="gray")
            ax.set_title(title, fontsize=12)
            for j, center_value in enumerate(current_centers, start=1):
                ax.axvline(center_value, color=line_color, linewidth=0.9, alpha=0.75)
                ax.text(center_value, 20, str(j), color=line_color, ha="center", fontsize=8)
            fig.canvas.draw_idle()

        for i, center in enumerate(current_centers, start=1):
            ax.axvline(center, color=line_color, linewidth=0.9, alpha=0.75)
            ax.text(center, 20, str(i), color=line_color, ha="center", fontsize=8)

        def on_click(event):
            nonlocal current_centers
            if event.inaxes != ax or event.xdata is None:
                return
            x = int(round(event.xdata))
            if mode == "manual":
                current_centers = move_nearest_lane_center(current_centers, x)
                redraw_manual_preview()
                return
            if len(clicked) >= 2:
                return
            clicked.append(x)
            ax.axvline(x, color="cyan" if len(clicked) == 1 else "red", linewidth=2)
            fig.canvas.draw_idle()
            if len(clicked) == 2:
                action["value"] = "manual_boundaries"
                plt.close(fig)

        def on_key(event):
            if event.key == "enter":
                action["value"] = "accept"
                plt.close(fig)
            elif event.key and event.key.lower() == "r" and mode == "manual":
                action["value"] = "restart"
                plt.close(fig)

        fig.canvas.mpl_connect("button_press_event", on_click)
        fig.canvas.mpl_connect("key_press_event", on_key)
        plt.show()

        if action["value"] == "accept":
            return current_centers
        if action["value"] == "manual_boundaries" and len(clicked) == 2:
            left, right = sorted(clicked)
            current_centers = choose_lane_centers(
                current_centers,
                n_lanes,
                config,
                lane_boundaries=(left, right),
            )
            mode = "manual"
            lane_confirmation_decision("manual_boundaries_selected")
            continue
        if action["value"] == "restart":
            mode = "auto"
            lane_confirmation_decision("r_on_manual_preview")
            continue
        if mode == "auto":
            return current_centers
        mode = "manual"


def interactive_lane_centers(
    rgb: np.ndarray,
    initial_centers: Sequence[int],
    n_lanes: int,
    config: Config,
) -> list[int]:
    """Compatibility wrapper for lane confirmation/correction."""
    return confirm_or_correct_lane_centers(rgb, initial_centers, n_lanes, config)


def lane_profile(gray: np.ndarray, lane: Lane, shrink: float = 0.15, row_range: tuple[int, int] | None = None) -> np.ndarray:
    width = max(1, lane.right - lane.left + 1)
    inset = int(width * shrink)
    left = min(lane.right, lane.left + inset)
    right = max(left, lane.right - inset)
    if row_range is None:
        roi = gray[:, left : right + 1]
    else:
        top, bottom = row_range
        roi = gray[top : bottom + 1, left : right + 1]
    return roi.mean(axis=1)


def detect_bands_for_lane(profile: np.ndarray, config: Config) -> list[Band]:
    window = min(config.band_baseline_window, max(5, len(profile) // 3))
    if window % 2 == 0:
        window += 1
    baseline = uniform_filter1d(profile, size=window)
    residual = profile - baseline
    if abs(float(residual.min())) > abs(float(residual.max())):
        residual = -residual
    residual = np.maximum(residual, 0.0)

    noise = np.median(np.abs(residual - np.median(residual))) * 1.4826
    prominence = max(config.band_prominence_min, config.band_prominence_factor * noise)
    peaks, props = find_peaks(
        residual,
        prominence=prominence,
        distance=config.band_min_distance,
        width=config.band_min_width,
    )
    if len(peaks) == 0:
        return []

    widths = peak_widths(residual, peaks, rel_height=0.5)[0]
    bands = [
        Band(
            row=float(peak),
            height=float(residual[peak]),
            prominence=float(props["prominences"][i]),
            width=float(widths[i]),
        )
        for i, peak in enumerate(peaks)
    ]
    return sorted(bands, key=lambda band: band.row)


def estimate_band_row_range(corrected: np.ndarray, padding: int = 90) -> tuple[int, int]:
    """Estimate the vertical gel region containing the main allele bands."""
    y_profile = gaussian_filter1d(corrected.mean(axis=1), sigma=5.0)
    peaks, _ = find_peaks(
        y_profile,
        prominence=max(1.0, float(y_profile.max()) * 0.05),
        distance=25,
    )
    min_row = max(30, int(corrected.shape[0] * 0.10))
    valid = [int(peak) for peak in peaks if int(peak) >= min_row]
    if not valid:
        return 0, corrected.shape[0] - 1

    anchor = max(valid, key=lambda peak: y_profile[peak])
    max_gap = max(80, int(corrected.shape[0] * 0.20))
    nearby = [peak for peak in valid if peak != anchor and abs(peak - anchor) <= max_gap]
    ranked = [anchor]
    if nearby:
        ranked.append(max(nearby, key=lambda peak: y_profile[peak]))
    else:
        ranked.extend(sorted(valid, key=lambda peak: y_profile[peak], reverse=True)[1:2])

    top = max(0, int(min(ranked) - padding))
    bottom = min(corrected.shape[0] - 1, int(max(ranked) + padding))
    if bottom - top < 80:
        center = int(np.median(ranked))
        top = max(0, center - padding)
        bottom = min(corrected.shape[0] - 1, center + padding)
    return top, bottom


def detect_all_bands(gray: np.ndarray, lanes: Sequence[Lane], config: Config) -> dict[int, list[Band]]:
    corrected = background_correct(gray)
    row_range = estimate_band_row_range(corrected)
    top, _ = row_range
    bands_by_lane: dict[int, list[Band]] = {}
    for lane in lanes:
        bands = detect_bands_for_lane(lane_profile(corrected, lane, row_range=row_range), config)
        for band in bands:
            band.row += top
        bands_by_lane[lane.lane_num] = bands
    return bands_by_lane


def refine_group_bands(
    group_bands: dict[int, list[Band]],
    config: Config,
    reference_rows: tuple[float, float] | None = None,
) -> dict[int, list[Band]]:
    """Keep bands that belong to the dominant cross-lane upper/lower regions."""
    if reference_rows is not None:
        centers = sorted(float(row) for row in reference_rows)
    else:
        all_rows = [band.row for bands in group_bands.values() for band in bands]
        if len(all_rows) < 2:
            return group_bands

        centers = cluster_main_band_centers(all_rows, expected=2)
        if not centers:
            return group_bands

    refined: dict[int, list[Band]] = {}
    for lane_num, bands in group_bands.items():
        selected: list[Band] = []
        for center in centers:
            candidates = [band for band in bands if abs(band.row - center) <= config.position_tolerance]
            if candidates:
                selected.append(max(candidates, key=lambda band: band.height))
        deduped: list[Band] = []
        for band in sorted(selected, key=lambda item: item.row):
            if not deduped or abs(deduped[-1].row - band.row) > config.band_min_distance / 2:
                deduped.append(band)
            elif band.height > deduped[-1].height:
                deduped[-1] = band
        refined[lane_num] = deduped[: config.max_bands_per_lane]
    return refined


def cluster_main_band_centers(rows: Sequence[float], expected: int = 2) -> list[float]:
    """Find dominant vertical band rows from all lanes in a group."""
    if not rows:
        return []
    values = np.array(rows, dtype=float)
    if len(values) <= expected:
        return sorted(float(row) for row in values)

    row_min = int(np.floor(values.min()))
    row_max = int(np.ceil(values.max()))
    if row_max <= row_min:
        return [float(np.median(values))]

    bins = max(20, min(160, row_max - row_min + 1))
    hist, edges = np.histogram(values, bins=bins, range=(row_min, row_max))
    smooth = gaussian_filter1d(hist.astype(float), sigma=1.0)
    peaks, _ = find_peaks(smooth, prominence=max(0.2, smooth.max() * 0.08), distance=2)
    if len(peaks) == 0:
        median = float(np.median(values))
        upper = values[values <= median]
        lower = values[values > median]
        centers = []
        if len(upper):
            centers.append(float(np.median(upper)))
        if len(lower):
            centers.append(float(np.median(lower)))
        return sorted(centers)

    ranked = sorted(peaks, key=lambda peak: smooth[peak], reverse=True)[:expected]
    return sorted(float((edges[peak] + edges[peak + 1]) / 2.0) for peak in ranked)

def reference_positions(group_bands: Iterable[Sequence[Band]]) -> tuple[float, float]:
    return choose_reference_positions(group_bands)


def choose_reference_positions(
    group_bands: Iterable[Sequence[Band]],
    manual_refs: tuple[float, float] | None = None,
) -> tuple[float, float]:
    if manual_refs is not None:
        upper, lower = sorted(float(row) for row in manual_refs)
        return upper, lower

    materialized = list(group_bands)
    two_band_lanes = [sorted(bands, key=lambda b: b.row) for bands in materialized if len(bands) == 2]
    if two_band_lanes:
        upper = float(np.median([bands[0].row for bands in two_band_lanes]))
        lower = float(np.median([bands[1].row for bands in two_band_lanes]))
        return upper, lower

    rows = sorted(band.row for bands in materialized for band in bands)
    if len(rows) >= 2:
        median = float(np.median(rows))
        upper_rows = [row for row in rows if row <= median]
        lower_rows = [row for row in rows if row > median]
        upper = float(np.median(upper_rows)) if upper_rows else median
        lower = float(np.median(lower_rows)) if lower_rows else median
        return upper, lower
    if len(rows) == 1:
        return float(rows[0]), float(rows[0])
    return 0.0, 0.0



def interactive_reference_band_rows(rgb: np.ndarray) -> tuple[float, float] | None:
    """Ask the user to click upper and lower reference bands on the raw image."""
    clicks: list[float] = []
    fig, ax = plt.subplots(figsize=(18, 9))
    ax.imshow(rgb, aspect="auto", cmap="gray")
    ax.set_title("点击同一个泳道中的上、下两个条带；点满两个自动继续。未点击两个则关闭后使用自动位置", fontsize=12)
    ax.set_axis_off()

    def on_click(event):
        if event.inaxes != ax or event.ydata is None:
            return
        clicks.append(float(event.ydata))
        if len(clicks) >= 2:
            plt.close(fig)

    fig.canvas.mpl_connect("button_press_event", on_click)
    plt.show()
    if len(clicks) < 2:
        print("[提示] 未点击两个参考条带位置，继续使用自动条带位置。")
        return None
    upper, lower = sorted(clicks[:2])
    print(f"[参考条带] 使用人工点击位置: upper={upper:.1f}, lower={lower:.1f}")
    return upper, lower

def interactive_band_correction(
    rgb: np.ndarray,
    lanes: Sequence[Lane],
    bands_by_lane: dict[int, list[Band]],
) -> dict[int, list[Band]]:
    corrected = {lane_num: list(bands) for lane_num, bands in bands_by_lane.items()}
    fig, ax = plt.subplots(figsize=(18, 9))
    ax.imshow(rgb, aspect="auto", cmap="gray")
    ax.set_title(
        "条带校正：左键添加/替换最近泳道条带，右键删除最近条带；关闭窗口继续",
        fontsize=12,
    )

    lane_by_num = {lane.lane_num: lane for lane in lanes}

    def redraw():
        ax.clear()
        ax.imshow(rgb, aspect="auto", cmap="gray")
        for lane in lanes:
            ax.axvline(lane.center, color="lime", linewidth=0.7, alpha=0.5)
            ax.text(lane.center, 20, str(lane.lane_num), color="yellow", ha="center", fontsize=8)
            for band in corrected.get(lane.lane_num, []):
                ax.plot(lane.center, band.row, marker="o", color="red", markersize=5)
        ax.set_title(
            "条带校正：左键添加/替换最近泳道条带，右键删除最近条带；关闭窗口继续",
            fontsize=12,
        )
        fig.canvas.draw_idle()

    def nearest_lane(x: float) -> Lane:
        return min(lanes, key=lambda lane: abs(lane.center - x))

    def on_click(event):
        if event.inaxes != ax or event.xdata is None or event.ydata is None:
            return
        lane = nearest_lane(float(event.xdata))
        lane_bands = corrected.setdefault(lane.lane_num, [])
        y = float(event.ydata)
        if event.button == 3:
            if lane_bands:
                index = min(range(len(lane_bands)), key=lambda i: abs(lane_bands[i].row - y))
                lane_bands.pop(index)
        else:
            profile = lane_profile(rgb[..., 0].astype(float), lane)
            row = int(np.clip(round(y), 0, len(profile) - 1))
            height = float(profile[row])
            lane_bands.append(Band(row=float(row), height=height, manual=True))
            lane_bands.sort(key=lambda band: band.row)
            if len(lane_bands) > 2:
                nearest = sorted(lane_bands, key=lambda band: abs(band.row - y))[:2]
                lane_bands[:] = sorted(nearest, key=lambda band: band.row)
        redraw()

    redraw()
    fig.canvas.mpl_connect("button_press_event", on_click)
    plt.show()
    return corrected


def analyze_image(
    image_path: Path,
    n_lanes: int,
    config: Config,
    *,
    confirm_lanes: bool = False,
    interactive_bands: bool = False,
    lane_boundaries: tuple[int, int] | None = None,
    manual_band_refs: tuple[float, float] | None = None,
) -> tuple[np.ndarray, list[Lane], dict[int, list[Band]], list[LaneResult], dict[int, dict[str, float]]]:
    gray, rgb = load_image(image_path)
    auto_centers = detect_lane_centers(gray, n_lanes, config)
    centers = choose_lane_centers(auto_centers, n_lanes, config, lane_boundaries)
    if lane_boundaries is None and confirm_lanes:
        centers = confirm_or_correct_lane_centers(rgb, centers, n_lanes, config)
    lanes = lanes_from_centers(centers, gray.shape[1], config.lanes_per_group, config.lane_half_width_ratio)
    bands_by_lane = detect_all_bands(gray, lanes, config)
    if interactive_bands:
        bands_by_lane = interactive_band_correction(rgb, lanes, bands_by_lane)

    group_refs: dict[int, dict[str, float]] = {}
    results: list[LaneResult] = []
    n_groups = math.ceil(n_lanes / config.lanes_per_group)
    for group in range(n_groups):
        group_lanes = [lane for lane in lanes if lane.group_index == group]
        refined_group = refine_group_bands(
            {lane.lane_num: bands_by_lane[lane.lane_num] for lane in group_lanes},
            config,
            reference_rows=manual_band_refs,
        )
        bands_by_lane.update(refined_group)
        upper_ref, lower_ref = choose_reference_positions(
            (bands_by_lane[lane.lane_num] for lane in group_lanes),
            manual_refs=manual_band_refs,
        )
        group_refs[group + 1] = {"upper_ref": upper_ref, "lower_ref": lower_ref}
        for lane in group_lanes:
            bands = sorted(bands_by_lane[lane.lane_num], key=lambda band: band.row)
            score = score_lane(
                bands,
                upper_ref,
                lower_ref,
                tolerance=config.position_tolerance,
                ratio_upper=config.brightness_ratio_upper,
                ratio_lower=config.brightness_ratio_lower,
            )
            results.append(
                LaneResult(
                    lane_num=lane.lane_num,
                    sample_name=sample_name_for_lane(lane.lane_num, config.lanes_per_group),
                    bands=bands,
                    score=score.score,
                    note=score.note,
                    needs_review=score.needs_review,
                    upper_ref=upper_ref,
                    lower_ref=lower_ref,
                )
            )
    return rgb, lanes, bands_by_lane, results, group_refs

def interactive_score_review(
    rgb: np.ndarray,
    lanes: Sequence[Lane],
    results: Sequence[LaneResult],
) -> list[LaneResult]:
    """Review lanes whose brightness score is uncertain and choose final score."""
    lane_by_num = {lane.lane_num: lane for lane in lanes}
    reviewed: list[LaneResult] = []
    for result in results:
        if not result.needs_review:
            reviewed.append(result)
            continue
        if result.lane_num not in lane_by_num:
            reviewed.append(result)
            continue
        choice = {"score": None}
        fig, ax = plt.subplots(figsize=(10, 7))
        ax.imshow(rgb, aspect="auto", cmap="gray")
        ax.set_title(
            f"泳道{result.lane_num} {result.sample_name}: {result.note}\n"
            "原始图亮度复核：按 0/1/2/3/4 选择最终得分",
            fontsize=11,
        )
        ax.set_axis_off()

        def on_key(event):
            if event.key in {"0", "1", "2", "3", "4"}:
                choice["score"] = int(event.key)
                plt.close(fig)

        fig.canvas.mpl_connect("key_press_event", on_key)
        plt.show()
        if choice["score"] is None:
            reviewed.append(result)
            continue
        reviewed.append(
            LaneResult(
                lane_num=result.lane_num,
                sample_name=result.sample_name,
                bands=result.bands,
                score=choice["score"],
                note=f"人工复核得分={choice['score']}；{result.note}",
                needs_review=False,
                upper_ref=result.upper_ref,
                lower_ref=result.lower_ref,
            )
        )
    return reviewed

def apply_manual_scores(results: Sequence[LaneResult], manual_scores: str | None) -> list[LaneResult]:
    """Override final lane scores with a user-provided calibration string."""
    if manual_scores is None:
        return list(results)
    cleaned = manual_scores.strip()
    if len(cleaned) != len(results):
        raise ValueError(f"manual score length {len(cleaned)} does not match lane count {len(results)}")
    allowed = set("01234")
    invalid = sorted(set(cleaned) - allowed)
    if invalid:
        raise ValueError(f"manual scores contain invalid values: {''.join(invalid)}")

    calibrated: list[LaneResult] = []
    for result, score_text in zip(results, cleaned):
        score = int(score_text)
        calibrated.append(
            LaneResult(
                lane_num=result.lane_num,
                sample_name=result.sample_name,
                bands=result.bands,
                score=score,
                note=f"人工校准得分={score}；自动结果={result.score if result.score is not None else '?'}；{result.note}",
                needs_review=False,
                upper_ref=result.upper_ref,
                lower_ref=result.lower_ref,
            )
        )
    return calibrated


def results_to_dataframe(results: Sequence[LaneResult]) -> pd.DataFrame:
    rows = []
    for result in results:
        bands = sorted(result.bands, key=lambda band: band.row)
        upper = bands[0] if len(bands) >= 1 else None
        lower = bands[1] if len(bands) >= 2 else None
        rows.append(
            {
                "泳道编号": result.lane_num,
                "样本名称": result.sample_name,
                "条带数": len(bands),
                "上条带位置": "" if upper is None else round(upper.row, 1),
                "上条带亮度": "" if upper is None else round(upper.height, 1),
                "下条带位置": "" if lower is None else round(lower.row, 1),
                "下条带亮度": "" if lower is None else round(lower.height, 1),
                "得分": "" if result.score is None else result.score,
                "需复核": "是" if result.needs_review else "否",
                "备注": result.note,
            }
        )
    return pd.DataFrame(rows)


def write_outputs(
    image_path: Path,
    output_dir: Path,
    rgb: np.ndarray,
    lanes: Sequence[Lane],
    bands_by_lane: dict[int, list[Band]],
    results: Sequence[LaneResult],
    group_refs: dict[int, dict[str, float]],
    config: Config,
) -> tuple[Path, Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = image_path.stem
    csv_path = output_dir / f"{stem}_results.csv"
    png_path = output_dir / f"{stem}_annotated.png"
    json_path = output_dir / f"{stem}_analysis.json"

    df = results_to_dataframe(results)
    df.to_csv(csv_path, index=False, encoding="utf-8-sig")
    write_analysis_json(json_path, image_path, lanes, bands_by_lane, results, group_refs, config)
    write_annotated_png(png_path, rgb, lanes, results, config)
    return csv_path, png_path, json_path


def write_analysis_json(
    json_path: Path,
    image_path: Path,
    lanes: Sequence[Lane],
    bands_by_lane: dict[int, list[Band]],
    results: Sequence[LaneResult],
    group_refs: dict[int, dict[str, float]],
    config: Config,
) -> None:
    payload = {
        "input": str(image_path),
        "analysis_scope": "per_image",
        "reference_policy": "upper/lower band references are estimated from this image only; previous outputs are never loaded",
        "config": asdict(config),
        "group_references": group_refs,
        "lanes": [asdict(lane) for lane in lanes],
        "bands_by_lane": {
            str(lane_num): [asdict(band) for band in bands]
            for lane_num, bands in sorted(bands_by_lane.items())
        },
        "results": [
            {
                **asdict(result),
                "bands": [asdict(band) for band in result.bands],
            }
            for result in results
        ],
    }
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")



def annotated_label_font_size() -> int:
    return 12

def write_annotated_png(
    png_path: Path,
    rgb: np.ndarray,
    lanes: Sequence[Lane],
    results: Sequence[LaneResult],
    config: Config,
) -> None:
    result_by_lane = {result.lane_num: result for result in results}
    fig, ax = plt.subplots(figsize=(18, 10), dpi=150)
    ax.imshow(rgb, aspect="auto", cmap="gray")
    all_rows = [band.row for result in results for band in result.bands]
    label_y = max(10, int(min(all_rows) - 65)) if all_rows else 25

    for lane in lanes:
        color = "red" if result_by_lane[lane.lane_num].needs_review else "lime"
        ax.axvspan(lane.left, lane.right, color=color, alpha=0.08)
        ax.axvline(lane.center, color=color, linewidth=0.8, alpha=0.7)
        result = result_by_lane[lane.lane_num]
        score = "?" if result.score is None else str(result.score)
        ax.text(
            lane.center,
            label_y,
            f"{lane.lane_num}\n{result.sample_name}\n{score}",
            ha="center",
            va="top",
            fontsize=annotated_label_font_size(),
            color="yellow",
            bbox={"facecolor": "black", "alpha": 0.6, "pad": 2.8},
        )
        for band in result.bands:
            ax.plot(lane.center, band.row, marker="o", color="cyan", markersize=4)
            ax.hlines(band.row, lane.left, lane.right, colors="cyan", linewidth=0.9)

    if len(lanes) > config.lanes_per_group:
        for group_end in range(config.lanes_per_group, len(lanes), config.lanes_per_group):
            prev_lane = lanes[group_end - 1]
            next_lane = lanes[group_end]
            ax.axvspan(prev_lane.right, next_lane.left, color="gold", alpha=0.15)

    ax.set_axis_off()
    fig.tight_layout(pad=0)
    fig.savefig(png_path, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="识别琼脂糖凝胶电泳胶图泳道和条带并评分")
    parser.add_argument("--input", required=True, help="输入 .tif/.tiff 胶图路径")
    parser.add_argument("--output-dir", default="codex_gel_analyzer/output", help="输出目录")
    parser.add_argument("--n-lanes", type=int, default=12, help="泳道总数")
    parser.add_argument("--lanes-per-group", type=int, default=12, help="每组泳道数")
    parser.add_argument("--interactive-lanes", action="store_true", help="显示自动泳道并人工确认；不正确时点击左右边界重算")
    parser.add_argument("--interactive-bands", action="store_true", help="交互式校正条带")
    parser.add_argument("--interactive-band-refs", action="store_true", help="点击一个泳道中的上、下两个条带，作为本图上下条带参考位置")
    parser.add_argument("--lane-boundaries", default=None, help="人工泳道边界，格式为 left,right；表示最左泳道左边界和最右泳道右边界")
    parser.add_argument("--band-refs", default=None, help="手动指定上下条带参考位置，格式为 upper,lower；等价于点击两个条带位置")
    parser.add_argument("--no-interactive", action="store_true", help="禁用所有交互")
    parser.add_argument("--manual-scores", default=None, help="兼容旧流程：人工校准最终得分字符串；建议改用交互式亮度复核")
    parser.add_argument("--position-tolerance", type=float, default=30.0, help="单条带位置容差")
    parser.add_argument("--brightness-ratio-upper", type=float, default=1.2, help="上条带更亮阈值")
    parser.add_argument("--brightness-ratio-lower", type=float, default=0.8, help="下条带更亮阈值")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    configure_stdout()
    args = build_parser().parse_args(argv)
    image_path = Path(args.input)
    if not image_path.exists():
        print(f"[错误] 找不到输入文件: {image_path}", file=sys.stderr)
        return 2
    if image_path.suffix.lower() not in {".tif", ".tiff"}:
        print(f"[错误] 输入文件不是 tif/tiff: {image_path}", file=sys.stderr)
        return 2

    config = Config(
        lanes_per_group=args.lanes_per_group,
        position_tolerance=args.position_tolerance,
        brightness_ratio_upper=args.brightness_ratio_upper,
        brightness_ratio_lower=args.brightness_ratio_lower,
    )
    confirm_lanes = not args.no_interactive
    if args.interactive_lanes:
        confirm_lanes = not args.no_interactive
    interactive_bands = args.interactive_bands and not args.no_interactive
    interactive_band_refs = args.interactive_band_refs and not args.no_interactive
    lane_boundaries = None
    if args.lane_boundaries:
        try:
            left_text, right_text = args.lane_boundaries.split(",", 1)
            lane_boundaries = (int(float(left_text)), int(float(right_text)))
        except ValueError:
            print("[错误] --lane-boundaries 格式应为 left,right，例如 120,1520", file=sys.stderr)
            return 2

    manual_band_refs = None
    if args.band_refs:
        try:
            upper_text, lower_text = args.band_refs.split(",", 1)
            manual_band_refs = tuple(sorted((float(upper_text), float(lower_text))))
        except ValueError:
            print("[错误] --band-refs 格式应为 upper,lower，例如 450,510", file=sys.stderr)
            return 2

    print(f"[输入] {image_path}")
    print(f"[参数] n_lanes={args.n_lanes}, lanes_per_group={config.lanes_per_group}")
    if interactive_band_refs and manual_band_refs is None:
        _, preview_rgb = load_image(image_path)
        manual_band_refs = interactive_reference_band_rows(preview_rgb)
    rgb, lanes, bands_by_lane, results, group_refs = analyze_image(
        image_path,
        args.n_lanes,
        config,
        confirm_lanes=confirm_lanes,
        interactive_bands=interactive_bands,
        lane_boundaries=lane_boundaries,
        manual_band_refs=manual_band_refs,
    )
    if not args.no_interactive:
        results = interactive_score_review(rgb, lanes, results)
    if args.manual_scores:
        try:
            results = apply_manual_scores(results, args.manual_scores)
        except ValueError as exc:
            print(f"[错误] {exc}", file=sys.stderr)
            return 2

    csv_path, png_path, json_path = write_outputs(
        image_path,
        Path(args.output_dir),
        rgb,
        lanes,
        bands_by_lane,
        results,
        group_refs,
        config,
    )
    print(results_to_dataframe(results).to_string(index=False))
    print(f"[输出] CSV: {csv_path}")
    print(f"[输出] 标注图: {png_path}")
    print(f"[输出] JSON: {json_path}")
    review = [result.lane_num for result in results if result.needs_review]
    if review:
        print(f"[复核] 需要人工检查的泳道: {review}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
