import numpy as np
import pytest

import codex_gel_analyzer.gel_band_analyzer as gba
from codex_gel_analyzer.gel_band_analyzer import (
    Band,
    Config,
    Lane,
    LaneResult,
    apply_manual_scores,
    centers_from_lane_boundaries,
    choose_lane_centers,
    choose_reference_positions,
    detect_lane_centers_legacy,
    interactive_score_review,
    annotated_label_font_size,
    lane_confirmation_decision,
    move_nearest_lane_center,
    refine_group_bands,
    sample_name_for_lane,
    score_lane,
)

def test_sample_name_uses_fixed_interleaved_order_for_first_group():
    names = [sample_name_for_lane(i, lanes_per_group=12) for i in range(1, 13)]

    assert names == [
        "样本1",
        "样本7",
        "样本2",
        "样本8",
        "样本3",
        "样本9",
        "样本4",
        "样本10",
        "样本5",
        "样本11",
        "样本6",
        "样本12",
    ]


def test_sample_name_uses_fixed_interleaved_order_for_second_group():
    names = [sample_name_for_lane(i, lanes_per_group=12) for i in range(13, 25)]

    assert names == [
        "样本13",
        "样本19",
        "样本14",
        "样本20",
        "样本15",
        "样本21",
        "样本16",
        "样本22",
        "样本17",
        "样本23",
        "样本18",
        "样本24",
    ]


@pytest.mark.parametrize(
    ("upper_height", "lower_height", "expected_score"),
    [
        (130.0, 70.0, 3),
        (60.0, 120.0, 1),
        (100.0, 99.0, 2),
    ],
)
def test_two_band_scoring_compares_upper_and_lower_brightness(
    upper_height, lower_height, expected_score
):
    result = score_lane(
        [Band(row=100.0, height=upper_height), Band(row=160.0, height=lower_height)],
        upper_ref=100.0,
        lower_ref=160.0,
    )

    assert result.score == expected_score
    assert result.needs_review is False


def test_single_band_at_upper_reference_scores_four():
    result = score_lane([Band(row=104.0, height=80.0)], upper_ref=100.0, lower_ref=160.0)

    assert result.score == 4
    assert result.needs_review is False


def test_single_band_at_lower_reference_scores_zero():
    result = score_lane([Band(row=154.0, height=80.0)], upper_ref=100.0, lower_ref=160.0)

    assert result.score == 0
    assert result.needs_review is False


@pytest.mark.parametrize("bands", [[], [Band(row=80.0, height=1.0), Band(row=120.0, height=1.0), Band(row=160.0, height=1.0)]])
def test_abnormal_band_count_needs_review_without_score(bands):
    result = score_lane(bands, upper_ref=100.0, lower_ref=160.0)

    assert result.score is None
    assert result.needs_review is True


def test_refine_group_bands_keeps_main_cross_lane_regions():
    config = Config(position_tolerance=12, max_bands_per_lane=2)
    group_bands = {
        1: [Band(row=95, height=30), Band(row=150, height=80), Band(row=40, height=120)],
        2: [Band(row=96, height=35), Band(row=151, height=75), Band(row=190, height=100)],
        3: [Band(row=94, height=32), Band(row=149, height=78)],
        4: [Band(row=97, height=31), Band(row=152, height=74)],
    }

    refined = refine_group_bands(group_bands, config)

    assert [round(b.row) for b in refined[1]] == [95, 150]
    assert [round(b.row) for b in refined[2]] == [96, 151]

def test_centers_from_manual_lane_boundaries_for_one_group():
    centers = centers_from_lane_boundaries(100, 1300, n_lanes=12, lanes_per_group=12, empty_between=1)

    assert len(centers) == 12
    assert centers[0] == 150
    assert centers[-1] == 1250


def test_centers_from_manual_lane_boundaries_preserves_empty_slot_between_groups():
    centers = centers_from_lane_boundaries(100, 2700, n_lanes=24, lanes_per_group=12, empty_between=1)

    within_group_pitch = centers[1] - centers[0]
    assert len(centers) == 24
    assert centers[11] < centers[12]
    assert centers[12] - centers[11] == within_group_pitch * 2


def test_choose_lane_centers_prefers_manual_boundaries_over_auto_centers():
    config = Config(lanes_per_group=12)
    auto_centers = [10, 20, 30]

    centers = choose_lane_centers(auto_centers, 12, config, lane_boundaries=(100, 1300))

    assert centers[0] == 150
    assert centers[-1] == 1250


def test_choose_lane_centers_uses_auto_centers_without_manual_boundaries():
    config = Config(lanes_per_group=12)
    auto_centers = [10, 20, 30]

    centers = choose_lane_centers(auto_centers, 3, config, lane_boundaries=None)

    assert centers == auto_centers

def test_detect_lane_centers_legacy_uses_gap_midpoints():
    gray = np.zeros((20, 120), dtype=float)
    gray[:, [20, 60, 100]] = 100.0
    centers = detect_lane_centers_legacy(gray, n_lanes=2, config=Config(lane_smooth_sigma=0.5))

    assert centers == [40, 80]


def test_lane_confirmation_requires_second_enter_after_manual_recompute():
    assert lane_confirmation_decision("manual_boundaries_selected") == "preview_manual"
    assert lane_confirmation_decision("enter_on_manual_preview") == "accept_manual"
    assert lane_confirmation_decision("r_on_manual_preview") == "restart_manual"

def test_move_nearest_lane_center_moves_only_nearest_lane():
    centers = [100, 200, 300]

    moved = move_nearest_lane_center(centers, click_x=215)

    assert moved == [100, 215, 300]
    assert centers == [100, 200, 300]

def test_apply_manual_scores_validates_length_and_values():
    results = [
        LaneResult(1, "样本1", [], 1, "auto", False, 100.0, 160.0),
        LaneResult(2, "样本2", [], 3, "auto", False, 100.0, 160.0),
    ]

    with pytest.raises(ValueError):
        apply_manual_scores(results, "1")
    with pytest.raises(ValueError):
        apply_manual_scores(results, "1x")

def test_uncertain_two_band_brightness_needs_review_without_forced_score():
    result = score_lane(
        [Band(row=100.0, height=73.5), Band(row=160.0, height=100.0)],
        upper_ref=100.0,
        lower_ref=160.0,
    )

    assert result.score is None
    assert result.needs_review is True
    assert "亮度需复核" in result.note


def test_very_weak_secondary_band_needs_review_without_forced_score():
    result = score_lane(
        [Band(row=100.0, height=10.0), Band(row=160.0, height=100.0)],
        upper_ref=100.0,
        lower_ref=160.0,
    )

    assert result.score is None
    assert result.needs_review is True
    assert "弱带" in result.note


def test_confident_lower_band_still_scores_one():
    result = score_lane(
        [Band(row=100.0, height=50.0), Band(row=160.0, height=100.0)],
        upper_ref=100.0,
        lower_ref=160.0,
    )

    assert result.score == 1
    assert result.needs_review is False

def test_choose_reference_positions_prefers_manual_band_refs():
    group_bands = {
        1: [Band(row=92.0, height=50.0), Band(row=148.0, height=80.0)],
        2: [Band(row=100.0, height=40.0)],
    }

    upper, lower = choose_reference_positions(group_bands.values(), manual_refs=(110.0, 170.0))

    assert upper == 110.0
    assert lower == 170.0


def test_choose_reference_positions_sorts_manual_click_order():
    upper, lower = choose_reference_positions([], manual_refs=(180.0, 120.0))

    assert upper == 120.0
    assert lower == 180.0



def test_refine_group_bands_uses_manual_reference_rows_when_provided():
    config = Config(position_tolerance=8, max_bands_per_lane=2)
    group_bands = {
        1: [Band(row=80, height=120), Band(row=100, height=50), Band(row=160, height=60)],
        2: [Band(row=82, height=110), Band(row=159, height=70)],
    }

    refined = refine_group_bands(group_bands, config, reference_rows=(100.0, 160.0))

    assert [round(b.row) for b in refined[1]] == [100, 160]
    assert [round(b.row) for b in refined[2]] == [159]


def test_interactive_score_review_shows_raw_image_without_detection_overlays(monkeypatch):
    calls = []

    class FakeCanvas:
        def mpl_connect(self, *_args, **_kwargs):
            return 1

    class FakeFig:
        canvas = FakeCanvas()

    class FakeAx:
        def imshow(self, *_args, **_kwargs):
            calls.append("imshow")

        def axvspan(self, *_args, **_kwargs):
            calls.append("axvspan")

        def axvline(self, *_args, **_kwargs):
            calls.append("axvline")

        def hlines(self, *_args, **_kwargs):
            calls.append("hlines")

        def plot(self, *_args, **_kwargs):
            calls.append("plot")

        def set_xlim(self, *_args, **_kwargs):
            calls.append("set_xlim")

        def set_ylim(self, *_args, **_kwargs):
            calls.append("set_ylim")

        def set_title(self, *_args, **_kwargs):
            calls.append("set_title")

        def set_axis_off(self):
            calls.append("set_axis_off")

    fake_ax = FakeAx()
    monkeypatch.setattr(gba.plt, "subplots", lambda *_args, **_kwargs: (FakeFig(), fake_ax))
    monkeypatch.setattr(gba.plt, "show", lambda: None)

    result = LaneResult(
        lane_num=1,
        sample_name="样本1",
        bands=[Band(row=100.0, height=50.0), Band(row=160.0, height=55.0)],
        score=None,
        note="亮度需复核",
        needs_review=True,
        upper_ref=100.0,
        lower_ref=160.0,
    )

    reviewed = interactive_score_review(
        np.zeros((30, 40, 3), dtype=np.uint8),
        [Lane(lane_num=1, center=20, left=15, right=25, group_index=0)],
        [result],
    )

    assert reviewed == [result]
    assert "imshow" in calls
    assert "set_axis_off" in calls
    assert not {"axvspan", "axvline", "hlines", "plot", "set_xlim", "set_ylim"}.intersection(calls)



def test_annotated_label_font_size_is_large_enough_to_read():
    assert annotated_label_font_size() >= 12
