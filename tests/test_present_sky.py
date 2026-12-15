"""Unit and offscreen Qt tests for the Zero-AI 24h sky/sun engine and PresentBar/PresentOverlay."""
from __future__ import annotations

from pathlib import Path

import pytest
from PySide6 import QtCore, QtGui, QtWidgets

from postterra_sketchmapper.sky_lighting import (
    TIME_PRESETS,
    SkyState,
    apply_sky_to_renderer,
    sky_and_sun_for_time,
)
from postterra_sketchmapper.ui import theme as th
from postterra_sketchmapper.ui.present import (
    LOOKS,
    MARGIN,
    PresentBar,
    PresentOverlay,
    TitleCard,
    present_subtitle,
    quarter_time,
)

VERIFY_PNG = Path(
    r"C:\Users\User\.gemini\antigravity\brain\66421518-26ff-4acf-a953-1e2243c3da70\scratch\present_sky_bar.png"
)


def _luminance(rgb: tuple[float, float, float]) -> float:
    return 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]


def _warmth(rgb: tuple[float, float, float]) -> float:
    return rgb[0] - rgb[2]


# ------------------------------------------------------------------ sky_lighting.py tests


def test_time_presets_values():
    assert TIME_PRESETS == (
        ("Morning", 32),
        ("Noon", 52),
        ("Sunset", 72),
        ("Night", 86),
    )


def test_sky_all_24_hours_bounds_and_types():
    seen_phases = set()
    for step in range(0, 240):
        hour = step * 0.1
        st = sky_and_sun_for_time(hour)
        assert isinstance(st, SkyState)
        assert 0.0 <= st.hour < 24.0
        seen_phases.add(st.phase)
        assert st.label
        assert isinstance(st.is_night, bool)
        for rgb in (st.sky_top, st.sky_bottom, st.sun_color, st.fill_color):
            assert len(rgb) == 3
            for ch in rgb:
                assert 0.0 <= ch <= 1.0, f"Channel {ch} out of [0, 1] at hour {hour}"
        assert 0.0 <= st.sun_intensity <= 1.0
        assert 0.0 <= st.fill_intensity <= 1.0

    assert seen_phases == {"night", "dawn", "morning", "day", "golden", "dusk"}


def test_sky_wraparound_midnight_continuity():
    before = sky_and_sun_for_time(23.9)
    midnight = sky_and_sun_for_time(0.0)
    midnight_24 = sky_and_sun_for_time(24.0)
    after = sky_and_sun_for_time(0.1)
    neg = sky_and_sun_for_time(-0.1)

    assert before.phase == midnight.phase == after.phase == "night"
    assert midnight.sky_top == pytest.approx(midnight_24.sky_top, abs=1e-9)
    assert before.sky_top == pytest.approx(neg.sky_top, abs=1e-9)
    for a, b in (
        (before.sky_top, after.sky_top),
        (before.sky_bottom, after.sky_bottom),
        (before.sun_color, after.sun_color),
        (before.fill_color, after.fill_color),
    ):
        assert max(abs(x - y) for x, y in zip(a, b)) < 0.02
    assert abs(before.sun_intensity - after.sun_intensity) < 0.02


def test_sky_smooth_transitions_across_24h():
    # Step every 6 minutes (0.1 h) across the full cycle including wraparound:
    # no sudden jump in any RGB channel or intensity.
    samples = [sky_and_sun_for_time(i * 0.1) for i in range(240)]
    for i in range(len(samples)):
        a = samples[i]
        b = samples[(i + 1) % len(samples)]
        for ca, cb in (
            (a.sky_top, b.sky_top),
            (a.sky_bottom, b.sky_bottom),
            (a.sun_color, b.sun_color),
            (a.fill_color, b.fill_color),
        ):
            assert max(abs(x - y) for x, y in zip(ca, cb)) < 0.15
        assert abs(a.sun_intensity - b.sun_intensity) < 0.12
        assert abs(a.fill_intensity - b.fill_intensity) < 0.05


def test_sky_keyframe_phases_and_artistic_contrasts():
    night = sky_and_sun_for_time(2.0)
    dawn = sky_and_sun_for_time(6.0)
    morning = sky_and_sun_for_time(8.0)
    midday = sky_and_sun_for_time(13.0)
    sunset = sky_and_sun_for_time(18.0)
    dusk = sky_and_sun_for_time(19.5)

    assert (night.phase, night.label, night.is_night) == ("night", "Night", True)
    assert (dawn.phase, dawn.label, dawn.is_night) == ("dawn", "Dawn", False)
    assert (morning.phase, morning.label, morning.is_night) == ("morning", "Morning", False)
    assert (midday.phase, midday.label, midday.is_night) == ("day", "Midday", False)
    assert (sunset.phase, sunset.label, sunset.is_night) == ("golden", "Golden Hour", False)
    assert (dusk.phase, dusk.label, dusk.is_night) == ("dusk", "Twilight", True)

    # Sunset warmth clearly exceeds midday warmth for both sun light and horizon.
    assert _warmth(sunset.sun_color) > _warmth(midday.sun_color) + 0.3
    assert _warmth(sunset.sky_bottom) > _warmth(midday.sky_bottom) + 0.5

    # Night is much darker than midday.
    assert _luminance(night.sky_top) < _luminance(midday.sky_top) * 0.25
    assert _luminance(night.sky_bottom) < _luminance(midday.sky_bottom) * 0.25
    assert night.sun_intensity < midday.sun_intensity * 0.35


def test_sky_elevation_modulation():
    base_day = sky_and_sun_for_time(13.0)
    high_sun = sky_and_sun_for_time(13.0, elevation_deg=45.0)
    low_sun = sky_and_sun_for_time(13.0, elevation_deg=6.0)
    horizon = sky_and_sun_for_time(13.0, elevation_deg=0.0)
    below = sky_and_sun_for_time(13.0, elevation_deg=-15.0)

    assert high_sun.sun_intensity == pytest.approx(base_day.sun_intensity)
    assert horizon.sun_intensity == pytest.approx(0.22)
    assert below.sun_intensity == pytest.approx(0.22)
    assert horizon.sun_intensity < low_sun.sun_intensity < high_sun.sun_intensity


def test_apply_sky_to_renderer_mock():
    calls = []

    class MockRenderer:
        def SetGradientBackground(self, flag):
            calls.append(("gradient", flag))

        def SetBackground(self, r, g, b):
            calls.append(("bottom", (r, g, b)))

        def SetBackground2(self, r, g, b):
            calls.append(("top", (r, g, b)))

    st = sky_and_sun_for_time(18.0)
    apply_sky_to_renderer(MockRenderer(), st)
    assert calls == [
        ("gradient", True),
        ("bottom", st.sky_bottom),
        ("top", st.sky_top),
    ]
    # None renderer is a safe no-op.
    apply_sky_to_renderer(None, st)


# ------------------------------------------------------------------ PresentBar & PresentOverlay tests


def test_present_existing_attributes_and_compact_width(qapp):
    host = QtWidgets.QWidget()
    host.resize(960, 640)
    view = QtWidgets.QWidget(host)
    view.setGeometry(0, 0, 960, 640)
    ov = PresentOverlay(host, view, sun_range=(0, 95))
    host.show()
    ov.show()

    # Existing public attributes and module exports intact
    assert LOOKS == ("before", "compare", "after")
    assert quarter_time(60) == "15:00"
    assert isinstance(ov.title_card, TitleCard)
    assert hasattr(ov, "full_btn")
    assert present_subtitle.__name__ == "present_subtitle"

    bar = ov.bar
    for attr in (
        "turn_btn",
        "before_after",
        "sun_icon",
        "sun_slider",
        "sun_label",
        "save_btn",
        "sun_play_btn",
        "sun_phase_label",
        "time_presets",
        "tour_btn",
    ):
        assert hasattr(bar, attr), f"PresentBar missing {attr}"

    assert bar.sun_play_btn.objectName() == "PresentSunPlay"
    assert bar.sun_phase_label.objectName() == "PresentSunPhase"
    assert bar.tour_btn.objectName() == "PresentTour"
    assert set(bar.time_presets.keys()) == {"Morning", "Noon", "Sunset", "Night"}
    assert bar.width() <= 920, f"PresentBar too wide ({bar.width()}px) for a 960px viewport"
    host.close()


def test_present_sun_play_toggle_and_silent_setter(qapp):
    host = QtWidgets.QWidget()
    view = QtWidgets.QWidget(host)
    ov = PresentOverlay(host, view, sun_range=(0, 95))

    events: list[bool] = []
    ov.sunPlayToggled.connect(events.append)

    assert not ov.bar.sun_play_btn.isChecked()
    assert ov.bar.sun_play_btn.text() == "▶"

    ov.bar.sun_play_btn.click()
    assert ov.bar.sun_play_btn.isChecked()
    assert ov.bar.sun_play_btn.text() == "⏸"
    assert events == [True]

    ov.bar.sun_play_btn.click()
    assert not ov.bar.sun_play_btn.isChecked()
    assert ov.bar.sun_play_btn.text() == "▶"
    assert events == [True, False]

    # Programmatic setter updates state & glyph without re-emitting signal
    ov.set_sun_playing(True)
    assert ov.bar.sun_play_btn.isChecked()
    assert ov.bar.sun_play_btn.text() == "⏸"
    assert events == [True, False]

    ov.set_sun_playing(False)
    assert not ov.bar.sun_play_btn.isChecked()
    assert ov.bar.sun_play_btn.text() == "▶"
    assert events == [True, False]
    host.close()


def test_present_time_presets_and_phase_label(qapp):
    host = QtWidgets.QWidget()
    view = QtWidgets.QWidget(host)
    ov = PresentOverlay(host, view, sun_range=(0, 95))
    bar = ov.bar

    sun_events: list[int] = []
    ov.sunChanged.connect(sun_events.append)

    expected = [
        ("Morning", 32, "08:00", "Morning"),
        ("Noon", 52, "13:00", "Midday"),
        ("Sunset", 72, "18:00", "Golden Hour"),
        ("Night", 86, "21:30", "Night"),
    ]
    for name, q, clock, phase_lbl in expected:
        bar.time_presets[name].click()
        assert bar.sun_slider.value() == q
        assert bar.sun_label.text() == clock
        assert bar.sun_phase_label.text() == phase_lbl

    assert sun_events == [32, 52, 72, 86]

    # set_sun updates both clock and phase label silently
    ov.set_sun(24)  # 06:00 -> Dawn
    assert bar.sun_slider.value() == 24
    assert bar.sun_label.text() == "06:00"
    assert bar.sun_phase_label.text() == "Dawn"
    assert sun_events == [32, 52, 72, 86]

    # Clamping works with narrower (16, 80) range too
    ov_narrow = PresentOverlay(host, view, sun_range=(16, 80))
    ov_narrow.bar.time_presets["Night"].click()
    assert ov_narrow.bar.sun_slider.value() == 80
    assert ov_narrow.bar.sun_label.text() == "20:00"
    assert ov_narrow.bar.sun_phase_label.text() == "Twilight"
    host.close()


def test_present_tour_button_emits_signal(qapp):
    host = QtWidgets.QWidget()
    view = QtWidgets.QWidget(host)
    ov = PresentOverlay(host, view, sun_range=(0, 95))
    clicks = []
    ov.tourNextClicked.connect(lambda: clicks.append("tour"))
    ov.bar.tour_btn.click()
    assert clicks == ["tour"]
    host.close()


def test_present_register_floating_widget_layout_and_mask(qapp):
    host = QtWidgets.QWidget()
    host.resize(960, 640)
    view = QtWidgets.QWidget(host)
    view.setGeometry(0, 0, 960, 640)
    ov = PresentOverlay(host, view, sun_range=(0, 95))

    card = QtWidgets.QFrame(ov)
    card_lay = QtWidgets.QVBoxLayout(card)
    card_lay.addWidget(QtWidgets.QLabel("Building Showcase Card"))
    card.setMinimumSize(240, 180)
    card.hide()

    ov.register_floating_widget(card, anchor="top_right")
    host.show()
    ov.show()
    qapp.processEvents()

    # Hidden floating card must NOT be in the overlay mask
    expected_right_point = QtCore.QPoint(960 - MARGIN - 100, ov.full_btn.geometry().bottom() + 60)
    assert not ov.mask().contains(expected_right_point)

    # Showing the card triggers relayout, positions it at top-right, and adds it to mask
    card.show()
    qapp.processEvents()
    cg = card.geometry()
    assert cg.right() == pytest.approx(960 - MARGIN - 1, abs=2)
    assert cg.top() == ov.full_btn.geometry().bottom() + 12
    assert cg.bottom() < ov.bar.geometry().top()
    assert ov.mask().contains(cg.center())

    # Hiding the card removes it from the mask immediately
    center_while_shown = cg.center()
    card.hide()
    qapp.processEvents()
    assert not ov.mask().contains(center_while_shown)

    # Even an oversized card is constrained so it never overlaps PresentBar
    tall_card = QtWidgets.QFrame(ov)
    tall_card.resize(260, 900)
    ov.register_floating_widget(tall_card, anchor="top_right")
    tall_card.show()
    qapp.processEvents()
    assert tall_card.geometry().bottom() < ov.bar.geometry().top()
    assert ov.mask().contains(tall_card.geometry().center())
    host.close()


def test_render_present_sky_bar_verification_png(qapp):
    """Render a composite PNG of the 24-hour sky gradient ramp and PresentBar for visual inspection."""
    # Offscreen Qt on Windows does not auto-index system fonts; load Segoe UI (+ Symbol) for crisp labels.
    font_family = qapp.font().family()
    for fname in ("segoeui.ttf", "seguisym.ttf"):
        fp = Path(r"C:\Windows\Fonts") / fname
        if fp.is_file():
            fid = QtGui.QFontDatabase.addApplicationFont(str(fp))
            if fname == "segoeui.ttf" and fid >= 0:
                fams = QtGui.QFontDatabase.applicationFontFamilies(fid)
                if fams:
                    font_family = fams[0]
                    qapp.setFont(QtGui.QFont(font_family, 9))

    width, height = 1000, 380
    img = QtGui.QImage(width, height, QtGui.QImage.Format_ARGB32)
    img.fill(QtGui.QColor("#141923"))

    painter = QtGui.QPainter(img)
    painter.setRenderHint(QtGui.QPainter.Antialiasing, True)

    # Title caption
    title_font = QtGui.QFont(font_family, 11, QtGui.QFont.DemiBold)
    small_font = QtGui.QFont(font_family, 8)
    painter.setFont(title_font)
    painter.setPen(QtGui.QColor("#e8edf5"))
    painter.drawText(24, 24, "Zero-AI 24-Hour Sky & Sun Timeline (00:00 -> 24:00)")

    # 24-hour vertical gradient sky ramp
    ramp_rect = QtCore.QRect(24, 34, width - 48, 130)
    sun_strip_rect = QtCore.QRect(24, 170, width - 48, 18)

    for dx in range(ramp_rect.width()):
        hour = 24.0 * dx / max(1, ramp_rect.width() - 1)
        st = sky_and_sun_for_time(hour)
        top_c = QtGui.QColor.fromRgbF(*st.sky_top)
        bot_c = QtGui.QColor.fromRgbF(*st.sky_bottom)
        grad = QtGui.QLinearGradient(0, ramp_rect.top(), 0, ramp_rect.bottom())
        grad.setColorAt(0.0, top_c)
        grad.setColorAt(1.0, bot_c)
        x = ramp_rect.left() + dx
        painter.fillRect(x, ramp_rect.top(), 1, ramp_rect.height(), grad)

        sun_c = QtGui.QColor.fromRgbF(
            st.sun_color[0] * st.sun_intensity,
            st.sun_color[1] * st.sun_intensity,
            st.sun_color[2] * st.sun_intensity,
        )
        painter.fillRect(x, sun_strip_rect.top(), 1, sun_strip_rect.height(), sun_c)

    # Border & hour markers
    painter.setPen(QtGui.QPen(QtGui.QColor(255, 255, 255, 70), 1))
    painter.drawRect(ramp_rect)
    painter.drawRect(sun_strip_rect)

    painter.setFont(small_font)
    for hr in (0, 4, 6, 8, 12, 14, 18, 20, 22, 24):
        x = ramp_rect.left() + int((hr / 24.0) * ramp_rect.width())
        painter.setPen(QtGui.QColor(255, 255, 255, 110))
        painter.drawLine(x, ramp_rect.bottom() - 6, x, ramp_rect.bottom())
        painter.setPen(QtGui.QColor("#cbd5e1"))
        tx = max(24, min(width - 54, x - 14))
        painter.drawText(tx, sun_strip_rect.bottom() + 14, f"{hr:02d}:00")

    for name, q in TIME_PRESETS:
        hr = q / 4.0
        x = ramp_rect.left() + int((hr / 24.0) * ramp_rect.width())
        painter.setPen(QtGui.QPen(QtGui.QColor(255, 255, 255, 190), 1, QtCore.Qt.DashLine))
        painter.drawLine(x, ramp_rect.top(), x, ramp_rect.bottom())
        painter.setPen(QtGui.QColor("#ffffff"))
        painter.drawText(x - 20, ramp_rect.top() + 14, name)

    # Render PresentBar inside a crisp frosted-pill backdrop below the ramp
    host = QtWidgets.QWidget()
    host.setStyleSheet(th.stylesheet("light"))
    view = QtWidgets.QWidget(host)
    view.setGeometry(0, 0, 960, 240)
    ov = PresentOverlay(host, view, sun_range=(0, 95))
    ov.set_sun(72)  # 18:00 Golden Hour
    ov.bar.adjustSize()
    bar_size = ov.bar.size()

    pill_rect = QtCore.QRect(
        (width - bar_size.width()) // 2 - 6,
        232,
        bar_size.width() + 12,
        bar_size.height() + 12,
    )
    painter.setPen(QtGui.QPen(QtGui.QColor(255, 255, 255, 220), 1.5))
    painter.setBrush(QtGui.QColor(246, 248, 252, 238))
    painter.drawRoundedRect(pill_rect, 20, 20)

    bar_pix = ov.bar.grab()
    painter.drawPixmap(pill_rect.left() + 6, pill_rect.top() + 6, bar_pix)

    painter.setPen(QtGui.QColor("#94a3b8"))
    painter.drawText(24, height - 14, f"PresentBar rendered size: {bar_size.width()} x {bar_size.height()} px (Sunset 18:00 · Golden Hour)")
    painter.end()
    host.close()

    VERIFY_PNG.parent.mkdir(parents=True, exist_ok=True)
    assert img.save(str(VERIFY_PNG))
    assert VERIFY_PNG.is_file() and VERIFY_PNG.stat().st_size > 2000


def test_present_studio_active_preset_highlighting_and_sun_pill(qapp):
    host = QtWidgets.QWidget()
    view = QtWidgets.QWidget(host)
    ov = PresentOverlay(host, view, sun_range=(0, 95))
    bar = ov.bar

    assert bar.sun_pill.objectName() == "PresentSunPill"
    assert "qlineargradient" in bar.sun_slider.styleSheet()

    bar.time_presets["Sunset"].click()
    assert bar.active_preset() == "Sunset"
    assert bar.time_presets["Sunset"].property("activePreset") is True
    assert "#f59e0b" in bar.time_presets["Sunset"].styleSheet()
    assert bar.time_presets["Noon"].property("activePreset") is False
    assert bar.sun_label.text() == "18:00"
    assert bar.sun_phase_label.text() == "Golden Hour"

    seen: list[int] = []
    ov.sunChanged.connect(seen.append)
    ov.set_sun(50)  # 12:30 -> nearest is Noon (52)
    assert seen == []
    assert bar.active_preset() == "Noon"
    assert bar.time_presets["Noon"].property("activePreset") is True
    assert bar.time_presets["Sunset"].property("activePreset") is False

    ov.set_sun(2)  # 00:30 -> nearest is Night (86)
    assert bar.active_preset() == "Night"
    assert bar.time_presets["Night"].property("activePreset") is True
    host.close()


def test_present_studio_palette_switching_and_turn_amber_state(qapp):
    host = QtWidgets.QWidget()
    view = QtWidgets.QWidget(host)
    ov = PresentOverlay(host, view, sun_range=(0, 95))
    bar = ov.bar

    ov.retint("dark")
    assert "rgba(16, 22, 34" in bar.styleSheet()
    assert "rgba(18, 24, 38" in ov.title_card.styleSheet()
    assert "rgba(18, 24, 38" in ov.full_btn.styleSheet()
    assert "#2563eb" in bar.styleSheet()
    assert "#f59e0b" in bar.styleSheet()

    ov.retint("light")
    assert "rgba(255, 255, 255" in bar.styleSheet()
    assert "rgba(255, 255, 255" in ov.title_card.styleSheet()
    assert "rgba(255, 255, 255" in ov.full_btn.styleSheet()

    # Silent set_turning keeps checked state synced without emitting turnToggled
    toggled: list[bool] = []
    ov.turnToggled.connect(toggled.append)
    ov.set_turning(True)
    assert bar.turn_btn.isChecked()
    assert toggled == []
    ov.set_turning(False)
    assert not bar.turn_btn.isChecked()
    assert toggled == []
    host.close()


def test_present_studio_entrance_respects_motion_setting_and_mask(qapp):
    from postterra_sketchmapper.ui import motion

    was_on = motion.enabled()
    try:
        motion.set_enabled(False)
        host = QtWidgets.QWidget()
        host.resize(960, 640)
        view = QtWidgets.QWidget(host)
        view.setGeometry(0, 0, 960, 640)
        ov = PresentOverlay(host, view, sun_range=(0, 95))
        host.show()
        ov.show()
        qapp.processEvents()

        # Motion off leaves no opacity effect behind and keeps center click-through
        for w in (ov.title_card, ov.bar, ov.full_btn):
            assert w.graphicsEffect() is None
            assert ov.mask().contains(w.geometry().center())
        assert not ov.mask().contains(QtCore.QPoint(480, 320))
        host.close()
    finally:
        motion.set_enabled(was_on)

