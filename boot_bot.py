"""External visual controller for Dota 2's Boot Breaker minigame.

The bot uses screen capture, computer vision and keyboard input only. It does
not read game memory, inject code or modify the game process.

The default runtime is calibrated for ``fps_max_ui 30`` and a 60 FPS capture.
Use at your own risk: game automation can violate platform or event rules.
"""

from __future__ import annotations

__version__ = "1.0.0"

import argparse
import csv
import sys
import threading
from concurrent.futures import Future, ThreadPoolExecutor
from datetime import datetime
from math import hypot
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Deque, Optional, Tuple

from board_geometry import BoardRaycaster
from control import PredictiveCartController
from tracking import Candidate as TrackCandidate, MultiHypothesisTracker, TrackerResult

import cv2
import mss
import numpy as np

if sys.platform == "win32":
    try:
        import dxcam  # Desktop Duplication capture; optional mss fallback remains.
    except ImportError:
        dxcam = None
else:
    dxcam = None

if sys.platform == "win32":
    try:
        import keyboard  # Global F6/F7/F8 hotkeys on Windows.
    except ImportError as exc:  # pragma: no cover - setup error
        raise SystemExit("Missing dependency 'keyboard'. Run: pip install -r requirements.txt") from exc
else:
    class _OfflineHotkeys:
        """No-op hotkey adapter used by tests and offline tools."""

        @staticmethod
        def add_hotkey(*_args, **_kwargs) -> None:
            return

        @staticmethod
        def unhook_all_hotkeys() -> None:
            return

    keyboard = _OfflineHotkeys()

class _OfflineInput:
    """Import-safe no-op backend used by replay/regression tools off Windows."""

    PAUSE = 0

    @staticmethod
    def keyDown(_key: str) -> None:
        return

    @staticmethod
    def keyUp(_key: str) -> None:
        return


if sys.platform == "win32":
    try:
        import pydirectinput as game_input
        game_input.PAUSE = 0
    except (ImportError, AttributeError):  # Fallback works in many cases, but DirectInput is usually better for games.
        try:
            import pyautogui as game_input
            game_input.PAUSE = 0
        except ImportError as exc:  # pragma: no cover - setup error
            raise SystemExit(
                "Install pydirectinput (recommended) or pyautogui. Run: pip install -r requirements.txt"
            ) from exc
else:  # CI/replay never send input; avoid Windows-only pydirectinput import failures.
    game_input = _OfflineInput()


# Calibration is measured from a 1920×1080 fullscreen screenshot. Coordinates
# are normalised, so the same UI geometry also works at 2560×1440 / 2K.
REFERENCE_W = 1920
REFERENCE_H = 1080

FIELD_LEFT = 680 / REFERENCE_W
FIELD_RIGHT = 1240 / REFERENCE_W
# Search the full board rather than only the last strip above the cart. v0.3
# began at y=625, which was exactly where the boot first appeared in the user's
# screenshot, so the cart received no time to travel. Static bricks are filtered
# by temporal motion below, not by cutting away the upper board.
#
# v0.5 still ended the boot crop at y=840 while the red roof begins around
# y=878 on the 1920×1080 reference. That deleted the last visible part of every
# descent and made the controller release near the catch. Keep the crop down to
# the roof, but not through the cart's moving gold decorations.
BOOT_TOP = 150 / REFERENCE_H
BOOT_BOTTOM = 878 / REFERENCE_H
CART_TOP = 855 / REFERENCE_H
CART_BOTTOM = 925 / REFERENCE_H
CATCH_Y = 880 / REFERENCE_H
# Centre coordinate limits for the cart. These are measured from the v0.40
# full-session telemetry on the user's 2560×1440 setup and stored in reference
# coordinates. The old left bound was 27 px too far right in the live space.
# v0.41 applies the measured values only after adding regression coverage.
CART_MIN_X = 734.5 / REFERENCE_W
CART_MAX_X = 1183.0 / REFERENCE_W
# The boot does not need to land on the exact cart centre. The visible red roof
# spans roughly 120–130 px on the 1920 reference, so these values leave a
# conservative usable half-width after allowing for sprite/vision error.
CART_CONTACT_HALF_WIDTH_PX = 48
CART_CONTACT_SAFETY_MARGIN_PX = 8

# When a descending boot is already beyond the normal roof reach, the only
# viable action is to pin the cart to the physical end-stop. The old
# point/window controller tried to brake back toward x=1180 and moved away from
# an edge catch. Keep the matching arrow held until this descent ends.
EDGE_HOLD_EXTRA_REACH_PX = 8
# v0.19: enter the wall-pin slightly before a projected boot has passed the
# nominal roof reach; the physical cart cannot travel beyond its end-stop.
# Once pinned, only a clearly inward trajectory may release the pin.
EDGE_HOLD_ENTER_FRACTION = 0.25
EDGE_HOLD_RELEASE_MARGIN_REF_PX = 30

# v0.22: the old wall pin was based on a *raw* ballistic prediction. On level 4
# that prediction can change sharply after a block collision, while the pin
# keeps holding the old direction. Normal catch control already clamps targets
# to the real cart reach, so leave the pin off unless it is explicitly enabled
# for a future, separately-tested edge-only mode.
ENABLE_EDGE_PIN = False

# v0.73: direction changes are no longer suppressed by a fixed 150 ms
# hysteresis.  That timer could keep a key driving the cart away from a freshly
# observed landing corridor even after the real minimum input hold had elapsed.
# The only neutral time is the physical A->D / D->A gap emitted by ``set_move``;
# command commitments are modelled by the predictive controller itself.

# Automatic next-level launch.  The transition detector runs only after this
# bot has seen a real boot in the current level; a dark idle board cannot start
# a game by itself. The user requested a 5.5-second delay after the dark fade.
AUTO_LEVEL_START = True
AUTO_LEVEL_DELAY_SECONDS = 5.50
TRANSITION_DARK_MIN_SECONDS = 0.25
TRANSITION_DARK_MEAN_MAX = 8.0
TRANSITION_DARK_BRIGHT_FRACTION_MAX = 0.035

# The orange stage rope lives on the very left edge of the old search area and
# was being mistaken for a boot. It is deliberately excluded while acquiring
# the first boot. Once a real boot is locked, the sprite can travel a little
# beyond the inner board (notably behind the right curtain/skeleton), so the
# *tracking* crop is widened. Positional association keeps the decoration out.
# The boot itself remains inside the playable board. v0.9 extended the crop into
# the curtains, where it could lock on skeleton/stage details after a right-wall
# bounce. Keep every live candidate inside the board; wall catches are handled
# by the cart controller, not by scanning the scenery.
BOOT_SIDE_MARGIN_PX = 0
TRACK_EXTRA_LEFT_PX = 0
TRACK_EXTRA_RIGHT_PX = 0
# v0.21: keep the normal board for first acquisition, but after a real boot has
# been locked, inspect a small extra strip behind the right curtain.  Candidates
# there are still required to pass the normal trajectory association gate.
TRACK_EXTRA_RIGHT_REF_PX = 140

# v0.40: tracker-aware local vision search.  This is only an optimisation in
# clean, already-confirmed flight; any uncertainty immediately returns to the
# full board.  The local box is expanded by the predicted speed and every
# TRACK_LOCAL_FULL_RESCAN_SECONDS a full scan is forced, so this cannot create
# an unbounded blind spot after an unexpected bounce.
TRACK_LOCAL_SEARCH_ENABLED = True
TRACK_LOCAL_FULL_RESCAN_SECONDS = 0.140
TRACK_LOCAL_MIN_CONFIDENCE = 0.90
TRACK_LOCAL_MIN_SEGMENT_SAMPLES = 3
TRACK_LOCAL_BASE_RADIUS_REF_PX = 128
TRACK_LOCAL_MAX_RADIUS_REF_PX = 292
TRACK_LOCAL_PREDICTION_SECONDS = 0.078
TRACK_LOCAL_EDGE_PAD_REF_PX = 12

# v0.12 uses A/D deliberately: the calibration utility verified this exact
# input path in the live minigame. Arrow keys remain valid in Dota, but are no
# longer used by the bot.
LEFT_KEY = "a"
RIGHT_KEY = "d"
THROW_KEY = "space"

# v0.41: calibrated from 8,204 live cart observations collected by v0.40 on
# this PC. Values remain in 1920px reference coordinates and are scaled at
# runtime. The old model overestimated drive acceleration by roughly 66% and
# assumed 12 ms end-to-end input latency; both made it commit too late.
CART_DRIVE_ACCEL_REF_PX_S2 = 3098.0
CART_COAST_DECEL_REF_PX_S2 = 4858.0
CART_MAX_SPEED_REF_PX_S = 889.0
CART_MODEL_POSITION_BLEND = 0.58
CART_MODEL_VELOCITY_BLEND = 0.45
CART_MODEL_MAX_OBS_VELOCITY_REF_PX_S = 1800.0
CART_SAMPLE_INTERVAL_SECONDS = 0.010
CART_VELOCITY_WINDOW_SECONDS = 0.120
CART_TRACK_LOST_RESET_SECONDS = 0.20
CART_MAX_FRAME_JUMP_PX = 95
CART_MIN_MEASURABLE_SPEED_PX_S = 18
CART_SETTLED_SPEED_PX_S = 24
CART_CONTROL_INTERVAL_SECONDS = 0.050
CART_MIN_DIRECTION_HOLD_SECONDS = 0.024
CART_WINDOW_EDGE_GRACE_PX = 4
CART_TARGET_EXIT_MARGIN_PX = 5
CART_INPUT_LATENCY_SECONDS = 0.078
INPUT_REASSERT_SECONDS = 0.060
REVERSE_NEUTRAL_SECONDS = 0.012

# v0.72/v0.73: retain a fresh direction long enough to be a meaningful input
# event. The empirical 78 ms value is the time until a *velocity fit* becomes
# confident in recorded 30 Hz traces; it is a minimum command commitment, not a
# fixed delay before the cart begins reacting. The actuator-aware MPC models
# this as a lock on changing the command, never as dead time in the cart plant.
# A key-down needs only the measured acceptance horizon before a safe release.
# Switching to another direction remains deliberately stricter: the extra 22ms
# avoids turning two adjacent capture ticks into an A/D reversal pulse.
CART_MIN_RELEASE_HOLD_SECONDS = CART_INPUT_LATENCY_SECONDS
CART_EFFECTIVE_COMMAND_HOLD_SECONDS = CART_INPUT_LATENCY_SECONDS + 0.022

# Active runtime profile.  The legacy constants above remain the import-time
# defaults so historical regression scripts continue to reproduce their
# original calibration.  ``configure_runtime_profile`` is called by the live
# CLI before BootBot is constructed.
ACTIVE_RUNTIME_PROFILE = "legacy180"
ACTIVE_UI_FPS = 180


def configure_runtime_profile(ui_fps: int) -> str:
    """Select one internally consistent game-physics/control calibration.

    ``fps_max_ui 30`` does not simply divide every physical parameter by six.
    The supplied run showed a much lower cart speed cap, a moderately lower
    coast deceleration, one rendered state every ~33 ms, and a key acceptance
    horizon close to one UI tick.  Mixing those values with the old 180-FPS
    profile is exactly what made v0.86 believe an unreachable catch was safe.

    The function mutates module-level policy constants intentionally: all live
    Bot/Controller instances are created only after this call, while each
    regression script runs in its own Python process.
    """
    global ACTIVE_RUNTIME_PROFILE, ACTIVE_UI_FPS
    global CART_DRIVE_ACCEL_REF_PX_S2, CART_COAST_DECEL_REF_PX_S2, CART_MAX_SPEED_REF_PX_S
    global CART_SAMPLE_INTERVAL_SECONDS, CART_VELOCITY_WINDOW_SECONDS, CART_TRACK_LOST_RESET_SECONDS
    global CART_CONTROL_INTERVAL_SECONDS, CART_INPUT_LATENCY_SECONDS
    global CART_MIN_RELEASE_HOLD_SECONDS, CART_EFFECTIVE_COMMAND_HOLD_SECONDS
    global CONTROL_TRACK_MAX_CONTINUITY_GAP_SECONDS, CONTROL_TRACK_MIN_SPAN_SECONDS
    global CONTROL_REACQUIRE_HOLD_SECONDS, TARGET_REPLAN_INTERVAL_SECONDS
    global PREDICTION_MAX_SECONDS, BOARD_RAYCAST_MAX_SECONDS
    global LAUNCH_GEOMETRY_MAX_CATCH_SECONDS, LAUNCH_GEOMETRY_MAX_AUTHORITY_SECONDS
    global POST_BOUNCE_RAW_VX_MAX_DT_SECONDS, POST_BOUNCE_PURSUIT_STALE_SECONDS
    global PREVIEW_MAX_CRUISE_SPEED_REF_PX_S
    global POST_BOUNCE_PURSUIT_MIN_VX_REF_PX_S
    global POST_BOUNCE_PURSUIT_IMMEDIATE_RAW_VX_REF_PX_S, POST_BOUNCE_PURSUIT_RELEASE_VX_REF_PX_S
    global LAUNCH_GEOMETRY_MIN_SPEED_REF_PX_S, BOARD_RAYCAST_REBOUND_RESET_SPEED_REF_PX_S
    global TERMINAL_WALL_PIN_MIN_SPEED_REF_PX_S, COLLISION_SUSPECT_ASCENT_REF_PX_S
    global TRACK_LOST_RESET_SECONDS, MOTION_MISS_GRACE_SECONDS, SHORT_OCCLUSION_CONTROL_SECONDS
    global MOTION_REFERENCE_INTERVAL_SECONDS, COLLISION_HYPOTHESIS_MAX_GAP_SECONDS

    if int(ui_fps) == 30:
        ACTIVE_RUNTIME_PROFILE = "slow30"
        ACTIVE_UI_FPS = 30
        # 1920-reference values.  At 2560 these become approximately
        # 3733 px/s² acceleration, 4000 px/s² coast deceleration and a
        # conservative 507 px/s speed cap.  The recorded terminal D run moved
        # 205 px in 469 ms; this profile predicts ~203 px instead of the old
        # model's impossible ~380 px.
        CART_DRIVE_ACCEL_REF_PX_S2 = 2800.0
        CART_COAST_DECEL_REF_PX_S2 = 3000.0
        CART_MAX_SPEED_REF_PX_S = 380.0
        CART_SAMPLE_INTERVAL_SECONDS = 0.025
        CART_VELOCITY_WINDOW_SECONDS = 0.190
        CART_TRACK_LOST_RESET_SECONDS = 0.32
        CART_CONTROL_INTERVAL_SECONDS = 0.030
        CART_INPUT_LATENCY_SECONDS = 0.034
        CART_MIN_RELEASE_HOLD_SECONDS = 0.040
        # Two UI ticks before a direct A<->D reversal prevents a one-frame
        # counter-flick while still reacting much sooner than the old 100 ms.
        CART_EFFECTIVE_COMMAND_HOLD_SECONDS = 0.067
        CONTROL_TRACK_MAX_CONTINUITY_GAP_SECONDS = 0.090
        CONTROL_TRACK_MIN_SPAN_SECONDS = 0.075
        CONTROL_REACQUIRE_HOLD_SECONDS = 0.067
        TARGET_REPLAN_INTERVAL_SECONDS = 0.030
        # Time is wall-clock time.  Slow UI trajectories may legitimately take
        # longer even though their geometry is unchanged.
        PREDICTION_MAX_SECONDS = 3.40
        BOARD_RAYCAST_MAX_SECONDS = 4.20
        LAUNCH_GEOMETRY_MAX_CATCH_SECONDS = 1.80
        LAUNCH_GEOMETRY_MAX_AUTHORITY_SECONDS = 0.42
        POST_BOUNCE_RAW_VX_MAX_DT_SECONDS = 0.075
        POST_BOUNCE_PURSUIT_STALE_SECONDS = 0.145
        # Velocity-based policies are also profile-specific.  Keeping the old
        # 180-FPS thresholds would make the slow cart drive at its physical cap
        # forever in preview and would ignore valid measured roof rebounds.
        PREVIEW_MAX_CRUISE_SPEED_REF_PX_S = 300.0
        POST_BOUNCE_PURSUIT_MIN_VX_REF_PX_S = 100.0
        POST_BOUNCE_PURSUIT_IMMEDIATE_RAW_VX_REF_PX_S = 220.0
        POST_BOUNCE_PURSUIT_RELEASE_VX_REF_PX_S = 55.0
        LAUNCH_GEOMETRY_MIN_SPEED_REF_PX_S = 130.0
        BOARD_RAYCAST_REBOUND_RESET_SPEED_REF_PX_S = 110.0
        TERMINAL_WALL_PIN_MIN_SPEED_REF_PX_S = 75.0
        COLLISION_SUSPECT_ASCENT_REF_PX_S = 140.0
        TRACK_LOST_RESET_SECONDS = 0.60
        MOTION_MISS_GRACE_SECONDS = 0.13
        SHORT_OCCLUSION_CONTROL_SECONDS = 0.13
        MOTION_REFERENCE_INTERVAL_SECONDS = 0.026
        COLLISION_HYPOTHESIS_MAX_GAP_SECONDS = 0.19
        return ACTIVE_RUNTIME_PROFILE

    if int(ui_fps) == 180:
        ACTIVE_RUNTIME_PROFILE = "legacy180"
        ACTIVE_UI_FPS = 180
        CART_DRIVE_ACCEL_REF_PX_S2 = 3098.0
        CART_COAST_DECEL_REF_PX_S2 = 4858.0
        CART_MAX_SPEED_REF_PX_S = 889.0
        CART_SAMPLE_INTERVAL_SECONDS = 0.010
        CART_VELOCITY_WINDOW_SECONDS = 0.120
        CART_TRACK_LOST_RESET_SECONDS = 0.20
        CART_CONTROL_INTERVAL_SECONDS = 0.050
        CART_INPUT_LATENCY_SECONDS = 0.078
        CART_MIN_RELEASE_HOLD_SECONDS = 0.078
        CART_EFFECTIVE_COMMAND_HOLD_SECONDS = 0.100
        CONTROL_TRACK_MAX_CONTINUITY_GAP_SECONDS = 0.055
        CONTROL_TRACK_MIN_SPAN_SECONDS = 0.050
        CONTROL_REACQUIRE_HOLD_SECONDS = 0.100
        TARGET_REPLAN_INTERVAL_SECONDS = 0.033
        PREDICTION_MAX_SECONDS = 2.00
        BOARD_RAYCAST_MAX_SECONDS = 2.50
        LAUNCH_GEOMETRY_MAX_CATCH_SECONDS = 1.05
        LAUNCH_GEOMETRY_MAX_AUTHORITY_SECONDS = 0.32
        POST_BOUNCE_RAW_VX_MAX_DT_SECONDS = 0.040
        POST_BOUNCE_PURSUIT_STALE_SECONDS = 0.095
        PREVIEW_MAX_CRUISE_SPEED_REF_PX_S = 430.0
        POST_BOUNCE_PURSUIT_MIN_VX_REF_PX_S = 150.0
        POST_BOUNCE_PURSUIT_IMMEDIATE_RAW_VX_REF_PX_S = 300.0
        POST_BOUNCE_PURSUIT_RELEASE_VX_REF_PX_S = 85.0
        LAUNCH_GEOMETRY_MIN_SPEED_REF_PX_S = 180.0
        BOARD_RAYCAST_REBOUND_RESET_SPEED_REF_PX_S = 180.0
        TERMINAL_WALL_PIN_MIN_SPEED_REF_PX_S = 110.0
        COLLISION_SUSPECT_ASCENT_REF_PX_S = 220.0
        TRACK_LOST_RESET_SECONDS = 0.34
        MOTION_MISS_GRACE_SECONDS = 0.08
        SHORT_OCCLUSION_CONTROL_SECONDS = 0.075
        MOTION_REFERENCE_INTERVAL_SECONDS = 0.012
        COLLISION_HYPOTHESIS_MAX_GAP_SECONDS = 0.115
        return ACTIVE_RUNTIME_PROFILE

    raise ValueError(f"Unsupported UI FPS profile: {ui_fps}; calibrated values are 30 and 180")

# Control uses a deliberately stricter history than visual association. The
# tracker may keep alternate/recovery hypotheses through a blackout; those are
# useful for identity, but they must never be fitted together with an older
# segment as one ballistic curve for A/D decisions.
CONTROL_TRACK_MAX_CONTINUITY_GAP_SECONDS = 0.055
CONTROL_TRACK_MIN_SAMPLES = 3
CONTROL_TRACK_MIN_SPAN_SECONDS = 0.050
# A tracker may explicitly restore the *same* physical segment after a short
# blackout. In that case the controller may bridge the observed endpoints rather
# than throwing away all momentum and waiting three fresh frames.
CONTROL_TRACK_MAX_BRIDGE_GAP_SECONDS = 0.180
CONTROL_TRACK_MAX_BRIDGE_SPEED_REF_PX_S = 2350.0
CONTROL_REACQUIRE_HOLD_SECONDS = CART_EFFECTIVE_COMMAND_HOLD_SECONDS
# A 30 ms reverse pulse is intentionally small. With the measured response it
# corrects several pixels, whereas the old 45ms pulse could create new momentum.
BRAKE_PULSE_SECONDS = 0.030
BRAKE_PULSE_COOLDOWN_SECONDS = 0.030

# Catch window / target update behaviour.
TARGET_SMOOTH_ALPHA = 0.38
TARGET_REPLAN_INTERVAL_SECONDS = 0.033
TARGET_REPLAN_MAX_STEP_PX = 22
TARGET_REPLAN_DEAD_BAND_PX = 4
PREDICTION_MAX_SECONDS = 2.00
DESCENDING_SPEED_PX_S = 28

# v0.50: a direct ballistic endpoint beyond the visible side walls is
# physically impossible.  Earlier versions clipped it to the cart edge and
# waited for the *observed* rebound, which can leave less time than the cart's
# measured 78 ms input delay.  Resolve the endpoint through the real boot
# corridor instead.  This is deliberately independent from the cart limits:
# the boot centre reaches slightly beyond the red cart's travel range.
#
# The guard begins below the obstacle-dense upper part of the board.  There,
# a side-wall hit is deterministic; above it, unseen brick collisions remain
# the tracker/vision subsystem's responsibility until the full tile model is
# introduced.
WALL_REFLECTION_PREDICTION_ENABLED = True
BOOT_WALL_LEFT_REF_X = 690.0
BOOT_WALL_RIGHT_REF_X = 1247.0
WALL_REFLECTION_MIN_Y_REF = 330.0
WALL_REFLECTION_MAX_BOUNCES = 3

# v0.76: once a descending boot is below the brick field and still travelling
# into a side wall, the safest reachable cart state is the matching edge.  A
# reflected endpoint is extremely sensitive to a few frames of vertical-speed
# error: predicting the rebound too early makes the cart reverse away from the
# only guaranteed catch point.  Stay pinned to the edge until the horizontal
# velocity has visibly changed sign, then resume ordinary direct prediction.
TERMINAL_WALL_PIN_ENABLED = True
TERMINAL_WALL_PIN_MIN_Y_REF = 650.0
TERMINAL_WALL_PIN_MIN_SPEED_REF_PX_S = 110.0
TERMINAL_WALL_PIN_MAX_SECONDS = 0.90
TERMINAL_WALL_PIN_TIME_MARGIN_SECONDS = 0.018

# v0.60: the board is a Breakout-style collision field, not a free ballistic
# space.  A map-aware raycaster uses the visible brick layout to project the
# boot through future impacts before the camera can observe the rebound.  The
# old side-wall-only fold remains a low-confidence fallback when the map is not
# usable (transition frame, flash, or an incomplete visual track).
BOARD_RAYCAST_ENABLED = True
BOARD_RAYCAST_MIN_CONFIDENCE = 0.74
BOARD_RAYCAST_STABILITY_TOLERANCE_REF_PX = 38
BOARD_RAYCAST_MAX_SPREAD_REF_PX = 160
BOARD_RAYCAST_STABILITY_WINDOW_SECONDS = 0.120
BOARD_RAYCAST_MIN_STREAK = 2
BOARD_RAYCAST_MAX_SECONDS = 2.50
BOARD_RAYCAST_SMOOTH_ALPHA = 0.68
# Board extraction is expensive, but the brick layout is static between hits.
# Build it once per level, carve the destroyed local patch immediately, then
# refresh asynchronously after the visual destruction effect settles.
BOARD_MAP_PERIODIC_REFRESH_SECONDS = 5.0
BOARD_MAP_POST_COLLISION_DELAY_SECONDS = 0.160

# v0.80: the cleanest board image exists immediately after F6, before the
# first Space opens the animated position prompt. Build exactly one snapshot in
# that window so an urgent first ricochet can be predicted without waiting for
# the boot to appear. This is layout-driven and therefore works on unknown
# levels; no level number or tile coordinates are encoded in the controller.
PREFLIGHT_BOARD_MAP_ENABLED = True

# A newly launched boot can hit a low brick and return to the roof before the
# conservative controller has accumulated a fresh post-impact segment. In that
# narrow case, allow an *untrusted but perturbation-stable* preflight route to
# choose only the gross catch side. The ordinary validated geometry/direct fit
# takes over as soon as enough live samples exist.
LAUNCH_GEOMETRY_ENABLED = True
LAUNCH_GEOMETRY_MIN_HISTORY = 3
LAUNCH_GEOMETRY_MIN_SPAN_SECONDS = 0.045
LAUNCH_GEOMETRY_MIN_SPEED_REF_PX_S = 180.0
LAUNCH_GEOMETRY_MIN_SHADOW_CONFIDENCE = 0.65
LAUNCH_GEOMETRY_MAX_ENDPOINT_SPREAD_REF_PX = 52.0
LAUNCH_GEOMETRY_MAX_FIRST_HIT_SECONDS = 0.28
LAUNCH_GEOMETRY_MAX_CATCH_SECONDS = 1.05
LAUNCH_GEOMETRY_PLAN_GRACE_SECONDS = 0.06
# An unvalidated preflight route may choose the early direction, but it must
# never drive blindly for the predictor's entire (often noisy) catch horizon.
# A short authority cap is enough to overcome the real cart's acceleration
# delay; after that the key is released unless live observations have taken over.
LAUNCH_GEOMETRY_MAX_AUTHORITY_SECONDS = 0.32

# Before the tracker acquires a boot, only pixels inside the same launch
# corridor that the identity gate would accept can possibly start a track.
# Cropping HSV/contours to that corridor reduces first-control latency without
# excluding any candidate that could receive authority.
BOOTSTRAP_SEARCH_PAD_REF_PX = 42.0

# v0.61: the board map is an early look-ahead aid, never authority over an
# already-observed terminal fall.  A fresh visible descending segment always
# has a direct roof-time estimate.  If the map cannot prove a collision before
# that direct crossing, control must use the direct trajectory rather than
# replaying a route cached before a rebound.
BOARD_RAYCAST_TERMINAL_DIRECT_SECONDS = 0.62
BOARD_RAYCAST_DIRECT_COLLISION_MARGIN_SECONDS = 0.012
BOARD_RAYCAST_REBOUND_RESET_SPEED_REF_PX_S = 180

# Only these tracker reasons are physical enough to modify the rectangle map.
# A generic association repair must never erase a block or certify a route.
GEOMETRY_DEFLECTION_REASONS = frozenset({
    "post_gap_rebound",
    "vertical_flip",
    "turn_break",
    "velocity_residual",
})

# Once only input transport delay remains, a new A/D decision cannot affect
# the current roof contact.  Keep the last command rather than injecting a
# visible A/D flick based on a stale last-frame estimate.
CONTACT_DEADTIME_GUARD_SECONDS = 0.012

# v0.86: at fps_max_ui 30 the game presents one new animation frame roughly
# every 33 ms while the capture loop intentionally samples at 60 Hz.  Near the
# roof, the quantised/duplicated samples can make a single visible frame fail
# the ballistic fit even though the immediately preceding countdown and catch
# corridor were valid.  Releasing A/D on that one fit dropout caused the L1
# miss from 2026-07-12: the cart was still outside the corridor and visibly
# moving toward it.  Preserve the last closed-loop command only for this short,
# descending terminal interval; a rebound, expired countdown or stale segment
# still releases normally.
TERMINAL_FIT_DROPOUT_MAX_TTC_SECONDS = 0.180
TERMINAL_FIT_DROPOUT_BAND_REF_PX = 72
TERMINAL_FIT_DROPOUT_MIN_DESCENT_REF_PX_S = 60

# Once the predicted contact has elapsed, a held key can no longer improve the
# current catch.  Releasing at the first post-contact control tick prevents the
# old command from driving the cart hundreds of pixels during the rebound or a
# detector blackout.  The cart keeps its physical momentum, so this is not an
# instantaneous stop before contact.
CONTACT_ELAPSED_RELEASE_SECONDS = 0.0
PRECHASE_LEAD_SECONDS = 0.18
PRECHASE_SMOOTH_ALPHA = 0.50

# v0.18: closed-loop braking controller.
#
# The previous planner predicted a short input pulse but sent a sustained key
# state. That was not the plant it simulated and caused the cart to keep moving
# after the model considered the pulse finished. Control is now based on the
# observed cart velocity and the coast-stop position in the *current* catch
# interval. It cannot command a direction that moves the cart farther away
# from the interval.
CART_BRAKE_DECEL_SAFETY = 0.88
CART_CONTROL_WINDOW_MARGIN_REF_PX = 3
CART_VELOCITY_FILTER_WINDOW_SECONDS = 0.120
CART_VELOCITY_FALLBACK_BLEND = 0.35
CART_DIRECTION_SWITCH_GUARD_SECONDS = 0.018
# v0.21: treat a tiny projected overshoot as uncertainty, not a reason to
# reverse direction. This value is applied to the *predicted coast endpoint*.
CART_BRAKE_HYSTERESIS_REF_PX = 20
# At the physical end-stops the red-roof centroid can jitter a few pixels past
# the mathematical max/min.  Do not counter-steer out of a valid edge catch for
# that visual offset at the final approach.
CART_LATE_CONTACT_TOLERANCE_REF_PX = 14
CART_LATE_CONTACT_MAX_SPEED_REF_PX_S = 180
CART_LATE_CONTACT_SECONDS = 0.30
# A target should normally be smoothed, but a brick collision can move the
# plausible landing point by hundreds of pixels. Snap such a late jump instead
# of feeding a stale target to the controller.
TARGET_COLLISION_SNAP_REF_PX = 70
TARGET_COLLISION_SNAP_MAX_TIME_SECONDS = 0.85
# v0.71: during the final visible descent the old per-frame smoothing is too
# slow.  A 40-60 px true route change is already larger than the safe cart
# margin, so the target is allowed to snap before the roof occlusion.
TERMINAL_DIRECT_SNAP_SECONDS = 0.46
TERMINAL_DIRECT_SNAP_REF_PX = 28
TERMINAL_DIRECT_RAW_SECONDS = 0.24
# Early bounces are not a reliable reason to ping-pong the cart. Preview mode
# is a *pre-positioning* regime, not an intercept regime: no direct A<->D
# reversal is allowed from a provisional target, and the cart coasts once its
# current momentum can reach the broad preview band.
PREVIEW_DEAD_REF_PX = 42
PREVIEW_STOP_GUARD_REF_PX = 10
PREVIEW_MAX_CRUISE_SPEED_REF_PX_S = 430
PREVIEW_REVERSAL_CONFIRM_SECONDS = 0.14

# v0.82: a roof catch can launch the boot sideways much faster than the cart.
# The ordinary preview controller intentionally coasts early, which is safe for
# uncertain upper-board routes but was too conservative after an *observed*
# cart bounce in the L4 trace. This mode never predicts a rebound direction
# from the wall or level geometry. It activates only after a visual downward
# -> upward flip in the roof band and measured outgoing horizontal motion.
POST_BOUNCE_PURSUIT_WINDOW_SECONDS = 0.70
POST_BOUNCE_PURSUIT_CONFIRM_SAMPLES = 2
POST_BOUNCE_PURSUIT_MIN_VX_REF_PX_S = 150
# A single raw frame-to-frame displacement may arm pursuit immediately only
# when it is far stronger than the fitted-velocity threshold. This recovers the
# first useful L4 frame without reacting to the weak, nearly vertical L1 bounce.
POST_BOUNCE_PURSUIT_IMMEDIATE_RAW_VX_REF_PX_S = 300
POST_BOUNCE_RAW_VX_MAX_DT_SECONDS = 0.040
POST_BOUNCE_PURSUIT_RELEASE_VX_REF_PX_S = 85
POST_BOUNCE_PURSUIT_STALE_SECONDS = 0.095
POST_BOUNCE_PURSUIT_LEAD_REF_PX = 14
POST_BOUNCE_ROOF_BAND_REF_PX = 95

# Landing estimates from a compact sprite will move by a few pixels each frame.
# The target constants above deliberately limit each 2K replan: the cart has
# inertia, so a calmer landing target is more stable than a 64px jump.

# Debug trace. Every F6 creates a CSV with the detector, target, estimated cart
# velocity and sent A/D command. This means a remaining miss can be diagnosed
# from numbers, not another blind parameter sweep.
TRACE_FLUSH_INTERVAL_SECONDS = 0.50

# A boot must be genuinely moving for several samples before any key can be
# held. This prevents static UI decorations from moving the cart.
MIN_TRACK_SAMPLES = 3
MIN_TRACK_SPAN_PX = 6
MIN_TRACK_SPEED_PX_S = 45
# A brief missing frame is normal when the sprite crosses a brick.  Do not drop
# an already held direction instantly, but do release it if the boot is gone.
# A loss must never preserve a stale target for half a second. When the
# distinctive boot signature disappears, release keys and reacquire it rather
# than continuing toward an old edge prediction.
TRACK_LOST_RESET_SECONDS = 0.34
MOTION_MISS_GRACE_SECONDS = 0.08
# A short detector blackout may happen when the compact sprite crosses a brick.
# Keep the last *confirmed* control corridor for this bounded time only; an
# ambiguous candidate or a real recovered segment never uses this grace.
SHORT_OCCLUSION_CONTROL_SECONDS = 0.075
# When the boot reaches the cart roof, part of the sprite can be covered by the
# red/gold cart and the moving-mask detector may lose it for a few frames. Do
# not release the arrows at that exact moment: keep steering to the already
# predicted landing point for this bounded interval only.
LANDING_GRACE_SECONDS = 0.52
# Only roof-grace when contact is imminent. A low sprite with ~0.5s remaining
# can still travel hundreds of pixels horizontally; pinning to the last body x
# turns that into an early miss.
LANDING_GRACE_MAX_TTC_SECONDS = 0.18
# The sprite center can disappear behind the roof before it reaches the old
# y=780 reference threshold.  Keep only the already safe corridor once a
# descending boot is within this lower band.
# The old 735px threshold was ~120px above the red roof. On level 4,
# low brick occlusions were misclassified as a cart catch and reset the arc.
# Only enter cart-roof handling when the boot is genuinely at the roof.
LANDING_GRACE_MIN_Y = 825 / REFERENCE_H
MAX_FRAME_JUMP_PX = 180

# Kept only as trace compatibility fields. v0.18 deliberately does not latch
# a final input; it remains closed-loop all the way to roof occlusion.
FINAL_CATCH_COMMIT_SECONDS = 0.0
FINAL_CATCH_TIME_SECONDS = 0.0
FINAL_CATCH_MIN_Y_REF = 750
FINAL_CATCH_WINDOW_SLACK_REF_PX = 0
FINAL_CATCH_EDGE_MARGIN_REF_PX = 0

# The board is visually busy (orange bricks, gold rope), so colour alone is not
# enough.  A candidate must be orange/brown *and* change between two frames.
# Compare near-adjacent frames. At 165 Hz this still uses multiple frames; at
# a 60 Hz capture it uses the immediate previous frame. It keeps the cyan
# trail visible instead of producing isolated samples every few frames.
MOTION_REFERENCE_INTERVAL_SECONDS = 0.012
MOTION_DIFF_THRESHOLD = 18
MOTION_DILATE_KERNEL = 5
MOTION_MIN_PIXELS = 18

# The flying boot has a bright cyan motion trail and brown leather. Static blue
# blocks may have cyan but no motion/brown; gold bricks have brown/orange but no
# cyan. Requiring both signatures prevents the false locks visible in v0.12.
CYAN_HSV_LOW = (82, 65, 80)
CYAN_HSV_HIGH = (122, 255, 255)
CYAN_MIN_PIXELS_REF = 5
BROWN_MIN_PIXELS_REF = 150
BOOT_COMPONENT_MAX_REF_PX = 82
BOOT_COMPONENT_MAX_AREA_REF = 2600
BOOT_SIGNATURE_PAD_REF_PX = 8
# Require actual moving leather and trail *inside* the compact component.
# This rejects GO!/score effects whose brown pixels come from adjacent bricks.
CYAN_MOVING_MIN_REF = 8
BROWN_MOVING_MIN_REF = 120
BOOT_MIN_SHORT_SIDE_REF_PX = 16
# When the boot is hidden by the red cart roof it can reappear moving upward.
# Reassociate only in a compact window near the previous contact x, never at a
# score popup elsewhere on the board.
BOUNCE_REACQUIRE_X_REF_PX = 105
BOUNCE_REACQUIRE_TOP_REF_Y = 645
BOUNCE_REACQUIRE_BOTTOM_REF_Y = 910

# Upper/middle bricks can hide the boot or reverse it between two capture
# frames. This is not a new launch and it is not the cart-roof bounce above.
# Keep a *bounded* local watch around the last confirmed boot; candidates outside
# this envelope remain rejected, so score/GO effects cannot take the track.
COLLISION_WATCH_SECONDS = 0.58
COLLISION_REACQUIRE_BASE_REF_PX = 96
COLLISION_REACQUIRE_MAX_REF_PX = 330
COLLISION_REACQUIRE_MIN_SPEED_REF_PX_S = 850
COLLISION_REACQUIRE_MAX_SPEED_REF_PX_S = 2050
# A moving boot can flicker for one capture while entering an upper brick.
# During a clear upward flight, treating that first miss as a local collision is
# safer than continuing the normal trajectory into a score burst on the next
# frame. This is deliberately far below a real boot's normal ascent speed, but
# still above small detector wobble.
COLLISION_SUSPECT_ASCENT_REF_PX_S = 220
# After an upward-gap collision watch begins, a real rebound becomes visible
# below the last trusted point. Score effects often continue upward for a few
# frames, so they need more evidence than a downward rebound before becoming a
# new active track.
COLLISION_REBOUND_MIN_DROP_REF_PX = 18
COLLISION_REBOUND_CONFIRM_SAMPLES = 2
COLLISION_CONTINUATION_CONFIRM_SAMPLES = 3
COLLISION_HYPOTHESIS_MAX_GAP_SECONDS = 0.115
COLLISION_HYPOTHESIS_MAX_COUNT = 12

# A small non-central hit changes the outgoing angle. 0 = catch in the centre.
# Keep early catches close to the centre.  Once the controller is reliable,
# increase this gradually if a deliberately angled return is desired.
ANGLE_OFFSET_PX = 0

# Dota can ignore an instantaneous key press from pydirectinput, even though
# held arrows work. Send a physical-style Space: hold it, then release it.
SPACE_HOLD_SECONDS = 0.130
# F6 hotkey callback can run while the physical F6 is still down. Let the game
# see that key release before the first injected Space.
START_INPUT_SETTLE_SECONDS = 0.28
# F6 uses the game's two-step start flow: the first Space opens "Choose
# position" and the second confirms the default (centre) position and throws.
# Raise this to 0.55-0.70 if Dota occasionally ignores the second Space.
POSITION_CONFIRM_DELAY_SECONDS = 0.55
# Do not claim a round has started unless a genuinely moving boot appears.
# The boot can spend more than 1.8 s in the upper board before its first clear
# descent.  Waiting longer is safe: the bot is armed but holds no arrows until
# visual motion is confirmed.
BOOT_CONFIRM_TIMEOUT_SECONDS = 5.00
# A visible boot normally appears within about a second.  If neither initial
# Space reached Dota, send a bounded rescue pair: Space 3 selects/throws if the
# first pair was missed, Space 4 confirms it.  The worker stops immediately once
# the real lower launch candidate is acquired.
LAUNCH_RESCUE_FIRST_DELAY_SECONDS = 1.35
LAUNCH_RESCUE_GAP_SECONDS = 0.65
START_COOLDOWN_SECONDS = 1.20
# Vision becomes live before Space 2 goes down. False prompt objects are kept
# out by the cart-centred bootstrap crop plus the cyan/brown motion and identity
# gates, so no post-key blind delay is needed.
BOOT_VISION_ENABLE_DELAY_SECONDS = 0.0
# First acquisition is stricter than normal tracking. Real boots in both
# supplied clips are roughly 34–48 px on the short side and ~900 px², whereas
# the false prompt candidate was 48×14 / ~190 px².
ACQUIRE_MIN_SHORT_SIDE_PX = 18
ACQUIRE_MIN_AREA = 280
# A detected boot may travel quickly, but a candidate farther than this gate
# from the predicted trajectory is an unrelated animated decoration. v0.12
# accidentally declared these constants without applying them; v0.13 uses them
# for every observation after the first locked sample.
TRACK_ASSOCIATION_BASE_PX = 52
TRACK_ASSOCIATION_MAX_PX = 170

# Directly after Space 2/2 the real boot must originate above the cart, in the
# lower launch corridor. This prevents the first track sample from attaching to
# an unrelated cyan/orange animation in the upper board.
BOOTSTRAP_MIN_Y_REF = 690
BOOTSTRAP_MAX_X_FROM_CART_REF = 145
BOOTSTRAP_TIMEOUT_SECONDS = 2.20

# v0.88: after a well-established airborne track is exhausted by several rapid
# collisions, the detector may still see the same boot while the generic
# tracker has no surviving identity hypothesis.  The normal launch corridor is
# intentionally too strict for that situation.  Open a short, physically
# bounded full-board reacquisition window around the last *emitted* boot body.
# Candidates still need the ordinary tracker's three coherent observations, so
# this does not turn one bright score flash into a control target.
MIDFLIGHT_REACQUIRE_WINDOW_SECONDS = 0.52
MIDFLIGHT_REACQUIRE_MAX_ANCHOR_AGE_SECONDS = 0.72
MIDFLIGHT_REACQUIRE_BASE_REF_PX = 90.0
MIDFLIGHT_REACQUIRE_EXPANSION_REF_PX_S = 420.0
MIDFLIGHT_REACQUIRE_MAX_REF_PX = 360.0
MIDFLIGHT_REACQUIRE_MIN_SCORE = 800.0
MIDFLIGHT_REACQUIRE_MIN_PRIOR_SEGMENT_SAMPLES = 2
# Near the cart roof, the existing roof-occlusion/contact logic is safer than a
# generic identity reset because score particles can appear at the catch point.
MIDFLIGHT_REACQUIRE_ROOF_EXCLUSION_REF_PX = 105.0


@dataclass
class Detection:
    x: float
    y: float
    w: int
    h: int
    area: float


@dataclass
class CollisionHypothesis:
    """One short candidate path considered while recovering from a brick hit."""
    detection: Detection
    latest_score: float
    anchor_distance: float
    direction: str  # "continuation" or "rebound"
    samples: int
    score_sum: float
    last_time: float
    # Timestamps are retained only for the winning local path.  They let the
    # controller estimate an outgoing rebound immediately after confirmation,
    # rather than discarding the evidence and waiting through another startup
    # delay for an otherwise already-proven trajectory.
    points: Tuple[Tuple[float, float, float], ...]


@dataclass(frozen=True)
class ScreenGeometry:
    width: int
    height: int

    def x(self, ratio: float) -> int:
        # sct.grab(monitor) returns a frame whose origin is always (0, 0), even
        # when the selected Windows monitor has a non-zero desktop offset.
        return round(self.width * ratio)

    def y(self, ratio: float) -> int:
        return round(self.height * ratio)

    @property
    def aspect_ratio(self) -> float:
        return self.width / max(1, self.height)

    def compatibility(self) -> tuple[str, str]:
        """Return a conservative live-resolution support classification.

        Geometry, thresholds and cart physics are scale-normalised. The public
        regression suite covers common 16:9 modes from 720p through 1440p.
        4K keeps the same normalised model but has not been validated in a live
        run, so it is reported as experimental rather than silently promised.
        """
        if self.width < 1280 or self.height < 720:
            return (
                "unsupported",
                "Minimum supported live resolution is 1280×720.",
            )
        if abs(self.aspect_ratio - (16.0 / 9.0)) > 0.02:
            return (
                "unsupported",
                "Only 16:9 fullscreen/borderless layouts are calibrated. "
                "Ultrawide, 16:10 and windowed layouts need a separate calibration.",
            )
        if self.width <= 2560 and self.height <= 1440:
            return (
                "verified",
                "Verified scale-normalised 16:9 mode (720p–1440p).",
            )
        if self.width <= 3840 and self.height <= 2160:
            return (
                "experimental",
                "4K geometry and cart physics are scale-normalised, but live vision is not field-tested.",
            )
        return (
            "unsupported",
            "Resolutions above 3840×2160 are not calibrated.",
        )


@dataclass(frozen=True)
class UIFrameDecision:
    process: bool
    duplicate: bool
    heartbeat: bool
    change_mean: float
    changed_fraction: float
    max_difference: int
    estimated_fps: float
    duplicate_count: int


class UIFrameGate:
    """Reject repeated capture frames without hiding real Dota UI updates.

    With ``fps_max_ui 30`` and a 60-FPS capture, every second capture normally
    contains the exact same game state.  Feeding that frame into a temporal
    detector manufactures a motion miss, breaks the ballistic segment and can
    release A/D for 16-33 ms.  This gate compares a compact luminance signature
    against the last *processed* game frame.  It rejects only exact/near-exact
    repeats; any local sprite/cart change is accepted.

    A bounded heartbeat is emitted for a truly static screen so the dark-level
    transition detector and other wall-clock services still advance.
    """

    def __init__(
        self,
        *,
        width: int = 160,
        height: int = 90,
        heartbeat_seconds: float = 0.12,
        expected_fps: Optional[float] = 30.0,
    ) -> None:
        self.width = int(width)
        self.height = int(height)
        self.heartbeat_seconds = float(heartbeat_seconds)
        self.expected_fps = None if expected_fps is None else max(1.0, float(expected_fps))
        self._last_signature: Optional[np.ndarray] = None
        self._last_processed_time: Optional[float] = None
        self._real_frame_times: Deque[float] = deque(maxlen=48)
        self.duplicate_count = 0
        self.estimated_fps = 0.0

    def reset(self) -> None:
        self._last_signature = None
        self._last_processed_time = None
        self._real_frame_times.clear()
        self.duplicate_count = 0
        self.estimated_fps = 0.0

    def _signature(self, frame: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        return cv2.resize(gray, (self.width, self.height), interpolation=cv2.INTER_AREA)

    def inspect(self, frame: np.ndarray, now: float) -> UIFrameDecision:
        signature = self._signature(frame)
        if self._last_signature is None:
            self._last_signature = signature
            self._last_processed_time = now
            self._real_frame_times.append(now)
            return UIFrameDecision(True, False, False, 255.0, 1.0, 255, 0.0, 0)

        diff = cv2.absdiff(signature, self._last_signature)
        mean_change = float(diff.mean())
        changed_fraction = float((diff > 4).mean())
        max_difference = int(diff.max())

        # Live DXcam/MSS repeats are ordinarily bit-identical.  The extra
        # near-identical clause also handles the one-to-three-level compression
        # noise in recorded MP4 replays without ever rejecting a compact moving
        # sprite: a real boot/cart update produces high-contrast changed pixels.
        duplicate = bool(max_difference <= 3)
        heartbeat = False
        if duplicate:
            self.duplicate_count += 1
            age = 0.0 if self._last_processed_time is None else now - self._last_processed_time
            if age < self.heartbeat_seconds:
                return UIFrameDecision(
                    False, True, False, mean_change, changed_fraction,
                    max_difference, self.estimated_fps, self.duplicate_count,
                )
            heartbeat = True
        else:
            if self._real_frame_times:
                dt = now - self._real_frame_times[-1]
                if 0.012 <= dt <= 0.10:
                    self._real_frame_times.append(now)
                    if len(self._real_frame_times) >= 4:
                        intervals = np.diff(np.asarray(self._real_frame_times, dtype=np.float64))
                        intervals = intervals[(intervals >= 0.012) & (intervals <= 0.10)]
                        if intervals.size:
                            cadence = intervals
                            if self.expected_fps is not None:
                                expected_period = 1.0 / self.expected_fps
                                near = intervals[
                                    (intervals >= 0.60 * expected_period)
                                    & (intervals <= 1.50 * expected_period)
                                ]
                                if near.size:
                                    cadence = near
                            self.estimated_fps = float(1.0 / np.median(cadence))
                else:
                    self._real_frame_times.clear()
                    self._real_frame_times.append(now)
            else:
                self._real_frame_times.append(now)

        self._last_signature = signature
        self._last_processed_time = now
        return UIFrameDecision(
            True, duplicate, heartbeat, mean_change, changed_fraction,
            max_difference, self.estimated_fps, self.duplicate_count,
        )


class BootBot:
    def __init__(
        self,
        geometry: ScreenGeometry,
        dry_run: bool = False,
        *,
        trace_dir: Path | str = Path("traces"),
        trace_enabled: bool = True,
    ) -> None:
        self.g = geometry
        self.dry_run = dry_run
        self.trace_dir = Path(trace_dir)
        self.trace_enabled = bool(trace_enabled)
        self.armed = False
        self.running = True
        self.lock = threading.Lock()
        self.runtime_profile = ACTIVE_RUNTIME_PROFILE
        self.configured_ui_fps = ACTIVE_UI_FPS
        self.ui_frame_estimated_fps = 0.0
        self.ui_frame_change_mean = 0.0
        self.ui_frame_changed_fraction = 0.0
        self.ui_frame_max_difference = 0
        self.ui_frame_heartbeat = False
        self.ui_duplicate_frames_skipped = 0
        self.observed_cart_speed_peak = 0.0

        self.current_move: Optional[str] = None
        self.last_move_change_time = 0.0
        self.last_input_event_time = 0.0
        self.brake_pulse_until = 0.0
        self.brake_pulse_cooldown_until = 0.0
        # `track` is the controller-only, continuous visual segment. It never
        # inherits hidden MultiHypothesisTracker history across a gap/deflection.
        self.track: Deque[Tuple[float, float, float]] = deque(maxlen=7)
        self.control_track_break_pending = False
        self.control_track_break_time: Optional[float] = None
        self.control_track_reset_reason = "initial"
        self.control_track_last_visible_time: Optional[float] = None
        self.control_track_segment_id: Optional[int] = None
        self.control_track_bridged_gap = False
        self.control_regime = "none"
        self.input_hold_blocked = False
        self.input_hold_remaining_s = 0.0
        # v0.30: detection and identity tracking are separate. The visual detector
        # supplies candidates; MultiHypothesisTracker owns all association and
        # ambiguity handling. Legacy collision/bounce fields remain trace-compatible
        # only and are no longer part of the active decision path.
        self.tracker: Optional[MultiHypothesisTracker] = None
        self.tracker_result: Optional[TrackerResult] = None
        # Cart positions are tracked separately from the boot. They are used to
        # estimate momentum and decide when to brake.
        self.cart_track: Deque[Tuple[float, float]] = deque(maxlen=24)
        # A small state estimator is driven by the measured A/D impulse model.
        # The visual red-mask position corrects the state on every frame; the
        # model fills in momentum between those observations.
        self.cart_model_x: Optional[float] = None
        self.cart_model_v: float = 0.0
        self.cart_model_time: Optional[float] = None
        self.last_cart_observation: Optional[Tuple[float, float]] = None
        self.last_decision: str = "idle"
        # Remaining time is cached only from a real visual fit, then advanced
        # from monotonic time during short/roof occlusions.
        self.last_time_to_catch: Optional[float] = None
        self.last_ttc_reference_time: Optional[float] = None
        self.last_physics_landing_x: Optional[float] = None
        self.last_wall_reflections: int = 0
        # v0.60 board-physics diagnostics.  These are intentionally separate
        # from the legacy wall-only values so traces can prove which model
        # controlled a real catch.
        self.last_prediction_source: str = "none"
        self.last_raycast_collisions: int = 0
        self.last_raycast_confidence: float = 0.0
        self.last_raycast_first_hit_s: Optional[float] = None
        self.last_raycast_first_hit_kind: str = "none"
        # True when a fresh visible terminal segment deliberately rejected an
        # otherwise valid raycast route in favour of the direct roof crossing.
        self.last_raycast_terminal_guard: bool = False
        self.last_board_mask_coverage: float = 0.0
        self._board_prediction_x: Optional[float] = None
        self._board_prediction_time: Optional[float] = None
        self._board_prediction_streak: int = 0
        self._board_prediction_history: Deque[Tuple[float, float, float]] = deque(maxlen=4)
        self._board_map_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="boot-board-map")
        self._board_map_future: Optional[Tuple[Future, int]] = None
        self._board_map_generation: int = 0
        self._board_map_refresh_due: Optional[float] = None
        self.last_board_map_ms: float = 0.0
        self.last_board_map_built: bool = False
        self.preflight_map_requested: bool = False
        self.preflight_map_installed: bool = False

        # v0.80 urgent-launch plan. It is deliberately stored outside the
        # ordinary control track so one real brick occlusion cannot erase the
        # only useful early route before the post-impact samples arrive.
        self.launch_plan_low: Optional[float] = None
        self.launch_plan_high: Optional[float] = None
        self.launch_plan_target: Optional[float] = None
        self.launch_plan_until: float = 0.0
        self.launch_plan_authority_until: float = 0.0
        self.launch_plan_created_at: float = 0.0
        self.launch_plan_confidence: float = 0.0
        self.launch_plan_collisions: int = 0
        # Geometry predictions begin shadow-only. A confirmed real deflection
        # can validate the next map route; only then may it steer the cart.
        self.last_geometry_validation: str = "none"
        self.last_geometry_rect_count: int = 0
        self.last_geometry_validation_error_px: Optional[float] = None
        self.last_geometry_validation_dt_s: Optional[float] = None
        self.last_boot_fit_vx: float = 0.0
        self.last_boot_fit_vy: float = 0.0
        self.last_boot_fit_ay: float = 0.0
        self.trace_file = None
        self.trace_writer = None
        self.trace_path: Optional[Path] = None
        self.last_trace_flush_time = 0.0
        self.last_cart_time: Optional[float] = None
        self.last_cart_sample_time: Optional[float] = None
        self.last_boot_time: Optional[float] = None
        self.last_vertical_speed: Optional[float] = None
        # Per-cycle diagnostics: written into every trace row so a slow future
        # run can be separated from a visual association failure.
        self.last_update_time: Optional[float] = None
        self.last_loop_dt_s: float = 0.0
        self.last_vision_ms: float = 0.0
        # Filled by the live loop immediately before each trace row.  Capture
        # and processing are separate so a future optimisation has a measurable
        # before/after result rather than an assumed FPS improvement.
        self.last_capture_ms: float = 0.0
        self.last_update_ms: float = 0.0
        self.last_cycle_ms: float = 0.0
        self.last_search_mode: str = "full"
        self.last_search_pixels: int = 0
        self.last_search_full_fallback: bool = False
        self.last_full_search_time: float = float("-inf")
        # `last_target_x` stores the predicted *boot landing* for debug and
        # short occlusion handling. The actual valid cart centres form a
        # catch-window around it and are stored separately.
        self.last_target_x: Optional[float] = None
        self.last_target_update_time: Optional[float] = None
        self.last_raw_landing_x: Optional[float] = None
        self.last_target_snapped: bool = False
        self.preview_pending_move: Optional[str] = None
        self.preview_pending_since: float = 0.0
        self.last_window_low: Optional[float] = None
        self.last_window_high: Optional[float] = None
        self.next_control_decision_time = 0.0
        # Infinity means a two-Space start is in progress and vision must not
        # see the pre-throw prompt. F7 arm uses the current time instead.
        self.vision_enabled_at = 0.0
        self.angle_sign = 1
        self.launch_in_progress = False
        self.launch_token = 0
        self.start_cooldown_until = 0.0
        self.awaiting_boot_confirmation_until: Optional[float] = None
        # True only for an F6-started round, until the first trustworthy launch
        # sample is accepted. F7 manual arm deliberately does not apply this
        # gate because it can be used while a boot is already in flight.
        self.bootstrap_active = False
        self.bootstrap_deadline = 0.0
        # Last emitted boot body is kept independently from the controller
        # segment.  Rapid collision segmentation may clear the controller fit,
        # but this anchor is still safe for a short identity-only reacquisition.
        self.last_identity_observation: Optional[Tuple[float, float, float]] = None
        self.midflight_reacquire_until = 0.0
        self.midflight_reacquire_started_at = 0.0
        self.midflight_reacquire_anchor: Optional[Tuple[float, float, float]] = None
        self.last_candidate_count = 0
        self.last_gated_candidate_count = 0
        self.landing_grace_active = False
        self.landing_grace_notified = False
        # -1 = hold at the left wall, +1 = hold at the right wall, 0 = normal.
        # It is recalculated from the live downward trajectory every frame.
        self.edge_hold = 0

        # Direction commands use a separate history from `current_move`.
        # A release is allowed immediately, but an opposite direction is not
        # re-issued until a small neutral period has passed.
        self.last_drive_key: Optional[str] = None
        self.last_drive_command_time = 0.0

        # Level bookkeeping / automatic restart after a genuine dark transition.
        # Level one is assigned on the first manual F6. A subsequent transition
        # increments it before the automatic F6 sequence opens its trace.
        self.level_number = 0
        self.level_has_seen_boot = False
        self.transition_dark_since: Optional[float] = None
        self.transition_seen = False
        self.auto_level_pending = False
        self.auto_level_token = 0

        # Track lifecycle.  Once a live boot was acquired, a later loss is not
        # allowed to attach to any arbitrary candidate.  New boots must emerge
        # from the lower launch corridor; cart-roof losses use the separate
        # bounded bounce window below.
        self.track_mode = "await_launch"  # await_launch | tracking | bounce_watch | collision_watch
        self.track_started = False
        self.bounce_watch_until = 0.0
        self.bounce_anchor_x: Optional[float] = None
        self.bounce_reacquired = False
        # Generic block-collision watch. Unlike bounce_watch it is allowed at
        # any board height, but only inside a short local radius/time envelope.
        self.collision_watch_until = 0.0
        self.collision_anchor: Optional[Tuple[float, float, float, float, float]] = None
        self.collision_reacquired = False
        # The first visual sample after a block hit may be a score flash. Keep
        # every local candidate as a short hypothesis set, then require a later
        # candidate to continue one of them before committing the boot track.
        self.collision_probe_pending = False
        self.collision_probe_time = 0.0
        self.collision_probe_candidates: list[Tuple[float, float, float]] = []
        self.collision_hypotheses: list[CollisionHypothesis] = []
        # Filled only when a collision hypothesis has passed its normal
        # confirmation rule. It is consumed by update() on that same frame.
        self.collision_recovery_track: list[Tuple[float, float, float]] = []

        # The final contact decision is latched just before the boot reaches
        # the roof. It prevents a last-frame visual/cart-velocity wobble from
        # issuing an opposite A/D command and knocking a catch away.
        self.final_commit_until = 0.0
        self.final_commit_move: Optional[str] = None

        # v0.18 controller diagnostics. The old planner-named fields remain
        # in the CSV for compatibility, but values now represent the closed-loop
        # decision and projected stop position rather than an input-pulse score.
        self.planner_choice: str = "release"
        self.planner_score_left: float = 0.0
        self.planner_score_release: float = 0.0
        self.planner_score_right: float = 0.0
        self.planner_hold_seconds: float = 0.0
        self.planner_command_locked: bool = False
        self.planner_lock_remaining_s: float = 0.0
        self.planner_release_locked: bool = False
        self.planner_release_lock_remaining_s: float = 0.0
        self.control_velocity: float = 0.0
        self.control_stop_x: Optional[float] = None
        self.control_low: Optional[float] = None
        self.control_high: Optional[float] = None
        # A bounded, observation-driven preview override after a real cart-roof
        # bounce.  Unlike v0.81, this stores no guessed edge direction.
        self.post_bounce_window_until: float = 0.0
        self.post_bounce_pursuit_move: Optional[str] = None
        self.post_bounce_direction_sign: int = 0
        self.post_bounce_direction_streak: int = 0
        self.post_bounce_last_strong_time: float = 0.0
        self.post_bounce_observed_vx: float = 0.0
        # ``preview`` means the boot is climbing / its next roof crossing is
        # unknown.  Such a command must never be carried through a visual gap:
        # it was chosen from a provisional target, not a real intercept.
        self.control_regime: str = "none"  # none | preview | intercept

        # Candidate diagnostics are written to the trace even when association
        # rejects them. This makes a later loss inspectable without another video.
        self.last_candidate_x: Optional[float] = None
        self.last_candidate_y: Optional[float] = None
        self.last_candidate_score: float = 0.0
        self.last_candidate_stage: str = "none"
        self.last_association_gate: float = 0.0
        self.association_kind: str = "none"
        self.association_ref_x: Optional[float] = None
        self.association_ref_y: Optional[float] = None
        self.association_expected_x: Optional[float] = None
        self.association_expected_y: Optional[float] = None
        self.selected_candidate_score: float = 0.0
        self.selected_candidate_distance: Optional[float] = None
        self.candidate_summary: str = ""
        self.gated_summary: str = ""

        # Grayscale reference for temporal (moving-object) detection.
        self.motion_reference: Optional[np.ndarray] = None
        self.motion_reference_time: Optional[float] = None

        self.field_left = self.g.x(FIELD_LEFT)
        self.field_right = self.g.x(FIELD_RIGHT)
        self.boot_top = self.g.y(BOOT_TOP)
        self.boot_bottom = self.g.y(BOOT_BOTTOM)
        self.cart_top = self.g.y(CART_TOP)
        self.cart_bottom = self.g.y(CART_BOTTOM)
        self.catch_y = self.g.y(CATCH_Y)
        self.cart_min_x = self.g.x(CART_MIN_X)
        self.cart_max_x = self.g.x(CART_MAX_X)
        self.boot_inner_left = self.field_left + round(BOOT_SIDE_MARGIN_PX * self.g.width / REFERENCE_W)
        self.boot_inner_right = self.field_right - round(BOOT_SIDE_MARGIN_PX * self.g.width / REFERENCE_W)
        self.boot_track_left = max(
            0, self.field_left - round(TRACK_EXTRA_LEFT_PX * self.g.width / REFERENCE_W)
        )
        self.boot_track_right = min(
            self.g.width, self.field_right + round(TRACK_EXTRA_RIGHT_PX * self.g.width / REFERENCE_W)
        )
        self.track_extra_right = round(TRACK_EXTRA_RIGHT_REF_PX * self.g.width / REFERENCE_W)
        # The capture starts at field_left.  Cart detection always uses the
        # normal board width; live boot tracking may use this extra right strip
        # only after bootstrap has verified a real launch.
        self.capture_width = (self.field_right - self.field_left) + self.track_extra_right

        self.x_scale = self.g.width / REFERENCE_W
        self.area_scale = (self.g.width * self.g.height) / (REFERENCE_W * REFERENCE_H)
        self.boot_wall_left = self.g.x(BOOT_WALL_LEFT_REF_X / REFERENCE_W)
        self.boot_wall_right = self.g.x(BOOT_WALL_RIGHT_REF_X / REFERENCE_W)
        self.wall_reflection_min_y = self.g.y(WALL_REFLECTION_MIN_Y_REF / REFERENCE_H)
        self.terminal_wall_pin_min_y = self.g.y(TERMINAL_WALL_PIN_MIN_Y_REF / REFERENCE_H)
        self.terminal_wall_pin_min_speed = TERMINAL_WALL_PIN_MIN_SPEED_REF_PX_S * self.x_scale
        self.cart_min_speed = CART_MIN_MEASURABLE_SPEED_PX_S * self.x_scale
        self.cart_settled_speed = CART_SETTLED_SPEED_PX_S * self.x_scale
        self.cart_window_edge_grace = CART_WINDOW_EDGE_GRACE_PX * self.x_scale
        self.cart_target_exit_margin = CART_TARGET_EXIT_MARGIN_PX * self.x_scale
        self.cart_drive_accel = CART_DRIVE_ACCEL_REF_PX_S2 * self.x_scale
        self.cart_coast_decel = CART_COAST_DECEL_REF_PX_S2 * self.x_scale
        self.cart_max_speed = CART_MAX_SPEED_REF_PX_S * self.x_scale
        self.cart_model_max_obs_velocity = CART_MODEL_MAX_OBS_VELOCITY_REF_PX_S * self.x_scale
        self.cart_contact_half_width = CART_CONTACT_HALF_WIDTH_PX * self.x_scale
        self.cart_contact_safety = CART_CONTACT_SAFETY_MARGIN_PX * self.x_scale
        self.terminal_fit_dropout_band = TERMINAL_FIT_DROPOUT_BAND_REF_PX * self.x_scale
        self.terminal_fit_dropout_min_descent = (
            TERMINAL_FIT_DROPOUT_MIN_DESCENT_REF_PX_S * self.x_scale
        )
        self.edge_hold_extra_reach = EDGE_HOLD_EXTRA_REACH_PX * self.x_scale
        self.edge_hold_release_margin = EDGE_HOLD_RELEASE_MARGIN_REF_PX * self.x_scale
        self.cart_brake_hysteresis = CART_BRAKE_HYSTERESIS_REF_PX * self.x_scale
        self.cart_late_contact_tolerance = CART_LATE_CONTACT_TOLERANCE_REF_PX * self.x_scale
        self.cart_late_contact_max_speed = CART_LATE_CONTACT_MAX_SPEED_REF_PX_S * self.x_scale
        self.target_collision_snap = TARGET_COLLISION_SNAP_REF_PX * self.x_scale
        self.preview_dead = PREVIEW_DEAD_REF_PX * self.x_scale
        self.preview_stop_guard = PREVIEW_STOP_GUARD_REF_PX * self.x_scale
        self.preview_max_cruise_speed = PREVIEW_MAX_CRUISE_SPEED_REF_PX_S * self.x_scale
        self.post_bounce_pursuit_min_vx = POST_BOUNCE_PURSUIT_MIN_VX_REF_PX_S * self.x_scale
        self.post_bounce_pursuit_immediate_raw_vx = (
            POST_BOUNCE_PURSUIT_IMMEDIATE_RAW_VX_REF_PX_S * self.x_scale
        )
        self.post_bounce_pursuit_release_vx = POST_BOUNCE_PURSUIT_RELEASE_VX_REF_PX_S * self.x_scale
        self.post_bounce_pursuit_lead = POST_BOUNCE_PURSUIT_LEAD_REF_PX * self.x_scale
        self.post_bounce_roof_band = POST_BOUNCE_ROOF_BAND_REF_PX * self.x_scale
        self.cart_max_frame_jump = CART_MAX_FRAME_JUMP_PX * self.x_scale
        self.landing_grace_min_y = self.g.y(LANDING_GRACE_MIN_Y)
        self.bootstrap_min_y = self.g.y(BOOTSTRAP_MIN_Y_REF / REFERENCE_H)
        self.bootstrap_max_x_from_cart = BOOTSTRAP_MAX_X_FROM_CART_REF * self.x_scale
        self.midflight_reacquire_base = MIDFLIGHT_REACQUIRE_BASE_REF_PX * self.x_scale
        self.midflight_reacquire_expansion = MIDFLIGHT_REACQUIRE_EXPANSION_REF_PX_S * self.x_scale
        self.midflight_reacquire_max = MIDFLIGHT_REACQUIRE_MAX_REF_PX * self.x_scale
        self.midflight_reacquire_roof_exclusion = MIDFLIGHT_REACQUIRE_ROOF_EXCLUSION_REF_PX * self.x_scale
        self.track_association_base = TRACK_ASSOCIATION_BASE_PX * self.x_scale
        self.track_association_max = TRACK_ASSOCIATION_MAX_PX * self.x_scale
        self.bounce_reacquire_x = BOUNCE_REACQUIRE_X_REF_PX * self.x_scale
        self.bounce_reacquire_top_y = self.g.y(BOUNCE_REACQUIRE_TOP_REF_Y / REFERENCE_H)
        self.bounce_reacquire_bottom_y = self.g.y(BOUNCE_REACQUIRE_BOTTOM_REF_Y / REFERENCE_H)
        self.collision_watch_seconds = COLLISION_WATCH_SECONDS
        self.collision_reacquire_base = COLLISION_REACQUIRE_BASE_REF_PX * self.x_scale
        self.collision_reacquire_max = COLLISION_REACQUIRE_MAX_REF_PX * self.x_scale
        self.collision_reacquire_min_speed = COLLISION_REACQUIRE_MIN_SPEED_REF_PX_S * self.x_scale
        self.collision_reacquire_max_speed = COLLISION_REACQUIRE_MAX_SPEED_REF_PX_S * self.x_scale
        self.collision_suspect_ascent_speed = COLLISION_SUSPECT_ASCENT_REF_PX_S * self.x_scale
        self.collision_rebound_min_drop = COLLISION_REBOUND_MIN_DROP_REF_PX * self.x_scale
        self.final_commit_min_y = self.g.y(FINAL_CATCH_MIN_Y_REF / REFERENCE_H)
        self.final_commit_window_slack = FINAL_CATCH_WINDOW_SLACK_REF_PX * self.x_scale
        self.final_commit_edge_margin = FINAL_CATCH_EDGE_MARGIN_REF_PX * self.x_scale

        # The capture ROI begins at field_left / boot_top.  BoardRaycaster
        # therefore receives local wall and roof coordinates, while the rest
        # of the bot continues to use global screen coordinates.
        self.board_raycast = BoardRaycaster(
            width=self.capture_width,
            height=self.cart_bottom - self.boot_top,
            board_width=self.field_right - self.field_left,
            wall_left=self.boot_wall_left - self.field_left,
            wall_right=self.boot_wall_right - self.field_left,
            catch_y=self.catch_y - self.boot_top,
            x_scale=self.x_scale,
            map_downscale=0.55,
        )
        self.board_raycast.max_update_interval = BOARD_MAP_PERIODIC_REFRESH_SECONDS

        self.tracker = MultiHypothesisTracker(
            x_scale=self.x_scale,
            catch_y=self.catch_y,
        )
        self.predictive_controller = PredictiveCartController(
            min_x=float(self.cart_min_x),
            max_x=float(self.cart_max_x),
            accel=self.cart_drive_accel,
            coast_decel=self.cart_coast_decel,
            max_speed=self.cart_max_speed,
            # Kept for calibration diagnostics. It is not simulated as a
            # dead-time before the cart can react; see control.py.
            input_latency=CART_INPUT_LATENCY_SECONDS,
            # This protects the stateful input transport.
            minimum_command_hold=CART_EFFECTIVE_COMMAND_HOLD_SECONDS,
            minimum_release_hold=CART_MIN_RELEASE_HOLD_SECONDS,
            reverse_neutral=REVERSE_NEUTRAL_SECONDS,
            terminal_velocity_uncertainty_floor=90.0 * self.x_scale,
            terminal_position_uncertainty=2.0 * self.x_scale,
            terminal_inside_margin=1.5 * self.x_scale,
        )

    def _open_trace(self) -> None:
        self._close_trace()
        if not self.trace_enabled:
            return
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        level_tag = max(1, self.level_number)
        self.trace_dir.mkdir(parents=True, exist_ok=True)
        self.trace_path = self.trace_dir / f"boot_trace_L{level_tag:02d}_{timestamp}.csv"
        self.trace_file = self.trace_path.open("w", newline="", encoding="utf-8")
        self.trace_writer = csv.DictWriter(
            self.trace_file,
            fieldnames=[
                "t_s", "level", "boot_x", "boot_y", "boot_vx", "boot_vy", "boot_ay",
                "time_to_catch_s", "landing_x", "raw_landing_x", "physics_landing_x", "wall_reflections", "target_snapped",
                "prediction_source", "raycast_collisions", "raycast_confidence", "raycast_first_hit_s",
                "raycast_first_hit_kind", "raycast_terminal_guard", "board_mask_coverage", "raycast_streak",
                "board_map_pending", "board_map_built", "board_map_ms", "preflight_map_ready",
                "launch_plan_active", "launch_plan_confidence", "launch_plan_remaining_s",
                "launch_plan_authority_remaining_s",
                "geometry_validation", "geometry_validation_streak", "geometry_rect_count",
                "geometry_validation_error_px", "geometry_validation_dt_s",
                "window_low", "window_high",
                "cart_x", "cart_v_model", "cart_v_visual", "input", "decision", "control_regime",
                "edge_hold", "boot_visible", "loop_dt_s", "vision_ms",
                "capture_ms", "update_ms", "cycle_ms", "search_mode", "search_pixels", "search_full_fallback",
                "bootstrap_active", "candidate_count", "gated_candidate_count",
                "tracker_segment_id", "tracker_segment_samples", "tracker_missed_frames",
                "tracker_occlusion_age_s", "tracker_transition_reason",
                "control_track_samples", "control_track_span_s", "control_track_break_pending",
                "control_track_reset_reason", "control_track_bridged_gap",
                "input_hold_blocked", "input_hold_remaining_s",
                "tracker_predicted_x", "tracker_predicted_y", "tracker_predicted_vx", "tracker_predicted_vy",
                "raw_candidate_x", "raw_candidate_y", "raw_candidate_score",
                "candidate_stage", "association_gate_px", "track_mode", "collision_probe_pending",
                "edge_pin_active", "auto_level_pending",
                "final_commit_move", "final_commit_remaining_s",
                "planner_choice", "planner_score_left", "planner_score_release",
                "planner_score_right", "planner_hold_s", "planner_command_locked", "planner_lock_remaining_s",
                "planner_release_locked", "planner_release_lock_remaining_s",
                "control_velocity", "control_stop_x", "control_low", "control_high",
                "post_bounce_pursuit_move", "post_bounce_pursuit_remaining_s",
                "post_bounce_direction_streak", "post_bounce_observed_vx",
                "association_kind", "association_ref_x", "association_ref_y",
                "association_expected_x", "association_expected_y",
                "selected_candidate_score", "selected_candidate_distance",
                "candidate_summary", "gated_summary",
                "runtime_profile", "configured_ui_fps", "ui_frame_estimated_fps",
                "ui_frame_change_mean", "ui_frame_changed_fraction", "ui_frame_max_difference",
                "ui_frame_heartbeat", "ui_duplicate_frames_skipped", "observed_cart_speed_peak",
            ],
        )
        self.trace_writer.writeheader()
        self.trace_file.flush()
        self.last_trace_flush_time = time.monotonic()
        print(f"[bot] trace: {self.trace_path}")

    def _close_trace(self) -> None:
        if self.trace_file is not None:
            try:
                self.trace_file.flush()
                self.trace_file.close()
            except OSError:
                pass
        self.trace_file = None
        self.trace_writer = None

    def _write_trace(self, now: float, boot: Optional[Detection], cart_x: Optional[float], target_x: Optional[float]) -> None:
        if self.trace_writer is None:
            return
        tracker = self.tracker_result
        self.trace_writer.writerow({
            "t_s": f"{now:.6f}",
            "level": self.level_number,
            "boot_x": "" if boot is None else f"{boot.x:.3f}",
            "boot_y": "" if boot is None else f"{boot.y:.3f}",
            "boot_vx": f"{self.last_boot_fit_vx:.3f}",
            "boot_vy": f"{self.last_boot_fit_vy:.3f}",
            "boot_ay": f"{self.last_boot_fit_ay:.3f}",
            "time_to_catch_s": "" if self.last_time_to_catch is None else f"{self.last_time_to_catch:.5f}",
            "landing_x": "" if target_x is None else f"{target_x:.3f}",
            "raw_landing_x": "" if self.last_raw_landing_x is None else f"{self.last_raw_landing_x:.3f}",
            "physics_landing_x": "" if self.last_physics_landing_x is None else f"{self.last_physics_landing_x:.3f}",
            "wall_reflections": int(self.last_wall_reflections),
            "target_snapped": int(self.last_target_snapped),
            "prediction_source": self.last_prediction_source,
            "raycast_collisions": int(self.last_raycast_collisions),
            "raycast_confidence": f"{self.last_raycast_confidence:.3f}",
            "raycast_first_hit_s": "" if self.last_raycast_first_hit_s is None else f"{self.last_raycast_first_hit_s:.5f}",
            "raycast_first_hit_kind": self.last_raycast_first_hit_kind,
            "raycast_terminal_guard": int(self.last_raycast_terminal_guard),
            "board_mask_coverage": f"{self.last_board_mask_coverage:.5f}",
            "raycast_streak": int(self._board_prediction_streak),
            "board_map_pending": int(self._board_map_future is not None),
            "board_map_built": int(self.last_board_map_built),
            "board_map_ms": f"{self.last_board_map_ms:.3f}",
            "preflight_map_ready": int(self.preflight_map_installed),
            "launch_plan_active": int(self.launch_plan_target is not None and now < self.launch_plan_until),
            "launch_plan_confidence": f"{self.launch_plan_confidence:.3f}",
            "launch_plan_remaining_s": f"{max(0.0, self.launch_plan_until - now):.5f}",
            "launch_plan_authority_remaining_s": f"{max(0.0, self.launch_plan_authority_until - now):.5f}",
            "geometry_validation": self.last_geometry_validation,
            "geometry_validation_streak": int(self.board_raycast.validation_streak),
            "geometry_rect_count": int(self.last_geometry_rect_count),
            "geometry_validation_error_px": "" if self.last_geometry_validation_error_px is None else f"{self.last_geometry_validation_error_px:.3f}",
            "geometry_validation_dt_s": "" if self.last_geometry_validation_dt_s is None else f"{self.last_geometry_validation_dt_s:.5f}",
            "window_low": "" if self.last_window_low is None else f"{self.last_window_low:.3f}",
            "window_high": "" if self.last_window_high is None else f"{self.last_window_high:.3f}",
            "cart_x": "" if cart_x is None else f"{cart_x:.3f}",
            "cart_v_model": f"{self.cart_model_v:.3f}",
            "cart_v_visual": f"{self._visual_cart_velocity(now):.3f}",
            "input": self.current_move or "release",
            "decision": self.last_decision,
            "control_regime": self.control_regime,
            "edge_hold": self.edge_hold,
            "boot_visible": int(boot is not None),
            "loop_dt_s": f"{self.last_loop_dt_s:.5f}",
            "vision_ms": f"{self.last_vision_ms:.3f}",
            "capture_ms": f"{self.last_capture_ms:.3f}",
            "update_ms": f"{self.last_update_ms:.3f}",
            "cycle_ms": f"{self.last_cycle_ms:.3f}",
            "search_mode": self.last_search_mode,
            "search_pixels": self.last_search_pixels,
            "search_full_fallback": int(self.last_search_full_fallback),
            "bootstrap_active": int(self.bootstrap_active),
            "tracker_segment_id": "" if tracker is None else tracker.segment_id,
            "tracker_segment_samples": "" if tracker is None else tracker.segment_samples,
            "tracker_missed_frames": "" if tracker is None else tracker.missed_frames,
            "tracker_occlusion_age_s": "" if tracker is None else f"{tracker.occlusion_age:.5f}",
            "tracker_transition_reason": "" if tracker is None else tracker.transition_reason,
            "control_track_samples": len(self.track),
            "control_track_span_s": f"{self._control_track_span_s():.5f}",
            "control_track_break_pending": int(self.control_track_break_pending),
            "control_track_reset_reason": self.control_track_reset_reason,
            "control_track_bridged_gap": int(self.control_track_bridged_gap),
            "input_hold_blocked": int(self.input_hold_blocked),
            "input_hold_remaining_s": f"{self.input_hold_remaining_s:.5f}",
            "tracker_predicted_x": "" if tracker is None or tracker.predicted_x is None else f"{tracker.predicted_x:.3f}",
            "tracker_predicted_y": "" if tracker is None or tracker.predicted_y is None else f"{tracker.predicted_y:.3f}",
            "tracker_predicted_vx": "" if tracker is None else f"{tracker.predicted_vx:.3f}",
            "tracker_predicted_vy": "" if tracker is None else f"{tracker.predicted_vy:.3f}",
            "candidate_count": self.last_candidate_count,
            "gated_candidate_count": self.last_gated_candidate_count,
            "raw_candidate_x": "" if self.last_candidate_x is None else f"{self.last_candidate_x:.3f}",
            "raw_candidate_y": "" if self.last_candidate_y is None else f"{self.last_candidate_y:.3f}",
            "raw_candidate_score": f"{self.last_candidate_score:.3f}",
            "candidate_stage": self.last_candidate_stage,
            "association_gate_px": f"{self.last_association_gate:.3f}",
            "track_mode": self.track_mode,
            "collision_probe_pending": int(self.collision_probe_pending),
            "edge_pin_active": int(self.edge_hold != 0),
            "auto_level_pending": int(self.auto_level_pending),
            "final_commit_move": self.final_commit_move or "release",
            "final_commit_remaining_s": f"{max(0.0, self.final_commit_until - now):.5f}",
            "planner_choice": self.planner_choice,
            "planner_score_left": f"{self.planner_score_left:.3f}",
            "planner_score_release": f"{self.planner_score_release:.3f}",
            "planner_score_right": f"{self.planner_score_right:.3f}",
            "planner_hold_s": f"{self.planner_hold_seconds:.4f}",
            "planner_command_locked": int(self.planner_command_locked),
            "planner_lock_remaining_s": f"{self.planner_lock_remaining_s:.5f}",
            "planner_release_locked": int(self.planner_release_locked),
            "planner_release_lock_remaining_s": f"{self.planner_release_lock_remaining_s:.5f}",
            "control_velocity": f"{self.control_velocity:.3f}",
            "control_stop_x": "" if self.control_stop_x is None else f"{self.control_stop_x:.3f}",
            "control_low": "" if self.control_low is None else f"{self.control_low:.3f}",
            "control_high": "" if self.control_high is None else f"{self.control_high:.3f}",
            "post_bounce_pursuit_move": self.post_bounce_pursuit_move or "release",
            "post_bounce_pursuit_remaining_s": f"{max(0.0, self.post_bounce_window_until - now):.5f}",
            "post_bounce_direction_streak": self.post_bounce_direction_streak,
            "post_bounce_observed_vx": f"{self.post_bounce_observed_vx:.3f}",
            "association_kind": self.association_kind,
            "association_ref_x": "" if self.association_ref_x is None else f"{self.association_ref_x:.3f}",
            "association_ref_y": "" if self.association_ref_y is None else f"{self.association_ref_y:.3f}",
            "association_expected_x": "" if self.association_expected_x is None else f"{self.association_expected_x:.3f}",
            "association_expected_y": "" if self.association_expected_y is None else f"{self.association_expected_y:.3f}",
            "selected_candidate_score": f"{self.selected_candidate_score:.3f}",
            "selected_candidate_distance": "" if self.selected_candidate_distance is None else f"{self.selected_candidate_distance:.3f}",
            "candidate_summary": self.candidate_summary,
            "gated_summary": self.gated_summary,
            "runtime_profile": self.runtime_profile,
            "configured_ui_fps": self.configured_ui_fps,
            "ui_frame_estimated_fps": f"{self.ui_frame_estimated_fps:.3f}",
            "ui_frame_change_mean": f"{self.ui_frame_change_mean:.5f}",
            "ui_frame_changed_fraction": f"{self.ui_frame_changed_fraction:.6f}",
            "ui_frame_max_difference": self.ui_frame_max_difference,
            "ui_frame_heartbeat": int(self.ui_frame_heartbeat),
            "ui_duplicate_frames_skipped": self.ui_duplicate_frames_skipped,
            "observed_cart_speed_peak": f"{self.observed_cart_speed_peak:.3f}",
        })
        if now - self.last_trace_flush_time >= TRACE_FLUSH_INTERVAL_SECONDS:
            self.trace_file.flush()
            self.last_trace_flush_time = now

    def _key_down(self, key: str) -> None:
        if not self.dry_run:
            game_input.keyDown(key)

    def _key_up(self, key: str) -> None:
        if not self.dry_run:
            game_input.keyUp(key)

    def _press(self, key: str) -> None:
        """Send a physical-style tap rather than an instantaneous .press().

        In Dota, held arrows are accepted but a zero-duration Space generated by
        some backends can be skipped. The configured held down/up event is long enough for
        the UI without repeating the action.
        """
        if self.dry_run:
            return
        game_input.keyDown(key)
        time.sleep(SPACE_HOLD_SECONDS)
        game_input.keyUp(key)

    def release_move(self, *, cancel_pulse: bool = True) -> None:
        if self.current_move is not None:
            self._key_up(self.current_move)
            self.current_move = None
            self.last_input_event_time = time.monotonic()
        if cancel_pulse:
            self.brake_pulse_until = 0.0

    def set_move(self, key: Optional[str], now: Optional[float] = None, force: bool = False) -> bool:
        """Set or periodically reassert the live A/D state.

        A command is stateful. ``release`` becomes legal after the shorter
        meaningful-key-down horizon; replacing it with the opposite direction
        waits for ``CART_EFFECTIVE_COMMAND_HOLD_SECONDS``. This prevents a
        one-frame DirectInput pulse without forcing a near-expired coast request
        to wait an additional video frame. Neither threshold is a cart-motion
        delay: the physical model reacts as soon as Dota receives the event.
        """
        current_time = time.monotonic() if now is None else now
        self.input_hold_blocked = False
        self.input_hold_remaining_s = 0.0

        if key == self.current_move:
            if (
                key is not None
                and (force or current_time - self.last_input_event_time >= INPUT_REASSERT_SECONDS)
            ):
                self._key_down(key)
                self.last_input_event_time = current_time
            return True

        if not force and self.current_move is not None:
            age = max(0.0, current_time - self.last_move_change_time)
            required_hold = (
                CART_MIN_RELEASE_HOLD_SECONDS
                if key is None
                else CART_EFFECTIVE_COMMAND_HOLD_SECONDS
            )
            if age < required_hold:
                self.input_hold_blocked = True
                self.input_hold_remaining_s = required_hold - age
                return False

        previous = self.current_move
        command_started = current_time
        if previous is not None:
            self._key_up(previous)
            self.current_move = None
            self.last_input_event_time = current_time
            # Direct A<->D switches are separated by the one neutral gap the
            # real game-input path emits.  The MPC includes this exact gap in
            # its trajectory simulation; there is no extra 150 ms policy timer.
            if key is not None:
                if not self.dry_run:
                    time.sleep(REVERSE_NEUTRAL_SECONDS)
                    command_started = time.monotonic()
                else:
                    command_started = current_time + REVERSE_NEUTRAL_SECONDS

        if key is not None:
            self._key_down(key)
            self.current_move = key
            self.last_input_event_time = command_started

        self.last_move_change_time = command_started
        # A normal drive command takes ownership away from a prior brake pulse.
        if key is None or key != previous:
            self.brake_pulse_until = 0.0
        return self.current_move == key

    def _start_brake_pulse(self, key: str, now: float) -> bool:
        """Tap the opposite arrow briefly, then coast and observe again."""
        if now < self.brake_pulse_cooldown_until:
            return False
        self.set_move(key, now, force=True)
        self.brake_pulse_until = now + BRAKE_PULSE_SECONDS
        return True

    def _service_brake_pulse(self, now: float) -> None:
        if self.brake_pulse_until and now >= self.brake_pulse_until:
            self.release_move(cancel_pulse=False)
            self.brake_pulse_until = 0.0
            self.brake_pulse_cooldown_until = now + BRAKE_PULSE_COOLDOWN_SECONDS

    def clear_boot_tracking(self) -> None:
        """Forget only the boot/target, preserving cart momentum estimates."""
        self.track.clear()
        self.control_track_break_pending = False
        self.control_track_break_time = None
        self.control_track_reset_reason = "clear"
        self.control_track_last_visible_time = None
        self.control_track_segment_id = None
        self.control_track_bridged_gap = False
        self.control_regime = "none"
        self.input_hold_blocked = False
        self.input_hold_remaining_s = 0.0
        if self.tracker is not None:
            self.tracker.reset()
        self.last_identity_observation = None
        self._cancel_midflight_reacquire()
        self.board_raycast.reset()
        self._board_map_generation += 1
        self._board_map_refresh_due = None
        self._board_map_future = None
        self.last_board_map_ms = 0.0
        self.last_board_map_built = False
        self.preflight_map_requested = False
        self.preflight_map_installed = False
        self.launch_plan_low = None
        self.launch_plan_high = None
        self.launch_plan_target = None
        self.launch_plan_until = 0.0
        self.launch_plan_authority_until = 0.0
        self.launch_plan_created_at = 0.0
        self.launch_plan_confidence = 0.0
        self.launch_plan_collisions = 0
        self.last_geometry_validation = "none"
        self.last_geometry_validation_error_px = None
        self.last_geometry_validation_dt_s = None
        self.last_geometry_rect_count = 0
        self.tracker_result = None
        self.last_boot_time = None
        self.last_vertical_speed = None
        self.last_update_time = None
        self.last_loop_dt_s = 0.0
        self.last_vision_ms = 0.0
        self.last_capture_ms = 0.0
        self.last_update_ms = 0.0
        self.last_cycle_ms = 0.0
        self.last_search_mode = "full"
        self.last_search_pixels = 0
        self.last_search_full_fallback = False
        self.last_full_search_time = float("-inf")
        self.last_target_x = None
        self.last_target_update_time = None
        self.last_raw_landing_x = None
        self.last_target_snapped = False
        self.preview_pending_move = None
        self.preview_pending_since = 0.0
        self.last_window_low = None
        self.last_window_high = None
        self.last_time_to_catch = None
        self.last_ttc_reference_time = None
        self.last_physics_landing_x = None
        self.last_wall_reflections = 0
        self.last_prediction_source = "none"
        self.last_raycast_collisions = 0
        self.last_raycast_terminal_guard = False
        self.last_raycast_confidence = 0.0
        self.last_raycast_first_hit_s = None
        self.last_raycast_first_hit_kind = "none"
        self.last_board_mask_coverage = 0.0
        self._board_prediction_x = None
        self._board_prediction_time = None
        self._board_prediction_streak = 0
        self._board_prediction_history.clear()
        self.last_boot_fit_vx = 0.0
        self.last_boot_fit_vy = 0.0
        self.last_boot_fit_ay = 0.0
        self.landing_grace_active = False
        self.landing_grace_notified = False
        self.edge_hold = 0
        self.bounce_watch_until = 0.0
        self.bounce_anchor_x = None
        self.bounce_reacquired = False
        self.collision_watch_until = 0.0
        self.collision_anchor = None
        self.collision_reacquired = False
        self.collision_probe_pending = False
        self.collision_probe_time = 0.0
        self.collision_probe_candidates.clear()
        self.collision_hypotheses.clear()
        self.collision_recovery_track.clear()
        self.final_commit_until = 0.0
        self.final_commit_move = None
        self.planner_choice = "release"
        self.planner_score_left = 0.0
        self.planner_score_release = 0.0
        self.planner_score_right = 0.0
        self.planner_hold_seconds = 0.0
        self.planner_command_locked = False
        self.planner_lock_remaining_s = 0.0
        self.planner_release_locked = False
        self.planner_release_lock_remaining_s = 0.0
        self.control_velocity = 0.0
        self.control_stop_x = None
        self.control_low = None
        self.control_high = None
        self._reset_post_bounce_pursuit()

    def clear_tracking(self) -> None:
        self.clear_boot_tracking()
        self.cart_track.clear()
        self.cart_model_x = None
        self.cart_model_v = 0.0
        self.cart_model_time = None
        self.last_cart_observation = None
        self.last_decision = "idle"
        self.last_time_to_catch = None
        self.last_ttc_reference_time = None
        self.last_physics_landing_x = None
        self.last_wall_reflections = 0
        self.last_prediction_source = "none"
        self.last_raycast_collisions = 0
        self.last_raycast_terminal_guard = False
        self.last_raycast_confidence = 0.0
        self.last_raycast_first_hit_s = None
        self.last_raycast_first_hit_kind = "none"
        self.last_board_mask_coverage = 0.0
        self._board_prediction_x = None
        self._board_prediction_time = None
        self._board_prediction_streak = 0
        self._board_prediction_history.clear()
        self.last_boot_fit_vx = 0.0
        self.last_boot_fit_vy = 0.0
        self.last_boot_fit_ay = 0.0
        self.last_cart_time = None
        self.last_cart_sample_time = None
        self.last_boot_time = None
        self.last_vertical_speed = None
        self.last_target_x = None
        self.last_target_update_time = None
        self.last_raw_landing_x = None
        self.last_target_snapped = False
        self.preview_pending_move = None
        self.preview_pending_since = 0.0
        self.last_window_low = None
        self.last_window_high = None
        self.next_control_decision_time = 0.0
        self.landing_grace_active = False
        self.landing_grace_notified = False
        self.edge_hold = 0
        self.brake_pulse_until = 0.0
        self.brake_pulse_cooldown_until = 0.0
        self.track_mode = "await_launch"
        self.track_started = False
        self.bounce_watch_until = 0.0
        self.bounce_anchor_x = None
        self.bounce_reacquired = False
        self.collision_watch_until = 0.0
        self.collision_anchor = None
        self.collision_reacquired = False
        self.collision_probe_pending = False
        self.collision_probe_time = 0.0
        self.collision_probe_candidates.clear()
        self.collision_hypotheses.clear()
        self.collision_recovery_track.clear()
        self.final_commit_until = 0.0
        self.final_commit_move = None
        self.last_drive_key = None
        self.last_drive_command_time = 0.0
        self.last_candidate_x = None
        self.last_candidate_y = None
        self.last_candidate_score = 0.0
        self.last_candidate_stage = "none"
        self.last_association_gate = 0.0

    def _can_use_landing_grace(self, cart_x: Optional[float], now: float) -> bool:
        """Return true only for a fresh, confirmed downward approach near cart.

        The grace path intentionally uses the *last predicted target*, not a
        new visual guess. It exists only to bridge the final occlusion by the
        cart roof, never to steer blindly for a whole round.
        """
        if (
            not self.armed
            or cart_x is None
            or self.last_target_x is None
            or self.last_window_low is None
            or self.last_window_high is None
            or self.last_boot_time is None
            or self.last_vertical_speed is None
            or not self.track
        ):
            return False
        if now - self.last_boot_time > LANDING_GRACE_SECONDS:
            return False
        if self.last_vertical_speed <= DESCENDING_SPEED_PX_S:
            return False
        return self.track[-1][2] >= self.landing_grace_min_y

    def _transition_dark_metrics(self, frame: np.ndarray) -> Tuple[float, float]:
        """Return mean grayscale and bright-pixel ratio for the centre board.

        `frame` is already the compact playfield ROI. The title/header and
        side curtains are excluded, so the regular dark dungeon background does
        not look like the nearly black level-transition screen.
        """
        # Ignore the optional tracking strip behind the curtain.
        frame = frame[:, : self.field_right - self.field_left]
        h, w = frame.shape[:2]
        x0, x1 = int(w * 0.10), int(w * 0.90)
        y0, y1 = int(h * 0.08), int(h * 0.68)
        probe = frame[y0:y1, x0:x1]
        if probe.size == 0:
            return 255.0, 1.0
        gray = cv2.cvtColor(probe, cv2.COLOR_BGR2GRAY)
        return float(gray.mean()), float((gray > 25).mean())

    def _auto_level_start_worker(self, token: int, next_level: int) -> None:
        """Sleep outside the capture lock, then launch the next level once."""
        time.sleep(AUTO_LEVEL_DELAY_SECONDS)
        with self.lock:
            if (
                not self.running
                or not self.auto_level_pending
                or token != self.auto_level_token
                or self.level_number != next_level
            ):
                return
            self.auto_level_pending = False
        print(f"[bot] level {next_level}: transition delay complete -> auto F6")
        self.start_round(automatic=True)

    def _schedule_level_restart_locked(self, now: float) -> None:
        """Stop steering during a real black level transition and arm restart."""
        if not AUTO_LEVEL_START or self.auto_level_pending:
            return

        current = max(1, self.level_number)
        self.level_number = current + 1
        self.auto_level_pending = True
        self.auto_level_token += 1
        token = self.auto_level_token
        next_level = self.level_number

        # The fade contains moving particles/title text; it must never be
        # treated as a boot. Leave the trace open until the next start opens a
        # clearly named file for the new level.
        self.armed = False
        self.launch_token += 1
        self.launch_in_progress = False
        self.awaiting_boot_confirmation_until = None
        self.bootstrap_active = False
        self.bootstrap_deadline = 0.0
        self.vision_enabled_at = float("inf")
        self.release_move()
        self.clear_tracking()
        self.transition_seen = True

        print(
            f"[bot] level {current} transition detected -> "
            f"auto-start level {next_level} in {AUTO_LEVEL_DELAY_SECONDS:.1f}s"
        )
        threading.Thread(
            target=self._auto_level_start_worker,
            args=(token, next_level),
            daemon=True,
        ).start()

    def _update_transition_detector(self, frame: np.ndarray, now: float) -> bool:
        """Recognise the black in-between-level fade only after a real round."""
        if (
            not AUTO_LEVEL_START
            or not self.level_has_seen_boot
            or self.auto_level_pending
            or self.transition_seen
        ):
            self.transition_dark_since = None
            return False

        mean_gray, bright_ratio = self._transition_dark_metrics(frame)
        is_dark = (
            mean_gray <= TRANSITION_DARK_MEAN_MAX
            and bright_ratio <= TRANSITION_DARK_BRIGHT_FRACTION_MAX
        )
        if not is_dark:
            self.transition_dark_since = None
            return False

        if self.transition_dark_since is None:
            self.transition_dark_since = now
            return False

        if now - self.transition_dark_since < TRANSITION_DARK_MIN_SECONDS:
            return False

        self._schedule_level_restart_locked(now)
        return True

    def _service_board_map_worker(self) -> None:
        """Install a finished background map build without blocking control."""
        active = self._board_map_future
        if active is None:
            return
        future, generation = active
        if not future.done():
            return
        self._board_map_future = None
        try:
            snapshot = future.result()
        except Exception as exc:  # pragma: no cover - diagnostics only
            print(f"[bot] board-map worker failed: {exc}")
            return
        if generation != self._board_map_generation or snapshot is None:
            return
        self.board_raycast.apply_snapshot(snapshot)
        self.last_board_mask_coverage = self.board_raycast.coverage
        self.last_board_map_ms = snapshot.build_ms
        self.last_board_map_built = True
        self.last_geometry_rect_count = int(getattr(snapshot, "raw_rect_count", 0))
        if getattr(snapshot, "boot_local", None) is None:
            self.preflight_map_installed = True
        self._board_map_refresh_due = None

    def _request_board_map_refresh(
        self,
        frame: np.ndarray,
        *,
        boot_x: Optional[float],
        boot_y: Optional[float],
        now: float,
    ) -> None:
        """Queue at most one map build; control keeps using the last snapshot."""
        if self._board_map_future is not None:
            return
        generation = self._board_map_generation
        # The capture buffer is reused by mss on the next loop, so the worker
        # owns an explicit compact copy. This is far cheaper than pausing the
        # controller for HSV + rectangle decomposition in the collision frame.
        frame_copy = frame.copy()
        local_boot_x = None if boot_x is None else boot_x - self.field_left
        local_boot_y = None if boot_y is None else boot_y - self.boot_top
        future = self._board_map_executor.submit(
            self.board_raycast.build_snapshot,
            frame_copy,
            boot_x=local_boot_x,
            boot_y=local_boot_y,
            now=now,
        )
        self._board_map_future = (future, generation)

    def _request_preflight_board_map(self, frame: np.ndarray, now: float) -> None:
        """Capture one clean static map before the position prompt appears."""
        if (
            not PREFLIGHT_BOARD_MAP_ENABLED
            or self.preflight_map_requested
            or self.board_raycast.ready
            or self._board_map_future is not None
        ):
            return
        self._request_board_map_refresh(
            frame,
            boot_x=None,
            boot_y=None,
            now=now,
        )
        self.preflight_map_requested = self._board_map_future is not None

    def _maintain_board_map(self, frame: np.ndarray, boot: Detection, now: float) -> None:
        self._service_board_map_worker()
        needs_initial = not self.board_raycast.ready
        periodic = (
            self.board_raycast.ready
            and self.board_raycast._last_update_time is not None
            and now - self.board_raycast._last_update_time >= BOARD_MAP_PERIODIC_REFRESH_SECONDS
        )
        due = self._board_map_refresh_due is not None and now >= self._board_map_refresh_due
        if needs_initial or periodic or due:
            self._request_board_map_refresh(frame, boot_x=boot.x, boot_y=boot.y, now=now)
        self.last_board_mask_coverage = self.board_raycast.coverage

    def start_round(self, automatic: bool = False) -> None:
        """Start one round in the game's two-Space flow and arm first.

        First Space opens the position selector. The current/default position is
        intentionally kept (normally centre); after a short delay the second
        Space confirms it and launches the boot. The method returns immediately
        so the global keyboard hook is never blocked by the delay.
        """
        now = time.monotonic()
        with self.lock:
            if self.launch_in_progress or now < self.start_cooldown_until:
                print("[bot] start ignored: previous F6 sequence is still settling")
                return

            if automatic:
                if self.level_number <= 0:
                    self.level_number = 1
            else:
                # Manual F6 cancels a queued automatic restart (for example if
                # the user wants to intervene during a transition).
                if self.auto_level_pending:
                    self.auto_level_pending = False
                    self.auto_level_token += 1
                if self.level_number <= 0:
                    self.level_number = 1

            self.level_has_seen_boot = False
            self.transition_dark_since = None
            self.transition_seen = False

            # Arm before changing the game state. The vision loop still cannot
            # press arrows until it confirms a genuinely moving boot.
            self.armed = True
            self.awaiting_boot_confirmation_until = None
            self.bootstrap_active = True
            self.bootstrap_deadline = float("inf")
            # The game still shows animated orange prompt elements until Space
            # 2/2 takes effect. Never let those arm the steering loop.
            self.vision_enabled_at = float("inf")
            self.motion_reference = None
            self.motion_reference_time = None
            self.release_move()
            self.clear_tracking()
            self._open_trace()
            self.launch_in_progress = True
            self.launch_token += 1
            token = self.launch_token
            self.start_cooldown_until = now + START_COOLDOWN_SECONDS

        origin = "AUTO" if automatic else "START"
        print(
            f"[bot] {origin}: level {self.level_number} armed -> "
            "Space 1/2 (choose position) -> Space 2/2 (throw)"
        )
        threading.Thread(target=self._start_round_worker, args=(token,), daemon=True).start()

    def _start_round_worker(self, token: int) -> None:
        try:
            # Do not inject while F6 is still physically held by the user.
            time.sleep(START_INPUT_SETTLE_SECONDS)
            with self.lock:
                can_send_first = self.running and token == self.launch_token
            if not can_send_first:
                return

            print(f"[bot] sending Space 1/2 (held {SPACE_HOLD_SECONDS * 1000:.0f} ms)")
            self._press(THROW_KEY)  # Open “Choose position”.

            time.sleep(POSITION_CONFIRM_DELAY_SECONDS)
            with self.lock:
                should_confirm = self.running and token == self.launch_token
            if not should_confirm:
                return

            # Enable vision *before* the launch key goes down. `_press` holds
            # Space for a physical-style hold and the game starts the boot
            # during that hold; enabling only after `_press` returned discarded
            # the most valuable opening frames plus the former post-key delay.
            # The capture loop has
            # continuously primed `motion_reference` from the latest selector
            # frame, while the cart-centred bootstrap crop rejects unrelated UI.
            with self.lock:
                if token == self.launch_token:
                    vision_at = time.monotonic() + BOOT_VISION_ENABLE_DELAY_SECONDS
                    self.vision_enabled_at = vision_at
                    self.awaiting_boot_confirmation_until = vision_at + BOOT_CONFIRM_TIMEOUT_SECONDS
                    self.bootstrap_deadline = vision_at + BOOTSTRAP_TIMEOUT_SECONDS

            print(f"[bot] sending Space 2/2 (held {SPACE_HOLD_SECONDS * 1000:.0f} ms); vision is already live")
            self._press(THROW_KEY)  # Confirm current/default position and throw.
            print("[bot] Spaces sent; waiting for a real moving boot")
            threading.Thread(target=self._launch_rescue_worker, args=(token,), daemon=True).start()
        finally:
            with self.lock:
                if token == self.launch_token:
                    self.launch_in_progress = False

    def _launch_rescue_worker(self, token: int) -> None:
        """Retry only an unanswered two-Space launch sequence.

        This handles the observed case where Dota ignores both initial injected
        Space events.  A real bootstrap candidate cancels the worker before it
        can send an extra key during live play.
        """
        time.sleep(LAUNCH_RESCUE_FIRST_DELAY_SECONDS)
        for number in (3, 4):
            with self.lock:
                should_retry = (
                    self.running
                    and token == self.launch_token
                    and self.armed
                    and self.awaiting_boot_confirmation_until is not None
                    and not self.track_started
                )
            if not should_retry:
                return
            print(f"[bot] no launch seen yet -> rescue Space {number}/4 (held {SPACE_HOLD_SECONDS * 1000:.0f} ms)")
            self._press(THROW_KEY)
            if number == 3:
                time.sleep(LAUNCH_RESCUE_GAP_SECONDS)

    def toggle(self) -> None:
        with self.lock:
            self.armed = not self.armed
            self.awaiting_boot_confirmation_until = None
            self.bootstrap_active = False
            self.bootstrap_deadline = 0.0
            self.vision_enabled_at = time.monotonic()
            self.motion_reference = None
            self.motion_reference_time = None
            self.release_move()
            self.clear_tracking()
            if self.armed:
                print("[bot] ARMED — waiting for a moving boot; no key is held yet")
            else:
                print("[bot] DISARMED")

    def stop(self) -> None:
        with self.lock:
            self.running = False
            self.armed = False
            self.launch_token += 1  # cancels a pending delayed second Space
            self.launch_in_progress = False
            self.awaiting_boot_confirmation_until = None
            self.bootstrap_active = False
            self.bootstrap_deadline = 0.0
            self.vision_enabled_at = float("inf")
            self.release_move()
            self.clear_tracking()
            self._close_trace()
        self._board_map_executor.shutdown(wait=False, cancel_futures=True)
        print("[bot] stopped")

    @staticmethod
    def _orange_mask(bgr: np.ndarray) -> np.ndarray:
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        # Leather / warm gold pixels. This is never enough on its own because
        # bricks share the same colours; detect_boot pairs it with moving cyan.
        mask = cv2.inRange(hsv, (3, 55, 50), (29, 255, 255))
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=1)

    @staticmethod
    def _cyan_mask(bgr: np.ndarray) -> np.ndarray:
        """Return the bright cyan trail painted around the flying boot."""
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        return cv2.inRange(hsv, CYAN_HSV_LOW, CYAN_HSV_HIGH)

    @staticmethod
    def _orange_mask_from_hsv(hsv: np.ndarray) -> np.ndarray:
        mask = cv2.inRange(hsv, (3, 55, 50), (29, 255, 255))
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=1)

    @staticmethod
    def _cyan_mask_from_hsv(hsv: np.ndarray) -> np.ndarray:
        return cv2.inRange(hsv, CYAN_HSV_LOW, CYAN_HSV_HIGH)

    def _moving_mask(self, board: np.ndarray, now: float) -> Optional[np.ndarray]:
        """Return a full-board temporal motion mask from a stable full-board reference.

        The reference always has the same shape as the capture board.  v0.40
        may run HSV/contours only in a local search rectangle, but motion still
        comes from one coherent full-board frame pair so a same-frame full
        fallback sees exactly the same movement evidence.
        """
        if self.motion_reference is None or self.motion_reference.shape != board.shape:
            self.motion_reference = board.copy()
            self.motion_reference_time = now
            return None

        diff = cv2.absdiff(board, self.motion_reference)
        gray = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)
        _, motion = cv2.threshold(gray, MOTION_DIFF_THRESHOLD, 255, cv2.THRESH_BINARY)

        if self.motion_reference_time is None or now - self.motion_reference_time >= MOTION_REFERENCE_INTERVAL_SECONDS:
            self.motion_reference = board.copy()
            self.motion_reference_time = now
        return motion

    def _full_search_rect(self, board: np.ndarray) -> tuple[int, int, int, int]:
        """Return the permitted board rectangle for this tracker lifecycle."""
        normal_width = self.field_right - self.field_left
        width = self.capture_width if self.tracker is not None and self.tracker.has_active else normal_width
        width = min(width, board.shape[1])
        return (0, 0, width, min(self.boot_bottom - self.boot_top, board.shape[0]))

    def _bootstrap_search_rect(
        self,
        board: np.ndarray,
        cart_x: Optional[float],
    ) -> Optional[tuple[int, int, int, int]]:
        """Return the only area from which a new launch track may be acquired.

        The identity gate below already rejects first candidates above
        ``bootstrap_min_y`` or farther than ``bootstrap_max_x_from_cart``.
        Applying the same gate before HSV/contours is therefore a pure latency
        optimisation, not a new gameplay assumption. It remains active through
        the tracker's two-sample acquisition phase and is disabled only when a
        real body is emitted. Padding keeps complete rotating-sprite components
        inside the crop.
        """
        if (
            cart_x is None
            or self.tracker is None
            or not self.bootstrap_active
        ):
            return None
        full_x, full_y, full_w, full_h = self._full_search_rect(board)
        pad = BOOTSTRAP_SEARCH_PAD_REF_PX * self.x_scale
        centre_x = cart_x - self.field_left
        radius = self.bootstrap_max_x_from_cart + pad
        x0 = max(full_x, int(np.floor(centre_x - radius)))
        x1 = min(full_x + full_w, int(np.ceil(centre_x + radius)))
        y0 = max(full_y, int(np.floor(self.bootstrap_min_y - self.boot_top - pad)))
        y1 = full_y + full_h
        if x1 <= x0 or y1 <= y0:
            return None
        return (x0, y0, x1 - x0, y1 - y0)

    def _local_search_rect(self, board: np.ndarray, now: float) -> Optional[tuple[int, int, int, int]]:
        """Return a conservative tracker-centred rectangle, or ``None`` for full scan.

        A local scan is permitted only for an observed, stable, confident
        trajectory.  Ambiguity, a detector gap, a fresh segment or the periodic
        guard interval all deliberately force the old full-board path.
        """
        if not TRACK_LOCAL_SEARCH_ENABLED or self.tracker is None or not self.tracker.has_active:
            return None
        result = self.tracker_result
        if (
            result is None
            or result.mode != "tracking"
            or result.bridge_probe_pending
            or result.missed_frames != 0
            or result.segment_samples < TRACK_LOCAL_MIN_SEGMENT_SAMPLES
            or result.confidence < TRACK_LOCAL_MIN_CONFIDENCE
            or result.predicted_x is None
            or result.predicted_y is None
            or now - self.last_full_search_time >= TRACK_LOCAL_FULL_RESCAN_SECONDS
        ):
            return None

        full_x, full_y, full_w, full_h = self._full_search_rect(board)
        speed = float(np.hypot(result.predicted_vx, result.predicted_vy))
        radius = (
            TRACK_LOCAL_BASE_RADIUS_REF_PX * self.x_scale
            + speed * (TRACK_LOCAL_PREDICTION_SECONDS + max(0.0, self.last_loop_dt_s))
        )
        radius = float(np.clip(
            radius,
            TRACK_LOCAL_BASE_RADIUS_REF_PX * self.x_scale,
            TRACK_LOCAL_MAX_RADIUS_REF_PX * self.x_scale,
        ))
        pad = TRACK_LOCAL_EDGE_PAD_REF_PX * self.x_scale
        centre_x = float(result.predicted_x - self.field_left)
        centre_y = float(result.predicted_y - self.boot_top)
        x0 = max(full_x, int(np.floor(centre_x - radius - pad)))
        y0 = max(full_y, int(np.floor(centre_y - radius - pad)))
        x1 = min(full_x + full_w, int(np.ceil(centre_x + radius + pad)))
        y1 = min(full_y + full_h, int(np.ceil(centre_y + radius + pad)))
        if x1 <= x0 or y1 <= y0:
            return None
        # A nearly full rectangle has no CPU advantage and makes diagnostics
        # misleading, so call it a full scan instead.
        if (x1 - x0) * (y1 - y0) >= 0.86 * full_w * full_h:
            return None
        return (x0, y0, x1 - x0, y1 - y0)

    def _detect_candidates_in_rect(
        self,
        board: np.ndarray,
        motion_full: np.ndarray,
        rect: tuple[int, int, int, int],
    ) -> list[tuple[Detection, float]]:
        """Run the existing compact HSV/motion detector inside one board rect."""
        rx, ry, rw, rh = rect
        crop = board[ry:ry + rh, rx:rx + rw]
        motion = motion_full[ry:ry + rh, rx:rx + rw]
        motion = cv2.morphologyEx(
            motion,
            cv2.MORPH_CLOSE,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)),
            iterations=1,
        )
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        cyan = self._cyan_mask_from_hsv(hsv)
        brown = self._orange_mask_from_hsv(hsv)
        contours, _ = cv2.findContours(motion, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        min_cyan = max(3, round(CYAN_MIN_PIXELS_REF * self.area_scale))
        min_brown = max(35, round(BROWN_MIN_PIXELS_REF * self.area_scale))
        min_cyan_moving = max(3, round(CYAN_MOVING_MIN_REF * self.area_scale))
        min_brown_moving = max(35, round(BROWN_MOVING_MIN_REF * self.area_scale))
        min_short_side = max(10, round(BOOT_MIN_SHORT_SIDE_REF_PX * self.x_scale))
        max_side = round(BOOT_COMPONENT_MAX_REF_PX * self.x_scale)
        max_area = BOOT_COMPONENT_MAX_AREA_REF * self.area_scale
        visual_candidates: list[tuple[Detection, float]] = []

        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            area = float(cv2.contourArea(contour))
            if (
                w < 4 or h < 4
                or min(w, h) < min_short_side
                or w > max_side or h > max_side
                or area < 12 or area > max_area
            ):
                continue
            cyan_pixels = int(cv2.countNonZero(cyan[y:y + h, x:x + w]))
            brown_pixels = int(cv2.countNonZero(brown[y:y + h, x:x + w]))
            cyan_moving = int(cv2.countNonZero(cv2.bitwise_and(
                cyan[y:y + h, x:x + w], motion[y:y + h, x:x + w]
            )))
            brown_moving = int(cv2.countNonZero(cv2.bitwise_and(
                brown[y:y + h, x:x + w], motion[y:y + h, x:x + w]
            )))
            if (
                cyan_pixels < min_cyan or brown_pixels < min_brown
                or cyan_moving < min_cyan_moving
                or brown_moving < min_brown_moving
            ):
                continue
            score = (
                1.0 * brown_moving
                + 2.0 * cyan_moving
                + 0.12 * min(area, 1800.0 * self.area_scale)
            )
            visual_candidates.append((
                Detection(
                    self.field_left + rx + x + w / 2,
                    self.boot_top + ry + y + h / 2,
                    w,
                    h,
                    area,
                ),
                score,
            ))
        return visual_candidates

    @staticmethod
    def _candidate_score(c: Detection, dynamic_pixels: int) -> float:
        # Prefer a compact moving body.  The tiny area term resolves ties when a
        # rotating boot is split into two coloured pieces by a highlight.
        return dynamic_pixels * 10.0 + min(c.area, 900.0) + min(c.w, c.h) * 8.0

    @staticmethod
    def _format_candidate_summary(
        candidates: list[tuple[Detection, float]],
        ref: Optional[tuple[float, float]] = None,
        limit: int = 8,
    ) -> str:
        if not candidates:
            return ""
        parts = []
        for candidate, score in sorted(candidates, key=lambda item: item[1], reverse=True)[:limit]:
            if ref is None:
                parts.append(f"{candidate.x:.0f}:{candidate.y:.0f}:{score:.0f}")
            else:
                distance = float(np.hypot(candidate.x - ref[0], candidate.y - ref[1]))
                parts.append(f"{candidate.x:.0f}:{candidate.y:.0f}:{score:.0f}:{distance:.0f}")
        return "|".join(parts)

    def _mark_selected_candidate(
        self,
        candidate: Detection,
        score: float,
        distance: Optional[float] = None,
    ) -> None:
        self.last_candidate_x = candidate.x
        self.last_candidate_y = candidate.y
        self.selected_candidate_score = score
        self.selected_candidate_distance = distance

    def _collision_watch_reason_for_gap(self, now: float) -> Optional[str]:
        """Return why a just-missed tracking sample needs collision recovery.

        A generic detector gap is only enough after ``MOTION_MISS_GRACE_SECONDS``.
        A fast upward boot is different: it is exactly the state in which an upper
        brick can hide or reverse the sprite between two captures. Opening the
        local watch immediately prevents the next score flash from being scored as
        an ordinary forward sample.
        """
        if (
            not self.track
            or self.track_mode != "tracking"
            or self.last_boot_time is None
        ):
            return None
        pt, _px, py = self.track[-1]
        _vx, vy = self.velocity()
        if (
            py < self.landing_grace_min_y
            and vy <= -self.collision_suspect_ascent_speed
        ):
            return "motion_gap_ascent"
        if now - self.last_boot_time >= MOTION_MISS_GRACE_SECONDS:
            return "motion_gap"
        return None

    def _begin_collision_watch(self, now: float, stage: str) -> bool:
        """Start one bounded local recovery window from the last trusted boot."""
        if not self.track:
            return False
        if (
            self.track_mode == "collision_watch"
            and self.collision_anchor is not None
            and now <= self.collision_watch_until
        ):
            return True
        pt, px, py = self.track[-1]
        vx, vy = self.velocity()
        self.track_mode = "collision_watch"
        self.collision_watch_until = now + self.collision_watch_seconds
        self.collision_anchor = (pt, px, py, vx, vy)
        self.collision_reacquired = False
        self.collision_probe_pending = False
        self.collision_probe_time = 0.0
        self.collision_probe_candidates.clear()
        self.collision_hypotheses.clear()
        self.collision_recovery_track.clear()
        self.last_candidate_stage = stage
        return True

    def _select_collision_reacquire_candidate(
        self,
        candidates: list[tuple[Detection, float, float]],
        now: float,
    ) -> Optional[tuple[Detection, float, float]]:
        """Confirm a local post-impact path instead of trusting one bright blob.

        Two tiny hypotheses are enough for this minigame:
        - ``continuation``: the boot was merely missed and is still moving up;
        - ``rebound``: the boot struck a brick and is now below the last trusted
          body position.

        A rebound wins after two coherent observations. An upward continuation
        needs three and is deferred while even one fresh rebound hypothesis is
        present. This is what distinguishes the L5 boot from the score burst:
        the burst can look upward-consistent briefly, but the real boot soon
        creates and then extends the downward branch.
        """
        if not candidates or self.collision_anchor is None:
            return None

        _anchor_t, _anchor_x, anchor_y, _anchor_vx, _anchor_vy = self.collision_anchor
        max_gap = COLLISION_HYPOTHESIS_MAX_GAP_SECONDS
        fresh = [
            hypothesis
            for hypothesis in self.collision_hypotheses
            if now - hypothesis.last_time <= max_gap
        ]
        proposed: list[CollisionHypothesis] = list(fresh)

        def direction_for(candidate: Detection) -> str:
            return (
                "rebound"
                if candidate.y >= anchor_y + self.collision_rebound_min_drop
                else "continuation"
            )

        # Every current local candidate can start a new branch. This matters
        # when the real rebound becomes visible only after a score effect has
        # already occupied the first probe frame.
        for candidate, score, anchor_distance in candidates:
            proposed.append(CollisionHypothesis(
                detection=candidate,
                latest_score=score,
                anchor_distance=anchor_distance,
                direction=direction_for(candidate),
                samples=1,
                score_sum=score,
                last_time=now,
                points=((now, candidate.x, candidate.y),),
            ))

        # Extend coherent branches. A candidate may be compared with several
        # small hypotheses; deduplication below keeps only the strongest path.
        for hypothesis in fresh:
            step_dt = max(0.0, now - hypothesis.last_time)
            step_gate = min(
                self.collision_reacquire_max,
                self.collision_reacquire_base + self.collision_reacquire_max_speed * step_dt,
            )
            for candidate, score, anchor_distance in candidates:
                if direction_for(candidate) != hypothesis.direction:
                    continue
                step_distance = float(np.hypot(
                    candidate.x - hypothesis.detection.x,
                    candidate.y - hypothesis.detection.y,
                ))
                if step_distance > step_gate:
                    continue
                proposed.append(CollisionHypothesis(
                    detection=candidate,
                    latest_score=score,
                    anchor_distance=anchor_distance,
                    direction=hypothesis.direction,
                    samples=hypothesis.samples + 1,
                    score_sum=hypothesis.score_sum + score,
                    last_time=now,
                    points=hypothesis.points + ((now, candidate.x, candidate.y),),
                ))

        # Keep a compact and non-duplicated hypothesis set. More samples dominate
        # raw colour score so a stable boot path beats a single bright particle.
        proposed.sort(
            key=lambda item: (item.samples, item.score_sum, -item.anchor_distance),
            reverse=True,
        )
        retained: list[CollisionHypothesis] = []
        for hypothesis in proposed:
            duplicate = any(
                existing.direction == hypothesis.direction
                and existing.samples == hypothesis.samples
                and abs(existing.detection.x - hypothesis.detection.x) < 1.0
                and abs(existing.detection.y - hypothesis.detection.y) < 1.0
                for existing in retained
            )
            if not duplicate:
                retained.append(hypothesis)
            if len(retained) >= COLLISION_HYPOTHESIS_MAX_COUNT:
                break
        self.collision_hypotheses = retained
        self.collision_probe_pending = bool(retained)
        self.collision_probe_time = now
        self.collision_probe_candidates = [
            (hypothesis.detection.x, hypothesis.detection.y, hypothesis.latest_score)
            for hypothesis in retained
        ]

        rebound = [
            hypothesis for hypothesis in retained
            if hypothesis.direction == "rebound"
            and hypothesis.samples >= COLLISION_REBOUND_CONFIRM_SAMPLES
        ]
        if rebound:
            best = max(
                rebound,
                key=lambda item: (item.samples, item.score_sum, -item.anchor_distance),
            )
            self.collision_recovery_track = list(best.points)
            return best.detection, best.latest_score, best.anchor_distance

        fresh_rebound_exists = any(
            hypothesis.direction == "rebound"
            and now - hypothesis.last_time <= max_gap
            for hypothesis in retained
        )
        continuation = [
            hypothesis for hypothesis in retained
            if hypothesis.direction == "continuation"
            and hypothesis.samples >= COLLISION_CONTINUATION_CONFIRM_SAMPLES
        ]
        if continuation and not fresh_rebound_exists:
            best = max(
                continuation,
                key=lambda item: (item.samples, item.score_sum, -item.anchor_distance),
            )
            self.collision_recovery_track = list(best.points)
            return best.detection, best.latest_score, best.anchor_distance
        return None


    def _cancel_midflight_reacquire(self, *, reset_tracker: bool = False) -> None:
        """Close the bounded identity-recovery window.

        ``reset_tracker`` is used only when an unconfirmed mid-flight seed has
        outlived the window.  A successfully emitted track cancels the mode
        without touching the tracker.
        """
        was_active = self.midflight_reacquire_anchor is not None
        self.midflight_reacquire_until = 0.0
        self.midflight_reacquire_started_at = 0.0
        self.midflight_reacquire_anchor = None
        if reset_tracker and was_active and self.tracker is not None:
            self.tracker.reset()

    def _midflight_reacquire_is_active(self, now: float) -> bool:
        return (
            self.midflight_reacquire_anchor is not None
            and now <= self.midflight_reacquire_until
        )

    def _begin_midflight_reacquire(
        self, now: float, previous_result: Optional[TrackerResult]
    ) -> bool:
        """Arm identity-only recovery after an established airborne loss.

        This deliberately excludes startup, stale anchors and the cart-roof
        band.  It does not emit a boot or preserve a landing estimate; it only
        changes which candidates may seed the generic tracker.
        """
        anchor = self.last_identity_observation
        if (
            self.midflight_reacquire_anchor is not None
            or not self.armed
            or self.bootstrap_active
            or not self.level_has_seen_boot
            or self.auto_level_pending
            or anchor is None
            or previous_result is None
            or not previous_result.active
            or previous_result.segment_samples < MIDFLIGHT_REACQUIRE_MIN_PRIOR_SEGMENT_SAMPLES
        ):
            return False
        anchor_t, anchor_x, anchor_y = anchor
        age = now - anchor_t
        if age < 0.0 or age > MIDFLIGHT_REACQUIRE_MAX_ANCHOR_AGE_SECONDS:
            return False
        if anchor_y >= self.catch_y - self.midflight_reacquire_roof_exclusion:
            return False

        self.midflight_reacquire_anchor = (anchor_t, anchor_x, anchor_y)
        self.midflight_reacquire_started_at = now
        self.midflight_reacquire_until = now + MIDFLIGHT_REACQUIRE_WINDOW_SECONDS
        self._mark_control_track_gap(now, "midflight_identity_loss")
        return True

    def _midflight_acquisition_candidates(
        self, candidates: list[TrackCandidate], now: float
    ) -> list[TrackCandidate]:
        """Return high-quality candidates reachable from the last body."""
        anchor = self.midflight_reacquire_anchor
        if anchor is None or now > self.midflight_reacquire_until:
            return []
        anchor_t, anchor_x, anchor_y = anchor
        elapsed = max(0.0, now - anchor_t)
        radius = min(
            self.midflight_reacquire_max,
            self.midflight_reacquire_base + self.midflight_reacquire_expansion * elapsed,
        )
        accepted: list[TrackCandidate] = []
        for candidate in candidates:
            if candidate.quality < MIDFLIGHT_REACQUIRE_MIN_SCORE:
                continue
            if hypot(candidate.x - anchor_x, candidate.y - anchor_y) > radius:
                continue
            accepted.append(candidate)
        return accepted

    def _expire_midflight_reacquire(self, now: float) -> None:
        if (
            self.midflight_reacquire_anchor is not None
            and now > self.midflight_reacquire_until
        ):
            self._cancel_midflight_reacquire(reset_tracker=True)

    def detect_boot(
        self, frame: np.ndarray, now: float, cart_x: Optional[float]
    ) -> Optional[Detection]:
        """Detect compact boot candidates, then associate them in the tracker.

        This retains v0.31's detector and identity logic.  The only v0.40
        change is where HSV/contours are evaluated: a confident normal segment
        gets a predicted local rectangle; all uncertain situations use the full
        board, and an empty local result triggers a full safety fallback in the
        same captured frame.
        """
        if self.tracker is None:
            return None

        self._expire_midflight_reacquire(now)
        tracker_was_active = self.tracker.has_active
        previous_tracker_result = self.tracker.last_result

        vision_started = time.perf_counter()
        board_height = min(self.boot_bottom - self.boot_top, frame.shape[0])
        board = frame[:board_height, : min(self.capture_width, frame.shape[1])]
        motion_full = self._moving_mask(board, now)

        self.last_candidate_count = 0
        self.last_gated_candidate_count = 0
        self.last_candidate_x = None
        self.last_candidate_y = None
        self.last_candidate_score = 0.0
        self.last_candidate_stage = "detector"
        self.last_association_gate = 0.0
        self.association_kind = "multi_hypothesis"
        self.association_ref_x = None
        self.association_ref_y = None
        self.association_expected_x = None
        self.association_expected_y = None
        self.selected_candidate_score = 0.0
        self.selected_candidate_distance = None
        self.candidate_summary = ""
        self.gated_summary = ""
        self.bounce_reacquired = False
        self.collision_reacquired = False
        self.collision_probe_pending = False
        self.last_search_full_fallback = False

        if motion_full is None:
            self.last_search_mode = "warmup"
            self.last_search_pixels = int(board.shape[0] * board.shape[1])
            result = self.tracker.update([], now, acquisition_candidates=[])
            self.tracker_result = result
            self.track_mode = result.mode if result.active else "await_launch"
            self.track_started = result.active
            self.last_vision_ms = (time.perf_counter() - vision_started) * 1000.0
            return None

        full_rect = self._full_search_rect(board)
        bootstrap_rect = self._bootstrap_search_rect(board, cart_x)
        local_rect = None if bootstrap_rect is not None else self._local_search_rect(board, now)
        if bootstrap_rect is not None:
            search_rect = bootstrap_rect
            visual_candidates = self._detect_candidates_in_rect(board, motion_full, search_rect)
            self.last_search_mode = "bootstrap"
            self.last_search_pixels = search_rect[2] * search_rect[3]
        elif local_rect is None:
            search_rect = full_rect
            visual_candidates = self._detect_candidates_in_rect(board, motion_full, search_rect)
            self.last_search_mode = "full"
            self.last_search_pixels = search_rect[2] * search_rect[3]
            self.last_full_search_time = now
        else:
            search_rect = local_rect
            visual_candidates = self._detect_candidates_in_rect(board, motion_full, search_rect)
            self.last_search_mode = "local"
            self.last_search_pixels = search_rect[2] * search_rect[3]
            # Safety contract: an unexpected disappearance costs one full HSV
            # scan but cannot become a detector loss merely because it happened
            # outside the fast local box.
            if not visual_candidates:
                visual_candidates = self._detect_candidates_in_rect(board, motion_full, full_rect)
                self.last_search_mode = "local+full"
                self.last_search_pixels += full_rect[2] * full_rect[3]
                self.last_search_full_fallback = True
                self.last_full_search_time = now

        self.last_candidate_count = len(visual_candidates)
        self.candidate_summary = self._format_candidate_summary(visual_candidates)
        if visual_candidates:
            raw_candidate, raw_score = max(visual_candidates, key=lambda item: item[1])
            self.last_candidate_x = raw_candidate.x
            self.last_candidate_y = raw_candidate.y
            self.last_candidate_score = raw_score

        candidates = [
            TrackCandidate(detection.x, detection.y, score, payload=detection)
            for detection, score in visual_candidates
        ]
        acquisition: list[TrackCandidate] = []
        if not self.tracker.has_active:
            if self._midflight_reacquire_is_active(now):
                acquisition = self._midflight_acquisition_candidates(candidates, now)
                self.association_kind = "midflight_reacquire"
                assert self.midflight_reacquire_anchor is not None
                _anchor_t, anchor_x, anchor_y = self.midflight_reacquire_anchor
                self.association_ref_x = anchor_x
                self.association_ref_y = anchor_y
                self.gated_summary = self._format_candidate_summary(
                    [(candidate.payload, candidate.quality) for candidate in acquisition],
                    (anchor_x, anchor_y),
                )
            elif cart_x is not None:
                acquisition = [
                    candidate for candidate in candidates
                    if candidate.y >= self.bootstrap_min_y
                    and abs(candidate.x - cart_x) <= self.bootstrap_max_x_from_cart
                ]
                self.association_kind = "launch_corridor"
                self.association_ref_x = cart_x
                self.association_ref_y = self.catch_y
                self.gated_summary = self._format_candidate_summary(
                    [(candidate.payload, candidate.quality) for candidate in acquisition],
                    (cart_x, self.catch_y),
                )
        else:
            if self._midflight_reacquire_is_active(now):
                self.association_kind = "midflight_reacquire"
                assert self.midflight_reacquire_anchor is not None
                _anchor_t, anchor_x, anchor_y = self.midflight_reacquire_anchor
                self.association_ref_x = anchor_x
                self.association_ref_y = anchor_y
            self.gated_summary = self.candidate_summary

        result = self.tracker.update(
            candidates,
            now,
            acquisition_candidates=acquisition if not self.tracker.has_active else None,
        )

        # A beam can be exhausted on the same frame that the detector finds the
        # correct post-collision boot.  Re-seed once in that captured frame so
        # the next two coherent observations can confirm it; do not waste a UI
        # frame by waiting for the normal launch corridor on the next tick.
        if (
            result.mode == "lost"
            and tracker_was_active
            and self._begin_midflight_reacquire(now, previous_tracker_result)
        ):
            acquisition = self._midflight_acquisition_candidates(candidates, now)
            self.tracker.reset()
            result = self.tracker.update(
                candidates, now, acquisition_candidates=acquisition
            )
            self.association_kind = "midflight_reacquire"
            assert self.midflight_reacquire_anchor is not None
            _anchor_t, anchor_x, anchor_y = self.midflight_reacquire_anchor
            self.association_ref_x = anchor_x
            self.association_ref_y = anchor_y
            self.gated_summary = self._format_candidate_summary(
                [(candidate.payload, candidate.quality) for candidate in acquisition],
                (anchor_x, anchor_y),
            )
        self.tracker_result = result
        self.track_started = result.active
        self.track_mode = result.mode if result.active else "await_launch"
        self.last_gated_candidate_count = result.gated_count if self.tracker.has_active else len(acquisition)
        self.last_association_gate = result.association_gate
        self.selected_candidate_distance = result.selected_distance
        self.collision_probe_pending = result.mode in {"ambiguous_recovery", "bridge_probe"}
        self.last_candidate_stage = result.mode

        if result.candidate is None or not isinstance(result.candidate.payload, Detection):
            self.last_vision_ms = (time.perf_counter() - vision_started) * 1000.0
            return None

        chosen: Detection = result.candidate.payload
        if self._midflight_reacquire_is_active(now):
            self._cancel_midflight_reacquire()
        # The restricted launch corridor is only an acquisition optimisation.
        # Once a real body is emitted, every later recovery must regain the
        # normal full/local tracker search and may occur anywhere on the board.
        self.bootstrap_active = False
        self.selected_candidate_score = result.candidate.quality
        self._mark_selected_candidate(chosen, result.candidate.quality, result.selected_distance)
        self.last_vision_ms = (time.perf_counter() - vision_started) * 1000.0
        return chosen

    def detect_boot_static_preview(self, frame: np.ndarray) -> Optional[Detection]:
        """Best-effort one-screenshot preview used only by --test-image.

        Live play intentionally requires temporal motion.  For a saved frame we
        cannot know what changed, so use the warm-colour compact-sprite heuristic
        solely to draw a calibration preview. It must never be used by the live
        steering loop.
        """
        crop = frame[self.boot_top:self.boot_bottom, self.boot_inner_left:self.boot_inner_right]
        orange = self._orange_mask(crop)
        contours, _ = cv2.findContours(orange, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        candidates: list[Detection] = []
        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            area = float(cv2.contourArea(contour))
            aspect = w / max(h, 1)
            if not (7 <= w <= 90 and 7 <= h <= 90 and 28 <= area <= 2600):
                continue
            if not (0.20 <= aspect <= 4.50):
                continue
            candidates.append(
                Detection(self.boot_inner_left + x + w / 2, self.boot_top + y + h / 2, w, h, area)
            )
        if not candidates:
            return None
        return max(candidates, key=lambda c: c.area + min(c.w, c.h) * 8.0)

    def detect_cart_x(self, frame: np.ndarray) -> Optional[float]:
        # `frame` is the compact ROI beginning at (field_left, boot_top).
        y0 = self.cart_top - self.boot_top
        y1 = self.cart_bottom - self.boot_top
        crop = frame[y0:y1, : self.field_right - self.field_left]
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        red_a = cv2.inRange(hsv, (0, 125, 90), (12, 255, 255))
        red_b = cv2.inRange(hsv, (168, 125, 90), (180, 255, 255))
        mask = red_a | red_b

        ys, xs = np.where(mask > 0)
        if len(xs) < 120:
            return None
        return float(self.field_left + np.median(xs))

    def _control_track_span_s(self) -> float:
        if len(self.track) < 2:
            return 0.0
        return max(0.0, self.track[-1][0] - self.track[0][0])

    def _reset_control_track(self, reason: str) -> None:
        self.track.clear()
        self.control_track_break_pending = False
        self.control_track_break_time = None
        self.control_track_reset_reason = reason
        self.control_track_last_visible_time = None
        self.control_track_segment_id = None
        self.control_track_bridged_gap = False
        # A landing corridor fitted to a previous arc is unsafe after a
        # discontinuity. Do not continue steering from it while reacquiring.
        self.last_time_to_catch = None
        self.last_ttc_reference_time = None
        self.last_target_x = None
        self.last_target_update_time = None
        self.last_raw_landing_x = None
        self.last_window_low = None
        self.last_window_high = None
        self.last_physics_landing_x = None
        self.last_wall_reflections = 0
        self.last_prediction_source = "reacquire"

    def _mark_control_track_gap(self, now: float, reason: str) -> None:
        if not self.track:
            return
        if self.control_track_break_pending:
            return
        self.control_track_break_pending = True
        self.control_track_break_time = now
        self.control_track_reset_reason = reason

    def _can_bridge_control_track(
        self,
        boot: Detection,
        result: Optional[TrackerResult],
        now: float,
    ) -> bool:
        """Return true only when tracker evidence restores the same arc.

        This keeps a real short occlusion from costing three new observations,
        while still refusing to bridge across a segment change or a teleporting
        recovery branch.
        """
        if (
            not self.control_track_break_pending
            or not self.track
            or result is None
            or result.segment_changed
            or result.segment_id != self.control_track_segment_id
            or result.mode not in ("tracking", "recovered")
        ):
            return False
        last_t, last_x, last_y = self.track[-1]
        gap = now - last_t
        if gap <= 0.0 or gap > CONTROL_TRACK_MAX_BRIDGE_GAP_SECONDS:
            return False
        speed = hypot(boot.x - last_x, boot.y - last_y) / gap
        max_speed = CONTROL_TRACK_MAX_BRIDGE_SPEED_REF_PX_S * self.x_scale
        return speed <= max_speed

    def _ingest_control_observation(
        self,
        boot: Detection,
        result: Optional[TrackerResult],
        now: float,
    ) -> None:
        """Append only emitted observations belonging to one continuous arc.

        `result.history` is intentionally not copied here. It represents the
        tracker hypothesis tree and may contain older or bridge samples whose
        only purpose is identity association. The cart controller must fit only
        real emitted bodies sampled without a material gap.
        """
        reason: Optional[str] = None
        bridge = self._can_bridge_control_track(boot, result, now)
        if result is not None and result.segment_changed:
            reason = f"segment_{result.transition_reason}"
        elif self.control_track_break_pending and not bridge:
            reason = self.control_track_reset_reason or "visual_gap"
        elif (
            not bridge
            and self.track
            and now - self.track[-1][0] > CONTROL_TRACK_MAX_CONTINUITY_GAP_SECONDS
        ):
            reason = "emit_gap"

        if reason is not None:
            self._reset_control_track(reason)

        if self.track and now <= self.track[-1][0]:
            return

        self.track.append((now, boot.x, boot.y))
        self.control_track_last_visible_time = now
        self.control_track_segment_id = None if result is None else result.segment_id
        self.control_track_bridged_gap = bridge
        self.control_track_break_pending = False
        self.control_track_break_time = None
        if bridge:
            self.control_track_reset_reason = "tracker_same_segment_bridge"
        elif len(self.track) == 1 and self.control_track_reset_reason == "initial":
            self.control_track_reset_reason = "acquire"

    def _hold_command_during_reacquire(self, now: float) -> bool:
        """Keep a physically meaningful command briefly while control re-arms.

        This avoids a D→release→A triplet when vision needs a couple of clean
        samples after a genuine or ambiguous gap. The hold is bounded; after it
        expires the bot releases instead of steering blindly.
        """
        if self.current_move is None:
            return False
        # A preview key is based on a short, upward-flight projection rather
        # than a validated time-to-roof.  Holding it across an occlusion or a
        # rebound turns one uncertain estimate into a long blind drive.  Real
        # terminal/intercept commands retain the old bounded handoff instead.
        if self.control_regime == "preview":
            return False
        break_time = self.control_track_break_time
        if break_time is None:
            break_time = self.last_move_change_time
        remaining = CONTROL_REACQUIRE_HOLD_SECONDS - max(0.0, now - break_time)
        if remaining > 0.0:
            self.input_hold_blocked = True
            self.input_hold_remaining_s = remaining
            self.last_decision = "reacquire_hold_" + self.current_move
            self.planner_choice = self.current_move
            return True
        return False

    def boot_motion_model(self) -> Tuple[float, float, float]:
        """Fit x(t) linearly and y(t) quadratically over the recent track.

        The previous controller treated vertical speed as constant. The boot
        visibly accelerates downward, so that systematically under/over-shot
        the remaining time. A local quadratic is used only within one clean
        flight arc; bounces naturally reset the sign and therefore the fit.
        """
        # A normal flight still waits for three samples before it is allowed to
        # steer. A collision recovery is different: its two samples were already
        # verified as one coherent local branch, so they are enough to estimate
        # the outgoing direction on the first recovered frame.
        if len(self.track) < 2:
            return 0.0, 0.0, 0.0
        samples = list(self.track)[-10:]
        latest_t = samples[-1][0]
        ts = np.asarray([t - latest_t for t, _, _ in samples], dtype=np.float64)
        xs = np.asarray([x for _, x, _ in samples], dtype=np.float64)
        ys = np.asarray([y for _, _, y in samples], dtype=np.float64)
        try:
            if len(samples) >= 5 and float(np.ptp(ts)) >= 0.050:
                xcoef = np.polyfit(ts, xs, 1)
                ycoef = np.polyfit(ts, ys, 2)
                vx = float(xcoef[0])
                vy = float(ycoef[1])
                ay = float(2.0 * ycoef[0])
            else:
                dt = max(samples[-1][0] - samples[0][0], 1e-3)
                vx = float((samples[-1][1] - samples[0][1]) / dt)
                vy = float((samples[-1][2] - samples[0][2]) / dt)
                ay = 0.0
        except np.linalg.LinAlgError:
            return 0.0, 0.0, 0.0
        # Detector contour edges can jitter by a few pixels. Implausible fits
        # are treated as a linear local estimate instead of steering violently.
        if abs(vx) > 2600 * self.x_scale:
            vx = 0.0
        if abs(vy) > 4000 * self.x_scale:
            vy = 0.0
        if abs(ay) > 40000 * self.x_scale:
            ay = 0.0
        return vx, vy, ay

    def velocity(self) -> Tuple[float, float]:
        vx, vy, _ = self.boot_motion_model()
        return vx, vy

    def has_confirmed_motion(self) -> bool:
        # A two-point velocity immediately after a gap can join an old arc to a
        # false recovery branch. Require a short contiguous emitted segment
        # before it receives authority over A/D.
        if len(self.track) < CONTROL_TRACK_MIN_SAMPLES:
            return False
        if self._control_track_span_s() < CONTROL_TRACK_MIN_SPAN_SECONDS:
            return False
        xs = [x for _, x, _ in self.track]
        ys = [y for _, _, y in self.track]
        span = max(max(xs) - min(xs), max(ys) - min(ys))
        vx, vy = self.velocity()
        return span >= MIN_TRACK_SPAN_PX and max(abs(vx), abs(vy)) >= MIN_TRACK_SPEED_PX_S

    def _smooth_target(self, raw_target: float, alpha: float, now: float) -> float:
        if self.last_target_x is None:
            self.last_target_x = raw_target
            self.last_target_update_time = now
            return raw_target

        # Never move the desired landing point on every capture frame. This
        # keeps a small visual wobble from turning into left/right key spam.
        if (
            self.last_target_update_time is not None
            and now - self.last_target_update_time < TARGET_REPLAN_INTERVAL_SECONDS
        ):
            return self.last_target_x

        delta = raw_target - self.last_target_x
        if abs(delta) <= TARGET_REPLAN_DEAD_BAND_PX * self.x_scale:
            step = alpha * delta
        else:
            step_limit = TARGET_REPLAN_MAX_STEP_PX * self.x_scale
            step = float(np.clip(delta, -step_limit, step_limit))
        self.last_target_x += step
        self.last_target_update_time = now
        return self.last_target_x

    def _advance_cached_ttc(self, now: float) -> Optional[float]:
        """Advance a visually fitted contact countdown exactly once per real time.

        The tracker can briefly lose the boot under a brick or the cart roof.
        During that period there is no new fit, but the old countdown must still
        age.  Storing the timestamp separately avoids both old failure modes:
        freezing forever in roof occlusion and subtracting cumulative
        `occlusion_age` repeatedly.
        """
        if self.last_time_to_catch is None or self.last_ttc_reference_time is None:
            return self.last_time_to_catch
        elapsed = max(0.0, now - self.last_ttc_reference_time)
        if elapsed > 0.0:
            self.last_time_to_catch = max(0.0, self.last_time_to_catch - elapsed)
            self.last_ttc_reference_time = now
        return self.last_time_to_catch

    def _reflect_endpoint_through_boot_walls(
        self,
        *,
        start_x: float,
        endpoint_x: float,
        boot_y: float,
    ) -> tuple[float, int]:
        """Fold an impossible direct endpoint through the visible side walls.

        This is intentionally only a lower-board model.  Above
        `wall_reflection_min_y`, an unseen brick could still intercept the
        path, so the vision/tracker result remains the source of truth.
        """
        if (
            not WALL_REFLECTION_PREDICTION_ENABLED
            or boot_y < self.wall_reflection_min_y
            or self.boot_wall_right <= self.boot_wall_left + 1.0
        ):
            return endpoint_x, 0

        left = float(self.boot_wall_left)
        right = float(self.boot_wall_right)
        span = right - left
        if left <= endpoint_x <= right:
            return endpoint_x, 0

        # Unfolded coordinate: every span crosses a wall; folding an interval of
        # length 2*span produces the standard specular reflection.
        phase = float(np.mod(endpoint_x - left, 2.0 * span))
        reflected = left + phase if phase <= span else left + 2.0 * span - phase

        start_cell = int(np.floor((start_x - left) / span))
        end_cell = int(np.floor((endpoint_x - left) / span))
        bounces = min(WALL_REFLECTION_MAX_BOUNCES, abs(end_cell - start_cell))
        if bounces <= 0:
            return endpoint_x, 0
        return float(reflected), int(bounces)

    def _clear_board_prediction_plan(self) -> None:
        self._board_prediction_x = None
        self._board_prediction_time = None
        self._board_prediction_streak = 0
        self._board_prediction_history.clear()

    def _board_raycast_prediction(
        self,
        boot: Detection,
        vx: float,
        vy: float,
        now: float,
    ) -> Optional[tuple[float, float]]:
        """Return a robust collision-aware roof crossing, or ``None``.

        The same visible route can shift by several dozen pixels when the boot
        contour rotates or a just-hit brick is fading out.  Requiring two
        *pixel-identical* endpoints would recreate the old delay.  Instead the
        short history is reduced by a median, while only rejecting genuinely
        contradictory routes (for example left catch vs right catch after a
        new deflection).  A real tracker segment change clears this history.
        """
        self.last_raycast_collisions = 0
        self.last_raycast_confidence = 0.0
        self.last_raycast_first_hit_s = None
        self.last_raycast_first_hit_kind = "none"
        self.last_board_mask_coverage = self.board_raycast.coverage

        if not BOARD_RAYCAST_ENABLED:
            self._clear_board_prediction_plan()
            return None

        prediction = self.board_raycast.predict(
            x=boot.x - self.field_left,
            y=boot.y - self.boot_top,
            vx=vx,
            vy=vy,
            max_time=BOARD_RAYCAST_MAX_SECONDS,
            now=now,
        )
        if prediction is None or (
            prediction.confidence < BOARD_RAYCAST_MIN_CONFIDENCE
            or prediction.collisions < 1
            or not (0.0 < prediction.seconds < PREDICTION_MAX_SECONDS)
        ):
            # A map plan is valid only for the visual state that produced it.
            # Replaying its endpoint on a *new visible boot sample* is unsafe:
            # a real rebound can turn the former future route into a late,
            # completely wrong catch target.  Missing-map frames therefore use
            # the local direct model below.  The cached plan remains diagnostics
            # only and is never an active control fallback.
            self._clear_board_prediction_plan()
            return None

        self.last_raycast_collisions = prediction.collisions
        self.last_raycast_confidence = prediction.confidence
        if prediction.first_event is not None:
            self.last_raycast_first_hit_s = prediction.first_event.t
            self.last_raycast_first_hit_kind = prediction.first_event.kind

        landing_x = self.field_left + prediction.landing_x - self.angle_sign * ANGLE_OFFSET_PX
        # Only retain mutually recent predictions.  Older geometry could refer
        # to a brick destroyed by the current boot.
        while self._board_prediction_history and now - self._board_prediction_history[0][0] > BOARD_RAYCAST_STABILITY_WINDOW_SECONDS:
            self._board_prediction_history.popleft()
        self._board_prediction_history.append((now, float(landing_x), float(prediction.seconds)))
        self._board_prediction_time = now

        xs = np.asarray([entry[1] for entry in self._board_prediction_history], dtype=np.float64)
        ts = np.asarray([entry[2] for entry in self._board_prediction_history], dtype=np.float64)
        spread = float(np.max(xs) - np.min(xs)) if len(xs) else 0.0
        max_spread = BOARD_RAYCAST_MAX_SPREAD_REF_PX * self.x_scale
        if spread > max_spread:
            # Keep the newest branch only. It may be the first valid route
            # after a collision, but it must earn a second observation before
            # controlling the cart.
            newest = self._board_prediction_history[-1]
            self._board_prediction_history.clear()
            self._board_prediction_history.append(newest)
            xs = np.asarray([newest[1]], dtype=np.float64)
            ts = np.asarray([newest[2]], dtype=np.float64)

        self._board_prediction_streak = len(self._board_prediction_history)
        self._board_prediction_x = float(np.median(xs))
        seconds = float(np.median(ts))
        if self._board_prediction_streak < BOARD_RAYCAST_MIN_STREAK:
            return None
        return self._board_prediction_x, seconds

    def _build_catch_window(
        self,
        landing_x: float,
        seconds: float,
        *,
        now: float,
        source: str,
        snap: bool,
    ) -> Tuple[float, float, float]:
        """Convert a predicted boot centre to the permitted cart interval."""
        usable_half_width = max(1.0, self.cart_contact_half_width - self.cart_contact_safety)
        self.edge_hold = 0
        self.last_target_snapped = False

        if snap or self.last_target_x is None:
            self.last_target_x = landing_x
            self.last_target_update_time = now
            self.last_target_snapped = True
        elif (
            self.last_target_update_time is None
            or now - self.last_target_update_time >= TARGET_REPLAN_INTERVAL_SECONDS
        ):
            # Collision-aware output may vary by a few pixels with antialiasing
            # in the brick art.  Smooth only small agreement-level changes; a
            # material route change must be acted on immediately.
            self.last_target_x += BOARD_RAYCAST_SMOOTH_ALPHA * (landing_x - self.last_target_x)
            self.last_target_update_time = now

        target = float(self.last_target_x)
        self.last_prediction_source = source
        self.last_time_to_catch = seconds
        self.last_ttc_reference_time = now
        low = max(self.cart_min_x, target - usable_half_width)
        high = min(self.cart_max_x, target + usable_half_width)
        if low > high:
            edge = float(np.clip(target, self.cart_min_x, self.cart_max_x))
            low = high = edge
        self.last_window_low = low
        self.last_window_high = high
        return low, high, float(np.clip(target, low, high))

    def _time_to_roof(self, boot_y: float, vy: float, ay: float) -> Optional[float]:
        """Return the current visible segment's time to the cart roof.

        The helper intentionally mirrors the legacy direct predictor so the
        terminal wall guard and the normal endpoint calculation reason about
        exactly the same vertical horizon.  A negative/noisy acceleration is
        treated as a constant-speed fallback rather than extrapolated upward.
        """
        if vy <= DESCENDING_SPEED_PX_S:
            return None
        dy = self.catch_y - boot_y
        if dy <= 0.0:
            return None

        seconds: Optional[float] = None
        if ay > 80.0 * self.x_scale:
            disc = vy * vy + 2.0 * ay * dy
            if disc >= 0.0:
                root = (-vy + float(np.sqrt(disc))) / ay
                if 0.0 < root < PREDICTION_MAX_SECONDS:
                    seconds = root
        if seconds is None:
            seconds = dy / max(vy, 1e-6)
        if not 0.0 < seconds < PREDICTION_MAX_SECONDS:
            return None
        return float(seconds)

    def _terminal_wall_pin_window(
        self,
        boot: Detection,
        vx: float,
        vy: float,
        ay: float,
        now: float,
    ) -> Optional[Tuple[float, float, float]]:
        """Pin the cart to a side edge until a late wall rebound is observed.

        Before the boot reaches a lower side wall, the post-reflection landing
        point depends on ``(time_to_roof - time_to_wall)``.  Near the cart, a
        small vertical-fit error can move that endpoint by more than 100 px and
        cause a destructive A<->D reversal.  The wall edge is the minimax state:
        it catches a no/late rebound and leaves the maximum remaining travel
        after a real rebound.  Authority ends as soon as ``vx`` visibly points
        away from the wall.
        """
        if (
            not TERMINAL_WALL_PIN_ENABLED
            or boot.y < self.terminal_wall_pin_min_y
            or vy <= DESCENDING_SPEED_PX_S
            or abs(vx) < self.terminal_wall_pin_min_speed
        ):
            return None

        seconds = self._time_to_roof(boot.y, vy, ay)
        if seconds is None or seconds > TERMINAL_WALL_PIN_MAX_SECONDS:
            return None

        side = 0
        wall_time: Optional[float] = None
        if vx < 0.0 and boot.x > self.boot_wall_left:
            candidate = (self.boot_wall_left - boot.x) / vx
            if candidate >= 0.0:
                side = -1
                wall_time = float(candidate)
        elif vx > 0.0 and boot.x < self.boot_wall_right:
            candidate = (self.boot_wall_right - boot.x) / vx
            if candidate >= 0.0:
                side = 1
                wall_time = float(candidate)

        if side == 0 or wall_time is None:
            return None
        # The wall must be reached before the roof on this visible segment.
        # A tiny margin absorbs one-frame contour jitter without turning a boot
        # that clearly lands before the wall into an edge-pinned trajectory.
        if wall_time > seconds + TERMINAL_WALL_PIN_TIME_MARGIN_SECONDS:
            return None

        edge = self.cart_min_x if side < 0 else self.cart_max_x
        self.edge_hold = side
        self.last_target_x = edge
        self.last_target_update_time = now
        self.last_target_snapped = True
        self.last_prediction_source = "wall_pin"
        self.last_time_to_catch = seconds
        self.last_ttc_reference_time = now
        self.last_raw_landing_x = boot.x + vx * seconds - self.angle_sign * ANGLE_OFFSET_PX
        self.last_physics_landing_x = edge
        self.last_wall_reflections = 1
        self.last_window_low = edge
        self.last_window_high = edge
        # A speculative board route must not survive a terminal wall pin and
        # regain authority during a one-frame occlusion before the real bounce.
        self._clear_board_prediction_plan()
        return edge, edge, edge

    def _direct_roof_prediction(
        self, boot: Detection, vx: float, vy: float, ay: float
    ) -> Optional[tuple[float, float, int]]:
        """Return a current-segment roof crossing from visible boot motion.

        This is deliberately independent from the obstacle map.  It is the
        safety reference for a terminal descent: when the current visible
        segment reaches the roof before any *freshly predicted* map collision,
        the cart must follow this observation rather than an old look-ahead
        route.
        """
        seconds = self._time_to_roof(boot.y, vy, ay)
        if seconds is None:
            return None

        direct_landing_x = boot.x + vx * seconds - self.angle_sign * ANGLE_OFFSET_PX
        physics_landing_x, wall_bounces = self._reflect_endpoint_through_boot_walls(
            start_x=boot.x,
            endpoint_x=direct_landing_x,
            boot_y=boot.y,
        )
        return float(physics_landing_x), float(seconds), int(wall_bounces)

    def _clear_launch_plan(self) -> None:
        self.launch_plan_low = None
        self.launch_plan_high = None
        self.launch_plan_target = None
        self.launch_plan_until = 0.0
        self.launch_plan_authority_until = 0.0
        self.launch_plan_created_at = 0.0
        self.launch_plan_confidence = 0.0
        self.launch_plan_collisions = 0

    def _create_launch_geometry_plan(
        self,
        result: Optional[TrackerResult],
        now: float,
    ) -> bool:
        """Create a short-lived first-ricochet plan from the clean static map.

        This path is intentionally narrower than ordinary geometry control. It
        accepts only an upward launch segment, an imminent map collision and a
        route that remains stable under the predictor's built-in perturbation
        checks. It never keys off a level number or a memorised coordinate.
        """
        if (
            not LAUNCH_GEOMETRY_ENABLED
            or not self.preflight_map_installed
            or not self.board_raycast.ready
            or result is None
            or len(result.history) < LAUNCH_GEOMETRY_MIN_HISTORY
            or result.missed_frames != 0
            or result.mode not in ("tracking", "acquiring")
        ):
            return False

        points = list(result.history)[-5:]
        latest_t = points[-1][0]
        span = latest_t - points[0][0]
        if span < LAUNCH_GEOMETRY_MIN_SPAN_SECONDS:
            return False
        ts = np.asarray([t - latest_t for t, _x, _y in points], dtype=np.float64)
        xs = np.asarray([x for _t, x, _y in points], dtype=np.float64)
        ys = np.asarray([y for _t, _x, y in points], dtype=np.float64)
        try:
            vx = float(np.polyfit(ts, xs, 1)[0])
            vy = float(np.polyfit(ts, ys, 1)[0])
        except (np.linalg.LinAlgError, ValueError):
            return False

        speed_floor = LAUNCH_GEOMETRY_MIN_SPEED_REF_PX_S * self.x_scale
        # This assist is only for the first upward departure. A descending or
        # ambiguous segment must use the normal direct/validated controller.
        if vy >= -speed_floor or hypot(vx, vy) < speed_floor:
            return False

        x = float(xs[-1])
        y = float(ys[-1])
        prediction = self.board_raycast.predict(
            x=x - self.field_left,
            y=y - self.boot_top,
            vx=vx,
            vy=vy,
            max_time=LAUNCH_GEOMETRY_MAX_CATCH_SECONDS,
            now=now,
        )
        if prediction is None or prediction.first_event is None:
            return False
        if (
            prediction.collisions < 1
            or prediction.confidence < LAUNCH_GEOMETRY_MIN_SHADOW_CONFIDENCE
            or prediction.endpoint_spread > LAUNCH_GEOMETRY_MAX_ENDPOINT_SPREAD_REF_PX * self.x_scale
            or prediction.first_event.t > LAUNCH_GEOMETRY_MAX_FIRST_HIT_SECONDS
            or not (0.0 < prediction.seconds <= LAUNCH_GEOMETRY_MAX_CATCH_SECONDS)
        ):
            return False

        landing_x = self.field_left + float(prediction.landing_x) - self.angle_sign * ANGLE_OFFSET_PX
        usable_half_width = max(1.0, self.cart_contact_half_width - self.cart_contact_safety)
        low = max(self.cart_min_x, landing_x - usable_half_width)
        high = min(self.cart_max_x, landing_x + usable_half_width)
        if low > high:
            edge = float(np.clip(landing_x, self.cart_min_x, self.cart_max_x))
            low = high = edge
        target = float(np.clip(landing_x, low, high))

        self.launch_plan_low = float(low)
        self.launch_plan_high = float(high)
        self.launch_plan_target = target
        self.launch_plan_created_at = now
        self.launch_plan_until = now + prediction.seconds + LAUNCH_GEOMETRY_PLAN_GRACE_SECONDS
        self.launch_plan_authority_until = now + min(
            prediction.seconds,
            LAUNCH_GEOMETRY_MAX_AUTHORITY_SECONDS,
        )
        self.launch_plan_confidence = float(prediction.confidence)
        self.launch_plan_collisions = int(prediction.collisions)

        self.last_prediction_source = "launch_geometry"
        self.last_raycast_collisions = int(prediction.collisions)
        self.last_raycast_confidence = float(prediction.confidence)
        self.last_raycast_first_hit_s = float(prediction.first_event.t)
        self.last_raycast_first_hit_kind = prediction.first_event.kind
        self.last_raw_landing_x = landing_x
        self.last_physics_landing_x = landing_x
        self.last_wall_reflections = 0
        self.last_geometry_validation = "stable_preflight_shadow"
        return True

    def _service_launch_plan(self, cart_x: Optional[float], now: float) -> bool:
        """Execute the bounded launch plan through one immediate occlusion."""
        if (
            cart_x is None
            or self.launch_plan_low is None
            or self.launch_plan_high is None
            or self.launch_plan_target is None
            or now >= self.launch_plan_until
        ):
            if self.launch_plan_until and now >= self.launch_plan_until:
                self._clear_launch_plan()
            return False

        # Shadow geometry has only bounded control authority.  Preserve the plan
        # for diagnostics, but release instead of carrying an unvalidated route
        # through a long visual blackout.
        if now >= self.launch_plan_authority_until:
            self.release_move()
            self.last_prediction_source = "launch_geometry"
            self.last_decision = "launch_authority_expired_release"
            self.planner_choice = "release"
            return True

        contact_at = self.launch_plan_until - LAUNCH_GEOMETRY_PLAN_GRACE_SECONDS
        remaining = contact_at - now
        if remaining <= CONTACT_ELAPSED_RELEASE_SECONDS:
            self.release_move()
            self.last_decision = "launch_contact_elapsed_release"
            self._clear_launch_plan()
            return True

        self.last_prediction_source = "launch_geometry"
        self.last_time_to_catch = remaining
        self.last_ttc_reference_time = now
        self.last_window_low = self.launch_plan_low
        self.last_window_high = self.launch_plan_high
        self.last_target_x = self.launch_plan_target
        self.last_target_update_time = now
        self.last_target_snapped = True
        self.last_raycast_collisions = self.launch_plan_collisions
        self.last_raycast_confidence = self.launch_plan_confidence
        self.steer_prediction_window(
            self.launch_plan_low,
            self.launch_plan_high,
            cart_x,
            now,
        )
        return True

    def choose_catch_window(
        self, boot: Detection, now: float
    ) -> Optional[Tuple[float, float, float]]:
        """Predict a catch window from validated board geometry, with fallback.

        The exact-rectangle route is an early positioning aid only after the
        live board has validated it through two actual deflections.  The local
        visible fit remains the authority during acquisition, map uncertainty,
        and terminal descent.
        """
        vx, vy, ay = self.boot_motion_model()
        self.last_boot_fit_vx = vx
        self.last_boot_fit_vy = vy
        self.last_boot_fit_ay = ay
        self.last_time_to_catch = None
        self.last_ttc_reference_time = None
        self.last_physics_landing_x = None
        self.last_wall_reflections = 0
        self.last_target_snapped = False
        previous_prediction_source = self.last_prediction_source
        self.last_prediction_source = "none"

        # A terminal approach into a side wall is a special robust-control
        # problem.  Handle it before any geometry/reflected endpoint can command
        # a reversal away from the edge; normal prediction resumes immediately
        # after the observed horizontal sign flip.
        wall_pin = self._terminal_wall_pin_window(boot, vx, vy, ay, now)
        if wall_pin is not None:
            return wall_pin

        # The direct current-segment crossing is calculated before look-ahead.
        # It is both the normal fallback and the hard safety limit for a
        # terminal visible descent.
        direct = self._direct_roof_prediction(boot, vx, vy, ay)

        # Primary path: route through currently visible collisions.  Unlike the
        # legacy branch, this is intentionally available while the boot is
        # rising: it gives the cart time to travel before the last rebound.
        board = self._board_raycast_prediction(boot, vx, vy, now)
        if board is not None:
            physics_landing_x, seconds = board
            # A map route is useful only when it proves a collision before the
            # current visible segment reaches the roof.  Otherwise a near-roof
            # direct fall must win; using the old route here is exactly what
            # caused the v0.60 L1 miss.
            first_hit = self.last_raycast_first_hit_s
            direct_is_terminal = (
                direct is not None
                and direct[1] <= BOARD_RAYCAST_TERMINAL_DIRECT_SECONDS
                and (
                    first_hit is None
                    or first_hit >= direct[1] - BOARD_RAYCAST_DIRECT_COLLISION_MARGIN_SECONDS
                )
            )
            if not direct_is_terminal:
                self.last_raw_landing_x = boot.x + vx * seconds - self.angle_sign * ANGLE_OFFSET_PX
                self.last_physics_landing_x = physics_landing_x
                route_changed = (
                    self.last_target_x is None
                    or previous_prediction_source != "geometry"
                    or abs(physics_landing_x - self.last_target_x) >= 12.0 * self.x_scale
                )
                self.last_geometry_validation = "trusted_route"
                self.last_geometry_validation_error_px = None
                self.last_geometry_validation_dt_s = None
                return self._build_catch_window(
                    physics_landing_x,
                    seconds,
                    now=now,
                    source="geometry",
                    snap=route_changed,
                )
            self.last_raycast_terminal_guard = True

        # Fallback: current local/direct model. It is the authority when the
        # obstacle map is incomplete or a fresh observation has entered the
        # final direct approach to the cart.
        if direct is not None:
            physics_landing_x, seconds, wall_bounces = direct
            direct_landing_x = boot.x + vx * seconds - self.angle_sign * ANGLE_OFFSET_PX
            self.last_time_to_catch = seconds
            self.last_ttc_reference_time = now
            self.last_raw_landing_x = direct_landing_x
            self.last_physics_landing_x = physics_landing_x
            self.last_wall_reflections = wall_bounces
            usable_half_width = max(1.0, self.cart_contact_half_width - self.cart_contact_safety)
            terminal_direct = seconds <= TERMINAL_DIRECT_SNAP_SECONDS
            terminal_delta = (
                abs(physics_landing_x - self.last_target_x)
                if self.last_target_x is not None
                else 0.0
            )
            snap_target = (
                self.last_target_x is not None
                and seconds <= TARGET_COLLISION_SNAP_MAX_TIME_SECONDS
                and abs(physics_landing_x - self.last_target_x) >= self.target_collision_snap
            )
            terminal_snap = (
                self.last_target_x is not None
                and terminal_direct
                and terminal_delta >= TERMINAL_DIRECT_SNAP_REF_PX * self.x_scale
            )
            terminal_raw = terminal_direct and seconds <= TERMINAL_DIRECT_RAW_SECONDS
            if snap_target or terminal_snap or terminal_raw:
                # The cart roof is near: smoothing a real 30-60 px target
                # movement costs more time than it saves in jitter.  The v0.70
                # L2 miss happened because the target stayed pinned to the left
                # edge for four frames after the visible trajectory had already
                # moved right.
                self.last_target_x = physics_landing_x
                self.last_target_update_time = now
                self.last_target_snapped = True
                landing_x = physics_landing_x
            else:
                landing_x = self._smooth_target(physics_landing_x, TARGET_SMOOTH_ALPHA, now)
            self.last_prediction_source = "legacy_wall" if wall_bounces else "legacy_direct"
            low = max(self.cart_min_x, landing_x - usable_half_width)
            high = min(self.cart_max_x, landing_x + usable_half_width)
            if low > high:
                edge = float(np.clip(landing_x, self.cart_min_x, self.cart_max_x))
                low = high = edge
            self.last_window_low = low
            self.last_window_high = high
            return low, high, float(np.clip(landing_x, low, high))

        self.edge_hold = 0
        preview_x = float(np.clip(boot.x + vx * PRECHASE_LEAD_SECONDS, self.cart_min_x, self.cart_max_x))
        preferred = self._smooth_target(preview_x, PRECHASE_SMOOTH_ALPHA, now)
        half = 18.0 * self.x_scale
        self.last_ttc_reference_time = None
        self.last_physics_landing_x = None
        self.last_wall_reflections = 0
        self.last_prediction_source = "preview"
        low = max(self.cart_min_x, preferred - half)
        high = min(self.cart_max_x, preferred + half)
        self.last_window_low = low
        self.last_window_high = high
        return low, high, preferred

    def _advance_cart_model(self, now: float) -> None:
        if self.cart_model_time is None:
            self.cart_model_time = now
            return
        dt = float(np.clip(now - self.cart_model_time, 0.0, 0.050))
        if dt <= 0.0:
            return
        self.cart_model_time = now
        v = self.cart_model_v
        u = 1.0 if self.current_move == RIGHT_KEY else (-1.0 if self.current_move == LEFT_KEY else 0.0)
        if u == 0.0:
            if abs(v) <= self.cart_coast_decel * dt:
                a = -v / dt
            else:
                a = -np.sign(v) * self.cart_coast_decel
        else:
            # A held A/D continues to accelerate in its own direction.  The old
            # model applied coast drag even while accelerating with the same
            # key; because both constants were equal, model speed froze after
            # one sample.  Drag is added only while actively reversing.
            reversing = abs(v) > 1.0 and np.sign(v) != np.sign(u)
            drag = -np.sign(v) * self.cart_coast_decel if reversing else 0.0
            a = u * self.cart_drive_accel + drag
        if self.cart_model_x is not None:
            self.cart_model_x += v * dt + 0.5 * a * dt * dt
        v = float(np.clip(v + a * dt, -self.cart_max_speed, self.cart_max_speed))
        self.cart_model_v = v

    def _visual_cart_velocity(self, now: float) -> float:
        """Robust velocity from the visible red roof, not the motion model.

        A two-sample derivative flips wildly when the red mask jitters by a few
        pixels. Fit a line over about 120 ms of actual observed cart positions.
        The result is still quick enough to brake before a roof catch, while
        being much less likely to command a false reversal.
        """
        if len(self.cart_track) < 3:
            return 0.0
        window = CART_VELOCITY_FILTER_WINDOW_SECONDS
        samples = [s for s in self.cart_track if now - s[0] <= window]
        if len(samples) < 3:
            return 0.0
        ts = np.asarray([t for t, _ in samples], dtype=np.float64)
        xs = np.asarray([x for _, x in samples], dtype=np.float64)
        ts -= ts[-1]
        span = float(np.ptp(ts))
        if span < 0.030:
            return 0.0
        try:
            slope = float(np.polyfit(ts, xs, 1)[0])
        except np.linalg.LinAlgError:
            return 0.0
        return float(np.clip(slope, -self.cart_model_max_obs_velocity, self.cart_model_max_obs_velocity))

    def update_cart_track(self, cart_x: Optional[float], now: float) -> None:
        self._advance_cart_model(now)
        if cart_x is None:
            if self.last_cart_time is not None and now - self.last_cart_time > CART_TRACK_LOST_RESET_SECONDS:
                self.cart_track.clear()
                self.last_cart_time = None
                self.last_cart_sample_time = None
                self.last_cart_observation = None
            return

        if self.cart_track:
            _, previous_x = self.cart_track[-1]
            if abs(cart_x - previous_x) > self.cart_max_frame_jump:
                self.cart_track.clear()
                self.last_cart_observation = None

        if self.cart_model_x is None:
            self.cart_model_x = cart_x
            self.cart_model_v = 0.0
            self.cart_model_time = now
        else:
            self.cart_model_x += CART_MODEL_POSITION_BLEND * (cart_x - self.cart_model_x)
            if self.last_cart_observation is not None:
                t0, x0 = self.last_cart_observation
                dt = now - t0
                if 0.008 <= dt <= 0.080:
                    observed_v = float((cart_x - x0) / dt)
                    if abs(observed_v) <= self.cart_model_max_obs_velocity:
                        self.observed_cart_speed_peak = max(
                            self.observed_cart_speed_peak,
                            abs(observed_v),
                        )
                        self.cart_model_v = (
                            (1.0 - CART_MODEL_VELOCITY_BLEND) * self.cart_model_v
                            + CART_MODEL_VELOCITY_BLEND * observed_v
                        )
        self.last_cart_observation = (now, cart_x)
        if self.last_cart_sample_time is None or now - self.last_cart_sample_time >= CART_SAMPLE_INTERVAL_SECONDS:
            self.cart_track.append((now, cart_x))
            self.last_cart_sample_time = now
        self.last_cart_time = now

    def cart_velocity(self, now: float) -> float:
        self._advance_cart_model(now)
        if abs(self.cart_model_v) < self.cart_min_speed:
            return 0.0
        return self.cart_model_v

    def _release_stop_x(self, cart_x: float, cart_vx: float) -> float:
        if abs(cart_vx) < self.cart_min_speed:
            return cart_x
        return cart_x + np.sign(cart_vx) * (cart_vx * cart_vx) / (2.0 * self.cart_coast_decel)

    def _simulate_cart_to_contact(
        self,
        cart_x: float,
        cart_vx: float,
        desired_move: Optional[str],
        hold_seconds: float,
        contact_seconds: float,
    ) -> Tuple[float, float]:
        """Simulate the calibrated 1D cart response until the predicted catch.

        The first few milliseconds preserve the key state that Dota is already
        seeing.  After the known input latency, the candidate action is held for
        a short horizon and then released.  The live loop replans every 20 ms,
        so a direction can naturally continue across several horizons without a
        rigid final lock.
        """
        x = float(cart_x)
        v = float(cart_vx)
        total = max(0.0, float(contact_seconds))
        if total <= 0.0:
            return x, v
        step = INTERCEPT_SIM_STEP_SECONDS
        t = 0.0
        while t < total:
            dt = min(step, total - t)
            if t < CART_INPUT_LATENCY_SECONDS:
                move = self.current_move
            elif t < CART_INPUT_LATENCY_SECONDS + hold_seconds:
                move = desired_move
            else:
                move = None

            u = 1.0 if move == RIGHT_KEY else (-1.0 if move == LEFT_KEY else 0.0)
            if u == 0.0:
                if abs(v) <= self.cart_coast_decel * dt:
                    a = -v / max(dt, 1e-6)
                else:
                    a = -np.sign(v) * self.cart_coast_decel
            else:
                drag = -np.sign(v) * self.cart_coast_decel if abs(v) > 1.0 else 0.0
                a = u * self.cart_drive_accel + drag

            x += v * dt + 0.5 * a * dt * dt
            v = float(np.clip(v + a * dt, -self.cart_max_speed, self.cart_max_speed))

            # Physical end-stops: continuing to command into a wall does not
            # create a phantom outgoing velocity.
            if x <= self.cart_min_x:
                x = float(self.cart_min_x)
                if v < 0.0:
                    v = 0.0
            elif x >= self.cart_max_x:
                x = float(self.cart_max_x)
                if v > 0.0:
                    v = 0.0
            t += dt
        return x, v

    def _control_velocity(self, now: float) -> float:
        """Use visual momentum when measurable; fall back softly to model state."""
        visual = self._visual_cart_velocity(now)
        if abs(visual) >= self.cart_min_speed:
            self.control_velocity = visual
            return visual
        fallback = self.cart_model_v
        if abs(fallback) < self.cart_min_speed:
            self.control_velocity = 0.0
            return 0.0
        # Never let a stale model completely override a just-unmeasurable frame.
        blended = CART_VELOCITY_FALLBACK_BLEND * fallback
        self.control_velocity = blended
        return blended

    def _coast_stop_x(self, cart_x: float, velocity: float) -> float:
        """Where the cart stops after key release, using calibrated drag."""
        if abs(velocity) < self.cart_settled_speed:
            return cart_x
        decel = max(1.0, self.cart_coast_decel * CART_BRAKE_DECEL_SAFETY)
        return float(np.clip(
            cart_x + np.sign(velocity) * (velocity * velocity) / (2.0 * decel),
            self.cart_min_x,
            self.cart_max_x,
        ))

    def _braking_choice(
        self,
        low: float,
        high: float,
        cart_x: float,
        velocity: float,
        now: float,
    ) -> Tuple[Optional[str], bool]:
        """Pick A / release / D from the observed stop position.

        This is intentionally a safety controller, not a pulse predictor:
        - a cart left of the corridor is never told to go left;
        - a cart right of the corridor is never told to go right;
        - inside the corridor, an arrow is issued only to brake momentum that
          would coast through the opposite boundary.
        """
        margin = CART_CONTROL_WINDOW_MARGIN_REF_PX * self.x_scale
        low_safe = low + margin
        high_safe = high - margin
        if low_safe > high_safe:
            low_safe, high_safe = low, high
        stop_x = self._coast_stop_x(cart_x, velocity)
        # The roof is wide and the last few pixels of a projected stop are
        # noisy. Reversing for a 5–20 px forecast error was the repeated
        # left/right flick in level-4 traces.
        overshoot_guard = self.cart_brake_hysteresis
        self.control_stop_x = stop_x
        self.control_low = low
        self.control_high = high

        # Score fields retained for trace readability: lower is better. They
        # are absolute distance of the no-input stop point from the corridor.
        def distance_to_window(x: float) -> float:
            if x < low:
                return low - x
            if x > high:
                return x - high
            return 0.0

        release_score = distance_to_window(stop_x)
        # These approximate the benefit of actively braking in each direction;
        # they are diagnostics only, not a second conflicting planner.
        self.planner_score_release = release_score
        self.planner_score_left = distance_to_window(min(stop_x, cart_x))
        self.planner_score_right = distance_to_window(max(stop_x, cart_x))
        self.planner_hold_seconds = 0.0

        # At the very end, the cart detector is noisy by several pixels at the
        # physical wall.  When the roof already overlaps the valid catch range
        # and velocity is small, releasing is safer than a last-frame A/D flick.
        late_near_contact = (
            self.last_time_to_catch is not None
            and self.last_time_to_catch <= CART_LATE_CONTACT_SECONDS
            and (low - self.cart_late_contact_tolerance) <= cart_x <= (high + self.cart_late_contact_tolerance)
            and abs(velocity) <= self.cart_late_contact_max_speed
        )
        if late_near_contact:
            self.planner_choice = "release"
            return None, False

        # Left of the target: D only if we will not coast into the
        # corridor with a useful margin. A small projected undershoot is left
        # alone; the next observation can still refine it without a reversal.
        if cart_x < low_safe:
            if velocity > 0.0 and stop_x >= low_safe - overshoot_guard:
                choice = None
            else:
                choice = RIGHT_KEY
        # Right of the target: symmetric rule.
        elif cart_x > high_safe:
            if velocity < 0.0 and stop_x <= high_safe + overshoot_guard:
                choice = None
            else:
                choice = LEFT_KEY
        # Inside the catch corridor, counter-steer only for a meaningful
        # predicted escape. This is a Schmitt band around the corridor, not a
        # final lock, so tangential shots can still be followed.
        elif velocity > 0.0 and stop_x > high_safe + overshoot_guard:
            choice = LEFT_KEY
        elif velocity < 0.0 and stop_x < low_safe - overshoot_guard:
            choice = RIGHT_KEY
        else:
            choice = None

        # Direction-change guard only blocks an immediate flip caused by one
        # noisy observation. It cannot keep an arrow pointing away from the
        # corridor: the boundary tests above take precedence.
        current = self.current_move
        away = (
            (cart_x < low_safe and current == LEFT_KEY)
            or (cart_x > high_safe and current == RIGHT_KEY)
            or (velocity > 0.0 and stop_x > high_safe and current == RIGHT_KEY)
            or (velocity < 0.0 and stop_x < low_safe and current == LEFT_KEY)
        )
        if (
            choice is not None
            and current is not None
            and choice != current
            and not away
            and self.last_move_change_time > 0.0
            and now - self.last_move_change_time < CART_DIRECTION_SWITCH_GUARD_SECONDS
        ):
            choice = current

        self.planner_choice = choice or "release"
        return choice, away

    def _apply_stable_control_move(
        self,
        desired: Optional[str],
        now: float,
        *,
        emergency: bool = False,
    ) -> bool:
        """Apply an MPC choice through the same commitment rules it modelled.

        The only hard restriction is the minimum effective lifetime of a fresh
        key.  A fixed reversal cooldown is intentionally absent: after that
        lifetime has elapsed, a fresh visible landing estimate may require an
        immediate opposite direction, and keeping the old key would be a
        physical miss rather than useful anti-jitter filtering.
        """
        previous = self.current_move
        changed = desired != previous
        applied = self.set_move(desired, now, force=emergency)
        if not applied:
            self.last_decision += "_transport_hold"
            return False
        if changed and self.current_move is not None:
            # Retained for backwards-compatible diagnostics and old offline
            # scripts; it no longer gates future reversals.
            self.last_drive_key = self.current_move
            self.last_drive_command_time = self.last_move_change_time
        return self.current_move == desired

    def _reset_post_bounce_pursuit(self) -> None:
        self.post_bounce_window_until = 0.0
        self.post_bounce_pursuit_move = None
        self.post_bounce_direction_sign = 0
        self.post_bounce_direction_streak = 0
        self.post_bounce_last_strong_time = 0.0
        self.post_bounce_observed_vx = 0.0

    def _observe_post_bounce_motion(
        self,
        *,
        now: float,
        boot_y: float,
        vx: float,
        vy: float,
        previous_vy: Optional[float],
        transition_hint: bool = False,
        raw_vx: Optional[float] = None,
    ) -> bool:
        """Update bounded pursuit from an actually observed roof bounce.

        v0.81 guessed that every edge catch would rebound inward and latched A/D
        for 300 ms. The new L1 recording disproved that assumption: the boot rose
        almost vertically while the blind latch sent the cart roughly 380 px
        away. Direction is now earned from measured outgoing motion only.

        A very strong one-frame displacement may arm pursuit on the first visible
        post-contact frame. It is deliberately gated above the normal fitted-vx
        threshold and must not contradict the fitted direction. Less decisive
        motion still requires two same-sign fitted samples.
        """
        roof_bounce = transition_hint or (
            previous_vy is not None
            and previous_vy > DESCENDING_SPEED_PX_S
            and vy < -DESCENDING_SPEED_PX_S
            and boot_y > self.catch_y - self.post_bounce_roof_band
        )
        if roof_bounce:
            self.post_bounce_window_until = now + POST_BOUNCE_PURSUIT_WINDOW_SECONDS
            self.post_bounce_pursuit_move = None
            self.post_bounce_direction_sign = 0
            self.post_bounce_direction_streak = 0
            self.post_bounce_last_strong_time = 0.0

        if now > self.post_bounce_window_until:
            self._reset_post_bounce_pursuit()
            return roof_bounce

        self.post_bounce_observed_vx = vx

        immediate_sign = 0
        if raw_vx is not None and abs(raw_vx) >= self.post_bounce_pursuit_immediate_raw_vx:
            candidate_sign = -1 if raw_vx < 0.0 else 1
            # Permit a noisy/slow fit, but never let raw displacement overrule a
            # strong fitted velocity pointing the other way.
            fitted_sign = -1 if vx < 0.0 else 1
            fit_is_weak = abs(vx) < self.post_bounce_pursuit_min_vx
            if fit_is_weak or fitted_sign == candidate_sign:
                immediate_sign = candidate_sign

        if roof_bounce and immediate_sign:
            self.post_bounce_direction_sign = immediate_sign
            self.post_bounce_direction_streak = POST_BOUNCE_PURSUIT_CONFIRM_SAMPLES
            self.post_bounce_pursuit_move = (
                LEFT_KEY if immediate_sign < 0 else RIGHT_KEY
            )
            self.post_bounce_last_strong_time = now
            return roof_bounce

        strong = abs(vx) >= self.post_bounce_pursuit_min_vx
        if strong:
            sign = -1 if vx < 0.0 else 1
            if sign == self.post_bounce_direction_sign:
                self.post_bounce_direction_streak += 1
            else:
                self.post_bounce_direction_sign = sign
                self.post_bounce_direction_streak = 1
                self.post_bounce_pursuit_move = None
            self.post_bounce_last_strong_time = now
            if self.post_bounce_direction_streak >= POST_BOUNCE_PURSUIT_CONFIRM_SAMPLES:
                self.post_bounce_pursuit_move = LEFT_KEY if sign < 0 else RIGHT_KEY
        elif (
            self.post_bounce_pursuit_move is not None
            and abs(vx) < self.post_bounce_pursuit_release_vx
            and now - self.post_bounce_last_strong_time > POST_BOUNCE_PURSUIT_STALE_SECONDS
        ):
            self.post_bounce_pursuit_move = None
            self.post_bounce_direction_sign = 0
            self.post_bounce_direction_streak = 0

        return roof_bounce

    def _post_bounce_preview_request(
        self, centre: float, cart_x: float, now: float
    ) -> Optional[str]:
        """Return a live-data pursuit command, never a blind timed latch."""
        move = self.post_bounce_pursuit_move
        if move is None or now > self.post_bounce_window_until:
            return None
        if now - self.post_bounce_last_strong_time > POST_BOUNCE_PURSUIT_STALE_SECONDS:
            self.post_bounce_pursuit_move = None
            return None
        if move == LEFT_KEY:
            return LEFT_KEY if cart_x > centre - self.post_bounce_pursuit_lead else None
        return RIGHT_KEY if cart_x < centre + self.post_bounce_pursuit_lead else None

    def _steer_preview_window(
        self, low: float, high: float, cart_x: float, now: float
    ) -> None:
        """Pre-position while the next roof intercept is still unknown.

        ``choose_catch_window`` returns ``prediction_source == "preview"``
        only while the current boot segment is rising or otherwise has no
        measured time to the cart.  The old live path accidentally sent that
        narrow provisional window into the terminal MPC.  It could therefore
        build high speed and even directly reverse *before a real descent
        existed*.  A later rebound/gap then preserved that stale opposite key.

        Preview has a deliberately different contract:
        * it uses a wide band around the short look-ahead centre;
        * it only drives when coasting cannot already reach the band;
        * it never counter-steers a moving cart from an uncertain target;
        * an opposite preview request is first neutralised, then must persist
          through a stop + confirmation window before a new key is allowed.

        This leaves enough early travel for a cross-board shot, but prevents
        the D -> release -> A ping-pong recorded in L2 v0.73b.
        """
        if high < low:
            low, high = high, low
        self.control_regime = "preview"
        centre = 0.5 * (low + high)
        velocity = self._control_velocity(now)
        stop_x = self._coast_stop_x(cart_x, velocity)
        self.control_velocity = velocity
        self.control_stop_x = stop_x
        self.control_low = low
        self.control_high = high
        self.planner_command_locked = False
        self.planner_lock_remaining_s = 0.0
        self.planner_release_locked = False
        self.planner_release_lock_remaining_s = 0.0
        self.planner_hold_seconds = 0.0

        # ``low/high`` are intentionally *not* treated as a catch corridor in
        # this regime.  The wider band stops a 2-3 px motion-fit wobble from
        # being mistaken for a route change.
        band_low = centre - self.preview_dead
        band_high = centre + self.preview_dead
        if cart_x < band_low:
            requested: Optional[str] = RIGHT_KEY
            entry = band_low
            label = "preview_right"
        elif cart_x > band_high:
            requested = LEFT_KEY
            entry = band_high
            label = "preview_left"
        else:
            requested = None
            entry = centre
            label = "preview_coast"

        pursuit_request = self._post_bounce_preview_request(centre, cart_x, now)
        observed_pursuit = pursuit_request is not None
        if observed_pursuit:
            requested = pursuit_request
            entry = centre
            label = (
                "post_bounce_pursuit_left"
                if requested == LEFT_KEY
                else "post_bounce_pursuit_right"
            )

        # If current physical momentum will already enter the broad band, do
        # not add another 100-ms committed key. Likewise, do not add speed far
        # above the cruise cap when the target is only a look-ahead estimate.
        if requested == RIGHT_KEY:
            reaches_band = velocity > 0.0 and stop_x >= entry - self.preview_stop_guard
            moving_away = velocity < -self.cart_settled_speed
        elif requested == LEFT_KEY:
            reaches_band = velocity < 0.0 and stop_x <= entry + self.preview_stop_guard
            moving_away = velocity > self.cart_settled_speed
        else:
            reaches_band = False
            moving_away = False
        if (
            requested is not None
            and not observed_pursuit
            and (reaches_band or moving_away or abs(velocity) >= self.preview_max_cruise_speed)
        ):
            requested = None
            if moving_away:
                label += "_coast_brake"
            elif reaches_band:
                label += "_coast_reach"
            else:
                label += "_speed_cap"

        # A provisional trajectory is never evidence for a direct A<->D
        # reversal.  First release, wait for the cart to settle and require the
        # same request to persist.  The next command is then a new meaningful
        # DirectInput hold rather than a counter-steer pulse.
        opposite_to_current = (
            requested is not None
            and self.current_move is not None
            and requested != self.current_move
        )
        if opposite_to_current and not observed_pursuit:
            if self.preview_pending_move != requested:
                self.preview_pending_move = requested
                self.preview_pending_since = now
            self.last_decision = label + "_neutralize"
            self.planner_choice = "release"
            self.planner_score_left = self._distance_to_preview_band(stop_x, band_low, band_high)
            self.planner_score_release = self.planner_score_left
            self.planner_score_right = self.planner_score_left
            self._apply_stable_control_move(None, now)
            return

        if requested is not None and self.preview_pending_move == requested:
            enough_time = now - self.preview_pending_since >= PREVIEW_REVERSAL_CONFIRM_SECONDS
            settled = abs(velocity) <= self.cart_settled_speed
            if not (enough_time and settled):
                self.last_decision = label + "_confirm"
                self.planner_choice = "release"
                self.planner_score_left = self._distance_to_preview_band(stop_x, band_low, band_high)
                self.planner_score_release = self.planner_score_left
                self.planner_score_right = self.planner_score_left
                self._apply_stable_control_move(None, now)
                return

        # Either the original direction is still useful or the cart has coasted
        # to a stop and the new request survived confirmation.
        self.preview_pending_move = None
        self.preview_pending_since = 0.0
        self.last_decision = label
        self.planner_choice = requested or "release"
        score = self._distance_to_preview_band(stop_x, band_low, band_high)
        self.planner_score_left = score if requested != LEFT_KEY else 0.0
        self.planner_score_release = score
        self.planner_score_right = score if requested != RIGHT_KEY else 0.0
        self._apply_stable_control_move(requested, now)

    @staticmethod
    def _distance_to_preview_band(x: float, low: float, high: float) -> float:
        if x < low:
            return low - x
        if x > high:
            return x - high
        return 0.0

    def steer_prediction_window(
        self, low: float, high: float, cart_x: float, now: float
    ) -> None:
        """Route an observation to preview or real-intercept control.

        This one dispatch point prevents a regression where a ``preview``
        window existed in the code but was silently executed by the terminal
        MPC anyway.
        """
        if self.last_prediction_source == "preview" or self.last_time_to_catch is None:
            self._steer_preview_window(low, high, cart_x, now)
        else:
            self.steer_catch_window(low, high, cart_x, self.cart_velocity(now), now)


    def steer_catch_window(
        self, low: float, high: float, cart_x: float, cart_vx: float, now: float
    ) -> None:
        """Choose the next *executable* A/release/D state to roof contact."""
        if high < low:
            low, high = high, low
        self.control_regime = "intercept"
        velocity = self._control_velocity(now)
        seconds = self.last_time_to_catch

        # An observed post-roof horizontal flight remains authoritative after
        # preview becomes a timed intercept. The ordinary MPC may otherwise
        # brake toward a transient early corridor even while both the measured
        # boot motion and successive landing windows are still moving rapidly
        # in the same direction. This override is live-data bounded: it expires
        # after 95 ms without supporting vx and follows a confirmed reversal.
        pursuit_request = self._post_bounce_preview_request(
            0.5 * (low + high), cart_x, now
        )
        if pursuit_request is not None:
            self.planner_score_left = 0.0 if pursuit_request == LEFT_KEY else 1.0
            self.planner_score_release = 1.0
            self.planner_score_right = 0.0 if pursuit_request == RIGHT_KEY else 1.0
            self.planner_hold_seconds = 0.0
            self.planner_command_locked = False
            self.planner_lock_remaining_s = 0.0
            self.planner_release_locked = False
            self.planner_release_lock_remaining_s = 0.0
            self.control_velocity = velocity
            self.control_stop_x = cart_x
            self.control_low = low
            self.control_high = high
            self.planner_choice = pursuit_request
            self.last_decision = (
                "post_bounce_intercept_left"
                if pursuit_request == LEFT_KEY
                else "post_bounce_intercept_right"
            )
            self._apply_stable_control_move(pursuit_request, now, emergency=False)
            return
        command_age = (
            max(0.0, now - self.last_move_change_time)
            if self.current_move is not None
            else None
        )
        choice = self.predictive_controller.choose(
            cart_x=cart_x,
            cart_v=velocity,
            low=low,
            high=high,
            seconds=seconds,
            current_move=self.current_move,
            command_age=command_age,
        )
        self.planner_score_left = choice.score_left
        self.planner_score_release = choice.score_release
        self.planner_score_right = choice.score_right
        # In v0.73 this is no longer a fictional 85 ms pulse.  It reports the
        # remaining non-cancellable transport commitment, if any.
        self.planner_hold_seconds = choice.lock_remaining
        self.planner_command_locked = choice.command_locked
        self.planner_lock_remaining_s = choice.lock_remaining
        self.planner_release_locked = choice.release_locked
        self.planner_release_lock_remaining_s = choice.release_lock_remaining
        self.control_velocity = velocity
        self.control_stop_x = choice.predicted_x
        self.control_low = low
        self.control_high = high
        self.planner_choice = choice.move or "release"
        self.last_decision = {
            LEFT_KEY: "mpc_left",
            RIGHT_KEY: "mpc_right",
            None: "mpc_release",
        }[choice.move]
        if choice.command_locked:
            self.last_decision += "_commit"
        self._apply_stable_control_move(choice.move, now, emergency=False)


    def steer_roof_grace(self, cart_x: float, now: float) -> None:
        """Control a short true roof occlusion from the last real boot body.

        The normal controller predicts landing from a ballistic fit. Once the
        boot is hidden behind the roof, that fit is stale; continuing to run it
        caused the last-frame A/D micro-flicks in level-4 recordings. During
        this bounded window the catch corridor is fixed around the last *seen*
        boot x and only visible cart momentum may trigger a brake.
        """
        self.control_regime = "intercept"
        if not self.track:
            self.release_move()
            return
        if now < self.next_control_decision_time:
            return
        self.next_control_decision_time = now + max(CART_CONTROL_INTERVAL_SECONDS, 0.050)

        boot_x = self.track[-1][1]
        usable_half = max(1.0, self.cart_contact_half_width - self.cart_contact_safety)
        low = max(self.cart_min_x, boot_x - usable_half)
        high = min(self.cart_max_x, boot_x + usable_half)
        if low > high:
            edge = float(np.clip(boot_x, self.cart_min_x, self.cart_max_x))
            low = high = edge

        self.last_window_low = low
        self.last_window_high = high
        self.last_target_x = float(np.clip(boot_x, low, high))
        velocity = self._control_velocity(now)
        stop_x = self._coast_stop_x(cart_x, velocity)
        self.control_low = low
        self.control_high = high
        self.control_stop_x = stop_x

        # The target is fixed during the occlusion, so this smaller margin is
        # safe. It prevents a cart that is still coasting away from being
        # released merely because its current centre crossed the edge.
        margin = 5.0 * self.x_scale

        # A genuine roof occlusion whose only feasible centre is a side wall is
        # the one case where holding the wall key is safer than a momentary
        # release: the cart cannot move farther outward, but a release can let
        # existing inward momentum carry it away before the boot makes contact.
        at_left_wall = abs(low - self.cart_min_x) <= 1.0 and abs(high - self.cart_min_x) <= 1.0
        at_right_wall = abs(low - self.cart_max_x) <= 1.0 and abs(high - self.cart_max_x) <= 1.0
        if at_left_wall:
            desired = LEFT_KEY if (cart_x > self.cart_min_x + 2.0 * self.x_scale or velocity > 0.0) else None
            self.last_decision = "roof_pin_left" if desired else "roof_release"
        elif at_right_wall:
            desired = RIGHT_KEY if (cart_x < self.cart_max_x - 2.0 * self.x_scale or velocity < 0.0) else None
            self.last_decision = "roof_pin_right" if desired else "roof_release"
        elif cart_x < low - margin:
            desired = None if velocity > 0.0 and stop_x >= low else RIGHT_KEY
            self.last_decision = "roof_right" if desired else "roof_coast_right"
        elif cart_x > high + margin:
            desired = None if velocity < 0.0 and stop_x <= high else LEFT_KEY
            self.last_decision = "roof_left" if desired else "roof_coast_left"
        elif stop_x > high + margin:
            desired = LEFT_KEY
            self.last_decision = "roof_brake_left"
        elif stop_x < low - margin:
            desired = RIGHT_KEY
            self.last_decision = "roof_brake_right"
        else:
            desired = None
            self.last_decision = "roof_release"

        self.planner_choice = desired or "release"
        self._apply_stable_control_move(desired, now, emergency=False)

    def _service_terminal_fit_dropout(
        self,
        *,
        boot: Detection,
        cart_x: Optional[float],
        now: float,
        previous_remaining: Optional[float],
        previous_low: Optional[float],
        previous_high: Optional[float],
        previous_target: Optional[float],
        previous_prediction_source: str,
    ) -> bool:
        """Bridge one unstable terminal fit without inventing a new route.

        This is deliberately narrower than the ordinary occlusion grace.  The
        boot is still visible, but a 30-FPS UI sample can be duplicated or
        quantised enough that the local quadratic fit has no positive roof
        root for one control tick.  If the same descending segment had a fresh
        countdown and catch corridor immediately before that sample, preserve
        that closed-loop state instead of falling open to neutral.

        The bridge ends at the cached contact time.  It is rejected for an
        observed rebound, a physical tracker transition, an old/long-horizon
        prediction, or missing corridor data.  Therefore it cannot become the
        blind post-contact latch removed in v0.82.
        """
        if (
            cart_x is None
            or previous_remaining is None
            or previous_low is None
            or previous_high is None
            or not (0.0 < previous_remaining <= TERMINAL_FIT_DROPOUT_MAX_TTC_SECONDS)
        ):
            return False

        result = self.tracker_result
        if (
            result is not None
            and result.segment_changed
            and result.transition_reason in GEOMETRY_DEFLECTION_REASONS
        ):
            return False

        vx, vy = self.velocity()
        del vx
        if vy < self.terminal_fit_dropout_min_descent:
            return False
        if boot.y < self.catch_y - self.terminal_fit_dropout_band:
            return False

        # Restore only the immediately preceding measured corridor.  No target
        # is extrapolated from the failed fit itself.
        self.last_time_to_catch = previous_remaining
        self.last_ttc_reference_time = now
        self.last_window_low = previous_low
        self.last_window_high = previous_high
        self.last_target_x = (
            float(previous_target)
            if previous_target is not None
            else float(np.clip(boot.x, previous_low, previous_high))
        )
        self.last_prediction_source = previous_prediction_source

        # Inside the input-acceptance horizon, changing command cannot improve
        # the current catch.  Keep the already-issued A/D until the cached roof
        # time; do not release merely because this one fit is invalid.
        if self._handle_contact_deadtime(previous_remaining):
            if self.last_decision == "contact_deadtime_hold":
                self.last_decision = "terminal_fit_dropout_hold"
            return True

        self.steer_prediction_window(previous_low, previous_high, cart_x, now)
        self.last_decision = "terminal_fit_dropout_" + self.last_decision
        return True

    def _handle_contact_deadtime(self, remaining: Optional[float]) -> bool:
        """Keep the last command only until the predicted roof contact.

        Returning ``True`` means the caller must not run another controller in
        this frame.  Before contact, changing A/D inside the input-acceptance
        horizon cannot help, so the current physical command is preserved.
        At or after contact, that same held key affects only the next rebound;
        release it immediately instead of carrying stale steering through a
        visual blackout.
        """
        if remaining is None:
            return False
        if remaining <= CONTACT_ELAPSED_RELEASE_SECONDS:
            self.release_move()
            self.last_decision = "contact_elapsed_release"
            self.planner_choice = "release"
            self.planner_command_locked = False
            self.planner_lock_remaining_s = 0.0
            self.planner_release_locked = False
            self.planner_release_lock_remaining_s = 0.0
            self.last_time_to_catch = None
            self.last_ttc_reference_time = None
            return True
        if remaining <= CART_INPUT_LATENCY_SECONDS + CONTACT_DEADTIME_GUARD_SECONDS:
            self.last_decision = "contact_deadtime_hold"
            self.planner_choice = self.current_move or "release"
            return True
        return False


    def update(self, frame: np.ndarray, now: float) -> Tuple[Optional[Detection], Optional[float], Optional[float]]:
        self.last_loop_dt_s = 0.0 if self.last_update_time is None else max(0.0, now - self.last_update_time)
        self.last_update_time = now
        self.last_board_map_built = False
        self._service_board_map_worker()
        if self.armed and self.launch_in_progress and now < self.vision_enabled_at:
            self._request_preflight_board_map(frame, now)
        # Keep a cached target's contact time honest even when vision is briefly
        # occluded. A new visible fit below replaces this value later in the tick.
        self._advance_cached_ttc(now)
        cart_x = self.detect_cart_x(frame)
        self.update_cart_track(cart_x, now)

        if self._update_transition_detector(frame, now):
            return None, cart_x, None

        if not self.armed or now < self.vision_enabled_at:
            # While the two-Space selector is open, keep the immediately prior
            # frame as the temporal reference. Vision is enabled just before
            # Space 2 goes down, so the first launched frame can be detected
            # instead of paying a separate warm-up frame and a 90-ms key hold.
            if self.armed and self.launch_in_progress:
                board_height = min(self.boot_bottom - self.boot_top, frame.shape[0])
                self.motion_reference = frame[:board_height, : min(self.capture_width, frame.shape[1])].copy()
                self.motion_reference_time = now
            self.release_move()
            return None, cart_x, None

        boot = self.detect_boot(frame, now, cart_x)
        result = self.tracker_result

        if boot is None:
            # Identity hypotheses may survive a blackout, but the controller
            # cannot fit one physical arc across a material gap. Preserve only a
            # very short one-cycle continuation; longer/ambiguous gaps demand a
            # fresh control segment on the next emitted body.
            if (
                result is not None
                and result.mode not in ("roof_occlusion",)
                and result.occlusion_age >= CONTROL_TRACK_MAX_CONTINUITY_GAP_SECONDS
            ):
                self._mark_control_track_gap(
                    now,
                    "tracker_" + (result.transition_reason or result.mode),
                )
            if self.armed and self._service_launch_plan(cart_x, now):
                return None, cart_x, self.launch_plan_target
            # A detector blackout is not automatically a bounce. For one short,
            # unambiguous occlusion the tracker still has a coherent segment and
            # a bounded prediction, so preserve the already-confirmed corridor
            # instead of inserting a 30-100 ms release. Any ambiguity, bridge
            # probe or recovered segment falls through to neutral immediately.
            short_occlusion_hold = (
                result is not None
                and result.mode == "occluded"
                and not result.bridge_probe_pending
                and result.segment_samples >= 3
                and result.occlusion_age <= SHORT_OCCLUSION_CONTROL_SECONDS
                and self.last_prediction_source != "preview"
                and self.last_time_to_catch is not None
                and cart_x is not None
                and self.last_window_low is not None
                and self.last_window_high is not None
            )
            if short_occlusion_hold:
                remaining = self.last_time_to_catch
                if self._handle_contact_deadtime(remaining):
                    return None, cart_x, self.last_target_x
                self.steer_catch_window(
                    self.last_window_low,
                    self.last_window_high,
                    cart_x,
                    self.cart_velocity(now),
                    now,
                )
                return None, cart_x, self.last_target_x

            # A short roof occlusion is physically expected. The same MPC keeps
            # evaluating the already-safe interval; all other uncertainty is
            # neutralised instead of steering from a stale pre-impact target.
            roof_hold = (
                result is not None
                and result.roof_occlusion
                and cart_x is not None
                and self.last_window_low is not None
                and self.last_window_high is not None
            )
            self.landing_grace_active = roof_hold
            if roof_hold:
                remaining = self.last_time_to_catch
                if self._handle_contact_deadtime(remaining):
                    return None, cart_x, self.last_target_x
                self.steer_catch_window(
                    self.last_window_low,
                    self.last_window_high,
                    cart_x,
                    self.cart_velocity(now),
                    now,
                )
                return None, cart_x, self.last_target_x

            if not self._hold_command_during_reacquire(now):
                self.release_move()
            self.landing_grace_notified = False
            if result is not None and result.mode == "lost":
                self.track.clear()
                self.last_boot_time = None
                self.track_mode = "await_launch"
            if (
                self.awaiting_boot_confirmation_until is not None
                and now > self.awaiting_boot_confirmation_until
            ):
                self.awaiting_boot_confirmation_until = None
                print(
                    "[bot] no moving boot detected within 5.0 s. The throw may have been missed, "
                    "or the detector needs calibration; no A/D key is held."
                )
            return None, cart_x, None

        previous_vertical_speed = self.last_vertical_speed
        self.last_identity_observation = (now, boot.x, boot.y)
        roof_bounce_transition_hint = bool(
            result is not None
            and result.segment_changed
            and result.transition_reason == "vertical_flip"
            and boot.y > self.catch_y - self.post_bounce_roof_band
        )

        if result is not None and result.segment_changed:
            # Tracker segmentation can also happen after a benign association
            # repair.  Only explicit physical-deflection reasons are allowed
            # to validate the board map or remove a tile from it.  Treating a
            # generic "normal" segment as a brick hit would manufacture map
            # damage and could falsely grant geometry control.
            confirmed_deflection = result.transition_reason in GEOMETRY_DEFLECTION_REASONS
            # A selected deflection starts a fresh local ballistic fit. The
            # rectangle predictor also receives the observed collision point
            # before its route is cleared: this is the online validation gate
            # that prevents an unproven visual map from commanding A/D.
            if self.track and confirmed_deflection:
                _, old_x, old_y = self.track[-1]
                outgoing_vx = outgoing_vy = None
                if result.history and len(result.history) >= 2:
                    t0, x0, y0 = result.history[-2]
                    t1, x1, y1 = result.history[-1]
                    dt = max(t1 - t0, 1e-4)
                    outgoing_vx = (x1 - x0) / dt
                    outgoing_vy = (y1 - y0) / dt
                self.board_raycast.observe_deflection(
                    now=now,
                    x=old_x - self.field_left,
                    y=old_y - self.boot_top,
                    incoming_vx=self.last_boot_fit_vx,
                    incoming_vy=self.last_boot_fit_vy,
                    outgoing_vx=outgoing_vx,
                    outgoing_vy=outgoing_vy,
                )
                self.last_geometry_validation = self.board_raycast.last_validation_status
                self.last_geometry_validation_error_px = self.board_raycast.last_validation_distance
                self.last_geometry_validation_dt_s = self.board_raycast.last_validation_time_error
                self.board_raycast.carve_collision_region(
                    old_x - self.field_left, old_y - self.boot_top
                )
            elif self.track:
                self.last_geometry_validation = "non_collision_segment"
                self.last_geometry_validation_error_px = None
                self.last_geometry_validation_dt_s = None
            else:
                self.last_geometry_validation = "no_prior_track"
                self.last_geometry_validation_error_px = None
                self.last_geometry_validation_dt_s = None
            self._clear_board_prediction_plan()
            self._reset_post_bounce_pursuit()
            if confirmed_deflection:
                self._board_map_refresh_due = now + BOARD_MAP_POST_COLLISION_DELAY_SECONDS
            self._reset_control_track("segment_" + (result.transition_reason or "unknown"))
            self.last_vertical_speed = None
            self.last_target_x = None
            self.last_target_update_time = None
            self.last_raw_landing_x = None
            self.last_window_low = None
            self.last_window_high = None
            self.final_commit_until = 0.0
            self.final_commit_move = None

        self._ingest_control_observation(boot, result, now)

        # Maintain the static collision map independently of the point tracker.
        # Map construction runs in a single worker, so a brick hit cannot stall
        # the A/D decision loop while HSV/distance-transform work is in flight.
        if BOARD_RAYCAST_ENABLED:
            self._maintain_board_map(frame, boot, now)

        self.last_boot_time = now
        self.track_mode = result.mode if result is not None else "tracking"
        self.landing_grace_active = False
        self.landing_grace_notified = False

        vx, vy = self.velocity()
        rebound_reset_speed = BOARD_RAYCAST_REBOUND_RESET_SPEED_REF_PX_S * self.x_scale
        observed_rebound = (
            previous_vertical_speed is not None
            and abs(previous_vertical_speed) >= rebound_reset_speed
            and abs(vy) >= rebound_reset_speed
            and previous_vertical_speed * vy < 0.0
        )
        if observed_rebound:
            # A sign flip not emitted as a tracker segment is still visual proof
            # that the former route ended. Do not let a pending geometry route
            # survive into the new segment.
            self.board_raycast.invalidate_after_deflection()
            self._clear_board_prediction_plan()
            self._board_map_refresh_due = now + BOARD_MAP_POST_COLLISION_DELAY_SECONDS

        raw_vx: Optional[float] = None
        if len(self.track) >= 2:
            t0, x0, _ = self.track[-2]
            t1, x1, _ = self.track[-1]
            raw_dt = t1 - t0
            if 0.0 < raw_dt <= POST_BOUNCE_RAW_VX_MAX_DT_SECONDS:
                raw_vx = (x1 - x0) / raw_dt

        roof_bounce = self._observe_post_bounce_motion(
            now=now,
            boot_y=boot.y,
            vx=vx,
            vy=vy,
            previous_vy=previous_vertical_speed,
            transition_hint=roof_bounce_transition_hint,
            raw_vx=raw_vx,
        )
        if roof_bounce:
            self.angle_sign *= -1
            self.last_target_x = None
            self.final_commit_until = 0.0
            self.final_commit_move = None
        self.last_vertical_speed = vy

        confirmed_motion = self.has_confirmed_motion()
        if self.awaiting_boot_confirmation_until is not None:
            if confirmed_motion:
                self.awaiting_boot_confirmation_until = None
                self.level_has_seen_boot = True
                print("[bot] boot confirmed moving; steering is active")
            elif now > self.awaiting_boot_confirmation_until:
                self.awaiting_boot_confirmation_until = None
                self.release_move()

        if not confirmed_motion and self.armed:
            self._create_launch_geometry_plan(result, now)
            if self._service_launch_plan(cart_x, now):
                return boot, cart_x, self.launch_plan_target

        if not confirmed_motion or not self.armed:
            if self.armed and self._hold_command_during_reacquire(now):
                return boot, cart_x, None
            self.release_move()
            return boot, cart_x, None

        # A real continuous segment now supersedes every speculative launch
        # route. The ordinary direct/validated controller owns the intercept.
        self._clear_launch_plan()

        # Keep the last valid terminal state across the fit attempt.  At a
        # 30-FPS UI cadence a visible duplicate/quantised frame can make the
        # quadratic roof root disappear for one tick; choose_catch_window then
        # returns None and clears parts of this state.
        previous_remaining = self.last_time_to_catch
        previous_low = self.last_window_low
        previous_high = self.last_window_high
        previous_target = self.last_target_x
        previous_prediction_source = self.last_prediction_source

        catch_window = self.choose_catch_window(boot, now)
        if catch_window is None or cart_x is None:
            if self._service_terminal_fit_dropout(
                boot=boot,
                cart_x=cart_x,
                now=now,
                previous_remaining=previous_remaining,
                previous_low=previous_low,
                previous_high=previous_high,
                previous_target=previous_target,
                previous_prediction_source=previous_prediction_source,
            ):
                return boot, cart_x, self.last_target_x
            self.release_move()
            return boot, cart_x, None

        low, high, target_x = catch_window
        self.steer_prediction_window(low, high, cart_x, now)
        return boot, cart_x, target_x

    def draw_debug(
        self,
        frame: np.ndarray,
        boot: Optional[Detection],
        cart_x: Optional[float],
        target_x: Optional[float],
    ) -> np.ndarray:
        # Debug is drawn in the compact capture ROI.
        debug = frame.copy()
        roi_w = self.field_right - self.field_left
        roi_h = self.cart_bottom - self.boot_top
        cv2.rectangle(debug, (0, 0), (roi_w - 1, self.boot_bottom - self.boot_top - 1), (80, 190, 80), 1)
        catch_local_y = self.catch_y - self.boot_top
        cv2.line(debug, (0, catch_local_y), (roi_w - 1, catch_local_y), (0, 255, 255), 1)
        if boot is not None:
            x0 = int(boot.x - self.field_left - boot.w / 2)
            y0 = int(boot.y - self.boot_top - boot.h / 2)
            cv2.rectangle(debug, (x0, y0), (x0 + boot.w, y0 + boot.h), (0, 255, 0), 2)
            cv2.circle(debug, (int(boot.x - self.field_left), int(boot.y - self.boot_top)), 4, (0, 255, 0), -1)
        if cart_x is not None:
            local_x = int(cart_x - self.field_left)
            cv2.line(debug, (local_x, self.cart_top - self.boot_top), (local_x, roi_h - 1), (0, 0, 255), 2)
        if target_x is not None:
            local_x = int(target_x - self.field_left)
            cv2.line(debug, (local_x, self.cart_top - self.boot_top), (local_x, roi_h - 1), (255, 255, 0), 2)
        motion = "MOVING" if self.has_confirmed_motion() else "WAITING"
        status = "ARMED" if self.armed else "DISARMED"
        launch = " / WAIT BOOT" if self.awaiting_boot_confirmation_until is not None else ""
        launch += f" / {self.track_mode.upper()}"
        coast = " / ROOF GRACE" if self.landing_grace_active else ""
        cart_vx = self.cart_velocity(time.monotonic())
        cv2.putText(debug, f"{status} / {motion}{launch}{coast}", (15, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 1)
        edge = "RIGHT WALL" if self.edge_hold > 0 else ("LEFT WALL" if self.edge_hold < 0 else "normal")
        cv2.putText(debug, f"cart v={cart_vx:.0f} input={self.current_move or 'release'} / {self.last_decision} / {edge}", (15, 57), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (0, 255, 255), 1)
        cv2.putText(debug, f"brake={self.planner_choice} v={self.control_velocity:.0f} stop={self.control_stop_x if self.control_stop_x is not None else 0:.0f}", (15, 79), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (255, 220, 80), 1)
        return debug


def run_test_image(bot: BootBot, image_path: Path, output_path: Path) -> int:
    frame = cv2.imread(str(image_path))
    if frame is None:
        print(f"Could not read image: {image_path}", file=sys.stderr)
        return 2

    # A live detector needs two different frames; this offline path deliberately
    # uses the preview-only colour heuristic and validates the geometry/cart.
    boot = bot.detect_boot_static_preview(frame)
    roi = frame[bot.boot_top:bot.cart_bottom, bot.field_left:bot.field_right]
    cart_x = bot.detect_cart_x(roi)
    debug = bot.draw_debug(roi, boot, cart_x, None)
    cv2.imwrite(str(output_path), debug)
    if boot is None:
        print(f"No compact boot-colour sprite found; cart x={cart_x}; debug={output_path}")
        return 1
    print(f"Preview boot: x={boot.x:.0f}, y={boot.y:.0f}; cart x={cart_x}; debug={output_path}")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="External visual controller for Dota 2 Boot Breaker.")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument("--monitor", type=int, default=1, help="Monitor index (normally 1 = primary).")
    parser.add_argument(
        "--capture-backend",
        choices=("auto", "dxcam", "mss"),
        default="auto",
        help="Screen capture backend. auto prefers DXcam on Windows and falls back to mss.",
    )
    parser.add_argument(
        "--capture-fps",
        type=int,
        default=60,
        help="Screen sampling rate. For fps_max_ui 30 use 60; duplicate UI frames are gated.",
    )
    parser.add_argument(
        "--ui-fps",
        type=int,
        choices=(30, 180),
        default=30,
        help="Dota fps_max_ui physics profile. The public release is calibrated for 30; 180 is legacy-only.",
    )
    parser.add_argument(
        "--trace-dir",
        type=Path,
        default=Path("traces"),
        help="Directory for per-level CSV traces (default: ./traces).",
    )
    parser.add_argument("--no-trace", action="store_true", help="Disable CSV trace writing.")
    parser.add_argument(
        "--allow-unsupported-resolution",
        action="store_true",
        help="Run on an uncalibrated aspect ratio/resolution at your own risk.",
    )
    parser.add_argument("--dry-run", action="store_true", help="Never send keyboard input.")
    parser.add_argument("--debug", action="store_true", help="Show a debug preview; use only with --dry-run.")
    parser.add_argument("--test-image", type=Path, help="Analyse one screenshot instead of the live monitor.")
    parser.add_argument("--output", type=Path, default=Path("boot_bot_debug.png"), help="Debug image path for --test-image.")
    args = parser.parse_args()
    configure_runtime_profile(args.ui_fps)

    if args.test_image:
        test_frame = cv2.imread(str(args.test_image))
        if test_frame is None:
            print(f"Could not read image: {args.test_image}", file=sys.stderr)
            return 2
        test_h, test_w = test_frame.shape[:2]
        geometry = ScreenGeometry(test_w, test_h)
        bot = BootBot(geometry, dry_run=True, trace_enabled=False)
        return run_test_image(bot, args.test_image, args.output)

    with mss.mss() as sct:
        if args.monitor <= 0 or args.monitor >= len(sct.monitors):
            print(f"Invalid monitor {args.monitor}. Available: 1..{len(sct.monitors) - 1}", file=sys.stderr)
            return 2
        monitor = sct.monitors[args.monitor]
        geometry = ScreenGeometry(monitor["width"], monitor["height"])
        support, support_message = geometry.compatibility()
        if support == "unsupported" and not args.allow_unsupported_resolution:
            print(
                f"Unsupported monitor geometry {geometry.width}×{geometry.height}: {support_message}",
                file=sys.stderr,
            )
            print("Use --allow-unsupported-resolution only for calibration/testing.", file=sys.stderr)
            return 2
        print(f"Resolution support: {support} — {support_message}")
        bot = BootBot(
            geometry,
            dry_run=args.dry_run,
            trace_dir=args.trace_dir,
            trace_enabled=not args.no_trace,
        )
        frame_gate = UIFrameGate(
            heartbeat_seconds=0.12 if args.ui_fps == 30 else 0.06,
            expected_fps=float(args.ui_fps),
        )

        if args.debug and not args.dry_run:
            print("For safety, --debug requires --dry-run (the debug window would steal Dota focus).", file=sys.stderr)
            return 2

        # Capture only the game board plus the cart, not the entire desktop.
        # This processes far fewer pixels than full-screen capture and
        # avoids the old 20–24 FPS tracker loop.
        capture = {
            "left": monitor["left"] + bot.field_left,
            "top": monitor["top"] + bot.boot_top,
            "width": bot.capture_width,
            "height": bot.cart_bottom - bot.boot_top,
        }
        print("Ready. Dota must be focused. F6 = start level 1, F7 = arm/disarm, F8 = exit.")
        print(
            "F6 sends the two normal Space presses; if Dota ignores both, v0.72 retries a bounded rescue pair. "
            "The next level still auto-starts 5.5s after a dark transition."
        )
        camera = None
        use_dxcam = False
        wants_dxcam = args.capture_backend in ("auto", "dxcam")
        if wants_dxcam and dxcam is not None:
            try:
                camera = dxcam.create(
                    output_idx=max(0, args.monitor - 1),
                    output_color="BGR",
                    max_buffer_len=4,
                )
                region = (
                    bot.field_left,
                    bot.boot_top,
                    bot.field_left + bot.capture_width,
                    bot.cart_bottom,
                )
                camera.start(
                    region=region,
                    target_fps=max(30, min(240, args.capture_fps)),
                    video_mode=False,
                )
                use_dxcam = True
            except Exception as exc:
                if camera is not None:
                    try:
                        camera.release()
                    except Exception:
                        pass
                camera = None
                if args.capture_backend == "dxcam":
                    print(f"DXcam could not start: {exc}", file=sys.stderr)
                    return 2
                print(f"[bot] DXcam unavailable ({exc}); falling back to mss")
        elif args.capture_backend == "dxcam":
            print("DXcam is not installed. Run: pip install -r requirements.txt", file=sys.stderr)
            return 2

        backend_name = f"DXcam @ {max(30, min(240, args.capture_fps))} FPS" if use_dxcam else "mss"
        print(
            f"Monitor {args.monitor}: {geometry.width}×{geometry.height}; "
            f"capture ROI={capture['width']}×{capture['height']}; backend={backend_name}; dry_run={args.dry_run}"
        )
        print(
            f"Physics profile={bot.runtime_profile} (fps_max_ui {args.ui_fps}); "
            f"cart model a={bot.cart_drive_accel:.0f}, coast={bot.cart_coast_decel:.0f}, vmax={bot.cart_max_speed:.0f} px/s"
        )
        keyboard.add_hotkey("f6", bot.start_round)
        keyboard.add_hotkey("f7", bot.toggle)
        keyboard.add_hotkey("f8", bot.stop)

        try:
            while bot.running:
                cycle_started = time.perf_counter()
                if use_dxcam:
                    frame = camera.get_latest_frame()
                    if frame is None:
                        continue
                else:
                    frame = np.asarray(sct.grab(capture))[:, :, :3]  # BGRA -> BGR, alpha dropped
                captured_at = time.perf_counter()
                now = time.monotonic()
                gate = frame_gate.inspect(frame, now)
                if not gate.process:
                    # The game state itself has not advanced. Keeping the
                    # existing key state is more correct than feeding a fake
                    # motion miss into the tracker.
                    if not use_dxcam:
                        time.sleep(0.001)
                    continue
                with bot.lock:
                    bot.ui_frame_estimated_fps = gate.estimated_fps
                    bot.ui_frame_change_mean = gate.change_mean
                    bot.ui_frame_changed_fraction = gate.changed_fraction
                    bot.ui_frame_max_difference = gate.max_difference
                    bot.ui_frame_heartbeat = gate.heartbeat
                    bot.ui_duplicate_frames_skipped = gate.duplicate_count
                    update_started = time.perf_counter()
                    boot, cart_x, target_x = bot.update(frame, now)
                    updated_at = time.perf_counter()
                    bot.last_capture_ms = (captured_at - cycle_started) * 1000.0
                    bot.last_update_ms = (updated_at - update_started) * 1000.0
                    bot.last_cycle_ms = (updated_at - cycle_started) * 1000.0
                    bot._write_trace(now, boot, cart_x, target_x)
                    debug = bot.draw_debug(frame, boot, cart_x, target_x) if args.debug else None
                if debug is not None:
                    preview = cv2.resize(debug, None, fx=0.7, fy=0.7)
                    cv2.imshow("Boot Bot debug — F8 to stop", preview)
                    cv2.waitKey(1)
                if not use_dxcam:
                    time.sleep(0.001)
        except KeyboardInterrupt:
            pass
        finally:
            if camera is not None:
                try:
                    camera.stop()
                except Exception:
                    pass
                try:
                    camera.release()
                except Exception:
                    pass
            bot.stop()
            keyboard.unhook_all_hotkeys()
            cv2.destroyAllWindows()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
