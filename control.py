"""Actuator-aware predictive controller for the Boot Bash cart.

The controller evaluates A / release / D through the same calibrated 1D cart
model that the live bot can actually execute.  It deliberately separates two
facts that were conflated in older revisions:

* A key must stay down long enough to be a meaningful DirectInput command.
  That is a *transport commitment* and blocks a new command for a short time.
* Once a command has been accepted by the game, the visible cart starts
  responding immediately.  The old controller incorrectly treated the
  measured time until a velocity fit crossed a threshold as a fixed plant
  delay, then also pretended that every command automatically released after
  85 ms.  Both assumptions were false for the live stateful key transport.

At every frame this class therefore simulates the currently executable command
schedule: a fresh key may be committed for its remaining minimum hold, a real
A<->D transition includes only the actual neutral gap sent by ``set_move()``,
and the selected command remains held through the contact horizon unless a
later frame genuinely changes it.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional


LEFT = "a"
RIGHT = "d"


@dataclass(frozen=True)
class ControlChoice:
    move: Optional[str]
    score_left: float
    score_release: float
    score_right: float
    horizon: float
    predicted_x: float
    predicted_v: float
    command_locked: bool = False
    lock_remaining: float = 0.0
    release_locked: bool = False
    release_lock_remaining: float = 0.0


class PredictiveCartController:
    """Receding-horizon controller matched to the bot's input transport."""

    def __init__(
        self,
        *,
        min_x: float,
        max_x: float,
        accel: float,
        coast_decel: float,
        max_speed: float,
        input_latency: float = 0.0,
        action_horizon: float = 0.085,
        integration_step: float = 0.005,
        minimum_command_hold: Optional[float] = None,
        minimum_release_hold: Optional[float] = None,
        reverse_neutral: float = 0.0,
        terminal_neutral_horizon: float = 0.20,
        terminal_time_uncertainty: float = 0.035,
        terminal_velocity_uncertainty_fraction: float = 0.18,
        terminal_velocity_uncertainty_floor: float = 90.0,
        terminal_position_uncertainty: float = 2.0,
        terminal_inside_margin: float = 1.5,
    ) -> None:
        self.min_x = min_x
        self.max_x = max_x
        self.accel = accel
        self.coast_decel = coast_decel
        self.max_speed = max_speed
        # Preserve the measured value as a diagnostic/calibration attribute.
        # It is intentionally *not* inserted as plant dead time below.
        self.input_latency = max(0.0, float(input_latency))
        # ``input_latency`` remains the backwards-compatible default for old
        # callers that did not pass an explicit command commitment.
        self.minimum_command_hold = max(
            0.0,
            float(self.input_latency if minimum_command_hold is None else minimum_command_hold),
        )
        # Releasing a key only needs it to have been visibly accepted. A later
        # opposite direction needs the slightly longer commitment used to avoid
        # A/D chatter.  Treating both as the same 100-ms lock made a legal
        # 94-ms coast request wait another 31-47 ms for the next video frame.
        self.minimum_release_hold = max(
            0.0,
            float(self.minimum_command_hold if minimum_release_hold is None else minimum_release_hold),
        )
        self.action_horizon = action_horizon
        self.integration_step = integration_step
        self.reverse_neutral = max(0.0, float(reverse_neutral))
        # A fresh opposite-direction key is a comparatively large, stateful
        # action: once sent, the live transport keeps it down for roughly
        # 100 ms.  Near contact that is often riskier than coasting when the
        # neutral trajectory is already safely inside the roof corridor.
        # These bounds are used only to prove that release remains viable
        # under one capture interval of timing error and a conservative cart
        # velocity/centroid error.  They do not weaken normal long-horizon
        # pursuit when neutral is not robustly safe.
        self.terminal_neutral_horizon = max(0.0, float(terminal_neutral_horizon))
        self.terminal_time_uncertainty = max(0.0, float(terminal_time_uncertainty))
        self.terminal_velocity_uncertainty_fraction = max(
            0.0, float(terminal_velocity_uncertainty_fraction)
        )
        self.terminal_velocity_uncertainty_floor = max(
            0.0, float(terminal_velocity_uncertainty_floor)
        )
        self.terminal_position_uncertainty = max(
            0.0, float(terminal_position_uncertainty)
        )
        self.terminal_inside_margin = max(0.0, float(terminal_inside_margin))

    def _advance(self, x: float, v: float, move: Optional[str], dt: float) -> tuple[float, float]:
        u = 1.0 if move == RIGHT else (-1.0 if move == LEFT else 0.0)
        if u == 0.0:
            if abs(v) <= self.coast_decel * dt:
                a = -v / max(dt, 1e-6)
            else:
                a = -self.coast_decel if v > 0.0 else self.coast_decel
        else:
            reversing = abs(v) > 1.0 and ((v > 0.0) != (u > 0.0))
            drag = (-self.coast_decel if v > 0.0 else self.coast_decel) if reversing else 0.0
            a = u * self.accel + drag
        x += v * dt + 0.5 * a * dt * dt
        v += a * dt
        v = max(-self.max_speed, min(self.max_speed, v))
        if x <= self.min_x:
            x = self.min_x
            if v < 0.0:
                v = 0.0
        elif x >= self.max_x:
            x = self.max_x
            if v > 0.0:
                v = 0.0
        return x, v

    def _simulate(
        self,
        *,
        x: float,
        v: float,
        current_move: Optional[str],
        candidate_move: Optional[str],
        total_seconds: float,
        locked_for: float = 0.0,
    ) -> tuple[float, float]:
        """Simulate the command sequence the input layer can really emit.

        ``locked_for`` is non-zero only for a freshly sent key whose minimum
        effective hold has not elapsed.  A direction reversal afterwards has a
        short neutral interval because the real input code sends key-up, waits
        ``REVERSE_NEUTRAL_SECONDS``, then sends the other key-down.  There is
        no automatic post-horizon release: holding a stateful key is the
        default until a later control tick changes it.
        """
        t = 0.0
        lock_until = min(max(0.0, locked_for), max(0.0, total_seconds))
        direct_reversal = (
            current_move is not None
            and candidate_move is not None
            and candidate_move != current_move
        )
        neutral_until = lock_until + (self.reverse_neutral if direct_reversal else 0.0)
        while t < total_seconds:
            dt = min(self.integration_step, total_seconds - t)
            if t < lock_until:
                move = current_move
            elif direct_reversal and t < neutral_until:
                move = None
            else:
                move = candidate_move
            x, v = self._advance(x, v, move, dt)
            t += dt
        return x, v

    @staticmethod
    def _distance_to_interval(x: float, low: float, high: float) -> float:
        if x < low:
            return low - x
        if x > high:
            return x - high
        return 0.0

    def _score(
        self,
        *,
        predicted_x: float,
        predicted_v: float,
        cart_x: float,
        low: float,
        high: float,
        current_move: Optional[str],
        candidate_move: Optional[str],
    ) -> float:
        outside = self._distance_to_interval(predicted_x, low, high)
        # Once inside the roof corridor, bleeding speed matters: a fast cart
        # can leave the roof during the visual occlusion.  Outside the interval
        # distance dominates so the controller still commits when it is truly
        # too far away.
        speed_penalty = 0.020 * abs(predicted_v) if outside <= 18.0 else 0.0
        # Direction changes are not forbidden.  This is only a small tie-break
        # against A/D chatter when trajectories are effectively equivalent.
        change_penalty = 5.0 if (
            current_move is not None
            and candidate_move is not None
            and candidate_move != current_move
        ) else 0.0
        release_penalty = 1.5 if candidate_move is None and abs(cart_x - 0.5 * (low + high)) > 24.0 else 0.0
        return 8.0 * outside + speed_penalty + change_penalty + release_penalty

    def _terminal_release_is_robust(
        self,
        *,
        cart_x: float,
        cart_v: float,
        low: float,
        high: float,
        seconds: float,
    ) -> bool:
        """Prove that coasting catches despite bounded last-frame error.

        The live L1 failure in v0.74 started a new D brake 156 ms before
        contact even though neutral already landed inside the corridor.  The
        choice was based on only a tiny residual-speed score improvement and
        then became a mandatory 100-ms key hold.  A single noisy velocity fit
        therefore turned a safe coast into a miss.

        This guard checks the four timing/velocity corners and both cart
        centroid extremes.  Release is preferred only when *every* neutral
        projection remains inside the usable interval.  If any corner can
        miss, the normal MPC result is kept unchanged.
        """
        if not (0.0 < seconds <= self.terminal_neutral_horizon):
            return False
        velocity_error = max(
            self.terminal_velocity_uncertainty_floor,
            abs(cart_v) * self.terminal_velocity_uncertainty_fraction,
        )
        horizons = {
            max(0.001, seconds - self.terminal_time_uncertainty),
            max(0.001, seconds + self.terminal_time_uncertainty),
        }
        xs = {
            cart_x - self.terminal_position_uncertainty,
            cart_x + self.terminal_position_uncertainty,
        }
        velocities = {cart_v - velocity_error, cart_v + velocity_error}
        safe_low = low + self.terminal_inside_margin
        safe_high = high - self.terminal_inside_margin
        if safe_low > safe_high:
            return False
        for start_x in xs:
            for start_v in velocities:
                for horizon in horizons:
                    predicted_x, _ = self._simulate(
                        x=start_x,
                        v=start_v,
                        current_move=None,
                        candidate_move=None,
                        total_seconds=horizon,
                    )
                    if not (safe_low <= predicted_x <= safe_high):
                        return False
        return True

    def choose(
        self,
        *,
        cart_x: float,
        cart_v: float,
        low: float,
        high: float,
        seconds: Optional[float],
        current_move: Optional[str],
        command_age: Optional[float] = None,
    ) -> ControlChoice:
        """Choose the next executable A / release / D state.

        A fresh drive key has two different transport constraints:
        ``release`` becomes legal once the key-down was meaningful, whereas a
        new opposite key stays blocked until the full command commitment has
        elapsed.  The distinction matters at 30 FPS: otherwise a planner can
        request a coast 6 ms before the full commitment ends, but the input
        layer waits another whole capture period and turns that coast into a
        long unwanted acceleration.
        """
        if high < low:
            low, high = high, low
        if seconds is not None and seconds > 0.0:
            horizon = min(0.85, seconds)
        else:
            # This is retained for backwards-compatible direct callers. Live
            # BootBot routes no-time observations to its separate preview mode.
            horizon = 0.22
        horizon = max(0.001, horizon)

        age = float("inf") if command_age is None else max(0.0, command_age)
        direction_lock_remaining = (
            max(0.0, self.minimum_command_hold - age)
            if current_move is not None
            else 0.0
        )
        release_lock_remaining = (
            max(0.0, self.minimum_release_hold - age)
            if current_move is not None
            else 0.0
        )
        command_locked = direction_lock_remaining > 1e-6
        release_locked = release_lock_remaining > 1e-6

        # Build only commands the live input layer could send now.  Keeping the
        # existing key is always legal; release becomes legal earlier than an
        # A<->D change once its shorter meaningful-key-down threshold passes.
        candidates: list[Optional[str]] = [current_move]
        candidate_locks: dict[Optional[str], float] = {current_move: 0.0}
        if current_move is None:
            candidates = [None, LEFT, RIGHT]
            candidate_locks = {None: 0.0, LEFT: 0.0, RIGHT: 0.0}
        else:
            if not release_locked:
                candidates.append(None)
                candidate_locks[None] = 0.0
            if not command_locked:
                for move in (LEFT, RIGHT):
                    if move not in candidates:
                        candidates.append(move)
                    candidate_locks[move] = 0.0

        scores: dict[Optional[str], float] = {
            LEFT: 1_000_000_000.0,
            None: 1_000_000_000.0,
            RIGHT: 1_000_000_000.0,
        }
        projections: dict[Optional[str], tuple[float, float]] = {}
        for move in candidates:
            px, pv = self._simulate(
                x=cart_x,
                v=cart_v,
                current_move=current_move,
                candidate_move=move,
                total_seconds=horizon,
                locked_for=candidate_locks[move],
            )
            scores[move] = self._score(
                predicted_x=px,
                predicted_v=pv,
                cart_x=cart_x,
                low=low,
                high=high,
                current_move=current_move,
                candidate_move=move,
            )
            projections[move] = (px, pv)

        # Deterministic tie ordering avoids A/D jitter. Existing state wins an
        # exact tie; neutral wins only after that.
        ordered = [current_move, None, LEFT, RIGHT] if current_move is not None else [None, LEFT, RIGHT]
        best = min(ordered, key=lambda move: scores[move])

        # Near contact, do not start a fresh stateful brake merely to reduce
        # residual speed when coasting is already a robust catch.  Restrict the
        # override to a true brake (opposite the measured velocity), never to a
        # pursuit command that is required to reach the corridor.
        best_is_fresh_brake = (
            current_move is None
            and best is not None
            and ((best == RIGHT and cart_v < 0.0) or (best == LEFT and cart_v > 0.0))
        )
        if (
            best_is_fresh_brake
            and seconds is not None
            and self._terminal_release_is_robust(
                cart_x=cart_x,
                cart_v=cart_v,
                low=low,
                high=high,
                seconds=float(seconds),
            )
        ):
            best = None
        px, pv = projections[best]
        return ControlChoice(
            move=best,
            score_left=scores[LEFT],
            score_release=scores[None],
            score_right=scores[RIGHT],
            horizon=horizon,
            predicted_x=px,
            predicted_v=pv,
            command_locked=command_locked,
            lock_remaining=direction_lock_remaining,
            release_locked=release_locked,
            release_lock_remaining=release_lock_remaining,
        )
