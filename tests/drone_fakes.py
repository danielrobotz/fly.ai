"""Fake hardware for drone.autonomy.Mission. No MuJoCo and no PX4.

The pieces implement the interfaces Mission actually calls:

  core.Vehicle, MotionSensor, Battery, Dock, Camera
  localize.Localizer
  land.PadFinder

A test scripts three things on the shared Rig: the battery reading (including
None), whether the pad is in view, and how many touchdowns miss the contacts.
Altitude, motion and touchdown itself are not scripted. The vehicle integrates
Command, and the real Lander decides when a touchdown happens.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

_DRONE = Path(__file__).resolve().parents[1] / "drone"
if str(_DRONE) not in sys.path:
    sys.path.insert(0, str(_DRONE))

from autonomy.core import Battery, Camera, Command, Dock, Hardware, Motion, MotionSensor, Pose, Vehicle, wrap
from autonomy.energy import EnergyPolicy
from autonomy.land import PadFinder
from autonomy.localize import Localizer
from autonomy.mission import Mission, MissionConfig
from autonomy.patrol import Route
from autonomy.report import Reporter
from autonomy.steer import PlainSteer, Steerer


class Rig:
    """World the fake parts share. Tests write the scripted fields between ticks."""

    def __init__(self, period: float = 0.05, home: tuple[float, float] = (0.0, 0.0)):
        self.period = float(period)
        self.home = np.asarray(home, float)
        self.t = 0.0
        self.x, self.y, self.z = float(self.home[0]), float(self.home[1]), 0.0
        self.heading = 0.0
        self.parked = True
        self.last_cmd = Command()
        self.sigma = 0.05
        self.battery: float | None = 1.0
        self.battery_at = None  # optional callable(rig) -> float | None, overrides battery
        self.seen_level: float | None = None
        self.pad_visible = True
        self.contacts = 0.2  # m, same contact radius as the sim dock
        self.misses_left = 0
        self.reject_contact = False
        self.takeoffs: list[tuple[float, float]] = []  # (t, height)
        self.landings: list[tuple[float, float, float]] = []  # (t, x, y)


class FakeVehicle(Vehicle):
    def __init__(self, rig: Rig):
        self.rig = rig
        self.period = rig.period

    @property
    def t(self) -> float:
        return self.rig.t

    def tick(self, cmd: Command) -> None:
        rig = self.rig
        rig.last_cmd = cmd
        if not rig.parked:
            dt = rig.period
            c, s = np.cos(rig.heading), np.sin(rig.heading)
            rig.x += float(c * cmd.forward * dt)
            rig.y += float(s * cmd.forward * dt)
            rig.z = max(0.0, rig.z + cmd.climb * dt)
            rig.heading = wrap(rig.heading + cmd.yaw_rate * dt)
        rig.t = round(rig.t + rig.period, 6)

    def land_on_dock(self) -> None:
        """Motors off. The drone is on the ground, on the pad only if the dock says so."""
        rig = self.rig
        rig.parked = True
        rig.z = 0.0
        rig.landings.append((rig.t, rig.x, rig.y))
        away = float(np.hypot(rig.x - rig.home[0], rig.y - rig.home[1]))
        rig.reject_contact = bool(rig.misses_left > 0 and away <= rig.contacts)
        if rig.reject_contact:
            rig.misses_left -= 1

    def take_off(self, height: float) -> None:
        """Motors on, lift to `height` metres (core.Vehicle)."""
        rig = self.rig
        rig.parked = False
        rig.reject_contact = False
        rig.z = float(height)
        rig.takeoffs.append((rig.t, float(height)))


class FakeMotion(MotionSensor):
    def __init__(self, rig: Rig):
        self.rig = rig

    def read(self) -> Motion:
        rig = self.rig
        if rig.parked:
            return Motion(0.0, 0.0, 0.0, rig.heading, 0.0, rig.t)
        cmd = rig.last_cmd
        return Motion(cmd.forward, 0.0, cmd.yaw_rate, rig.heading, rig.z, rig.t)


class FakeBattery(Battery):
    def __init__(self, rig: Rig, dock: Dock):
        self.rig = rig
        self.dock = dock

    def level(self) -> float | None:
        rig = self.rig
        value = rig.battery_at(rig) if rig.battery_at is not None else rig.battery
        rig.seen_level = value
        return value

    def charging(self) -> bool:
        return self.dock.docked()


class FakeDock(Dock):
    def __init__(self, rig: Rig):
        self.rig = rig

    def docked(self) -> bool:
        rig = self.rig
        if not rig.parked or rig.reject_contact:
            return False
        return float(np.hypot(rig.x - rig.home[0], rig.y - rig.home[1])) <= rig.contacts


class FakeDownCamera(Camera):
    def frame(self) -> np.ndarray | None:
        return np.zeros((8, 8, 3), np.uint8)


class FakeLocalizer(Localizer):
    """Reports the vehicle's position. Tests set rig.sigma when the fix should be lost.

    predict/correct are accepted and do not invent a second position: the vehicle
    already integrated the command, and this localizer is a perfect fix plus a
    scripted uncertainty. Lost-position is the mission reading sigma, not a Kalman filter.
    """

    def __init__(self, rig: Rig):
        self.rig = rig

    def predict(self, m: Motion, dt: float) -> None:
        return None

    def correct(self, fix) -> None:
        return None

    def pose(self) -> Pose:
        rig = self.rig
        return Pose(rig.x, rig.y, rig.z, rig.heading, rig.t, rig.sigma)

    def reset(self, x: float = 0.0, y: float = 0.0, heading: float = 0.0) -> None:
        self.rig.x = float(x)
        self.rig.y = float(y)
        self.rig.heading = float(heading)


class FakePadFinder(PadFinder):
    """Pad offset in the body frame, or None when the test says it is out of view."""

    needs_frame = True

    def __init__(self, rig: Rig):
        self.rig = rig

    def find(self, frame, pose: Pose, camera) -> np.ndarray | None:
        if not self.rig.pad_visible:
            return None
        d = self.rig.home - pose.xy
        c, s = np.cos(pose.heading), np.sin(pose.heading)
        return np.array([c * d[0] + s * d[1], -s * d[0] + c * d[1]])


def build(route: Route, *, cfg: MissionConfig | None = None, energy: EnergyPolicy | None = None,
          steer: Steerer | None = None, period: float = 0.05, pad_visible: bool = True,
          misses: int = 0) -> tuple[Mission, Rig]:
    """A Mission on fake hardware, sitting on the dock at home."""
    rig = Rig(period=period)
    rig.pad_visible = pad_visible
    rig.misses_left = misses
    dock = FakeDock(rig)
    hw = Hardware(
        vehicle=FakeVehicle(rig),
        motion=FakeMotion(rig),
        battery=FakeBattery(rig, dock),
        dock=dock,
        down_camera=FakeDownCamera(),
    )
    mission = Mission(
        hw, FakeLocalizer(rig), route, steer or PlainSteer(), energy or EnergyPolicy(flight_time=800.0, cruise=2.0),
        detectors=[], pad=FakePadFinder(rig), reporter=Reporter(), cfg=cfg or MissionConfig(), home=rig.home.copy(),
    )
    return mission, rig
