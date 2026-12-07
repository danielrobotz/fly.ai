"""State-machine tests for the patrol mission, on fake hardware (issue #207).

No MuJoCo and no PX4. Each test is one path through Mission, judged by the
states it enters, why it left them, and where the vehicle ends up.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from drone_fakes import build  # noqa: E402

from autonomy.energy import EnergyPolicy  # noqa: E402
from autonomy.mission import Mission, MissionConfig  # noqa: E402
from autonomy.patrol import Route  # noqa: E402


class Waypoints(Route):
    """A short route. goal() is None once every point has been reached."""

    def __init__(self, points):
        self.points = [np.asarray(p, float) for p in points]
        self.i = 0

    def goal(self):
        return None if self.i >= len(self.points) else self.points[self.i]

    def advance(self, here, reach: float) -> None:
        g = self.goal()
        if g is not None and float(np.hypot(*(np.asarray(here, float) - g))) < reach:
            self.i += 1

    @property
    def progress(self) -> float:
        return 1.0 if not self.points else min(1.0, self.i / len(self.points))


def _policy(**kw) -> EnergyPolicy:
    base = dict(flight_time=800.0, cruise=2.0, reserve=0.10, margin=1.4, resume_at=0.95)
    base.update(kw)
    return EnergyPolicy(**base)


def _dist(rig) -> float:
    return float(np.hypot(rig.x - rig.home[0], rig.y - rig.home[1]))


def _hypot(x, y) -> float:
    return float(np.hypot(x, y))


def _docked(mission: Mission) -> bool:
    return mission.hw.dock.docked()


def _states(mission: Mission) -> list[str]:
    return ["CHARGE", *[to for _, _, to, _ in mission.log.events]]


def _why(mission: Mission, to: str) -> str | None:
    for _, _, dest, why in reversed(mission.log.events):
        if dest == to:
            return why
    raise AssertionError(f"never entered {to}: {mission.log.events}")


def _run(mission: Mission, rig, done, limit: int = 8000) -> None:
    for _ in range(limit):
        if done():
            return
        mission.tick()
    raise AssertionError(
        f"stuck in {mission.state} at t={rig.t:.2f} xyz=({rig.x:.2f}, {rig.y:.2f}, {rig.z:.2f}) "
        f"search_s={mission.log.search_s:.1f} level={rig.seen_level} events={mission.log.events[-8:]}"
    )


def _closes_on_home(mission: Mission, rig, why: str) -> None:
    """RETURN for `why`, and the vehicle actually starts flying toward the dock."""
    _run(mission, rig, lambda: mission.state == "RETURN")
    assert _why(mission, "RETURN") == why
    d0 = _dist(rig)
    assert d0 > mission.cfg.approach + 1.0
    t0 = rig.t
    while rig.t < t0 + 2.0:
        assert mission.state == "RETURN"
        mission.tick()
    assert _dist(rig) < d0 - 0.4


def test_takeoff_from_the_dock():
    cfg = MissionConfig(first_takeoff=1.5)
    mission, rig = build(Waypoints([(12.0, 0.0)]), cfg=cfg, energy=_policy())

    _run(mission, rig, lambda: rig.t >= cfg.first_takeoff)
    assert mission.state == "CHARGE"
    assert rig.takeoffs == []
    assert rig.z == 0.0 and rig.parked

    _run(mission, rig, lambda: mission.state == "PATROL")
    assert _states(mission) == ["CHARGE", "TAKEOFF", "PATROL"]
    assert rig.t >= cfg.first_takeoff
    assert rig.z > cfg.height - 0.4
    assert len(rig.takeoffs) == 1
    assert not rig.parked


def test_flat_battery_during_takeoff():
    cfg = MissionConfig()
    mission, rig = build(Waypoints([(12.0, 0.0)]), cfg=cfg, energy=_policy())
    flat = {"on": False}

    def level(r):
        # Exactly `emergency`, so the guard's <= is what lets it fire.
        if flat["on"] or r.z > 1.5:
            flat["on"] = True
            return cfg.emergency
        return 1.0

    rig.battery_at = level
    _run(mission, rig, lambda: mission.state == "DOWN")
    assert _states(mission) == ["CHARGE", "TAKEOFF", "EMERGENCY", "DOWN"]
    assert _why(mission, "EMERGENCY") == "battery flat"
    assert mission.log.returns.get("emergency") == 1
    assert rig.z == 0.0 and rig.parked
    # Patrol is entered only once the climb is within 0.4 m of height, so missing it means the climb was cut.
    assert all(evt[2] != "PATROL" for evt in mission.log.events)
    assert mission.log.charges == 0
    for _ in range(5):
        mission.tick()
    assert mission.state == "DOWN"
    assert rig.seen_level == cfg.emergency


def test_return_on_low_battery():
    cfg = MissionConfig()
    energy = _policy()
    mission, rig = build(Waypoints([(30.0, 0.0)]), cfg=cfg, energy=energy)

    def level(r):
        if mission.state == "PATROL" and _dist(r) > 5.0:
            need = energy.needed(_dist(r), r.z, r.sigma)
            mid = (cfg.emergency + need) / 2
            assert cfg.emergency < mid <= need
            return mid
        return 1.0

    rig.battery_at = level
    _closes_on_home(mission, rig, "battery")
    assert mission.log.returns.get("battery") == 1
    assert "EMERGENCY" not in _states(mission)
    assert mission.log.returns.get("emergency") is None


def test_return_when_the_route_is_done():
    mission, rig = build(Waypoints([(8.0, 0.0)]), energy=_policy())
    _closes_on_home(mission, rig, "done")
    assert mission.log.returns.get("done") == 1
    assert mission.route.goal() is None
    assert mission.log.returns.get("battery") is None
    assert mission.log.returns.get("lost") is None


def test_return_when_position_is_lost():
    cfg = MissionConfig()
    mission, rig = build(Waypoints([(30.0, 0.0)]), cfg=cfg, energy=_policy())
    _run(mission, rig, lambda: mission.state == "PATROL" and _dist(rig) > 6.0)
    assert rig.sigma <= cfg.max_sigma
    rig.sigma = cfg.max_sigma + 0.5  # strictly above the cutoff (the check is >)
    _closes_on_home(mission, rig, "lost")
    assert mission.log.returns.get("lost") == 1
    assert mission.pose.sigma > cfg.max_sigma
    assert mission.route.goal() is not None  # it came home because it was lost, not because the route ended


def test_pad_in_view_lands_docks_charges_and_relaunches():
    cfg = MissionConfig()
    energy = _policy()
    mission, rig = build(Waypoints([(8.0, 0.0)]), cfg=cfg, energy=energy)
    started = {}

    def level(r):
        if mission.log.charges >= 1:
            started.setdefault("t", r.t)
            return min(1.0, 0.40 + 0.1 * (r.t - started["t"]))
        if mission.state == "CHARGE":
            return 1.0
        return 0.80  # below resume_at, above the go-home and give-up lines

    rig.battery_at = level
    saw_partial_charge = {"ok": False}

    def relaunched():
        if (mission.log.charges >= 1 and mission.state == "CHARGE"
                and rig.seen_level is not None and rig.seen_level < energy.resume_at):
            saw_partial_charge["ok"] = True
        return len(rig.takeoffs) >= 2 and mission.state == "TAKEOFF"

    _run(mission, rig, relaunched)
    assert _states(mission) == ["CHARGE", "TAKEOFF", "PATROL", "RETURN", "LAND", "CHARGE", "TAKEOFF"]
    assert _why(mission, "RETURN") == "done"
    assert _why(mission, "CHARGE") == "docked"
    assert mission.log.charges == 1
    assert mission.log.landings_missed == 0
    assert saw_partial_charge["ok"]
    assert not rig.parked
    assert len(rig.landings) == 1
    _, lx, ly = rig.landings[0]
    assert _hypot(lx, ly) <= rig.contacts


def test_pad_out_of_view_searches_then_gives_up():
    cfg = MissionConfig()
    energy = _policy()
    mission, rig = build(Waypoints([(6.0, 0.0)]), cfg=cfg, energy=energy, pad_visible=False)
    offer = {}

    def level(r):
        # Full on the dock so it launches. Stay high through a full circuit of the square
        # (past one land_timeout) so a search that restarted would still be over the pad.
        if mission.state == "CHARGE":
            return 1.0
        # The larger ring passes south of the pad. Giving up there means the square kept growing
        # through a whole land_timeout, instead of snapping back to the first leg.
        if (mission.state == "LAND" and mission.log.search_s > cfg.land_timeout
                and r.x > 0 and r.y < -cfg.search_step * 0.5):
            limit = cfg.give_up + cfg.emergency + 1.1 * r.z / cfg.descend / energy.flight_time
            offer["level"] = limit - 0.005
            offer["limit"] = limit
            return offer["level"]
        return 0.85

    rig.battery_at = level
    hist = []

    def trace():
        hist.append((mission.state, rig.x, rig.y, rig.z, mission.log.search_s))
        return mission.state == "DOWN"

    _run(mission, rig, trace, limit=12000)
    assert _states(mission) == ["CHARGE", "TAKEOFF", "PATROL", "RETURN", "LAND", "EMERGENCY", "DOWN"]
    assert _why(mission, "RETURN") == "done"
    assert _why(mission, "EMERGENCY") == "pad not found"
    assert _why(mission, "DOWN") == "emergency landing away from the dock"
    assert mission.log.returns.get("gave_up") == 1

    land = [h for h in hist if h[0] == "LAND"]
    climb = [h for h in land if h[4] == 0.0]
    assert climb, "never climbed with the pad out of view"
    high = [h for h in land if h[3] >= cfg.search_height - 0.5]
    assert high, "never reached search height"
    # Straight up first: still over the approach point when search height is reached.
    assert _hypot(high[0][1], high[0][2]) < cfg.approach + 0.5
    step = cfg.search_step

    def at(pred):
        for i, h in enumerate(land):
            if pred(h):
                return i
        raise AssertionError("square never passed this corner")

    # Corners of the first circuit, then the next larger ring (south of home, east of the pad).
    # A search that restarted every land_timeout would be back over the pad instead.
    east = at(lambda h: h[1] > step * 0.75 and abs(h[2]) < step * 0.4 and h[3] >= cfg.search_height - 0.5)
    north = at(lambda h: h[1] > step * 0.75 and h[2] > step * 0.75)
    west = at(lambda h: h[1] < -step * 0.75 and h[2] > step * 0.5)
    outer = at(lambda h: h[1] > 0 and h[2] < -step * 0.5 and h[4] > cfg.land_timeout)
    assert east < north < west < outer

    assert offer["level"] > cfg.emergency
    assert offer["level"] <= offer["limit"]
    assert offer["limit"] - offer["level"] < 0.02
    assert not _docked(mission)
    assert mission.log.charges == 0
    assert _dist(rig) > rig.contacts


def test_missed_pad_retakes_off_and_lands():
    mission, rig = build(Waypoints([(6.0, 0.0)]), energy=_policy(), misses=1)
    _run(mission, rig, lambda: mission.log.charges >= 1)
    assert _states(mission) == ["CHARGE", "TAKEOFF", "PATROL", "RETURN", "LAND", "LAND", "CHARGE"]
    assert _why(mission, "LAND") == "missed pad"
    assert _why(mission, "CHARGE") == "docked"
    assert mission.log.landings_missed == 1
    assert mission.log.charges == 1
    # The retry is take_off while staying in LAND, then a second touchdown that docks.
    assert len(rig.takeoffs) == 2
    assert len(rig.landings) == 2
    t_up, t_down = [t for t, _ in rig.takeoffs], [t for t, _, _ in rig.landings]
    # The retry is ordered with the missed touchdown, then it is airborne again before the docking one.
    assert t_up[0] < t_down[0] <= t_up[1] < t_down[1]
    assert all(_hypot(x, y) <= rig.contacts for _, x, y in rig.landings)
    assert rig.parked
    assert _docked(mission)


def test_emergency_landing_away_from_the_dock():
    cfg = MissionConfig()
    mission, rig = build(Waypoints([(25.0, 0.0)]), cfg=cfg, energy=_policy())

    def level(r):
        if _dist(r) > 8.0:
            return cfg.emergency
        return 1.0

    rig.battery_at = level
    spot = {}

    def landed():
        if mission.state == "EMERGENCY" and "xy" not in spot:
            spot["xy"] = (rig.x, rig.y)
        return mission.state == "DOWN"

    _run(mission, rig, landed)
    assert _why(mission, "EMERGENCY") == "battery flat"
    assert _why(mission, "DOWN") == "emergency landing away from the dock"
    assert mission.log.returns.get("emergency") == 1
    assert "LAND" not in _states(mission)
    assert _dist(rig) > 7.0
    assert _hypot(rig.x - spot["xy"][0], rig.y - spot["xy"][1]) < 0.5  # came down where it was
    assert not _docked(mission)
    assert mission.log.charges == 0
    for _ in range(5):
        mission.tick()
    assert mission.state == "DOWN"
    assert _dist(rig) > 7.0


def test_unknown_battery_does_not_take_off():
    cfg = MissionConfig()
    mission, rig = build(Waypoints([(12.0, 0.0)]), cfg=cfg, energy=_policy())
    rig.battery = None
    _run(mission, rig, lambda: rig.t > cfg.battery_unknown_grace + 5.0)
    assert mission.state == "CHARGE"
    assert _states(mission) == ["CHARGE"]
    assert rig.takeoffs == []
    assert rig.parked and rig.z == 0.0
    assert rig.seen_level is None


def test_unknown_battery_returns_home_after_grace():
    cfg = MissionConfig()
    mission, rig = build(Waypoints([(40.0, 0.0)]), cfg=cfg, energy=_policy())
    drop = 20.0

    def level(r):
        return None if r.t >= drop else 1.0

    rig.battery_at = level
    _run(mission, rig, lambda: rig.t >= drop - rig.period)
    assert mission.state == "PATROL"
    assert _dist(rig) > cfg.approach + 2.0
    assert rig.seen_level == 1.0

    # A dropout shorter than the grace period is ridden out.
    _run(mission, rig, lambda: rig.t >= drop + cfg.battery_unknown_grace)
    assert mission.state == "PATROL"
    assert rig.seen_level is None

    _run(mission, rig, lambda: mission.state == "RETURN")
    assert _why(mission, "RETURN") == "battery"
    assert mission.log.returns.get("battery") == 1
    assert rig.t > drop + cfg.battery_unknown_grace
    assert rig.t < drop + cfg.battery_unknown_grace + 0.2
    d0 = _dist(rig)
    t0 = rig.t
    while rig.t < t0 + 2.0:
        assert mission.state == "RETURN"  # unknown is not an emergency descent
        mission.tick()
    assert _dist(rig) < d0 - 0.4
