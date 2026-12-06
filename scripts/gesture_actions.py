"""Pure gesture decision logic. This module never calls OS input APIs."""
from dataclasses import dataclass
import math

import numpy as np


@dataclass(frozen=True)
class Action:
    kind: str
    value: tuple = ()


def screen_point(tip, rect, margin):
    left, top, width, height = rect
    span = 1 - 2 * margin
    x, y = (min(1.0, max(0.0, (v - margin) / span)) for v in tip)
    return round(left + x * (width-1)), round(top + y * (height-1))


def index_tip(mask, min_aspect, min_up):
    """Return a normalized fingertip for the dominant, narrow, upward mask end."""
    binary = np.asarray(mask) > 0
    h, w = binary.shape
    y, x = np.nonzero(binary)
    if len(x) < max(70, w*h*0.001):
        return None
    if min(x.min(), y.min()) == 0 or x.max() == w-1 or y.max() == h-1:
        return None
    points = np.column_stack((x, y))
    center = points.mean(0)
    values, vectors = np.linalg.eigh(np.cov(points.T))
    if values[0] <= 0 or values[1] / values[0] < min_aspect**2:
        return None
    axis = vectors[:, 1]
    if abs(axis[1]) < min_up:
        return None
    if axis[1] > 0:
        axis = -axis
    along = (points-center) @ axis
    side = (points-center) @ np.array([-axis[1], axis[0]])
    length = float(np.ptp(along))
    if length < max(12, h*.035):
        return None
    cap = along >= along.max() - max(1.5, length*.035)
    distal = (along > along.max()-length*.26) & (along < along.max()-length*.08)
    middle = abs(along) < length*.15
    if distal.sum() < 5 or middle.sum() < 10 or np.ptp(side[distal]) > .8*np.ptp(side[middle]):
        return None
    tip = points[cap].mean(0)
    return float(tip[0]/(w-1)), float(tip[1]/(h-1))


class Controller:
    def __init__(self, config, *, manage_pointer=True):
        self.c = config
        self.manage_pointer = manage_pointer
        self.last_time = None
        self.reset()

    def reset(self):
        self.stable = self.candidate = None
        self.frames = 0
        self.started = 0
        self.click_deadline = None
        self.next_scroll = 0
        self.pointer = None
        self.track = None
        self.one_seen = None
        self.origin_tip = None
        self.motion_ready = False
        self.track_continuous = False

    def step(self, now, label, tip=None, *, track=None, state=None):
        self.track_continuous = False
        previous_time = self.last_time
        if self.last_time is not None and (now <= self.last_time or now-self.last_time > self.c["max_gap_seconds"]):
            self.reset()
        self.last_time = now
        if self.c.get("tracked_click") and track is not None:
            previous_track = self.track
            continuous = (previous_track is not None and previous_time is not None
                          and 0 < now-previous_time <= .14
                          and previous_track[3] == track[3]
                          and math.dist(previous_track[:2],track[:2]) <= .60*min(previous_track[2],track[2])
                          and .65 <= track[2]/previous_track[2] <= 1.55)
            if previous_track is not None and not continuous:
                self.reset()
            self.track = track
            self.track_continuous = continuous
            if self.one_seen is not None and now-self.one_seen > self.c["click_transition_seconds"]:
                self.one_seen = None
        elif self.c.get("tracked_click") and self.track is not None:
            self.reset()
        if label not in ("one", "fist", "peace", "palm") or (label == "one" and tip is None):
            if track is not None and self.one_seen is not None and state in (
                    "unstable_tip","tip_disagreement","guard_ambiguous_pose","guard_no_agreeing_mask"):
                self.stable = self.candidate = self.pointer = self.origin_tip = None
                self.motion_ready = False
                self.frames = 0
                return []
            self.reset()
            return []
        if label != self.candidate:
            prior = self.stable
            self.stable = None
            self.candidate = label
            self.started, self.frames = now, 1
            self.click_deadline = now+self.c["click_transition_seconds"] if prior == "one" and label == "fist" else None
            self.next_scroll = 0
            if label != "one":
                self.pointer = None
                self.origin_tip = None
                self.motion_ready = False
        else:
            self.frames += 1
        dwell = self.c.get("peace_stable_seconds",self.c["stable_seconds"]) if label=="peace" else self.c["stable_seconds"]
        if self.frames < self.c["stable_frames"] or now-self.started < dwell:
            return []
        newly_stable = self.stable != label
        self.stable = label
        if label == "one":
            if not self.manage_pointer:
                if track is not None:
                    self.one_seen = now
                return []
            if self.pointer is not None and math.dist(self.pointer, tip) > self.c["max_tip_jump"]:
                self.reset()
                return []
            a = self.c["smooth_alpha"]
            self.pointer = tip if self.pointer is None else tuple((1-a)*x+a*y for x,y in zip(self.pointer,tip))
            if track is not None:
                self.one_seen = now
            if self.origin_tip is None:
                self.origin_tip = tip
            if not self.motion_ready:
                self.motion_ready = math.dist(self.origin_tip,tip) >= self.c.get("move_onset_distance",0)
            if not self.motion_ready:
                return []
            return [Action("move", self.pointer)]
        if label == "fist":
            tracked = self.c.get("tracked_click")
            armed = (self.one_seen is not None and track is not None if tracked else
                     self.click_deadline is not None and now <= self.click_deadline)
            if newly_stable and armed:
                self.one_seen = None
                self.click_deadline = None
                return [Action("click")]
            return []
        self.one_seen = None
        if now >= self.next_scroll:
            self.next_scroll = now+self.c["scroll_interval_seconds"]
            return [Action("scroll_up" if label == "peace" else "scroll_down")]
        return []

    def evidence(self):
        return {"stable":self.stable,"candidate":self.candidate,"frames":self.frames,
                "candidate_since":self.started,"last_stable_one":self.one_seen,
                "track":self.track,"track_continuous":self.track_continuous,
                "motion_ready":self.motion_ready}
