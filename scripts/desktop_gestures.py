"""Desktop-only pose rules and mouse actions using the existing hand mask."""

from collections import deque
import math

import numpy as np
from PIL import Image

from gesture_actions import Action, Controller


CLICK_GESTURES = {"thumbs_up": "double_click", "joined_two": "right_click"}
AIM_CLICKS = {"fist": "click", "thumbs_up": "double_click"}
LEFT_HOLD_POSE = "spread_three"


def cosine(a, b):
    return float(np.dot(a, b) / max(1e-6, np.linalg.norm(a) * np.linalg.norm(b)))


def index_geometry(points):
    base, pip, dip, tip = points[5:9]
    palm = points[[0, 5, 9, 13, 17]].mean(axis=0)
    span = max(1, np.linalg.norm(points[0] - points[9]))
    joint_alignment = min(cosine(pip - base, dip - pip), cosine(dip - pip, tip - dip))
    return (float(np.linalg.norm(tip - palm) / span), cosine(pip - base, tip - dip),
            tuple(float(v) for v in tip), joint_alignment)


def one_mask_spills(mask, points):
    """Find significant foreground beside the index finger past its middle joint."""
    span = np.linalg.norm(points[0] - points[9])
    axis = points[8] - points[6]
    axis /= max(1, np.linalg.norm(axis))
    rows, cols = np.nonzero(mask)
    x, y = cols - points[6, 0], rows - points[6, 1]
    ahead = x*axis[0] + y*axis[1] > 0
    distance = np.abs(y*axis[0] - x*axis[1])
    return np.count_nonzero(ahead & (distance > .16*span)) > .038*span**2


def one_foreground(frame, domain, points, raw):
    """Constrain an existing foreground prediction and localize its index tip."""
    cv2 = domain.guard.cv2
    span = np.linalg.norm(points[0] - points[9])
    if span < 12:
        return None
    width, height = frame.size
    if not np.all((points[5:9] >= 3) & (points[5:9] < [width-3, height-3])):
        return None
    x0, y0, x1, y1 = domain.guard.region(points, frame.size, 1.55)
    local = np.round(points - [x0, y0]).astype(np.int32)
    allowed = np.zeros((y1-y0, x1-x0), dtype=np.uint8)
    palm = cv2.convexHull(local[[0, *range(1, 6), *range(9, 21)]])
    cv2.fillConvexPoly(allowed, palm, 255)
    radius = max(3, round(.105 * span))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*radius+1, 2*radius+1))
    allowed = cv2.dilate(allowed, kernel)
    cv2.polylines(allowed, [local[5:9]], False, 255, thickness=2*radius+1)
    foreground = np.zeros((height, width), dtype=np.uint8)
    foreground[y0:y1, x0:x1] = np.asarray(raw)[y0:y1, x0:x1] & allowed
    mask = domain.guard.refine(Image.fromarray(foreground), points, "one")
    if mask is None:
        return None
    pixels = np.asarray(mask)
    for joint in (6, 7, 8):
        x, y = np.round(points[joint]).astype(int)
        r = radius + 1
        if np.count_nonzero(pixels[max(0,y-r):y+r+1, max(0,x-r):x+r+1]) < r:
            return None
    x, y = np.round(points[8]).astype(int)
    left, top = max(0, x-radius), max(0, y-radius)
    rows, cols = np.nonzero(pixels[top:y+radius+1, left:x+radius+1])
    candidates = np.column_stack((cols+left, rows+top))
    if not len(candidates):
        return None
    distal = points[8] - points[7]
    extent = (candidates - points[8]) @ distal / max(1, np.linalg.norm(distal))
    tip = candidates[extent >= extent.max()-2].mean(axis=0) / [width-1, height-1]
    return mask, tuple(float(x) for x in tip)


def click_pose(points, three=None):
    palm_width = np.linalg.norm(points[5] - points[17])
    if three is not None:
        three.update(palm_width_px=float(palm_width), rejection="small_palm")
    if palm_width < 8:
        return None
    extended, curled = [], []
    fingers = {}
    for name, start in zip(("index", "middle", "ring", "little"), (5, 9, 13, 17)):
        base, pip, dip, tip = points[start:start + 4]
        alignment = cosine(pip - base, tip - dip)
        reach = np.linalg.norm(tip - points[0]) / max(1, np.linalg.norm(pip - points[0]))
        extended.append(alignment > .65 and reach > 1.13)
        curled.append(alignment < .35 or reach < 1.02)
        if three is not None:
            fingers[name] = {"alignment": alignment, "wrist_reach": float(reach),
                             "extended": bool(extended[-1]), "curled": bool(curled[-1])}

    thumb_base, thumb_joint, thumb_tip = points[2:5]
    thumb_axis = thumb_tip - thumb_base
    thumb_distance = np.linalg.norm(thumb_tip - points[5]) / palm_width
    across = (points[17] - points[5]) / palm_width
    toward_fingers = np.array([-across[1], across[0]])
    if np.dot(toward_fingers, points[9] - points[0]) < 0:
        toward_fingers *= -1
    thumb_across = np.dot(thumb_tip - points[5], across) / palm_width
    thumb_forward = np.dot(thumb_tip - points[5], toward_fingers) / palm_width
    # A tucked thumb often rests across the ring/little side of the palm.
    thumb_tucked = (thumb_across >= -.16 and thumb_distance <= .65
                    or .15 <= thumb_across <= 1.25 and abs(thumb_forward) <= .70)
    hand_axis = points[9] - points[0]
    span_squared = max(1, np.dot(hand_axis, hand_axis))
    little_forward = np.dot(points[20] - points[17], hand_axis) / span_squared
    little_behind_ring = np.dot(points[16] - points[20], hand_axis) / span_squared
    little_reach = np.linalg.norm(points[20] - points[0]) / max(1, np.linalg.norm(points[18] - points[0]))
    # The thumb can pin the little finger nearly straight but against the palm.
    little_tucked = ((not extended[-1] and curled[-1]) or
                     (little_reach < 1.21 and little_forward < .47 and little_behind_ring > .33))
    ring = points[13:17]
    ring_segments = np.diff(ring, axis=0)
    ring_arc = np.linalg.norm(ring[-1] - ring[0]) / max(1, np.linalg.norm(ring_segments, axis=1).sum())
    ring_reach = np.linalg.norm(ring[-1] - points[0]) / max(1, np.linalg.norm(ring[1] - points[0]))
    ring_extended = extended[2] or (not curled[2] and ring_reach > 1.10 and ring_arc >= .90)
    gaps = np.linalg.norm(np.diff(points[[8, 12, 16]], axis=0), axis=1) / palm_width
    reasons = []
    for name, is_extended in zip(("index", "middle", "ring"), (*extended[:2], ring_extended)):
        if not is_extended:
            reasons.append(f"{name}_not_extended")
    if not little_tucked:
        reasons.append("little_not_tucked")
    if not thumb_tucked:
        reasons.append("thumb_not_tucked")
    for name, gap in zip(("index_middle", "middle_ring"), gaps):
        if gap < .28:
            reasons.append(f"{name}_too_close")
    if three is not None:
        fingers["ring"].update(three_extended=bool(ring_extended), arc_straightness=float(ring_arc))
        three.update(fingers=fingers, thumb_index_base_ratio=float(thumb_distance),
                     thumb_across_palm=float(thumb_across), thumb_forward=float(thumb_forward),
                     little_forward=float(little_forward), little_behind_ring=float(little_behind_ring),
                     thumb_tucked=bool(thumb_tucked),
                     little_tucked=bool(little_tucked),
                     gaps=dict(zip(("index_middle", "middle_ring"), map(float, gaps))),
                     reasons=reasons, rejection=reasons[0] if reasons else None)
    if all(curled):
        upright = -thumb_axis[1] > .8 * np.linalg.norm(thumb_axis)
        above_knuckles = min(points[6, 1], points[10, 1]) - thumb_tip[1] > .24 * palm_width
        straight = cosine(thumb_joint - thumb_base, thumb_tip - thumb_joint) > .82
        if upright and above_knuckles and straight and np.linalg.norm(thumb_axis) > .45 * palm_width:
            return "thumbs_up"
    if extended[:2] == [True, True] and all(curled[2:]):
        parallel = cosine(points[8] - points[5], points[12] - points[9]) >= .9903  # 8 degrees
        gap = np.linalg.norm(points[8] - points[12])
        thumb_tucked = np.linalg.norm(thumb_tip - points[5]) <= .75 * palm_width
        if parallel and .12 * palm_width <= gap <= .50 * palm_width and thumb_tucked:
            return "joined_two"
    if not reasons:
        return LEFT_HOLD_POSE
    return None


def infer_click(frame, domain, hands, three=None, three_masks=None):
    if three is not None:
        three.update(landmark_hands=len(hands), geometry=None, mask=None)
    if len(hands) != 1:
        if three is not None:
            three["rejection"] = "multiple_hands" if hands else "no_hand"
        return None
    points, side = hands[0]
    geometry = {} if three is not None else None
    pose = click_pose(points, geometry)
    if three is not None:
        three.update(geometry=geometry, click_pose=pose, rejection=geometry["rejection"],
                     landmarks=points.tolist())
    if pose is None:
        return None
    palm = points[[0, 5, 9, 13, 17]].mean(axis=0)
    span = np.linalg.norm(points[0] - points[9])
    detail = {"landmark_hands": 1, "pose": pose, "score_kind": "mask_component_fraction",
              "track": [float(palm[0]), float(palm[1]), float(span), side]}
    raw = domain.segment(frame, points)
    if pose == LEFT_HOLD_POSE:
        if three_masks is not None:
            three_masks.append(raw)
        check = detail["mask_check"] = {}
        mask = domain.guard.refine(raw, points, pose, check)
        if three is not None:
            three.update(mask=check, rejection=check.get("rejection"))
        if mask is None:
            return [], None, None, "desktop_hold_mask_rejected", detail
        score = np.count_nonzero(mask) / max(1, np.count_nonzero(raw))
        anchor = tuple(float(v) for v in palm / [max(1, mask.width-1), max(1, mask.height-1)])
        return [(None, score, mask)], pose, anchor, "gesture", detail
    # The existing fist checks retain the palm component and cover all four knuckles.
    mask = domain.guard.refine(raw, points, "fist")
    if mask is not None:
        pixels = np.asarray(mask)
        tips = (4,) if pose == "thumbs_up" else (8, 12)
        for tip in tips:
            x, y = np.round(points[tip]).astype(int)
            if not (0 <= x < mask.width and 0 <= y < mask.height
                    and pixels[max(0, y - 3):y + 4, max(0, x - 3):x + 4].any()):
                break
        else:
            score = np.count_nonzero(pixels) / max(1, np.count_nonzero(raw))
            return [(None, score, mask)], pose, None, "gesture", detail
    return [], None, None, "desktop_click_mask_rejected", detail


class DesktopController:
    def __init__(self, config):
        self.legacy = Controller(config, manage_pointer=False)
        self.latched = None
        self.reset()

    def reset(self):
        self.legacy.reset()
        self.candidate = self.last_time = None
        self.started = 0.0
        self.frames = 0
        self.holding_left = False
        self.clear_aim()
        self.pointer_reason = "waiting_for_index"

    def clear_aim(self):
        self.track = self.reference = self.screen = None
        self.index_samples = deque(maxlen=4)
        self.clear_grip()
        self.pointer_ready = False

    def clear_grip(self):
        self.reopening = None
        self.reopen_frames = self.curl_frames = 0
        self.frozen = False
        self.grip_confirmed = False

    def delivered_move(self, _tip, screen):
        self.screen = screen

    def track_continues(self, track, previous, now):
        return (track is not None and self.track is not None and previous is not None
                and 0 < now-previous <= min(.14, self.legacy.c["max_gap_seconds"])
                and track[3] == self.track[3] and min(track[2], self.track[2]) > 0
                and math.dist(track[:2], self.track[:2]) <= .60*min(track[2], self.track[2])
                and .65 <= track[2]/self.track[2] <= 1.55)

    def focus(self, now, previous, observed, track, geometry):
        if track is None or (self.track is not None and not self.track_continues(track, previous, now)):
            self.clear_aim()
            self.legacy.reset()
            self.pointer_reason = "track_reset"
        self.track = track
        if observed not in (None, "one", "fist", "thumbs_up"):
            self.clear_aim()
        if track is not None and observed in AIM_CLICKS and self.screen is not None:
            self.frozen = True
        if track is None or geometry is None or observed != "one":
            self.reopening = None
            self.reopen_frames = self.curl_frames = 0
            return self.frozen and observed == "one"
        pixels = math.dist(geometry[2], track[:2]) if len(geometry) > 2 else None
        height = track[1] - geometry[2][1] if pixels is not None else None
        # Require fresh shortening, beyond the last few samples. Rocking back
        # into the same measurement noise must not keep restarting the hold.
        minimum = max(1.2, .015 * track[2])
        progression = early_curl = False
        if height is not None:
            if self.index_samples:
                prior = self.index_samples[-1]
                new_low = height <= min(sample[0] for sample in self.index_samples) - .25 * minimum
                falling = prior[0] - height
                shortening = prior[1] - pixels
                scale_drop = prior[2] - geometry[0]
                progression = (new_low and falling >= .4*minimum and shortening >= .3*minimum
                               and scale_drop >= .004)
                early_curl = (progression and falling >= minimum and shortening >= .75*minimum
                              and scale_drop >= .010)
            self.index_samples.append((height, pixels, geometry[0]))
        if self.reference is None or self.screen is None:
            self.reference = (*geometry[:2], pixels)
            return False
        reach_drop = self.reference[0] - geometry[0]
        bend_drop = self.reference[1] - geometry[1]
        pixel_shrink = (pixels is not None and self.reference[2] is not None
                        and self.reference[2] - pixels > .075 * track[2])
        if not self.frozen and (early_curl or (reach_drop > .17 and bend_drop > .012 and pixel_shrink)
                                or (reach_drop > .10 and bend_drop > .055)
                                or (reach_drop > .045 and bend_drop > .18)):
            self.frozen = True
        if self.frozen:
            self.curl_frames = self.curl_frames+1 if progression else 0
            self.grip_confirmed |= self.curl_frames >= 2
            straight = geometry[1] >= .94 and (len(geometry) < 4 or geometry[3] >= .88)
            # An isolated shortening can pause the pointer, but stable one frames
            # can dismiss that suspicion even at a different projected angle.
            if not progression and (straight or not self.grip_confirmed):
                if self.reopening is None:
                    self.reopening = previous if previous is not None else now
                self.reopen_frames += 1
                if (self.reopen_frames >= self.legacy.c["stable_frames"]
                        and now - self.reopening >= self.legacy.c["stable_seconds"]):
                    self.clear_grip()
                    self.reference = (*geometry[:2], pixels)
            else:
                self.reopening = None
                self.reopen_frames = 0
        if not self.frozen:
            reach, bend, distance = self.reference
            self.reference = (max(geometry[0], reach*.995), max(geometry[1], bend*.995),
                              max(pixels, distance*.995) if pixels is not None and distance is not None else pixels)
        return self.frozen

    def step(self, now, label, tip=None, *, track=None, state=None, armed=True, geometry=None):
        config = self.legacy.c
        previous = self.last_time
        # A run of visible, recognized frames or explicit no-hand frames can release a click.
        observed = "no_hand" if state == "guard_no_hand" else label if state == "gesture" else None
        if self.holding_left:
            if armed and observed == LEFT_HOLD_POSE and self.track_continues(track, previous, now):
                self.track, self.last_time = track, now
                self.pointer_reason = "left_button_held"
                return [Action("drag_move", tip)] if tip is not None else []
            self.reset()
            self.pointer_reason = "left_button_released"
            return [Action("left_up")]
        if self.last_time is not None and not 0 < now - self.last_time <= config["max_gap_seconds"]:
            self.reset()
        self.last_time = now
        self.pointer_reason = state or "waiting_for_index"
        if observed == LEFT_HOLD_POSE and not self.track_continues(track, previous, now):
            self.candidate = None
        if observed != self.candidate or observed is None:
            self.candidate, self.started, self.frames = observed, now, 1
        else:
            self.frames += 1
        dwell = max(config["stable_seconds"], .20 if observed in CLICK_GESTURES else .24)
        stable = (observed is not None and self.frames >= config["stable_frames"]
                  and now - self.started >= dwell)
        if observed == LEFT_HOLD_POSE:
            self.focus(now, previous, None, track, geometry)
            if armed and stable and track is not None:
                self.clear_aim()
                self.legacy.reset()
                self.track = track
                self.holding_left = True
                self.latched = None
                self.pointer_reason = "left_button_held"
                return [Action("left_down", tip or ())]
            self.pointer_reason = "confirming_three_fingers"
            return []
        transient = self.frozen and not stable and observed in ("peace", "palm", "joined_two")
        blocked = self.focus(now, previous, None if transient else observed, track, geometry)
        if self.pointer_reason == "track_reset" and observed in AIM_CLICKS:
            self.started, self.frames, stable = now, 1, False
        if blocked or transient:
            self.legacy.step(now, None, track=track, state="unstable_tip")
            self.pointer_reason = "grip_locked" if self.grip_confirmed else "grip_pending"
            return []
        if observed in AIM_CLICKS and self.frozen and self.screen is not None:
            self.pointer_reason = "grip_locked"
            hold = max(config["stable_seconds"], .20) if observed == "thumbs_up" else config["stable_seconds"]
            if (armed and self.latched != observed and self.frames >= config["stable_frames"]
                    and now - self.started >= hold):
                action = Action(AIM_CLICKS[observed], self.screen)
                self.latched = observed
                self.clear_aim()
                self.legacy.reset()
                return [action]
            return []
        if observed in CLICK_GESTURES:
            self.legacy.reset()
            self.clear_aim()
            if armed and stable and self.latched != observed:
                self.latched = observed
                return [Action(CLICK_GESTURES[observed])]
            return []
        if stable:
            self.latched = None
        actions = self.legacy.step(now, label, tip, track=track, state=state)
        if observed == "one":
            ready = self.frames >= config["stable_frames"] and now - self.started >= config["stable_seconds"]
            self.pointer_ready |= ready and track is not None and tip is not None
            if self.pointer_ready and track is not None and tip is not None:
                self.pointer_reason = "tracking"
                return [Action("move", tip)]
            if self.pointer_reason != "track_reset":
                self.pointer_reason = "missing_fingertip" if tip is None else "waiting_for_index"
        if actions and actions[0].kind == "click":
            spot = self.screen
            self.clear_aim()
            return [Action("click", spot or ())]
        return actions
