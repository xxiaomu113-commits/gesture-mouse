"""Windows desktop mouse output and focus-independent stop keys."""

import ctypes
from ctypes import wintypes
import math
from threading import Event, Thread

from gesture_actions import screen_point


VK_F8 = 0x77
VK_F12 = 0x7B
LEFT_DOWN = 0x0002
LEFT_UP = 0x0004
RIGHT_DOWN = 0x0008
RIGHT_UP = 0x0010
WHEEL = 0x0800
WHEEL_DELTA = 120
BUTTONS = {
    "click": (LEFT_DOWN, LEFT_UP),
    "double_click": (LEFT_DOWN, LEFT_UP) * 2,
    "right_click": (RIGHT_DOWN, RIGHT_UP),
}


class MouseInput(ctypes.Structure):
    _fields_ = [("dx", wintypes.LONG), ("dy", wintypes.LONG),
                ("data", wintypes.DWORD), ("flags", wintypes.DWORD),
                ("time", wintypes.DWORD), ("extra_info", wintypes.WPARAM)]


class Input(ctypes.Structure):
    # MOUSEINPUT is the largest member of the Win32 INPUT union.
    _fields_ = [("type", wintypes.DWORD), ("mouse", MouseInput)]


def monitor_bounds(monitors):
    left = min(rect[0] for rect in monitors)
    top = min(rect[1] for rect in monitors)
    right = max(rect[2] for rect in monitors)
    bottom = max(rect[3] for rect in monitors)
    return left, top, right - left, bottom - top


def visible_point(point, monitors):
    x, y = point
    # Staggered monitors can leave parts of the virtual rectangle off-screen.
    visible = [(min(max(x, a), c - 1), min(max(y, b), d - 1))
               for a, b, c, d in monitors]
    return min(visible, key=lambda point: (point[0] - x)**2 + (point[1] - y)**2)


def desktop_point(tip, monitors, margin):
    return visible_point(screen_point(tip, monitor_bounds(monitors), margin), monitors)


class DesktopPointer:
    """Filter the latest absolute target in physical screen coordinates."""

    def __init__(self, config):
        settings = config.get("desktop_pointer", {})
        self.area = tuple(settings.get("area", (.20, .23, .80, .64)))
        left, top, right, bottom = self.area
        if not (0 <= left < right <= 1 and 0 <= top < bottom <= 1):
            raise ValueError("desktop_pointer.area must be [left, top, right, bottom] in camera fractions")
        self.edges = [0, 0]
        self.layout = None
        self.trace = {}
        self.pause()

    def pause(self, *, clear_edges=False):
        self.time = self.smoothed = self.requested = None
        self.resume_frames = 0
        if clear_edges:
            self.edges = [0, 0]

    def pixel_target(self, tip, monitors, *, latch=False):
        left, top, width, height = monitor_bounds(monitors)
        mapped = []
        for axis, (value, origin, length, release) in enumerate(zip(tip, (left, top), (width,height), (.003,.005))):
            low, high = self.area[axis], self.area[axis+2]
            release = min(release, (high-low)/4)
            if latch:
                if value <= low:
                    self.edges[axis] = -1
                elif value >= high:
                    self.edges[axis] = 1
                elif ((self.edges[axis] == -1 and value >= low+release)
                      or (self.edges[axis] == 1 and value <= high-release)):
                    self.edges[axis] = 0
                if self.edges[axis]:
                    value = low if self.edges[axis] == -1 else high
            fraction = min(1, max(0, (value-low)/(high-low)))
            mapped.append(origin + fraction*(length-1))
        return visible_point(tuple(mapped) if latch else tuple(round(v) for v in mapped), monitors)

    def plan(self, tip, captured, actual, monitors, *, drag_origin=None):
        if tuple(monitors) != self.layout:
            self.pause(clear_edges=True)
            self.layout = tuple(monitors)
        if drag_origin is not None:
            hand, screen = drag_origin
            dx, dy = (now - start for now, start in zip(tip, hand))
            # Do not start a drag from subpixel landmark drift on a held pose.
            amount = math.hypot(dx, dy)
            gain = max(0, 1 - .007 / max(amount, 1e-6))
            left, top, width, height = monitor_bounds(monitors)
            tip = tuple(low + (pixel - origin) * (high - low) / max(1, length - 1) + delta * gain
                        for low, high, pixel, origin, length, delta in
                        zip(self.area[:2], self.area[2:], screen, (left, top), (width, height), (dx, dy)))
        target = self.pixel_target(tip, monitors, latch=True)
        anchor = self.smoothed if actual == self.requested and self.smoothed is not None else actual
        # A delayed or dropped result must not buy more travel in the next update.
        interval = captured-self.time if self.time is not None else None
        if interval is None or interval > .085:
            self.resume_frames = 2
        elapsed = 1/30 if self.resume_frames == 2 else min(.036, max(.001, interval))
        self.time = captured
        delta = []
        for start, goal in zip(anchor, target):
            error = goal-start
            faster = min(1, max(0, (abs(error)-18)/80))
            tau = .135 - .100*faster
            delta.append(error * -math.expm1(-elapsed/tau))
        width, height = monitor_bounds(monitors)[2:]
        resume_scale = (1, .65, .35)[self.resume_frames]
        self.resume_frames = max(0, self.resume_frames-1)
        maximum = max(width,height)*1.08*elapsed*resume_scale
        fraction = min(1, maximum/max(1, math.hypot(*delta)))
        next_point = tuple(start+step*fraction for start,step in zip(anchor,delta))
        # Finish the final few pixels promptly when an axis is deliberately held on an edge.
        self.smoothed = tuple(goal if edge and abs(value-goal) <= 7 else value
                              for value, goal, edge in zip(next_point, target, self.edges))
        self.requested = visible_point(tuple(round(v) for v in self.smoothed),monitors)
        self.trace = {"raw_target": target, "smoothed": self.smoothed,
                      "requested": self.requested, "edges": tuple(self.edges)}
        return self.requested


class WindowsDesktop:
    def __init__(self, user32=None):
        self.pointer = None
        self.left_held = False
        self.drag_origin = None
        self.user32 = user32 if user32 is not None else ctypes.WinDLL("user32", use_last_error=True)
        self.monitor_callback = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HMONITOR,
                                                  wintypes.HDC, ctypes.POINTER(wintypes.RECT), wintypes.LPARAM)
        signatures = {
            "EnumDisplayMonitors": ((wintypes.HDC, ctypes.POINTER(wintypes.RECT), self.monitor_callback,
                                     wintypes.LPARAM), wintypes.BOOL),
            "SetCursorPos": ((ctypes.c_int, ctypes.c_int), wintypes.BOOL),
            "GetCursorPos": ((ctypes.POINTER(wintypes.POINT),), wintypes.BOOL),
            "SendInput": ((wintypes.UINT, ctypes.POINTER(Input), ctypes.c_int), wintypes.UINT),
            "GetAsyncKeyState": ((ctypes.c_int,), ctypes.c_short),
        }
        for name, (args, result) in signatures.items():
            fn = getattr(self.user32, name)
            fn.argtypes, fn.restype = args, result

    def configure_dpi(self):
        """Call before Tk creates windows so monitor and cursor coordinates agree."""
        per_monitor = getattr(self.user32, "SetProcessDpiAwarenessContext", None)
        if per_monitor is not None:
            per_monitor.argtypes, per_monitor.restype = (ctypes.c_void_p,), wintypes.BOOL
            if per_monitor(ctypes.c_void_p(-4)):  # PER_MONITOR_AWARE_V2
                return
        self.user32.SetProcessDPIAware()

    def monitors(self):
        monitors = []

        @self.monitor_callback
        def collect(handle, dc, rect, data):
            area = rect.contents
            if area.right > area.left and area.bottom > area.top:
                monitors.append((area.left, area.top, area.right, area.bottom))
            return True

        if not self.user32.EnumDisplayMonitors(None, None, collect, 0):
            return []
        return monitors

    def stop_keys(self):
        return tuple(bool(self.user32.GetAsyncKeyState(key) & 0x8000) for key in (VK_F8, VK_F12))

    def mouse_events(self, events):
        array = (Input * len(events))(*(Input(0, MouseInput(0, 0, data, flag, 0, 0))
                                       for flag, data in events))
        return self.user32.SendInput(len(array), array, ctypes.sizeof(Input))

    def cursor(self):
        point = wintypes.POINT()
        return (point.x, point.y) if self.user32.GetCursorPos(ctypes.byref(point)) else None

    def configure_pointer(self, config):
        self.pointer = DesktopPointer(config)

    def release_left(self):
        if self.left_held and self.mouse_events(((LEFT_UP, 0),)) == 1:
            self.left_held = False
        if not self.left_held:
            self.drag_origin = None
        return not self.left_held

    def send(self, action, margin, *, captured=None):
        if action.kind == "left_up":
            return self.release_left()
        if action.kind == "left_down":
            if not self.left_held:
                start = self.cursor() if action.value else None
                if action.value and start is None:
                    return False
                self.left_held = self.mouse_events(((LEFT_DOWN, 0),)) == 1
                if self.left_held and start is not None:
                    self.drag_origin = (action.value, start)
                    if self.pointer is not None:
                        self.pointer.pause(clear_edges=True)
            return self.left_held
        dragging = action.kind == "drag_move"
        if dragging and not (self.left_held and self.drag_origin is not None
                             and self.pointer is not None and captured is not None):
            return False
        if self.left_held and not dragging:
            return False
        if action.kind in ("move", "drag_move"):
            monitors = self.monitors()
            if self.pointer is not None and captured is not None:
                before = self.cursor()
                if not monitors or before is None:
                    self.pointer.trace = {"requested": None, "smoothed": None, "actual": before,
                                          "reason": "windows_display_or_cursor_unavailable"}
                    return False
                point = self.pointer.plan(action.value, captured, before, monitors,
                                          drag_origin=self.drag_origin if dragging else None)
                sent = point == before or bool(self.user32.SetCursorPos(*point))
                actual = self.cursor() if sent and point != before else before
                reason = ("windows_move_failed" if not sent or actual is None else
                          "windows_cursor_clipped" if actual != point else
                          "steady" if point == before else "tracking")
                self.pointer.trace.update(actual=actual, reason=reason)
                return sent and actual is not None
            return bool(monitors and self.user32.SetCursorPos(*desktop_point(action.value, monitors, margin)))
        if action.kind in BUTTONS:
            if action.kind in ("click", "double_click") and action.value and self.cursor() != action.value:
                if not self.user32.SetCursorPos(*action.value) or self.cursor() != action.value:
                    return False
            flags = BUTTONS[action.kind]
            inserted = self.mouse_events(tuple((flag, 0) for flag in flags))
            if inserted % 2:
                self.mouse_events(((flags[inserted], 0),))
            return inserted == len(flags)
        if action.kind in ("scroll_up", "scroll_down"):
            delta = WHEEL_DELTA if action.kind == "scroll_up" else -WHEEL_DELTA
            return self.mouse_events(((WHEEL, delta),)) == 1
        return False


class DesktopStopKeys:
    """Latch stop keys during inference, even when the preview lacks focus."""

    def __init__(self, read_keys):
        self.read_keys = read_keys
        self.pause_requested = Event()
        self.exit_requested = Event()
        self.stopped = Event()
        self.worker = Thread(target=self.watch, name="desktop-stop-keys", daemon=True)
        self.worker.start()

    def watch(self):
        previously_paused = False
        try:
            while not self.stopped.is_set():
                pause, exit_ = self.read_keys()
                if exit_:
                    self.exit_requested.set()
                    return
                if pause and not previously_paused:
                    self.pause_requested.set()
                previously_paused = pause
                self.stopped.wait(0.005)
        except Exception:
            self.exit_requested.set()
            raise

    def blocked(self):
        return (self.pause_requested.is_set() or self.exit_requested.is_set()
                or any(self.read_keys()))

    def close(self):
        self.stopped.set()
        self.worker.join(timeout=0.1)
