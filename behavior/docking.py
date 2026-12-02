# Nick's File
import math

import numpy as np

import cv_processor as cvp


class Docking:
    """Approach the pipe with the front camera, rise over it, then centre and
    descend onto it with the down camera.

    Commands are body-frame velocities [forward, left, up, roll, pitch, yaw].
    If depth maps are in `frames` ("front_depth"/"down_depth", uint16 mm),
    stages end on measured distance; otherwise on bounding-box area."""

    def __init__(self, maximum, stop_distance=0.8, land_distance=0.35,
                 overfly_area=0.1, search_rate=0.4, yaw_gain=1.5, max_range=3.0) -> None:
        self.stage = 0
        self.maxiumum = maximum              # box-area fallback when no depth is sent
        self.threshold = 0.1                 # centring tolerance, in frame fractions
        self.stop_distance = stop_distance   # m: end of approach (front camera)
        self.land_distance = land_distance   # m: end of descent (down camera)
        self.overfly_area = overfly_area     # down-camera box area that ends the overfly
        self.search_rate = search_rate       # rad/s yaw while the pipe is not in view
        self.yaw_gain = yaw_gain             # rad/s per unit horizontal offset
        self.distance = None                 # last measured distance, for logging
        self.max_range = max_range           # m: front detections farther than this are ignored

    def meet_threshold(self, x, y):
        return math.sqrt((x - 0.5) ** 2 + (y - 0.5) ** 2) <= self.threshold

    @staticmethod
    def box_distance(depth, x, y, w, h):
        """Distance (m) to the nearest surface inside the box: the 10th
        percentile of depth there, so background seen through the hollow pipe
        frame does not count. None if there is no depth map or box."""
        if depth is None or w * h <= 0:
            return None
        H, W = depth.shape[:2]
        x0, x1 = int((x - w / 2) * W), int(math.ceil((x + w / 2) * W))
        y0, y1 = int((y - h / 2) * H), int(math.ceil((y + h / 2) * H))
        patch = depth[max(y0, 0):max(y1, 1), max(x0, 0):max(x1, 1)]
        patch = patch[patch > 0]
        if patch.size == 0:
            return None
        return float(np.percentile(patch, 10)) / 1000.0

    def _close_enough(self, depth, x, y, w, h, limit):
        self.distance = self.box_distance(depth, x, y, w, h)
        if self.distance is not None:
            return self.distance <= limit
        return w * h >= self.maxiumum

    def forward_process(self, frame, x, y, w, h, depth=None):
        near = self._close_enough(depth, x, y, w, h, self.stop_distance)
        if w * h <= 0 or (self.distance is not None and self.distance > self.max_range):
            # nothing in view (or only a far-off false positive): turn in place to look
            return (0, 0, 0, 0, 0, self.search_rate)

        if near:
            self.stage = 1 # Nick's contribution (10/24/26)
            return None

        # front camera: image right = body -y, image down = body -z.
        # Turn (yaw) toward the pipe instead of strafing, so it ends up dead ahead.
        yaw = -(x - 0.5) * self.yaw_gain
        up = -(y - 0.5) * 2
        if self.meet_threshold(x, y):
            return (0.5, 0, up, 0, 0, yaw)
        return (0, 0, up, 0, 0, yaw)

    def down_process(self, frame, x, y, w, h, depth=None):
        if w * h <= 0:
            return (0, 0, 0, 0, 0, 0)          # lost it below us: hold position
        if self._close_enough(depth, x, y, w, h, self.land_distance):
            return (0, 0, 0, 0, 0, 0)
        if self.meet_threshold(x, y):
            return (0, 0, -0.5, 0, 0, 0)
        # down camera: image right = body -y, image down = body -x
        return (-(y - 0.5) * 2, -(x - 0.5) * 2, 0, 0, 0, 0)

    def process(self, frames):
        front_view, x1, y1, w1, h1 = cvp.process_pipe(frames['front'])
        down_view, x2, y2, w2, h2 = cvp.process_pipe(frames['down'])
        f_area = w1 * h1
        d_area = w2 * h2

        # each stage either returns a command or advances self.stage and falls
        # through, so a stage change never costs a frame of zero command
        if self.stage == 0:
            move = self.forward_process(front_view, x1, y1, w1, h1, frames.get('front_depth'))
            if move is not None:
                return move
        if self.stage == 1:
            if f_area > 0:
                return (0, 0, 1, 0, 0, 0)
            self.stage = 2
        if self.stage == 2:
            if d_area < self.overfly_area:
                return (0.5, 0, 0, 0, 0, 0)
            self.stage = 3
        if self.stage == 3:
            return self.down_process(down_view, x2, y2, w2, h2, frames.get('down_depth'))

        return (0, 0, 0, 0, 0, 0)
