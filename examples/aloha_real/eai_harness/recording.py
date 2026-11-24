"""Read aligned real EAI frames. Only the isolated checkpoint check reads reference hints."""

import json
from pathlib import Path

from itertools import islice

import av
import numpy as np
import pyarrow.parquet as pq

from examples.aloha_real.eval_gui.modes import to_chw_uint8

CAMERAS = ("cam_high", "cam_left_wrist", "cam_right_wrist")


class Recording:
    def __init__(self, root, episode):
        self.root = Path(root)
        info = json.loads((self.root / "meta/info.json").read_text())
        args = dict(episode_index=episode, episode_chunk=episode // info["chunks_size"])
        self.videos = self.root / info["video_path"].format(video_key="{camera}", **args)
        self.table = pq.read_table(self.root / info["data_path"].format(**args))

    def rgb(self, camera, frame):
        with av.open(str(self.videos).format(camera="observation.images." + camera)) as video:
            sample = next(islice(video.decode(video=0), frame, frame + 1), None)
            if sample is None:
                raise IndexError(f"Missing {camera} at frame {frame}")
            return sample.to_ndarray(format="rgb24")

    def observe(self, frame):
        row = self.table.select(["frame_index", "task", "observation.state"]).slice(frame, 1).to_pylist()
        if not row or row[0]["frame_index"] != frame:
            raise IndexError(f"Unaligned frame {frame}")
        images = {cam: self.rgb(cam, frame) for cam in CAMERAS}
        return dict(
            state=np.array(row[0]["observation.state"], dtype=np.float32),
            prompt=row[0]["task"],
            images={cam: to_chw_uint8(rgb) for cam, rgb in images.items()},
            foreact_image=images["cam_high"],
        )

    def reference_hints(self, frame):
        row = self.table.select(["subtask", "traj_cot"]).slice(frame, 1).to_pylist()[0]
        return dict(**row, subgoal_images={"cam_high": self.rgb("cam_high_subgoal", frame)})
