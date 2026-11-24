"""Export selected GUI inference records and their logged camera/hint frames for replay."""

import argparse
import io
import json
from pathlib import Path
import tarfile

import av
from PIL import Image


def export(archive, output, indices):
    output = Path(output)
    with tarfile.open(archive) as tar:
        files = {Path(m.name).name: m for m in tar if m.isfile() and m.name.startswith("actual_trial/")}

        def source(suffix):
            matches = [v for k, v in files.items() if k.endswith(suffix)]
            if len(matches) != 1:
                raise ValueError(f"Expected one file ending in {suffix}")
            return tar.extractfile(matches[0])

        records = {}
        for line in source("_log.jsonl"):
            row = json.loads(line)
            ix = row["inference_index"]
            if ix in indices and ix not in records:
                records[ix] = row
        if set(indices) != set(records):
            raise ValueError("Missing inference index")
        for idx, row in records.items():
            dest = output / str(idx)
            dest.mkdir(parents=True, exist_ok=True)
            data = {
                "index": idx,
                "prompt": row["runtime"]["task"],
                "state": row["state"],
                "generated": {k: v["text"] for k, v in row["generated_hints"]["generated"].items()},
                "providers": row["generated_hints"]["providers"],
                "camera_frame": row["video_frame_index"],
                "goal_frame": row["subgoal_frame_index"],
            }
            (dest / "record.json").write_text(json.dumps(data, indent=2))
        streams = {
            "cam_high": "_video_base.mp4",
            "cam_left_wrist": "_video_left_wrist.mp4",
            "cam_right_wrist": "_video_right_wrist.mp4",
            "subgoal": "_subgoal.mp4",
        }
        for cam, suffix in streams.items():
            field = "subgoal_frame_index" if cam == "subgoal" else "video_frame_index"
            targets = {r[field] for r in records.values() if r.get(field) is not None}
            if not targets:
                continue
            with av.open(io.BytesIO(source(suffix).read())) as video:
                for frame, sample in enumerate(video.decode(video=0)):
                    if frame not in targets:
                        continue
                    image = Image.fromarray(sample.to_ndarray(format="rgb24"))
                    for idx, row in records.items():
                        if row[field] == frame:
                            image.save(output / str(idx) / (cam + ".jpg"), quality=92)
                    targets.remove(frame)
                    if not targets:
                        break
            if targets:
                raise ValueError("Video shorter than logged references")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive")
    p.add_argument("output")
    p.add_argument("indices", type=int, nargs="+")
    args = p.parse_args()
    export(args.archive, args.output, args.indices)
