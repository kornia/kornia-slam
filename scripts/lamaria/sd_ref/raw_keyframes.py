"""Raw fisheye images of the two SLAM cameras at the given stamps, for `frontend.py --raw`.

usage: raw_keyframes.py DATA SEQ VRS STAMPS

STAMPS is a text file whose first column is a timestamp in ns, e.g. a pose graph's keyframes.
Writes DATA/SEQ/asl_raw/SEQ/aria/cam{0,1}/{data.csv,data/<ns>.png}. Stops when the recording's
calibration differs from DATA/SEQ/aria_calibrations, or when an image is more than 1 ms away.
Needs projectaria_tools and Pillow.
"""
import argparse
import json
import os

import numpy as np

STREAMS = (("1201-1", "camera-slam-left"), ("1201-2", "camera-slam-right"))
MAX_DT_NS = 1_000_000


def read_stamps(path):
    return [int(line.split()[0]) for line in open(path) if line[:1].isdigit()]


def main():
    from PIL import Image
    from projectaria_tools.core import data_provider
    from projectaria_tools.core.sensor_data import TimeDomain, TimeQueryOptions
    from projectaria_tools.core.stream_id import StreamId

    ap = argparse.ArgumentParser()
    for name in ("data", "seq", "vrs", "stamps"):
        ap.add_argument(name)
    args = ap.parse_args()
    stamps = read_stamps(args.stamps)
    cal = json.load(open(f"{args.data}/{args.seq}/aria_calibrations/{args.seq}.json"))
    recording = data_provider.create_vrs_data_provider(args.vrs)
    device = recording.get_device_calibration()
    for c, (_, label) in enumerate(STREAMS):  # both cameras, before any image is written
        ours = np.array(cal[f"cam{c}"]["params"], float)  # f f cu cv ...; the recording has one f
        theirs = np.array(device.get_camera_calib(label).get_projection_params())
        assert np.array_equal(ours, np.r_[theirs[0], theirs]), f"cam{c} calibration differs from the recording's"
    outs = [f"{args.data}/{args.seq}/asl_raw/{args.seq}/aria/cam{c}" for c in range(len(STREAMS))]
    for out in outs:  # an index exists only while the images of both cameras are complete
        os.makedirs(f"{out}/data", exist_ok=True)
        if os.path.exists(f"{out}/data.csv"):
            os.remove(f"{out}/data.csv")
    for c, (out, (stream, _)) in enumerate(zip(outs, STREAMS)):
        for t in stamps:
            image, record = recording.get_image_data_by_time_ns(
                StreamId(stream), t, TimeDomain.DEVICE_TIME, TimeQueryOptions.CLOSEST)
            dt = abs(record.capture_timestamp_ns - t)
            assert dt <= MAX_DT_NS, f"cam{c} has no image at {t}: nearest is {dt} ns away"
            Image.fromarray(image.to_numpy_array()).save(f"{out}/data/{t}.png", compress_level=3)
    for out in outs:
        with open(f"{out}/data.csv.part", "w") as f:
            f.writelines(f"{t},{t}.png\n" for t in stamps)
    for out in outs:  # cam1 last: reproduce.sh looks for its index
        os.replace(f"{out}/data.csv.part", f"{out}/data.csv")
    print(f"[raw_keyframes] {args.seq} keyframes={len(stamps)}")


if __name__ == "__main__":
    main()
