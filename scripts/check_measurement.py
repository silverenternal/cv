import json
from pathlib import Path
from statistics import stdev

data = json.loads((Path(__file__).resolve().parents[1] / "samples/keyboard/measurement.json").read_text())
median = data["measured_on_median_image"]
length, width = median["length_mm"], median["width_mm"]
widths = [280 * f["width_mm"] / f["length_mm"] for f in data["per_frame"]]
print(f"中位图直接估计 {length:.2f} × {width:.2f} mm，换算宽度 {280 * width / length:.2f} mm")
print(f"{len(widths)} 帧换算宽度 {min(widths):.2f}–{max(widths):.2f} mm，样本标准差 {stdev(widths):.2f} mm")
