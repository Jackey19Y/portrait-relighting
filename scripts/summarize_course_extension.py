"""Summarize full-frame and local effects for the two mirrored light pairs."""
import json
from PIL import Image
from scripts.run_course_extension import BASE
from scripts.run_course_cases import ROIS, IdentitySimilarity
from scripts.run_yale_fixed_target import write_csv
from src.evaluation.polar_lr import cheek_luminance, read_rgb, save_panel

CASES = {"left": "Left 38", "left_no_shadows": "Left off", "geometry": "Right 38",
         "geometry_no_shadows": "Right off", "studio": "Studio", "studio_mirror": "Mirror"}


def main():
    identity = IdentitySimilarity("weights/identity/face_detection_yunet_2023mar.onnx",
                                  "weights/identity/face_recognition_sface_2021dec.onnx")
    rows, panels, details = [], [], []
    for name, label in CASES.items():
        folder = BASE / name
        stats = json.loads((folder / "runtime_stats.json").read_text())
        assert [stats[k] for k in ("backend","conditioning","seed","steps")] == ["iclight","fc",42,25]
        source = Image.open(folder/"fg_rgba.png")
        items = [(source.convert("RGB"), "Source"), (read_rgb(folder/"probe_sphere.png"), "Light")]
        for stage in ("prior_lit","raw_relit","relit_clean"):
            image = read_rgb(folder/f"{stage}.png")
            l,r,d = cheek_luminance(image,ROIS["geometry"])
            sim = identity.compare(source,image)
            rows.append(dict(case=name, stage=stage, left=l, right=r, d=d, sface=sim, failed=sim is None))
            items.append((image,f"D={d:+.3f}"))
        panels.append((label,items))
        details.append((label,[(image.crop(box),"") for box in
                               ((180,186,340,327),(148,285,375,437),(55,387,457,622))]))
    write_csv(BASE/"extension.csv",rows)
    save_panel(BASE/"extension.png",("Input","White ball","Prior","Raw","Final"),panels,size=(155,195))
    save_panel(BASE/"local.png",("Eyes and nose","Jaw","Shoulders"),details,size=(218,146))


if __name__ == "__main__":
    main()
