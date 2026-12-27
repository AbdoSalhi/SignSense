"""Official archives, strict verification and leakage-aware manifests."""
import argparse
import csv
import hashlib
import json
import random
import urllib.request
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from .common import write_json, read_json, yolo_box, from_yolo

GTSRB = "https://sid.erda.dk/public/archives/daaeac0d7ce1152aea9b61d9f1e19370/"
GTSDB = "https://sid.erda.dk/public/archives/ff17dc924eba88d5d01a807357d6614c/"
ARCHIVES = {
    "GTSRB_Final_Training_Images.zip": (GTSRB, "gtsrb", 276294756),
    "GTSRB_Final_Test_Images.zip": (GTSRB, "gtsrb", 88978620),
    "GTSRB_Final_Test_GT.zip": (GTSRB, "gtsrb", 99620),
    "FullIJCNN2013.zip": (GTSDB, "gtsdb", None),
}
EXPECTED_GTSRB_COUNTS = {"train": 39209, "test": 12630}


def download(root):
    root = Path(root)
    for name, (base, folder, size) in ARCHIVES.items():
        target = root / "downloads" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            part = target.with_suffix(".part")
            print(f"Downloading {base+name}", flush=True)
            try:
                with urllib.request.urlopen(base+name, timeout=60) as response, part.open("wb") as out:
                    while chunk := response.read(1024*1024):
                        out.write(chunk)
                part.replace(target)
            except Exception as exc:
                raise RuntimeError(f"Download failed: {name}. Retry online or put the official ZIP in {target.parent}. {exc}") from exc
        if size and target.stat().st_size != size:
            raise ValueError(f"Unexpected size: {name}; remove damaged file and retry")
        with target.open("rb") as source:
            digest = hashlib.file_digest(source, "sha256").hexdigest()
        dest = (root / "raw" / folder).resolve()
        dest.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(target) as archive:
            bad = archive.testzip()
            if bad:
                raise ValueError(f"Corrupt archive member: {bad}")
            for member in archive.infolist():
                resolved = (dest / member.filename).resolve()
                if not resolved.is_relative_to(dest):
                    raise ValueError("Unsafe ZIP path")
            archive.extractall(dest)
        write_json(target.with_suffix(".provenance.json"), {"url":base+name, "bytes":target.stat().st_size, "sha256_observed":digest, "note":"Observed hash, not an independently authenticated publisher hash"})


def split_tracks(rows, seed=42, fraction=.2):
    """Stratify on class and keep each physical-sign track entirely in one split."""
    by_class = defaultdict(set)
    for r in rows:
        by_class[r["label"]].add(r["track"])
    rng, validation = random.Random(seed), set()
    for cls, values in sorted(by_class.items()):
        tracks = sorted(values)
        if len(tracks) < 2:
            raise ValueError(f"Class {cls} needs at least two tracks")
        rng.shuffle(tracks)
        validation.update((cls, t) for t in tracks[:max(1, min(len(tracks)-1, round(len(tracks)*fraction)))])
    return {part:[r for r in rows if ((r["label"],r["track"]) in validation) == (part=="val")] for part in ("train","val")}


def prepare_gtsrb(root, seed):
    from PIL import Image
    raw = root / "raw/gtsrb"
    rows, issues, seen = [], [], set()
    # The test archives also contain GT-*.csv (including one without ClassId).
    # On Windows the glob is case-insensitive, so scope it to training folders.
    for annotation in sorted(raw.glob("**/Final_Training/Images/*/GT-*.csv")):
        with annotation.open(encoding="utf-8-sig", newline="") as stream:
            for row in csv.DictReader(stream, delimiter=";"):
                path = annotation.parent / row["Filename"]
                try:
                    if path in seen:
                        raise ValueError("Duplicate image annotation")
                    seen.add(path)
                    cls = int(row["ClassId"])
                    if not 0 <= cls < 43 or cls != int(annotation.parent.name):
                        raise ValueError("Class ID mismatch")
                    with Image.open(path) as im:
                        im.load()
                        if im.size != (int(row["Width"]), int(row["Height"])):
                            raise ValueError("Image dimensions disagree with annotation")
                    rows.append({"path":str(path.relative_to(root)).replace("\\","/"), "label":cls, "track":row["Filename"].split("_")[0]})
                except Exception as exc:
                    issues.append(f"{path}: {exc}")
    if len(rows) != EXPECTED_GTSRB_COUNTS["train"] or len({r["label"] for r in rows}) != 43:
        issues.append(f"Expected {EXPECTED_GTSRB_COUNTS['train']} train images and 43 classes, found {len(rows)}")
    all_images = set(raw.glob("**/Final_Training/Images/*/*.ppm"))
    if all_images - seen:
        issues.append(f"{len(all_images-seen)} training images have no annotation")
    write_json(root / "processed/gtsrb_integrity.json", {"issues":issues,"counts":dict(Counter(r["label"] for r in rows))})
    if issues:
        raise ValueError("GTSRB integrity failed; see processed/gtsrb_integrity.json")
    splits = split_tracks(rows, seed)
    candidates = set(raw.rglob("GT-final_test.csv")) | set(raw.rglob("GT-final.csv"))
    test_csvs = []
    for candidate in sorted(candidates):
        # The image archive includes ROI-only GT with the same basename as the
        # separate labeled GT archive. Only the latter provides test ClassId.
        with candidate.open(encoding="utf-8-sig", newline="") as stream:
            fields = csv.DictReader(stream, delimiter=";").fieldnames or []
        if "Filename" in fields and "ClassId" in fields:
            test_csvs.append(candidate)
    if len(test_csvs) != 1:
        raise ValueError("Expected one GT-final_test.csv or GT-final.csv in official test GT archive")
    images = {p.name:p for p in raw.glob("**/Final_Test/Images/*.ppm")}
    test = []
    with test_csvs[0].open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream, delimiter=";"):
            path = images[row["Filename"]]
            with Image.open(path) as im:
                im.verify()
            label = int(row["ClassId"])
            if not 0 <= label <= 42:
                raise ValueError("Invalid test class")
            test.append({"path":str(path.relative_to(root)).replace("\\","/"), "label":label, "track":"official_test"})
    if len(test) != EXPECTED_GTSRB_COUNTS["test"] or len({r["path"] for r in test}) != EXPECTED_GTSRB_COUNTS["test"]:
        raise ValueError(f"Expected {EXPECTED_GTSRB_COUNTS['test']} unique official test images")
    splits["test"] = test
    write_json(root / "processed/gtsrb.json", {"seed":seed,"split_method":"stratified physical-sign track", "preprocess":"whole image resized; no ROI crop", **splits})
    return {p:len(v) for p,v in splits.items()}


def scene_partition(index, seed=42):
    if index >= 600:
        return "test"
    # No scene identities are published. Conservatively keep adjacent blocks of 30 together.
    groups = list(range(20))
    random.Random(seed).shuffle(groups)
    return "val" if index//30 in set(groups[:4]) else "train"


def prepare_gtsdb(root, seed):
    from PIL import Image, ImageDraw
    raw, out = root / "raw/gtsdb", root / "processed/gtsdb"
    annotations = list(raw.rglob("gt.txt"))
    if len(annotations) != 1:
        raise ValueError("Expected exactly one full-dataset gt.txt")
    base = annotations[0].parent
    boxes = defaultdict(list)
    with annotations[0].open(newline="") as stream:
        for row in csv.reader(stream, delimiter=";"):
            if not row:
                continue
            name, *values = row
            x1,y1,x2,y2,cls = map(int, values)
            if not 0 <= cls < 43 or not (base/name).exists():
                raise ValueError(f"Missing image or invalid label: {row}")
            boxes[name].append((x1,y1,x2,y2,cls))
    counts, negatives = Counter(), Counter()
    samples = []
    for i in range(900):
        name = f"{i:05d}.ppm"
        part = scene_partition(i, seed)
        image = Image.open(base/name).convert("RGB")
        width,height = image.size
        imgdir, labeldir = out / "images" / part, out / "labels" / part
        imgdir.mkdir(parents=True,exist_ok=True); labeldir.mkdir(parents=True,exist_ok=True)
        image.save(imgdir/f"{i:05d}.png")
        lines = []
        for *box, cls in boxes[name]:
            normalized = yolo_box(box,width,height)
            restored = from_yolo(normalized,width,height)
            expected = (box[0],box[1],box[2]+1,box[3]+1)
            if max(abs(a-b) for a,b in zip(restored,expected)) > 1e-6:
                raise AssertionError("Coordinate roundtrip failed")
            lines.append("0 " + " ".join(f"{v:.10f}" for v in normalized))
            counts[part] += 1
        (labeldir/f"{i:05d}.txt").write_text("\n".join(lines),encoding="utf-8")
        if not lines:
            negatives[part] += 1
        if part == "train" and len(samples) < 12 and lines:
            draw = ImageDraw.Draw(image)
            for *box,cls in boxes[name]:
                draw.rectangle(box, outline="red",width=3)
                draw.text((box[0], max(0,box[1]-12)), str(cls),fill="red")
            samples.append(image.resize((680,400)))
    if sum(counts.values()) != sum(map(len, boxes.values())):
        raise AssertionError("Lost annotations")
    # Relative to this YAML file; Ultralytics resolves absolute root explicitly at training time.
    (out/"dataset.yaml").write_text("train: images/train\nval: images/val\ntest: images/test\nnames:\n  0: traffic_sign\n",encoding="utf-8")
    write_json(out/"ground_truth.json", {name:[list(b) for b in value] for name,value in boxes.items()})
    write_json(out/"integrity.json", {"boxes":dict(counts),"background_images":dict(negatives),"image_counts":{"train":480,"val":120,"test":300},"seed":seed,"split":"Official 0..599 development / 600..899 test; development grouped in adjacent blocks of 30. Sequence independence not guaranteed."})
    if samples:
        sheet=Image.new("RGB",(680*3,400*4))
        for j,img in enumerate(samples):
            sheet.paste(img,((j%3)*680,(j//3)*400))
        sheet.save(out/"annotation_preview.jpg")
    return dict(counts)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=["download","prepare"])
    p.add_argument("--root",default="data"); p.add_argument("--seed",type=int,default=42)
    args=p.parse_args(); root=Path(args.root).resolve()
    if args.action=="download": download(root)
    else:
        print("GTSRB",prepare_gtsrb(root,args.seed))
        print("GTSDB boxes",prepare_gtsdb(root,args.seed))


if __name__=="__main__":
    main()
