"""Phone video -> 3D: classical (COLMAP), learned (VGGT) and a hybrid of the two.

    python recon.py frames video.mp4 frames/     # needs ffmpeg
    python recon.py colmap frames/               # CPU is fine
    python recon.py vggt frames/                 # needs a GPU (see colab.ipynb)
    python recon.py hybrid frames/               # VGGT cameras refined by classical geometry
    python recon.py compare [--gt DIR]           # score the runs above
    python recon.py bench frames/ [--gt DIR]     # all three methods with fewer and fewer images

Results go to web/data/, which web/index.html displays.
"""
import argparse
import json
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np

OUT = Path(__file__).parent / "web" / "data"
MAX_POINTS = 100_000
METHODS = ("colmap", "vggt", "hybrid")
SCHEDULE = (64, 32, 16, 8, 4, 4)  # pixels, coarse to fine, for the hybrid method


def image_paths(folder):
    paths = sorted(p for p in Path(folder).iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    if len(paths) < 3:
        raise SystemExit(f"need at least 3 images in {folder}, found {len(paths)}")
    return paths


def write_ply(path, xyz, rgb):
    if len(xyz) > MAX_POINTS:
        keep = np.random.default_rng(0).choice(len(xyz), MAX_POINTS, replace=False)
        xyz, rgb = xyz[keep], rgb[keep]
    verts = np.empty(len(xyz), dtype=[(n, "<f4") for n in "xyz"] + [(n, "u1") for n in ("red", "green", "blue")])
    for i, n in enumerate("xyz"):
        verts[n] = xyz[:, i]
    for i, n in enumerate(("red", "green", "blue")):
        verts[n] = rgb[:, i]
    header = "ply\nformat binary_little_endian 1.0\n" f"element vertex {len(verts)}\n"
    header += "".join(f"property float {n}\n" for n in "xyz")
    header += "".join(f"property uchar {n}\n" for n in ("red", "green", "blue")) + "end_header\n"
    Path(path).write_bytes(header.encode() + verts.tobytes())


# A "run" is a dict: names, R, t, xyz, rgb, seconds, images_total, device (and focal for VGGT).
# Poses are camera-from-world: x_cam = R @ x_world + t.

def as_run(rec, seconds, total):
    """Turn a pycolmap Reconstruction into a run."""
    images = sorted((im for im in rec.images.values() if im.has_pose), key=lambda im: im.name)
    poses = [im.cam_from_world() for im in images]
    points = list(rec.points3D.values())
    return {"names": np.array([Path(im.name).name for im in images]),
            "R": np.array([p.rotation.matrix() for p in poses]),
            "t": np.array([p.translation for p in poses]),
            "xyz": np.array([p.xyz for p in points]).reshape(-1, 3),
            "rgb": np.array([p.color for p in points], dtype=np.uint8).reshape(-1, 3),
            "seconds": seconds, "images_total": total, "device": "CPU"}


def match(folder, db):
    """SIFT features and exhaustive matching, one shared camera (frames come from one phone)."""
    import pycolmap

    pycolmap.extract_features(db, folder, camera_mode=pycolmap.CameraMode.SINGLE)
    pycolmap.match_exhaustive(db)


def run_colmap(folder):
    """Returns None if COLMAP cannot reconstruct the images."""
    import pycolmap

    total = len(image_paths(folder))
    start = time.time()
    with tempfile.TemporaryDirectory() as work:
        db = Path(work) / "db.db"
        match(folder, db)
        maps = pycolmap.incremental_mapping(db, folder, work)
        if not maps:
            return None
        return as_run(max(maps.values(), key=lambda r: r.num_reg_images()), time.time() - start, total)


def load_vggt():
    import torch
    from vggt.models.vggt import VGGT

    if not torch.cuda.is_available():
        raise SystemExit("VGGT needs a CUDA GPU here; use colab.ipynb")
    return VGGT.from_pretrained("facebook/VGGT-1B").eval().cuda()


def run_vggt(model, folder, conf_percentile=50):
    import torch
    from PIL import Image
    from vggt.utils.load_fn import load_and_preprocess_images
    from vggt.utils.pose_enc import pose_encoding_to_extri_intri

    paths = image_paths(folder)
    images = load_and_preprocess_images([str(p) for p in paths]).cuda()
    # Not is_bf16_supported(): it is true on a T4, where bfloat16 attention falls back to the
    # slow path that builds the full token-by-token matrix (32 GiB for 25 images).
    dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
    torch.cuda.synchronize()
    start = time.time()  # inference only; model loading is not counted
    with torch.no_grad(), torch.autocast("cuda", dtype=dtype):
        pred = model(images)
    torch.cuda.synchronize()
    seconds = time.time() - start

    extrinsic, intrinsic = pose_encoding_to_extri_intri(pred["pose_enc"], images.shape[-2:])
    extrinsic = extrinsic[0].float().cpu().numpy()
    # focal length in pixels of the original photos (VGGT saw them resized to this width)
    focal = float(intrinsic[0, :, 0, 0].float().median()) * Image.open(paths[0]).width / images.shape[-1]
    xyz = pred["world_points"][0].float().cpu().numpy().reshape(-1, 3)
    conf = pred["world_points_conf"][0].float().cpu().numpy().reshape(-1)
    rgb = (images.permute(0, 2, 3, 1).cpu().numpy().reshape(-1, 3) * 255).astype(np.uint8)
    keep = conf >= np.percentile(conf, conf_percentile)
    xyz, rgb = xyz[keep], rgb[keep]
    keep = np.random.default_rng(0).permutation(len(xyz))[:MAX_POINTS]
    return {"names": np.array([p.name for p in paths]), "R": extrinsic[:, :, :3], "t": extrinsic[:, :, 3],
            "xyz": xyz[keep], "rgb": rgb[keep], "seconds": seconds, "images_total": len(paths),
            "device": torch.cuda.get_device_name(), "focal": focal}


def run_hybrid(folder, init, schedule=SCHEDULE):
    """Start from VGGT's cameras, then triangulate SIFT matches and bundle adjust.

    Unlike incremental mapping, nothing has to be registered one image at a time: every camera
    already has an initial pose. `schedule` is the reprojection error tolerated in each round, in
    pixels. It starts loose because COLMAP's default (4 px) throws away most matches when the
    starting cameras are a few degrees off, and bundle adjustment then has too little to work with.
    """
    import pycolmap

    total = len(image_paths(folder))
    start = time.time()
    with tempfile.TemporaryDirectory() as work:
        db_path = Path(work) / "db.db"
        match(folder, db_path)
        rec = pycolmap.Reconstruction()
        db = pycolmap.Database.open(db_path)
        for camera in db.read_all_cameras():
            if "focal" in init:
                params = camera.params
                params[0] = float(init["focal"])  # SIMPLE_RADIAL: f, cx, cy, k
                camera.params = params
            rec.add_camera_with_trivial_rig(camera)
        pose = {str(n): (r, t) for n, r, t in zip(init["names"], init["R"], init["t"])}
        for image in db.read_all_images():
            r, t = pose[Path(image.name).name]
            u, _, vt = np.linalg.svd(r.astype(float))  # nearest exact rotation
            rigid = pycolmap.Rigid3d(pycolmap.Rotation3d(u @ vt), t.astype(float))
            rec.add_image_with_trivial_frame(image, rigid)
        db.close()
        focal = next(iter(rec.cameras.values())).params[0]
        for px in schedule:
            options = pycolmap.IncrementalPipelineOptions()
            tri = options.triangulation
            tri.create_max_angle_error = tri.continue_max_angle_error = max(2.0, np.degrees(np.arctan(px / focal)))
            tri.merge_max_reproj_error = tri.complete_max_reproj_error = px
            options.mapper.filter_max_reproj_error = px
            rec = pycolmap.triangulate_points(rec, db_path, folder, work, options=options)
            if not rec.num_points3D():
                print("hybrid: no matches could be triangulated, keeping the starting cameras")
                break
            adjust = pycolmap.BundleAdjustmentOptions()
            adjust.ceres.loss_function_type = pycolmap.LossFunctionType.SOFT_L1  # resists bad matches
            adjust.print_summary = False
            pycolmap.bundle_adjustment(rec, adjust)
        run = as_run(rec, time.time() - start + float(init["seconds"]), total)
    run["device"] = f"{init['device']} + CPU"
    return run


def save_run(method, run):
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / f"{method}.npz", **run)
    write_ply(OUT / f"{method}.ply", run["xyz"], run["rgb"])
    print(method, f"{float(run['seconds']):.1f}s, {len(run['names'])}/{int(run['images_total'])} images, "
          f"{len(run['xyz'])} points")


def load_run(method):
    path = OUT / f"{method}.npz"
    return dict(np.load(path)) if path.exists() else None


def load_gt(folder):
    """Ground-truth poses from a COLMAP-format model (cameras, images, points3D), e.g. ETH3D."""
    import pycolmap

    return as_run(pycolmap.Reconstruction(folder), 0, 0)


def frames(video, folder, count):
    probe = ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", video]
    duration = float(subprocess.check_output(probe, text=True))
    Path(folder).mkdir(parents=True, exist_ok=True)
    vf = f"fps={count / duration},scale='min(1600,iw)':-2"
    subprocess.run(["ffmpeg", "-v", "error", "-i", video, "-vf", vf, "-frames:v", str(count),
                    "-q:v", "2", f"{folder}/%04d.jpg"], check=True)
    print(f"{len(image_paths(folder))} frames in {folder}")


def colmap(folder):
    run = run_colmap(folder)
    if run is None:
        raise SystemExit("COLMAP could not reconstruct: add more overlap or texture")
    save_run("colmap", run)


def vggt(folder, conf_percentile):
    save_run("vggt", run_vggt(load_vggt(), folder, conf_percentile))


def hybrid(folder):
    init = load_run("vggt")
    if init is None:
        raise SystemExit("run `python recon.py vggt frames/` first")
    save_run("hybrid", run_hybrid(folder, init))


def umeyama(src, dst):
    """Scale s, rotation R, shift t minimising ||s R src + t - dst||^2."""
    mu_s, mu_d = src.mean(0), dst.mean(0)
    a, b = src - mu_s, dst - mu_d
    u, sing, vt = np.linalg.svd(b.T @ a / len(src))
    sign = np.ones(3)
    sign[2] = np.sign(np.linalg.det(u @ vt))  # forbid reflections
    rot = u @ np.diag(sign) @ vt
    scale = (sing * sign).sum() / a.var(0).sum()
    return scale, rot, mu_d - scale * rot @ mu_s


def centres(rot, trans):
    return -np.einsum("nji,nj->ni", rot, trans)


def pose_agreement(a, b):
    """Align run b onto run a using the images both posed. Returns (s, R, t, metrics)."""
    shared = sorted(set(a["names"]) & set(b["names"]))
    if len(shared) < 3:
        raise ValueError("fewer than 3 shared images, cannot align")
    ia = [list(a["names"]).index(n) for n in shared]
    ib = [list(b["names"]).index(n) for n in shared]
    ca = centres(a["R"][ia], a["t"][ia])
    s, rot, t = umeyama(centres(b["R"][ib], b["t"][ib]), ca)
    cb = s * centres(b["R"][ib], b["t"][ib]) @ rot.T + t
    size = np.linalg.norm(ca - ca.mean(0), axis=1).max()
    # camera-to-world of b after alignment is rot @ R_b^T; compare with R_a^T
    rel = [ra @ rot @ rb.T for ra, rb in zip(a["R"][ia], b["R"][ib])]
    angles = [np.degrees(np.arccos(np.clip((np.trace(m) - 1) / 2, -1, 1))) for m in rel]
    return s, rot, t, {
        "shared_images": len(shared),
        "position_difference_pct": round(float(np.sqrt(((ca - cb) ** 2).sum(1).mean()) / size * 100), 2),
        "rotation_difference_deg": round(float(np.median(angles)), 2),
    }


def summary(run):
    return {"seconds": round(float(run["seconds"]), 1), "images_used": len(run["names"]),
            "images_total": int(run["images_total"]), "points": len(run["xyz"]), "device": str(run["device"])}


def compare(gt):
    runs = {m: r for m in METHODS if (r := load_run(m)) is not None}
    if not runs or (gt is None and "colmap" not in runs):
        raise SystemExit("run `python recon.py colmap frames/` (and vggt, hybrid) first, or pass --gt")
    reference = load_gt(gt) if gt else runs["colmap"]
    r0, t0 = reference["R"][0], reference["t"][0]
    metrics = {"reference": "ground truth" if gt else "COLMAP", "methods": {}}
    for method, run in runs.items():
        s, rot, t, score = pose_agreement(reference, run)
        metrics["methods"][method] = summary(run) | score
        # Draw every cloud as seen by the reference's first camera, so the views line up and the
        # viewer opens looking the way the first photo did.
        write_ply(OUT / f"{method}.ply", (s * run["xyz"] @ rot.T + t) @ r0.T + t0, run["rgb"])
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps(metrics, indent=2))


def subset(paths, count):
    """`count` images spread evenly over the sequence."""
    return [paths[i] for i in np.linspace(0, len(paths) - 1, count).round().astype(int)]


def bench(folder, gt, counts, name):
    """Stress test: score every method as the number of images shrinks."""
    paths = image_paths(folder)
    counts = sorted({min(c, len(paths)) for c in counts if c >= 3}, reverse=True)
    model = load_vggt()
    truth = load_gt(gt) if gt else None
    rows = []
    for count in counts:
        with tempfile.TemporaryDirectory() as tmp:
            for p in subset(paths, count):
                shutil.copy(p, tmp)
            found = {"colmap": run_colmap(tmp), "vggt": run_vggt(model, tmp)}
            found["hybrid"] = run_hybrid(tmp, found["vggt"])
        # without ground truth, COLMAP on the full set is the reference for every row
        if truth is None:
            if found["colmap"] is None:
                raise SystemExit("COLMAP failed on the full set, so there is no reference; pass --gt")
            truth = found["colmap"]
        for method, run in found.items():
            row = {"images": count, "method": method, "images_used": 0 if run is None else len(run["names"])}
            if run is not None:
                row["seconds"] = round(float(run["seconds"]), 1)
                try:
                    row |= pose_agreement(truth, run)[3]
                except ValueError:
                    pass  # too few cameras to score: the row shows only how many were posed
            rows.append(row)
            print(row)
        OUT.mkdir(parents=True, exist_ok=True)
        result = {"scene": name or Path(folder).name, "rows": rows,
                  "reference": "ground truth" if gt else "COLMAP on all images"}
        (OUT / "bench.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("frames")
    p.add_argument("video")
    p.add_argument("folder")
    p.add_argument("--count", type=int, default=30)
    sub.add_parser("colmap").add_argument("folder")
    p = sub.add_parser("vggt")
    p.add_argument("folder")
    p.add_argument("--conf-percentile", type=float, default=50, help="drop points below this confidence")
    sub.add_parser("hybrid").add_argument("folder")
    sub.add_parser("compare").add_argument("--gt", help="folder with a ground-truth COLMAP model")
    p = sub.add_parser("bench")
    p.add_argument("folder")
    p.add_argument("--gt", help="folder with a ground-truth COLMAP model")
    p.add_argument("--counts", type=int, nargs="+", default=[25, 12, 8, 5], help="image counts to try")
    p.add_argument("--name", help="scene name shown in the viewer")
    args = vars(ap.parse_args())
    command = args.pop("cmd")
    {"frames": frames, "colmap": colmap, "vggt": vggt, "hybrid": hybrid,
     "compare": compare, "bench": bench}[command](**args)
