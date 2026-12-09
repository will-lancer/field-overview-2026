"""Growth video, step 2 on Modal: run scripts/video/render_video.py in the cloud (keeps the laptop free).

Ships the renderer, its inputs and the extracted fonts into the container, renders there, and brings back the MP4 and
stills into figures/video/.

Usage:
  uv run modal run scripts/video/modal_render.py --npz data/intermediate/video/aligned_f10.npz            # full clip
  uv run modal run scripts/video/modal_render.py --npz data/intermediate/video/aligned_f10.npz --preview 100,390  # stills
"""
import pathlib

import modal

W = "/root/work"
INPUTS = ["scripts/video/render_video.py", "data/intermediate/corpus/embedded_items.jsonl", "data/intermediate/embeddings/kmeans_labels_jasper.json",
          "data/annotations/area_names.json"]
if modal.is_local():  # on this machine (not in the cloud container): download the inputs that are missing
    from field_overview.data import need
    need(*[f for f in INPUTS if f.startswith("data/")])
app = modal.App("field-overview-2026-render")
img = (modal.Image.debian_slim(python_version="3.12").apt_install("ffmpeg")
       .pip_install("matplotlib==3.11.2", "numpy==2.5.5", "scipy==1.18.1")  # same as local: font fallback differs across versions
       .add_local_dir("local/fonts", f"{W}/local/fonts"))
for f in INPUTS:
    img = img.add_local_file(f, f"{W}/{f}")


@app.function(image=img, cpu=8, memory=16384, timeout=3600)
def render(npz_name: str, npz_bytes: bytes, preview: str = "", views: str = ""):
    import os
    import subprocess

    os.chdir(W)
    pathlib.Path("data/intermediate/video").mkdir(parents=True, exist_ok=True)
    pathlib.Path(f"data/intermediate/video/{npz_name}").write_bytes(npz_bytes)
    env = dict(os.environ, PREVIEW=preview) if preview else dict(os.environ)
    if views:
        env["STILL_VIEWS"] = views
    subprocess.run(["python", "scripts/video/render_video.py", f"data/intermediate/video/{npz_name}", "dark"], check=True, env=env)
    return {p.name: p.read_bytes() for p in pathlib.Path("figures/video").iterdir()}


@app.local_entrypoint()
def main(npz: str = "data/intermediate/video/aligned_f10.npz", preview: str = "", views: str = ""):
    p = pathlib.Path(npz)
    files = render.remote(p.name, p.read_bytes(), preview, views)
    out = pathlib.Path("figures/video")
    out.mkdir(parents=True, exist_ok=True)
    for name, b in files.items():
        if preview and name.endswith(".mp4"):
            continue  # a preview run makes no real clip
        (out / name).write_bytes(b)
        print("wrote", out / name)
