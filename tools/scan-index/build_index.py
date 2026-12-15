#!/usr/bin/env python3
"""
Bygger Magic Helpers database til billedgenkendelse af kort ("scan index").

For hvert papirkort hos Scryfall laves et "fingeraftryk" (256 tal) med
billedmodellen mtg_card_identification_embeddings (MIT, dhvazquez på Hugging
Face). Appen laver samme fingeraftryk af kameraets billede og finder det
nærmeste kort i databasen.

Kører i GitHub Actions (se .github/workflows/pages.yml). Kun kort der er nye
siden sidst, bliver regnet ud: den forrige database hentes fra den udgivne side
og genbruges.

Output i --out (fx _site/scan):
  index.json                manifest (hentes altid frisk af appen)
  emb-<hash>-<n>.bin        fingeraftryk, int8, 256 bytes pr. kort
  meta-<hash>.json          navn, sæt, nummer, sprog og side for hvert kort
  keys-<hash>.json          billed-nøgler (kun til næste kørsel, appen bruger dem ikke)
  model/*.onnx              modellen, så appen henter den fra samme sted

Brug:
  python build_index.py --out _site/scan --site-url https://wumbaskywalker.github.io/Magic-Helper/
  python build_index.py --out _site/scan --site-url ... --mirror-only   (kopiér bare den forrige)
  python build_index.py --out /tmp/x --bulk test.json --model m.onnx --image-dir imgs/ --no-previous   (lokal test)
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import hashlib
import io
import json
import os
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import requests
from PIL import Image

FORMAT = 1
DIMS = 256
WIDTH, HEIGHT = 320, 448                      # modellens input (B x H x W)
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
SHARD_ENTRIES = 32768                         # 8 MB pr. fil
HF_REPO = "dhvazquez/mtg_card_identification_embeddings"
UA = "MagicHelperScanIndex/1.0 (+https://github.com/wumbaskywalker/Magic-Helper)"
HEADERS = {"User-Agent": UA, "Accept": "application/json;q=0.9,*/*;q=0.8"}
# Sæt-typer der ikke er rigtige kort at scanne
SKIP_LAYOUTS = {"art_series", "token_double_faced_art"}


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ── Modellen ────────────────────────────────────────────────────────────────
def find_model_files(session: requests.Session) -> dict:
    """Find den nyeste træningskørsels fp32- og int8-fil i Hugging Face-repoet."""
    r = session.get(f"https://huggingface.co/api/models/{HF_REPO}", timeout=60)
    r.raise_for_status()
    files = [s["rfilename"] for s in r.json().get("siblings", [])]
    onnx_files = [f for f in files if f.endswith(".onnx") and "/onnx/" in f]
    if not onnx_files:
        raise RuntimeError("no ONNX files found in " + HF_REPO)
    latest = sorted({f.split("/")[0] for f in onnx_files})[-1]
    pick = {}
    for kind in ("fp32", "int8", "fp16"):
        cands = [f for f in onnx_files if f.startswith(latest + "/") and kind in f.rsplit("/", 1)[-1]]
        if cands:
            pick[kind] = sorted(cands)[0]
    if "fp32" not in pick:
        raise RuntimeError(f"no fp32 model in {latest}: {onnx_files}")
    log("model run", latest, pick)
    return {"run": latest, **pick}


def download(session: requests.Session, url: str, dest: Path):
    with session.get(url, timeout=300, stream=True) as r:
        r.raise_for_status()
        tmp = dest.with_suffix(dest.suffix + ".part")
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)
        tmp.replace(dest)


# ── Kortene ─────────────────────────────────────────────────────────────────
def _read_bulk(path: Path) -> list:
    """Læs Scryfalls bulk-fil: JSON-liste eller JSON Lines, evt. gzip-komprimeret."""
    import gzip
    with open(path, "rb") as f:
        gz = f.read(2) == b"\x1f\x8b"
    opener = gzip.open if gz else open
    with opener(path, "rt", encoding="utf-8") as f:
        first = f.read(1)
        while first and first.isspace():
            first = f.read(1)
        if first == "[":
            return json.loads(first + f.read())
        cards = []
        line = first + f.readline()
        while line:
            line = line.strip().rstrip(",")
            if line and line not in ("[", "]"):
                cards.append(json.loads(line))
            line = f.readline()
        return cards


def load_cards(session: requests.Session, bulk_path: str | None, cache_dir: Path) -> list:
    if bulk_path:
        return _read_bulk(Path(bulk_path))
    r = session.get("https://api.scryfall.com/bulk-data/default-cards", timeout=60)
    r.raise_for_status()
    info = r.json()
    dest = cache_dir / "default-cards.data"
    # Scryfall har skiftet felter før (download_uri -> jsonl_download_uri). Tag det
    # der findes; ellers deres faste adresse, der sender videre til filen.
    url = next((info[k] for k in ("jsonl_download_uri", "download_uri", "download_url")
                if isinstance(info.get(k), str)), None)
    if not url:
        log("bulk-data response has no download address; fields:", sorted(info.keys()))
        url = "https://api.scryfall.com/bulk-data/default-cards?format=file"
    log("downloading bulk data", info.get("updated_at"), url)
    download(session, url, dest)
    log(f"bulk data: {dest.stat().st_size / 1e6:.0f} MB")
    cards = _read_bulk(dest)
    log(f"bulk data: {len(cards)} cards")
    return cards


def entries_from_cards(cards: list) -> list:
    """Én post pr. billede: kort med to sider giver to poster."""
    out = []
    for c in cards:
        if c.get("digital") or c.get("oversized") or "paper" not in (c.get("games") or []):
            continue
        if c.get("layout") in SKIP_LAYOUTS or c.get("image_status") in ("missing", "placeholder"):
            continue
        faces = []
        if c.get("image_uris"):
            faces.append((0, c["image_uris"].get("normal"), c.get("name", "")))
        elif c.get("card_faces"):
            for i, face in enumerate(c["card_faces"][:2]):
                uris = face.get("image_uris") or {}
                faces.append((i, uris.get("normal"), face.get("name") or c.get("name", "")))
        for face, url, face_name in faces:
            if not url:
                continue
            out.append({
                "key": hashlib.sha1(url.encode()).hexdigest()[:16],
                "url": url,
                "name": c.get("name", ""),
                "face_name": face_name,
                "set": c.get("set", ""),
                "cn": c.get("collector_number", ""),
                "lang": c.get("lang", "en"),
                "face": face,
                "released": c.get("released_at", ""),
            })
    # Nyeste først: ved ens kunst vinder den nyeste udgave i appens forslag.
    out.sort(key=lambda e: (e["released"], e["set"], e["cn"], e["face"]), reverse=True)
    return out


# ── Forrige database ────────────────────────────────────────────────────────
def load_previous(session: requests.Session, site_url: str, model_run: str | None):
    """Returnerer {key: int8-vektor}, eller {} hvis der ingen er/den ikke passer."""
    base = site_url.rstrip("/") + "/scan/"
    try:
        r = session.get(base + "index.json", params={"t": int(time.time())}, timeout=60)
        if r.status_code != 200:
            log("no previous index", r.status_code)
            return {}, None
        idx = r.json()
    except Exception as e:  # noqa: BLE001
        log("no previous index", e)
        return {}, None
    if idx.get("format") != FORMAT or (model_run and idx.get("model", {}).get("run") != model_run):
        log("previous index has another format/model — rebuilding everything")
        return {}, idx
    keys = session.get(base + idx["keys"], timeout=120).json()
    vecs = []
    for shard in idx["shards"]:
        b = session.get(base + shard["file"], timeout=300).content
        vecs.append(np.frombuffer(b, dtype=np.int8).reshape(-1, DIMS))
    vecs = np.concatenate(vecs) if vecs else np.zeros((0, DIMS), np.int8)
    if len(keys) != len(vecs):
        log("previous index is inconsistent — rebuilding everything")
        return {}, idx
    log(f"previous index: {len(keys)} entries")
    return dict(zip(keys, vecs)), idx


def mirror_previous(session: requests.Session, site_url: str, out: Path) -> bool:
    """Kopiér den udgivne database uændret (bruges ved almindelige opdateringer af appen)."""
    base = site_url.rstrip("/") + "/scan/"
    r = session.get(base + "index.json", params={"t": int(time.time())}, timeout=60)
    if r.status_code != 200:
        return False
    idx = r.json()
    if idx.get("format") != FORMAT:
        return False
    out.mkdir(parents=True, exist_ok=True)
    (out / "model").mkdir(exist_ok=True)
    names = [s["file"] for s in idx["shards"]] + [idx["meta"], idx["keys"]]
    names += ["model/" + Path(f).name for f in idx["model"]["files"].values()]
    names += ["model/LICENSE.txt"]
    for name in names:
        download(session, base + name, out / name)
    (out / "index.json").write_text(json.dumps(idx, separators=(",", ":")), encoding="utf-8")
    log(f"mirrored previous index ({idx['count']} entries)")
    return True


# ── Fingeraftryk ────────────────────────────────────────────────────────────
def preprocess(img: Image.Image) -> np.ndarray:
    img = img.convert("RGB").resize((WIDTH, HEIGHT), Image.BILINEAR)
    a = np.asarray(img, dtype=np.float32) / 255.0
    a = (a - MEAN) / STD
    return a.transpose(2, 0, 1)                   # CHW


def quantize(v: np.ndarray) -> np.ndarray:
    """int8 med egen skala pr. vektor. Appen dividerer med vektorens længde, så
    skalaen ikke påvirker cosinus-ligheden."""
    m = np.abs(v).max(axis=1, keepdims=True)
    m[m == 0] = 1
    return np.clip(np.rint(v / m * 127), -127, 127).astype(np.int8)


def fetch_image(session, entry, image_dir: Path | None):
    if image_dir is not None:
        return Image.open(image_dir / (entry["key"] + ".jpg"))
    for attempt in range(4):
        try:
            r = session.get(entry["url"], timeout=60)
            if r.status_code == 200:
                return Image.open(io.BytesIO(r.content))
            if r.status_code == 404:
                return None
        except requests.RequestException:
            pass
        time.sleep(1.5 * (attempt + 1))
    return None


def embed_new(entries: list, todo: list, model_path: Path, session, image_dir, workers: int) -> dict:
    import onnxruntime as ort
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = max(1, (os.cpu_count() or 2))
    sess = ort.InferenceSession(str(model_path), opts, providers=["CPUExecutionProvider"])
    inp = sess.get_inputs()[0]
    in_dtype = np.float16 if inp.type == "tensor(float16)" else np.float32
    log("model input", inp.name, inp.shape, inp.type)
    result, failed = {}, 0
    batch_x, batch_k = [], []
    t0 = time.time()

    def flush():
        if not batch_x:
            return
        z = sess.run(None, {inp.name: np.stack(batch_x).astype(in_dtype)})[0].astype(np.float32)
        z /= np.maximum(np.linalg.norm(z, axis=1, keepdims=True), 1e-12)
        for k, q in zip(batch_k, quantize(z)):
            result[k] = q
        batch_x.clear(); batch_k.clear()

    with cf.ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(fetch_image, session, e, image_dir): e for e in todo}
        for i, fut in enumerate(cf.as_completed(futures), 1):
            e = futures[fut]
            try:
                img = fut.result()
                if img is None:
                    failed += 1
                else:
                    batch_x.append(preprocess(img)); batch_k.append(e["key"])
            except Exception:  # noqa: BLE001
                failed += 1
            if len(batch_x) >= 32:
                flush()
            if i % 2000 == 0:
                rate = i / (time.time() - t0)
                log(f"{i}/{len(todo)} images ({rate:.0f}/s, ~{(len(todo) - i) / max(rate, 1e-6) / 60:.0f} min left, {failed} failed)")
    flush()
    log(f"embedded {len(result)} new images, {failed} failed")
    return result


# ── Skriv databasen ─────────────────────────────────────────────────────────
def write_index(out: Path, entries: list, vectors: dict, model_info: dict, model_files: dict):
    keep = [e for e in entries if e["key"] in vectors]
    mat = np.stack([vectors[e["key"]] for e in keep]) if keep else np.zeros((0, DIMS), np.int8)
    digest = hashlib.sha1(mat.tobytes()).hexdigest()[:10]
    out.mkdir(parents=True, exist_ok=True)
    for old in list(out.glob("emb-*.bin")) + list(out.glob("meta-*.json")) + list(out.glob("keys-*.json")):
        old.unlink()
    shards = []
    for i in range(0, len(keep), SHARD_ENTRIES):
        name = f"emb-{digest}-{i // SHARD_ENTRIES}.bin"
        (out / name).write_bytes(mat[i:i + SHARD_ENTRIES].tobytes())
        shards.append({"file": name, "count": int(min(SHARD_ENTRIES, len(keep) - i))})

    names, name_ix, sets, set_ix = [], {}, [], {}
    col_n, col_s, col_c, col_f, langs = [], [], [], [], {}
    for i, e in enumerate(keep):
        label = e["face_name"] if e["face"] else e["name"]
        if label not in name_ix:
            name_ix[label] = len(names); names.append(label)
        if e["set"] not in set_ix:
            set_ix[e["set"]] = len(sets); sets.append(e["set"])
        col_n.append(name_ix[label]); col_s.append(set_ix[e["set"]]); col_c.append(e["cn"]); col_f.append(e["face"])
        if e["lang"] != "en":
            langs[i] = e["lang"]
    meta = {"names": names, "sets": sets, "n": col_n, "s": col_s, "c": col_c, "f": col_f, "lang": langs}
    meta_name = f"meta-{digest}.json"
    keys_name = f"keys-{digest}.json"
    (out / meta_name).write_text(json.dumps(meta, separators=(",", ":"), ensure_ascii=False), encoding="utf-8")
    (out / keys_name).write_text(json.dumps([e["key"] for e in keep], separators=(",", ":")), encoding="utf-8")
    index = {
        "format": FORMAT,
        "built": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "count": len(keep), "dims": DIMS, "quant": "int8-per-vector",
        "input": {"width": WIDTH, "height": HEIGHT, "mean": MEAN.tolist(), "std": STD.tolist(), "layout": "NCHW"},
        "model": {"repo": HF_REPO, "run": model_info.get("run"), "license": "MIT", "files": model_files},
        "shards": shards, "meta": meta_name, "keys": keys_name,
    }
    (out / "index.json").write_text(json.dumps(index, separators=(",", ":")), encoding="utf-8")
    size = sum(f.stat().st_size for f in out.glob("*") if f.is_file()) / 1e6
    log(f"wrote index: {len(keep)} entries, {len(shards)} shards, {size:.1f} MB")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--site-url", default="https://wumbaskywalker.github.io/Magic-Helper/")
    ap.add_argument("--mode", choices=["auto", "build", "mirror"], default="build",
                    help="auto: kopiér den forrige database hvis den findes, ellers byg")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0, help="kun de N nyeste (test)")
    # lokal test
    ap.add_argument("--bulk"); ap.add_argument("--model"); ap.add_argument("--image-dir")
    ap.add_argument("--no-previous", action="store_true")
    a = ap.parse_args()

    out = Path(a.out)
    session = requests.Session(); session.headers.update(HEADERS)
    adapter = requests.adapters.HTTPAdapter(pool_connections=a.workers, pool_maxsize=a.workers * 2)
    session.mount("https://", adapter)

    if a.mode in ("auto", "mirror"):
        try:
            if mirror_previous(session, a.site_url, out):
                return 0
        except Exception as e:  # noqa: BLE001
            log("mirror failed:", e)
        if a.mode == "mirror":
            return 1
        log("no usable previous index — building")

    work = Path(os.environ.get("RUNNER_TEMP", "/tmp")) / "scan-index"
    work.mkdir(parents=True, exist_ok=True)
    model_dir = out / "model"; model_dir.mkdir(parents=True, exist_ok=True)

    if a.model:                                        # lokal test
        model_info = {"run": "local-test"}
        shutil.copy(a.model, model_dir / "mtg_embed_fp32.onnx")
        shutil.copy(a.model, model_dir / "mtg_embed_int8.onnx")
        model_files = {"fp32": "model/mtg_embed_fp32.onnx", "int8": "model/mtg_embed_int8.onnx"}
    else:
        model_info = find_model_files(session)
        model_files = {}
        for kind in ("fp32", "int8", "fp16"):
            if kind in model_info:
                name = Path(model_info[kind]).name
                download(session, f"https://huggingface.co/{HF_REPO}/resolve/main/{model_info[kind]}", model_dir / name)
                model_files[kind] = "model/" + name
    (model_dir / "LICENSE.txt").write_text(
        "mtg_card_identification_embeddings by Diego Vazquez (dhvazquez), MIT License.\n"
        f"https://huggingface.co/{HF_REPO}\n", encoding="utf-8")

    cards = load_cards(session, a.bulk, work)
    entries = entries_from_cards(cards)
    del cards
    if a.limit:
        entries = entries[:a.limit]
    log(f"{len(entries)} card images in Scryfall's paper card data")

    previous = {}
    if not a.no_previous:
        previous, _ = load_previous(session, a.site_url, model_info.get("run"))
    vectors = {e["key"]: previous[e["key"]] for e in entries if e["key"] in previous}
    todo = [e for e in entries if e["key"] not in vectors]
    log(f"reused {len(vectors)}, new {len(todo)}")
    if todo:
        vectors.update(embed_new(entries, todo, out / model_files["fp32"], session,
                                 Path(a.image_dir) if a.image_dir else None, a.workers))
    if len(vectors) < 0.9 * len(entries):
        log(f"too many images failed ({len(vectors)}/{len(entries)}) — not publishing")
        return 1
    write_index(out, entries, vectors, model_info, model_files)
    return 0


if __name__ == "__main__":
    sys.exit(main())
