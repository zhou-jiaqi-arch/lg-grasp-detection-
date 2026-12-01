"""
Build a clean, scene-disjoint Grasp-Anything++ benchmark subset:
  - Parses ZIP64 central directory (image_cd.bin)
  - Matches multi-part language prompts (grasp_instructions.zip) and
    6-column positive grasp labels (grasp_label_positive.zip: [score, cx, cy, w, h, theta_deg])
  - Fetches only the required unique 416x416 scene images via HTTP Range requests
  - Splits strictly by scene hash (80% train / 10% val / 10% test) to prevent scene leakage
"""

import argparse
import io
import json
import math
import os
import pickle
import random
import struct
import time
import zipfile
import zlib
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests
import torch

SIZE_AA = 34359738368
URL_AA = "https://huggingface.co/datasets/airvlab/Grasp-Anything/resolve/main/image_part_aa"
URL_AB = "https://huggingface.co/datasets/airvlab/Grasp-Anything/resolve/main/image_part_ab"


def parse_cd_first_k_scenes(cd_path: str, max_scenes: int = 8000):
    """Parse first max_scenes image entries from image_cd.bin."""
    lookup = {}
    with open(cd_path, "rb") as f:
        buf = f.read()
    pos = 0
    n = len(buf)
    while pos + 46 <= n and len(lookup) < max_scenes:
        if buf[pos : pos + 4] != b"PK\x01\x02":
            break
        hdr = struct.unpack_from("<4sHHHHHHIIIHHHHHII", buf, pos)
        comp_method = hdr[4]
        comp_size = hdr[8]
        uncomp_size = hdr[9]
        fname_len = hdr[10]
        extra_len = hdr[11]
        comment_len = hdr[12]
        local_hdr_offset = hdr[16]

        fname = buf[pos + 46 : pos + 46 + fname_len].decode("utf-8", errors="replace")
        if fname.startswith("image/") and fname.endswith(".jpg"):
            h = fname[6:-4]
            extra = buf[pos + 46 + fname_len : pos + 46 + fname_len + extra_len]
            epos = 0
            while epos + 4 <= len(extra):
                eid, esz = struct.unpack_from("<HH", extra, epos)
                edata = extra[epos + 4 : epos + 4 + esz]
                if eid == 0x0001:
                    idx = 0
                    if uncomp_size == 0xFFFFFFFF and idx + 8 <= len(edata):
                        uncomp_size = struct.unpack_from("<Q", edata, idx)[0]
                        idx += 8
                    if comp_size == 0xFFFFFFFF and idx + 8 <= len(edata):
                        comp_size = struct.unpack_from("<Q", edata, idx)[0]
                        idx += 8
                    if local_hdr_offset == 0xFFFFFFFF and idx + 8 <= len(edata):
                        local_hdr_offset = struct.unpack_from("<Q", edata, idx)[0]
                        idx += 8
                epos += 4 + esz
            lookup[h] = (comp_method, comp_size, local_hdr_offset)
        pos += 46 + fname_len + extra_len + comment_len
    return lookup


def download_one_image(scene_hash: str, meta: tuple, img_dir: str, proxy_url: str) -> bool:
    out_path = os.path.join(img_dir, f"{scene_hash}.jpg")
    if os.path.exists(out_path) and os.path.getsize(out_path) > 500:
        return True

    method, csize, offset = meta
    url = URL_AA if offset < SIZE_AA else URL_AB
    part_off = offset if offset < SIZE_AA else offset - SIZE_AA
    end_off = part_off + 256 + csize
    proxies = {"http": proxy_url, "https": proxy_url} if proxy_url else None

    for attempt in range(4):
        try:
            r = requests.get(
                url,
                headers={"Range": f"bytes={part_off}-{end_off}"},
                proxies=proxies,
                timeout=30,
            )
            if r.status_code not in (200, 206):
                time.sleep(0.5 * (attempt + 1))
                continue
            buf = r.content
            if buf[:4] != b"PK\x03\x04":
                time.sleep(0.5 * (attempt + 1))
                continue
            lh_fname_len, lh_extra_len = struct.unpack_from("<HH", buf, 26)
            data_start = 30 + lh_fname_len + lh_extra_len
            raw_data = buf[data_start : data_start + csize]
            if method == 8:
                raw_data = zlib.decompress(raw_data, -15)
            if len(raw_data) < 500:
                continue
            with open(out_path, "wb") as f:
                f.write(raw_data)
            return True
        except Exception:
            time.sleep(0.6 * (attempt + 1))
    return False


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default="/home/ai007/lg_grasp_detection/data")
    parser.add_argument("--out_dir", type=str, default="/home/ai007/lg_grasp_detection/data/subset")
    parser.add_argument("--num_scenes", type=int, default=4200)
    parser.add_argument("--max_samples", type=int, default=15000)
    parser.add_argument("--proxy", type=str, default="http://127.0.0.1:7897")
    parser.add_argument("--workers", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    img_dir = os.path.join(args.out_dir, "images")
    os.makedirs(img_dir, exist_ok=True)

    t0 = time.time()
    print("Step 1/4: Parsing candidate scenes from image_cd.bin...")
    cd_lookup = parse_cd_first_k_scenes(os.path.join(args.data_dir, "image_cd.bin"), max_scenes=args.num_scenes * 2)
    print(f"  Parsed {len(cd_lookup)} candidate scene entries in {time.time()-t0:.1f}s")

    print("Step 2/4: Matching instructions and positive grasp labels...")
    pos_zip_path = os.path.join(args.data_dir, "grasp_label_positive.zip")
    ins_zip_path = os.path.join(args.data_dir, "grasp_instructions.zip")

    scene_to_stems = defaultdict(list)
    with zipfile.ZipFile(pos_zip_path, "r") as zf_pos:
        for info in zf_pos.infolist():
            fn = info.filename
            if not fn.endswith(".pt"):
                continue
            base = fn.rsplit("/", 1)[-1][:-3]  # <hash>_<obj>_<part>
            scene_hash = base.split("_", 1)[0]
            if scene_hash in cd_lookup:
                scene_to_stems[scene_hash].append(base)

    # Prefer scenes with >= 2 prompts so language disambiguation is actively tested!
    multi_scenes = [h for h, stems in scene_to_stems.items() if len(stems) >= 2]
    single_scenes = [h for h, stems in scene_to_stems.items() if len(stems) == 1]
    random.shuffle(multi_scenes)
    random.shuffle(single_scenes)
    chosen_scenes = (multi_scenes + single_scenes)[: args.num_scenes]
    chosen_set = set(chosen_scenes)
    print(f"  Selected {len(chosen_scenes)} unique scenes ({len(multi_scenes)} multi-prompt available)")

    print("Step 3/4: Downloading unique scene images via HTTP Range...")
    ok_scenes = set()
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {
            ex.submit(download_one_image, h, cd_lookup[h], img_dir, args.proxy): h
            for h in chosen_scenes
        }
        done_cnt = 0
        for fut in as_completed(futs):
            h = futs[fut]
            if fut.result():
                ok_scenes.add(h)
            done_cnt += 1
            if done_cnt % 500 == 0 or done_cnt == len(chosen_scenes):
                print(f"  Image download progress: {done_cnt}/{len(chosen_scenes)} (ok={len(ok_scenes)})")

    print("Step 4/4: Extracting prompt + 5-parameter grasp annotations...")
    records_by_scene = defaultdict(list)
    total_records = 0
    with zipfile.ZipFile(pos_zip_path, "r") as zf_pos, zipfile.ZipFile(ins_zip_path, "r") as zf_ins:
        ins_names = {inf.filename for inf in zf_ins.infolist()}
        for h in chosen_scenes:
            if h not in ok_scenes:
                continue
            for stem in scene_to_stems[h]:
                ins_key = f"grasp_instructions/{stem}.pkl"
                pos_key = f"grasp_label_positive/{stem}.pt"
                if ins_key not in ins_names:
                    continue
                prompt = pickle.loads(zf_ins.read(ins_key))
                if not isinstance(prompt, str) or len(prompt.strip()) < 3:
                    continue
                t = torch.load(io.BytesIO(zf_pos.read(pos_key)), map_location="cpu", weights_only=False)
                if not isinstance(t, torch.Tensor) or t.ndim != 2 or t.shape[0] == 0 or t.shape[1] < 6:
                    continue

                # Keep top-15 positive grasps sorted by score (col 0)
                grasps = []
                for row in t[:15].tolist():
                    score, cx, cy, w, h_box, deg = row[:6]
                    if w <= 2.0 or h_box <= 2.0:
                        continue
                    # Normalize angle from [0, 180) deg to [-pi/2, pi/2) rad
                    deg_mod = deg % 180.0
                    if deg_mod >= 90.0:
                        deg_mod -= 180.0
                    theta_rad = math.radians(deg_mod)
                    grasps.append([round(cx, 2), round(cy, 2), round(w, 2), round(h_box, 2), round(theta_rad, 5)])

                if not grasps:
                    continue

                records_by_scene[h].append(
                    {
                        "id": stem,
                        "scene": h,
                        "image": f"images/{h}.jpg",
                        "prompt": prompt.strip(),
                        "grasps": grasps,
                    }
                )
                total_records += 1
            if total_records >= args.max_samples:
                break

    valid_scenes = list(records_by_scene.keys())
    random.shuffle(valid_scenes)
    n_sc = len(valid_scenes)
    n_train = int(n_sc * 0.8)
    n_val = int(n_sc * 0.1)

    splits = {
        "train": valid_scenes[:n_train],
        "val": valid_scenes[n_train : n_train + n_val],
        "test": valid_scenes[n_train + n_val :],
    }

    stats = {}
    for sp_name, sc_list in splits.items():
        sp_recs = []
        for h in sc_list:
            sp_recs.extend(records_by_scene[h])
        out_json = os.path.join(args.out_dir, f"{sp_name}_manifest.json")
        with open(out_json, "w", encoding="utf-8") as f:
            json.dump(sp_recs, f)
        stats[sp_name] = {"scenes": len(sc_list), "samples": len(sp_recs)}
        print(f"  Saved {sp_name}: {len(sc_list)} scenes, {len(sp_recs)} prompt-grasp pairs -> {out_json}")

    with open(os.path.join(args.out_dir, "subset_stats.json"), "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)
    print("ALL DONE! Subset ready in", round(time.time() - t0, 1), "s")


if __name__ == "__main__":
    main()
