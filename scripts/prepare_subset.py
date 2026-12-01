"""
Build an expanded, scene-disjoint Grasp-Anything++ benchmark subset (v2):
  - Scales up to ~9,500 unique scenes and ~45,000 prompt-grasp-mask tuples
  - Extracts pixel-level binary part segmentation masks from part_mask.zip
  - Preserves per-grasp antipodal quality scores for confidence-ordered target rendering
  - Splits strictly by scene hash (80% train / 10% val / 10% test) with zero scene leakage
"""

import argparse
import io
import json
import math
import os
import pickle
import random
import shutil
import struct
import time
import zipfile
import zlib
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed

import cv2
import numpy as np
import requests
import torch

SIZE_AA = 34359738368
URL_AA = "https://huggingface.co/datasets/airvlab/Grasp-Anything/resolve/main/image_part_aa"
URL_AB = "https://huggingface.co/datasets/airvlab/Grasp-Anything/resolve/main/image_part_ab"


def parse_cd_first_k_scenes(cd_path: str, max_scenes: int = 20000):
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


def download_one_image(scene_hash: str, meta: tuple, img_dir: str, prev_img_dir: str, cdn_urls: dict, proxy_url: str) -> bool:
    out_path = os.path.join(img_dir, f"{scene_hash}.jpg")
    if os.path.exists(out_path) and os.path.getsize(out_path) > 500:
        return True
    if prev_img_dir:
        prev_p = os.path.join(prev_img_dir, f"{scene_hash}.jpg")
        if os.path.exists(prev_p) and os.path.getsize(prev_p) > 500:
            shutil.copy2(prev_p, out_path)
            return True

    method, csize, offset = meta
    url = cdn_urls["aa"] if offset < SIZE_AA else cdn_urls["ab"]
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
            time.sleep(0.5 * (attempt + 1))
    return False


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default="/home/ai007/lg_grasp_detection/data")
    parser.add_argument("--out_dir", type=str, default="/home/ai007/lg_grasp_detection/data/subset_v2")
    parser.add_argument("--prev_img_dir", type=str, default="/home/ai007/lg_grasp_detection/data/subset/images")
    parser.add_argument("--num_scenes", type=int, default=9500)
    parser.add_argument("--max_samples", type=int, default=45000)
    parser.add_argument("--proxy", type=str, default="http://127.0.0.1:7897")
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    img_dir = os.path.join(args.out_dir, "images")
    mask_dir = os.path.join(args.out_dir, "masks")
    os.makedirs(img_dir, exist_ok=True)
    os.makedirs(mask_dir, exist_ok=True)

    t0 = time.time()
    print("Step 1/4: Parsing candidate scenes from image_cd.bin...", flush=True)
    cd_lookup = parse_cd_first_k_scenes(os.path.join(args.data_dir, "image_cd.bin"), max_scenes=args.num_scenes * 2)
    print(f"  Parsed {len(cd_lookup)} candidate scenes in {time.time()-t0:.1f}s", flush=True)

    print("Step 2/4: Matching instructions, positive grasps, and part masks...", flush=True)
    pos_zip_path = os.path.join(args.data_dir, "grasp_label_positive.zip")
    ins_zip_path = os.path.join(args.data_dir, "grasp_instructions.zip")
    mask_zip_path = os.path.join(args.data_dir, "part_mask.zip")

    scene_to_stems = defaultdict(list)
    with zipfile.ZipFile(pos_zip_path, "r") as zf_pos:
        for info in zf_pos.infolist():
            fn = info.filename
            if not fn.endswith(".pt"):
                continue
            base = fn.rsplit("/", 1)[-1][:-3]
            scene_hash = base.split("_", 1)[0]
            if scene_hash in cd_lookup:
                scene_to_stems[scene_hash].append(base)

    multi_scenes = [h for h, stems in scene_to_stems.items() if len(stems) >= 2]
    single_scenes = [h for h, stems in scene_to_stems.items() if len(stems) == 1]
    random.shuffle(multi_scenes)
    random.shuffle(single_scenes)
    chosen_scenes = (multi_scenes + single_scenes)[: args.num_scenes]
    print(f"  Selected {len(chosen_scenes)} unique scenes ({len(multi_scenes)} multi-prompt available)", flush=True)

    print("Step 3/4: Resolving CDN & fetching unique scene images...", flush=True)
    proxies = {"http": args.proxy, "https": args.proxy} if args.proxy else None
    cdn_urls = {"aa": URL_AA, "ab": URL_AB}
    try:
        r_aa = requests.get(URL_AA, headers={"Range": "bytes=0-15"}, proxies=proxies, allow_redirects=True, timeout=20)
        cdn_urls["aa"] = r_aa.url
        r_ab = requests.get(URL_AB, headers={"Range": "bytes=0-15"}, proxies=proxies, allow_redirects=True, timeout=20)
        cdn_urls["ab"] = r_ab.url
    except Exception:
        pass

    ok_scenes = set()
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {
            ex.submit(download_one_image, h, cd_lookup[h], img_dir, args.prev_img_dir, cdn_urls, args.proxy): h
            for h in chosen_scenes
        }
        done_cnt = 0
        for fut in as_completed(futs):
            h = futs[fut]
            if fut.result():
                ok_scenes.add(h)
            done_cnt += 1
            if done_cnt % 1000 == 0 or done_cnt == len(chosen_scenes):
                print(f"  Image progress: {done_cnt}/{len(chosen_scenes)} (ok={len(ok_scenes)})", flush=True)

    print("Step 4/4: Extracting prompts, confidence-ranked grasps, and binary part masks...", flush=True)
    records_by_scene = defaultdict(list)
    total_records = 0
    with (
        zipfile.ZipFile(pos_zip_path, "r") as zf_pos,
        zipfile.ZipFile(ins_zip_path, "r") as zf_ins,
        zipfile.ZipFile(mask_zip_path, "r") as zf_mask,
    ):
        ins_names = {inf.filename for inf in zf_ins.infolist()}
        mask_names = {inf.filename for inf in zf_mask.infolist()}

        for h in chosen_scenes:
            if h not in ok_scenes:
                continue
            for stem in scene_to_stems[h]:
                ins_key = f"grasp_instructions/{stem}.pkl"
                pos_key = f"grasp_label_positive/{stem}.pt"
                mask_key = f"part_mask/{stem}.npy"
                if ins_key not in ins_names or mask_key not in mask_names:
                    continue

                prompt = pickle.loads(zf_ins.read(ins_key))
                if not isinstance(prompt, str) or len(prompt.strip()) < 3:
                    continue

                t = torch.load(io.BytesIO(zf_pos.read(pos_key)), map_location="cpu", weights_only=False)
                if not isinstance(t, torch.Tensor) or t.ndim != 2 or t.shape[0] == 0 or t.shape[1] < 6:
                    continue

                grasps = []
                for row in t[:15].tolist():
                    score, cx, cy, w, h_box, deg = row[:6]
                    if w <= 2.0 or h_box <= 2.0:
                        continue
                    deg_mod = deg % 180.0
                    if deg_mod >= 90.0:
                        deg_mod -= 180.0
                    theta_rad = math.radians(deg_mod)
                    grasps.append([
                        round(cx, 2), round(cy, 2), round(w, 2), round(h_box, 2),
                        round(theta_rad, 5), round(float(score), 4)
                    ])
                if not grasps:
                    continue

                mask_out_rel = f"masks/{stem}.png"
                mask_out_abs = os.path.join(args.out_dir, mask_out_rel)
                if not os.path.exists(mask_out_abs):
                    arr = np.load(io.BytesIO(zf_mask.read(mask_key)))
                    mask_u8 = ((arr > 0).astype(np.uint8)) * 255
                    cv2.imwrite(mask_out_abs, mask_u8)

                records_by_scene[h].append(
                    {
                        "id": stem,
                        "scene": h,
                        "image": f"images/{h}.jpg",
                        "mask": mask_out_rel,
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
        print(f"  Saved {sp_name}: {len(sc_list)} scenes, {len(sp_recs)} samples -> {out_json}", flush=True)

    with open(os.path.join(args.out_dir, "subset_stats.json"), "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)
    print("ALL DONE! Subset v2 ready in", round(time.time() - t0, 1), "s", flush=True)


if __name__ == "__main__":
    main()
