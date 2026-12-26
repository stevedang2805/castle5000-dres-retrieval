import json, re, sys, time, torch
sys.path.insert(0, ".")
from PIL import Image
from transformers import AutoProcessor, Florence2ForConditionalGeneration
from build_tiles import tile_boxes
sys.stdout.reconfigure(encoding="utf-8")
torch.set_num_threads(16)
MID = "florence-community/Florence-2-base"
proc = AutoProcessor.from_pretrained(MID); model = Florence2ForConditionalGeneration.from_pretrained(MID, dtype=torch.float32).eval()
D = r"E:/HK5/IR/doan/data/"
# (câu, ảnh, đáp án?, từ khoá cần thấy)
CASES = [("KIS16", "Batch2/20_848", True, r"pineapple|fruit"), ("KIS16", "Batch1/15_1495", False, r"pineapple|fruit"),
         ("KIS15", "Batch1/15_1819", True, r"teapot|kettle|tea"), ("KIS15", "Batch1/15_1600", False, r"teapot|kettle|tea"),
         ("KIS05", "Batch1/15_2164", True, r"teapot|kettle|tea"), ("KIS05", "Batch1/15_2173", False, r"teapot|kettle|tea"),
         ("KIS13", "Batch3/13_2686", True, r"cheese|toaster|tray|platter"), ("KIS13", "Batch3/13_1732", False, r"cheese|toaster|tray|platter"),
         ("KIS03", "Batch1/09_638", True, r"cutting board|chopping board|frying pan|pan"), ("KIS03", "Batch1/09_2306", False, r"cutting board|chopping board|frying pan|pan")]
import glob, os
def find(rel):
    st = rel.split("/")[1]
    return glob.glob(D + f"*/{st}.jpg")[0]
task = "<DETAILED_CAPTION>"; res = {}
for q, rel, ans, kw in CASES:
    p = find(rel); img = Image.open(p).convert("RGB"); t = time.time(); caps = []
    for b in tile_boxes(*img.size):
        crop = img.crop(b)
        inp = proc(text=task, images=crop, return_tensors="pt")
        with torch.no_grad():
            ids = model.generate(**inp, max_new_tokens=64, num_beams=3, do_sample=False)
        caps.append(proc.post_process_generation(proc.batch_decode(ids, skip_special_tokens=False)[0], task=task, image_size=crop.size)[task])
    hits = [i for i, c in enumerate(caps) if re.search(kw, c, re.I)]
    res[rel] = caps
    print(f"\n{q} {'ĐÁP ÁN' if ans else 'ảnh sai'} {os.path.basename(p)} ({time.time()-t:.0f}s) — ô khớp từ khoá /{kw}/: {hits}")
    for i in hits[:3]:
        print(f"   ô{i}: {caps[i][:220]}")
json.dump(res, open(sys.argv[1], "w", encoding="utf-8"), ensure_ascii=False, indent=1)
