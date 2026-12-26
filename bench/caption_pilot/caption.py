import json, sys, time, torch
from PIL import Image
from transformers import AutoProcessor, Florence2ForConditionalGeneration
sys.stdout.reconfigure(encoding="utf-8")
MID = sys.argv[3] if len(sys.argv) > 3 else "florence-community/Florence-2-base"
torch.set_num_threads(16)
t0 = time.time()
proc = AutoProcessor.from_pretrained(MID)
model = Florence2ForConditionalGeneration.from_pretrained(MID, dtype=torch.float32).eval()
print(f"[load] {MID} {time.time() - t0:.1f}s", flush=True)
pick = json.load(open(sys.argv[1], encoding="utf-8"))
keep = {"KIS01_h6", "KIS03_h6", "KIS04_h6", "KIS05_h6", "KIS08_h6", "KIS12_h6", "KIS13_h6", "KIS15_h6", "KIS06_h6", "KIS16_h6"}
limit = int(sys.argv[4]) if len(sys.argv) > 4 else 10 ** 9
paths = {}
for q in pick:
    if q["id"] in keep:
        paths.update(q["paths"])
out, n = {}, 0
for st, p in paths.items():
    if n >= limit:
        break
    img = Image.open(p.replace("castle5000-dres-retrieval\data", "data")).convert("RGB")
    task = "<MORE_DETAILED_CAPTION>"
    t = time.time()
    inp = proc(text=task, images=img, return_tensors="pt")
    with torch.no_grad():
        ids = model.generate(**inp, max_new_tokens=96, num_beams=3, do_sample=False)
    txt = proc.batch_decode(ids, skip_special_tokens=False)[0]
    cap = proc.post_process_generation(txt, task=task, image_size=img.size)[task]
    out[st] = cap
    n += 1
    print(f"{st} ({time.time() - t:.1f}s): {cap}", flush=True)
json.dump(out, open(sys.argv[2], "w", encoding="utf-8"), ensure_ascii=False, indent=1)
