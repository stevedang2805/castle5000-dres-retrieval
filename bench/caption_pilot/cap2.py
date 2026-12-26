import json, sys, time, torch
from PIL import Image
from transformers import AutoProcessor, Florence2ForConditionalGeneration
sys.stdout.reconfigure(encoding="utf-8")
pick_p, out_p, MID, task, keep = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], set(sys.argv[5].split(","))
only_ans = len(sys.argv) > 6 and sys.argv[6] == "ans"
torch.set_num_threads(16)
proc = AutoProcessor.from_pretrained(MID); model = Florence2ForConditionalGeneration.from_pretrained(MID, dtype=torch.float32).eval()
paths = {}
for q in json.load(open(pick_p, encoding="utf-8")):
    if q["id"] in keep:
        for k, p in q["paths"].items():
            if not only_ans or k in q["answers"]:
                paths[k] = p.replace("castle5000-dres-retrieval\data", "data")
out = {}
for st, p in paths.items():
    img = Image.open(p).convert("RGB"); t = time.time()
    inp = proc(text=task, images=img, return_tensors="pt")
    with torch.no_grad():
        ids = model.generate(**inp, max_new_tokens=128, num_beams=3, do_sample=False)
    r = proc.post_process_generation(proc.batch_decode(ids, skip_special_tokens=False)[0], task=task, image_size=img.size)[task]
    out[st] = r if isinstance(r, str) else sorted(set(r.get("labels", [])))
    print(f"{st} ({time.time() - t:.1f}s): {out[st] if isinstance(out[st], str) else out[st]}"[:420], flush=True)
json.dump(out, open(out_p, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
