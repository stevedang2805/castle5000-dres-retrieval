"""Chạy phần 8B trên máy GPU của thành viên (Colab hoặc Kaggle, T4 trở lên), khi hạn mức GPU của 1 tài khoản không đủ.

Giải nén mã nguồn trên máy GPU rồi gọi main(). Không cần tài khoản DRES,
không nộp gì: chỉ tải ảnh của nhóm, chạy model và trả về 1 file zip. Gom kết quả bằng bench/gop_8b.py.

  phần 1  Qwen3-VL-Reranker-8B chấm 120 câu: đề thi + bộ chỉnh
  phần 2  Qwen3-VL-Reranker-8B chấm 135 câu bộ dev
  phần 3  Qwen3-VL-Embedding-8B mã hoá 2.952 ảnh còn lại (phần 4-9 của chỉ mục) + vector câu
Bị ngắt giữa chừng: chạy lại ô với cùng phần là làm tiếp, miễn là đã cho lưu vào Drive (hoặc máy ảo chưa bị thu hồi).
Máy có 2 GPU (Kaggle "T4 x2"): phần 1+2 chạy trên GPU 0, phần 3 chạy trên GPU 1 cùng lúc. Một phần lỗi thì phần kia vẫn chạy tới hết.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

GOI = Path(__file__).resolve().parents[1]  # nơi giải nén gói: bench/, src/, du_lieu/
DL = GOI / "du_lieu"
TAM = Path("/tmp/castle8b")  # ảnh + chỉ mục tạm, không nằm trong kết quả
KAGGLE = Path("/kaggle/working").exists()
RERANK, EMBED = "Qwen/Qwen3-VL-Reranker-8B", "Qwen/Qwen3-VL-Embedding-8B"
# đúng các bản đã chạy được trên T4 ngày 29-30/12/2026
PIP = ["sentence-transformers==6.3.0", "transformers==5.27.1", "accelerate==1.16.0", "bitsandbytes==0.51.0", "qwen-vl-utils==0.0.14"]
NHIEU = re.compile(r"it/s|s/it|B/s|\d%\||warn|HF_TOKEN|^\s*$|Loading|Fetching|Downloading|max_new_tokens", re.I)


if hasattr(time, "tzset"):  # giờ in ra là giờ Việt Nam; máy ảo Colab / Kaggle (Linux) chạy giờ UTC
    os.environ["TZ"] = "Asia/Ho_Chi_Minh"
    time.tzset()
DANG_CHAY: set = set()  # các tiến trình con đang chạy, để nút dừng ô dừng được cả hai
HAN: float | None = None  # quá giờ này thì tự dừng các bước đang chạy rồi đóng gói phần đã làm (main đặt)
NHIP = 15  # giây giữa hai lần kiểm tra tiến trình con


class Dung(Exception):
    """Lỗi đã biết cách xử lý: in lời nhắn, không in traceback."""


def noi(*a):
    print(f"[{time.strftime('%H:%M:%S')}]", *a, flush=True)


def gpu() -> list[str]:
    """Tên + VRAM của từng GPU, vd ['Tesla T4, 15360 MiB', 'Tesla T4, 15360 MiB']."""
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"], capture_output=True, text=True)
        return [x.strip() for x in r.stdout.splitlines() if x.strip()] if r.returncode == 0 else []
    except FileNotFoundError:
        return []


def ban(goi: str) -> str:
    """Phiên bản thư viện đang có (đọc thông tin cài đặt, không import)."""
    from importlib import metadata

    try:
        return metadata.version(goi)
    except metadata.PackageNotFoundError:
        return "chưa có"


def ram_gb(goc: Path = Path("/")) -> float:
    """RAM được phép dùng (máy ảo có thể bị giới hạn thấp hơn RAM của máy chủ). Không đọc được -> 0, tức là chạy lần lượt cho chắc."""
    try:
        co = int(re.search(r"MemTotal:\s+(\d+)", (goc / "proc/meminfo").read_text()).group(1)) * 1024
        f = goc / "sys/fs/cgroup/memory.max"
        tran = f.read_text().strip() if f.exists() else "max"
        return min(co, int(tran) if tran.isdigit() else co) / 2 ** 30
    except (OSError, AttributeError, ValueError):
        return 0.0


def noi_luu(drive: bool) -> tuple[Path, bool]:
    """(thư mục kết quả, có lưu bền không). Từ chối quyền Drive thì vẫn chạy, chỉ là máy bị thu hồi giữa chừng sẽ mất phần chưa tải về."""
    if KAGGLE:
        return Path("/kaggle/working/castle5000_8b"), True
    if drive:
        try:
            from google.colab import drive as gd

            noi("Xin quyền Drive để lưu kết quả: bấm 'Connect to Google Drive' trong hộp hiện ra.")
            gd.mount("/content/drive")
            return Path("/content/drive/MyDrive/castle5000_8b"), True
        except Exception as e:  # noqa: BLE001
            noi(f"Không dùng được Drive ({type(e).__name__}) -> vẫn chạy, kết quả lưu trên máy ảo và tự tải về khi xong.")
    return Path("/content/castle5000_8b"), False


# ---------------------------------------------------------------- chuẩn bị
def tai_zip(ten: str, fid: str, size: int) -> Path:
    """Tải 1 file zip ảnh trong thư mục Drive của nhóm (đang mở cho ai có link). Đứt mạng thì tải tiếp từ chỗ dở."""
    import requests

    p = TAM / ten
    url = f"https://drive.usercontent.google.com/download?id={fid}&export=download&confirm=t"
    loi = ""
    for lan in range(6):
        co = p.stat().st_size if p.exists() else 0
        if co == size:
            return p
        if co > size:
            p.unlink()
            co = 0
        try:
            with requests.get(url, stream=True, timeout=60, headers={"Range": f"bytes={co}-"} if co else {}) as r:
                r.raise_for_status()
                if "text/html" in r.headers.get("content-type", ""):
                    raise OSError("Drive trả về trang web thay vì file (quá nhiều lượt tải trong ngày?)")
                with open(p, "ab" if r.status_code == 206 else "wb") as f:
                    for b in r.iter_content(1 << 20):
                        f.write(b)
        except Exception as e:  # noqa: BLE001
            loi = f"{type(e).__name__}: {e}"
            time.sleep(3 * (lan + 1))
    for d in (Path("/content/drive/MyDrive/dres"), *Path("/content/drive/.shortcut-targets-by-id").glob("*/dres")):
        if (d / ten).exists():  # đường dự phòng: thư mục dres đã có sẵn trong Drive của người chạy
            shutil.copy(d / ten, p)
            return p
    raise Dung(f"Không tải được {ten}: {loi}\nThử bấm ▶ lại sau vài phút; vẫn lỗi thì chụp màn hình gửi lại."
               + (" Kaggle: xem Internet đã bật (On) trong Settings chưa." if KAGGLE else ""))


def lay_anh() -> Path:
    """Tải + giải nén ảnh vào TAM/data, kiểm đủ theo meta.csv."""
    data = TAM / "data"
    data.mkdir(parents=True, exist_ok=True)

    def mot(m):
        xong = TAM / f"_{m['ten']}.ok"
        if xong.exists():
            return
        z = tai_zip(m["ten"], m["id"], m["size"])
        with zipfile.ZipFile(z) as f:
            f.extractall(data)
        z.unlink()
        xong.touch()

    with ThreadPoolExecutor(3) as ex:
        list(ex.map(mot, json.loads((DL / "nguon_anh.json").read_text(encoding="utf-8"))))
    rel = [x.split(",")[0] for x in (DL / "meta.csv").read_text(encoding="utf-8").splitlines()[1:]]
    thieu = [r for r in rel if not (data / r).exists()]
    if thieu:
        raise Dung(f"Thiếu {len(thieu)}/{len(rel)} ảnh (vd {thieu[0]}). Bấm ▶ lại; vẫn thiếu thì chụp màn hình gửi lại.")
    noi(f"Ảnh: đủ {len(rel)}")
    return data


def cai():
    """Cài thư viện 1 lần cho mỗi máy ảo. Chỉ các tiến trình con dùng, nên không cần khởi động lại notebook."""
    if (TAM / "_pip.ok").exists():
        return
    r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", *PIP], capture_output=True, text=True)
    if r.returncode:
        raise Dung("Cài thư viện lỗi" + (" (Kaggle: bật Internet trong Settings)" if KAGGLE else "") + ":\n" + r.stderr[-1500:])
    (TAM / "_pip.ok").touch()
    noi("Thư viện: xong")


# ---------------------------------------------------------------- chạy
def kho_hf() -> Path:
    """Nơi Hugging Face để model đã tải."""
    e = os.environ
    return Path(e.get("HF_HUB_CACHE") or Path(e.get("HF_HOME") or Path.home() / ".cache/huggingface") / "hub")


def _da_tai() -> float:
    n = 0
    for p in kho_hf().glob("models--Qwen--*/blobs/*"):
        try:
            n += p.stat().st_size
        except OSError:
            pass
    return n / 1e9


def chay(ten: str, lenh: list, out: Path, card: int = 0) -> tuple[int, str]:
    """Chạy 1 lệnh trong tiến trình riêng, chỉ thấy GPU số `card`: log đủ ghi ra file, chỉ in dòng đáng xem. Trả về (mã thoát, đuôi log)."""
    env = {**os.environ, "PYTHONUTF8": "1", "PYTHONUNBUFFERED": "1", "TOKENIZERS_PARALLELISM": "false", "CUDA_VISIBLE_DEVICES": str(card)}
    duoi, luc_in, het, qua_gio = [], [time.time()], threading.Event(), threading.Event()

    def nhip():
        while not het.wait(NHIP):
            if HAN and time.time() > HAN:
                qua_gio.set()
                p.kill()
                return
            if time.time() - luc_in[0] > 60:
                noi(f"… {ten}: vẫn đang chạy. Lần đầu phải tải model ~17 GB (khoảng 5 phút), đã tải {_da_tai():.1f} GB")
                luc_in[0] = time.time()

    try:
        with open(TAM / f"log_{ten}.txt", "a", encoding="utf-8") as log:
            p = subprocess.Popen([str(x) for x in lenh], cwd=GOI, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                 text=True, encoding="utf-8", errors="replace", bufsize=1)
            DANG_CHAY.add(p)
            threading.Thread(target=nhip, daemon=True).start()
            try:
                for d in p.stdout:
                    log.write(d)
                    if d.strip() and not NHIEU.search(d):
                        duoi = (duoi + [d.rstrip()])[-60:]
                        if d.startswith(("[", "#")):
                            print(d.rstrip(), flush=True)
                            luc_in[0] = time.time()
                rc = p.wait()
            except BaseException:  # bấm nút dừng ô: dừng luôn tiến trình con
                p.kill()
                raise
            finally:
                DANG_CHAY.discard(p)
    finally:
        het.set()
    shutil.copy(TAM / f"log_{ten}.txt", out / f"log_{ten}.txt")
    if qua_gio.is_set():
        raise Dung(f"Bước {ten} bị dừng vì đã tới giờ tự dừng. Phần đã làm vẫn nằm trong file kết quả.")
    return rc, "\n".join(duoi)


def _kiem(ten: str, rc: int, duoi: str):
    if rc:
        ly_do = " (máy ảo hết RAM)" if rc in (-9, 137) else ""
        raise Dung(f"Bước {ten} dừng với mã {rc}{ly_do}. Các dòng cuối:\n" + "\n".join(duoi.split("\n")[-15:]))


def rerank(bo: str, out: Path, show: bool, card: int = 0):
    d = out / "rerank8b"
    d.mkdir(parents=True, exist_ok=True)
    shutil.copy(DL / "rerank_candidates.json", d)
    lenh = [sys.executable, "bench/rerank_qwen3vl.py", "score", "--dir", d, "--data-root", TAM / "data", "--model", RERANK,
            "--quant", "4bit", "--dtype", "float16", "--k", 20, "--max-side", 896, "--split", bo, "--order", "test,tune,dev",
            "--check", DL / "rerank_scores_2b_vi.json"]
    for batch in (8, 4, 2, 1):
        rc, duoi = chay("rerank8b", lenh + ["--batch", batch] + (["--show"] if show else []), out, card)
        if rc == 0 or "out of memory" not in duoi.lower():
            break
        noi(f"Thiếu bộ nhớ GPU với {batch} ảnh/lượt -> giảm một nửa, chạy tiếp")
    _kiem("reranker 8B", rc, duoi)


def nhung(out: Path, card: int = 0):
    ix, d = TAM / "index", out / "qwen3vl8b"
    (ix / "emb").mkdir(parents=True, exist_ok=True)
    d.mkdir(parents=True, exist_ok=True)
    shutil.copy(DL / "meta.csv", ix)
    if not os.path.lexists(ix / "emb/qwen3vl8b"):
        os.symlink(d, ix / "emb/qwen3vl8b")
    (TAM / "chay.yaml").write_text(json.dumps({"data_root": str(TAM / "data"), "index_dir": str(ix)}), encoding="utf-8")
    repo = TAM / "Qwen3-VL-Embedding"
    if not repo.exists():
        subprocess.run(["git", "clone", "-q", "--depth", "1", "https://github.com/QwenLM/Qwen3-VL-Embedding", str(repo)], check=True)
    rc, duoi = chay("qwen8b", [sys.executable, "bench/qwen_embed.py", "--config", TAM / "chay.yaml", "--repo", repo, "--model", EMBED,
                               "--quant", "4bit", "--dtype", "fp16", "--key", "qwen3vl8b", "--parts", "4-9", "--ref", DL / "mau_8b.npy",
                               "--texts", DL / "cau.json", "--text-out", out / "cau_8b.npz"], out, card)
    _kiem("Qwen 8B", rc, duoi)


def dong_goi(out: Path, phan: str) -> Path | None:
    """Gom mọi kết quả đang có thành 1 file zip nhỏ (vector câu đổi sang float16, bỏ bản câu lệnh phụ)."""
    import numpy as np

    z = (out.parent if KAGGLE else out) / f"ket_qua_8b_phan{phan.replace('+', '')}.zip"  # Kaggle: để ngoài cùng cho dễ thấy trong Output
    files = [*(out / "rerank8b").glob("rerank_scores_*.json"), *(out / "qwen3vl8b").glob("part_*.npy"), *out.glob("log_*.txt")]
    if not any(p.suffix in (".json", ".npy") for p in files):
        return None
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as f:
        for p in files:
            f.write(p, p.name)
        if (out / "cau_8b.npz").exists():
            a = np.load(out / "cau_8b.npz")
            np.savez_compressed(TAM / "cau_8b_f16.npz", **{"qwen3vl8b__texts": a["qwen3vl8b__texts"],
                                                          "qwen3vl8b__vecs": a["qwen3vl8b__vecs"].astype(np.float16)})
            f.write(TAM / "cau_8b_f16.npz", "cau_8b_f16.npz")
    return z


def gon(loi: str) -> str:
    """Rút gọn 1 lời báo lỗi dài cho phần tổng kết (chi tiết đã in ở trên): dòng đầu + 2 dòng cuối."""
    d = [x.strip() for x in loi.splitlines() if x.strip()]
    return "\n     ".join(d if len(d) <= 4 else [d[0], "…", *d[-2:]])


def lam(viec: list, song_song: bool) -> list[str]:
    """Chạy các việc (tên, hàm nhận số GPU), song song hoặc lần lượt. Việc này lỗi thì việc kia vẫn chạy; trả về các lời báo lỗi."""
    def mot(k: int) -> str:
        ten, ham = viec[k]
        try:
            noi(f"{ten}: bắt đầu" + (f" trên GPU {k}" if song_song else ""))
            ham(k if song_song else 0)
            noi(f"{ten}: xong")
            return ""
        except Dung as e:
            loi = str(e)
        except Exception as e:  # noqa: BLE001
            import traceback

            loi = f"{ten}: {type(e).__name__}: {e}\n" + traceback.format_exc()[-1200:]
        noi("❌", loi)
        return loi

    if not song_song:
        return [x for x in (mot(k) for k in range(len(viec))) if x]
    with ThreadPoolExecutor(len(viec)) as ex:
        f = [ex.submit(mot, k) for k in range(len(viec))]
        try:
            return [x for x in (y.result() for y in f) if x]
        except KeyboardInterrupt:  # nút dừng chỉ tới luồng chính: tự dừng các tiến trình con để các luồng kia thoát
            for p in list(DANG_CHAY):
                p.kill()
            raise


def main(phan: str = "1+2", luu_vao_drive: bool = True, gio_toi_da: float | None = 4.0 if KAGGLE else None):
    """phan: '1', '2', '3' hoặc ghép bằng dấu +. gio_toi_da: tự dừng sau từng ấy giờ, để lỡ treo thì không ngốn hết giờ GPU trong tuần."""
    global HAN
    phan = re.match(r"[123+]+", phan.strip()).group().strip("+")
    t0, loi = time.time(), None
    HAN = t0 + 3600 * gio_toi_da if gio_toi_da else None
    g = gpu()
    if not g or "P100" in g[0]:  # PyTorch bản mới không còn hỗ trợ P100
        noi("❌ Máy này chưa có GPU nên chưa chạy gì." if not g else "❌ GPU P100 không chạy được PyTorch bản mới nên chưa chạy gì.")
        print("   Kaggle: Settings → Accelerator → GPU T4 x2, và Internet → On, rồi chạy lại." if KAGGLE else
              "   Vào menu Runtime (Thời gian chạy) → Change runtime type → T4 GPU → Save, rồi bấm ▶ lại.\n"
              "   Nếu Colab báo 'Cannot connect to GPU backend' thì tài khoản này cũng hết lượt: đợi vài tiếng hoặc nhờ tài khoản khác.")
        return
    ram = ram_gb()
    noi(f"Phần {phan} | {len(g)} GPU: {g[0]} | RAM {ram:.0f} GB | ổ đĩa trống {shutil.disk_usage('/').free / 1e9:.0f} GB | "
        f"Python {sys.version.split()[0]}, torch {ban('torch')}")
    out, ben = noi_luu(luu_vao_drive)
    out.mkdir(parents=True, exist_ok=True)
    TAM.mkdir(parents=True, exist_ok=True)
    try:
        noi("Tải ảnh (1,3 GB) và cài thư viện, khoảng 2-3 phút…")
        with ThreadPoolExecutor(2) as ex:
            for f in (ex.submit(cai), ex.submit(lay_anh)):
                f.result()
        bo = ",".join(b for p, b in (("1", "test,tune"), ("2", "dev")) if p in phan)
        viec = [(f"Reranker 8B (bộ {bo})", lambda c: rerank(bo, out, not ben, c))] if bo else []
        song_song = bool(bo) and "3" in phan and len(g) > 1 and ram >= 24  # mỗi bản 8B cần tới ~9,5 GB RAM lúc nạp

        def qwen(card: int):
            if not song_song and shutil.disk_usage("/").free < 25e9:  # nhường chỗ cho model thứ hai (chỉ xoá bản tải trên máy ảo này)
                shutil.rmtree(kho_hf() / ("models--" + RERANK.replace("/", "--")), ignore_errors=True)
            nhung(out, card)

        if "3" in phan:
            viec.append(("Qwen 8B (2.952 ảnh còn lại)", qwen))
        loi = "\n   ".join(gon(x) for x in lam(viec, song_song)) or None
    except Dung as e:
        loi = str(e)
    except KeyboardInterrupt:
        loi = "Bạn đã bấm dừng."
    except Exception as e:  # noqa: BLE001
        import traceback

        loi = f"{type(e).__name__}: {e}\n" + traceback.format_exc()[-1200:]
    z = dong_goi(out, phan)
    print("=" * 70)
    if loi:
        noi("❌ Chưa xong:", loi)
        print("→ Chụp màn hình phần này gửi lại." + (" Bấm ▶ lại sẽ làm tiếp từ chỗ dở." if ben and not KAGGLE else ""))
    else:
        noi(f"✅ XONG phần {phan} ({(time.time() - t0) / 60:.0f} phút).")
    if z:
        print(f"→ Gửi lại file này: {z.name} ({z.stat().st_size / 1e6:.1f} MB)" + (" — chứa phần đã làm được" if loi else ""))
        print("   " + ("Nằm trong Output của notebook này." if KAGGLE else "Trình duyệt sẽ tự tải về." + (" Không thấy thì mở Google Drive của bạn, thư mục castle5000_8b." if ben else "")))
        if not KAGGLE:
            try:
                from google.colab import files

                files.download(str(z))
            except Exception as e:  # noqa: BLE001
                print(f"   (không tự tải được: {type(e).__name__}; lấy tay ở {z})")
