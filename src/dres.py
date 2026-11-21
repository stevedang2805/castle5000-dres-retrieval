"""Client cho DRES API v2 (https://github.com/dres-dev/DRES) + định dạng câu trả lời."""
from __future__ import annotations

import requests


class DRESError(RuntimeError):
    pass


class DRESClient:
    def __init__(self, base_url: str, session_id: str = "", username: str = "", password: str = "",
                 verify_ssl: bool = True, timeout: float = 10.0):
        self.base = base_url.rstrip("/")
        self.session_id = (session_id or "").strip()
        self.username, self.password = username, password
        self.verify, self.timeout = verify_ssl, timeout
        self.http = requests.Session()

    # -------------------------------------------------------------- low level
    def _req(self, method, path, params=None, json=None, _retry=True):
        params = dict(params or {})
        if self.session_id:
            params["session"] = self.session_id
        r = self.http.request(method, self.base + path, params=params, json=json,
                              timeout=self.timeout, verify=self.verify)
        try:
            body = r.json()
        except ValueError:
            body = {"description": r.text}
        # session hết hạn (server khởi động lại / đăng xuất) -> tự đăng nhập lại 1 lần nếu có mật khẩu
        if (r.status_code == 401 and _retry and path != "/api/v2/login"
                and self.username and self.password):
            self.session_id = ""
            self.login()
            return self._req(method, path, params={k: v for k, v in params.items() if k != "session"},
                             json=json, _retry=False)
        return r.status_code, body

    def ensure_session(self):
        if not self.session_id:
            if not (self.username and self.password):
                raise DRESError("Thiếu session_id hoặc username/password trong config.yaml")
            self.login()
        return self.session_id

    def login(self) -> str:
        code, body = self._req("POST", "/api/v2/login",
                               json={"username": self.username, "password": self.password})
        if code == 401:
            raise DRESError("Đăng nhập thất bại (401): sai username hoặc mật khẩu")
        if code != 200 or not body.get("sessionId"):
            raise DRESError(f"Đăng nhập thất bại ({code}): {body}")
        self.session_id = body["sessionId"]
        return self.session_id

    # ----------------------------------------------------------------- client
    def user(self):
        self.ensure_session()
        return self._req("GET", "/api/v2/user")

    def evaluations(self) -> list[dict]:
        self.ensure_session()
        code, body = self._req("GET", "/api/v2/client/evaluation/list")
        if code != 200:
            raise DRESError(f"Không lấy được danh sách evaluation ({code}): {body}")
        return body

    def current_task(self, evaluation_id: str) -> dict | None:
        self.ensure_session()
        code, body = self._req("GET", f"/api/v2/client/evaluation/currentTask/{evaluation_id}")
        return body if code == 200 else None

    def state(self, evaluation_id: str) -> dict | None:
        self.ensure_session()
        code, body = self._req("GET", f"/api/v2/evaluation/{evaluation_id}/state")
        return body if code == 200 else None

    def task_text(self, evaluation_id: str) -> tuple[str, dict | None, str]:
        """Câu hỏi (text) của task ĐANG CHẠY -> (text, task_info, lý do nếu không lấy được).

        Lưu ý về DRES: gọi API hint sẽ đăng ký client này như một "viewer" của task; task sau chỉ
        bắt đầu khi mọi viewer đã báo READY. Vì vậy:
          - chỉ lấy khi task đang RUNNING (không bao giờ chạm vào giai đoạn chuẩn bị task),
          - luôn gửi READY ngay sau đó (giống hệt trang Viewer chính thức) để không làm kẹt server.
        """
        task = self.current_task(evaluation_id)
        st = self.state(evaluation_id) or {}
        tpl = st.get("taskTemplateId")
        if st.get("taskStatus") != "RUNNING" or not tpl:
            return "", task, f"task chưa chạy (trạng thái: {st.get('taskStatus', '?')})"
        try:
            code, body = self._req("GET", f"/api/v2/evaluation/{evaluation_id}/template/task/{tpl}/hint")
        finally:
            for _ in range(3):  # báo READY để không giữ chân server
                try:
                    if self._req("GET", f"/api/v2/evaluation/{evaluation_id}/{tpl}/ready")[0] == 200:
                        break
                except Exception:
                    pass
        if code != 200:
            return "", task, f"hint HTTP {code}: {body.get('description', '')}"
        elapsed = st.get("timeElapsed")
        shown = []
        for el in body.get("sequence", []):
            if el.get("contentType") != "TEXT" or not el.get("content"):
                continue
            if elapsed is not None and (el.get("offset") or 0) > elapsed:
                continue  # gợi ý chưa tới lúc hiện trên Viewer -> không lấy trước
            shown.append(el["content"].strip())
        # gợi ý sau thường lặp lại + mở rộng gợi ý trước -> bỏ phần bị chứa trong phần khác
        uniq = [t for t in shown if not any(t in u and t != u for u in shown)]
        uniq = list(dict.fromkeys(uniq))
        return "\n".join(uniq), task, ("" if uniq else "task không có câu hỏi dạng chữ")

    def server_time(self):
        return self._req("GET", "/api/v2/status/time")

    def submit(self, evaluation_id: str, answers: list[dict], task_name: str | None = None):
        """Trả về (ok, status_code, body). body thường có 'submission' = CORRECT/WRONG/INDETERMINATE."""
        self.ensure_session()
        aset = {"answers": answers}
        if task_name:
            aset["taskName"] = task_name
        code, body = self._req("POST", f"/api/v2/submit/{evaluation_id}", json={"answerSets": [aset]})
        return code in (200, 202), code, body


class Formatter:
    """Biến 1 frame (video, frame, stem, ...) thành câu trả lời DRES theo config.submission."""

    def __init__(self, sub_cfg: dict):
        self.mode = sub_cfg.get("kis_mode", "image")
        self.item_tpl = sub_cfg.get("media_item", "{stem}")
        self.collection = sub_cfg.get("collection") or None
        self.fps = float(sub_cfg.get("fps", 1.0))
        self.offset = int(sub_cfg.get("time_offset_ms", 0))
        self.qa_tpl = sub_cfg.get("qa_text", "{answer}")

    def ms(self, row: dict) -> int:
        return int(round(int(row["frame"]) / self.fps * 1000)) + self.offset

    def fields(self, row: dict) -> dict:
        return {"video": str(row["video"]), "frame": int(row["frame"]), "stem": str(row["stem"]),
                "batch": str(row.get("batch", "")), "ms": self.ms(row)}

    def kis_answer(self, row: dict) -> dict:
        f = self.fields(row)
        ans = {"mediaItemName": self.item_tpl.format(**f)}
        if self.collection:
            ans["mediaItemCollectionName"] = self.collection
        if self.mode == "video":
            ans["start"] = ans["end"] = f["ms"]
        return ans

    def qa_answer(self, answer: str, row: dict | None) -> dict:
        f = self.fields(row) if row else {"video": "", "frame": 0, "stem": "", "batch": "", "ms": 0}
        return {"text": self.qa_tpl.format(answer=answer.strip(), **f)}
