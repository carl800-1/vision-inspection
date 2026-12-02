# -*- coding: utf-8 -*-
"""照片队列：把「相机采集」与「判定」用文件夹解耦。

设计要点（v1.1.0）：
  1. 生产端先占号后落图：next_seq() 先把 .next_seq 原子 +1，再写 .part，
     最后 os.replace 成正式 .jpg。宁可跳号，不可重号。
  2. 消费端只认 inbox/*.jpg，.part 一律忽略；按文件名前 7 位 seq 的 int 升序。
  3. 两个游标文件分开写：生产端 .next_seq，消费端 .consumed.json，互不竞争。
  4. 启动对账 last_seq = max(.consumed, done/最大seq, reject/最大seq)，
     覆盖「移了文件但游标未写」的崩溃窗口。
  5. judgments.jsonl 按 seq 去重，重复判定不产生第二行。

本模块不依赖 PySide6 / 相机，可离线单测。
"""
from __future__ import annotations

import json
import os
import re
import secrets
import time
from datetime import datetime
from typing import Dict, List, Optional, Tuple

try:
    from .imageio import imread_unicode, imwrite_unicode
except ImportError:  # 直接脚本运行时
    from imageio import imread_unicode, imwrite_unicode  # type: ignore

SEQ_RE = re.compile(r"^(\d{7})_")
STALE_PART_SEC = 300.0     # 超过 5 分钟的 .part 视为残留，启动清理


class PhotoQueue:
    """pic/ 目录下的照片队列。root 通常是 程序目录/pic。"""

    def __init__(self, root: str, max_retries: int = 3, stale_sec: float = STALE_PART_SEC):
        self.root = os.path.abspath(root)
        self.inbox = os.path.join(self.root, "inbox")
        self.done = os.path.join(self.root, "done")
        self.reject = os.path.join(self.root, "reject")
        self.overlay = os.path.join(self.root, "overlay")
        self.seq_file = os.path.join(self.root, ".next_seq")
        self.consumed_file = os.path.join(self.root, ".consumed.json")
        self.log_file = os.path.join(self.root, "judgments.jsonl")
        self.max_retries = max(1, int(max_retries))
        self.stale_sec = float(stale_sec)
        self._known_seqs: set = set()
        self._last_seq = 0
        self._ensure_dirs()
        self.reconcile()

    # ------------------------------------------------------------ 目录与基础
    def _ensure_dirs(self) -> None:
        for d in (self.root, self.inbox, self.done, self.reject, self.overlay):
            os.makedirs(d, exist_ok=True)

    @staticmethod
    def _atomic_text(path: str, text: str) -> None:
        tmp = path + ".part"
        with open(tmp, "w", encoding="utf-8") as fh:
            fh.write(text)
        os.replace(tmp, path)

    @staticmethod
    def _parse_seq(name: str) -> Optional[int]:
        m = SEQ_RE.match(name)
        return int(m.group(1)) if m else None

    def _max_seq_in(self, folder: str) -> int:
        best = 0
        try:
            names = os.listdir(folder)
        except OSError:
            return 0
        for name in names:
            seq = self._parse_seq(name)
            if seq is not None and seq > best:
                best = seq
        return best

    @staticmethod
    def _read_int(path: str, default: int = 0) -> int:
        try:
            with open(path, "r", encoding="utf-8") as fh:
                return max(0, int(fh.read().strip() or 0))
        except (OSError, ValueError):
            return default

    @property
    def last_seq(self) -> int:
        return self._last_seq

    @property
    def next_seq(self) -> int:
        """当前已占到的号（下一个待分配号 = 返回值）。从 1 起，0 留作 last_seq 初值。"""
        return self._read_int(self.seq_file, 1)

    # ------------------------------------------------------------ 启动对账
    def reconcile(self) -> int:
        """对账游标 + 清理过期 .part。返回对账后的 last_seq。"""
        try:
            with open(self.consumed_file, "r", encoding="utf-8") as fh:
                consumed = int(json.load(fh).get("last_seq", 0))
        except (OSError, ValueError, AttributeError, TypeError):
            consumed = 0
        self._last_seq = max(consumed,
                             self._max_seq_in(self.done),
                             self._max_seq_in(self.reject))
        self._atomic_text(self.consumed_file,
                          json.dumps({"last_seq": self._last_seq}))

        now = time.time()
        try:
            for name in os.listdir(self.inbox):
                if not name.endswith(".part"):
                    continue
                path = os.path.join(self.inbox, name)
                try:
                    if now - os.path.getmtime(path) > self.stale_sec:
                        os.remove(path)
                except OSError:
                    pass
        except OSError:
            pass

        self._known_seqs = set()
        if os.path.isfile(self.log_file):
            try:
                with open(self.log_file, "r", encoding="utf-8") as fh:
                    for line in fh:
                        if not line.strip():
                            continue
                        try:
                            seq = json.loads(line).get("seq")
                            if isinstance(seq, int):
                                self._known_seqs.add(seq)
                        except (ValueError, AttributeError):
                            continue
            except OSError:
                pass
        return self._last_seq

    # ------------------------------------------------------------ 生产端
    def atomic_write(self, frame) -> int:
        """占号 → 写 .part → os.replace 成正式 .jpg。返回 seq。"""
        seq = self.next_seq
        self._atomic_text(self.seq_file, str(seq + 1))       # ★ 先占号
        stamp = datetime.now().strftime("%Y%m%dT%H%M%S")
        name = f"{seq:07d}_{stamp}_{secrets.token_hex(2)}.jpg"
        tmp = os.path.join(self.inbox, name + ".part")
        final = os.path.join(self.inbox, name)
        try:
            if not imwrite_unicode(tmp, frame, ext=".jpg"):  # .part 后缀需显式指定 jpeg 编码
                raise RuntimeError("imwrite 返回 False")
            os.replace(tmp, final)                            # ★ 后落图
        except Exception:
            if os.path.exists(tmp):
                try:
                    os.remove(tmp)
                except OSError:
                    pass
            raise
        return seq

    # ------------------------------------------------------------ 消费端
    def pending(self) -> List[Tuple[int, str]]:
        """返回 [(seq, path)]，按 seq 升序，只含 seq > last_seq 的正式 .jpg。"""
        out: List[Tuple[int, str]] = []
        try:
            names = os.listdir(self.inbox)
        except OSError:
            return out
        for name in names:
            if not name.lower().endswith(".jpg"):
                continue
            seq = self._parse_seq(name)
            if seq is None or seq <= self._last_seq:
                continue
            out.append((seq, os.path.join(self.inbox, name)))
        return sorted(out, key=lambda x: x[0])

    def read_frame(self, path: str):
        return imread_unicode(path)

    def append_judgment(self, record: Dict) -> bool:
        """追加一条逐帧记录，seq 唯一。返回是否真的写入。"""
        seq = record.get("seq")
        if isinstance(seq, int) and seq in self._known_seqs:
            return False
        line = json.dumps(record, ensure_ascii=False)
        with open(self.log_file, "a", encoding="utf-8") as fh:
            fh.write(line + "\n")
        if isinstance(seq, int):
            self._known_seqs.add(seq)
        return True

    def _advance(self, seq: int) -> None:
        if seq > self._last_seq:
            self._last_seq = seq
            self._atomic_text(self.consumed_file,
                              json.dumps({"last_seq": self._last_seq}))

    def mark_done(self, seq: int, path: str, record: Dict) -> None:
        """判定完成：先写日志（去重）→ 移 done/ → 推进游标。"""
        self.append_judgment(record)
        target = os.path.join(self.done, os.path.basename(path))
        os.replace(path, target)
        self._advance(seq)

    def reject_photo(self, seq: int, path: str, reason: str) -> None:
        """解码失败：写原因 → 移 reject/ → 记 READ_FAIL → 推进游标防死循环。"""
        name = os.path.basename(path)
        self._atomic_text(os.path.join(self.reject, name + ".reason.txt"), reason)
        os.replace(path, os.path.join(self.reject, name))
        self.append_judgment({
            "seq": seq, "file": name,
            "ts": datetime.now().strftime("%H:%M:%S"),
            "event": "READ_FAIL", "reason": reason,
        })
        self._advance(seq)

    def purge_inbox(self, reason: str = "POST_FAULT") -> int:
        """相机断开/漏装后排空 inbox 归档，不送状态机。返回清除张数。"""
        items = self.pending()
        for seq, path in items:
            name = os.path.basename(path)
            self._atomic_text(os.path.join(self.done, name + f".{reason}.txt"), reason)
            os.replace(path, os.path.join(self.done, name))
            self.append_judgment({
                "seq": seq, "file": name,
                "ts": datetime.now().strftime("%H:%M:%S"),
                "event": reason, "reason": "故障后旧帧，未送状态机",
            })
            self._advance(seq)
        return len(items)

    def reset_cursor(self) -> None:
        """手动复位：仅清游标，照片文件保留在 done/ 供追溯。"""
        self._last_seq = max(self._max_seq_in(self.done), self._max_seq_in(self.reject))
        self._atomic_text(self.consumed_file,
                          json.dumps({"last_seq": self._last_seq}))
