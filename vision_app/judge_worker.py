# -*- coding: utf-8 -*-
"""消费线程：轮询 pic/inbox → 按 seq 判定 → 归档 → 推进游标。

与生产端 PhotoQueue.atomic_write() 解耦：本线程只读 inbox 的正式 .jpg，
不碰相机、不占用 backend。AutoFlowController 只在本线程内被访问，
主线程不直接调用 auto，避免状态机竞态。
"""
from __future__ import annotations

import math
import os
import re
import time
from datetime import datetime
from typing import Optional

from PySide6.QtCore import QThread, Signal

from .auto_flow import AutoEvent, AutoFlowController, AutoState
from .photo_queue import PhotoQueue

TS_RE = re.compile(r"^\d{7}_(\d{8}T\d{6})_")


class JudgeWorker(QThread):
    """自动流程的判定线程。"""

    judged = Signal(object, object, object)   # (AutoRecord, frame, DetectionResult)
    read_fail = Signal(str, str)              # (阶段, 原因)
    backlog = Signal(int)                     # 积压张数
    status = Signal(str)

    def __init__(self, queue: PhotoQueue, pipeline, auto: AutoFlowController,
                 cfg, parent=None):
        super().__init__(parent)
        self.queue = queue
        self.pipeline = pipeline
        self.auto = auto
        self.cfg = cfg
        self._stop = False
        self._backlog_notified = False
        self._poll_ms = max(20, int(getattr(cfg, "poll_ms", 100)))
        self.max_pending = max(3, int(math.ceil(
            float(getattr(cfg, "photo_timeout_ms", 3000)) /
            max(1, int(getattr(cfg, "interval_ms", 1000))))) + 2)

    def stop(self):
        self._stop = True

    # ------------------------------------------------------------ 工具
    @staticmethod
    def _latency_ms(name: str) -> int:
        m = TS_RE.match(name)
        if not m:
            return 0
        try:
            taken = datetime.strptime(m.group(1), "%Y%m%dT%H%M%S")
            return max(0, int((datetime.now() - taken).total_seconds() * 1000))
        except ValueError:
            return 0

    def _finish_fault(self):
        """漏装/断开后：排空 inbox，旧帧不送状态机。"""
        n = self.queue.purge_inbox("POST_FAULT")
        if n:
            self.status.emit(f"已归档 {n} 张故障后旧帧（未参与判定）")

    # ------------------------------------------------------------ 主循环
    def run(self):
        self.status.emit("判定线程已启动")
        while not self._stop:
            try:
                self._poll_once()
            except Exception as exc:
                self.read_fail.emit("判定线程异常", str(exc))
            self.msleep(self._poll_ms)
        self.status.emit("判定线程已停止")

    def _poll_once(self):
        # 超时检查也放在本线程，主线程绝不碰 auto
        if self.auto.active:
            rec = self.auto.check_timeout()
            if rec and self.auto.state == AutoState.MISSING:
                self.judged.emit(rec, None, None)
                self._finish_fault()
                self._stop = True
                return
            elif rec:
                self.judged.emit(rec, None, None)

        pending = self.queue.pending()
        if len(pending) > self.max_pending:
            if not self._backlog_notified:
                self.backlog.emit(len(pending))
                self._backlog_notified = True
        elif len(pending) < self.max_pending // 2:
            self._backlog_notified = False

        for seq, path in pending:
            if self._stop:
                break
            name = os.path.basename(path)
            frame = None
            for attempt in range(self.queue.max_retries):
                frame = self.queue.read_frame(path)
                if frame is not None and getattr(frame, "size", 0) > 0:
                    break
                self.msleep(60)
            if frame is None or not getattr(frame, "size", 0):
                reason = f"图片解码失败，重试 {self.queue.max_retries} 次仍无效"
                self.queue.reject_photo(seq, path, reason)
                self.read_fail.emit("读取失败", f"{name}：{reason}")
                continue

            try:
                res = self.pipeline.detect(frame)
            except Exception as exc:
                # 判定异常同样推进游标，避免同一张卡死消费线程
                self.queue.mark_done(seq, path, {
                    "seq": seq, "file": name, "event": "DETECT_FAIL",
                    "reason": str(exc),
                })
                rec = self.auto.on_invalid(f"检测失败：{exc}", event=AutoEvent.DETECT_FAIL)
                if rec:
                    self.judged.emit(rec, frame, None)
                continue

            if res is None:
                self.queue.mark_done(seq, path, {
                    "seq": seq, "file": name, "event": "DETECT_FAIL",
                    "reason": "检测结果为空",
                })
                rec = self.auto.on_invalid("检测失败：结果为空", event=AutoEvent.DETECT_FAIL)
                if rec:
                    self.judged.emit(rec, frame, None)
                continue

            # A 遮挡帧的 UNCERTAIN 属正常，必须放行，否则「检测到A→完成」永不触发
            if (getattr(self.cfg, "require_confident", True)
                    and res.ring_state == "UNCERTAIN" and not res.a_present):
                rec = self.auto.on_invalid(
                    "检测失败：环状态 UNCERTAIN（置信不足）", event=AutoEvent.DETECT_FAIL)
                event_name = "DETECT_FAIL"
            else:
                rec = self.auto.on_valid_photo(
                    res.ring_state, res.shaft_present, res.a_present)
                # AutoRecord.event 已经是字符串（AutoEvent.value），不要再取 .value
                event_name = str(rec.event) if rec else "NONE"

            self.queue.mark_done(seq, path, {
                "seq": seq,
                "file": name,
                "ts": (rec.timestamp if rec else datetime.now().strftime("%H:%M:%S")),
                "ring": res.ring_state,
                "shaft": bool(res.shaft_present),
                "a": bool(res.a_present),
                "state": self.auto.state.value,
                "event": event_name,
                "alarm": bool(rec.alarm) if rec else False,
                "latency_ms": self._latency_ms(name),
            })
            self.judged.emit(rec, frame, res)
            self.msleep(0)  # 让出 GUI 与其它线程

            if self.auto.state == AutoState.MISSING:
                self._finish_fault()
                self._stop = True
                return
