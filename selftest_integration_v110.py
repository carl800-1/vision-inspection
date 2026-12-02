# -*- coding: utf-8 -*-
"""v1.1.0 端到端：生产端落盘 → PhotoQueue → JudgeWorker → 状态机。

用真实的三张现场图当"相机帧"，离屏跑完整线程链，验证从 inbox 到 done
的归档、judgments.jsonl 记录、以及状态机三态推进与改动前一致。
"""
import os
import shutil
import sys
import tempfile
import time

os.environ["QT_QPA_PLATFORM"] = "offscreen"

from PySide6.QtWidgets import QApplication

app = QApplication.instance() or QApplication([])

import cv2
import numpy as np
from vision_app.auto_flow import AutoFlowController, AutoState
from vision_app.config import load_config, AppConfig
from vision_app.detectors import VisionPipeline
from vision_app.model import Model
from vision_app.photo_queue import PhotoQueue
from vision_app.judge_worker import JudgeWorker

HERE = os.path.dirname(os.path.abspath(__file__))
PASS, FAIL = 0, 0


def check(name, cond, detail=""):
    global PASS, FAIL
    if cond:
        PASS += 1
        print(f"  PASS  {name}" + (f" — {detail}" if detail else ""))
    else:
        FAIL += 1
        print(f"  FAIL  {name}" + (f" — {detail}" if detail else ""))


def main():
    tmp = tempfile.mkdtemp(prefix="vision_integration_")
    try:
        cfg = load_config(os.path.join(HERE, "config.json"))
        model = Model.load(os.path.join(HERE, cfg.paths.model))
        pipeline = VisionPipeline(cfg.detect, model)
        q = PhotoQueue(os.path.join(tmp, "pic"))
        auto = AutoFlowController(cfg.auto_flow)
        worker = JudgeWorker(q, pipeline, auto, cfg.auto_flow)

        records = []
        worker.judged.connect(lambda rec, frame, res: records.append(rec))
        auto.start()
        worker.start()

        # 模拟生产端按序落三张现场图
        src_dir = os.path.join(HERE, "_auto_smoke_imgs")
        shots = [os.path.join(src_dir, f"{i}.jpg") for i in (1, 2, 3)]
        if not all(os.path.isfile(p) for p in shots):
            shots = [os.path.join(src_dir, n) for n in sorted(os.listdir(src_dir))
                     if n.lower().endswith((".jpg", ".png"))][:3]
        check("找到三张现场图", len(shots) == 3 and all(os.path.isfile(p) for p in shots),
              str(shots))
        for p in shots:
            frame = cv2.imread(p)
            seq = q.atomic_write(frame)
            print(f"  落盘 seq={seq} ← {os.path.basename(p)}")

        # 等消费线程处理完；processEvents 让跨线程 queued 信号被主线程接收
        deadline = time.time() + 15
        while time.time() < deadline:
            app.processEvents()
            if not q.pending() and len(records) >= 3:
                break
            time.sleep(0.1)
        worker.stop()
        worker.wait(3000)

        check("三张全部判定", len(records) >= 3, f"实际 {len(records)} 条")
        states = [getattr(r, "state", "") for r in records]
        events = [getattr(r, "event", "") for r in records]
        print("  状态序列:", states)
        print("  事件序列:", events)
        check("状态机走到 WAIT_BEARING（检测到轴）",
              "WAIT_BEARING" in states, str(states))
        check("状态机走到 BEARING_PLACED（检测到轴承）",
              "BEARING_PLACED" in states, str(states))
        check("检测到工件A → CYCLE_OK",
              "CYCLE_OK" in events, str(events))
        check("最终回到 IDLE（安装结束/待机）",
              auto.state == AutoState.IDLE, auto.state.value)
        check("全链路无漏装报警",
              auto.state != AutoState.MISSING, str(states))

        check("inbox 已排空", q.pending() == [])
        n_done = len([n for n in os.listdir(q.done) if n.endswith(".jpg")])
        check("三张都归档到 done/", n_done == 3, f"实际 {n_done} 张")
        with open(q.log_file, encoding="utf-8") as fh:
            lines = [ln for ln in fh if ln.strip()]
        check("judgments.jsonl 有 3 条记录", len(lines) == 3, f"实际 {len(lines)}")
        check("游标推进到 3", q.last_seq == 3, f"实际 {q.last_seq}")

        # 重判测试：把 done 的一张放回 inbox，模拟崩溃残留
        done_files = [n for n in os.listdir(q.done) if n.endswith(".jpg")]
        shutil.copy(os.path.join(q.done, done_files[0]),
                    os.path.join(q.inbox, done_files[0]))
        q2 = PhotoQueue(q.root)  # 重启对账
        check("对账后旧帧不重判", q2.pending() == [],
              f"pending={[s for s,_ in q2.pending()]}")

        print(f"\n=== 结果：PASS {PASS} / FAIL {FAIL} ===")
        return 0 if FAIL == 0 else 1
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
