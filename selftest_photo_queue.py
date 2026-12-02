# -*- coding: utf-8 -*-
"""PhotoQueue 离线自测：乱序 / .part 残留 / 重号 / 崩溃对账 + 去重。

运行：python selftest_photo_queue.py
不依赖相机、不依赖 PySide6，全部用临时目录。
"""
import json
import os
import shutil
import sys
import tempfile
import time

import cv2
import numpy as np

from vision_app.photo_queue import PhotoQueue
from vision_app.imageio import imwrite_unicode, imread_unicode

PASS, FAIL = 0, 0


def check(name, cond, detail=""):
    global PASS, FAIL
    if cond:
        PASS += 1
        print(f"  PASS  {name}" + (f" — {detail}" if detail else ""))
    else:
        FAIL += 1
        print(f"  FAIL  {name}" + (f" — {detail}" if detail else ""))


def fake_frame(v=128):
    img = np.full((240, 320, 3), v, dtype=np.uint8)
    cv2.circle(img, (160, 120), 40, (0, 0, 255), 4)
    return img


def put(seq, folder, tag="", v=128):
    name = f"{seq:07d}_20261201T151700_{tag or 'aaaa'}.jpg"
    ok = imwrite_unicode(os.path.join(folder, name), fake_frame(v))
    assert ok, name
    return name


def scenario_order(tmp):
    print("\n[1] 乱序写入 → 按 seq 的 int 升序读取")
    q = PhotoQueue(os.path.join(tmp, "order"))
    put(3, q.inbox, "cccc")
    put(1, q.inbox, "aaaa")
    put(12, q.inbox, "dddd")
    put(2, q.inbox, "bbbb")
    seqs = [s for s, _ in q.pending()]
    check("升序返回 1,2,3,12（不是字典序 1,12,2,3）",
          seqs == [1, 2, 3, 12], f"实际 {seqs}")


def scenario_part(tmp):
    print("\n[2] .part 残留 → 忽略 + 启动清理")
    q = PhotoQueue(os.path.join(tmp, "part"))
    name = "0000001_20261201T151700_aaaa.jpg"
    stale = os.path.join(q.inbox, name + ".part")
    fresh = os.path.join(q.inbox, "0000002_20261201T151700_bbbb.jpg.part")
    for part_path in (stale, fresh):
        assert imwrite_unicode(part_path, fake_frame(), ext=".jpg")
    old = time.time() - 400
    os.utime(stale, (old, old))
    check("pending 不返回 .part", q.pending() == [])
    q.reconcile()
    check("过期 .part 被清理", not os.path.exists(stale))
    check("新鲜 .part 保留等下轮", os.path.exists(fresh))


def scenario_no_dup(tmp):
    print("\n[3] 先占号后落图 → 崩溃跳号，绝不重号")
    q = PhotoQueue(os.path.join(tmp, "nodup"))
    seq1 = q.atomic_write(fake_frame(100))
    check("首张占号 1", seq1 == 1, f"实际 {seq1}")
    # 模拟「占号后、落图前断电」：手工把号推到 3，inbox 没有 seq=2
    q._atomic_text(q.seq_file, "3")
    seq2 = q.atomic_write(fake_frame(110))
    check("断电后下一张从 3 开始（跳号）", seq2 == 3, f"实际 {seq2}")
    files = sorted(os.listdir(q.inbox))
    check("inbox 只有 seq 1 和 3，无重号",
          files[0].startswith("0000001_") and files[1].startswith("0000003_"),
          f"实际 {files}")
    check("跳号不影响读取顺序", [s for s, _ in q.pending()] == [1, 3])


def scenario_reconcile(tmp):
    print("\n[4] 崩溃对账：文件已移 done/ 但游标未写 → 不重判")
    root = os.path.join(tmp, "recon")
    q = PhotoQueue(root)
    # 手工造 done/ 里 seq 1..3，consumed 落后在 1
    for s in (1, 2, 3):
        put(s, q.done, f"d{s:03d}")
    q._atomic_text(q.consumed_file, json.dumps({"last_seq": 1}))
    # inbox 里放 seq 1,2（已判过的残留）和 4（新帧）
    for s in (1, 2, 4):
        put(s, q.inbox, f"i{s:03d}")
    q2 = PhotoQueue(root)  # 模拟重启
    check("对账后 last_seq = 3（取 done 最大值）", q2.last_seq == 3,
          f"实际 {q2.last_seq}")
    seqs = [s for s, _ in q2.pending()]
    check("已判的 1,2 被过滤，只剩新帧 4", seqs == [4], f"实际 {seqs}")


def scenario_log_dedup(tmp):
    print("\n[5] judgments.jsonl 按 seq 去重 + 归档推进游标")
    q = PhotoQueue(os.path.join(tmp, "dedup"))
    s = q.atomic_write(fake_frame(120))
    seq, path = q.pending()[0]
    q.append_judgment({"seq": seq, "event": "FLOW_START"})
    q.append_judgment({"seq": seq, "event": "FLOW_START"})  # 模拟重判
    with open(q.log_file, encoding="utf-8") as fh:
        lines = [ln for ln in fh if ln.strip()]
    check("重复写入只保留一行", len(lines) == 1, f"实际 {len(lines)} 行")
    q.mark_done(seq, path, {"seq": seq, "event": "CYCLE_OK"})
    check("mark_done 后 inbox 空", q.pending() == [])
    check("游标推进到 seq", q.last_seq == seq, f"实际 {q.last_seq}")
    check("照片已归档到 done/",
          os.path.isfile(os.path.join(q.done, os.path.basename(path))))


def scenario_reject(tmp):
    print("\n[6] 解码失败 → reject/ + 推进游标防死循环")
    q = PhotoQueue(os.path.join(tmp, "reject"))
    q.atomic_write(fake_frame(130))
    seq, path = q.pending()[0]
    with open(path, "wb") as fh:
        fh.write(b"not a jpeg")  # 故意破坏
    check("坏图 imread 返回 None", q.read_frame(path) is None)
    q.reject_photo(seq, path, "cv2 解码失败 x3")
    check("坏图已移 reject/", not os.path.exists(path))
    check("reject 有 .reason.txt",
          len([n for n in os.listdir(q.reject) if n.endswith(".reason.txt")]) == 1)
    check("游标推进（不会反复读坏图）", q.last_seq == seq)
    check("READ_FAIL 已记日志",
          "READ_FAIL" in open(q.log_file, encoding="utf-8").read())


def scenario_purge(tmp):
    print("\n[7] 故障后排空 inbox → 不送状态机")
    q = PhotoQueue(os.path.join(tmp, "purge"))
    for s in (5, 6, 7):
        q.atomic_write(fake_frame(140 + s))
    n = q.purge_inbox("POST_FAULT")
    check("排空 3 张", n == 3, f"实际 {n}")
    check("inbox 清空", q.pending() == [])
    log = open(q.log_file, encoding="utf-8").read()
    check("三张都标记 POST_FAULT", log.count("POST_FAULT") == 3,
          f"实际 {log.count('POST_FAULT')}")


def main():
    tmp = tempfile.mkdtemp(prefix="vision_photoq_")
    print("临时目录:", tmp)
    try:
        scenario_order(tmp)
        scenario_part(tmp)
        scenario_no_dup(tmp)
        scenario_reconcile(tmp)
        scenario_log_dedup(tmp)
        scenario_reject(tmp)
        scenario_purge(tmp)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print(f"\n=== 结果：PASS {PASS} / FAIL {FAIL} ===")
    return 0 if FAIL == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
