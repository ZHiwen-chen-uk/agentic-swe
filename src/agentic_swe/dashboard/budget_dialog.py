"""Standalone isolated subprocess Windows dialog for mid-run budget warnings.

Running Tkinter strictly inside a short-lived child process completely isolates the
Tcl/Tk interpreter from the main Cockpit backend process, eliminating cross-thread
Tcl garbage-collection crashes (`Tcl_AsyncDelete: async handler deleted by the wrong thread`)
while preserving topmost focus, custom USD input, quick presets, and zero console flashes.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any


def _preset_setter(var: Any, amount: float) -> Any:
    """Bind one preset amount to a Tk button command (avoids late-binding lambdas)."""

    def _set() -> None:
        var.set(f"{amount:.2f}")

    return _set


def _run_tk_budget_dialog(
    request_info: dict[str, Any], *, auto_close_ms: int | None = None
) -> dict[str, Any] | None:
    import tkinter as tk

    spent = float(request_info.get("spent_usd") or 0.0)
    budget = float(request_info.get("budget_usd") or 2.0)
    pct = float(request_info.get("pct_used") or 0.0)
    stage_text = str(request_info.get("stage_summary") or "任务执行中")
    suggested_add = float(request_info.get("suggested_add_usd") or max(1.0, round(budget, 2)))
    by_role = request_info.get("by_role_usd") or {}
    role_lines = " | ".join(
        f"{k}: ${float(v):.3f}" for k, v in sorted(by_role.items(), key=lambda kv: -float(kv[1]))
    )

    if os.name == "nt":
        try:
            import ctypes

            ctypes.windll.user32.MessageBeep(0x00000030)
        except (OSError, AttributeError):
            pass

    result_holder: dict[str, dict[str, Any] | None] = {"value": None}
    root = tk.Tk()
    root.title("Agentic SWE — 即将达到花费上限")
    root.configure(bg="#0f141f")
    root.resizable(False, False)
    root.attributes("-topmost", True)

    w, h = 480, 365
    sw = root.winfo_screenwidth()
    sh = root.winfo_screenheight()
    root.geometry(f"{w}x{h}+{max(40, (sw - w) // 2)}+{max(40, (sh - h) // 2)}")

    tk.Label(
        root,
        text="⚠ 即将达到本次任务花费上限（任务流已暂停）",
        bg="#0f141f",
        fg="#facc15",
        font=("Microsoft YaHei UI", 11, "bold"),
        anchor="w",
    ).pack(fill="x", padx=18, pady=(14, 6))

    tk.Label(
        root,
        text=f"当前已花费：${spent:.4f} / 最大上限：${budget:.2f}（已使用 {pct:.1f}%）",
        bg="#161f31",
        fg="#f8fafc",
        font=("Consolas", 10, "bold"),
        padx=10,
        pady=7,
        anchor="w",
    ).pack(fill="x", padx=18, pady=(0, 8))

    stage_box = tk.Frame(root, bg="#131b2b", highlightbackground="#2c3e5e", highlightthickness=1)
    stage_box.pack(fill="x", padx=18, pady=(0, 10))
    tk.Label(
        stage_box,
        text="当前任务阶段报告：",
        bg="#131b2b",
        fg="#93c5fd",
        font=("Microsoft YaHei UI", 9, "bold"),
        anchor="w",
    ).pack(fill="x", padx=10, pady=(7, 2))
    tk.Label(
        stage_box,
        text=stage_text,
        bg="#131b2b",
        fg="#e2e8f0",
        font=("Microsoft YaHei UI", 9),
        justify="left",
        wraplength=425,
        anchor="w",
    ).pack(fill="x", padx=10, pady=(0, 4))
    if role_lines:
        tk.Label(
            stage_box,
            text=f"角色花费：{role_lines}",
            bg="#131b2b",
            fg="#94a3b8",
            font=("Consolas", 8),
            justify="left",
            wraplength=425,
            anchor="w",
        ).pack(fill="x", padx=10, pady=(0, 7))

    add_var = tk.StringVar(value=f"{suggested_add:.2f}")
    input_row = tk.Frame(root, bg="#0f141f")
    input_row.pack(fill="x", padx=18, pady=(2, 6))
    tk.Label(
        input_row,
        text="允许追加预算 (USD $)：",
        bg="#0f141f",
        fg="#e2e8f0",
        font=("Microsoft YaHei UI", 9, "bold"),
    ).pack(side="left")
    entry = tk.Entry(
        input_row,
        textvariable=add_var,
        width=10,
        bg="#090d16",
        fg="#fef08a",
        insertbackground="#fef08a",
        font=("Consolas", 10, "bold"),
        relief="solid",
        bd=1,
    )
    entry.pack(side="left", padx=(6, 10))

    for preset in (1.0, 2.0, 5.0, 10.0):
        tk.Button(
            input_row,
            text=f"+${preset:g}",
            bg="#1e293b",
            fg="#e2e8f0",
            activebackground="#334155",
            activeforeground="#ffffff",
            relief="flat",
            padx=6,
            pady=2,
            font=("Consolas", 9),
            command=_preset_setter(add_var, preset),
        ).pack(side="left", padx=2)

    err_var = tk.StringVar(value="")
    tk.Label(
        root,
        textvariable=err_var,
        bg="#0f141f",
        fg="#f87171",
        font=("Microsoft YaHei UI", 8),
        anchor="w",
    ).pack(fill="x", padx=18)

    def _approve() -> None:
        try:
            val = float(add_var.get().strip())
        except ValueError:
            err_var.set("请输入有效的正数金额（例如 2.00）")
            return
        if val <= 0:
            err_var.set("追加金额必须大于 0")
            return
        result_holder["value"] = {"approved": True, "add_usd": round(val, 4)}
        root.destroy()

    def _decline() -> None:
        result_holder["value"] = {"approved": False, "add_usd": 0.0}
        root.destroy()

    btn_row = tk.Frame(root, bg="#0f141f")
    btn_row.pack(fill="x", padx=18, pady=(8, 12))
    tk.Button(
        btn_row,
        text="⏹ 拒绝加额并停止任务",
        bg="#7f1d1d",
        fg="#fecaca",
        activebackground="#991b1b",
        activeforeground="#ffffff",
        relief="flat",
        padx=12,
        pady=7,
        font=("Microsoft YaHei UI", 9, "bold"),
        command=_decline,
    ).pack(side="left")
    tk.Button(
        btn_row,
        text="✅ 允许增加预算并继续",
        bg="#16a34a",
        fg="#ffffff",
        activebackground="#15803d",
        activeforeground="#ffffff",
        relief="flat",
        padx=14,
        pady=7,
        font=("Microsoft YaHei UI", 9, "bold"),
        command=_approve,
    ).pack(side="right")

    root.protocol("WM_DELETE_WINDOW", _decline)
    root.bind("<Return>", lambda _e: _approve())
    root.bind("<Escape>", lambda _e: _decline())

    if auto_close_ms is not None and auto_close_ms >= 0:
        root.after(max(10, int(auto_close_ms)), root.destroy)

    root.deiconify()
    root.lift()
    root.focus_force()
    root.mainloop()
    return result_holder["value"]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Isolated Windows budget approval dialog.")
    parser.add_argument("--payload-file", default=None, help="Optional JSON file path")
    parser.add_argument(
        "--auto-close-ms", type=int, default=None, help="Auto-close after N ms (tests)"
    )
    args = parser.parse_args(argv)

    if args.payload_file:
        raw_text = Path(args.payload_file).read_text(encoding="utf-8")
    else:
        raw_text = sys.stdin.read()

    request_info = json.loads(raw_text) if raw_text.strip() else {}
    res = _run_tk_budget_dialog(request_info, auto_close_ms=args.auto_close_ms)
    if res is not None:
        sys.stdout.write(json.dumps(res, ensure_ascii=False) + "\n")
        sys.stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
