"""本地采集与实验向导。启动此文件只显示设置，不会开启摄像头。"""
from datetime import datetime
import os
from pathlib import Path
import re
import subprocess
import sys
import tkinter as tk
from tkinter import filedialog, messagebox

ROOT = Path(__file__).resolve().parents[1]
INK, MUTED, GREEN = "#183844", "#48626b", "#006d60"


class Wizard:
    def __init__(self, root):
        self.root, self.process, self.files = root, None, []
        root.title("FaceVision  ·  真人示范与验证")
        root.configure(bg="#f2f6f6", padx=26, pady=20)
        root.option_add("*Font", "{Microsoft YaHei UI} 10")
        root.protocol("WM_DELETE_WINDOW", self.close)
        self.person = tk.StringVar(value="P01")
        self.role = tk.StringVar(value="train")
        self.camera = tk.StringVar(value="0")
        self.status = tk.StringVar(value="等待开始。此时摄像头未开启。")
        self.result = None
        self.buttons = []
        self.label(root, "FaceVision    /    06", 11, GREEN, True)
        self.label(root, "真人示范与独立验证", 18, INK, True)
        self.label(root, "每人使用固定匿名编号。请先取得参与者同意，确认后仅保存动作特征，不保存画面。")
        card = self.card()
        row = self.row(card)
        self.label(row, "参与者", side="left")
        tk.Entry(row, textvariable=self.person, width=12).pack(side="left", padx=12)
        self.label(row, "摄像头编号", side="left")
        tk.Entry(row, textvariable=self.camera, width=4).pack(side="left", padx=12)
        row = self.row(card)
        for caption, value in (("模板组 · 标准动作", "train"), ("测试组 · 正常、快、慢", "test")):
            tk.Radiobutton(row, text=caption, variable=self.role, value=value, bg="white",
                           activebackground="white", fg=INK).pack(side="left", padx=(0, 12))
        self.label(card, "六个动作各三轮。空格开始，回车确认，R 重录，N 跳过，Q 退出。")
        self.button(card, "开启摄像头预览", self.capture, True).pack(anchor="w", pady=(8, 0))
        card = self.card()
        self.label(card, "实验清单", 12, INK, True)
        self.label(card, "采集结束后自动加入，也可以添加已审核的 manifest.csv。训练和测试请使用不同参与者。")
        self.listbox = tk.Listbox(card, height=4, width=69, bg="#f4f8f8", fg=INK,
                                  highlightthickness=0, relief="flat", selectmode="extended")
        self.listbox.pack(fill="x", pady=8)
        row = self.row(card)
        for name, cmd in [("添加清单", self.select), ("移出选中项", self.remove),
                          ("合并建库", lambda: self.run(True)), ("运行对照与消融", lambda: self.run(False))]:
            self.button(row, name, cmd, name.startswith("运行")).pack(side="left", padx=(0, 8))
        row = self.row(root)
        tk.Label(row, textvariable=self.status, bg=row["bg"], wraplength=480, justify="left",
                 fg=INK).pack(side="left")
        self.button(row, "打开结果目录", self.show).pack(side="right")
        self.button(root, "运行可复现合成实验（无需摄像头）",
                    lambda: self.launch("compare_scoring.py", "demo", ["--demo"])).pack(anchor="w", pady=(8,0))

    def card(self):
        frame = tk.Frame(self.root, bg="white", padx=18, pady=13)
        frame.pack(fill="x", pady=(12, 0))
        return frame

    @staticmethod
    def row(parent):
        frame = tk.Frame(parent, bg=parent["bg"])
        frame.pack(fill="x", pady=4)
        return frame

    @staticmethod
    def label(parent, text, size=10, color=MUTED, bold=False, side="top"):
        tk.Label(parent, text=text, fg=color, bg=parent["bg"], wraplength=590, justify="left",
                 font=("Microsoft YaHei UI", size, "bold" if bold else "normal")).pack(anchor="w", side=side)

    def button(self, parent, title, command, primary=False):
        b = tk.Button(parent, text=title, command=command, padx=12, pady=5, relief="flat",
                      bg=GREEN if primary else "#e2eeec", fg="white" if primary else INK)
        self.buttons.append(b)
        return b

    def add(self, path):
        path = Path(path).resolve()
        if path not in self.files:
            self.files.append(path)
            self.listbox.insert("end", path.parent.name+" / "+path.name)

    def select(self):
        for p in filedialog.askopenfilenames(filetypes=[("审核清单", "*.csv")], initialdir=ROOT/"runs"):
            self.add(p)

    def remove(self):
        for i in reversed(self.listbox.curselection()):
            self.files.pop(i)
            self.listbox.delete(i)

    def capture(self):
        person = self.person.get().strip()
        if not re.fullmatch("[A-Za-z0-9_-]{1,40}", person) or not self.camera.get().isdecimal():
            return messagebox.showerror("输入无效", "请使用匿名英数字编号和非负摄像头编号。")
        self.launch("collect_samples.py", person+"-"+self.role.get(),
                    ["--person", person, "--split", self.role.get(), "--camera", self.camera.get()])

    def run(self, build):
        if not self.files:
            return messagebox.showinfo("等待数据", "请先采集或添加已审核的清单。")
        self.launch("compare_scoring.py", "bank" if build else "study",
                    ["--manifest", *map(str, self.files)] + (["--build-only"] if build else []))

    def launch(self, script, prefix, args):
        self.target = ROOT/"runs"/f"{prefix}-{datetime.now():%Y%m%d-%H%M%S-%f}"
        self.capturing = script == "collect_samples.py"
        python = Path(sys.executable)
        if python.name.lower() == "pythonw.exe":
            python = python.with_name("python.exe")
        cmd = [str(python), str(ROOT/"experiments"/script), *args, "--output", str(self.target)]
        self.target.parent.mkdir(exist_ok=True, parents=True)
        self.log = self.target.with_suffix(".log")
        with self.log.open("xb") as out:
            self.process = subprocess.Popen(cmd, cwd=ROOT, stdout=out, stderr=subprocess.STDOUT,
                                            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                                            env=dict(os.environ, PYTHONUTF8="1", PYTHONDONTWRITEBYTECODE="1"))
        self.status.set("正在启动采集窗口，按 Q 可结束。" if self.capturing else "正在运行实验，请稍候…")
        for b in self.buttons:
            b.config(state="disabled")
        self.root.after(400, self.poll)

    def poll(self):
        code = self.process.poll()
        if code is None:
            self.root.after(400, self.poll)
            return
        self.process = None
        for b in self.buttons:
            b.config(state="normal")
        self.result = self.target if self.target.exists() else self.target.parent
        if (self.target/"manifest.csv").is_file():
            self.add(self.target/"manifest.csv")
        if code:
            self.status.set("未完成，请检查提示和本地日志。")
            messagebox.showerror("运行未完成", self.log.read_text(encoding="utf8", errors="replace")[-500:])
        elif (self.target/"report.html").is_file():
            self.status.set("实验完成。打开结果目录中的 report.html 查看。")
        elif (self.target/"templates.json").is_file():
            self.status.set("模板已生成。下次采集前请核对参与者编号和组别。")
        elif (self.target/"manifest.csv").is_file():
            self.status.set("已加入清单。请核对示范数量或继续采集独立测试组。")
        else:
            self.status.set("采集已结束，没有保存片段。")

    def show(self):
        destination = self.result or ROOT/"runs"
        destination.mkdir(exist_ok=True)
        os.startfile(destination)

    def close(self):
        if self.process is not None:
            messagebox.showinfo("任务进行中", "采集时请在预览窗口按 Q 结束。实验中请等待计算完成。")
        else:
            self.root.destroy()


if __name__ == "__main__":
    window = tk.Tk()
    Wizard(window)
    window.mainloop()
