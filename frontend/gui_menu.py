#!/usr/bin/env python
"""gui_menu.py - Menu interaktif Tugas Akhir Thermal Super-Resolution.

Menu ini adalah pintu masuk utama (dijalankan lewat start.bat) dan
menyediakan:

1. Buka GUI Streamlit (dua sumber data: Earth Engine dan Upload Manual).
2. Jalankan pipeline prototype untuk memeriksa data dan baseline.
3. Cek environment (GPU, PyTorch, library).
4. Buka panduan upload data manual.
"""
import os
import subprocess
import sys
import threading
import webbrowser
from pathlib import Path
import tkinter as tk
from tkinter import ttk, scrolledtext, messagebox

PROJECT_ROOT = Path(__file__).resolve().parent.parent
VENV_PY = PROJECT_ROOT / ".venv" / "Scripts" / "python.exe"
PY = str(VENV_PY) if VENV_PY.exists() else sys.executable


# ---------------------------------------------------------------------------
# Utilitas log
# ---------------------------------------------------------------------------

def append_log(log_widget, line: str):
    log_widget.insert(tk.END, line)
    log_widget.see(tk.END)
    log_widget.update_idletasks()


def run_command(cmd, log_widget, cwd=None):
    """Jalankan perintah dan alirkan keluarannya ke kotak log."""
    def stream(pipe):
        for line in iter(pipe.readline, ""):
            if not line:
                break
            log_widget.after(0, lambda l=line: append_log(log_widget, l))
        pipe.close()

    log_widget.delete(1.0, tk.END)
    append_log(log_widget, f">>> Menjalankan: {' '.join(cmd)}\n")
    append_log(log_widget, f">>> Direktori: {cwd or PROJECT_ROOT}\n\n")

    try:
        proc = subprocess.Popen(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, bufsize=1, cwd=str(cwd or PROJECT_ROOT),
        )
        threading.Thread(target=stream, args=(proc.stdout,), daemon=True).start()

        def wait_and_notify():
            rc = proc.wait()
            if rc == 0:
                msg = "\n[SUKSES] Perintah selesai.\n"
            else:
                msg = f"\n[GAGAL] Perintah berhenti dengan kode {rc}.\n"
            log_widget.after(0, lambda: append_log(log_widget, msg))

        threading.Thread(target=wait_and_notify, daemon=True).start()
    except Exception as exc:
        append_log(log_widget, f"\n[ERROR] Gagal menjalankan perintah: {exc}\n")


# ---------------------------------------------------------------------------
# Aksi menu
# ---------------------------------------------------------------------------

def open_streamlit(log_widget):
    """Buka GUI Streamlit resmi (dataset EE, exp_004) di browser."""
    log_widget.delete(1.0, tk.END)
    # GUI RESMI: dataset pembimbing (EE), model exp_004 — angka yang sama dengan
    # Bab IV. `app.py` adalah GUI lama (dataset Landsat 9) dan bukan lagi jalur
    # demo; lihat catatan LEGACY di kepala berkas itu.
    app_path = PROJECT_ROOT / "frontend" / "app_hasil_ee.py"
    if not app_path.exists():
        messagebox.showerror("Berkas tidak ditemukan",
                             f"GUI tidak ditemukan:\n{app_path}")
        return

    append_log(log_widget, ">>> Menjalankan GUI Streamlit (dataset EE, exp_004)...\n")
    append_log(log_widget, ">>> Server akan tersedia di http://localhost:8502\n")
    append_log(log_widget, ">>> Tutup jendela ini untuk menghentikan server.\n\n")

    try:
        proc = subprocess.Popen(
            [PY, "-m", "streamlit", "run", str(app_path),
             "--server.port", "8502", "--server.headless=true"],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, bufsize=1, cwd=str(PROJECT_ROOT),
        )

        def stream(pipe):
            for line in iter(pipe.readline, ""):
                if not line:
                    break
                log_widget.after(0, lambda l=line: append_log(log_widget, l))

        threading.Thread(target=stream, args=(proc.stdout,), daemon=True).start()
        log_widget.after(3000, lambda: webbrowser.open("http://localhost:8502"))
    except Exception as exc:
        append_log(log_widget, f"\n[ERROR] Gagal menjalankan Streamlit: {exc}\n")


def check_environment(log_widget):
    """Tampilkan status environment: Python, PyTorch, GPU, library."""
    code = (
        "import sys, importlib\n"
        "print('Python      :', sys.version.split()[0])\n"
        "try:\n"
        "    import torch\n"
        "    print('PyTorch     :', torch.__version__)\n"
        "    print('CUDA        :', torch.cuda.is_available())\n"
        "    print('GPU         :', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'tidak terdeteksi')\n"
        "    if torch.cuda.is_available():\n"
        "        print('VRAM total  : %.1f GB' % (torch.cuda.get_device_properties(0).total_memory/1024**3))\n"
        "except Exception as e:\n"
        "    print('PyTorch     : ERROR -', e)\n"
        "for m in ['numpy','skimage','rasterio','xarray','streamlit','matplotlib','pandas']:\n"
        "    try:\n"
        "        mod = importlib.import_module(m)\n"
        "        print('%-12s: %s' % (m, getattr(mod,'__version__','?')))\n"
        "    except Exception:\n"
        "        print('%-12s: TIDAK TERPASANG' % m)\n"
    )
    run_command([PY, "-c", code], log_widget)


def run_pipeline(log_widget):
    """Jalankan pipeline prototype untuk pemeriksaan data dan baseline."""
    script = PROJECT_ROOT / "backend" / "run_prototype_v01.py"
    if not script.exists():
        messagebox.showerror("Berkas tidak ditemukan",
                             f"Skrip tidak ditemukan:\n{script}")
        return
    run_command([PY, str(script)], log_widget)


def open_upload_guide(log_widget):
    """Buka panduan upload data manual."""
    guide = (PROJECT_ROOT / "Obsidian" / "07_Dataset_Methodology"
             / "Panduan Upload Data Manual.md")
    if not guide.exists():
        messagebox.showwarning("Panduan tidak ditemukan",
                               f"Berkas tidak ditemukan:\n{guide}")
        return
    append_log(log_widget, f">>> Membuka panduan:\n{guide}\n")
    os.startfile(str(guide))


def open_results_folder(log_widget):
    """Buka folder hasil."""
    folder = PROJECT_ROOT / "results"
    if folder.exists():
        os.startfile(str(folder))
        append_log(log_widget, f">>> Membuka folder hasil: {folder}\n")
    else:
        messagebox.showwarning("Folder tidak ditemukan", str(folder))


def open_scene_preview(log_widget):
    """Buka preview SR scene penuh. Generate otomatis jika belum ada (~80 detik)."""
    preview = (PROJECT_ROOT / "outputs" / "sr_fullscene" /
               "sr_LC91170642023270LGN00_ST_B10_model_preview_v2.png")
    if preview.exists():
        append_log(log_widget, f">>> Preview SR scene penuh:\n    {preview}\n")
        os.startfile(str(preview))
    else:
        append_log(log_widget, "[INFO] Preview belum ada, generate sekarang (~80 detik)...\n")
        run_command(
            [PY, "backend/scripts/sr_full_scene.py", "--preview-only", "--method", "model"],
            log_widget,
        )


# ---------------------------------------------------------------------------
# Jendela utama
# ---------------------------------------------------------------------------

def main():
    root = tk.Tk()
    root.title("Tugas Akhir - Thermal Image Super Resolution")
    root.geometry("980x700")
    root.configure(bg="#1e1e2f")
    root.resizable(True, True)

    style = ttk.Style()
    style.theme_use("clam")
    style.configure("TButton", font=("Segoe UI", 11, "bold"),
                    foreground="white", background="#4a90d9", padding=8)
    style.map("TButton", background=[("active", "#357abd")])
    style.configure("TLabel", font=("Segoe UI", 11),
                    foreground="white", background="#1e1e2f")
    style.configure("TFrame", background="#1e1e2f")

    header = ttk.Frame(root, padding="20 12")
    header.pack(fill=tk.X)
    ttk.Label(header, text="Thermal Image Super Resolution",
              font=("Segoe UI", 18, "bold")).pack()
    ttk.Label(header, text="Tugas Akhir - Landsat 8 ST_B10 + Residual CNN (dataset EE)",
              font=("Segoe UI", 11)).pack()

    btn_frame = ttk.Frame(root, padding="16 8")
    btn_frame.pack(fill=tk.X)

    log_widget = scrolledtext.ScrolledText(
        root, wrap=tk.WORD, font=("Consolas", 10),
        bg="#0d0d15", fg="#d4d4d9", insertbackground="white",
    )

    row1 = ttk.Frame(btn_frame)
    row1.pack(fill=tk.X, pady=4)
    ttk.Button(row1, text="Buka GUI Resmi (Streamlit)", width=26,
               command=lambda: open_streamlit(log_widget)).pack(side=tk.LEFT, padx=6)
    ttk.Button(row1, text="Cek Environment & GPU", width=26,
               command=lambda: check_environment(log_widget)).pack(side=tk.LEFT, padx=6)
    ttk.Button(row1, text="Buka Panduan Upload", width=26,
               command=lambda: open_upload_guide(log_widget)).pack(side=tk.LEFT, padx=6)

    row2 = ttk.Frame(btn_frame)
    row2.pack(fill=tk.X, pady=4)
    ttk.Button(row2, text="Jalankan Pipeline Prototype", width=26,
               command=lambda: run_pipeline(log_widget)).pack(side=tk.LEFT, padx=6)
    ttk.Button(row2, text="Buka Folder Hasil", width=26,
               command=lambda: open_results_folder(log_widget)).pack(side=tk.LEFT, padx=6)
    ttk.Button(row2, text="Preview SR Scene Penuh", width=26,
               command=lambda: open_scene_preview(log_widget)).pack(side=tk.LEFT, padx=6)
    ttk.Button(row2, text="Keluar", width=26,
               command=root.destroy).pack(side=tk.LEFT, padx=6)

    log_frame = ttk.Frame(root, padding="12 8")
    log_frame.pack(fill=tk.BOTH, expand=True)
    ttk.Label(log_frame, text="Log:").pack(anchor=tk.W)
    log_widget.pack(fill=tk.BOTH, expand=True, pady=4)

    footer = ttk.Frame(root, padding="12 6")
    footer.pack(fill=tk.X, side=tk.BOTTOM)
    ttk.Label(footer, text=f"Proyek: {PROJECT_ROOT}",
              font=("Segoe UI", 9)).pack(side=tk.LEFT)
    ttk.Label(footer, text=f"Python: {PY}",
              font=("Segoe UI", 9)).pack(side=tk.RIGHT)

    append_log(log_widget, "Selamat datang.\n\n")
    append_log(log_widget, "Alur yang disarankan:\n")
    append_log(log_widget, "  1. Klik 'Cek Environment & GPU' untuk memastikan GPU terpakai.\n")
    append_log(log_widget, "  2. Klik 'Buka GUI (Streamlit)' untuk demo.\n")
    append_log(log_widget, "  3. Di GUI, pilih sumber data: Google Earth Engine atau Upload Manual.\n\n")
    append_log(log_widget, "Berkas yang bisa di-upload manual:\n")
    append_log(log_widget, "  - Landsat ST_B10 : .tif / .tiff\n")
    append_log(log_widget, "  - ERA5 t2m       : .nc / .nc4\n")
    append_log(log_widget, "  - Array NumPy    : .npy\n\n")
    append_log(log_widget, "Klik 'Buka Panduan Upload' untuk daftar lengkap syarat data.\n")

    root.mainloop()


if __name__ == "__main__":
    main()
