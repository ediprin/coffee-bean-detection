"""Generate the lightweight GitHub notebook or the portable import with bundled code."""

import argparse
import base64
import hashlib
import json
import textwrap
import zlib
from pathlib import Path

from hmr_kaggle_pack import ARCHIVE, ROOT

PIN = "dadd54934a86ed397ce99cd240b308222acaff70"
HASH = "deac10a0343c5e1ab086a3e0c83014ebaa976b54f2421c1aa25ee019cb862448"
URL = f"https://raw.githubusercontent.com/ediprin/coffee-bean-detection/{PIN}/docs/evidence/auliya-kaggle-2026-12-26/runner.zip"

INTRO = """# Deteksi cacat kopi · Auliya ABC
**YOLO26s-Seg Haar MASK2 → potongan RGB bermasker → ConvNeXt-Tiny ROI v2**

Satu eksekusi menangani satu fold. Jalankan A, kemudian B dan C pada versi terpisah. Setiap fold melatih tiga detektor dan tiga pengklasifikasi. Setiap detektor diuji dengan ketiga pengklasifikasi.

1. Masukkan kedua ZIP **Auliya_v4_A.zip** dan **Auliya_v4_BC.zip** sebagai satu atau dua dataset Kaggle privat lewat **Add Input**. Keduanya diperlukan untuk setiap fold. Folder hasil ekstraksi juga diterima.
2. Pilih satu GPU, misalnya T4 atau P100. Aktifkan Internet. Gunakan **Save Version → Save & Run All** untuk menyimpan output. Jaga notebook dan dataset tetap privat.
3. Mulai dengan sel pengaturan apa adanya. Untuk uji data tanpa GPU, ubah MODE menjadi CHECK. Mode tersebut tidak melatih model. Untuk pelatihan ubah kembali ke TRAIN.
4. Setelah selesai unduh ZIP di **Output**. Kirim **LAPORAN** terlebih dahulu. Simpan seluruh ZIP dari satu versi untuk pencadangan atau melanjutkan sesi.

Notebook tidak meminta token, menulis ke Drive, atau mengunggah hasil secara otomatis. Input resmi berisi 2.146 foto beranotasi. [Baca protokol](https://github.com/ediprin/coffee-bean-detection/blob/294c77765b11c1fae76452dfc9a24f3e199efada/docs/evidence/auliya-abc-2026-12-24/PROTOCOL.md)."""

CONFIG = """FOLD = "A"              # "A", "B", atau "C"
MODE = "TRAIN"          # "TRAIN" atau "CHECK"
HOURS = 8.0             # Target waktu sebelum jeda, sisakan waktu untuk menyimpan
RESUME = False          # True hanya jika melanjutkan versi tersimpan milik Anda sendiri
PREVIOUS_OUTPUT = ""    # Kosong untuk menemukan satu output yang sesuai di /kaggle/input
SAVE_EVERY = 5          # Salin checkpoint ke ZIP pada epoch 1, setiap 5 epoch, dan saat jeda
PAUSE_AFTER = 0         # 0 untuk pelatihan biasa. 1 untuk uji jeda setelah satu epoch

assert FOLD in ("A","B","C") and MODE in ("TRAIN","CHECK")
assert 0 < HOURS <= 24 and SAVE_EVERY >= 1 and PAUSE_AFTER >= 0
print("Fold",FOLD, "|",MODE, "| lanjut dari input",RESUME)"""

ENV = """import hashlib, importlib.metadata as metadata, io, json, os, subprocess, sys, zipfile
from pathlib import Path

BASE = Path(os.environ.get("AULIYA_NOTEBOOK_ROOT", "/kaggle")).resolve()
INPUT = BASE / "input"
WORK = BASE / "working"
TEMP = BASE / "temp" / "auliya_abc"
if not INPUT.is_dir():
    raise RuntimeError("Buka notebook di Kaggle kemudian pasang kedua dataset lewat Add Input.")
for p in (WORK, TEMP):
    p.mkdir(parents=True,exist_ok=True)
if sys.version_info < (3,11):
    raise RuntimeError("Diperlukan Python 3.11 atau lebih baru.")
try:
    installed = metadata.version("ultralytics")
except metadata.PackageNotFoundError:
    installed = None
if installed != "8.4.210":
    subprocess.run([sys.executable, "-m", "pip", "install", "--disable-pip-version-check", "--quiet", "ultralytics==8.4.210"],check=True)
print("Ultralytics",metadata.version("ultralytics"),"| Python",sys.version.split()[0])
"""

INSTALL = """if hashlib.sha256(payload).hexdigest() != "@HASH":
    raise RuntimeError("Paket kode berbeda dari versi yang diverifikasi.")
CODE = TEMP / "runner_@SHORT"
CODE.mkdir(exist_ok=True)
with zipfile.ZipFile(io.BytesIO(payload)) as archive:
    for name in archive.namelist():
        dest=(CODE/name).resolve()
        if not dest.is_relative_to(CODE):
            raise ValueError(name)
        dest.parent.mkdir(parents=True,exist_ok=True)
        dest.write_bytes(archive.read(name))
print("Kode terverifikasi",json.loads((CODE/"source_files.json").read_text())["revision"][:12])
"""

RUN = """env = os.environ.copy()
env.update(PYTHONPATH=os.pathsep.join([str(CODE/"src"),str(CODE/"tools")]),
           YOLO_CONFIG_DIR=str(TEMP/"yolo"), TORCH_HOME=str(TEMP/"torch"),
           OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",
           PYTHONDONTWRITEBYTECODE="1",WANDB_DISABLED="true",WANDB_MODE="disabled",
           COMET_MODE="DISABLED", MPLBACKEND="Agg")
cmd=[sys.executable,"-u",str(CODE/"tools/hmr_kaggle_run.py"),FOLD,
     "--inputs",str(INPUT),"--temp",str(TEMP/"runtime"),"--out",str(WORK),
     "--hours",str(HOURS),"--interval",str(SAVE_EVERY),"--pause-after",str(PAUSE_AFTER)]
if MODE=="CHECK":
    cmd.append("--check")
elif RESUME:
    if PREVIOUS_OUTPUT:
        source=Path(PREVIOUS_OUTPUT)
    else:
        reports=[x.parent for x in INPUT.rglob(f"AULIYA_{FOLD}_LAPORAN.zip")]
        expanded=[x.parents[2] for x in INPUT.rglob("manifest.json")
                  if x.as_posix().endswith(f"/auliya-abc-kaggle-v1/fold_{FOLD}/manifest.json")]
        roots=reports+expanded
        if len(roots)!=1:
            raise ValueError("Pilih satu hasil pribadi versi sebelumnya melalui Add Input dan isi PREVIOUS_OUTPUT dengan folder yang memuat seluruh paket.")
        source=roots[0]
    cmd.extend(["--resume",str(source)])
print("Menjalankan satu fold. Simpan semua ZIP dari versi yang sama.",flush=True)
subprocess.run(cmd,env=env,cwd=CODE,check=True)
"""

VERIFY = """if MODE=="CHECK":
    print("Pemeriksaan selesai. Buka CHECK_"+FOLD+".json. Untuk melatih, gunakan MODE TRAIN dan GPU.")
else:
    report = WORK / f"AULIYA_{FOLD}_LAPORAN.zip"
    base = f"auliya-abc-kaggle-v1/fold_{FOLD}/"
    with zipfile.ZipFile(report) as z:
        state=json.loads(z.read(base+"manifest.json"))
        print("STATUS",state["status"],"|",len(state["done"]),"/ 9 pekerjaan selesai")
        print("Kirim ke chat untuk analisis:",report.name)
        if base+"summary.csv" in z.namelist():
            import pandas as pd
            print(pd.read_csv(io.BytesIO(z.read(base+"summary.csv"))).round(4).to_string(index=False))
    for p in sorted(WORK.glob(f"AULIYA_{FOLD}_*.zip")):
        print(f"{p.name:35s} {p.stat().st_size/1024**2:8.2f} MiB")
    if state["status"]!="COMPLETE":
        print("Fold belum lengkap. Lanjutkan memakai Output tersimpan sesuai petunjuk di bawah.")
"""

END = """## Setelah sesi
- **COMPLETE** menandai enam pekerjaan pelatihan dan tiga evaluasi sudah selesai. Untuk fold berikutnya, ubah FOLD dan kembalikan RESUME ke False. Tetap pasang kedua paket foto.
- **PAUSED** atau **RUNNING** menandai hasil sementara. Simpan versi yang berhasil menerbitkan output. Di sesi baru pasang kembali kedua paket foto dan tambahkan Output versi sebelumnya milik Anda melalui Add Input. Gunakan fold yang sama, RESUME = True dan PAUSE_AFTER = 0. Jika menjalankan ulang pada sesi yang masih memiliki ZIP di working, biarkan RESUME = False agar ZIP lokal dipakai.
- **LAPORAN** menyimpan metrik, prediksi, log dan sidik berkas. **MODEL** menyimpan bobot terbaik tiap seed. **LANJUT** menyimpan bobot terakhir. Kirim semua ZIP jika hasil dan bobot perlu disusun kembali di Google Drive. Jangan gabungkan versi yang berbeda.
- **Penting**. Batas waktu diperiksa antar-epoch dan antarpekerjaan. Evaluasi yang sudah dimulai harus selesai atau diulang. Kaggle dapat menghentikan sesi sebelum file tersimpan. Saat itu hanya output yang masih tersedia yang bisa dipulihkan. Lanjutkan hanya dari checkpoint milik Anda sendiri. Pelatihan yang dilanjutkan pada GPU lain dapat menghasilkan angka berbeda.

Satuan Macro-F1 dan AP dalam CSV memakai skala 0–1. Kelas utama adalah 0–17 dengan 21 keluaran aktif. LABEL mempertahankan kepercayaan YOLO dan mengganti kelas. ROI memakai keputusan penuh pengklasifikasi. MIX memakai 45% skor YOLO dan 55% peluang ROI. Tiga pengklasifikasi dirata-ratakan dahulu untuk setiap detektor. Hasil tiap fold dilaporkan terpisah."""


def build(portable):
    cells = []

    def cell(name, body, code=False, hidden=False):
        data = {
            "id": name,
            "cell_type": "code" if code else "markdown",
            "source": body.strip().splitlines(keepends=True),
            "metadata": {},
        }
        if code:
            compile(body, name, "exec")
            data.update(execution_count=None, outputs=[])
        if hidden:
            data["metadata"] = {"jupyter": {"source_hidden": True}, "collapsed": True}
        cells.append(data)

    cell("panduan", INTRO)
    cell("pengaturan", CONFIG, True)
    cell(
        "lingkungan",
        "## Siapkan lingkungan\n\nBiarkan sel selanjutnya apa adanya. Dependensi memakai GPU dari Kaggle.",
    )
    cell("dependensi", ENV, True)
    if portable:
        raw = ARCHIVE.read_bytes()
        if hashlib.sha256(raw).hexdigest() != HASH:
            raise ValueError("Pin mismatch")
        packed = "\n".join(
            textwrap.wrap(base64.b64encode(zlib.compress(raw, 9)).decode(), 118)
        )
        loader = (
            'import base64, zlib\n# Paket kode terkompresi dari source_files.json. Jangan diedit.\npayload=zlib.decompress(base64.b64decode("""\n'
            + packed
            + '\n"""))\n'
        )
    else:
        loader = f'import requests\nresponse = requests.get("{URL}",timeout=90)\nresponse.raise_for_status()\npayload=response.content\n'
    cell(
        "sumber",
        loader + INSTALL.replace("@HASH", HASH).replace("@SHORT", HASH[:12]),
        True,
        portable,
    )
    cell(
        "jalankan",
        "## Jalankan fold\n\nUntuk sesi pertama biarkan RESUME bernilai False. Mode CHECK hanya memeriksa lingkungan dan data.",
    )
    cell("proses", RUN, True)
    cell(
        "unduh",
        "## Periksa hasil\n\nTunggu sampai versi selesai sebelum mengunduh arsip dari Output.",
    )
    cell("ringkasan", VERIFY, True)
    cell("bantuan", END)
    return {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {"name": "python"},
            "accelerator": "GPU",
        },
        "cells": cells,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--portable", action="store_true")
    p.add_argument(
        "--output", type=Path, default=ROOT / "notebooks/Auliya_ABC_Kaggle.ipynb"
    )
    args = p.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(build(args.portable), indent=1, ensure_ascii=False) + "\n"
    )
    print(args.output.name, args.output.stat().st_size)
