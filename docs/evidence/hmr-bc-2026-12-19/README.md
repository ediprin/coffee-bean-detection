# Reproduksi studi B dan C

Gunakan Python 3.12 pada Linux. Paket audit memuat salinan sumber yang diperlukan, bobot 36 CNN diagnostik dan tabel per objek. Model YOLO historis, ConvNeXt-Tiny dan foto asli penuh tidak disertakan. Folder results pada paket berisi hasil lengkap. Folder trained menyimpan bobot CNN. Jangan memasukkan direktori data mentah atau bobot ke Git.

## Membaca bukti

- detector_mean.csv berisi hasil B→C dengan detektor. roi_mean.csv memakai ROI anotasi B→C dan C→B. Nama file tanpa akhiran mean berisi angka per seed.
- Pada tag BC_raw_lowraw_s0, BC berarti latih B dan evaluasi C, raw berarti pelatihan tanpa peredaman dari citra asli, lowraw adalah masukan evaluasi dari sumber 640 tanpa peredaman, dan s0 berarti seed nol.
- Kode orig dan low memakai peredaman, raw dan lowraw meniadakannya. Kode visual mengganti geometri dengan nol. Kode intrinsic memakai bentuk dari mask. Keduanya memakai peredaman serta sumber asli.
- Kode top1 berarti NMS eksternal lintas kelas. standard memakai NMS eksternal per kelas. end2end memakai nms=False. Awalan fixed_ hanya mengubah kelas dengan skor dan kandidat detektor dipertahankan. Sistem tanpa awalan fixed_ memperbarui kelas dan skor melalui LIN55.
- Kolom macro_f1, mask18 dan correct_rate memakai rentang 0–1. Berkas paired.csv menyajikan selisih dalam poin persentase. Matriks NPZ berisi baris label GT dan kolom prediksi dengan ID 21 sebagai indeks tanpa pasangan. Data stats berbentuk foto × 3 × 18, dengan urutan benar, jumlah prediksi dan jumlah GT.
- appearance_strata.csv berisi hasil berdasarkan kemiripan objek. whole_image_subset.csv mengeluarkan seluruh foto dengan objek bertanda. Macro-F1 disembunyikan saat tidak seluruh kelas terwakili. pairs_shown.csv menghubungkan contoh dengan roi_inventory.csv.
- data B.csv dan C.csv berisi nomor objek menurut urutan anotasi. Pada detection_pairs.csv urutan mengikuti validator YOLO. Gunakan assignment.csv untuk menghubungkan label dan keluaran Fold A. Pengaitan berdasarkan nomor urut mentah saja tidak sah.

## Mengulang perhitungan dari paket

Perangkat lunak utama yang dipakai ialah PyTorch 2.10.0 CPU, torchvision 0.25.0, Ultralytics 8.4.210, NumPy, SciPy, pandas, Pillow, OpenCV, Matplotlib dan PyYAML. Untuk tes tambahkan pytest. Jalankan dari akar arsip ZIP.

```bash
export PYTHONPATH="$PWD/src:$PWD/tools"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
sha256sum -c --quiet SHA256SUMS.txt
python tools/hmr_bc_stats.py results
python tools/hmr_bc_summary.py results
python -m pytest -q tests/test_hmr_bc.py tests/test_hmr_study.py
```

## Mengulang deteksi dan pelatihan

Tetapkan WORK sebagai direktori kerja baru dengan path absolut. Tempatkan auliya-robusta-sni-frequency-colab-v1.zip sebagai pilot.zip di WORK. Buat subdirektori bc di sana. Salin berkas validation_result.json dari folder provenance di paket dan bobot last.pt dari eksperimen auliya-robusta-sni-frequency-v1/RGB/weights ke WORK/bc. Identitas sumber diperiksa saat persiapan dan deteksi. Simpan versi Ultralytics lama di lokasi terpisah jika ingin memeriksa catatan historis.

```bash
python tools/hmr_bc_prepare.py "$WORK" stage
python tools/hmr_bc_prepare.py "$WORK" crops
python tools/hmr_bc_prepare.py "$WORK" detect
python tools/hmr_bc_prepare.py "$WORK" control
python tools/hmr_bc_prepare.py "$WORK" end2end
python tools/hmr_bc_proposals.py "$WORK/bc"
python tools/hmr_bc_train.py "$WORK/bc" --prepare --jobs 5
python tools/hmr_bc_eval.py "$WORK/bc"
python tools/hmr_bc_stats.py "$WORK/bc/results"
python tools/hmr_bc_similarity.py "$WORK/bc"
python tools/hmr_bc_fig.py "$WORK/bc"
```

Sebagai alternatif pelatihan, salin folder trained dari paket ke WORK/bc sebelum hmr_bc_train.py. Model yang cocok akan dikenali. Skrip memeriksa hash kode pelatihan dan tabel sumber. Jika versi library mengubah penulisan CSV, gunakan tabel B.csv dan C.csv dari folder provenance setelah memverifikasi keanggotaan dan urutan anotasi.

```bash
python -m pip install --no-deps --target "$WORK/u96" ultralytics==8.4.96
PYTHONPATH="$WORK/u96:$PYTHONPATH" python tools/hmr_bc_native.py "$WORK/bc"
```

## Mengulang kontrol tambahan Fold A

Diperlukan hasil evaluasi sebelumnya untuk sistem hm_iso di WORK/cache dan WORK/scores serta tiga bobot ROI V2. Ikuti protokol dalam HMR_Validasi_Fold_A.md sebelum langkah ini. Langkah pembandingan kemiripan mengasumsikan inventaris validasi yang identik dengan eksperimen awal.

```bash
python tools/hmr_fixed_a.py "$WORK"
python tools/hmr_bc_overlap.py "$WORK"
python tools/hmr_bc_summary.py "$WORK/bc/results"
```
