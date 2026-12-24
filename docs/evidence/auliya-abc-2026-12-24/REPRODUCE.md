# Replikasi dari akar repositori

Gunakan direktori keluaran kosong. Contoh untuk Bash. Pengujian CPU menggunakan Python 3.12.16, PyTorch 2.10.0+cpu, torchvision 0.25.0+cpu, Ultralytics 8.4.210, NumPy 2.2.6, pandas 2.2.3, scikit-learn 1.8.0, OpenCV 4.12.0.88, Pillow 13.0.0 dan PyYAML 6.0.3. Instal dependensi proyek dan gunakan build PyTorch yang sesuai dengan perangkat. Aktifkan pemeriksaan Python tanpa opsi -O. Jalur dengan gambar lengkap, arsip sumber dan model lama hanya diperlukan untuk tahap tertentu. Jangan masukkan foto, arsip asli atau jalur pribadi ke Git.

## Memeriksa hasil tersimpan tanpa foto atau GPU

```bash
set -euo pipefail
export PYTHONPATH="$PWD/src:$PWD/tools"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
D=docs/evidence/auliya-abc-2026-12-24
RUN=$(mktemp -d)
sha256sum -c "$D/SHA256SUMS"
python tools/hmr_abc_verify.py "$D" "$RUN/check.json" --refit
python tools/hmr_abc_eval.py "$D/audit" "$D/features" "$D/fit" "$RUN/scored"
diff "$D/results/decision.json" "$RUN/scored/decision.json"
python -m pytest -q tests/test_hmr*.py
```

Opsi `--refit` melatih ulang seluruh kepala linear dari fitur yang disimpan dan memeriksa kesamaan persis parameter dan riwayat pelatihan. Perbedaan perangkat atau versi pustaka dapat mengubah hasil numerik. Tanpa opsi itu skrip menghitung ulang F1 dengan scikit-learn dan memeriksa prediksi deteksi serta rerata metrik per kelas. Untuk menjalankan pelatihan sendiri gunakan perintah berikut.

```bash
python tools/hmr_abc_fit.py "$D/audit" "$D/features" "$RUN/fit" --folds A B C
python tools/hmr_abc_eval.py "$D/audit" "$D/features" "$RUN/fit" "$RUN/independent"
```

## Referensi dan pengulangan pemeriksaan deteksi

Pulihkan arsip geometry dari cabang ini. Jika sebelumnya sudah dipulihkan, pergunakan lokasi hasil ekstraksi yang sama. Tahap ini memakai proposal serta keluaran referensi yang telah tersedia. Setiap masukan diperiksa sidiknya.

```bash
python docs/evidence/auliya-hmr-2026-12-23/restore.py geometry --extract
REF=outputs/auliya-hmr/Replikasi_Geometri_ROI/inputs
python tools/hmr_abc_detector_eval.py "$D" "$REF" "$RUN/detector"
python tools/hmr_abc_weights.py "$D" "$REF" "$RUN/weights.csv"
python tools/hmr_abc_errors.py "$D" "$RUN/directions.csv"
python tools/hmr_abc_blocks.py "$REF" "$RUN/flagged.csv"
```

Skrip `hmr_abc_proposals.py "$REF" "$CACHE_ROOT" "$RUN/proposals"` dapat mengekstrak ulang fitur dari kandidat YOLO saat direktori cache_group_a milik `hmr_cross_full.py` tersedia di CACHE_ROOT. Ini memerlukan foto dan bobot asli saat membentuk cache. Hasil ekstraksi yang digunakan tersedia di [proposals](proposals/). Skor acuan dalam [verification/replay.csv](verification/replay.csv) menggunakan opsi `--reference-only`.

## Pengulangan dari citra asli

Isi META dengan jalur arsip metadata dan SRC dengan direktori yang memuat train, valid dan test. Nama asal dan sidik berkas ada di [catatan sumber](source/README.md). Dua argumen SRC dapat diganti dengan direktori sumber B+C lalu A yang terpisah. Bobot ImageNet diperiksa berdasarkan SHA-256. Gunakan cache Torch yang sudah berisi bobot tersebut atau izinkan pengunduhan resmi torchvision.

```bash
python tools/hmr_abc_author.py "$META" "$RUN/author"
python tools/hmr_abc_audit.py "$META" "$REF" "$SRC" "$SRC" "$RUN/audit"
python tools/hmr_abc_blocks.py "$REF" "$RUN/audit/bc_flagged.csv"
diff "$D/audit/contract.json" "$RUN/audit/contract.json"
python tools/hmr_abc_features.py "$D/audit" "$SRC" "$SRC" "$RUN/features" --threads 4
python tools/hmr_abc_fit.py "$D/audit" "$RUN/features" "$RUN/from_pixels"
python tools/hmr_abc_eval.py "$D/audit" "$RUN/features" "$RUN/from_pixels" "$RUN/from_pixels_results"
```

## Konfirmasi deteksi lintas kelompok

Status saat laporan ini dibuat adalah pemeriksaan data dan konfigurasi di CPU. Blok pelatihan dan inferensi GPU berikut belum dijalankan. `preflight` hanya membuka direktori pengembangan. Tahap `score` memeriksa sidik bobot, fold serta seed dan membuka data uji untuk fold tersebut setelah semua model yang dibutuhkan tersedia. Jangan memakai ulang direktori komponen dari eksperimen lain. Titik awal YOLO adalah bobot resmi YOLO26s-Seg yang sidiknya tercantum di [seed_audit.json](../auliya-1280-2026-12-24/seed_audit.json). Isi PRETRAINED dengan lokasi berkas itu.

```bash
python tools/hmr_abc_prepare.py "$D/audit" "$SRC" "$SRC" "$RUN/data" --partitions development holdout
job=(python tools/hmr_abc_gpu.py "$D/audit" "$RUN/data" "$RUN/gpu")
"${job[@]}" preflight
for f in A B C
do
  for s in 0 1 2
  do
    "${job[@]}" detector --fold "$f" --seed "$s" --pretrained "$PRETRAINED" --device 0
    "${job[@]}" roi --fold "$f" --seed "$s" --device 0
  done
  for s in 0 1 2
  do
    "${job[@]}" score --fold "$f" --seed "$s" --device 0
  done
done
```

Satu eksekusi `score` membandingkan satu detektor dengan tiga seed ROI v2 pada kandidat yang sama. Setiap fold memuat sembilan pasangan. Skor dasar YOLO dihitung sekali untuk setiap seed detektor. Kolom seed pada tabel deteksi menandai seed pengklasifikasi, dengan −1 untuk YOLO langsung. Kolom detector_seed terpisah. LABEL mempertahankan skor YOLO dan mengganti label dengan kelas teratas ROI. ROI menggunakan seluruh peluang ROI. MIX menggabungkan 45% skor YOLO dan 55% peluang ROI. Kebijakan tersebut berlaku pada kandidat berskor awal setidaknya 0,05. Nilai AP dihitung dari kandidat detektor mulai 0,001. Perhitungan jumlah benar dan Macro-F1 memakai ambang 0,25 dan IoU kotak 0,50.

## Cara membaca tabel klasifikasi

- `mode` adalah perlakuan saat latihan dan `view` adalah tampilan pada evaluasi. Uji utama memakai role test dan view NATIVE.
- `object_id` adalah nomor baris mulai nol pada [objects.csv.gz](audit/objects.csv.gz). Prediksi 0–20 mengikuti urutan [contract.json](audit/contract.json). Nilai 21 pada hasil deteksi menandai objek yang tidak mendapat pasangan.
- `official` mengikuti daftar asli. `restricted` menilai ulang prediksi official sesudah empat foto ditandai dan dikeluarkan dari penilaian terkait. `purged` juga menghapusnya sebelum pelatihan. Tabel prediksi cukup menyimpan official dan purged karena restricted merupakan subset official.
- `macro18` dan `macro_f1` adalah rerata F1 kelas 0–17. Kolom local merangkum 0, 1 dan 2, holes merangkum 0 dan 1 dan normal adalah kelas 10. Angka F1 dan AP dalam CSV memakai skala 0 sampai 1. Akhiran pp menandai perubahan dalam poin persentase. Gain dan loss pada tabel klasifikasi menghitung peralihan salah menjadi benar dan sebaliknya pada kelas utama. Sebagian jumlah merupakan rerata tiga seed.
