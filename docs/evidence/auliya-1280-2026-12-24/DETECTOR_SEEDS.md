# Pengulangan pelatihan detektor Fold A

[Audit checkpoint acuan](seed_audit.json) mengenali T1_HAAR dengan seed 0. Hasil pelatihan memuat jadwal awal 80 epoch dengan penghentian dini, masukan 640, mask_ratio 2 dan multi_scale 0,0. Augmentasi skala tetap ada (scale 0,2). Haar digunakan dalam model. Transformasi eksternal ISO digunakan saat evaluasi resolusi yang dibahas di sini. Pelatihan acuan menggunakan kebijakan eksternal NONE.

Audit memeriksa identitas checkpoint sebelum memuatnya, kontrak train dan validasi resmi, 676 foto latih, 119 foto validasi serta seluruh kolom jadwal. Audit tidak membuka foto Grup A. Tidak ada pelatihan seed 1 atau 2 dalam laporan ini. Tiga seed ROI sebelumnya mempertahankan satu detektor. Variasi antardetektor belum diukur.

## Replikasi

Gunakan direktori hasil persiapan Fold A resmi, bobot pralatih YOLO26s-Seg dan checkpoint HAAR_MASK2 historis dengan sidik yang tertera di JSON. Parameter T1 menunjuk checkpoint acuan yang dilatih dengan seed 0. Gunakan direktori keluaran baru. Gunakan versi Ultralytics di JSON dan PyTorch yang sesuai dengan perangkat.

```bash
export PYTHONPATH="$PWD/src:$PWD/tools"
python tools/hmr_detector_seeds.py "$FOLD_A" "$T1" audit audit_seed0.json
```

Untuk pelatihan di CUDA, jalankan tiap seed di proses terpisah. Skrip menguji transformasi dan mereproduksi tiga kondisi checkpoint lama sebelum melatih ulang T1_HAAR dengan bobot awal resmi. Verifikasi pascapelatihan mencocokkan seed dan argumen checkpoint. Pemeriksaan pada CPU meliputi audit dan pengujian otomatis. Eksekusi pelatihan di GPU belum diverifikasi.

```bash
set -e
for seed in 1 2
do
  python tools/hmr_detector_seeds.py "$FOLD_A" "$T1" fit --seed "$seed" --device 0 \
    --pretrained "$PRETRAINED" --bridge "$HAAR_MASK2" \
    --output "$TRAIN_OUTPUT" --work "$TRAIN_WORK"
done
```

Validasi internal pelatihan memakai kebijakan NONE. Untuk perbandingan akhir, ulangi inferensi ISO yang sama pada setiap checkpoint, ekstraksi ROI dari prediksi masing-masing dan evaluasi berpasangan. Laporkan semua seed. Jangan memilih seed dengan melihat Grup A. Perbandingan dengan YOLO26l atau pelatihan pada 1280 masih merupakan eksperimen terpisah.
