# Replikasi ablasi kontras dan resolusi pada Auliya B dan C

Baca **Ablasi_Kontras_Resolusi_BC.pdf** dan protokol di docs untuk konteks. Eksperimen menguji kontribusi ciri kontras di luar ciri global dan melihat cabang mana yang menerima manfaat paling konsisten dari foto asli. Kedua grup sudah pernah dianalisis. Grup A tidak dibuka.

## Menjalankan ulang dari fitur

Gunakan direktori hasil ekstraksi ZIP sebagai direktori kerja. Lingkungan acuan memakai Linux dan Python 3.12. Setelah dependensi dipasang, pemulihan dari fitur tersimpan dapat berjalan pada CPU tanpa jaringan dan tanpa foto mentah. Skrip pelatihan memerlukan direktori keluaran baru yang belum ada.

```bash
sha256sum --quiet -c SHA256SUMS.txt
sha256sum -c results/protocol.sha256
python -m venv .env
source .env/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.10.0 torchvision==0.25.0
python -m pip install -r requirements.txt
export PYTHONPATH="$PWD/src:$PWD/tools"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export YOLO_CONFIG_DIR="$PWD/.yolo"
python -m pytest -q tests
python tools/hmr_isolate_replay.py reference inputs results ulang
python tools/hmr_isolate_factorial.py ulang ulang/resolution_effects.csv
diff -u checks/resolution_effects.csv ulang/resolution_effects.csv
```

Skrip replay melatih ulang kepala dari fitur tersimpan. Pemeriksaan numerik mencakup sebelas tabel dan enam arsip prediksi, serta AP tanpa memandang kelas. Pemeriksaan terakhir menghitung ulang efek rata-rata dari delapan kombinasi resolusi. Variasi pustaka numerik atau perangkat dapat memengaruhi hasil. Pada lingkungan acuan, 37 pengujian lulus. Satu peringatan kompatibilitas berasal dari plugin pytest AnyIO.

## Membaca hasil

- results/summary.csv merangkum skor. Pilih task det_BC, head ridge dan subset all untuk 420 foto evaluasi. Angka F1 dan AP berupa proporsi. Kolom berakhiran pp di tabel lain memuat poin persentase. gt_BC dan gt_CB mengukur klasifikasi dengan kotak anotasi. blocked memakai validasi silang tiga lipatan sebanyak lima pembagian pada gabungan B dan C. Pengulangan memakai sampel yang sama.
- results/paired.csv mencatat perubahan berpasangan, selang pembobotan ulang deskriptif per blok dan jumlah pengulangan yang membaik. Selang ini mengondisikan pada prediksi tetap. Pembagian gabungan memakai 325 blok bersama. Transfer menggunakan blok target, 54 untuk C dan 273 untuk B. Satu seed detektor dipertahankan.
- results/changes.csv memisahkan label yang diperbaiki dan label baru yang keliru. results/classes.csv merinci hasil ridge per kelas. results/runs.csv menyimpan skor tiap pengulangan. results/thresholds.csv berisi semua ambang yang diuji. AP mask dihitung memakai pemeringkatan skor, terpisah dari penghitungan benar pada ambang 0,25. Jumlah prediksi tanpa pasangan mencakup semua kelas. Objek yang luput dihitung pada 18 kelas utama.
- results/permutations.csv berisi 30 kontrol negatif. Vektor 52 ciri kontras dipindahkan antarobjek sebagai satu kesatuan. Sumber pelatihan, kotak anotasi target dan kandidat deteksi diacak terpisah. Uji ini berbeda dari pengacakan urutan arah pada studi terdahulu.
- results/det_objects.csv.gz menghubungkan anotasi dengan prediksi. ID 21 menunjukkan sisi yang tidak memiliki pasangan. Kelas 0 adalah lebih dari satu lubang dan kelas 1 adalah satu lubang. Pada evaluasi deteksi, subset without20 mengeluarkan 20 foto yang memuat pola 1109 atau 1112. Keduanya terdapat dalam blok visual 3 di C. Untuk validasi silang, penyaringan dilakukan pada prediksi luar lipatan. Tidak ada pelatihan ulang khusus subset.
- results/leave_block_out.csv, visual_patterns.csv dan hole_breakdown.csv merupakan diagnosis tambahan setelah pemeriksaan hasil utama. Blok dihilangkan satu per satu dari evaluasi. Pengelompokan visual hanya pendekatan terhadap identitas fisik. Recall per pola merata-ratakan recall pada setiap ID pola di kelas terkait tanpa memberi bobot lebih tinggi pada pola dengan banyak objek.

## Arti model

| Kode | Ciri yang dipakai |
| --- | --- |
| S | ConvNeXt-Tiny ImageNet-1K V1 yang dibekukan, 768 dimensi |
| G | Sepuluh ciri ukuran dan bentuk serta 27 statistik warna |
| L | 52 ciri kontras lokal pada radius 5, 9, 15 dan 23 piksel |
| SG, SL, GL, SGL | Kombinasi kelompok yang tercantum dalam kode |
| SG37 | Pembanding sebelumnya, membagi G dengan akar 37 |
| SGI | SG dan 17 ciri kontras dasar |
| SGU | SG dan 37 ciri lokal tanpa urutan arah |
| S_color, SL_color | S atau SL dengan tambahan 27 statistik warna |
| S_shape, SL_shape | S atau SL dengan tambahan sepuluh ciri geometri |
| S640 | S dari foto yang melalui pengecilan 640 |
| res_hhl | Contoh urutan S, G, L dengan S dan G asli, L melalui 640 |

Untuk ridge, kecuali SG37, setiap kolom buatan tetap dibagi akar 89 ketika kelompok lain dihilangkan. Setiap kolom S dibagi akar 768. Skala dipertahankan untuk menghindari perubahan penalti relatif antarkelompok. SG memberi 62,67% dan SG37 memberi 62,43% pada deteksi B ke C. SGL mereproduksi hasil terdahulu sebesar 65,61%. MLP menggunakan standardisasi dan konfigurasi tiga seed terdahulu. Nilai jumlah yang pecahan berasal dari rerata.

## Kontrol resolusi

Huruf h menunjukkan sumber asli dan l menunjukkan foto yang sisi panjangnya diperkecil ke 640 lalu dikembalikan ke ukuran semula dengan interpolasi linear. Kode hhh disimpan sebagai SGL. Setiap potongan akhir berukuran 224 × 224. Kedua versi memakai koordinat objek yang sama. Di checks/resolution_effects.csv, hh_pp sampai ll_pp menyatakan perbedaan h dikurangi l untuk cabang yang diuji, dengan sumber dua cabang lain tetap mengikuti urutan S, G, L setelah cabang terkait dikeluarkan. mean_pp adalah rerata empat selisih tersebut. Keempat pasangan bukan empat pengujian independen. Tidak ada perubahan ukuran masukan saat melatih YOLO.

## Data dan sumber kode

- reference/inputs dan reference/results menyimpan masukan serta hasil acuan yang diperlukan dari [studi terdahulu](https://github.com/ediprin/coffee-bean-detection/tree/9685cc21e606330e7d10cfe5f140b648ff2fd8d9/docs/evidence/auliya-hmr-2026-12-23). inputs menyimpan ciri dan fitur ConvNeXt versi 640. Bobot dasar, foto asli lengkap dan checkpoint detektor historis tidak diperlukan untuk pemulihan dari fitur.
- Untuk ekstraksi ulang dari foto, ikuti petunjuk pembentukan direktori BC pada studi terdahulu. Siapkan berkas B640.csv.gz, C640.csv.gz dan P640.csv.gz melalui hmr_local_features.py dengan tahap gt dan low. Arahkan WORK ke direktori ketiga berkas tersebut. Jalankan `python tools/hmr_isolate_resolution.py "$BC" reference "$WORK" fitur_baru`. Skrip memeriksa kesesuaian potongan asli, koordinat dan sampel ciri, lalu mengekstrak ulang fitur ConvNeXt versi 640. Bandingkan sidik masukan dan fitur pada resolution.json. Pengunduhan bobot standar saat belum tersedia di cache memerlukan jaringan.
- changes.patch berisi kode, pengujian dan dokumentasi tambahan yang dapat diperiksa pada checkout commit acuan dengan `git apply --check changes.patch`. Paket ini sudah mencakup sumber yang dibutuhkan untuk replikasi.
- Acuan resmi mencakup [ConvNeXt-Tiny](https://docs.pytorch.org/vision/0.25/models/generated/torchvision.models.convnext_tiny.html), [regresi ridge](https://scikit-learn.org/stable/modules/generated/sklearn.linear_model.Ridge.html) dan [validasi silang](https://scikit-learn.org/stable/modules/cross_validation.html). Skor penelitian dihitung dari hasil eksperimen yang disertakan.
