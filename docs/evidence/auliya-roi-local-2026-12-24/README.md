# Kontras lokal pada ConvNeXt-Tiny yang sudah dilatih untuk kopi

**Klasifikasi ulang pada tingkat objek tetap layak dipertahankan. Tambahan 52 ciri kontras belum memenuhi syarat manfaat konsisten yang ditetapkan sebelumnya.** Pada pengujian utama, penurunan Macro-F1 di B+C disertai kenaikan kecil di Grup A. Rerata jumlah benar turun pada keduanya. [Protokol sebelum pelatihan](https://github.com/ediprin/coffee-bean-detection/commit/206942ffab5b371a5e0afbe7c632a5a65e6751a1) menyatakan bahwa kedua ukuran harus membaik pada kedua kelompok dan semua seed harus searah pada Macro-F1.

## Apa yang berubah

Satu YOLO26s-Seg T1_HAAR memakai MASK2 dan inferensi ISO pada 640. Model menghasilkan kotak dan mask. Untuk kandidat berskor minimal 0,05, ConvNeXt-Tiny ROI v2 menerima potongan RGB 224 × 224 dari foto asli dengan peredaman latar. Encoder, geometri dan kepala asli dibekukan. Hanya matriks 52 × 21 tanpa bias yang dilatih untuk mengoreksi logit ROI lewat perkalian fitur dengan bobot. Nilai awal seluruh koreksi adalah nol.

Ciri dasar mengukur kontras antara pusat dan lingkungan di empat radius. Varian lengkap menambah statistik sebaran dan arah. Perlakuan acak mempertahankan satu baris ciri utuh sambil memutus kaitannya dengan objek. Standardisasi memakai statistik 2.130 objek latih B+C saja. Semua kondisi memakai kandidat dan piksel yang sama. Pengulangan mencakup tiga seed pengklasifikasi dan hanya satu seed detektor.

## Hasil utama dengan 45% skor YOLO dan 55% peluang ROI

| Kelompok | Tambahan | Macro-F1 | Rerata benar | Mask mAP50–95 | F1 dua kelas lubang |
|---|---|---:|---:|---:|---:|
| B+C | Tanpa tambahan | 91,94% | 281,00 / 302 | 87,58% | 87,38% |
| B+C | 17 ciri dasar | 91,82% | 281,00 / 302 | 87,53% | 88,19% |
| B+C | 52 ciri lengkap | 91,76% | 280,67 / 302 | 87,40% | 87,38% |
| B+C | 52 ciri acak | 91,87% | 280,67 / 302 | 87,48% | 86,96% |
| A | Tanpa tambahan | 55,76% | 660,00 / 1.160 | 42,70% | 51,92% |
| A | 17 ciri dasar | 56,31% | 664,00 / 1.160 | 43,01% | 52,67% |
| A | 52 ciri lengkap | 55,91% | 659,33 / 1.160 | 42,92% | 51,68% |
| A | 52 ciri acak | 55,54% | 656,00 / 1.160 | 42,55% | 51,73% |

Semua 21 kelas aktif. Ukuran utama mencakup kelas 0–17, dengan objek terlewat dan prediksi tambahan diperhitungkan. Nilai pecahan pada jumlah objek adalah rerata tiga seed. Selisih dihitung sebelum pembulatan. Rentang di bawah berasal dari 5.000 pembobotan eksponensial berpasangan pada 71 blok untuk B+C dan 1.351 foto untuk A.

- B+C mengalami perubahan Macro-F1 −0,19 poin dengan rentang deskriptif 95% −0,82 hingga +0,32. Perubahan jumlah benar per seed adalah +1, 0 dan −2.
- Grup A mengalami perubahan Macro-F1 +0,15 poin dengan rentang −0,43 hingga +0,73. Perubahan jumlah benar adalah −7, 0 dan +5. Rata-rata 14 keputusan diperbaiki dan 14,67 keputusan benar menjadi salah.
- Pada A, 17 ciri dasar memberi +0,55 poin dan empat tambahan benar. Pada B+C angkanya −0,13 poin tanpa tambahan benar. Menambah 35 ciri lain di atas 17 ciri dasar tidak menaikkan Macro-F1 di satu pun dari enam perbandingan seed dan kelompok. Perbedaan ini mencakup berbagai statistik. Efek filter frekuensi-angular pada masukan YOLO belum terisolasi.

## Ketika keputusan kelas berasal dari ROI

Dalam perbandingan sekunder, kandidat yang memenuhi ambang memakai peluang ROI sepenuhnya. Di A, penambahan 52 ciri pada kepala asli mengubah Macro-F1 dari 61,27% menjadi 61,89%, selisih +0,61 poin dengan rentang +0,07 hingga +1,17. Jumlah benar naik dari 727 menjadi 732,67. Per seed terdapat tambahan 8, 6 dan 3. Jumlah benar pada tiga kelas cacat lokal tetap secara rata-rata. F1 dua kelas lubang naik 0,12 poin, rentangnya −1,12 hingga +1,11. F1 biji normal turun 0,74 poin.

Di B+C, kenaikan sebesar 0,09 poin dengan rentang −0,79 hingga +1,08 disertai jumlah benar tetap 274. Hanya satu seed meningkatkan Macro-F1. Pada kepala yang dilatih ulang bersama matriks koreksi, efek 52 ciri terhadap Macro-F1 dengan peluang ROI penuh menjadi −0,02 poin pada masing-masing kelompok.

Bukti kenaikan pada A bergantung pada aturan skor dan kepala yang dipakai. Memilih konfigurasi terbaik setelah melihat Grup A akan membuat evaluasi terlalu optimistis. Grup A sudah diperiksa dalam studi sebelumnya. Rentang deskriptif ini tidak mencakup variasi pelatihan ulang detektor atau koreksi untuk banyak perbandingan. Kontribusi utama yang paling kuat saat ini adalah klasifikasi ulang objek dari foto asli, dengan aturan skor yang masih memerlukan uji pada kelompok independen.

## Bukti dan replikasi

| Hasil | Validasi B+C | Grup A |
|---|---|---|
| Rerata | [means.csv](results/bc_iso/means.csv) | [means.csv](results/group_a/means.csv) |
| Per seed | [seeds.csv](results/bc_iso/seeds.csv) | [seeds.csv](results/group_a/seeds.csv) |
| Perbandingan | [contrasts.csv](results/bc_iso/contrasts.csv) | [contrasts.csv](results/group_a/contrasts.csv) |
| Pertukaran benar dan salah | [changes.csv](results/bc_iso/changes.csv) | [changes.csv](results/group_a/changes.csv) |
| Per objek | [objects.csv](results/bc_iso/objects.csv) | [objects.csv](results/group_a/objects.csv) |
| Per kelas | [classes.csv](results/bc_iso/classes.csv) | [classes.csv](results/group_a/classes.csv) |

Berkas masukan hanya berisi angka, nama kolom dan sidik potongan. Kode 21 pada keputusan per objek berarti tidak ada pasangan kotak. Direktori fit memuat [parameter dan catatan setiap epoch](fit/). Pemeriksaan otomatis menghitung ulang jumlah benar, perubahan berpasangan, Macro-F1 dan agregasi AP dari tabel per kelas untuk 96 kondisi pada dua kelompok. Penghitungan AP dari kandidat lengkap dilakukan oleh skrip evaluasi.

Gunakan Python 3.12 dan dependensi requirements.txt dari [paket geometry](../auliya-hmr-2026-12-23/README.md). Jalankan dari akar repositori. Lewati pemulihan jika paket telah tersedia. Replikasi dari fitur tersimpan tidak membutuhkan foto asli atau GPU. Gunakan direktori keluaran baru.

```bash
set -e
python docs/evidence/auliya-hmr-2026-12-23/restore.py geometry --extract
export PYTHONPATH="$PWD/src:$PWD/tools"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
REF=outputs/auliya-hmr/Replikasi_Geometri_ROI
L=docs/evidence/auliya-roi-local-2026-12-24
OUT=outputs/roi_local
(cd "$L" && sha256sum -c SHA256SUMS)
python tools/hmr_roi_local_fit.py "$REF" "$L/inputs" "$OUT/fit"
for split in bc_iso group_a
do
  python tools/hmr_roi_local_eval.py "$REF" "$L/inputs" "$OUT/fit" "$OUT/$split" "$split"
done
python -m pytest -q tests/test_hmr_roi_local.py tests/test_hmr_roi_local_results.py
```

Untuk mengevaluasi bobot terbitan tanpa melatih ulang, ganti argumen ketiga hmr_roi_local_eval.py menjadi "$L/fit". Skrip hmr_roi_local_extract.py hanya diperlukan untuk membuat ulang fitur dari cache potongan yang memerlukan akses ke data sumber. Baca [protokol lengkap](PROTOCOL.md) dan [hasil geometri terdahulu](../../AULIYA_GEOMETRI_HASIL_2026-12-23.md).
