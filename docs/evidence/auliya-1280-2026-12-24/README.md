# Kontrol resolusi inferensi YOLO26s-Seg pada Fold A

Protokol dikunci pada [82a3701](https://github.com/ediprin/coffee-bean-detection/commit/82a370184ebea56fa5b01ac007cfe87c3f1ccb0e). Keluaran 1280 memakai bobot T1_HAAR hasil pelatihan yang sama dengan acuan 640, filter ISO, NMS lintas kelas dan 21 kelas aktif. Perubahan resolusi pada inferensi tidak mengukur pelatihan pada 1280.

## Validasi B+C

Pemeriksaan awal 119 foto dan 376 anotasi, 302 di kelas utama. Hasil langsung 1280 adalah 100 benar, Macro-F1 36,48% dan mask mAP50–95 30,99% pada 18 kelas utama. Sebanyak 92 foto dari 23 batch penuh dipulihkan setelah jeda dengan mencocokkan berkas sumber, urutan, ukuran masukan, identitas kelas dan kotak anotasi. Seluruh foto lain diproses menggunakan konfigurasi yang sama. Nilai AP mask dari hitung ulang matriks IoU cocok dengan validator. Waktu pemrosesan parsial tidak digunakan sebagai pengukuran biaya.

Seluruh prediksi dan IoU per foto disimpan di [inputs/bc_iso](inputs/bc_iso/). Sidik ada di [inputs/bc_iso.sha256](inputs/bc_iso.sha256).

### Diagnosis pada objek yang sama

| Aturan | Benar / 302 | Salah kelas | Terlewat | Macro-F1 | Mask mAP50–95 |
|---|---:|---:|---:|---:|---:|
| YOLO 640 | 270 | 30 | 2 | 88,70% | 83,62% |
| YOLO 1280 | 100 | 175 | 27 | 36,48% | 30,99% |
| 640 dan fusi | 281 | 19 | 2 | 91,94% | 87,58% |
| 640 dan ROI | 274 | 26 | 2 | 89,63% | 85,76% |

Pada 275 objek dengan pasangan kotak di kedua resolusi, jumlah yang benar turun dari 247 menjadi 100. Dari objek yang sebelumnya benar, 150 berganti menjadi label salah dan 23 kehilangan pasangan. Tiga label salah menjadi benar. Pada 21 kelas, prediksi tanpa pasangan naik dari 3 menjadi 40. AP mask ketika kelas dilebur turun dari 93,49% menjadi 89,58%. Perbedaan definisi membuat angka ini hanya dapat dibandingkan antarkondisi dengan kelas dilebur.

Selisih Macro-F1 langsung adalah −52,22 poin dengan rentang deskriptif 95% −56,80 hingga −46,35 dari 5.000 pembobotan eksponensial berpasangan pada 71 blok. Penurunan jumlah benar terlihat di B maupun C. Perubahan ukuran masukan pada model yang sudah dilatih turut mengubah skala objek terhadap filter dan fitur. Penyebab spesifik penurunan belum diisolasi.

[Semua metrik](results/bc_iso/means.csv) · [Perubahan berpasangan](results/bc_iso/paired.csv) · [Per kelompok](results/bc_iso/groups.csv) · [Kontras](results/bc_iso/contrasts.csv) · [Per kelas](results/bc_iso/classes.csv) · [Per objek](results/bc_iso/objects.csv)

## Menjalankan evaluasi ulang

Gunakan Python 3.12 dan dependensi paket geometry. Dari akar repositori, pulihkan [paket acuan](../auliya-hmr-2026-12-23/README.md) ke direktori baru. Kode perbandingan tidak memerlukan foto atau checkpoint. Nilai 21 pada kolom label menandakan tidak ada pasangan. Baca hasil B+C dan Grup A secara terpisah.

```bash
python docs/evidence/auliya-hmr-2026-12-23/restore.py geometry --extract
export PYTHONPATH="$PWD/src:$PWD/tools"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
D=docs/evidence/auliya-1280-2026-12-24
python tools/hmr_res1280_eval.py outputs/auliya-hmr/Replikasi_Geometri_ROI/inputs "$D/inputs" bc_iso outputs/check_bc_iso
```

## Pemulihan proses Grup A

Setiap arsip di checkpoints menyimpan segmen prediksi 1280 berdasarkan urutan loader, indeks awal inklusif dan indeks akhir eksklusif. Arsip tidak memuat citra. Cakupan berbeda-beda menurut orientasi dan kelas sepanjang proses. Jangan menginterpretasikan potongan ini sebagai sampel acak atau sebagai angka pengujian final.

```bash
D=docs/evidence/auliya-1280-2026-12-24
python tools/hmr_res1280_checkpoint.py "$D/inputs/order_group_a.csv" "$D/checkpoints" restore --out outputs/resume_a
```

Perintah di atas merekonstruksi dan memeriksa semua berkas dari indeks nol secara berurutan. Jika jumlah foto kurang dari 1.351, gunakan jumlah terverifikasi sebagai N. Lanjutkan dengan sumber foto, checkpoint dan manifest asli melalui skrip berikut. Jangan menjalankan perintah lanjutan jika seluruh foto sudah tersedia.

```bash
python tools/hmr_res1280_capture.py "$GROUP_A_DIR" "$T1" outputs/auliya-hmr/Replikasi_Geometri_ROI/inputs/split.csv group_a outputs/continued --resume-from outputs/resume_a --count "$N" --reuse-masks
```

Setiap segmen lengkap dan hasil analisis baru disimpan melalui commit lalu diverifikasi pada cabang riset GitHub. Perubahan urutan berkas, kelas atau kotak membatalkan proses pemulihan.

## Perubahan label dan ukuran tipikal kelas

Pemeriksaan [eksploratif](../../AULIYA_SKALA_OBJEK_2026-12-24.md) ini memakai median panjang sisi terpanjang kotak pada 2.130 anotasi latih B+C. Angka tersebut adalah ukuran dalam piksel pada skala 640. Dari 275 objek yang dipasangkan di kedua resolusi, 167 berubah label. Sebanyak 149 dari 167 perubahan (89,22%) mengarah ke kelas dengan median ukuran lebih besar pada data latih. Rentang pembobotan blok 95% adalah 81,63–94,57%. Arahnya sama di B (58/66) dan C (91/101). Pada 150 prediksi benar yang berubah menjadi salah, 136 beralih ke kelas yang cenderung lebih besar.

Pada 52 objek kulit kopi yang mempunyai pasangan di kedua resolusi, hanya 29 tetap diprediksi sebagai kulit kopi pada keduanya. Sebanyak 21 dari 29 bergeser ke kategori lebih besar dan delapan tetap. Sebanyak 23 keluar dari keluarga kulit kopi. Untuk kulit tanduk, 40 dari 48 tetap dalam keluarga, tujuh bergeser naik dan 33 tetap. Ini bukti deskriptif tentang pergeseran label. Kausalitas, daya tahan lintas seed detektor dan performa setelah pelatihan resolusi tinggi belum ditentukan.

[Tabel arah](results/scale_bc/directions.csv) · [Median latih](results/scale_bc/train_sizes.csv) · [Kategori kulit](results/scale_bc/husk_sizes.csv) · [Transisi per objek](results/scale_bc/object_shifts.csv)

```bash
python tools/hmr_res1280_scale.py outputs/auliya-hmr/Replikasi_Geometri_ROI/inputs/train.csv "$D/results/bc_iso/objects.csv" outputs/check_scale_bc
```

## Pemeriksaan replikasi dan seed

[Audit seed detektor](DETECTOR_SEEDS.md) memeriksa satu checkpoint T1_HAAR. Dua seed detektor tambahan masih memerlukan pelatihan. Gunakan perintah berikut setelah memulihkan paket geometry ke folder kosong seperti di atas. Untuk setiap kelompok, pemeriksa mengulang evaluasi dan diagnosis skala dari keluaran model. Ia membandingkan delapan berkas evaluasi dan lima berkas diagnosis dengan hasil terbitan. Toleransi absolut dan relatif tabel CSV adalah 10⁻⁶. Matriks dan tipe datanya harus identik. Pengulangan ini menguji perhitungan metrik dari prediksi yang disimpan, tanpa melatih model atau memproses foto lagi.

```bash
python tools/hmr_res1280_verify.py outputs/auliya-hmr/Replikasi_Geometri_ROI/inputs "$D" outputs/replay_bc --splits bc_iso
```

[Catatan verifikasi B+C](verification/bc_iso.txt) mencakup 119 foto, 376 anotasi dan 302 objek utama.
