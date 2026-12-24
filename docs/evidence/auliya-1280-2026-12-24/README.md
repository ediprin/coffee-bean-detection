# Kontrol resolusi inferensi YOLO26s-Seg pada Fold A

Protokol dikunci pada [82a3701](https://github.com/ediprin/coffee-bean-detection/commit/82a370184ebea56fa5b01ac007cfe87c3f1ccb0e). Keluaran 1280 memakai bobot T1_HAAR hasil pelatihan yang sama dengan acuan 640, filter ISO, NMS lintas kelas dan 21 kelas aktif. Perubahan resolusi pada inferensi tidak mengukur pelatihan pada 1280.

## Kesimpulan untuk rancangan tesis

**Pertahankan klasifikasi ulang per objek sebagai kandidat metode utama.** Gunakan YOLO26s-Seg untuk memperoleh kotak dan mask, lalu klasifikasikan potongan RGB dari foto asli memakai ConvNeXt-Tiny ROI v2. Pada Grup A, penggantian label saja memberi tambahan jawaban benar yang tidak tersedia pada label teratas YOLO di kedua resolusi. Keuntungan bersih terhadap pemilihan ideal dua label hampir seluruhnya berasal dari V1. Pada validasi B+C, fusi memberi angka lebih tinggi daripada keputusan ROI penuh.

Haar dan MASK2 tetap dipakai dalam detektor acuan. Studi ini tidak memisahkan kontribusi masing-masing. [Pengujian 52 ciri kontras lokal](../auliya-roi-local-2026-12-24/README.md) belum memenuhi kriteria manfaat konsisten. Keduanya perlu dibedakan dari filter frekuensi-angular. Untuk pengujian berikutnya, kunci aturan skor sebelum memakai kelompok baru. Ulangi dengan beberapa seed detektor dan pembanding yang dilatih khusus pada resolusi tinggi.

## Seberapa jauh memilih salah satu label YOLO bisa membantu?

Pada [pemeriksaan eksploratif](CHOICE_CHECK.md) ini, pemilih ideal mengetahui label acuan dan mengambil jawaban benar bila salah satu dari dua label YOLO yang sudah dipasangkan benar. Ia hanya memberi batas untuk pemilihan dari dua jawaban itu. Ia tidak dapat dijalankan pada foto baru dan tidak membatasi AP, Macro-F1, gabungan probabilitas multiskala atau model lain.

### Kotak dan skor 640 tetap

Analisis utama di bawah membatasi himpunan pada anotasi yang memiliki pasangan kotak di **kedua resolusi**. Saat menguji ROI, hanya label diganti. Kotak, mask, skor kepercayaan, ambang dan pasangan anotasi milik detektor 640 dipertahankan. Angka kolom fusi dan ROI merupakan rerata tiga seed pengklasifikasi. Nilai dalam tabel adalah jumlah benar, bukan Macro-F1.

| Kelompok | Objek bersama | YOLO 640 | YOLO 1280 | Salah satu benar | Fusi 45/55 | ROI penuh | ROI dikurangi pemilih ideal |
|---|---:|---:|---:|---:|---:|---:|---:|
| B+C | 275 | 247 | 100 | 250 | 258,00 | 251,00 | +1,00 |
| A | 991 | 345 | 385 | 551 | 575,33 | 629,33 | +78,33 |
| A, bagian V1 | 599 | 264 | 226 | 353 | 402,67 | 431,00 | +78,00 |
| A, bagian V2 | 392 | 81 | 159 | 198 | 172,67 | 198,33 | +0,33 |

Pada A, 179 anotasi benar pada kedua resolusi, 166 hanya benar pada 640 dan 206 hanya benar pada 1280. Jadi ada 551 anotasi benar pada setidaknya satu resolusi dan **440 salah pada keduanya**. Dari 440 ini, ROI memperbaiki rata-rata 218, termasuk 168 objek yang konsisten diperbaiki ketiga seed. Namun ROI juga kehilangan rata-rata 139,67 dari 551 jawaban yang bisa diperoleh pemilih ideal. Selisih bersih mencapai +78,33 objek atau +7,90 poin persentase proporsi benar, dengan rentang deskriptif 95% +4,46 hingga +11,31. Jumlah benar ROI per seed adalah 635, 618 dan 635.

Di V2, ROI memperbaiki 71,33 objek di luar pilihan dua label dan kehilangan 71,00 lainnya. Kedekatan angka keseluruhan tidak berarti kedua aturan mengatasi kasus yang sama. Di B+C, selisih ROI terhadap pemilih ideal hanya +0,36 poin dengan rentang −3,73 hingga +4,31. Untuk fusi di B+C, selisihnya +2,91 poin dengan rentang −0,17 hingga +6,31. Rentang menggunakan 5.000 pembobotan berpasangan menurut blok B+C atau foto A.

Pada tiga kelas cacat lokal yang mempunyai pasangan bersama di A, pemilih ideal mencakup 84 dari 165 objek dan ROI rata-rata 112,33. Di B+C, hasilnya 55 dari 61 untuk pemilih ideal dan 53,67 untuk ROI. Keuntungan pada cacat lokal belum seragam lintas kelompok.

### Seluruh objek, termasuk yang terlewat

Pada seluruh 1.160 objek A, pemilih ideal mencakup 593. Dengan skor YOLO tetap, ROI memberi rata-rata 713,67. Ketika skor ROI juga dipakai untuk ambang dan pemeringkatan, rata-ratanya 727. Pada 302 objek B+C, hasilnya masing-masing 273, 274 dan 274. Hasil seluruh objek mencakup perubahan ketersediaan pasangan sehingga interpretasinya berbeda dari kontrol pada objek bersama.

[Ringkasan dan rentang](results/choice/summary.csv) · [Per kelompok dan kelas](results/choice/detail.csv) · [Per objek](results/choice/objects.csv) · [Rekonstruksi dari probabilitas kandidat](verification/choice.txt)

Pada tabel keluaran, all mencakup seluruh objek kelas utama dan common membatasi pada pasangan bersama. Akhiran FIX berarti skor detektor 640 tetap. Kolom mean_added dan mean_lost menghitung perpindahan relatif terhadap pemilih ideal. Kode 21 menandai objek tanpa pasangan. Seluruh pengujian ini memakai satu seed detektor dan kelompok A yang sudah pernah diperiksa. Desain tidak membedakan kontribusi resolusi potongan, kapasitas encoder kedua dan pelatihan khusus kopi.

## Grup A dan perbandingan dengan validasi B+C

**Menaikkan resolusi inferensi saja belum menyamai klasifikasi ulang per objek.** Pada Grup A, 1280 memperbaiki 212 objek dan kehilangan 202 objek yang semula benar. Pada B+C terdapat tiga perbaikan dan 173 kehilangan. Jumlah bersih menyembunyikan perubahan besar pada objek yang berbeda.

Pengukuran Grup A mencakup 1.351 foto, 1.352 anotasi dan 1.160 objek dari 18 kelas utama. Kotak dipasangkan tanpa memandang kelas pada IoU 0,50 dan skor minimal 0,25. Baris fusi memakai 45% skor YOLO dan 55% peluang ConvNeXt-Tiny ROI v2. Pada baris ROI, kandidat berskor minimal 0,05 memakai peluang ROI sepenuhnya. Keduanya memakai potongan dari RGB asli dan satu detektor 640. Metrik dan jumlah objek adalah rerata tiga seed pengklasifikasi.

| Aturan | Benar / 1.160 | Salah kelas | Terlewat | Macro-F1 | Mask mAP50–95 |
|---|---:|---:|---:|---:|---:|
| YOLO 640 | 381 | 744 | 35 | 30,07% | 17,95% |
| YOLO 1280 | 391 | 628 | 141 | 34,28% | 21,54% |
| 640 dan fusi | 660 | 474 | 26 | 55,76% | 42,70% |
| 640 dan ROI | 727 | 419 | 14 | 61,27% | 46,11% |

Selisih Macro-F1 1280 terhadap 640 langsung adalah +4,21 poin dengan rentang deskriptif 95% +0,72 hingga +7,50 melalui 5.000 pembobotan berpasangan menurut foto. Selisih terhadap fusi mencapai −21,48 poin dan terhadap ROI −26,99 poin. Pada 991 objek utama yang sama-sama memiliki pasangan, jumlah benar naik dari 345 ke 385. Ada 206 perubahan salah menjadi benar dan 166 perubahan benar menjadi salah. Enam objek tanpa pasangan menjadi benar dan 36 yang semula benar kehilangan pasangan.

Pada skor minimum kandidat 0,001, kedua resolusi menemukan 1.156 objek utama yang sama. Ketika skor operasi 0,25 diterapkan, 31 dari 1.156 objek kehilangan pasangan pada 640 dan 137 pada 1280. Jumlah prediksi tanpa pasangan untuk seluruh 21 kelas naik dari 10 ke 98. AP mask saat seluruh kelas dilebur berubah dari 83,10% menjadi 83,81%. Kualitas kandidat tanpa kelas, jumlah benar pada skor operasi dan mAP per kelas mengukur bagian sistem yang berbeda.

| Bagian Grup A | Objek | Benar 640 | Benar 1280 | Perubahan | Benar ROI 640 |
|---|---:|---:|---:|---:|---:|
| V1 | 727 | 298 | 229 | −69 | 514 |
| V2 | 433 | 83 | 162 | +79 | 213 |
| Tiga cacat lokal | 194 | 57 | 56 | −1 | 127,67 |
| Dua jenis lubang | 129 | 35 | 33 | −2 | 69 |
| Biji normal | 63 | 0 | 3 | +3 | 13 |

V1 dan V2 membagi seluruh Grup A. Tiga baris selanjutnya adalah irisan kelas dan tidak boleh dijumlahkan. Untuk biji berlubang satu, jumlah benar turun dari 27 ke 12. Untuk biji berlubang lebih dari satu, jumlah benar naik dari 8 ke 21. Selisih Macro-F1 tiga cacat lokal hanya +0,05 poin, dengan rentang −8,84 hingga +8,55.

[Semua metrik](results/group_a/means.csv) · [Perubahan berpasangan](results/group_a/paired.csv) · [Per kelompok](results/group_a/groups.csv) · [Kontras](results/group_a/contrasts.csv) · [Per kelas](results/group_a/classes.csv) · [Per objek](results/group_a/objects.csv)

### Mengapa V1 dan V2 perlu dipisahkan

Dari 696 perubahan label pada 991 objek bersama, 619 atau 88,94% mengarah ke kelas dengan median ukuran latih yang lebih besar. Rentang deskriptifnya 86,60–91,10%. Pola ini juga terlihat pada V1 (331/378) dan V2 (288/318). Perubahan ke kategori lebih besar terjadi baik pada perbaikan maupun kesalahan baru. Di dalam keluarga ukuran yang sama, 76 dari 90 prediksi kulit kopi dan 42 dari 101 prediksi kulit tanduk bergeser ke ukuran lebih besar. Sebanyak 35 dan 27 prediksi masing-masing keluar dari keluarga tersebut. [Arah perubahan](results/scale_a/directions.csv) · [Kategori kulit](results/scale_a/husk_sizes.csv)

[Pemeriksaan setelah melihat hasil](SCALE_CHECK.md) membandingkan panjang sisi terpanjang kotak setiap objek dengan median latih untuk kelas sebenarnya pada skala 640. Gunakan jarak absolut dalam skala logaritmik. Ukuran nominal objek pada 1280 dua kali ukuran pada 640. Jika ukuran 640 kurang dari 1/√2 kali median latih, ukuran pada 1280 lebih dekat.

| Ukuran yang lebih dekat ke median latih | Objek A | Benar 640 | Benar 1280 | Perubahan | Benar ROI 640 |
|---|---:|---:|---:|---:|---:|
| 1280 | 314 | 50 | 121 | +71 | 141,67 |
| 640 | 846 | 331 | 270 | −61 | 585,33 |

Panjang median pada skala 640 adalah 43,68 piksel untuk V1 dan 28,80 untuk V2. Sebanyak 311 dari 314 objek yang lebih dekat pada 1280 berasal dari V2. Dalam 14 dari 18 kelas, perubahan proporsi benar lebih menguntungkan strata yang mendekati ukuran latih pada 1280. Dengan bobot sama per kelas, selisih perubahan antara kedua strata adalah 26,12 poin. Di V2 saja selisih menyusut menjadi 4,23 poin pada 15 kelas bersama. V1 hanya punya tiga objek dalam strata yang mendekati ukuran latih pada 1280, sedangkan B+C hanya empat.

Ukuran tampak berhubungan dengan arah hasil, tetapi hampir berimpit dengan variasi pengambilan foto. Analisis menggunakan anotasi kelas dan kotak asli sehingga tidak bisa langsung diterapkan untuk memilih resolusi saat inferensi. [Ringkasan](results/strata/summary.csv) · [Kelas bersama](results/strata/shared_classes.csv) · [Per kelas](results/strata/per_class.csv) · [Rasio per objek](results/strata/ratios.csv)

### Batas kesimpulan

Grup A sudah diperiksa sebelumnya. Seluruh hasil bersifat eksploratif. Belum ada pelatihan ulang detektor pada 1280, YOLO26l maupun pengulangan seed detektor. Manfaat tambahan kontras lokal diuji terpisah pada [ROI terlatih](../auliya-roi-local-2026-12-24/README.md). Pengaruh distribusi skor, perubahan skala visual, transformasi ISO dan rasterisasi mask tidak terpisah pada pembesaran inferensi ini.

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

[Pemeriksaan dua kelompok](verification/both.txt) berhasil mereproduksi seluruh 26 berkas utama dan memeriksa kembali seluruh 1.351 arsip per foto. Sesudah penghentian sementara pada foto ke-504, proses dilanjutkan dengan mengecek ulang sumber, kelas, urutan dan posisi kotak. Empat belas segmen data [dipulihkan dari GitHub](verification/github.jsonl) dan dibandingkan dengan cache lokal. Semua berkas per foto identik. [Hasil tes](verification/tests.txt) menyertakan versi perangkat lunak. Cek seluruh sidik dan ulangi dari direktori baru.

```bash
(cd "$D" && sha256sum -c SHA256SUMS)
REF=outputs/auliya-hmr/Replikasi_Geometri_ROI
python tools/hmr_res1280_verify.py "$REF/inputs" "$D" outputs/replay_all
python tools/hmr_res1280_strata.py "$REF/inputs" outputs/replay_all outputs/check_strata
python tools/hmr_res1280_choice.py "$REF" outputs/replay_all outputs/check_choice
python tools/hmr_res1280_choice_verify.py "$REF" "$D"
python -m pytest -q tests/test_hmr*.py
```
