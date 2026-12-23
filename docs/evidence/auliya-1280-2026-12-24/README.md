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
