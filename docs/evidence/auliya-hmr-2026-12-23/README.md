# Eksperimen deteksi cacat biji kopi Auliya

**Arsip 23–24 Desember 2026** · YOLO26-Seg, klasifikasi per objek dan generalisasi antarkelompok.

[Laporan ConvNeXt](ConvNeXt_Cacat_Kopi_BC.pdf) · [Audit biji berlubang](Audit_Lubang_BC.pdf) · [Tabel transfer](convnext/transfer_summary.csv) · [Notebook GPU](HMR_Auliya_GPU.ipynb) · [Kepala klasifikasi Ridge](model/)

Kedelapan paket disimpan sesuai isi dan urutan byte ketika dibuat. Catatan tentang status Git di dalam ZIP merujuk pada waktu pembuatan arsip lokal. Untuk status publikasi, lihat riwayat cabang ini.

## Isi penelitian

| Tahap | Bukti yang dapat dibaca langsung | Kunci paket |
| --- | --- | --- |
| Validasi Fold A, koreksi ROI dan audit pasangan | [Laporan](../../HMR_Validasi_Fold_A.md) · [Tabel](../hmr-fold-a-2026-12-19/) · [Contoh visual](Pasangan_Fold_A.png) | `fold-a` |
| Generalisasi antara B dan C | [Laporan](../../HMR_Generalisasi_BC.md) · [Tabel](../hmr-bc-2026-12-19/) | `bc` |
| Kontras lokal dan subkelas biji berlubang | [Metode](../../AULIYA_LOCAL_REPLAY_2026-12-23.md) · [Tabel](local/) | `local` |
| ConvNeXt-Tiny, MLP, ridge dan kontrol urutan arah | [Protokol](../../AULIYA_CONVNEXT_PROTOCOL_2026-12-23.md) · [Replikasi](../../AULIYA_CONVNEXT_REPLAY_2026-12-23.md) · [Tabel](convnext/) | `convnext` |
| Ablasi kontras lokal dan resolusi pada B+C | [Laporan](Ablasi_Kontras_Resolusi_BC.pdf) · [Tabel](ablasi/) | `ablasi` |
| Haar dan MASK2 pada Fold A | [Laporan](Uji_Haar_MASK2_Fold_A.pdf) · [Tabel](fold-a-haar/) | `fold-a-haar` |
| Uji silang ROI v2 dan evaluasi Grup A | [Laporan](Uji_Silang_ROI_v2.pdf) · [Tabel](cross/) | `cross` |
| Geometri, resolusi dan fusi skor kelas | [Laporan](Geometri_dan_Fusi_ROI.pdf) · [Tabel](geometry/) | `geometry` |

[Skrip Python](../../../tools/) dan [pengujian](../../../tests/) mengikuti urutan delapan tahap. [Audit historis Grup A](../../../tools/audit_macro_f1_grup_a.py) memakai keluaran lama sebelum koreksi ROI. Hasilnya harus dibedakan dari eksperimen pengembangan B dan C.

## Memulihkan paket

Jalankan perintah berikut dari akar repositori dengan Python 3.10 atau lebih baru. Pemulihan memakai pustaka standar. Pengulangan eksperimen memakai Python 3.12 dan dependensi yang dijelaskan di README setiap paket.

```bash
python docs/evidence/auliya-hmr-2026-12-23/restore.py --verify-only
python docs/evidence/auliya-hmr-2026-12-23/restore.py all --extract
```

Perintah kedua membuat delapan ZIP dan delapan folder di `outputs/auliya-hmr/`. Gunakan `geometry` sebagai pengganti `all` untuk memulihkan studi terbaru saja. Hilangkan `--extract` jika hanya memerlukan ZIP. Untuk pengulangan ekstraksi, pilih direktori baru dengan `--out`.

[Manifest](archives/manifest.json) mencatat ukuran dan SHA-256 setiap bagian serta setiap arsip lengkap. Enam ZIP disimpan sebagai bagian berurutan hingga 10 MiB. Skrip memeriksa seluruh bagian, ZIP gabungan dan daftar SHA-256 berkas di dalam ZIP. Jangan membuka potongan 001 secara terpisah. Bukti yang ditampilkan di luar arsip juga dapat diperiksa melalui `sha256sum -c SHA256SUMS.txt` dari direktori ini.

## Deteksi dan klasifikasi ulang pada Fold A

[Tabel per aturan](geometry/fusion_means.csv) · [Per kelas](geometry/by_class.csv) · [Uji geometri](geometry/total_flips.csv) · [Batas klaim](../../AULIYA_GEOMETRI_HASIL_2026-12-23.md)

Pada satu checkpoint YOLO26s-Seg T1_HAAR, Macro-F1 kelompok A untuk 18 kelas mencapai 30,07% pada detektor langsung, 55,76% dengan fusi dan 61,27% ketika skor kelas ditentukan oleh ROI. Pada validasi B+C, angkanya 88,70%, 91,94% dan 89,63%. Tiga seed mengulang pengklasifikasi. Grup A sudah dipakai dalam audit eksploratif. Periksa kedua jenis lubang secara terpisah.

## Hasil B ke C dengan skor YOLO tetap

Pada 420 foto C, titik operasi memakai skor minimal 0,25 dan IoU kotak minimal 0,50. Macro-F1 dan Mask mAP50–95 merangkum kelas 0–17. Tabel mempertahankan kelas satu lubang dan lebih dari satu lubang secara terpisah. Semua baris memakai kandidat YOLO26n-Seg RGB yang sama.

| Klasifikasi | Macro-F1 | Mask mAP50–95 | Label benar dari 1.086 | Subkelas benar dari 129 |
| --- | ---: | ---: | ---: | ---: |
| YOLO setelah NMS lintas kelas | 30,54% | 17,66% | 322 | 8 |
| Extra Trees dengan ciri lengkap, rerata tiga seed | 61,90% | 45,04% | 647,33 | 38 |
| ConvNeXt dan ridge | 60,88% | 45,73% | 631 | 16 |
| ConvNeXt dan ridge dengan statistik tanpa urutan arah | 64,13% | 48,48% | 658 | 29 |
| ConvNeXt dan ridge dengan ciri lengkap | 65,61% | 49,90% | 673 | 36 |

Dua baris pertama berasal dari [hasil lokal](local/means.csv) dengan tugas `fixed_BC`. Tiga baris lainnya memakai [hasil ConvNeXt](convnext/transfer_summary.csv) dengan tugas `fixed`, kepala `ridge` dan varian `S`, `S_U`, serta `S_GID`. Lihat juga [pengacakan arah](convnext/order30_summary.csv), [analisis ambang](convnext/thresholds.csv) dan [validasi silang dengan lokasi anotasi](convnext/cv_summary.csv).

**Batas interpretasi.** B dan C telah dipakai dalam pengembangan. Satu seed detektor dipakai untuk transfer ini. Ridge diprioritaskan setelah melihat hasil. Efek urutan arah masih sensitif terhadap pengulangan pola visual. Hasil transfer ini tidak menetapkan keunggulan atas YOLO26s-Seg Fold A atau atas detektor berukuran lebih besar.

## Sumber dan ruang lingkup

- [Commit dasar](https://github.com/ediprin/coffee-bean-detection/commit/3296fd4b7741790a06b2f078566b6f5270117b87) dari cabang `codex/fix-auliya-roi-grid`.
- [Protokol pilot](protocol_BC.md) dan [evaluasi detektor historis](result_BC.md) memuat sumber data Auliya dan peran setiap kelompok. Foto contoh dan ilustrasi berasal dari data pengembangan Auliya. Rujuk [rekaman sumber](https://zenodo.org/records/24346584) dan [ekspor terkait](https://universe.roboflow.com/yudha-workspace/primer-robusta_sni_dataset-pwzyy/dataset/2) untuk atribusi serta ketentuan penggunaan.
- Bobot klasifikator yang dihasilkan dalam studi, fitur, prediksi per objek, perintah uji dan patch berada di paket masing-masing. Berkas [ridge_B.npz](model/ridge_B.npz) dan [ridge_B.json](model/ridge_B.json) dipakai berpasangan dengan [skrip inferensi](../../../tools/hmr_convnext_predict.py).
- Dataset mentah penuh, checkpoint YOLO historis di Drive dan bobot dasar ImageNet berada di luar delapan paket. Ekstraksi ulang dari foto memerlukan sumber yang disebut dalam protokol. Replikasi dari fitur tersimpan dapat berjalan tanpa mengunduh bobot dasar. [Metadata encoder](model/encoder.json) mencantumkan URL bobot dan SHA-256.
