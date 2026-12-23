# Pemeriksaan tambahan berdasarkan ukuran objek acuan

Analisis eksploratif 24 Desember 2026. Hasil langsung 640 dan 1280 serta median gabungan telah diketahui sebelum pemeriksaan ini. Pada Grup A, jumlah benar V1 turun 69 sedangkan V2 naik 79. Median sisi terpanjang pada skala 640 untuk 18 kelas utama adalah 43,68 piksel di V1 dan 28,80 piksel di V2. Komposisi kelas dapat memengaruhi perbandingan tersebut.

1. Pakai kotak acuan, tanpa memilih pasangan berdasarkan hasil deteksi. Untuk kelas sebenarnya c, tentukan m(c) dari median panjang sisi terpanjang pada 640 di data latih B+C. Hitung rasio r antara panjang objek acuan pada 640 dan m(c).
2. Bandingkan nilai mutlak log₂(r) dengan nilai mutlak log₂(2r). Panjang nominal pada 1280 lebih dekat jika r kurang dari 1/√2. Kesamaan dipisahkan. Ini batas geometri langsung dari faktor dua, tanpa optimasi pada objek uji. Abaikan pembulatan subpiksel saat memperkirakan panjang nominal.
3. Tampilkan B+C, B, C, A, V1 dan V2 secara terpisah, termasuk ukuran strata, jumlah benar dan terlewat, perubahan berpasangan dan per kelas. Hitung selisih proporsi benar 1280 dikurangi 640, termasuk seluruh objek terlewat pada penyebut, lalu bandingkan kedua strata dalam kelas yang hadir di keduanya dengan bobot sama per kelas. Laporkan jumlah kelas yang mendukung setiap arah.
4. Periksa status kotak pada skor minimum kandidat 0,001 dan ambang operasi 0,25 dengan IoU 0,50. Jangan memilih ambang baru. Pertahankan hasil ROI 640 sebagai pembanding pada objek yang sama.

Analisis memakai anotasi kelas dan kotak yang tidak tersedia pada inferensi nyata. Hasil tidak dapat dipakai sebagai aturan memilih resolusi untuk tiap objek. Perbedaan antarfoto, kelompok pengambilan, kelas, konteks dan respons filter belum dikendalikan secara eksperimental.
