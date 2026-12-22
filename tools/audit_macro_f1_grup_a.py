"""Audit historis Auliya sebelum perbaikan ROI. Python 3.9+, tanpa dependensi.
Jalankan python audit_macro_f1_grup_a.py /lokasi/coffee-bean-detection
Gunakan commit 3296fd4b7741790a06b2f078566b6f5270117b87.
https://github.com/ediprin/coffee-bean-detection/tree/3296fd4b7741790a06b2f078566b6f5270117b87/docs/evidence/auliya-group-a-oneshot-v1/run_lin55_v1

Pencocokan bawaan repo memakai IoU kotak >= 0,50, skor >= 0,25 dan
mengabaikan kelas saat memasangkan. Satu prediksi salah kelas berpengaruh
pada FP kelas prediksi dan FN kelas acuan. Gunakan seluruh 1.352 anotasi
untuk menghitung hitungan per kelas. Rata-rata makro hanya atas 18 kelas
utama agar prediksi keliru dari tiga kelas tambahan tetap dihitung sebagai FP.
Arsip menyimpan jumlah prediksi tanpa pasangan tetapi tidak menyimpan kelasnya.
Rentang ini mencakup semua kemungkinan alokasi FP yang belum diketahui.
Ini bukan interval kepercayaan atau AP. Rerata seed memakai satu detektor.
"""
from pathlib import Path
from collections import Counter
from statistics import mean
import csv, sys

def read(path):
    with path.open(encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))

def bounds(classes, gt, pred, tp, missing):
    # F1_c = 2 TP_c / (GT_c + pred_matched_c + FP_tak_terpasang_c)
    # dp[k] adalah jumlah F1 minimum bila k FP dibagi antarkelas sejauh ini.
    # Maksimum dicapai bila semua FP dialokasikan di luar 18 kelas.
    dp = [0.] + [float('inf')] * missing
    for c in classes:
        scores = [2*tp[c]/(gt[c]+pred[c]+i) for i in range(missing+1)]
        dp = [min(dp[k-i]+scores[i] for i in range(k+1)) for k in range(missing+1)]
    return 100*dp[-1]/len(classes), 100*dp[0]/len(classes)

def main(root):
    folder = root / "docs/evidence/auliya-group-a-oneshot-v1/run_lin55_v1"
    metrics = {r["condition"]:r for r in read(folder / "group_a_metrics.csv")}
    results = []
    for tag in ["STAGE1_TOP1"]+[f"V2_SEED{i}_LIN55" for i in range(3)]:
        rows = read(folder / f"{tag}_instances.csv")
        primary = [r for r in rows if r["primary18"]=="True"]
        classes = sorted({int(r["class_id"]) for r in primary})
        assert (len(rows),len(primary),len(classes)) == (1352,1160,18)
        assert len({(r['image'],r['gt_index']) for r in rows})==len(rows)
        gt, pred, tp = Counter(), Counter(), Counter()
        for row in rows:
            c=int(row["class_id"])
            gt[c]+=1
            if row["matched"]=="True":
                p=int(float(row["pred_class"]))
                pred[p]+=1
                if p==c: tp[c]+=1
                assert (p==c)==(row["correct_class"]=="True")
        assert len(gt)==21
        unmatched = int(float(metrics[tag]["unmatched_predictions"]))
        matched = sum(r["matched"]=="True" for r in primary)
        correct = sum(tp[c] for c in classes)
        assert correct==int(float(metrics[tag]["correct_all"]))
        low, high = bounds(classes, gt, pred, tp, unmatched)
        results.append((low,high))
        print(f"{tag} | cocok18 {matched}, salah kelas {matched-correct}, luput {1160-matched}, benar {correct} | FP tanpa pasangan semua kelas {unmatched} | Macro-F1(18) {low:.5f}–{high:.5f}%")
    low, high = map(mean,zip(*results[1:]))
    print(f"Rerata LIN55 {low:.5f}–{high:.5f}% | selisih {low-results[0][1]:.5f} hingga {high-results[0][0]:.5f} poin")
if __name__=="__main__":
    main(Path(sys.argv[1]) if len(sys.argv)>1 else Path.cwd())
