"""
Hungarian algoritmasi (Kuhn-Munkres) - saf numpy.

NEDEN VAR?
    Tracker, "hangi track hangi tespitle eslesecek?" sorusunu bir MALIYET
    MATRISI kurup cozerek yanitlar. Bu matrisin toplam maliyeti EN KUCUK olacak
    sekilde eslestirilmesi gerekir.

    Greedy (acgozlu) yontem -- "once en ucuz cifti al, sonra kalanlardan en ucuzu"
    -- yerel karar verir ve global olarak yanlis sonuc uretebilir. Ornek:

            tespit1  tespit2
        A     1.0      2.0
        B     3.0     10.0

    Greedy once (A, tespit1)=1.0'i secer, geriye (B, tespit2)=10.0 kalir -> toplam 11.0
    Optimal ise (A, tespit2)=2.0 + (B, tespit1)=3.0 -> toplam 5.0

    Iki kisi birbirine yaklastiginda ID'lerin takas olmasinin sebebi tam budur.

BU DOSYA scipy YOKSA DEVREYE GIRER.
    scipy.optimize.linear_sum_assignment ile AYNI sonucu dondurur (dogrulanmistir),
    sadece daha yavastir. Tracker once scipy'yi dener, bulamazsa buraya duser.

Yontem: Jonker-Volgenant tarzi, potansiyelli (u, v) en kisa artiran yol.
Karmasiklik O(n^2 * m). Bizim boyutlarimizda (10-20 track) anlik.
"""

import numpy as np


def linear_sum_assignment(cost):
    """
    cost : (n, m) cost matrix
    Donen: (rows, cols) -- rows[k] satiri cols[k] sutununa atanmistir.
           min(n, m) kadar eslestirme dondurur, rows artan sirada.
    """
    cost = np.asarray(cost, dtype=np.float64)
    if cost.size == 0:
        return np.array([], dtype=int), np.array([], dtype=int)

    n, m = cost.shape

    # Algoritma satir sayisi <= sutun sayisi varsayar; degilse devrik al
    transposed = False
    if n > m:
        cost = cost.T
        n, m = m, n
        transposed = True

    INF = float("inf")
    u = np.zeros(n + 1)          # satir potansiyelleri
    v = np.zeros(m + 1)          # sutun potansiyelleri
    p = np.zeros(m + 1, dtype=int)   # p[j] = j sutununa atanmis satir (1-tabanli)
    way = np.zeros(m + 1, dtype=int)  # artiran yolu geri sarmak icin

    for i in range(1, n + 1):
        p[0] = i
        j0 = 0
        minv = np.full(m + 1, INF)
        used = np.zeros(m + 1, dtype=bool)

        # Bir satiri baglayana kadar en kisa artiran yolu buyut
        while True:
            used[j0] = True
            i0 = p[j0]
            delta = INF
            j1 = -1

            for j in range(1, m + 1):
                if used[j]:
                    continue
                cur = cost[i0 - 1, j - 1] - u[i0] - v[j]
                if cur < minv[j]:
                    minv[j] = cur
                    way[j] = j0
                if minv[j] < delta:
                    delta = minv[j]
                    j1 = j

            if j1 == -1:
                break

            # Potansiyelleri kaydir: azaltilmis maliyetler negatif olmasin
            for j in range(m + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta

            j0 = j1
            if p[j0] == 0:
                break

        # Yolu geri sararak atamalari guncelle
        while j0:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1

    rows, cols = [], []
    for j in range(1, m + 1):
        if p[j] > 0:
            rows.append(p[j] - 1)
            cols.append(j - 1)

    rows = np.asarray(rows, dtype=int)
    cols = np.asarray(cols, dtype=int)

    if transposed:
        rows, cols = cols, rows

    order = np.argsort(rows)
    return rows[order], cols[order]


# --------------------------------------------------------------------- test
if __name__ == "__main__":
    rng = np.random.default_rng(0)

    print("Greedy'nin yanildigi klasik ornek:")
    c = np.array([[1.0, 2.0], [3.0, 10.0]])
    r, cc = linear_sum_assignment(c)
    print(f"  atama: {list(zip(r.tolist(), cc.tolist()))}  toplam maliyet = {c[r, cc].sum()}")
    print("  (greedy 11.0 bulurdu, optimal 5.0)\n")

    try:
        from scipy.optimize import linear_sum_assignment as ref
    except ImportError:
        print("scipy yok - karsilastirma atlandi.")
        raise SystemExit(0)

    print("scipy ile karsilastirma (500 rastgele matris):")
    bad = 0
    for k in range(500):
        n = int(rng.integers(1, 9))
        m = int(rng.integers(1, 9))
        c = rng.random((n, m)) * 10
        if rng.random() < 0.3:                      # yasak eslestirmeleri de sina
            c[rng.random(c.shape) < 0.3] = 1e6

        r1, c1 = linear_sum_assignment(c)
        r2, c2 = ref(c)
        if abs(c[r1, c1].sum() - c[r2, c2].sum()) > 1e-6:
            bad += 1
            if bad <= 3:
                print(f"  FARK: bizim={c[r1, c1].sum():.4f} scipy={c[r2, c2].sum():.4f}")

    print(f"  toplam maliyet farki olan matris: {bad} / 500")
    print("  SONUC:", "OK - scipy ile ayni" if bad == 0 else "HATA VAR")
