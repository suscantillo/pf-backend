"""
run_all_estimators.py
=====================
Ejecuta todos los estimadores sobre los parámetros NIST de CROSS y
imprime la tabla de resultados completa.

USO:
  1. Clona el repo:
       git clone https://github.com/yzhuye/CROSS_Estimator
       cd CROSS_Estimator/backend

  2. Corre este script desde dentro de CROSS_Estimator/backend:
       python3 run_all_estimators.py

REQUISITOS:
  pip install scipy  (solo si no está instalado)
"""

import sys
import time

# Agregar el backend al path
sys.path.insert(0, ".")

from app.estimator.cross_estimator import (
    estimate_stern,
    estimate_bjmm,
    estimate_groebner,
    estimate_collision_search,
)

# ── Parámetros NIST ──────────────────────────────────────────────────────────

NIST_RSDP = [
    # (n,   k,   categoria, umbral_nist)
    (127,  76,  1, 143),
    (187, 111,  3, 207),
    (251, 150,  5, 272),
]

NIST_RSDPG = [
    # (n,  k,  m,  categoria, umbral_nist)
    ( 55, 36, 25, 1, 143),
    ( 79, 48, 40, 3, 207),
    (106, 64, 55, 5, 272),
]

# ── Helpers de formato ───────────────────────────────────────────────────────

SEP  = "─" * 75
SEP2 = "═" * 75

def status(bits, threshold):
    margin = bits - threshold
    if bits is None:
        return "  ERROR"
    if margin >= 0:
        return f"  ✓ +{margin:.0f} bits sobre umbral"
    else:
        return f"  ✗ {margin:.0f} bits BAJO umbral"

# ── Correr estimadores ───────────────────────────────────────────────────────

print()
print(SEP2)
print("  ESTIMADOR CROSS — RESULTADOS COMPLETOS")
print(SEP2)

# ── Stern ────────────────────────────────────────────────────────────────────
print()
print("STERN / DUMER  (R-SDP, Teorema 9)")
print(SEP)
print(f"  {'Nivel':<10} {'n':>5} {'k':>5} {'ell*':>6} {'Tiempo':>12} {'Memoria':>12} {'Umbral':>8}  Estado")
print(SEP)
stern_results = {}
for n, k, cat, thr in NIST_RSDP:
    t0 = time.time()
    r  = estimate_stern(n, k)
    dt = time.time() - t0
    opt = r["optimal"]
    T, M, ell = opt["time"], opt["memory"], opt["ell"]
    stern_results[cat] = T
    print(f"  Cat-{cat} NIST-{'I'*cat:<3} {n:>5} {k:>5} {ell:>6} {'2^'+str(T):>12} {'2^'+str(M):>12} {'≥'+str(thr):>8}{status(T, thr)}  [{dt:.1f}s]")

# ── BJMM ─────────────────────────────────────────────────────────────────────
print()
print("BJMM  (R-SDP, representaciones)")
print(SEP)
print(f"  {'Nivel':<10} {'n':>5} {'k':>5} {'ell*':>6} {'Tiempo':>12} {'Memoria':>12} {'Umbral':>8}  Estado")
print(SEP)
for n, k, cat, thr in NIST_RSDP:
    t0 = time.time()
    r  = estimate_bjmm(n, k)
    dt = time.time() - t0
    opt = r["optimal"]
    T, M, ell = opt["time"], opt["memory"], opt["ell"]
    print(f"  Cat-{cat} NIST-{'I'*cat:<3} {n:>5} {k:>5} {ell:>6} {'2^'+str(T):>12} {'2^'+str(M):>12} {'≥'+str(thr):>8}{status(T, thr)}  [{dt:.1f}s]")

# ── Gröbner ───────────────────────────────────────────────────────────────────
print()
print("GRÖBNER / F5  (R-SDP, algebraico)")
print(SEP)
print(f"  {'Nivel':<10} {'n':>5} {'k':>5} {'d_reg':>6} {'Tiempo':>12} {'Memoria':>12} {'Umbral':>8}  Estado")
print(SEP)
for n, k, cat, thr in NIST_RSDP:
    r   = estimate_groebner(n, k)
    opt = r["optimal"]
    T, M, dr = opt["time"], opt["memory"], opt["d_reg"]
    print(f"  Cat-{cat} NIST-{'I'*cat:<3} {n:>5} {k:>5} {dr:>6} {'2^'+str(T):>12} {'2^'+str(M):>12} {'≥'+str(thr):>8}{status(T, thr)}")

# ── CollisionSearch ───────────────────────────────────────────────────────────
print()
print("SUBMATRIX STERN/DUMER  (R-SDP(G), Teorema 15)")
print(SEP)
print(f"  {'Nivel':<10} {'n':>5} {'k':>5} {'m':>4} {'ja,da,jb,db':<16} {'Tiempo':>12} {'Memoria':>12} {'Umbral':>8}  Estado")
print(SEP)
for n, k, m, cat, thr in NIST_RSDPG:
    t0  = time.time()
    r   = estimate_collision_search(n, k, m)
    dt  = time.time() - t0
    opt = r["optimal"]
    T, M = opt["time"], opt["memory"]
    params_str = f"({opt['ja']},{opt['da']},{opt['jb']},{opt['db']})"
    print(f"  Cat-{cat} NIST-{'I'*cat:<3} {n:>5} {k:>5} {m:>4} {params_str:<16} {'2^'+str(T):>12} {'2^'+str(M):>12} {'≥'+str(thr):>8}{status(T, thr)}  [{dt:.1f}s]")

# ── Resumen comparativo ───────────────────────────────────────────────────────
print()
print(SEP2)
print("  RESUMEN: ATAQUE MÁS EFICIENTE POR NIVEL (menor tiempo = más amenazante)")
print(SEP2)
print()

attacks_rsdp  = {"Stern": {}, "BJMM": {}, "Gröbner": {}}
attacks_rsdpg = {"CollisionSearch": {}}

# Re-correr silencioso para el resumen
for n, k, cat, thr in NIST_RSDP:
    attacks_rsdp["Stern"][cat]   = estimate_stern(n, k)["optimal"]["time"]
    attacks_rsdp["BJMM"][cat]    = estimate_bjmm(n, k)["optimal"]["time"]
    attacks_rsdp["Gröbner"][cat] = estimate_groebner(n, k)["optimal"]["time"]

for n, k, m, cat, thr in NIST_RSDPG:
    attacks_rsdpg["CollisionSearch"][cat] = estimate_collision_search(n, k, m)["optimal"]["time"]

thresholds = {1: 143, 3: 207, 5: 272}

print("  R-SDP:")
print(f"  {'Ataque':<20} {'Cat-I':>8} {'Cat-III':>8} {'Cat-V':>8}")
print("  " + "─"*46)
for name, vals in attacks_rsdp.items():
    row = f"  {name:<20}"
    for cat in [1, 3, 5]:
        v = vals.get(cat)
        marker = "←" if v == min(a.get(cat, 9999) for a in attacks_rsdp.values()) else " "
        row += f"  {('2^'+str(v)):>7}{marker}"
    print(row)

print()
print("  R-SDP(G):")
print(f"  {'Ataque':<20} {'Cat-I':>8} {'Cat-III':>8} {'Cat-V':>8}")
print("  " + "─"*46)
for name, vals in attacks_rsdpg.items():
    row = f"  {name:<20}"
    for cat in [1, 3, 5]:
        v = vals.get(cat)
        row += f"  {('2^'+str(v)):>8}"
    print(row)

print()
print("  Nota: ← indica el ataque con MENOR complejidad (más amenazante para R-SDP).")
print()
print(SEP2)