"""Pipeline completo da PoC: pré-análise -> modelagem -> pós-análise.

Uso:
    python run_poc.py                      # configuração padrão
    python run_poc.py --rm 3 --features lq # modelo mais simples
    python run_poc.py --threshold maxsss --method bootstrap
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from sdm import data, evaluation as ev, preanalysis as pre, replicates as rep
from sdm.model import MaxEntLike


def rank_corr(a: np.ndarray, b: np.ndarray) -> float:
    ra = np.argsort(np.argsort(a))
    rb = np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--n-records", type=int, default=120)
    ap.add_argument("--thin-km", type=float, default=3.0, help="distância mínima entre registros")
    ap.add_argument("--buffer-km", type=float, default=40.0, help="raio da área acessível (M)")
    ap.add_argument("--n-background", type=int, default=5000)
    ap.add_argument("--corr", type=float, default=0.7, help="|r| máximo entre variáveis")
    ap.add_argument("--features", default="lqh", help="classes: l, q, h")
    ap.add_argument("--rm", type=float, default=1.0, help="regularization multiplier")
    ap.add_argument("--method", choices=["auto", "bootstrap", "crossvalidate", "subsample"], default="auto")
    ap.add_argument("--reps", type=int, default=10)
    ap.add_argument("--threshold", choices=["mtp", "p10", "maxsss"], default="p10")
    ap.add_argument("--outdir", default="outputs")
    ap.add_argument("--png", action="store_true", help="salva também as páginas do PDF como PNG")
    args = ap.parse_args()

    # ---------------------------------------------------------------- dados
    land = data.make_landscape(seed=args.seed)
    sp = data.virtual_species(land)
    raw = data.sample_occurrences(land, sp, n_records=args.n_records, seed=args.seed + 1)
    g = land.grid

    # ---------------------------------------------------------- pré-análise
    print("== I. PRÉ-ANÁLISE ==")
    _, ok = pre.extract(land.stack, g, raw)
    occ = raw[ok]
    print(f"registros brutos: {len(raw)} | dentro da área com dados: {len(occ)}")
    occ = pre.remove_duplicates_by_pixel(occ, g)
    print(f"após remover duplicatas por pixel: {len(occ)}")
    n_dedup = len(occ)
    occ = pre.thin_by_distance(occ, args.thin_km, seed=args.seed)
    print(f"após filtro espacial de {args.thin_km} km: {len(occ)}")
    funnel = [("brutos", len(raw)), ("com dados ambientais", int(ok.sum())),
              ("sem duplicata no pixel", n_dedup), (f"após filtro de {args.thin_km:g} km", len(occ))]

    area_m = pre.accessible_area(g, land.valid, occ, args.buffer_km)
    bg = pre.sample_background(g, area_m, args.n_background, seed=args.seed)
    print(f"área acessível (M): {area_m.sum()} pixels de {land.valid.sum()} | background: {len(bg)} pontos")

    X_bg_all, _ = pre.extract(land.stack, g, bg)
    priority = ["bio1_temp_media", "bio12_precip_anual", "bio4_sazonalidade_temp", "elevacao"]
    keep, corr = pre.select_uncorrelated(X_bg_all, land.names, args.corr, priority)
    pca = pre.pca_report(X_bg_all, land.names)
    print("correlação (background):")
    for i, n in enumerate(land.names):
        print(f"  {n:<24}" + " ".join(f"{corr[i, j]:+.2f}" for j in range(len(land.names))))
    print("PCA variância explicada:", " ".join(f"{v:.0%}" for v in pca["explained"]))
    print("variável dominante por eixo:", pca["top_variable_per_pc"])
    print(f"variáveis mantidas (|r| < {args.corr}): {keep}")

    vi = [land.names.index(n) for n in keep]
    stack = land.stack[vi]
    X_occ, _ = pre.extract(stack, g, occ)
    X_bg, _ = pre.extract(stack, g, bg)

    # ----------------------------------------------------------- modelagem
    print("\n== II. MODELAGEM ==")
    method, reps = (rep.suggest_method(len(occ)) if args.method == "auto" else (args.method, args.reps))
    if args.method == "auto":
        reps = max(reps, args.reps) if method != "crossvalidate" else reps
    print(f"replicação: {method} x {reps} | features: {args.features} | rm: {args.rm}")

    valid_flat = land.valid.ravel()
    X_grid = stack.reshape(len(vi), -1).T[valid_flat]
    preds, aucs_test, aucs_train, thr_list, conf_list, n_params, rocs = [], [], [], [], [], [], []
    for train, test in rep.splits(len(occ), method, reps, seed=args.seed):
        m = MaxEntLike(args.features, args.rm).fit(X_occ[train], X_bg)
        s_train, s_test, s_bg = m.predict(X_occ[train]), m.predict(X_occ[test]), m.predict(X_bg)
        aucs_train.append(ev.auc(s_train, s_bg))
        aucs_test.append(ev.auc(s_test, s_bg))
        rocs.append(ev.roc_curve(s_test, s_bg)[:2])
        thr = ev.thresholds(s_train, s_test, s_bg)
        thr_list.append(thr)
        conf_list.append(ev.confusion(s_test, s_bg, thr[args.threshold]))
        n_params.append(m.n_parameters)
        preds.append(m.predict(X_grid))
    preds = np.array(preds)
    print(f"parâmetros não nulos por réplica: {np.mean(n_params):.1f}")

    # ---------------------------------------------------------- pós-análise
    print("\n== III. PÓS-ANÁLISE ==")
    auc_m, auc_sd = float(np.mean(aucs_test)), float(np.std(aucs_test))
    gap = float(np.mean(aucs_train) - auc_m)
    print(f"AUC treino: {np.mean(aucs_train):.3f} | AUC teste: {auc_m:.3f} ± {auc_sd:.3f} -> {ev.metz_class(auc_m)}")
    print(f"diferença treino-teste (indício de overfitting se grande): {gap:+.3f}")
    thr_mean = {k: float(np.mean([t[k] for t in thr_list])) for k in thr_list[0]}
    print("limites de corte médios:", {k: round(v, 3) for k, v in thr_mean.items()})
    keys = ["sensibilidade", "especificidade", "acuracia", "omissao", "sobreprevisao", "tss"]
    conf_mean = {k: float(np.nanmean([c[k] for c in conf_list])) for k in keys}
    print(f"matriz de confusão (teste, limite '{args.threshold}'):",
          {k: round(v, 3) for k, v in conf_mean.items()})
    if conf_mean["omissao"] > 0.2:
        print("  atenção: omissão acima de 20%, acima do aceito no guia.")

    mean_map = np.full(g.nrows * g.ncols, np.nan)
    sd_map = np.full(g.nrows * g.ncols, np.nan)
    mean_map[valid_flat] = preds.mean(0)
    sd_map[valid_flat] = preds.std(0)
    mean_map, sd_map = mean_map.reshape(g.shape), sd_map.reshape(g.shape)
    binary = np.where(land.valid, mean_map >= thr_mean[args.threshold], False)

    # Só existe porque a espécie é virtual: comparação com a verdade.
    truth = sp["suitability"][land.valid]
    rho = rank_corr(mean_map[land.valid], truth)
    outside_m = binary & ~sp["reachable"]
    print("\n== Validação contra a espécie virtual (só possível em dados simulados) ==")
    print(f"correlação de postos previsto x verdadeiro: {rho:.3f}")
    print(f"pixels previstos como adequados: {binary.sum()} | "
          f"fora da área alcançada pela espécie (G1, distribuição potencial): {outside_m.sum()}")

    out = Path(args.outdir)
    out.mkdir(exist_ok=True)
    np.save(out / "adequabilidade_media.npy", mean_map)
    np.save(out / "adequabilidade_dp.npy", sd_map)
    np.save(out / "mapa_binario.npy", binary)
    report = {
        "parametros": vars(args), "n_registros_final": len(occ), "variaveis": keep,
        "replicacao": {"metodo": method, "n": reps},
        "auc_teste_media": auc_m, "auc_teste_dp": auc_sd, "auc_classe": ev.metz_class(auc_m),
        "auc_treino_media": float(np.mean(aucs_train)),
        "limites": thr_mean, "confusao_media": conf_mean, "rho_verdade": rho,
    }
    (out / "relatorio.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    try:
        from sdm.report import build_pdf
    except ImportError:
        print(f"\nsaídas em {out.resolve()} (instale matplotlib para gerar o PDF)")
        return
    results = {
        "fonte_dados": "dados sintéticos (espécie virtual)",
        "params": vars(args), "grid": g, "valido": land.valid, "nomes": land.names,
        "funil": funnel, "xy_bruto": raw, "xy_final": occ, "area_m": area_m,
        "correlacao": corr, "pca_explicada": pca["explained"], "variaveis": keep,
        "metodo": method, "n_reps": len(preds), "n_parametros": n_params, "n_final": len(occ),
        "rocs": rocs, "aucs_treino": aucs_train, "aucs_teste": aucs_test,
        "auc_teste": auc_m, "auc_teste_dp": auc_sd, "auc_treino": float(np.mean(aucs_train)),
        "auc_classe": ev.metz_class(auc_m), "limites": thr_mean, "limite_nome": args.threshold,
        "confusao": conf_mean, "mapa_media": mean_map, "mapa_dp": sd_map, "mapa_binario": binary,
        "verdade": sp["suitability"], "rho": rho,
        "limite_dispersao_x": g.x0 + (0.65 * (g.ncols - 1) + 0.5) * g.cell,
    }
    pdf = build_pdf(results, out / "relatorio_poc.pdf", Path(__file__).parent / "docs",
                    png_dir=out / "paginas" if args.png else None)
    print(f"\nsaídas em {out.resolve()}\nrelatório: {pdf.resolve()}")


if __name__ == "__main__":
    main()
