"""Relatório PDF da PoC, regerado a cada execução do pipeline.

O conteúdo vem de dois lugares, para que o PDF se atualize sozinho:
* ``results`` (dict montado em run_poc.py): números, mapas e curvas da execução;
* ``docs/*.md``: fontes estudadas e a lista de "Pontos em aberto" da nota mais recente.

Trocar dados sintéticos por reais só muda ``results["fonte_dados"]`` e remove o
mapa de "verdade" (``results["verdade"] = None``).
"""
from __future__ import annotations

import datetime as dt
import re
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import LinearSegmentedColormap

A4 = (8.27, 11.69)
TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e5e5e5"
BLUE = "#257de0"     # série 1
ORANGE = "#f47230"   # série 2
NEUTRAL = "#b3b3b3"
WARN = "#b25e00"

SEQ = LinearSegmentedColormap.from_list(
    "seq_blue", ["#f4f8fd", "#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"])
SEQ.set_bad("white")
DIV = LinearSegmentedColormap.from_list(
    "div_blue_red", ["#1757ac", "#6aabf1", "#ececec", "#f28b8b", "#b8282a"])
BIN = LinearSegmentedColormap.from_list("bin", ["#f4f8fd", "#2370cd"])
BIN.set_bad("white")

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8.5, "text.color": TEXT,
    "axes.edgecolor": NEUTRAL, "axes.labelcolor": TEXT_2, "axes.titlesize": 10,
    "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.titlecolor": TEXT,
    "xtick.color": TEXT_2, "ytick.color": TEXT_2, "axes.spines.top": False,
    "axes.spines.right": False, "legend.frameon": False,
})


# ------------------------------------------------------------------ helpers
def _page(pdf: PdfPages, title: str, n_page: int, source: str):
    fig = plt.figure(figsize=A4)
    fig.text(0.07, 0.955, title, fontsize=15, weight="bold")
    fig.text(0.07, 0.035, f"PoC MDE · {source}", fontsize=7, color=TEXT_2)
    fig.text(0.93, 0.035, str(n_page), fontsize=7, color=TEXT_2, ha="right")
    return fig


def _wrap(fig, x, y, text, width=108, size=8.5, color=TEXT, gap=1.45, **kw) -> float:
    """Escreve texto com quebra de linha; retorna o y logo abaixo."""
    line_h = size / 72 / A4[1] * gap
    for para in text.split("\n"):
        for line in textwrap.wrap(para, width) or [""]:
            fig.text(x, y, line, fontsize=size, color=color, va="top", **kw)
            y -= line_h
    return y


def _map_extent(grid):
    return (grid.x0, grid.x0 + grid.ncols * grid.cell, grid.y0 - grid.nrows * grid.cell, grid.y0)


def _clean_axes(ax):
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(True); s.set_color(GRID)


def _read_docs(docs_dir: Path) -> tuple[list[str], list[str]]:
    files = sorted(docs_dir.glob("*.md"))
    titles, pending = [], []
    for f in files:
        txt = f.read_text(encoding="utf-8")
        m = re.search(r"^#\s+(.+)$", txt, re.M)
        titles.append(m.group(1).strip() if m else f.stem)
    if files:
        txt = files[-1].read_text(encoding="utf-8")
        m = re.search(r"^##\s+Pontos em aberto.*?\n(.*?)(?=^##\s|\Z)", txt, re.M | re.S)
        if m:
            pending = [re.sub(r"[*`]", "", re.sub(r"^\s*\d+\.\s*", "", l)).strip()
                       for l in m.group(1).splitlines() if re.match(r"^\s*\d+\.", l)]
    return titles, pending


_PNG_DIR: Path | None = None


def _save(pdf: PdfPages, fig) -> None:
    pdf.savefig(fig)
    if _PNG_DIR is not None:
        fig.savefig(_PNG_DIR / f"pagina_{pdf.get_pagecount()}.png", dpi=90)
    plt.close(fig)


# ------------------------------------------------------------------- páginas
def _cover(pdf, r, docs_titles, pending):
    fig = _page(pdf, "Prova de Conceito: Modelagem de Distribuição de Espécies", 1, r["fonte_dados"])
    fig.text(0.07, 0.928, f"Relatório gerado em {r['gerado_em']} · pipeline correlativo presença + background",
             color=TEXT_2, fontsize=9)

    synthetic = r["verdade"] is not None
    if synthetic:
        fig.patches.append(plt.Rectangle((0.07, 0.868), 0.86, 0.042, transform=fig.transFigure,
                                         facecolor="#fff4e5", edgecolor=WARN, lw=0.8))
        fig.text(0.085, 0.889, "DADOS SIMULADOS: espécie virtual sobre paisagem sintética.\n"
                 "Os números validam o método; não descrevem uma espécie real.",
                 color=WARN, fontsize=8.5, weight="bold", va="center", linespacing=1.5)

    # números principais
    tiles = [
        (f"{r['auc_teste']:.2f}", "AUC de teste", r["auc_classe"]),
        (f"{r['confusao']['omissao']:.0%}", "omissão no teste", f"limite {r['limite_nome'].upper()}"),
        (str(r["n_final"]), "registros usados", f"de {r['funil'][0][1]} brutos"),
        (str(len(r["variaveis"])), "variáveis", "após filtro de correlação"),
    ]
    for i, (big, label, sub) in enumerate(tiles):
        x = 0.07 + i * 0.22
        fig.text(x, 0.835, big, fontsize=24, weight="bold", va="top")
        fig.text(x, 0.785, label, fontsize=8.5, color=TEXT, va="top")
        fig.text(x, 0.768, sub, fontsize=7.5, color=TEXT_2, va="top")

    y = 0.725
    y -= 0.012; fig.text(0.07, y, "Objetivo", fontsize=11, weight="bold", va="top"); y -= 0.028
    y = _wrap(fig, 0.07, y,
              "Demonstrar, em Python, o fluxo completo de um Modelo de Distribuição de Espécies "
              "(MDE) nas três etapas do referencial teórico: pré-análise (limpeza dos registros, "
              "filtro espacial, área acessível e seleção de variáveis), modelagem (algoritmo do tipo "
              "MaxEnt com réplicas) e pós-análise (AUC, limites de corte e matriz de confusão). "
              "O mesmo código receberá os dados reais; este relatório é regerado a cada execução.")
    y -= 0.015
    y -= 0.012; fig.text(0.07, y, "Resultado desta execução", fontsize=11, weight="bold", va="top"); y -= 0.028
    c = r["confusao"]
    msg = (f"Com {r['n_final']} registros e {len(r['variaveis'])} variáveis "
           f"({', '.join(r['variaveis'])}), {r['n_reps']} réplicas por {r['metodo']} deram AUC de teste "
           f"{r['auc_teste']:.3f} ± {r['auc_teste_dp']:.3f} ({r['auc_classe']}, segundo Metz 1986) e "
           f"AUC de treino {r['auc_treino']:.3f}. No limite {r['limite_nome'].upper()} "
           f"({r['limites'][r['limite_nome']]:.2f}), a sensibilidade foi {c['sensibilidade']:.0%}, "
           f"a omissão {c['omissao']:.0%} e a sobreprevisão {c['sobreprevisao']:.0%}.")
    if synthetic:
        msg += (f" A correlação de postos entre o mapa previsto e a adequabilidade verdadeira "
                f"foi {r['rho']:.2f}. Os registros simulados são concentrados perto de uma estrada "
                f"(viés amostral), o que limita o desempenho, como o referencial antecipa.")
    y = _wrap(fig, 0.07, y, msg)
    y -= 0.015
    y -= 0.012; fig.text(0.07, y, "Fontes estudadas", fontsize=11, weight="bold", va="top"); y -= 0.028
    for i, t in enumerate(docs_titles, 1):
        y = _wrap(fig, 0.07, y, f"{i}. {t}", width=100)
    y -= 0.015
    if pending:
        y -= 0.012; fig.text(0.07, y, "Pendências para a próxima versão", fontsize=11, weight="bold", va="top"); y -= 0.028
        for i, p in enumerate(pending, 1):
            y = _wrap(fig, 0.07, y, f"{i}. {p}", width=100)
    _save(pdf, fig)


def _preanalysis(pdf, r):
    fig = _page(pdf, "I. Pré-análise", 2, r["fonte_dados"])
    grid = r["grid"]

    # funil de registros
    ax = fig.add_axes([0.30, 0.76, 0.6, 0.15])
    labels = [f[0] for f in r["funil"]][::-1]
    vals = [f[1] for f in r["funil"]][::-1]
    ax.barh(labels, vals, color=BLUE, height=0.55)
    for i, v in enumerate(vals):
        ax.text(v + max(vals) * 0.01, i, str(v), va="center", fontsize=8)
    ax.set_xlim(0, max(vals) * 1.12)
    ax.xaxis.set_visible(False); ax.spines["bottom"].set_visible(False)
    ax.set_title("Registros de ocorrência em cada etapa de limpeza", pad=8, x=-0.4)

    # mapa de registros e área acessível
    ax = fig.add_axes([0.07, 0.40, 0.86, 0.31])
    ax.imshow(np.where(r["valido"], np.where(r["area_m"], 1.0, 0.0), np.nan),
              cmap=LinearSegmentedColormap.from_list("m", ["#f6f6f6", "#dcebfc"]),
              extent=_map_extent(grid), vmin=0, vmax=1)
    ax.scatter(*r["xy_bruto"].T, s=14, facecolor="none", edgecolor=TEXT_2, lw=0.7,
               label="registro descartado ou duplicado")
    ax.scatter(*r["xy_final"].T, s=12, color=BLUE, edgecolor="white", lw=0.5, label="registro mantido")
    ax.legend(loc="upper left", bbox_to_anchor=(0, -0.01), ncol=3, fontsize=7.5)
    fig.text(0.07, 0.375 - 0.02, f"Área azul-clara: área acessível (M), raio de "
             f"{r['params']['buffer_km']:.0f} km em torno dos registros; o background é sorteado só nela.",
             fontsize=7.5, color=TEXT_2)
    _clean_axes(ax)
    ax.set_title("Registros e área de background", pad=8)

    # correlação
    names = r["nomes"]
    ax = fig.add_axes([0.30, 0.10, 0.27, 0.20])
    im = ax.imshow(r["correlacao"], cmap=DIV, vmin=-1, vmax=1)
    for i in range(len(names)):
        for j in range(len(names)):
            v = r["correlacao"][i, j]
            ax.text(j, i, f"{v:+.2f}", ha="center", va="center", fontsize=7,
                    color="white" if abs(v) > 0.7 else TEXT)
    short = [n.split("_")[0] for n in names]
    ax.set_xticks(range(len(names)), short, rotation=45, ha="right")
    ax.set_yticks(range(len(names)), names)
    ax.set_title("Correlação entre variáveis (background)", pad=8, x=-0.85)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04); cb.outline.set_visible(False)

    # PCA + seleção
    ax = fig.add_axes([0.72, 0.10, 0.21, 0.20])
    ev = r["pca_explicada"]
    ax.bar([f"PC{i + 1}" for i in range(len(ev))], ev * 100, color=BLUE, width=0.6)
    for i, v in enumerate(ev):
        ax.text(i, v * 100 + 1, f"{v:.0%}", ha="center", fontsize=7.5)
    ax.set_ylabel("% da variância"); ax.set_ylim(0, 100)
    ax.set_title("PCA", pad=8)
    kept = ", ".join(r["variaveis"])
    fig.text(0.07, 0.062, f"Mantidas (|r| < {r['params']['corr']}): {kept}", fontsize=7.5, color=TEXT_2)
    _save(pdf, fig)


def _evaluation(pdf, r):
    fig = _page(pdf, "II-III. Modelagem e avaliação", 3, r["fonte_dados"])
    fig.text(0.07, 0.925, f"{r['n_reps']} réplicas por {r['metodo']} · features '{r['params']['features']}' · "
             f"regularização {r['params']['rm']} · {np.mean(r['n_parametros']):.0f} parâmetros não nulos em média",
             color=TEXT_2, fontsize=8.5)

    # ROC
    ax = fig.add_axes([0.09, 0.56, 0.38, 0.32])
    for fpr, tpr in r["rocs"]:
        ax.plot(fpr, tpr, color=BLUE, lw=1, alpha=0.35)
    ax.plot([0, 1], [0, 1], color=NEUTRAL, lw=1, ls="--")
    ax.text(0.62, 0.52, "acaso (AUC 0,5)", color=TEXT_2, fontsize=7.5, rotation=38)
    ax.text(0.30, 0.10, f"AUC de teste média {r['auc_teste']:.3f}", color=TEXT, fontsize=8.5)
    ax.set_xlabel("1 − especificidade (sobreprevisão)"); ax.set_ylabel("sensibilidade")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.01); ax.set_aspect("equal")
    ax.grid(color=GRID, lw=0.6); ax.set_axisbelow(True)
    fig.text(0.07, 0.895, "Curva ROC no teste (uma linha por réplica)", fontsize=10, weight="bold")

    # AUC treino x teste
    ax = fig.add_axes([0.58, 0.56, 0.35, 0.32])
    reps = np.arange(1, r["n_reps"] + 1)
    ax.vlines(reps, r["aucs_teste"], r["aucs_treino"], color=GRID, lw=2)
    ax.scatter(reps, r["aucs_treino"], s=30, color=ORANGE, edgecolor="white", lw=1, zorder=3, label="treino")
    ax.scatter(reps, r["aucs_teste"], s=30, color=BLUE, edgecolor="white", lw=1, zorder=3, label="teste")
    for lo, name in [(0.9, "excelente"), (0.8, "bom"), (0.7, "médio")]:
        ax.axhline(lo, color=GRID, lw=0.8)
        ax.text(r["n_reps"] + 0.6, lo, name, fontsize=7, color=TEXT_2, va="bottom", ha="right")
    lo = min(min(r["aucs_teste"]), 0.5)
    ax.set_ylim(lo - 0.02, 1.0); ax.set_xticks(reps); ax.set_xlabel("réplica"); ax.set_ylabel("AUC")
    ax.legend(loc="lower left", ncol=2, fontsize=7.5)
    fig.text(0.58, 0.895, "AUC por réplica: treino x teste", fontsize=10, weight="bold")
    fig.text(0.58, 0.505, "Distância grande entre treino e teste indica sobreajuste.", fontsize=7.5, color=TEXT_2)

    # tabelas
    y = 0.44
    fig.text(0.07, y, "Limites de corte (média das réplicas)", fontsize=10, weight="bold")
    rows = [("MTP", "mínimo de treino", "mtp"), ("P10", "10º percentil de treino", "p10"),
            ("MaxSSS", "máx. sensibilidade + especificidade", "maxsss")]
    y -= 0.03
    for code, desc, k in rows:
        mark = "  ← usado nos mapas" if k == r["limite_nome"] else ""
        fig.text(0.07, y, code, weight="bold" if mark else "normal")
        fig.text(0.17, y, desc, color=TEXT_2)
        fig.text(0.56, y, f"{r['limites'][k]:.3f}", ha="right")
        fig.text(0.575, y, mark, color=BLUE, fontsize=7.5)
        y -= 0.022

    y -= 0.03
    c = r["confusao"]
    fig.text(0.07, y, f"Matriz de confusão no teste (limite {r['limite_nome'].upper()}, média das réplicas)",
             fontsize=10, weight="bold")
    y -= 0.03
    metrics = [("Sensibilidade", "a/(a+c)", c["sensibilidade"]), ("Especificidade", "d/(b+d)", c["especificidade"]),
               ("Acurácia", "(a+d)/total", c["acuracia"]), ("Omissão (erro tipo II)", "c/(a+c)", c["omissao"]),
               ("Sobreprevisão (erro tipo I)", "b/(b+d)", c["sobreprevisao"]), ("TSS", "sens + espec − 1", c["tss"])]
    for name, formula, v in metrics:
        fig.text(0.07, y, name); fig.text(0.33, y, formula, color=TEXT_2); fig.text(0.56, y, f"{v:.3f}", ha="right")
        y -= 0.022
    note = ("Ausências são pontos de background (pseudoausências), então a especificidade e a "
            "sobreprevisão medem a área prevista, não erros confirmados. Omissão aceitável: até 10%, "
            "ou 15-20% se os demais índices forem bons (referencial teórico).")
    if c["omissao"] > 0.2:
        note = "ATENÇÃO: omissão acima de 20%. " + note
    _wrap(fig, 0.07, y - 0.01, note, width=110, size=7.5, color=TEXT_2)
    _save(pdf, fig)


def _maps(pdf, r):
    fig = _page(pdf, "Mapas de adequabilidade", 4, r["fonte_dados"])
    grid = r["grid"]
    panels = [("Adequabilidade prevista (média)", r["mapa_media"], SEQ, (0, 1)),
              ("Incerteza entre réplicas (desv. padrão)", r["mapa_dp"], SEQ, (0, max(np.nanmax(r["mapa_dp"]), 1e-6))),
              (f"Presença prevista (limite {r['limite_nome'].upper()} {r['limites'][r['limite_nome']]:.2f})",
               np.where(r["valido"], r["mapa_binario"].astype(float), np.nan), BIN, (0, 1))]
    if r["verdade"] is not None:
        panels.append(("Adequabilidade verdadeira (simulação)", r["verdade"], SEQ, (0, 1)))
    pos = [[0.07, 0.60, 0.40, 0.29], [0.53, 0.60, 0.40, 0.29], [0.07, 0.22, 0.40, 0.29], [0.53, 0.22, 0.40, 0.29]]
    for (title, arr, cmap, (vmin, vmax)), p in zip(panels, pos):
        ax = fig.add_axes(p)
        im = ax.imshow(arr, cmap=cmap, vmin=vmin, vmax=vmax, extent=_map_extent(grid))
        ax.scatter(*r["xy_final"].T, s=5, color="#ec4647", edgecolor="white", lw=0.3)
        if r.get("limite_dispersao_x") is not None:
            ax.axvline(r["limite_dispersao_x"], color=TEXT_2, ls="--", lw=0.8)
        _clean_axes(ax)
        ax.set_title(title, pad=6, fontsize=9)
        cb = fig.colorbar(im, ax=ax, orientation="horizontal", fraction=0.05, pad=0.03)
        cb.outline.set_visible(False); cb.ax.tick_params(labelsize=7)
        if cmap is BIN:  # mantém o alinhamento com os painéis vizinhos
            cb.ax.set_visible(False)
    legend = "Pontos vermelhos: registros usados no modelo. Mapa de presença: azul = adequado acima do limite de corte."
    if r.get("limite_dispersao_x") is not None:
        legend += (" Linha tracejada: limite de dispersão da espécie virtual; à direita dela, áreas "
                   "adequadas não ocupadas (G1, distribuição potencial no diagrama BAM).")
    _wrap(fig, 0.07, 0.17, legend, width=120, size=7.5, color=TEXT_2)
    _save(pdf, fig)


def build_pdf(results: dict, path: Path, docs_dir: Path, png_dir: Path | None = None) -> Path:
    """Gera o PDF; com ``png_dir``, salva também cada página como PNG (pré-visualização)."""
    global _PNG_DIR
    _PNG_DIR = png_dir
    if png_dir is not None:
        png_dir.mkdir(parents=True, exist_ok=True)
    results = dict(results)
    results.setdefault("gerado_em", dt.datetime.now().strftime("%d/%m/%Y %H:%M"))
    titles, pending = _read_docs(docs_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    with PdfPages(path) as pdf:
        _cover(pdf, results, titles, pending)
        _preanalysis(pdf, results)
        _evaluation(pdf, results)
        _maps(pdf, results)
        info = pdf.infodict()
        info["Title"] = "PoC - Modelagem de Distribuição de Espécies"
    return path
