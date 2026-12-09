# PoC: Modelagem de Distribuição de Espécies (MDE / SDM) em Python

Prova de conceito do pipeline correlativo presença + background, organizada nas
três etapas do guia teórico (Dalapicolla 2016): **pré-análise → modelagem → pós-análise**.

Por enquanto usa uma **espécie virtual** sobre uma paisagem sintética. Como a
adequabilidade verdadeira é conhecida, dá para medir se o pipeline funciona.
Quando chegarem os dados reais, troca-se só a camada de entrada (`sdm/data.py`).

## Rodar

```powershell
pip install -r requirements.txt
python run_poc.py
python run_poc.py --help          # todos os parâmetros
```

Saídas em `outputs/`:
- `relatorio_poc.pdf`: relatório de 4 páginas (resumo, pré-análise, avaliação, mapas), regerado a cada execução;
- `relatorio.json`: os mesmos números em formato de máquina;
- `adequabilidade_media.npy`, `adequabilidade_dp.npy`, `mapa_binario.npy`: os mapas.

`python run_poc.py --png` também salva cada página do PDF como PNG em `outputs/paginas/`.

O relatório se atualiza sozinho. As métricas e os mapas vêm da execução. A lista de
fontes estudadas e as pendências vêm de `docs/*.md`: as pendências saem da seção
"Pontos em aberto" da nota mais recente.

## Estrutura

| Arquivo | Papel |
|---|---|
| `sdm/grid.py` | Grade raster e conversão coordenada ↔ pixel |
| `sdm/data.py` | Paisagem, espécie virtual, registros com viés, duplicatas e outliers |
| `sdm/preanalysis.py` | Duplicatas, filtros espaciais, área acessível, background, correlação/PCA |
| `sdm/model.py` | `MaxEntLike` (features l/q/h + regularização L1) |
| `sdm/replicates.py` | bootstrap / crossvalidate (jackknife) / subsample |
| `sdm/evaluation.py` | AUC/ROC, limites MTP/P10/MaxSSS, matriz de confusão, classes de Metz |
| `sdm/report.py` | Relatório PDF |
| `docs/` | Uma nota por documento estudado, ligando teoria a decisões no código |

## Experimentos que reproduzem o guia

| Comando | O que mostra |
|---|---|
| `python run_poc.py --n-records 12` | Amostra pequena: AUC de treino alta e de teste baixa (overfitting) |
| `python run_poc.py --rm 4 --features lq` | Mais regularização: modelo mais simples e mais próximo da verdade |
| `python run_poc.py --buffer-km 15` | Background restrito ao entorno de registros enviesados: o viés contamina o modelo |
| `python run_poc.py --threshold mtp` | Limite baixo: menos omissão, mais sobreprevisão |

## Limitações conhecidas
- `MaxEntLike` aproxima o MaxEnt; para resultados finais, usar `elapid` ou maxent.jar.
- Distâncias em km assumem coordenadas projetadas; dados em lat/lon precisarão ser reprojetados.
- A AUC baixa/média na configuração padrão é esperada: os registros são fortemente
  enviesados para uma "estrada", como acontece com dados de museu.
