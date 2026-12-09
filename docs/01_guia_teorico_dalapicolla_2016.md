# Fonte 01: Dalapicolla (2016), Tutorial de MDE: guia teórico (LaMaB/UFES)

Resumo do que o documento estabelece e como isso vira decisão no código.
A "parte 2" citada no PDF (guia prático com MaxEnt e ArcGIS) ainda não foi recebida.

## Conceitos que orientam a PoC

| Conceito | O que diz o guia | Consequência para o código |
|---|---|---|
| MDE correlativo | Associa registros de presença a variáveis ambientais para estimar onde o ambiente é favorável | Pipeline presença + background; sem dados de ausência |
| Nicho (Hutchinson, BAM) | O modelo é um subespaço do nicho, nas dimensões das camadas usadas. Clima apenas → distribuição potencial (G0+G1); com dispersão/paisagem (M) → algo mais próximo da distribuição atual (G0) | Relatório separa área prevista dentro e fora da área alcançada (G1) |
| Premissas | Equilíbrio, amostragem completa e aleatória, conservadorismo de nicho, treino e teste independentes | Espécie virtual viola de propósito o equilíbrio e a aleatoriedade, para testar o pipeline |
| Dados abióticos | 19 bio do WorldClim, muito correlacionadas; categóricas com cautela | Filtro de correlação + PCA (`preanalysis.select_uncorrelated`, `pca_report`) |

## Etapas e onde estão no código

### I. Pré-análise (`sdm/preanalysis.py`)
- **Incerteza biótica**: remover duplicatas no mesmo pixel e pontos imprecisos (sedes de município) → `remove_duplicates_by_pixel`. Checar sedes de município exige uma base de municípios (pendente).
- **Viés amostral / autocorrelação espacial**: filtro por malha ou por buffer, justificado pela ecologia (ex.: área de vida) → `thin_by_grid`, `thin_by_distance`.
- **Background**: só a área acessível (M), não o continente inteiro (inflaria a AUC e o overfitting); bias grid opcional → `accessible_area`, `sample_background(bias=...)`.
- **Escala e resolução**: definidas pela grade (`sdm/grid.py`).
- **Autocorrelação ambiental**: variáveis pouco correlacionadas, de preferência escolhidas pela fisiologia da espécie; PCA como alternativa → parâmetro `priority` e `--corr`.

### II. Modelagem (`sdm/model.py`, `sdm/replicates.py`)
- Treino 70-80% / teste 20-30% (`--method subsample`, 25% de teste).
- Réplicas (≥10): bootstrap (≥14 pontos), crossvalidate/jackknife (8-13 pontos), subsample (muitos pontos) → `suggest_method`.
- Saída logística 0-1.
- Complexidade: classes de feature + regularization multiplier (`--features`, `--rm`). Menos variáveis → mais omissão; mais regularização → mais sobreprevisão (Warren et al. 2014). A escolha depende do objetivo.
- **Atenção**: `MaxEntLike` é uma aproximação do MaxEnt (logística L1, equivalente em teoria). Para produção, trocar por `elapid` ou maxent.jar.

### III. Pós-análise (`sdm/evaluation.py`)
- Matriz de confusão (a, b, c, d): sensibilidade, especificidade, acurácia, omissão c/(a+c), sobreprevisão b/(b+d). Também calcula TSS.
- Limites de corte: mínimo de treino (MTP), 10º percentil de treino (P10), máximo sensibilidade+especificidade (MaxSSS). A escolha depende da pergunta (`--threshold`).
- Omissão aceitável: 5-10% clássico; até 15-20% se os demais índices forem bons (o script avisa acima de 20%).
- AUC: probabilidade de uma presença ter valor maior que uma ausência; classes de Metz (≥0,9 excelente, 0,8 bom, 0,7 médio, aceitável para publicação acima de 0,75). Tem limitações: depende do tamanho da área de estudo e é útil sobretudo para comparar configurações do mesmo modelo.

## Pontos em aberto, a resolver com os próximos documentos e dados
1. Espécie(s)-alvo e objetivo do modelo (distribuição atual, potencial, paleo/futuro, conservação). Isso define o background, o limite de corte e a regularização.
2. Fonte das ocorrências (GBIF, SpeciesLink, coleção própria) e formato.
3. Camadas ambientais: WorldClim (versão, resolução), extensão da área de estudo, projeção.
4. Algoritmo final: MaxEnt real (`elapid`/maxent.jar) ou vários algoritmos (ensemble).
5. Ajuste de regularização no estilo ENMeval (escolher `rm` e features por AICc ou omissão).
