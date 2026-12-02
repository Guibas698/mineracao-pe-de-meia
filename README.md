# Mineração de Dados — Programa Pé-de-Meia (2025)

Investigação de perfis municipais a partir dos padrões de distribuição dos pagamentos do **Programa Pé-de-Meia** ao longo de 2025 (`39.436.554` registros agregados em `5.562` municípios), utilizando aprendizado não supervisionado (**K-Means** e **HDBSCAN**).

- **Fonte oficial:** [Portal da Transparência do Governo Federal — Pé-de-Meia](https://portaldatransparencia.gov.br/download-de-dados/pe-de-meia)
- **Equipe:** Maria Eduarda Lima, Guilherme e Nicolas

---

## Como abrir e rodar direto no Google Colab (sem instalar nada local)

Como a pasta `data/processed/` (~4 MB) já está versionada neste repositório, os notebooks de modelagem e comparação rodam **100% na nuvem pelo Google Colab** em poucos segundos:

| Etapa | Notebook | Responsável | Abrir no Google Colab |
|---|---|---|---|
| **01** | `notebooks/01_analise_exploratoria.ipynb` | Eduarda | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Guibas698/mineracao-pe-de-meia/blob/main/notebooks/01_analise_exploratoria.ipynb) |
| **02** | `notebooks/02_pre_processamento.ipynb` | Eduarda | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Guibas698/mineracao-pe-de-meia/blob/main/notebooks/02_pre_processamento.ipynb) |
| **03** | `notebooks/03_kmeans.ipynb` | Guilherme | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Guibas698/mineracao-pe-de-meia/blob/main/notebooks/03_kmeans.ipynb) |
| **04** | `notebooks/04_hdbscan.ipynb` | Nicolas | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Guibas698/mineracao-pe-de-meia/blob/main/notebooks/04_hdbscan.ipynb) |
| **05** | `notebooks/05_comparacao.ipynb` | Guilherme | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Guibas698/mineracao-pe-de-meia/blob/main/notebooks/05_comparacao.ipynb) |
| **06** | `notebooks/06_interpretacao.ipynb` | Nicolas | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Guibas698/mineracao-pe-de-meia/blob/main/notebooks/06_interpretacao.ipynb) |

> **Dica para salvar resultados de volta no GitHub pelo Colab:** no menu superior do Google Colab, clique em **`Arquivo` → `Salvar uma cópia no GitHub`** após executar todas as células (`Ambiente de execução` → `Executar tudo`) para manter os gráficos e tabelas renderizados no repositório.

---

## Organização do projeto

```text
mineracao-pe-de-meia/
├── data/
│   ├── raw/                     # ZIPs mensais brutos (~1 GB, ignorados no Git; usados apenas nos notebooks 01 e 02)
│   ├── intermediate/            # Tabelas intermediárias de auditoria, correlação, assimetria e EDA
│   └── processed/               # Matrizes padronizadas prontas para K-Means e HDBSCAN (5.562 municípios)
│       ├── configuracao.json
│       ├── clusterizacao_com_volume.csv
│       ├── clusterizacao_sem_volume.csv
│       ├── municipios_features_completas.csv
│       ├── municipios_features_completas.parquet
│       └── standard_scaler.joblib
├── docs/
│   ├── Plano_de_trabalho_Pe_de_Meia.pdf
│   └── guia_relatorio_e_slides_guilherme.md
├── notebooks/
│   ├── 01_analise_exploratoria.ipynb
│   ├── 02_pre_processamento.ipynb
│   ├── 03_kmeans.ipynb
│   ├── 04_hdbscan.ipynb
│   ├── 05_comparacao.ipynb
│   └── 06_interpretacao.ipynb
├── requirements.txt
└── README.md
```

---

## Cenários experimentais compartilhados

Ambos os algoritmos utilizam as mesmas `5.562` unidades territoriais (`uf`, `codigo_municipio`, `nome_municipio`) e os mesmos atributos padronizados (`StandardScaler`):

- **Cenário A — Com volume (`clusterizacao_com_volume.csv`)**: `log_qtd_pagamentos`, `coeficiente_variacao`, `proporcao_matricula`, `proporcao_conclusao`, `proporcao_enem`.
- **Cenário B — Sem volume (`clusterizacao_sem_volume.csv`)**: `coeficiente_variacao`, `proporcao_matricula`, `proporcao_conclusao`, `proporcao_enem`.
