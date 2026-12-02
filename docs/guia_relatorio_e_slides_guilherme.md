# Guia de Relatório Técnico e Organização dos Slides — Parte do Guilherme

Este documento reúne a estrutura pronta das suas entregas escritas e de apresentação conforme a **Seção 3** e a **Seção 6** do `Plano_de_trabalho_Pe_de_Meia.pdf`:
1. **Seções do Relatório Técnico** (Fundamentação da clusterização e do K-Means, justificativa de parâmetros, experimentos, resultados e metodologia de comparação quantitativa);
2. **Organização completa dos slides da equipe** (responsabilidade atribuída ao Guilherme na Tabela 6).

> Após rodar `03_kmeans.ipynb` e `05_comparacao.ipynb` no **Google Colab**, basta substituir os campos entre colchetes `[...]` pelos valores impressos na última célula de cada notebook e inserir as figuras geradas em `data/processed/kmeans/` e `data/processed/comparacao/`.

---

## Parte 1 — Texto-base para o Relatório Técnico (Guilherme)

### 1. Fundamentação da Clusterização e do Algoritmo K-Means

A tarefa de agrupamento (*clustering*), inserida no paradigma de aprendizado não supervisionado, tem por objetivo identificar estruturas intrínsecas e partições homogêneas em um conjunto de observações $X = \{x_1, \dots, x_n\} \subset \mathbb{R}^p$ na ausência de uma variável-alvo pré-rotulada. No contexto do Programa Pé-de-Meia em 2025, cada observação corresponde a um dos $n = 5.562$ municípios brasileiros descritos por indicadores de volume operacional, variabilidade temporal e composição proporcional das modalidades de incentivo. Diferentemente de tarefas supervisionadas de classificação, não se aplica divisão em treino e teste para predição de rótulos externos: o propósito é descritivo e exploratório, exigindo validação por métricas internas de coesão/separação, testes de estabilidade por reamostragem e interpretabilidade substantiva.

O algoritmo **K-Means** (método de particionamento baseado em protótipos) divide as $n$ observações em $k$ subconjuntos disjuntos $\{C_1, \dots, C_k\}$ de modo a minimizar a **inércia** ou soma dos quadrados intra-cluster (*Within-Cluster Sum of Squares* — WCSS):

$$\text{WCSS} = \sum_{c=1}^{k} \sum_{x_i \in C_c} \|x_i - \mu_c\|_2^2$$

em que $\mu_c = \frac{1}{|C_c|} \sum_{x_i \in C_c} x_i$ representa o centroide (vetor médio) do grupo $C_c$. O procedimento iterativo de Lloyd alterna duas etapas após a definição inicial dos centroides:
1. **Atribuição**: cada município é associado ao centroide mais próximo segundo a distância euclidiana, induzindo células de Voronoi convexas com fronteiras lineares;
2. **Atualização**: os centroides são recalculados como a média aritmética dos elementos de cada grupo, repetindo-se o ciclo até a estabilização dos rótulos ou convergência numérica dentro da tolerância estabelecida.

Por se tratar de um problema de otimização não convexo, o algoritmo garante convergência apenas para **mínimos locais**. Além disso, o uso da distância euclidiana quadrática e da média aritmética impõe três propriedades críticas para esta base: (i) alta sensibilidade à escala dos atributos, mitigada no pré-processamento por meio de `log1p` no volume e padronização via `StandardScaler`; (ii) sensibilidade a observações extremas ($|z| > 5$), capazes de deslocar centroides ou originar pequenos grupos isolados; e (iii) cobertura compulsória de `100%` das instâncias, sem classe específica para ruído.

---

### 2. Protocolo Experimental e Justificativa dos Hiperparâmetros do K-Means

Os experimentos foram conduzidos sobre as duas matrizes padronizadas preparadas na etapa anterior: o **Cenário A (Com volume, 5 atributos)** e o **Cenário B (Sem volume, 4 atributos)**, permitindo isolar empiricamente a influência do porte municipal (`log_qtd_pagamentos`) sobre os agrupamentos.

Os hiperparâmetros foram definidos e avaliados da seguinte forma:
- **Número de grupos ($k \in \{1, \dots, 10\}$)**: testado sistematicamente pela combinação da **curva do cotovelo** (inércia e fração da variância total explicada $1 - \text{WCSS}_k / \text{WCSS}_1$), do **Coeficiente de Silhueta** (global, por instância e restrito aos grupos substantivos), dos índices de **Calinski-Harabasz** e **Davies-Bouldin** e da **estabilidade por reamostragem**. Como a base contém 15 municípios com desvios extremos ($|z| > 5$, destacando-se *Vespasiano Corrêa/RS* com apenas 3 pagamentos em um único mês e Z-scores de $+35,90$ em conclusão e $+43,68$ em Enem), valores muito reduzidos de $k$ ($k=2$ ou $k=3$) concentram cerca de $65\%$ dos municípios em um único bloco. A seleção multicritério identificou **$k = 5$ no Cenário A (Com volume)** — ponto de inflexão com $52,03\%$ da variância explicada, pico local de Silhueta ($0,2103$), Calinski-Harabasz ($1.507,07$) e Davies-Bouldin ($1,1334$), dividindo os municípios em quatro perfis substantivos bem equilibrados ($1.404$, $1.883$, $1.064$ e $1.210$ municípios) mais um grupo unitário isolando o extremo de *Vespasiano Corrêa/RS* — e **$k = 4$ no Cenário B (Sem volume)** — máximo global de Calinski-Harabasz ($2.137,51$), Silhueta média de $0,2713$, apenas $1,87\%$ ($104$) de silhuetas negativas e $53,57\%$ da variância explicada, com três perfis substantivos ($2.596$, $1.661$ e $1.304$ municípios) mais o extremo unitário;
- **Estratégia de inicialização (`init="k-means++"`) e repetições (`n_init=20`)**: o `k-means++` seleciona centros iniciais com probabilidade proporcional a $D(x)^2$, reduzindo o risco de inicializações degeneradas em regiões densas. O teste empírico com 30 sementes em execução única (`n_init=1`) demonstrou que o `k-means++` reduziu a inércia média final de $15.395,63$ (`random`) para $13.993,51$ no Cenário A (e de $12.260,72$ para $11.226,71$ no Cenário B), convergiu em menos iterações ($24,4$ vs. $30,7$ no Cenário A) e elevou a concordância média entre sementes de $\text{ARI} = 0,6542$ para $\text{ARI} = 0,7810$, justificando o uso de `k-means++` com `n_init=20` e `random_state=42`;
- **Estabilidade por reamostragem e sensibilidade a extremos**: em 30 subamostras aleatórias de `80%` dos municípios, os modelos selecionados apresentaram alta reprodutibilidade, atingindo **ARI médio de $0,8952 \pm 0,1266$ ($\text{NMI} = 0,8816$)** no Cenário A ($k = 5$) e **ARI médio de $0,9125 \pm 0,1175$ ($\text{NMI} = 0,8958$)** no Cenário B ($k = 4$), ao passo que para $k \ge 7$ (Cenário A) e $k \ge 6$ (Cenário B) a estabilidade cai acentuadamente. Ao remover os 15 municípios com $|z| > 5$, a concordância nos $5.547$ municípios regulares foi de $\text{ARI} = 0,5862$ ($\text{NMI} = 0,6354$) no Cenário A e $\text{ARI} = 0,6309$ ($\text{NMI} = 0,6440$) no Cenário B, confirmando que observações extremas exercem influência relevante sobre o posicionamento dos centroides (notadamente por deixarem de demandar um centroide exclusivo para o outlier extremo quando removidas). A concordância moderada entre o Cenário A e o Cenário B ($\text{ARI} = 0,4638$, $\text{NMI} = 0,5590$) comprova empiricamente que o volume (`log_qtd_pagamentos`) acrescenta uma dimensão estrutural própria sem anular os padrões proporcionais de incentivos.

---

### 3. Metodologia de Comparação Quantitativa (K-Means vs. HDBSCAN)

A comparação entre algoritmos pertencentes a famílias distintas — particionamento por centroides (**K-Means**) e agrupamento hierárquico baseado em densidade (**HDBSCAN**) — não pode se apoiar em uma única métrica interna isolada. Enquanto o K-Means particiona obrigatoriamente `100%` dos municípios, incluindo pontos de transição e extremos que reduzem a Silhueta média, o HDBSCAN classifica regiões de baixa densidade como **ruído (`-1`)**. A exclusão desses pontos eleva naturalmente a Silhueta calculada apenas sobre os elementos agrupados, mas reduz a cobertura territorial da análise.

Para assegurar equidade metodológica, o protocolo comparativo avaliou cinco dimensões conjuntas nos Cenários A e B:
1. **Cobertura (%) e proporção de ruído (%)**: percentual de municípios efetivamente alocados em clusters válidos versus rotulados como `-1`;
2. **Coeficiente de Silhueta em dupla perspectiva**: (a) *Silhueta sem ruído* (sobre os pontos válidos de cada algoritmo) e (b) *Silhueta no subconjunto comum não-ruído*, na qual o próprio K-Means é avaliado exatamente sobre os municípios não descartados pelo HDBSCAN, eliminando o viés de seleção amostral;
3. **Índices internos complementares sem ruído**: Calinski-Harabasz e Davies-Bouldin;
4. **Estabilidade pareada por reamostragem**: `25` subamostras idênticas de `80%` das instâncias aplicadas aos dois métodos, comparando o **ARI** e a **NMI** frente às partições completas;
5. **Concordância estrutural e tratamento de extremos**: matrizes de contingência cruzadas (`K-Means × HDBSCAN`) e auditoria específica dos 15 municípios com $|z| > 5$.

*(Inserir aqui a Tabela Comparativa gerada em `data/processed/comparacao/tabela_comparativa_relatorio.md` e as figuras `painel_metricas_comparativas.png` e `pca_comparativo_kmeans_hdbscan.png`.)*

---

## Parte 2 — Organização dos Slides da Apresentação (Estrutura para a Equipe)

Tempo sugerido de apresentação: **12 a 15 minutos** (divisão equilibrada sem sobreposição entre os três integrantes).

| Slide | Título sugerido | Conteúdo visual principal | Responsável na fala |
|---|---|---|---|
| **1** | Capa | Título do projeto, pergunta de investigação, equipe e disciplina | Todos / Eduarda |
| **2** | Problema e Pergunta de Investigação | Contexto do Programa Pé-de-Meia e pergunta: *Quais perfis de municípios podem ser identificados em 2025?* | **Eduarda** |
| **3** | Fonte de Dados e Pipeline Auditado | Portal da Transparência (12 ZIPs, 39,44 milhões de linhas $\rightarrow$ 5.562 municípios, preservação exata dos totais) | **Eduarda** |
| **4** | Engenharia, Seleção de Atributos e Cenários | Remoção de redundâncias ($|r| \ge 0,90$), `log1p`, `StandardScaler`, Cenário A (com volume) vs. Cenário B (sem volume) e alerta sobre extremos ($|z| > 5$) | **Eduarda** |
| **5** | K-Means: Fundamentação e Hiperparâmetros | WCSS, distância euclidiana, `k-means++`, `n_init=20` e sensibilidade a extremos | **Guilherme** |
| **6** | K-Means: Escolha de $k$ e Estabilidade | Gráfico 2×2 (`curvas_escolha_k.png`) + `estabilidade_reamostragem_por_k.png` + diagramas de Silhueta | **Guilherme** |
| **7** | K-Means: Visualização PCA e Centroides | `pca_clusters_kmeans.png` + heatmap `centroides_zscore_kmeans.png` (Cenário A vs. B) | **Guilherme** |
| **8** | HDBSCAN: Estudo Autônomo e Parâmetros | Densidade variável, `min_cluster_size`, `min_samples`, detecção nativa de ruído (`-1`) e experimentos | **Nicolas** |
| **9** | Avaliação Comparativa: K-Means vs. HDBSCAN | **Tabela Comparativa Principal** + `painel_metricas_comparativas.png` (Cobertura vs. Silhueta sem ruído vs. Subconjunto comum vs. ARI) | **Guilherme** |
| **10** | Comparação Espacial no PCA e Extremos | Painel 2×2 `pca_comparativo_kmeans_hdbscan.png` + matriz de contingência e destino dos 15 extremos | **Guilherme / Nicolas** |
| **11** | Caracterização dos Perfis Municipais | Tabelas e gráficos nas unidades originais: quem são os grupos de municípios identificados | **Nicolas** |
| **12** | Limitações, Conclusão e Resposta à Pergunta | Síntese dos perfis, limitações dos dados (ausência de população elegível/CPF desidentificado) e complementaridade dos métodos | **Nicolas** |
