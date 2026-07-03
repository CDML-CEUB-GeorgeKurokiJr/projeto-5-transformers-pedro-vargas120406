# Cadeia temática de projetos científicos — NER, dependências sintáticas e K-Means (dataset DL-2024)

Pipeline de NLP em português que analisa e agrupa **projetos científicos e tecnológicos** (dataset `dl-2024`, Kaggle) a partir do **título público** e da **descrição pública**. O projeto combina reconhecimento de entidades (NER) customizado, análise morfossintática (POS + dependências), clusterização com K-Means e uma comparação **sintaxe × semântica** usando BERTimbau.

## Objetivo

Descobrir a estrutura temática da base de forma não supervisionada e interpretável, unindo dois sinais linguísticos complementares: as **entidades de domínio** (áreas de conhecimento/tecnologia) reconhecidas por um NER treinado do zero e as **dependências sintáticas** extraídas pelo parser do spaCy.

## Ambiente

- **Python 3.12** (o notebook verifica a versão em execução).
- **PyTorch com CUDA** compatível — no Kaggle, ativar GPU em *Settings → Accelerator* (ex.: T4) e *Internet: On*. A versão do CUDA precisa ser compatível com a build do PyTorch instalada; localmente, instale o PyTorch com o índice de CUDA correspondente à GPU e confira com `torch.version.cuda`.
- Bibliotecas principais: `pandas`, `numpy`, `scikit-learn`, `matplotlib`, `spacy` (+ modelo `pt_core_news_lg`), `transformers`, `torch`, `kagglehub`. Opcional: `openai` (etapa de enriquecimento).

A primeira célula instala as dependências e baixa o modelo `pt_core_news_lg`.

## Dataset

- Base **DL-2024** no Kaggle, com as colunas `Título_Público` e `Descricao_pública`.
- O arquivo é um `.tsv` em codificação **`latin-1`** — o carregamento trata a codificação automaticamente e detecta as colunas por nome normalizado (sem acento, minúsculas).
- Se o dataset estiver anexado ao notebook, ele é localizado em `/kaggle/input`; caso contrário, ajuste `DATASET_SLUG` para baixar via `kagglehub`.

## Como executar

1. No Kaggle, anexe o dataset DL-2024 (ou ajuste `DATASET_SLUG`) e ative GPU + Internet.
2. Rode as células em ordem (Run All).
3. Opcional: para o enriquecimento via GPT, cadastre a chave em *Add-ons → Secrets* como `OPENAI_API_KEY` e defina `USE_OPENAI = True` na Seção 14. Sem chave, o notebook usa um gerador local por templates.

## Estrutura do pipeline

1. **Ambiente e carregamento** — verificação de Python/CUDA, leitura do TSV (`latin-1`), inspeção e amostragem reprodutível.
2. **Base textual** — construção de `texto`, `texto_titulo_reforcado`; remoção de duplicatas.
3. **Análise de ruídos** — filtragem conservadora de textos vazios/sigilosos/placeholder.
4. **TF-IDF exploratório** — termos mais relevantes, com stopwords de domínio.
5. **Labels do NER** — 7 áreas: TIC/software, IA/dados, eletrônica/IoT, energia, materiais/manufatura, saúde/biotecnologia, agro/ambiente.
6–7. **TRAINING_DATA e NER** — geração de candidatos, ajuste de termos ambíguos, treino do NER do zero (`spacy.blank`), avaliação (precisão/revocação/F1) e aplicação na base.
8. **Análise morfossintática** — POS, morfologia e dependências com `pt_core_news_lg`, ampliada com vocabulário de domínio via `PhraseMatcher`; geração da assinatura de dependências (`POS_DEP_POS`) por texto.
9. **Combinação NER + dependências** — mapeamento métrico de cada entidade (nº de caracteres, posição na frase, relação sintática) e cruzamento área × dependência.
10. **K-Means** — clusterização sobre a representação combinada (dependências sintáticas + sinal do NER), com escolha de K interpretável por silhouette.
11. **Visualizações** — t-SNE dos clusters e DBSCAN (com `eps` calibrado por k-distância).
12. **Enriquecimento** — frases que descrevem cada entidade como produto/insumo (GPT ou fallback local).
13. **Semântica complementar** — embeddings do BERTimbau, K-Means semântico e comparação **sintaxe × semântica** via Adjusted Rand Index.
14. **Exportação e conclusões**.

## Saídas geradas

Em `/kaggle/working/`:

- `modelo_ner_projetos/` — modelo de NER treinado (spaCy).
- `textos_clusterizados_sintatico.csv` — cada projeto com cluster sintático, área NER predominante e contagens.
- `entidades_mapeadas.csv` — entidades com nº de caracteres, posição na frase e dependência sintática.
- `silhouette_sintatico.csv` — silhouette por K.
- `base_enriquecida_entidades.csv` — frases de enriquecimento por entidade.
- `metricas_ner_por_label.csv` e demais artefatos intermediários (ruídos, termos TF-IDF, entidades extraídas, histórico de treino).
- Gráficos: curva de perda do NER, distribuição de POS, histograma de posição das entidades, silhouette por K, curva de k-distância do DBSCAN, projeções t-SNE (sintática e semântica).

## Notas e limitações

- Os valores exatos (F1, silhouette, K final, ruído do DBSCAN, ARI) dependem da base/execução e só aparecem ao rodar.
- As descrições de projetos são estilisticamente homogêneas, então a clusterização puramente sintática tende a separar pouco (silhouette baixo); a combinação com o NER torna os clusters temáticos e interpretáveis.
- Os hiperparâmetros de K-Means (K), DBSCAN (`eps`, `min_samples`) e os pesos da combinação sintaxe/NER podem ser ajustados conforme os resultados.
- O `pt_core_news_lg` e o BERTimbau exigem download (spaCy e Hugging Face); rode em ambiente com internet.
