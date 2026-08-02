# Sistema de Classificação de Obesidade

Projeto desenvolvido para o **Tech Challenge da Fase 4 – Data Analytics da FIAP/POSTECH**, pelo Grupo 22.

O projeto utiliza Machine Learning para classificar o nível de obesidade a partir de características físicas, comportamentais e de histórico familiar.

## Aplicação publicada

- **Aplicação Streamlit:** `preencher após a publicação`
- **Repositório GitHub:** [Fase4-Grupo22](https://github.com/Jooohnwss/Fase4-Grupo22)
- **Vídeo de apresentação:** `preencher após a gravação`

## Objetivo

Desenvolver uma pipeline completa de Machine Learning e disponibilizar um sistema preditivo capaz de apoiar a análise do nível de obesidade.

A solução contempla:

- análise exploratória;
- preparação e tratamento dos dados;
- engenharia de atributos;
- treinamento e avaliação de modelos;
- seleção do modelo final;
- aplicação preditiva em Streamlit;
- predição individual;
- predição de arquivos CSV em lote;
- dashboard analítico da base de treinamento;
- dashboard dos dados enviados pelo usuário.

## Base de dados

A base original está disponível em:

```text
data/Obesity.csv
```

Ela contém 2.111 registros e 17 variáveis, incluindo informações como:

- gênero;
- idade;
- altura;
- peso;
- histórico familiar;
- hábitos alimentares;
- frequência de atividade física;
- consumo de água e álcool;
- meio de transporte;
- nível de obesidade.

A variável-alvo é `Obesity`, composta por sete classes:

1. Peso insuficiente;
2. Peso normal;
3. Sobrepeso nível I;
4. Sobrepeso nível II;
5. Obesidade tipo I;
6. Obesidade tipo II;
7. Obesidade tipo III.

A base é acadêmica e parcialmente sintética.

## Pipeline de modelagem

Os notebooks estão disponíveis na pasta `modelagem/` e devem ser consultados na seguinte ordem:

| Ordem | Notebook | Descrição |
|---|---|---|
| 1 | `1_exploracao.ipynb` | Análise exploratória e entendimento da base |
| 2 | `2_preparacao.ipynb` | Tratamento, engenharia de atributos e separação dos dados |
| 3 | `3_modelagem.ipynb` | Treinamento, validação e comparação dos modelos |
| 4 | `4_modelo_final.ipynb` | Treinamento, avaliação e persistência do modelo final |
| 5 | `5_inferencia.ipynb` | Carregamento do artefato e processo de inferência |

As bases intermediárias estão armazenadas em:

```text
modelagem/bases_preparadas/
```

A divisão utilizada foi:

| Conjunto | Registros |
|---|---:|
| Treinamento | 1.460 |
| Validação | 313 |
| Teste | 314 |

## Modelo final

O modelo selecionado foi um **XGBoost multiclasse**.

| Informação | Resultado |
|---|---|
| Tipo de problema | Classificação multiclasse |
| Número de classes | 7 |
| Modelo final | XGBoost |
| Acurácia no teste holdout | 96,82% |
| Corte mínimo esperado | 75% |

O artefato final está armazenado em:

```text
artifacts/modelo_xgboost_obesidade.joblib
```

O arquivo contém:

- modelo treinado;
- colunas de entrada;
- melhores hiperparâmetros;
- valores utilizados no preenchimento de dados ausentes;
- importância das variáveis;
- métricas de treinamento, validação e teste;
- conjuntos utilizados na modelagem;
- mapeamento das classes.

## Features utilizadas pelo modelo

Após o processo de preparação, o modelo utiliza as 14 features abaixo — as
16 variáveis originais da base, menos `Height` e `Weight` (substituídas por
`BMI`, que as combina):

- `Age`;
- `BMI`;
- `flag_female`;
- `flag_family_history`;
- `FCVC`;
- `CAEC_freq`;
- `CALC_freq`;
- `MTRANS_Public_Transportation`;
- `flag_smoke`;
- `NCP`;
- `CH2O`;
- `flag_scc`;
- `TUE`;
- `FAF`.

### Histórico: por que todas as 16 variáveis originais foram incorporadas

O modelo inicialmente usava só 8 dessas features, deixando de fora `SMOKE`,
`NCP`, `CH2O`, `SCC`, `TUE` e `FAF`. Testamos empiricamente adicioná-las,
reproduzindo o split de treino/validação/teste real usado pelo artefato
publicado (`bases_preparadas/`):

| Cenário (mesmo split real do modelo, mesmos hiperparâmetros) | Acurácia no teste |
|---|---|
| Antes (8 features) | 96,82% (304/314) |
| Com as 5 extras (13 features) | 96,82% (304/314) |
| Com as 6 extras (14 features, incl. `FAF`) | 96,82% (304/314) |

Resultado: **nenhum ganho de acurácia** em nenhum cenário — todas as
versões acertam exatamente os mesmos 304 de 314 registros de teste. As
variáveis extras chegam a ser usadas pelas árvores (importância individual
entre 1,3% e 2,4%, contra 38-43% do BMI), mas não mudavam nenhuma predição
no holdout — consistente com o fato de que as classes desta base são
majoritariamente determinadas pelo BMI (ver seção sobre target leakage).
Como não havia ganho nem perda de desempenho ao incluir as variáveis
restantes, e o desafio não exige (mas também não proíbe) usar todas as
variáveis da base, o Grupo 22 decidiu incorporá-las — o modelo final usa
as 14 features acima.

## Aplicação Streamlit

A aplicação possui três páginas principais.

### Predição individual

Permite informar os dados de uma pessoa e apresenta:

- classe estimada;
- probabilidade da classe prevista;
- BMI calculado;
- probabilidades das sete classes;
- features enviadas ao modelo.

### Predição em lote

Permite enviar um arquivo CSV com vários registros.

A aplicação:

- valida as colunas obrigatórias;
- trata valores ausentes;
- executa as previsões em lote;
- preserva as colunas originais;
- calcula o BMI;
- apresenta a classe prevista;
- informa a confiança da previsão;
- calcula as probabilidades das sete classes;
- disponibiliza o resultado completo para download.

A página também oferece um CSV de exemplo.

### Dashboard analítico

O projeto apresenta duas visões analíticas:

- dashboard da base utilizada na modelagem;
- dashboard criado a partir dos dados enviados na predição em lote.

Os painéis contêm indicadores, filtros e gráficos relacionados a:

- distribuição das classes;
- idade;
- BMI;
- gênero;
- histórico familiar;
- atividade física;
- confiança das previsões;
- desempenho do modelo;
- importância das features.

## Colunas necessárias para predição

Para realizar uma predição individual ou em lote, são utilizadas as seguintes colunas da base original:

```text
Age
Height
Weight
Gender
family_history
FCVC
CAEC
CALC
MTRANS
```

Colunas adicionais podem permanecer no CSV e serão preservadas no arquivo de resultado.

## Estrutura do repositório

```text
postech-fase4-g22/
├── app.py
├── requirements.txt
├── verificar_projeto.py
├── Dockerfile
├── .dockerignore
├── README.md
│
├── pages/
│   ├── 1_Predicao.py
│   ├── 2_Predicao_em_Lote.py
│   └── 3_Dashboard.py
│
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── model_service.py
│   └── preprocessing.py
│
├── artifacts/
│   └── modelo_xgboost_obesidade.joblib
│
├── data/
│   └── Obesity.csv
│
└── modelagem/
    ├── 1_exploracao.ipynb
    ├── 2_preparacao.ipynb
    ├── 3_modelagem.ipynb
    ├── 4_modelo_final.ipynb
    ├── 5_inferencia.ipynb
    │
    └── bases_preparadas/
        ├── X_train.csv
        ├── X_val.csv
        ├── X_test.csv
        ├── y_train.csv
        ├── y_val.csv
        └── y_test.csv
```

## Verificação automática

O arquivo `verificar_projeto.py` realiza as seguintes verificações:

- existência dos arquivos obrigatórios;
- carregamento do artefato;
- reprodução da acurácia no conjunto de teste;
- predição individual de exemplo;
- predição em lote;
- existência das probabilidades das sete classes;
- preservação da ordem das linhas.

Para executar:

```bash
python verificar_projeto.py
```

## Executando com Docker

A aplicação também pode rodar containerizada, sem precisar instalar Python
ou dependências na máquina — só o Docker.

Build da imagem:

```bash
docker build -t obesidade-app .
```

Executar o container:

```bash
docker run -p 8501:8501 obesidade-app
```

Acesse em `http://localhost:8501`. O `Dockerfile` usa `python:3.12-slim`,
instala o `requirements.txt` e sobe o Streamlit com
`--server.address=0.0.0.0` (necessário para expor a porta para fora do
container). Os notebooks em `modelagem/` ficam de fora da imagem
(`.dockerignore`) — eles são material de desenvolvimento/documentação, não
fazem parte do runtime da aplicação.

## Limitações

- A base é acadêmica e parcialmente sintética.
- O modelo classifica o estado apresentado no registro e não prevê obesidade futura.
- Os resultados não devem ser interpretados como diagnóstico médico.
- As associações exibidas nos dashboards não demonstram causalidade.
- A aplicação foi desenvolvida para fins acadêmicos e de apoio analítico.

## Tecnologias utilizadas

- Python 3.12;
- pandas;
- NumPy;
- scikit-learn;
- XGBoost;
- joblib;
- Plotly;
- Streamlit;
- Docker.
