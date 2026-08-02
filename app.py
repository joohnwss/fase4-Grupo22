import streamlit as st

from src.model_service import load_artifact
from src.theme import EQUIPE, botao_tema, logo_fiap, rodape_sidebar


st.set_page_config(
    page_title="Classificação de Obesidade",
    page_icon="⚕️",
    layout="wide",
)


def home() -> None:
    logo_fiap()
    rodape_sidebar()
    artifact = load_artifact()
    test_metrics = artifact["metricas_treinamento"].loc["Teste"]

    header_left, header_right = st.columns([5, 1])
    with header_left:
        st.title("Sistema de Apoio à Classificação de Obesidade")
        st.write(
            "Aplicação acadêmica que utiliza um modelo XGBoost multiclasse para "
            "estimar o nível de obesidade a partir de informações físicas e "
            "comportamentais."
        )
    with header_right:
        botao_tema()

    col1, col2, col3 = st.columns(3)
    col1.metric("Acurácia no teste", f"{test_metrics['Accuracy']:.1%}")
    col2.metric("Classes previstas", "7")
    col3.metric("Features do modelo", len(artifact["colunas_input"]))

    st.divider()
    st.subheader("🎯 Objetivo do projeto")
    st.write(
        "Projeto desenvolvido para o **Tech Challenge da Fase 4 – Data "
        "Analytics (FIAP/POSTECH)**, Grupo 22. O desafio: apoiar uma equipe "
        "médica a estimar o nível de obesidade de um paciente a partir de "
        "características físicas, hábitos alimentares, atividade física e "
        "histórico familiar."
    )
    st.markdown(
        "A solução contempla:\n"
        "- análise exploratória e preparação dos dados;\n"
        "- engenharia de atributos;\n"
        "- treinamento, validação e seleção do modelo final;\n"
        "- aplicação preditiva (individual e em lote) em Streamlit;\n"
        "- painéis analíticos para apoiar a leitura de negócio/saúde."
    )

    st.divider()
    st.subheader("🧪 Metodologia — notebooks e escolha do modelo")
    st.write(
        "Os notebooks em `modelagem/` seguem esta ordem e devem ser lidos "
        "nessa sequência:"
    )
    st.markdown(
        "1. `1_exploracao.ipynb` — análise exploratória da base;\n"
        "2. `2_preparacao.ipynb` — tratamento, engenharia de atributos e "
        "divisão treino/validação/teste;\n"
        "3. `3_modelagem.ipynb` — comparação de modelos (RandomForest como "
        "baseline vs. XGBoost com busca de hiperparâmetros);\n"
        "4. `4_modelo_final.ipynb` — treinamento, teste de overfitting "
        "(cross-validation + holdout) e persistência do modelo final;\n"
        "5. `5_inferencia.ipynb` — carregamento do artefato e verificação da "
        "predição."
    )
    st.write(
        "**Modelo escolhido:** XGBoost multiclasse, por ter superado o "
        "RandomForest no comparativo, com **96,8% de acurácia** no teste "
        "holdout (corte mínimo exigido: 75%) e gap pequeno entre treino e "
        "teste — sem sinal de overfitting."
    )

    st.divider()
    st.subheader("Escolha uma opção")

    individual_col, batch_col, dashboard_col, visao_col = st.columns(4)
    with individual_col:
        st.markdown("### 🧍 Predição individual")
        st.write(
            "Informe os dados de uma pessoa e veja a classe estimada e as "
            "probabilidades das sete classes."
        )
        st.page_link(
            "pages/1_Predicao.py",
            label="Abrir predição",
            icon="➡️",
        )

    with batch_col:
        st.markdown("### 📄 Predição em lote")
        st.write(
            "Envie um CSV, classifique todos os registros, baixe o resultado e "
            "analise os novos dados."
        )
        st.page_link(
            "pages/2_Predicao_em_Lote.py",
            label="Abrir predição em lote",
            icon="➡️",
        )

    with dashboard_col:
        st.markdown("### 📊 Dashboard analítico")
        st.write(
            "Explore a base de treinamento, os principais indicadores e o "
            "desempenho do modelo."
        )
        st.page_link(
            "pages/3_Dashboard.py",
            label="Abrir dashboard",
            icon="➡️",
        )

    with visao_col:
        st.markdown("### 🔍 Visão Analítica")
        st.write(
            "Painel executivo com KPIs, filtros e cruzamentos visuais da base "
            "de treinamento, com alternância de tema claro/escuro."
        )
        st.page_link(
            "pages/4_Visao_Analitica.py",
            label="Abrir visão analítica",
            icon="➡️",
        )

    st.divider()
    st.subheader("👥 Equipe — Grupo 22")

    equipe_cols = st.columns(len(EQUIPE))
    for col, nome in zip(equipe_cols, EQUIPE):
        col.markdown(f"🙋 {nome}")

    st.divider()
    st.info(
        "Este sistema foi desenvolvido para fins acadêmicos e de apoio analítico. "
        "O resultado não substitui avaliação ou diagnóstico realizado por "
        "profissionais de saúde."
    )


pagina_inicio = st.Page(home, title="Início", icon="🏠", default=True)
pagina_predicao = st.Page(
    "pages/1_Predicao.py", title="Predição individual", icon="🧍"
)
pagina_lote = st.Page(
    "pages/2_Predicao_em_Lote.py", title="Predição em lote", icon="📄"
)
pagina_dashboard = st.Page("pages/3_Dashboard.py", title="Dashboard", icon="📊")
pagina_visao = st.Page(
    "pages/4_Visao_Analitica.py", title="Visão Analítica", icon="🔍"
)

navegacao = st.navigation(
    [pagina_inicio, pagina_predicao, pagina_lote, pagina_dashboard, pagina_visao]
)
navegacao.run()
