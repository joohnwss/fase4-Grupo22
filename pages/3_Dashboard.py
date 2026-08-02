import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.metrics import classification_report, recall_score

from src.charts import (
    grafico_bmi_por_classe,
    grafico_distribuicao_classes,
    grafico_matriz_correlacao,
    grafico_percentual_por_historico,
    grafico_scatter_idade_bmi,
)
from src.config import (
    CLASS_LABELS,
    CLASS_ORDER,
    DATA_PATH,
    OBESITY_CLASSES,
)
from src.model_service import load_artifact
from src.theme import (
    RAIO_BARRA,
    botao_tema,
    estilizar_cards,
    logo_fiap,
    paleta_classes,
    rodape_sidebar,
)

st.set_page_config(layout="wide")
logo_fiap()
rodape_sidebar()


@st.cache_data
def load_dashboard_data() -> pd.DataFrame:
    data = pd.read_csv(DATA_PATH)
    data.columns = data.columns.str.strip()
    for column in data.select_dtypes(include=["object", "string"]).columns:
        data[column] = data[column].astype("string").str.strip()
    data = data.drop_duplicates().copy()
    data["BMI"] = data["Weight"] / (data["Height"] ** 2)
    data["classe"] = data["Obesity"].map(CLASS_LABELS)
    data["classe"] = pd.Categorical(
        data["classe"],
        categories=[CLASS_LABELS[name] for name in CLASS_ORDER],
        ordered=True,
    )
    data["obesidade"] = data["Obesity"].isin(OBESITY_CLASSES)
    data["genero"] = data["Gender"].map(
        {"Female": "Feminino", "Male": "Masculino"}
    )
    data["historico_familiar"] = data["family_history"].map(
        {"yes": "Sim", "no": "Não"}
    )

    mapa_frequencia = {"no": 0, "Sometimes": 1, "Frequently": 2, "Always": 3}
    data["CAEC_freq"] = data["CAEC"].map(mapa_frequencia)
    data["CALC_freq"] = data["CALC"].map(mapa_frequencia)
    data["flag_female"] = (data["Gender"] == "Female").astype(int)
    data["flag_family_history"] = (
        data["family_history"] == "yes"
    ).astype(int)
    data["flag_smoke"] = (data["SMOKE"] == "yes").astype(int)
    data["flag_scc"] = (data["SCC"] == "yes").astype(int)
    data["flag_obesidade"] = data["obesidade"].astype(int)
    return data


data = load_dashboard_data()
artifact = load_artifact()
class_order_labels = [CLASS_LABELS[name] for name in CLASS_ORDER]

header_left, header_right = st.columns([5, 1])
with header_left:
    st.title("Dashboard da base de treinamento")
    st.write(
        "Visão exploratória da base utilizada no projeto e dos resultados do "
        "modelo de classificação."
    )
with header_right:
    tema_atual = botao_tema()

CLASS_COLORS = paleta_classes(tema_atual, class_order_labels)

filter_row = st.columns(3)
with filter_row[0]:
    selected_genders = st.multiselect(
        "Gênero informado na base",
        options=["Feminino", "Masculino"],
        default=["Feminino", "Masculino"],
    )
with filter_row[1]:
    selected_history = st.multiselect(
        "Histórico familiar de excesso de peso",
        options=["Sim", "Não"],
        default=["Sim", "Não"],
    )
with filter_row[2]:
    age_range = st.slider(
        "Faixa de idade",
        min_value=int(data["Age"].min()),
        max_value=int(np.ceil(data["Age"].max())),
        value=(
            int(data["Age"].min()),
            int(np.ceil(data["Age"].max())),
        ),
    )

filtered = data[
    data["genero"].isin(selected_genders)
    & data["historico_familiar"].isin(selected_history)
    & data["Age"].between(age_range[0], age_range[1])
].copy()

if filtered.empty:
    st.warning("Nenhum registro corresponde aos filtros selecionados.")
    st.stop()

obesity_rate = filtered["obesidade"].mean()

st.divider()

kpi1, kpi2, kpi3, kpi4 = st.columns(4)
kpi1.metric("Registros filtrados", f"{len(filtered):,}".replace(",", "."))
kpi2.metric("Idade média", f"{filtered['Age'].mean():.1f} anos")
kpi3.metric("BMI mediano", f"{filtered['BMI'].median():.1f} kg/m²")
kpi4.metric("Classes de obesidade I-III", f"{obesity_rate:.1%}")
estilizar_cards(tema_atual)

st.caption(
    "A base é acadêmica e parcialmente sintética. As proporções não devem "
    "ser interpretadas como prevalência da população."
)

st.divider()
st.subheader("Perfil da base")

st.plotly_chart(
    grafico_distribuicao_classes(
        filtered, "classe", class_order_labels, CLASS_COLORS
    ),
    width="stretch",
)

left, right = st.columns(2)

with left:
    st.plotly_chart(
        grafico_bmi_por_classe(
            filtered, "classe", "BMI", class_order_labels, CLASS_COLORS
        ),
        width="stretch",
    )

with right:
    activity = (
        filtered.groupby("classe", observed=False)["FAF"]
        .mean()
        .reindex(class_order_labels)
        .rename("atividade_media")
        .reset_index()
    )
    activity_chart = px.bar(
        activity,
        x="classe",
        y="atividade_media",
        color="classe",
        color_discrete_map=CLASS_COLORS,
        category_orders={"classe": class_order_labels},
        labels={
            "classe": "Classe",
            "atividade_media": "Frequência média de atividade física",
        },
        title="Atividade física média por classe",
    )
    activity_chart.update_traces(
        marker_cornerradius=RAIO_BARRA,
        hovertemplate="<b>%{x}</b><br>Atividade física média: %{y:.2f}<extra></extra>",
    )
    activity_chart.update_layout(showlegend=False, xaxis_tickangle=-30, height=340)
    st.plotly_chart(activity_chart, width="stretch")

left, right = st.columns(2)

with left:
    st.plotly_chart(
        grafico_percentual_por_historico(
            filtered, "historico_familiar", "obesidade"
        ),
        width="stretch",
    )

with right:
    st.plotly_chart(
        grafico_scatter_idade_bmi(
            filtered, "Age", "BMI", "classe", class_order_labels, CLASS_COLORS
        ),
        width="stretch",
    )

st.divider()
st.subheader("Correlação entre variáveis")
st.caption(
    "Correlação de Pearson entre as variáveis do modelo e o risco de "
    "obesidade (classes I-III). Valores próximos de 1 ou -1 indicam "
    "associação forte; próximos de 0, associação fraca. Correlação não "
    "implica causalidade."
)

correlation_columns = {
    "Age": "Idade",
    "BMI": "BMI",
    "FCVC": "Consumo de vegetais",
    "CAEC_freq": "Alimentos entre refeições",
    "CALC_freq": "Consumo de álcool",
    "NCP": "Número de refeições",
    "CH2O": "Consumo de água",
    "TUE": "Tempo de tela",
    "FAF": "Atividade física",
    "flag_female": "Gênero (feminino)",
    "flag_family_history": "Histórico familiar",
    "flag_smoke": "Tabagismo",
    "flag_scc": "Monitora calorias",
    "flag_obesidade": "Obesidade (risco)",
}
st.plotly_chart(
    grafico_matriz_correlacao(
        filtered,
        list(correlation_columns),
        correlation_columns,
        tema_atual,
        titulo="",
    ),
    width="stretch",
)

st.divider()
st.subheader("Desempenho do modelo")

metrics = artifact["metricas_treinamento"].copy()
metrics.columns = [
    "Acurácia",
    "Precisão macro",
    "F1 macro",
    "Sensibilidade macro",
    "ROC AUC OVR macro",
]
st.dataframe(
    metrics.style.format("{:.1%}"),
    width="stretch",
)

test_x = artifact["dados"]["X_test"]
test_y = artifact["dados"]["y_test"].squeeze()
test_prediction = artifact["modelo"].predict(test_x)
inverse_target = {
    code: name for name, code in artifact["target_map"].items()
}
model_classes = artifact["modelo"].classes_

obesity_codes = {
    code
    for code, name in inverse_target.items()
    if name in OBESITY_CLASSES
}
y_true_risco = test_y.isin(obesity_codes)
y_pred_risco = pd.Series(test_prediction).isin(obesity_codes)
recall_risco = recall_score(y_true_risco, y_pred_risco, zero_division=0)

risk_col1, risk_col2 = st.columns(2)
risk_col1.metric(
    "Recall de risco (obesidade I-III)",
    f"{recall_risco:.1%}",
    help=(
        "De todos os registros do teste que realmente estão em alguma classe "
        "de obesidade (tipo I, II ou III), qual fração o modelo detectou "
        "corretamente como tal — métrica de negócio: quantos casos de risco "
        "não passam despercebidos."
    ),
)
risk_col2.metric(
    "Registros de risco no teste",
    f"{int(y_true_risco.sum())} de {len(y_true_risco)}",
)
estilizar_cards(tema_atual)

report = classification_report(
    test_y,
    test_prediction,
    labels=model_classes,
    target_names=[
        CLASS_LABELS[inverse_target[int(code)]] for code in model_classes
    ],
    output_dict=True,
    zero_division=0,
)
class_report = (
    pd.DataFrame(report)
    .T
    .loc[
        [CLASS_LABELS[inverse_target[int(code)]] for code in model_classes],
        ["precision", "recall", "f1-score", "support"],
    ]
)
class_report.columns = ["Precisão", "Recall", "F1-score", "Registros"]

left, right = st.columns(2)

with left:
    st.markdown("#### Métricas por classe no teste")
    st.dataframe(
        class_report.style.format(
            {
                "Precisão": "{:.1%}",
                "Recall": "{:.1%}",
                "F1-score": "{:.1%}",
                "Registros": "{:.0f}",
            }
        ),
        width="stretch",
    )

with right:
    feature_importance = artifact["feature_importance"].copy()
    feature_names = {
        "BMI": "BMI",
        "flag_female": "Gênero informado",
        "FCVC": "Consumo de vegetais",
        "flag_family_history": "Histórico familiar",
        "CAEC_freq": "Alimentos entre refeições",
        "CALC_freq": "Consumo de álcool",
        "MTRANS_Public_Transportation": "Transporte público",
        "Age": "Idade",
        "flag_smoke": "Tabagismo",
        "NCP": "Número de refeições",
        "CH2O": "Consumo de água",
        "flag_scc": "Monitora calorias",
        "TUE": "Tempo de tela",
        "FAF": "Atividade física",
    }
    feature_importance["feature_label"] = feature_importance["feature"].map(
        feature_names
    )
    importance_chart = px.bar(
        feature_importance.sort_values("importance"),
        x="importance",
        y="feature_label",
        orientation="h",
        text="importance",
        labels={
            "importance": "Importância",
            "feature_label": "Feature",
        },
        title="Importância global das features",
    )
    importance_chart.update_traces(
        texttemplate="%{text:.1%}",
        marker_cornerradius=RAIO_BARRA,
        hovertemplate="<b>%{y}</b><br>Importância: %{x:.1%}<extra></extra>",
    )
    importance_chart.update_layout(yaxis_title="", height=340)
    st.plotly_chart(importance_chart, width="stretch")

st.divider()
st.subheader("Principais leituras para o negócio")

lowest_recall_class = class_report["Recall"].idxmin()
lowest_recall = class_report.loc[lowest_recall_class, "Recall"]
top_feature = artifact["feature_importance"].iloc[0]

st.markdown(
    f"""
- O modelo supera o corte de 75%, com **{metrics.loc['Teste', 'Acurácia']:.1%}
  de acurácia no teste holdout**.
- A feature de maior importância é **{feature_names[top_feature['feature']]}**,
  responsável por aproximadamente **{top_feature['importance']:.1%}** da
  importância global.
- A classe com menor recall no teste é **{lowest_recall_class}**, ainda com
  **{lowest_recall:.1%}**.
- O recall de risco (detectar corretamente quem está em alguma classe de
  obesidade) é de **{recall_risco:.1%}** — a métrica mais relevante para uma
  equipe médica que não quer deixar passar casos de risco.
- Os padrões apresentados indicam associação dentro desta amostra e não
  demonstram causalidade.
"""
)

download_data = filtered.drop(
    columns=["obesidade"],
    errors="ignore",
).to_csv(index=False).encode("utf-8")
st.download_button(
    "Baixar dados filtrados",
    data=download_data,
    file_name="dados_dashboard_filtrados.csv",
    mime="text/csv",
)
