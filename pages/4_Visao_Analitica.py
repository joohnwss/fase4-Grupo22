import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from streamlit_option_menu import option_menu

from src.charts import grafico_bmi_por_categoria, grafico_percentual_por_historico
from src.config import (
    CLASS_LABELS,
    CLASS_ORDER,
    DATA_PATH,
    OBESITY_CLASSES,
)
from src.theme import (
    RAIO_BARRA,
    botao_tema,
    estilizar_cards,
    logo_fiap,
    paleta_binaria,
    paleta_classes,
    paleta_genero,
    rodape_sidebar,
)

st.set_page_config(layout="wide")
logo_fiap()
rodape_sidebar()


@st.cache_data
def load_data() -> pd.DataFrame:
    data = pd.read_csv(DATA_PATH)
    data.columns = data.columns.str.strip()
    for column in data.select_dtypes(include=["object", "string"]).columns:
        data[column] = data[column].astype("string").str.strip()
    data = data.drop_duplicates().copy()

    data["BMI"] = data["Weight"] / (data["Height"] ** 2)
    data["classe"] = pd.Categorical(
        data["Obesity"].map(CLASS_LABELS),
        categories=[CLASS_LABELS[name] for name in CLASS_ORDER],
        ordered=True,
    )
    data["obesidade"] = data["Obesity"].isin(OBESITY_CLASSES)
    data["genero"] = data["Gender"].map({"Female": "Feminino", "Male": "Masculino"})
    data["historico_familiar"] = data["family_history"].map({"yes": "Sim", "no": "Não"})
    data["consumo_calorico"] = data["FAVC"].map({"yes": "Sim", "no": "Não"})
    data["consumo_alcool"] = data["CALC"].map(
        {
            "no": "Nunca",
            "Sometimes": "Às vezes",
            "Frequently": "Frequentemente",
            "Always": "Sempre",
        }
    )
    data["atividade_fisica"] = (
        data["FAF"].round().astype(int).clip(0, 3).map(
            {0: "Nenhuma", 1: "Baixa", 2: "Média", 3: "Alta"}
        )
    )

    # Variáveis também usadas pelo modelo preditivo (ver README) — aqui
    # categorizadas para leitura exploratória da base.
    data["fumante"] = data["SMOKE"].map({"yes": "Sim", "no": "Não"})
    data["monitora_calorias"] = data["SCC"].map({"yes": "Sim", "no": "Não"})
    data["numero_refeicoes"] = (
        data["NCP"].round().astype(int).clip(1, 4).map(
            {1: "1 refeição", 2: "2 refeições", 3: "3 refeições", 4: "4+ refeições"}
        )
    )
    data["consumo_agua"] = (
        data["CH2O"].round().astype(int).clip(1, 3).map(
            {1: "Baixo (<1L)", 2: "Médio (1-2L)", 3: "Alto (>2L)"}
        )
    )
    data["tempo_de_tela"] = (
        data["TUE"].round().astype(int).clip(0, 2).map(
            {0: "Baixo (0-2h)", 1: "Médio (3-5h)", 2: "Alto (>5h)"}
        )
    )
    return data


data = load_data()
class_order_labels = [CLASS_LABELS[name] for name in CLASS_ORDER]

header_left, header_right = st.columns([5, 1])
with header_left:
    st.title("Visão Analítica de Obesidade")
    st.caption(
        "Segundo painel, focado em leitura executiva e exploração visual da base "
        "de treinamento — complementar ao Dashboard analítico."
    )
with header_right:
    tema_atual = botao_tema()

CLASS_COLORS = paleta_classes(tema_atual, class_order_labels)
GENDER_COLORS = paleta_genero(tema_atual)
BINARY_COLORS = paleta_binaria(tema_atual)

secao = option_menu(
    menu_title=None,
    options=["Visão Geral", "Cruzamentos", "Hábitos e rotina"],
    icons=["grid-1x2", "diagram-3", "flask"],
    orientation="horizontal",
    default_index=0,
)

selected_classes = st.multiselect(
    "Nível de obesidade",
    options=class_order_labels,
    default=class_order_labels,
)

filter_row = st.columns(3)
with filter_row[0]:
    selected_genders = st.multiselect(
        "Gênero",
        options=["Feminino", "Masculino"],
        default=["Feminino", "Masculino"],
    )
with filter_row[1]:
    selected_history = st.multiselect(
        "Histórico familiar",
        options=["Sim", "Não"],
        default=["Sim", "Não"],
    )
with filter_row[2]:
    selected_favc = st.multiselect(
        "Consumo de alimentos calóricos",
        options=["Sim", "Não"],
        default=["Sim", "Não"],
    )

filtered = data[
    data["classe"].isin(selected_classes)
    & data["genero"].isin(selected_genders)
    & data["historico_familiar"].isin(selected_history)
    & data["consumo_calorico"].isin(selected_favc)
].copy()

if filtered.empty:
    st.warning("Nenhum registro corresponde aos filtros selecionados.")
    st.stop()

st.divider()

kpi_cols = st.columns([1, 1, 1, 1, 1.3])
kpi_cols[0].metric("Pacientes", f"{len(filtered):,}".replace(",", "."))
kpi_cols[1].metric("Idade média", f"{filtered['Age'].mean():.0f} anos")
kpi_cols[2].metric("Altura média", f"{filtered['Height'].mean():.2f} m")
kpi_cols[3].metric("Peso médio", f"{filtered['Weight'].mean():.0f} kg")
nivel_predominante = str(filtered["classe"].value_counts().idxmax())
nivel_predominante_curto = (
    nivel_predominante.replace("tipo ", "").replace("nível ", "")
)
kpi_cols[4].metric("Nível predominante", nivel_predominante_curto)
estilizar_cards(tema_atual)

distribution_strip = (
    filtered["classe"].value_counts(normalize=True)
    .reindex(class_order_labels)
    .fillna(0)
    .mul(100)
)
strip_fig = go.Figure()
for classe, pct in distribution_strip.items():
    strip_fig.add_trace(
        go.Bar(
            x=[pct],
            y=["Distribuição"],
            orientation="h",
            name=classe,
            marker_color=CLASS_COLORS[classe],
            text=f"{pct:.0f}%" if pct >= 6 else "",
            textposition="inside",
            insidetextanchor="middle",
            textfont=dict(color="white"),
            hovertemplate=f"{classe}: {pct:.1f}%<extra></extra>",
            marker_cornerradius=RAIO_BARRA,
        )
    )
strip_fig.update_layout(
    barmode="stack",
    height=90,
    margin=dict(l=0, r=0, t=10, b=10),
    showlegend=True,
    legend=dict(orientation="h", yanchor="bottom", y=-0.6),
    xaxis=dict(visible=False, range=[0, 100]),
    yaxis=dict(visible=False),
)
st.plotly_chart(strip_fig, width="stretch")

st.divider()

if secao == "Visão Geral":
    row1 = st.columns([1.3, 1, 1, 1])

    with row1[0]:
        class_counts = (
            filtered["classe"].value_counts()
            .reindex(class_order_labels)
            .fillna(0)
            .rename("quantidade")
            .reset_index()
            .rename(columns={"index": "classe"})
        )
        fig = px.bar(
            class_counts,
            x="quantidade",
            y="classe",
            orientation="h",
            color="classe",
            color_discrete_map=CLASS_COLORS,
            text="quantidade",
            title="Nível de obesidade",
        )
        fig.update_traces(
            textposition="outside",
            marker_cornerradius=RAIO_BARRA,
            hovertemplate="<b>%{y}</b><br>Pacientes: %{x}<extra></extra>",
        )
        fig.update_layout(
            showlegend=False,
            yaxis_title="",
            xaxis_title="Pacientes",
            xaxis_range=[0, class_counts["quantidade"].max() * 1.25],
            height=340,
            margin=dict(t=40, r=20),
        )
        st.plotly_chart(fig, width="stretch")

    with row1[1]:
        gender_counts = filtered["genero"].value_counts().reset_index()
        gender_counts.columns = ["genero", "quantidade"]
        fig = px.pie(
            gender_counts,
            names="genero",
            values="quantidade",
            color="genero",
            color_discrete_map=GENDER_COLORS,
            hole=0.6,
            title="Divisão por gênero",
        )
        fig.update_traces(
            textinfo="percent",
            textposition="inside",
            insidetextorientation="horizontal",
            hovertemplate="<b>%{label}</b><br>%{value} pacientes<extra></extra>",
        )
        fig.update_layout(
            showlegend=True,
            legend=dict(orientation="h", yanchor="bottom", y=-0.15, x=0.5, xanchor="center"),
            height=340,
            margin=dict(t=40, b=40),
        )
        st.plotly_chart(fig, width="stretch")

    with row1[2]:
        bmi_by_gender = filtered.groupby("genero")["BMI"].mean().reset_index()
        fig = px.bar(
            bmi_by_gender,
            x="genero",
            y="BMI",
            color="genero",
            color_discrete_map=GENDER_COLORS,
            text="BMI",
            title="BMI médio por gênero",
        )
        fig.update_traces(
            texttemplate="%{text:.1f}",
            textposition="outside",
            marker_cornerradius=RAIO_BARRA,
            hovertemplate="<b>%{x}</b><br>BMI médio: %{y:.1f} kg/m²<extra></extra>",
        )
        fig.update_layout(
            showlegend=False,
            xaxis_title="",
            yaxis_title="BMI (kg/m²)",
            height=340,
            margin=dict(t=40),
        )
        st.plotly_chart(fig, width="stretch")

    with row1[3]:
        favc_counts = filtered["consumo_calorico"].value_counts().reset_index()
        favc_counts.columns = ["resposta", "quantidade"]
        fig = px.pie(
            favc_counts,
            names="resposta",
            values="quantidade",
            color="resposta",
            color_discrete_map=BINARY_COLORS,
            hole=0.6,
            title="Consumo de alimentos calóricos",
        )
        fig.update_traces(
            textinfo="percent",
            textposition="inside",
            insidetextorientation="horizontal",
            hovertemplate="<b>%{label}</b><br>%{value} pacientes<extra></extra>",
        )
        fig.update_layout(
            showlegend=True,
            legend=dict(orientation="h", yanchor="bottom", y=-0.15, x=0.5, xanchor="center"),
            height=340,
            margin=dict(t=40, b=40),
        )
        st.plotly_chart(fig, width="stretch")

elif secao == "Cruzamentos":
    row2 = st.columns(3)

    with row2[0]:
        fig = px.scatter(
            filtered,
            x="Height",
            y="Weight",
            color="classe",
            color_discrete_map=CLASS_COLORS,
            category_orders={"classe": class_order_labels},
            opacity=0.6,
            render_mode="svg",
            labels={"Height": "Altura (m)", "Weight": "Peso (kg)", "classe": "Classe"},
            title="Análise cruzada: altura, peso e classe",
        )
        fig.update_traces(
            hovertemplate=(
                "Altura: %{x:.2f} m<br>Peso: %{y:.1f} kg"
                "<br>Classe: %{fullData.name}<extra></extra>"
            )
        )
        fig.update_layout(height=380, margin=dict(t=40))
        st.plotly_chart(fig, width="stretch")

    with row2[1]:
        activity_order = ["Nenhuma", "Baixa", "Média", "Alta"]
        bmi_activity = (
            filtered.groupby(["atividade_fisica", "genero"], observed=True)["BMI"]
            .mean()
            .reset_index()
        )
        fig = px.bar(
            bmi_activity,
            x="atividade_fisica",
            y="BMI",
            color="genero",
            color_discrete_map=GENDER_COLORS,
            barmode="group",
            category_orders={"atividade_fisica": activity_order},
            text="BMI",
            labels={"atividade_fisica": "Frequência de atividade física", "BMI": "BMI médio"},
            title="BMI médio por atividade física",
        )
        fig.update_traces(
            texttemplate="%{text:.1f}",
            textposition="outside",
            marker_cornerradius=RAIO_BARRA,
            hovertemplate="<b>%{x}</b><br>%{fullData.name}: %{y:.1f} kg/m²<extra></extra>",
        )
        fig.update_layout(height=380, margin=dict(t=40), legend_title="")
        st.plotly_chart(fig, width="stretch")

    with row2[2]:
        alcohol_order = ["Nunca", "Às vezes", "Frequentemente", "Sempre"]
        bmi_alcohol = (
            filtered.groupby("consumo_alcool", observed=True)["BMI"]
            .mean()
            .reindex(alcohol_order)
            .dropna()
            .reset_index()
        )
        fig = px.bar(
            bmi_alcohol,
            x="consumo_alcool",
            y="BMI",
            text="BMI",
            category_orders={"consumo_alcool": alcohol_order},
            labels={"consumo_alcool": "Consumo de álcool", "BMI": "BMI médio"},
            title="BMI médio por consumo de álcool",
        )
        fig.update_traces(
            marker_color=CLASS_COLORS[CLASS_LABELS["Overweight_Level_I"]],
            texttemplate="%{text:.1f}",
            textposition="outside",
            marker_cornerradius=RAIO_BARRA,
            hovertemplate="<b>%{x}</b><br>BMI médio: %{y:.1f} kg/m²<extra></extra>",
        )
        fig.update_layout(height=380, margin=dict(t=40), xaxis_title="")
        st.plotly_chart(fig, width="stretch")

else:
    st.caption(
        "Fumante, número de refeições, consumo de água, monitoramento de "
        "calorias e tempo de tela — todas usadas pelo modelo preditivo. "
        "Aqui são categorizadas para leitura exploratória da base."
    )

    row3 = st.columns(2)
    with row3[0]:
        st.plotly_chart(
            grafico_percentual_por_historico(
                filtered,
                "fumante",
                "obesidade",
                titulo="Classes de obesidade e tabagismo",
                rotulo_eixo_x="Fumante",
            ),
            width="stretch",
        )
    with row3[1]:
        st.plotly_chart(
            grafico_percentual_por_historico(
                filtered,
                "monitora_calorias",
                "obesidade",
                titulo="Classes de obesidade e monitoramento de calorias",
                rotulo_eixo_x="Monitora calorias",
            ),
            width="stretch",
        )

    row4 = st.columns(3)
    with row4[0]:
        st.plotly_chart(
            grafico_bmi_por_categoria(
                filtered,
                "numero_refeicoes",
                "BMI",
                ["1 refeição", "2 refeições", "3 refeições", "4+ refeições"],
                titulo="BMI médio por número de refeições",
                rotulo_eixo_x="Refeições principais/dia",
            ),
            width="stretch",
        )
    with row4[1]:
        st.plotly_chart(
            grafico_bmi_por_categoria(
                filtered,
                "consumo_agua",
                "BMI",
                ["Baixo (<1L)", "Médio (1-2L)", "Alto (>2L)"],
                titulo="BMI médio por consumo de água",
                rotulo_eixo_x="Consumo de água",
            ),
            width="stretch",
        )
    with row4[2]:
        st.plotly_chart(
            grafico_bmi_por_categoria(
                filtered,
                "tempo_de_tela",
                "BMI",
                ["Baixo (0-2h)", "Médio (3-5h)", "Alto (>5h)"],
                titulo="BMI médio por tempo de tela",
                rotulo_eixo_x="Tempo de tela",
            ),
            width="stretch",
        )

st.caption(
    "Base acadêmica e parcialmente sintética. As proporções refletem esta "
    "amostra e não devem ser lidas como prevalência populacional nem como "
    "causalidade."
)
