import pandas as pd
import plotly.express as px
import streamlit as st

from src.config import CLASS_LABELS, CLASS_ORDER
from src.model_service import load_artifact, predict_patient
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

header_left, header_right = st.columns([5, 1])
with header_left:
    st.title("Predição individual")
    st.write(
        "Preencha os campos abaixo. O modelo calculará as probabilidades para "
        "cada uma das sete classes."
    )
with header_right:
    tema_atual = botao_tema()

class_order_labels = [CLASS_LABELS[name] for name in CLASS_ORDER]
CLASS_COLORS = paleta_classes(tema_atual, class_order_labels)

with st.expander("Como usar esta página", expanded=True):
    passos = [
        ("1", "Dados físicos", "Preencha idade, altura, peso, gênero e histórico familiar."),
        ("2", "Hábitos", "Informe vegetais, alimentos entre refeições, álcool, transporte, tabagismo, refeições, água, calorias, tempo de tela e atividade física."),
        ("3", "Calcular", "Clique em **Calcular classificação** para enviar os dados ao modelo."),
        ("4", "Resultado", "Veja a classe estimada, o BMI calculado e o gráfico de probabilidades."),
    ]
    passo_cols = st.columns(4)
    for coluna, (numero, titulo, descricao) in zip(passo_cols, passos):
        with coluna:
            with st.container(border=True):
                st.markdown(f"**{numero}. {titulo}**")
                st.caption(descricao)

gender_options = {
    "Feminino": "Female",
    "Masculino": "Male",
}
yes_no_options = {
    "Sim": "yes",
    "Não": "no",
}
frequency_options = {
    "Nunca": "no",
    "Às vezes": "Sometimes",
    "Frequentemente": "Frequently",
    "Sempre": "Always",
}
transport_options = {
    "Transporte público": "Public_Transportation",
    "Automóvel": "Automobile",
    "Caminhada": "Walking",
    "Bicicleta": "Bike",
    "Motocicleta": "Motorbike",
}
meals_options = {
    "1 refeição": 1,
    "2 refeições": 2,
    "3 refeições": 3,
    "4 ou mais refeições": 4,
}
water_options = {
    "Baixo (<1L)": 1,
    "Médio (1-2L)": 2,
    "Alto (>2L)": 3,
}
screen_time_options = {
    "Baixo (0-2h)": 0,
    "Médio (3-5h)": 1,
    "Alto (>5h)": 2,
}
activity_options = {
    "Nenhuma": 0,
    "Baixa": 1,
    "Média": 2,
    "Alta": 3,
}

with st.form("patient_form"):
    left, middle, right = st.columns(3)

    with left:
        age = st.number_input(
            "Idade (anos)",
            min_value=14,
            max_value=100,
            value=23,
            step=1,
        )
        height = st.number_input(
            "Altura (metros)",
            min_value=1.20,
            max_value=2.30,
            value=1.70,
            step=0.01,
            format="%.2f",
        )
        weight = st.number_input(
            "Peso (kg)",
            min_value=30.0,
            max_value=250.0,
            value=83.0,
            step=0.5,
            format="%.1f",
        )
        gender_label = st.selectbox(
            "Gênero informado na base",
            options=list(gender_options),
        )
        family_history_label = st.selectbox(
            "Há histórico familiar de excesso de peso?",
            options=list(yes_no_options),
        )

    with middle:
        fcvc = st.selectbox(
            "Frequência de consumo de vegetais",
            options=[1, 2, 3],
            index=1,
            format_func=lambda value: {
                1: "Baixa",
                2: "Média",
                3: "Alta",
            }[value],
        )
        caec_label = st.selectbox(
            "Consumo de alimentos entre refeições",
            options=list(frequency_options),
            index=1,
        )
        calc_label = st.selectbox(
            "Consumo de bebida alcoólica",
            options=list(frequency_options),
            index=1,
        )
        transport_label = st.selectbox(
            "Meio de transporte mais utilizado",
            options=list(transport_options),
        )

    with right:
        smoke_label = st.selectbox(
            "Fumante?",
            options=list(yes_no_options),
            index=1,
        )
        meals_label = st.selectbox(
            "Número de refeições principais por dia",
            options=list(meals_options),
            index=2,
        )
        water_label = st.selectbox(
            "Consumo diário de água",
            options=list(water_options),
            index=1,
        )
        scc_label = st.selectbox(
            "Monitora calorias consumidas?",
            options=list(yes_no_options),
            index=1,
        )
        screen_time_label = st.selectbox(
            "Tempo diário de uso de telas",
            options=list(screen_time_options),
            index=0,
        )
        activity_label = st.selectbox(
            "Frequência de atividade física",
            options=list(activity_options),
            index=1,
        )

    submitted = st.form_submit_button(
        "Calcular classificação",
        type="primary",
        width="stretch",
    )

if submitted:
    raw_patient = pd.DataFrame(
        [
            {
                "Age": age,
                "Height": height,
                "Weight": weight,
                "Gender": gender_options[gender_label],
                "family_history": yes_no_options[family_history_label],
                "FCVC": fcvc,
                "CAEC": frequency_options[caec_label],
                "CALC": frequency_options[calc_label],
                "MTRANS": transport_options[transport_label],
                "SMOKE": yes_no_options[smoke_label],
                "NCP": meals_options[meals_label],
                "CH2O": water_options[water_label],
                "SCC": yes_no_options[scc_label],
                "TUE": screen_time_options[screen_time_label],
                "FAF": activity_options[activity_label],
            }
        ]
    )

    try:
        result = predict_patient(raw_patient)
    except (ValueError, FileNotFoundError) as error:
        st.error(f"Não foi possível realizar a predição: {error}")
        st.stop()

    bmi = weight / (height**2)
    probability_pct = result["probabilidade"] * 100

    st.divider()
    st.subheader("Resultado")

    result_col, probability_col, bmi_col = st.columns(3)
    result_col.metric("Classe estimada", result["classe"])
    probability_col.metric(
        "Probabilidade da classe",
        f"{probability_pct:.1f}%",
    )
    bmi_col.metric("BMI calculado", f"{bmi:.1f} kg/m²")
    estilizar_cards(tema_atual)

    outside_training_range = (
        age > 61
        or height < 1.45
        or height > 1.98
        or weight < 39
        or weight > 173
    )
    if outside_training_range:
        st.warning(
            "Um ou mais valores estão fora da faixa observada na base de "
            "treinamento. A estimativa deve ser interpretada com cautela."
        )

    probabilities = result["probabilidades"].sort_values(
        "probabilidade_pct",
        ascending=True,
    )
    figure = px.bar(
        probabilities,
        x="probabilidade_pct",
        y="classe",
        orientation="h",
        color="classe",
        color_discrete_map=CLASS_COLORS,
        text="probabilidade_pct",
        labels={
            "probabilidade_pct": "Probabilidade (%)",
            "classe": "Classe",
        },
        title="Probabilidade estimada para cada classe",
    )
    figure.update_traces(
        texttemplate="%{text:.1f}%",
        textposition="outside",
        marker_cornerradius=RAIO_BARRA,
    )
    figure.update_layout(
        showlegend=False,
        xaxis_range=[0, max(100, probabilities["probabilidade_pct"].max() * 1.1)],
        yaxis_title="",
    )
    st.plotly_chart(figure, width="stretch")

    with st.expander("Ver as quatorze features enviadas ao modelo"):
        st.dataframe(
            result["model_input"],
            width="stretch",
            hide_index=True,
        )

st.info(
    "Resultado acadêmico de apoio analítico. Não utilize esta classificação "
    "como diagnóstico ou recomendação médica."
)

with st.expander("Informações sobre o modelo"):
    artifact = load_artifact()
    st.write(
        "Modelo XGBoost multiclasse treinado com quatorze features. "
        f"Acurácia no teste holdout: "
        f"{artifact['metricas_treinamento'].loc['Teste', 'Accuracy']:.1%}."
    )
