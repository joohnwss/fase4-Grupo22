"""Gráficos Plotly compartilhados entre Predição em Lote, Dashboard e Visão
Analítica, para evitar reimplementar a mesma lógica em três lugares."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
from plotly.graph_objects import Figure

from src.theme import RAIO_BARRA


def grafico_distribuicao_classes(
    df: pd.DataFrame,
    coluna_classe: str,
    ordem_classes: list[str],
    cores: dict[str, str],
    titulo: str = "Distribuição das classes",
) -> Figure:
    distribution = (
        df[coluna_classe]
        .value_counts()
        .reindex(ordem_classes, fill_value=0)
        .rename("quantidade")
        .reset_index()
    )
    distribution.columns = ["classe", "quantidade"]
    distribution["percentual"] = (
        distribution["quantidade"] / distribution["quantidade"].sum() * 100
    )
    fig = px.bar(
        distribution,
        x="classe",
        y="quantidade",
        color="classe",
        color_discrete_map=cores,
        text="percentual",
        category_orders={"classe": ordem_classes},
        labels={"classe": "Classe", "quantidade": "Quantidade"},
        title=titulo,
    )
    fig.update_traces(
        texttemplate="%{text:.1f}%",
        textposition="outside",
        marker_cornerradius=RAIO_BARRA,
        hovertemplate="<b>%{x}</b><br>Quantidade: %{y}<br>Percentual: %{text:.1f}%<extra></extra>",
    )
    fig.update_layout(showlegend=False, xaxis_tickangle=-25, height=400)
    return fig


def grafico_bmi_por_classe(
    df: pd.DataFrame,
    coluna_classe: str,
    coluna_bmi: str,
    ordem_classes: list[str],
    cores: dict[str, str],
    titulo: str = "Distribuição de BMI por classe",
) -> Figure:
    fig = px.box(
        df,
        x=coluna_classe,
        y=coluna_bmi,
        color=coluna_classe,
        color_discrete_map=cores,
        category_orders={coluna_classe: ordem_classes},
        labels={coluna_classe: "Classe", coluna_bmi: "BMI (kg/m²)"},
        title=titulo,
    )
    fig.update_layout(showlegend=False, xaxis_tickangle=-30, height=340)
    return fig


def grafico_scatter_idade_bmi(
    df: pd.DataFrame,
    coluna_idade: str,
    coluna_bmi: str,
    coluna_classe: str,
    ordem_classes: list[str],
    cores: dict[str, str],
    titulo: str = "Relação entre idade, BMI e classe",
) -> Figure:
    fig = px.scatter(
        df,
        x=coluna_idade,
        y=coluna_bmi,
        color=coluna_classe,
        color_discrete_map=cores,
        category_orders={coluna_classe: ordem_classes},
        opacity=0.65,
        render_mode="svg",
        labels={
            coluna_idade: "Idade",
            coluna_bmi: "BMI (kg/m²)",
            coluna_classe: "Classe",
        },
        title=titulo,
    )
    fig.update_traces(
        hovertemplate=(
            "Idade: %{x} anos<br>BMI: %{y:.1f} kg/m²"
            "<br>Classe: %{fullData.name}<extra></extra>"
        )
    )
    fig.update_layout(height=340)
    return fig


def grafico_classes_por_genero(
    df: pd.DataFrame,
    coluna_genero: str,
    coluna_classe: str,
    ordem_classes: list[str],
    cores: dict[str, str],
    titulo: str = "Classes previstas por gênero informado",
) -> Figure:
    distribuicao = (
        df.groupby([coluna_genero, coluna_classe], observed=True)
        .size()
        .rename("quantidade")
        .reset_index()
    )
    fig = px.bar(
        distribuicao,
        x=coluna_genero,
        y="quantidade",
        color=coluna_classe,
        color_discrete_map=cores,
        category_orders={coluna_classe: ordem_classes},
        labels={
            coluna_genero: "Gênero",
            "quantidade": "Quantidade",
            coluna_classe: "Classe",
        },
        title=titulo,
        barmode="stack",
    )
    fig.update_traces(
        marker_cornerradius=RAIO_BARRA,
        hovertemplate="<b>%{x}</b><br>%{fullData.name}: %{y}<extra></extra>",
    )
    fig.update_layout(height=340)
    return fig


def grafico_percentual_por_historico(
    df: pd.DataFrame,
    coluna_historico: str,
    coluna_obesidade: str,
    titulo: str = "Classes de obesidade e histórico familiar",
    rotulo_eixo_x: str = "Histórico familiar",
    ordem: list[str] | None = None,
) -> Figure:
    resumo = (
        df.groupby(coluna_historico, observed=True)[coluna_obesidade]
        .mean()
        .mul(100)
        .rename("percentual_obesidade")
        .reset_index()
    )
    fig = px.bar(
        resumo,
        x=coluna_historico,
        y="percentual_obesidade",
        color=coluna_historico,
        text="percentual_obesidade",
        category_orders={coluna_historico: ordem} if ordem else None,
        labels={
            coluna_historico: rotulo_eixo_x,
            "percentual_obesidade": "Registros em classes de obesidade (%)",
        },
        title=titulo,
    )
    fig.update_traces(
        texttemplate="%{text:.1f}%",
        textposition="outside",
        marker_cornerradius=RAIO_BARRA,
        hovertemplate="<b>%{x}</b><br>Obesidade: %{y:.1f}%<extra></extra>",
    )
    fig.update_layout(showlegend=False, yaxis_range=[0, 100], height=340)
    return fig


def grafico_bmi_por_categoria(
    df: pd.DataFrame,
    coluna_categoria: str,
    coluna_bmi: str,
    ordem: list[str],
    titulo: str,
    rotulo_eixo_x: str,
) -> Figure:
    resumo = (
        df.groupby(coluna_categoria, observed=True)[coluna_bmi]
        .mean()
        .reindex(ordem)
        .dropna()
        .rename("bmi_medio")
        .reset_index()
    )
    fig = px.bar(
        resumo,
        x=coluna_categoria,
        y="bmi_medio",
        text="bmi_medio",
        category_orders={coluna_categoria: ordem},
        labels={coluna_categoria: rotulo_eixo_x, "bmi_medio": "BMI médio (kg/m²)"},
        title=titulo,
    )
    fig.update_traces(
        texttemplate="%{text:.1f}",
        textposition="outside",
        marker_cornerradius=RAIO_BARRA,
        hovertemplate="<b>%{x}</b><br>BMI médio: %{y:.1f} kg/m²<extra></extra>",
    )
    fig.update_layout(showlegend=False, xaxis_title=rotulo_eixo_x, height=340)
    return fig


def grafico_matriz_correlacao(
    df: pd.DataFrame,
    colunas: list[str],
    rotulos: dict[str, str],
    tema: str,
    titulo: str = "Correlação entre variáveis",
) -> Figure:
    """Mapa de calor de correlação de Pearson. Paleta divergente validada
    (azul = negativa, cinza neutro = zero, vermelho = positiva) — nunca um
    hue no ponto médio, conforme a regra de cor para dados com polaridade."""
    matriz = df[colunas].corr(numeric_only=True).rename(
        columns=rotulos, index=rotulos
    )
    escala_cor = (
        [[0.0, "#3987e5"], [0.5, "#383835"], [1.0, "#e66767"]]
        if tema == "dark"
        else [[0.0, "#2a78d6"], [0.5, "#f0efec"], [1.0, "#e34948"]]
    )
    fig = px.imshow(
        matriz,
        color_continuous_scale=escala_cor,
        zmin=-1,
        zmax=1,
        text_auto=".2f",
        aspect="auto",
        title=titulo,
    )
    fig.update_traces(
        hovertemplate="<b>%{y} × %{x}</b><br>Correlação: %{z:.2f}<extra></extra>",
    )
    fig.update_layout(
        coloraxis_colorbar=dict(title="Correlação"),
        xaxis_title="",
        yaxis_title="",
        height=560,
        margin=dict(t=60, l=10, r=10, b=10),
    )
    fig.update_xaxes(tickangle=-40)
    return fig
