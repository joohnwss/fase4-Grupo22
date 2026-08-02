from __future__ import annotations

import streamlit as st

# Raio de arredondamento aplicado às barras de todos os gráficos Plotly do
# app — mantém o visual consistente com o `baseRadius` do config.toml.
RAIO_BARRA = 8


def logo_fiap() -> None:
    """Exibe a logo da FIAP no topo da sidebar — chamar uma vez por página."""
    st.logo("assets/fiap_logo.svg", link="https://www.fiap.com.br/", size="large")


def botao_tema() -> str:
    """Botão de alternância claro/escuro. Retorna o tema atual ("light"/"dark").

    Usa `st._config.set_option` (API privada, mas é o padrão adotado pela
    comunidade Streamlit para trocar o tema em tempo de execução, já que não
    existe API pública para isso). Só funciona de forma confiável quando o
    `.streamlit/config.toml` não trava backgroundColor/textColor — do
    contrário o tema base muda mas as cores fixas sobrescrevem o resultado.
    """
    if "tema_atual" not in st.session_state:
        # `set_option` muda o tema no processo do servidor inteiro, não só
        # nesta sessão — então uma sessão nova precisa ler o valor real
        # atual (que pode já estar "dark" por causa de outra sessão/aba)
        # em vez de sempre assumir "light".
        st.session_state["tema_atual"] = st.get_option("theme.base") or "light"

    icon = "🌞" if st.session_state["tema_atual"] == "light" else "🌙"

    if st.button(
        "Mudar Tema",
        icon=icon,
        help="Alternar entre modo claro e escuro",
        key="botao_tema_toggle",
    ):
        novo_tema = "dark" if st.session_state["tema_atual"] == "light" else "light"
        st._config.set_option("theme.base", novo_tema)
        st.session_state["tema_atual"] = novo_tema
        st.rerun()

    return st.session_state["tema_atual"]


# Paletas validadas (skill de dataviz) para as classes de obesidade — ramp
# ordinal de matiz única, luminância monotônica, uma para cada modo de tema.
CLASS_COLORS_LIGHT_ORDER = [
    "#eda083",
    "#d58b6e",
    "#be755a",
    "#a76145",
    "#904c32",
    "#7a391e",
    "#652508",
]
CLASS_COLORS_DARK_ORDER = [
    "#ffe9ca",
    "#ffcaac",
    "#f9ab8e",
    "#d88e71",
    "#b97155",
    "#9a553a",
    "#7c3a1f",
]

GENDER_COLORS_LIGHT = {"Feminino": "#e87ba4", "Masculino": "#2a78d6"}
GENDER_COLORS_DARK = {"Feminino": "#d55181", "Masculino": "#3987e5"}

BINARY_COLORS_LIGHT = {"Sim": "#eb6834", "Não": "#2a78d6"}
BINARY_COLORS_DARK = {"Sim": "#d95926", "Não": "#3987e5"}


def paleta_classes(tema: str, ordem_classes: list[str]) -> dict[str, str]:
    """Monta o dict {rótulo_da_classe: hex} na ordem de severidade (light->dark)."""
    ramp = CLASS_COLORS_LIGHT_ORDER if tema == "light" else CLASS_COLORS_DARK_ORDER
    return dict(zip(ordem_classes, ramp))


def paleta_genero(tema: str) -> dict[str, str]:
    return GENDER_COLORS_LIGHT if tema == "light" else GENDER_COLORS_DARK


def paleta_binaria(tema: str) -> dict[str, str]:
    return BINARY_COLORS_LIGHT if tema == "light" else BINARY_COLORS_DARK


EQUIPE = [
    "Lucas de Oliveira Schroeder",
    "Izadora Rayana Bento Araujo",
    "Laura Rossati de Oliveira",
    "Victor Thiago Farias Santos",
    "Jônatas Williams Santos Silva",
]


def rodape_sidebar() -> None:
    """Créditos fixos no rodapé da sidebar — chamar uma vez por página.

    Preenche o espaço vazio abaixo da navegação (o menu tem só 5 itens e a
    sidebar é bem mais alta que isso). O nome da equipe roda em um marquee
    horizontal (pedido explícito do usuário — por isso o CSS/HTML custom
    aqui, fora do padrão do restante do app).
    """
    with st.sidebar:
        st.divider()
        st.caption("**Tech Challenge Fase 4** · Data Analytics")
        st.caption("FIAP/POSTECH · Grupo 22")
        st.caption("Modelo XGBoost · Acurácia 96,8%")

        texto_equipe = " &nbsp;•&nbsp; ".join(EQUIPE) + " &nbsp;•&nbsp; "
        st.html(
            f"""
            <div style="overflow: hidden; white-space: nowrap; width: 100%;
                        margin-top: 0.5rem;">
                <div style="display: inline-block;
                            animation: rolagem-equipe 22s linear infinite;
                            font-size: 0.8rem; opacity: 0.65;">
                    <span>{texto_equipe}</span><span>{texto_equipe}</span>
                </div>
            </div>
            <style>
                @keyframes rolagem-equipe {{
                    0% {{ transform: translateX(0); }}
                    100% {{ transform: translateX(-50%); }}
                }}
            </style>
            """
        )


def estilizar_cards(tema_atual: str) -> None:
    """Aplica o estilo padrão dos cards de KPI (st.metric) — chamar uma vez
    por página, depois de renderizar os st.metric.

    CSS próprio (em vez de `streamlit_extras.style_metric_cards`): a borda
    esquerda de destaque é grossa (8px) e, com `border-radius` igual nos
    quatro cantos, o navegador desenha um "bico" arredondado que estica pra
    fora no canto esquerdo. Zerando o raio só à esquerda (onde a barra
    colorida encontra o card) e mantendo o arredondado à direita evita o
    efeito torto.
    """
    background_color = "#232322" if tema_atual == "dark" else "#ffffff"
    border_color = "#3a3a38" if tema_atual == "dark" else "#e8e6e0"
    border_left_color = "#3987e5" if tema_atual == "dark" else "#2a78d6"
    st.html(
        f"""
        <style>
            div[data-testid="stMetric"] {{
                background-color: {background_color};
                border: 1px solid {border_color};
                border-left: 0.5rem solid {border_left_color} !important;
                border-top-left-radius: 0;
                border-bottom-left-radius: 0;
                border-top-right-radius: 12px;
                border-bottom-right-radius: 12px;
                padding: 5% 5% 5% 8%;
                box-shadow: 0 0.15rem 1.75rem 0 rgba(58, 59, 69, 0.15) !important;
            }}
            div[data-testid="stMetricValue"],
            div[data-testid="stMetricValue"] > * {{
                white-space: normal !important;
                overflow: visible !important;
                text-overflow: unset !important;
            }}
        </style>
        """
    )
