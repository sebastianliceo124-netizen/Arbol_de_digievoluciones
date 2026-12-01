import json
import re
import textwrap
from concurrent.futures import ThreadPoolExecutor

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
import seaborn as sns
import streamlit as st

# URL base de la API y colores reutilizados por los gráficos y el árbol.
BASE = "https://digi-api.com/api/v1/digimon"
DIGIMON_CYAN = "#00A5CF"
DIGIMON_TEAL = "#006B82"
DIGIMON_GOLD = "#F6A800"
DIGIMON_ORANGE = "#F47A20"

# Configura el título, el icono y el diseño amplio de la página Streamlit.
st.set_page_config(page_title="Digimon Evolution Tree", page_icon="🦖", layout="wide")


# ---------- API ----------
@st.cache_data(ttl=60 * 60 * 24, show_spinner="Cargando lista de Digimon...")
def get_all_digimon():
    # Solicita todas las páginas de la API y une sus resultados en una sola lista.
    items, page = [], 0
    while True:
        r = requests.get(BASE, params={"pageSize": 200, "page": page}, timeout=30)
        r.raise_for_status()
        data = r.json()
        items += data["content"]
        if not data.get("pageable", {}).get("nextPage"):
            break
        page += 1
    return items


@st.cache_data(ttl=60 * 60 * 24, show_spinner=False)
def get_digimon(digimon_id):
    # Obtiene la ficha completa del Digimon seleccionado.
    r = requests.get(f"{BASE}/{digimon_id}", timeout=30)
    r.raise_for_status()
    return r.json()


def _parse_year(value):
    # Extrae el primer año que aparezca en la fecha entregada por la API.
    m = re.search(r"(19|20)\d{2}", str(value or ""))
    return int(m.group()) if m else None


def _fetch_summary(digimon_id):
    """Resumen de un Digimon (tipos, año, niveles, atributos, N° de evoluciones).
    None si falla. Reintenta una vez."""
    for _ in range(2):
        try:
            r = requests.get(f"{BASE}/{digimon_id}", timeout=30)
            r.raise_for_status()
            j = json.loads(r.text)
            return {
                "types": [t["type"] for t in j.get("types", [])],
                "year": _parse_year(j.get("releaseDate")),
                "levels": [l["level"] for l in j.get("levels", [])],
                "attributes": [a["attribute"] for a in j.get("attributes", [])],
                "n_prior": len(j.get("priorEvolutions", [])),
                "n_next": len(j.get("nextEvolutions", [])),
            }
        except Exception:
            continue
    return None


@st.cache_data(ttl=60 * 60 * 24, show_spinner=False)
def build_index(ids):
    """{id: resumen} para todos los Digimon. La API no entrega estos datos
    en el listado, así que se consulta cada ficha una vez (en paralelo) y se cachea."""
    ids = list(ids)
    # Procesa varias fichas al mismo tiempo para reducir el tiempo de indexación.
    with ThreadPoolExecutor(max_workers=16) as ex:
        results = list(ex.map(_fetch_summary, ids))
    index = {i: r for i, r in zip(ids, results) if r is not None}
    return index, len(ids) - len(index)


# ---------- Filtro por nivel ----------
# Orden de los niveles (digi-api usa la nomenclatura japonesa: Perfect < Ultimate).
LEVEL_RANK = {
    "fresh": 0, "baby i": 0, "baby 1": 0,
    "in training": 1, "in-training": 1, "baby ii": 1, "baby 2": 1,
    "child": 2, "rookie": 2,
    "adult": 3, "champion": 3,
    "armor": 3.5,
    "perfect": 4,
    "hybrid": 4.5,
    "ultimate": 5, "mega": 5,
    "super ultimate": 6, "ultra": 6,
}


def level_rank(name):
    # Convierte el nombre de fase en un número para poder compararlo y ordenarlo.
    return LEVEL_RANK.get((name or "").strip().lower())  # None = nivel desconocido


@st.cache_data(ttl=60 * 60 * 24, show_spinner=False)
def _fetch_level_info_ok(digimon_id):
    r = requests.get(f"{BASE}/{digimon_id}", timeout=30)
    r.raise_for_status()
    return [l["level"] for l in r.json().get("levels", [])]


def fetch_level_info(digimon_id):
    """(rank, nombre del nivel). Los errores de red NO se cachean (solo los éxitos)."""
    try:
        names = _fetch_level_info_ok(digimon_id)
    except Exception:
        return None, None
    # Si una ficha tiene varios niveles, usa el más avanzado y conserva todos los nombres.
    ranks = [level_rank(n) for n in names if level_rank(n) is not None]
    return (max(ranks) if ranks else None), (", ".join(names) or None)


def filter_evolutions(evos, current_rank, direction, enabled=True):
    """Agrega 'level' a cada evolución y, si enabled, descarta las que no
    corresponden: anteriores deben tener nivel menor, siguientes nivel mayor."""
    if not evos:
        return []
    # Consulta en paralelo el nivel de todas las evoluciones relacionadas.
    with ThreadPoolExecutor(max_workers=8) as ex:
        infos = list(ex.map(lambda e: fetch_level_info(e["id"]), evos))
    out = []
    for evo, (rank, name) in zip(evos, infos):
        evo = dict(evo, level=name)
        if enabled and rank is not None and current_rank is not None:
            if direction == "prev" and rank >= current_rank:
                continue
            if direction == "next" and rank <= current_rank:
                continue
        out.append(evo)
    return out


# ---------- Análisis ----------
def main_level(levels):
    """Nivel principal: el de mayor rango conocido (o el primero si ninguno se conoce)."""
    ranked = [(level_rank(l), l) for l in levels if level_rank(l) is not None]
    if ranked:
        return max(ranked)[1]
    return levels[0] if levels else "Sin dato"


def build_df(ids, index, years):
    # Convierte las fichas seleccionadas en filas compatibles con pandas.
    rows = []
    for i in ids:
        e = index.get(i)
        if not e:
            continue
        rows.append({
            "id": i,
            "Digimon": id_to_name[i],
            "Año": years.get(i),
            "Nivel": main_level(e["levels"]),
            "Atributo": e["attributes"][0] if e["attributes"] else "Sin dato",
            "Tipos": e["types"],
            "Evol. previas": e["n_prior"],
            "Evol. siguientes": e["n_next"],
        })
    df = pd.DataFrame(rows)
    if not df.empty:
        df["Evol. totales"] = df["Evol. previas"] + df["Evol. siguientes"]
    return df


def sort_levels(levels):
    # Ordena las fases según el rango definido arriba y pone los datos desconocidos al final.
    return sorted(set(levels), key=lambda l: (level_rank(l) is None, level_rank(l) or 0, l))


def count_table(series):
    """Frecuencia absoluta y porcentaje (calculado con numpy)."""
    vc = series.value_counts()
    pct = np.round(vc.values / vc.values.sum() * 100, 1)
    return pd.DataFrame({"Cantidad": vc.values, "%": pct}, index=vc.index)


def seaborn_bars(table, title, xlabel, horizontal=False, color=DIGIMON_CYAN):
    # Crea un gráfico adaptado al tamaño de la tabla y muestra cantidad y porcentaje.
    fig, ax = plt.subplots(figsize=(8, max(3, 0.35 * len(table))) if horizontal else (8, 3.5))
    data = table.reset_index(names="cat")
    if horizontal:
        sns.barplot(data=data, y="cat", x="Cantidad", color=color, edgecolor=DIGIMON_TEAL, ax=ax)
        ax.set_ylabel("")
        ax.set_xlabel("N° de Digimon")
    else:
        sns.barplot(data=data, x="cat", y="Cantidad", color=color, edgecolor=DIGIMON_TEAL, ax=ax)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("N° de Digimon")
        ax.tick_params(axis="x", rotation=30)
    for c, pct in zip(ax.containers[0], data["%"]):
        v = int(c.get_width() if horizontal else c.get_height())
        label = f" {v} ({pct}%)"
        if horizontal:
            ax.annotate(label, (c.get_width(), c.get_y() + c.get_height() / 2), va="center", fontsize=8)
        else:
            ax.annotate(label.strip(), (c.get_x() + c.get_width() / 2, c.get_height()),
                        ha="center", va="bottom", fontsize=8)
    ax.set_title(title)
    sns.despine(ax=ax)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


def show_analysis(df):
    st.subheader(f" Análisis de los {len(df)} Digimon seleccionados")
    if df.empty:
        st.write("No hay datos para analizar.")
        return

    # Cada pestaña organiza una vista distinta basada en el mismo DataFrame filtrado.
    tab_lvl, tab_attr, tab_type, tab_evo, tab_year = st.tabs(
        ["Nivel", "Atributo", "Tipo", "Evoluciones", "Estadísticas por año"]
    )

    with tab_lvl:
        t = count_table(df["Nivel"])
        t = t.loc[sort_levels(t.index)]
        seaborn_bars(t, "Digimon por nivel", "Nivel")
        st.dataframe(t)

    with tab_attr:
        t = count_table(df["Atributo"])
        seaborn_bars(t, "Digimon por atributo", "Atributo", color=DIGIMON_ORANGE)
        st.dataframe(t)

    with tab_type:
        exploded = df["Tipos"].explode().dropna()
        if exploded.empty:
            st.write("Sin datos de tipo.")
        else:
            top_n = st.slider("Mostrar los N tipos más frecuentes", 5, 30, 10)
            t = count_table(exploded).head(top_n)
            seaborn_bars(t, f"Los {len(t)} tipos más frecuentes", "Tipo", horizontal=True)
            st.caption("Un Digimon puede tener varios tipos; el % es sobre el total de tipos asignados.")

    with tab_evo:
        tot = df["Evol. totales"].to_numpy()
        nxt = df["Evol. siguientes"].to_numpy()
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Promedio de evoluciones", f"{np.mean(tot):.1f}")
        c2.metric("Mediana", f"{np.median(tot):.0f}")
        c3.metric("Percentil 90", f"{np.percentile(tot, 90):.0f}")
        c4.metric("% sin evoluciones", f"{np.mean(tot == 0) * 100:.1f}%")

        left, right = st.columns(2)
        with left:
            fig, ax = plt.subplots(figsize=(5, 3.5))
            sns.histplot(tot, discrete=True, color=DIGIMON_ORANGE, edgecolor=DIGIMON_TEAL, ax=ax)
            ax.axvline(np.mean(tot), color=DIGIMON_ORANGE, ls="--", label=f"Promedio {np.mean(tot):.1f}")
            ax.set_xlabel("Evoluciones (previas + siguientes)")
            ax.set_ylabel("N° de Digimon")
            ax.set_title("Distribución de evoluciones por Digimon")
            ax.legend()
            sns.despine(ax=ax)
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)
        with right:
            fig, ax = plt.subplots(figsize=(5, 3.5))
            sns.boxplot(data=df, x="Evol. siguientes", y="Nivel",
                        order=sort_levels(df["Nivel"]),
                        color=DIGIMON_CYAN, ax=ax)
            ax.set_xlabel("N° de evoluciones siguientes")
            ax.set_ylabel("")
            ax.set_title("Evoluciones siguientes por nivel")
            sns.despine(ax=ax)
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

        st.markdown("**Top 10 con más evoluciones**")
        top = df.nlargest(10, "Evol. totales")[["Digimon", "Nivel", "Evol. previas", "Evol. siguientes", "Evol. totales"]]
        st.dataframe(top.reset_index(drop=True))

    with tab_year:
        yrs = df["Año"].dropna().astype(int)
        if yrs.empty:
            st.write("Sin datos de año.")
        else:
            per_year = yrs.value_counts().reindex(range(yrs.min(), yrs.max() + 1), fill_value=0).to_numpy()
            peak_year = int(yrs.min() + np.argmax(per_year))
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Promedio por año", f"{np.mean(per_year):.1f}")
            c2.metric("Mediana por año", f"{np.median(per_year):.0f}")
            c3.metric("Desviación estándar", f"{np.std(per_year):.1f}")
            c4.metric("Año con más lanzamientos", f"{peak_year} ({per_year.max()})")

    stats = {
        "total_digimon": int(len(df)),
        "por_nivel": count_table(df["Nivel"])["Cantidad"].astype(int).to_dict(),
        "por_atributo": count_table(df["Atributo"])["Cantidad"].astype(int).to_dict(),
        "evoluciones": {
            "promedio": round(float(np.mean(df["Evol. totales"])), 2),
            "mediana": float(np.median(df["Evol. totales"])),
            "maximo": int(np.max(df["Evol. totales"])),
        },
    }
    st.download_button(
        "⬇ Descargar estadísticas (JSON)",
        data=json.dumps(stats, ensure_ascii=False, indent=2),
        file_name="estadisticas_digimon.json",
        mime="application/json",
    )


# ---------- Estado ----------
# Inicializa variables persistentes mientras Streamlit mantiene la sesión activa.
if "current_id" not in st.session_state:
    st.session_state.current_id = None
if "choice" not in st.session_state:
    st.session_state.choice = ""

all_digimon = get_all_digimon()
names = {d["name"]: d["id"] for d in all_digimon}
id_to_name = {d["id"]: d["name"] for d in all_digimon}
id_to_image = {d["id"]: d.get("image") for d in all_digimon}


def go_to(digimon_id):
    """Usada por los botones 'Ver árbol': cambia el Digimon actual y sincroniza
    el selector del sidebar para que no lo sobrescriba."""
    st.session_state.current_id = digimon_id
    st.session_state.choice = id_to_name.get(digimon_id, "")
    st.toast(f"Mostrando {id_to_name.get(digimon_id, 'Digimon')}", icon="🦖")


def go_home():
    """Vuelve a la pantalla de inicio (gráfico, análisis y galería)."""
    st.session_state.current_id = None
    st.session_state.choice = ""


def on_choice_change():
    """Usada por el selector: solo actúa cuando el usuario lo cambia."""
    choice = st.session_state.choice
    if choice:
        st.session_state.current_id = names[choice]


ABOUT_COHORT = (
    "Estudiantes y aficionados que quieren explorar cómo evolucionan los Digimon "
    "y comparar sus niveles, atributos y tipos."
)


def show_about():
    with st.expander("ℹ️ Acerca de la app y cómo usarla"):
        st.markdown(
            f"**¿Para quién es?** {ABOUT_COHORT}\n\n"
            "**Guía rápida**\n"
            "- **Buscar por nombre** (barra lateral): abre el árbol de evoluciones de un Digimon.\n"
            "- **Filtrar por tipo**: reduce la lista y los gráficos a los tipos elegidos.\n"
            "- **Filtrar por nivel**: muestra solo fases anteriores de menor nivel y siguientes de mayor nivel.\n"
            "- **Rango de años**: filtra el análisis y la galería por año de lanzamiento.\n"
            "- **Pestañas de análisis**: nivel, atributo, tipo, evoluciones y estadísticas por año.\n"
            "- **Galería**: pagina con el selector de página y abre un árbol con «Ver árbol →».\n"
            "- **Descargar estadísticas**: exporta un resumen en JSON."
        )


def clear_type_index():
    # Borra solo la caché del índice para permitir volver a consultar las fichas.
    build_index.clear()


def esc(text):
    # Escapa comillas y barras antes de insertar texto dentro del código DOT del árbol.
    return (text or "").replace('"', "'").replace("\\", "")


def short(text, width=28):
    return "\\n".join(textwrap.wrap(esc(text), width)[:4])


def build_graph(d):
    # Construye el código DOT que Graphviz usa para dibujar el árbol de evoluciones.
    lines = [
        "digraph G {",
        "rankdir=LR;",
        f'node [shape=box, style="rounded,filled", fillcolor="#D9F3F8", color="{DIGIMON_TEAL}", fontsize=11];',
        f'edge [fontsize=9, color="{DIGIMON_TEAL}"];',
        f'cur [label="{esc(d["name"])}", fillcolor="{DIGIMON_GOLD}", color="{DIGIMON_ORANGE}", penwidth=2];',
    ]
    for i, p in enumerate(d.get("priorEvolutions", [])):
        lines.append(f'p{i} [label="{esc(p["digimon"])}"];')
        lines.append(f'p{i} -> cur [label="{short(p.get("condition", ""))}"];')
    for i, n in enumerate(d.get("nextEvolutions", [])):
        lines.append(f'n{i} [label="{esc(n["digimon"])}"];')
        lines.append(f'cur -> n{i} [label="{short(n.get("condition", ""))}"];')
    lines.append("}")
    return "\n".join(lines)


def evo_card(evo, key_prefix):
    # Presenta una evolución como tarjeta con imagen, nivel, requisito y acceso a su árbol.
    with st.container(border=True):
        if evo.get("image"):
            st.image(evo["image"], width=90)
        st.markdown(f"**{evo['digimon']}**")
        if evo.get("level"):
            st.caption(f" Nivel: {evo['level']}")
        cond = evo.get("condition", "")
        st.caption(f" Requisito: {cond}" if cond else " Requisito: no especificado")
        st.button("Ver árbol →", key=f"{key_prefix}_{evo['id']}", on_click=go_to, args=(evo["id"],))


# ---------- Sidebar ----------
# El sidebar contiene navegación y filtros que controlan la búsqueda y el contenido.
st.title(" Árbol de evoluciones Digimon")

with st.sidebar:
    st.button(
        " Ir al inicio", on_click=go_home, use_container_width=True,
        disabled=st.session_state.current_id is None,
    )
    st.header("Elige un Digimon")

    filter_by_type = st.checkbox(
        "Filtrar por tipo",
        help="Reduce la lista de búsqueda a los Digimon de los tipos elegidos.",
    )
    available = sorted(names)
    index, failed = None, 0
    if filter_by_type:
        with st.spinner("Indexando datos (solo la primera vez, puede tardar ~1 min)..."):
            index, failed = build_index(tuple(sorted(id_to_name)))
        all_types = sorted({t for e in index.values() for t in e["types"]})
        selected_types = st.multiselect("Tipos", all_types, placeholder="Elige uno o más tipos")
        if selected_types:
            wanted = set(selected_types)
            available = sorted(
                id_to_name[i] for i, e in index.items() if wanted.intersection(e["types"])
            )
            st.caption(f"{len(available)} Digimon con {'alguno de estos tipos' if len(wanted) > 1 else 'este tipo'}")
        if failed:
            st.warning(f"{failed} Digimon no se pudieron indexar (error de red).")
            st.button("Reintentar indexado", on_click=clear_type_index)

    # El Digimon actual siempre debe estar en la lista; si no, el selector se vacía.
    current_name = id_to_name.get(st.session_state.current_id)
    if current_name and current_name not in available:
        available = sorted(available + [current_name])

    st.selectbox(
        "Buscar por nombre",
        [""] + available,
        key="choice",
        format_func=lambda x: x or "— selecciona —",
        on_change=on_choice_change,
    )
    filter_levels = st.checkbox(
        "Filtrar por nivel", value=True,
        help="Las fases anteriores solo muestran niveles menores y las siguientes solo niveles mayores.",
    )
    st.caption(f"{len(all_digimon)} Digimon disponibles · datos de digi-api.com")

# ---------- Contenido ----------
if st.session_state.current_id is None:
    # Sin un Digimon seleccionado, se muestra la portada con filtros, análisis y galería.
    if index is None:
        with st.spinner("Indexando datos (solo la primera vez, puede tardar ~1 min)..."):
            index, failed = build_index(tuple(sorted(id_to_name)))
        if failed:
            st.warning(f"{failed} Digimon no se pudieron indexar (error de red).")
            st.button("Reintentar indexado", on_click=clear_type_index, key="retry_landing")

    st.info("Elige un Digimon en la barra lateral o en la galería para ver sus evoluciones.")
    show_about()

    # Respeta el filtro de tipo del sidebar (si está activo).
    visible_ids = {names[n] for n in available}
    years = {i: index[i]["year"] for i in visible_ids if i in index}
    dated = {i: y for i, y in years.items() if y is not None}

    st.subheader(" Digimon por año de lanzamiento")
    y_min, y_max = (min(dated.values()), max(dated.values())) if dated else (0, 0)
    year_range = (y_min, y_max)
    if not dated:
        st.write("No hay datos de año de lanzamiento para mostrar.")
    else:
        if y_min < y_max:
            year_range = st.slider("Rango de años", y_min, y_max, (y_min, y_max))

        counts = pd.Series(dated).value_counts().reindex(range(y_min, y_max + 1), fill_value=0)
        in_range = np.array([year_range[0] <= y <= year_range[1] for y in counts.index])
        chart_df = pd.DataFrame({
            "Año": counts.index.astype(str),
            "En rango": np.where(in_range, counts.values, 0),
            "Fuera de rango": np.where(in_range, 0, counts.values),
        })
        # st.bar_chart (nativo de Streamlit): al pasar el mouse muestra año y cantidad exacta.
        st.bar_chart(
            chart_df, x="Año", y=["En rango", "Fuera de rango"],
            color=[DIGIMON_ORANGE, DIGIMON_CYAN],
            x_label="Año de lanzamiento", y_label="N° de Digimon",
        )
        st.caption(
            f"{len(dated)} Digimon con año de lanzamiento · "
            f"{len(years) - len(dated)} sin dato · en naranja, el rango seleccionado"
        )

    # Galería: Digimon del rango (los sin año solo si el rango es completo).
    full_range = year_range == (y_min, y_max)
    gallery_ids = [
        i for i in visible_ids
        if (years.get(i) is not None and year_range[0] <= years[i] <= year_range[1])
        or (full_range and years.get(i) is None)
    ]
    gallery_ids.sort(key=lambda i: id_to_name[i].lower())

    show_analysis(build_df(gallery_ids, index, years))

    st.subheader(f" Galería de Digimon ({len(gallery_ids)})")
    PAGE_SIZE, COLS = 20, 5
    # Divide la galería en páginas para evitar cargar demasiadas tarjetas a la vez.
    pages = max(1, -(-len(gallery_ids) // PAGE_SIZE))
    st.session_state.gal_page = min(max(st.session_state.get("gal_page", 1), 1), pages)
    page = st.number_input("Página", min_value=1, max_value=pages, step=1, key="gal_page")
    chunk = gallery_ids[(page - 1) * PAGE_SIZE : page * PAGE_SIZE]
    for row_start in range(0, len(chunk), COLS):
        cols = st.columns(COLS)
        for col, i in zip(cols, chunk[row_start : row_start + COLS]):
            with col:
                with st.container(border=True):
                    if id_to_image.get(i):
                        st.image(id_to_image[i], width=90)
                    st.markdown(f"**{id_to_name[i]}**")
                    if years.get(i):
                        st.caption(f" {years[i]}")
                    st.button("Ver árbol →", key=f"gal_{i}", on_click=go_to, args=(i,))
    st.stop()

# Con un Digimon seleccionado, carga su ficha completa y prepara el árbol detallado.
d = get_digimon(st.session_state.current_id)

_ranks = [level_rank(l["level"]) for l in d.get("levels", [])]
_ranks = [r for r in _ranks if r is not None]
current_rank = max(_ranks) if _ranks else None

prev = filter_evolutions(d.get("priorEvolutions", []), current_rank, "prev", filter_levels)
nxt = filter_evolutions(d.get("nextEvolutions", []), current_rank, "next", filter_levels)
d_view = dict(d, priorEvolutions=prev, nextEvolutions=nxt)

head_l, head_r = st.columns([1, 3])
with head_l:
    if d.get("images"):
        st.image(d["images"][0]["href"], width=200)
with head_r:
    st.header(d["name"])
    levels = ", ".join(l["level"] for l in d.get("levels", [])) or "—"
    types = ", ".join(t["type"] for t in d.get("types", [])) or "—"
    attrs = ", ".join(a["attribute"] for a in d.get("attributes", [])) or "—"
    st.write(f"**Nivel:** {levels}  \n**Tipo:** {types}  \n**Atributo:** {attrs}")
    descriptions = d.get("descriptions", [])
    desc = next((x["description"] for x in descriptions if x.get("language") == "en_us"), None)
    if not desc:
        desc = next((x["description"] for x in descriptions if x.get("description")), None)
    if desc:
        st.caption(desc)

with st.expander(" Datos adicionales de digi-api.com"):
    fields = ", ".join(field["field"] for field in d.get("fields", [])) or "—"
    skills = ", ".join(skill["skill"] for skill in d.get("skills", [])) or "—"
    st.write(f"**Año de lanzamiento:** {d.get('releaseDate') or '—'}")
    st.write(f"**Campos:** {fields}")
    st.write(f"**Habilidades:** {skills}")
    st.write(f"**Anticuerpo X:** {'Sí' if d.get('xAntibody') else 'No'}")

st.subheader(" Árbol")
st.graphviz_chart(build_graph(d_view), use_container_width=True)

col_prev, col_next = st.columns(2)

with col_prev:
    st.subheader("⬅️ Fases anteriores")
    if not prev:
        st.write("No tiene fases anteriores.")
    for e in prev:
        evo_card(e, "prev")

with col_next:
    st.subheader("➡️ Fases siguientes")
    if not nxt:
        st.write("No tiene fases siguientes.")
    for e in nxt:
        evo_card(e, "next")