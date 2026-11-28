import os
import tempfile
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
from pyvis.network import Network
from graphsupport import cargar_grafo, responder, nodos_de


st.set_page_config(page_title="GraphSupport - Soporte Inteligente", layout="wide")


@st.cache_resource
def obtener_grafo():
    return cargar_grafo("data")


G, info = obtener_grafo()

# Barra lateral
st.sidebar.title("GraphSupport")
st.sidebar.caption("Sistema inteligente de soporte técnico")

activos_opciones = ["Todos"] + sorted(nodos_de(G, "Activo TI"))
sel_activo = st.sidebar.selectbox("Activo TI (Servidor / Red)", activos_opciones)

fallas_map = {"Todas": "Todas"}
for fid in sorted(nodos_de(G, "Falla")):
    fallas_map[f"{G.nodes[fid]['nombre']} ({fid})"] = fid
sel_falla_label = st.sidebar.selectbox("Tipo de falla", list(fallas_map.keys()))
sel_falla = fallas_map[sel_falla_label]

sel_inc = st.sidebar.text_input("Identificador de incidente (ej. INC-2041)", "")

st.sidebar.divider()
st.sidebar.subheader("Estadísticas del grafo")
st.sidebar.write(f"**Nodos:** {info['nodos']}")
st.sidebar.write(f"**Relaciones:** {info['relaciones']} ({info['derivadas']} derivadas)")
if not info["violaciones"]:
    st.sidebar.success("Reglas de ontología: Sin violaciones")
else:
    st.sidebar.error(f"Violaciones: {len(info['violaciones'])}")

# Área principal
st.title("GraphSupport – Base de Conocimiento de Soporte Técnico")
consulta = st.text_input(
    "Escribe tu consulta en lenguaje natural:",
    value="Mostrar incidentes de conectividad relacionados con el servidor SRV-12",
)

res = responder(G, consulta, filtro_activo=sel_activo, filtro_falla=sel_falla, filtro_incidente=sel_inc)

if res["estado"] in ("inexistente", "sin_resultados"):
    st.error(res["mensaje"])
elif res["estado"] == "ambigua":
    st.warning(res["mensaje"])
elif res["estado"] == "similares":
    st.warning(res["mensaje"])

st.caption(f"Resultados encontrados: **{len(res['incidentes'])}** incidente(s) en **{res['tiempo_ms']:.2f} ms**")

tab1, tab2, tab3, tab4 = st.tabs(["Incidentes", "Soluciones y procedimientos", "Técnicos", "Grafo"])

with tab1:
    if res["incidentes"]:
        df_inc = pd.DataFrame(res["incidentes"])
        cols_mostrar = ["id", "fecha_apertura", "prioridad", "estado", "activo", "sintomas", "falla", "solucion", "tecnico"]
        if "similitud" in df_inc.columns:
            cols_mostrar.append("similitud")
        st.dataframe(df_inc[cols_mostrar], use_container_width=True, hide_index=True)

        if any(x["solucion"] == "Sin solución aún" for x in res["incidentes"]):
            st.info("Los incidentes encontrados todavía no tienen una solución documentada.")
    else:
        st.write("No hay incidentes para mostrar.")

with tab2:
    if res["soluciones"]:
        df_sol = pd.DataFrame(res["soluciones"])
        st.dataframe(df_sol, use_container_width=True, hide_index=True)
    else:
        st.write("No hay soluciones documentadas asociadas a esta consulta.")

with tab3:
    if res["tecnicos"]:
        for t in res["tecnicos"]:
            etiqueta_exp = " ⭐ **EXPERTO (Regla R4)**" if t["experto"] else ""
            st.markdown(f"- **{t['nombre']}** ({t['id']}) — Área: {t['area']} | Casos cerrados en esta falla: **{t['casos_cerrados']}**{etiqueta_exp}")
    else:
        st.write("No hay técnicos asociados.")

with tab4:
    if res["nodos_subgrafo"]:
        st.markdown(
            "🟡 **Síntoma** &nbsp;|&nbsp; 🔴 **Falla** &nbsp;|&nbsp; 🟣 **Procedimiento** &nbsp;|&nbsp; "
            "🟢 **Solución** &nbsp;|&nbsp; 🟠 **Incidente** &nbsp;|&nbsp; 🔵 **Técnico / Activo TI** &nbsp;|&nbsp; "
            "--- 🔴 *Línea roja discontinua: relación derivada `experto_en`*"
        )
        sub = G.subgraph(res["nodos_subgrafo"])
        net = Network(height="640px", width="100%", directed=True, bgcolor="#ffffff", font_color="#111111")
        net.set_options("""
        {
          "nodes": {
            "shape": "box",
            "margin": 10,
            "borderWidth": 2,
            "font": { "size": 14, "face": "arial", "bold": true }
          },
          "edges": {
            "arrows": { "to": { "enabled": true, "scaleFactor": 0.7 } },
            "font": {
              "size": 11,
              "align": "horizontal",
              "background": "rgba(255, 255, 255, 0.85)",
              "strokeWidth": 0
            },
            "smooth": { "enabled": true, "type": "dynamic" }
          },
          "physics": {
            "enabled": true,
            "barnesHut": {
              "gravitationalConstant": -8000,
              "centralGravity": 0.1,
              "springLength": 230,
              "springConstant": 0.02,
              "damping": 0.4,
              "avoidOverlap": 1
            },
            "stabilization": { "iterations": 200 }
          },
          "interaction": {
            "hover": true,
            "navigationButtons": true
          }
        }
        """)
        colores_clase = {
            "Incidente": "#f5cba7",
            "Activo TI": "#aed6f1",
            "Falla": "#f5b7b1",
            "Sintoma": "#f9e79f",
            "Solucion": "#a9dfbf",
            "Procedimiento": "#d2b4de",
            "Tecnico": "#a3e4d7",
            "Cliente": "#d5dbdb",
        }
        for n, d in sub.nodes(data=True):
            clase = d.get("clase", "")
            etiqueta = d.get("etiqueta", n)
            if etiqueta != n:
                etiqueta = f"{n}\n({etiqueta})" if clase == "Procedimiento" else etiqueta
            net.add_node(
                n,
                label=etiqueta,
                title=f"Clase: {clase} | ID: {n}",
                color={
                    "background": colores_clase.get(clase, "#cccccc"),
                    "border": "#333333"
                },
            )
        for u, v, d in sub.edges(data=True):
            es_der = d.get("derivada", False)
            net.add_edge(
                u,
                v,
                label=d.get("relacion", ""),
                color="#c0392b" if es_der else "#5d6d7e",
                dashes=es_der,
                width=2.5 if es_der else 1.2,
            )

        html_grafo = net.generate_html()
        components.html(html_grafo, height=660)
    else:
        st.write("No hay subgrafo para visualizar.")
