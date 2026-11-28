import os
import re
import time
import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

ARCHIVOS_CLASES = {
    "incidentes.csv": "Incidente",
    "activos.csv": "Activo TI",
    "fallas.csv": "Falla",
    "sintomas.csv": "Sintoma",
    "soluciones.csv": "Solucion",
    "procedimientos.csv": "Procedimiento",
    "tecnicos.csv": "Tecnico",
    "clientes.csv": "Cliente",
}

DOMINIO_RANGO = {
    "ocurre_en": ("Incidente", "Activo TI"),
    "presenta_sintoma": ("Incidente", "Sintoma"),
    "clasificado_como": ("Incidente", "Falla"),
    "indica": ("Sintoma", "Falla"),
    "resuelto_con": ("Incidente", "Solucion"),
    "sigue_procedimiento": ("Solucion", "Procedimiento"),
    "aplica_a": ("Procedimiento", "Falla"),
    "atendido_por": ("Incidente", "Tecnico"),
    "experto_en": ("Tecnico", "Falla"),
    "pertenece_a": ("Activo TI", "Cliente"),
    "conectado_a": ("Activo TI", "Activo TI"),
}

PRIORIDADES_VALIDAS = {"Baja", "Media", "Alta", "Crítica"}

SINONIMOS_FALLAS = {
    "FAL-01": ["conectividad", "red", "conexion", "conexión", "paquetes", "timeout", "acceso"],
    "FAL-02": ["disco", "almacenamiento", "espacio", "volumen", "particion", "partición", "logs"],
    "FAL-03": ["detenido", "proceso", "aplicacion", "aplicación"],
}


def normalizar_id(valor: str) -> str:
    if not isinstance(valor, str):
        return ""
    v = valor.strip()
    m = re.match(r"^([a-zA-Z]+)-?(\d+)$", v)
    if m:
        return f"{m.group(1).upper()}-{m.group(2)}"
    return v


def normalizar_prioridad(valor: str) -> str:
    if not isinstance(valor, str):
        return ""
    limpio = valor.strip().lower()
    mapa = {"baja": "Baja", "media": "Media", "alta": "Alta", "critica": "Crítica", "crítica": "Crítica"}
    return mapa.get(limpio, valor.strip())


def nodos_de(G: nx.MultiDiGraph, clase: str) -> list:
    return [n for n, d in G.nodes(data=True) if d.get("clase") == clase]


def vecinos(G: nx.MultiDiGraph, nodo: str, relacion: str) -> list:
    res = []
    if nodo not in G:
        return res
    for _, dest, data in G.out_edges(nodo, data=True):
        if data.get("relacion") == relacion:
            res.append(dest)
    return res


def derivar_expertos(G: nx.MultiDiGraph, umbral: int = 3) -> list:
    cuenta = {}
    for inc in nodos_de(G, "Incidente"):
        if G.nodes[inc].get("estado") != "Cerrado":
            continue
        for t in vecinos(G, inc, "atendido_por"):
            for f in vecinos(G, inc, "clasificado_como"):
                cuenta[(t, f)] = cuenta.get((t, f), 0) + 1
    derivadas = []
    for (t, f), n in cuenta.items():
        if n >= umbral:
            G.add_edge(t, f, relacion="experto_en", derivada=True, casos=n)
            derivadas.append((t, f, n))
    return derivadas


def validar_reglas(G: nx.MultiDiGraph) -> list:
    violaciones = []

    # R1: Todo incidente tiene un activo TI y una falla
    for inc in nodos_de(G, "Incidente"):
        if not vecinos(G, inc, "ocurre_en"):
            violaciones.append(f"R1: {inc} no tiene Activo TI (ocurre_en)")
        if not vecinos(G, inc, "clasificado_como"):
            violaciones.append(f"R1: {inc} no tiene Falla (clasificado_como)")

    # R2: Una solución validada requiere un incidente cerrado revisado por un técnico
    for sol in nodos_de(G, "Solucion"):
        if G.nodes[sol].get("estado_validacion") == "Validada":
            valida = False
            for inc, _, data in G.in_edges(sol, data=True):
                if data.get("relacion") == "resuelto_con":
                    if G.nodes[inc].get("estado") == "Cerrado" and vecinos(G, inc, "atendido_por"):
                        valida = True
                        break
            if not valida:
                violaciones.append(f"R2: {sol} marcada como Validada sin incidente cerrado atendido por técnico")

    # R3: Las relaciones solo unen las clases permitidas
    for u, v, data in G.edges(data=True):
        rel = data.get("relacion")
        if rel in DOMINIO_RANGO:
            dom_esp, ran_esp = DOMINIO_RANGO[rel]
            dom_real = G.nodes[u].get("clase")
            ran_real = G.nodes[v].get("clase")
            if dom_real != dom_esp or ran_real != ran_esp:
                violaciones.append(f"R3: Relación {rel} inválida entre {u} ({dom_real}) y {v} ({ran_real})")

    # R5: Prioridad válida
    for inc in nodos_de(G, "Incidente"):
        prio = G.nodes[inc].get("prioridad")
        if prio not in PRIORIDADES_VALIDAS:
            violaciones.append(f"R5: {inc} tiene prioridad inválida: {prio}")

    return violaciones


def cargar_grafo(carpeta_data: str = "data"):
    G = nx.MultiDiGraph()
    bitacora = []
    duplicados = []

    for archivo, clase in ARCHIVOS_CLASES.items():
        ruta = os.path.join(carpeta_data, archivo)
        try:
            df = pd.read_csv(ruta, dtype=str, encoding="utf-8").fillna("")
        except UnicodeDecodeError:
            df = pd.read_csv(ruta, dtype=str, encoding="latin-1").fillna("")
        for idx, row in df.iterrows():
            raw_id = row["id"]
            nid = normalizar_id(raw_id)
            if nid != raw_id:
                bitacora.append((archivo, raw_id, nid))

            if nid in G:
                duplicados.append(nid)
                continue

            props = {}
            for col in df.columns:
                if col == "id":
                    continue
                val_orig = row[col]
                val_limpio = val_orig.strip()
                if col == "prioridad":
                    val_norm = normalizar_prioridad(val_limpio)
                    if val_norm != val_orig:
                        bitacora.append((archivo, val_orig, val_norm))
                    val_limpio = val_norm
                elif val_limpio != val_orig:
                    bitacora.append((archivo, val_orig, val_limpio))
                props[col] = val_limpio

            etiqueta = props.get("nombre") or props.get("titulo") or nid
            G.add_node(nid, clase=clase, etiqueta=etiqueta, **props)

    ruta_rel = os.path.join(carpeta_data, "relaciones.csv")
    try:
        df_rel = pd.read_csv(ruta_rel, dtype=str, encoding="utf-8").fillna("")
    except UnicodeDecodeError:
        df_rel = pd.read_csv(ruta_rel, dtype=str, encoding="latin-1").fillna("")
    for _, row in df_rel.iterrows():
        orig_raw, rel_raw, dest_raw = row["origen"], row["relacion"], row["destino"]
        orig = normalizar_id(orig_raw)
        rel = rel_raw.strip()
        dest = normalizar_id(dest_raw)

        if orig != orig_raw:
            bitacora.append(("relaciones.csv", orig_raw, orig))
        if rel != rel_raw:
            bitacora.append(("relaciones.csv", rel_raw, rel))
        if dest != dest_raw:
            bitacora.append(("relaciones.csv", dest_raw, dest))

        if orig in G and dest in G:
            G.add_edge(orig, dest, relacion=rel, derivada=False)

    derivadas = derivar_expertos(G, umbral=3)
    violaciones = validar_reglas(G)
    for dup in duplicados:
        violaciones.append(f"R5: ID duplicado detectado: {dup}")

    info = {
        "nodos": G.number_of_nodes(),
        "relaciones": G.number_of_edges(),
        "derivadas": len(derivadas),
        "correcciones": bitacora,
        "violaciones": violaciones,
    }
    return G, info


def construir_indice_tfidf(G: nx.MultiDiGraph):
    incs = nodos_de(G, "Incidente")
    descripciones = [G.nodes[i].get("descripcion", "") for i in incs]
    stop_es = ["el", "la", "los", "las", "un", "una", "de", "del", "en", "con", "por", "para", "y", "a", "es", "esta", "no", "se", "tengo", "problema", "servidor"]
    vec = TfidfVectorizer(
        strip_accents="unicode",
        lowercase=True,
        ngram_range=(1, 2),
        sublinear_tf=True,
        stop_words=stop_es,
    )
    matriz = vec.fit_transform(descripciones)
    return vec, matriz, incs


def interpretar_consulta(G: nx.MultiDiGraph, texto: str):
    texto_norm = re.sub(r"\b([a-zA-Z]{2,4})-?(\d{2,4})\b", lambda m: f"{m.group(1).upper()}-{m.group(2)}", texto)
    filtros = {"incidente": None, "activo": None, "falla": None, "tecnico": None}
    inexistentes = []

    # Buscar identificadores explícitos
    tokens_id = re.findall(r"\b(?:INC|SRV|SW|RT|SOL|PROC|TEC|CLI)(?:-[A-Z]+)?-\d+\b", texto_norm)
    for tid in tokens_id:
        if tid not in G:
            inexistentes.append(tid)
        else:
            clase = G.nodes[tid].get("clase")
            if clase == "Incidente":
                filtros["incidente"] = tid
            elif clase == "Activo TI":
                filtros["activo"] = tid

    # Buscar técnicos por nombre
    t_lower = texto_norm.lower()
    for tid in nodos_de(G, "Tecnico"):
        nombre = G.nodes[tid].get("nombre", "").lower()
        if nombre and nombre in t_lower:
            filtros["tecnico"] = tid

    # Buscar fallas por nombre o sinónimos
    for fid in nodos_de(G, "Falla"):
        nombre_f = G.nodes[fid].get("nombre", "").lower()
        if nombre_f in t_lower:
            filtros["falla"] = fid
            break
        for sin in SINONIMOS_FALLAS.get(fid, []):
            if re.search(rf"\b{re.escape(sin)}\b", t_lower):
                filtros["falla"] = fid
                break
        if filtros["falla"]:
            break

    return filtros, inexistentes


def _detalles_incidente(G: nx.MultiDiGraph, inc: str) -> dict:
    d = G.nodes[inc]
    activos = vecinos(G, inc, "ocurre_en")
    sintomas = [G.nodes[s]["nombre"] for s in vecinos(G, inc, "presenta_sintoma")]
    fallas_ids = vecinos(G, inc, "clasificado_como")
    fallas = [G.nodes[f]["nombre"] for f in fallas_ids]
    sols = vecinos(G, inc, "resuelto_con")
    tecs_ids = vecinos(G, inc, "atendido_por")
    tecs = [G.nodes[t]["nombre"] for t in tecs_ids]

    procs = []
    for s in sols:
        for p in vecinos(G, s, "sigue_procedimiento"):
            # Regla R6: no recomendar procedimientos obsoletos
            if G.nodes[p].get("estado", "").lower() != "obsoleto":
                procs.append(f"{p} ({G.nodes[p]['titulo']})")

    return {
        "id": inc,
        "fecha_apertura": d.get("fecha_apertura", ""),
        "prioridad": d.get("prioridad", ""),
        "estado": d.get("estado", ""),
        "descripcion": d.get("descripcion", ""),
        "activo": ", ".join(activos),
        "sintomas": ", ".join(sintomas),
        "falla_id": fallas_ids[0] if fallas_ids else "",
        "falla": ", ".join(fallas),
        "solucion": sols[0] if sols else "Sin solución aún",
        "solucion_desc": G.nodes[sols[0]]["descripcion"] if sols else "—",
        "procedimiento": ", ".join(procs) if procs else "—",
        "tecnico_id": tecs_ids[0] if tecs_ids else "",
        "tecnico": ", ".join(tecs),
    }


def responder(G: nx.MultiDiGraph, texto: str, filtro_activo: str = None, filtro_falla: str = None, filtro_incidente: str = None):
    t0 = time.perf_counter()
    filtros, inexistentes = interpretar_consulta(G, texto)

    if filtro_activo and filtro_activo != "Todos":
        filtros["activo"] = filtro_activo
    if filtro_falla and filtro_falla != "Todas":
        filtros["falla"] = filtro_falla
    if filtro_incidente and filtro_incidente.strip():
        iid = normalizar_id(filtro_incidente.strip())
        if iid not in G:
            inexistentes.append(iid)
        else:
            filtros["incidente"] = iid

    if inexistentes:
        ms = (time.perf_counter() - t0) * 1000
        return {
            "estado": "inexistente",
            "mensaje": f"No existe en el grafo: {', '.join(inexistentes)}. Verifique el identificador.",
            "filtros": filtros,
            "incidentes": [],
            "soluciones": [],
            "tecnicos": [],
            "nodos_subgrafo": [],
            "tiempo_ms": ms,
        }

    hay_filtros = any(filtros.values())
    incidentes_res = []
    estado = "ok"
    mensaje = ""

    if hay_filtros:
        candidatos = nodos_de(G, "Incidente")
        if filtros["incidente"]:
            candidatos = [i for i in candidatos if i == filtros["incidente"]]
        if filtros["activo"]:
            candidatos = [i for i in candidatos if filtros["activo"] in vecinos(G, i, "ocurre_en")]
        if filtros["falla"]:
            candidatos = [i for i in candidatos if filtros["falla"] in vecinos(G, i, "clasificado_como")]
        if filtros["tecnico"]:
            candidatos = [i for i in candidatos if filtros["tecnico"] in vecinos(G, i, "atendido_por")]

        candidatos.sort(key=lambda x: G.nodes[x].get("fecha_apertura", ""))
        incidentes_res = [_detalles_incidente(G, i) for i in candidatos]

        if not incidentes_res:
            estado = "sin_resultados"
            mensaje = "No se encontraron incidentes con esos criterios."
    else:
        # Búsqueda por similitud TF-IDF
        vec, matriz, incs = construir_indice_tfidf(G)
        q_vec = vec.transform([texto])
        sims = cosine_similarity(q_vec, matriz).ravel()
        orden = sims.argsort()[::-1]
        mejor_sim = float(sims[orden[0]]) if len(orden) > 0 else 0.0

        if mejor_sim < 0.18:
            ms = (time.perf_counter() - t0) * 1000
            return {
                "estado": "ambigua",
                "mensaje": "La consulta es ambigua: indique un identificador (INC-####), un servidor (SRV-##) o un tipo de falla (conectividad, disco, servicio).",
                "filtros": filtros,
                "incidentes": [],
                "soluciones": [],
                "tecnicos": [],
                "nodos_subgrafo": [],
                "tiempo_ms": ms,
            }

        estado = "similares"
        mensaje = "No se reconoció servidor, falla ni identificador; se muestran los casos más parecidos por texto. Precise la consulta para mejores resultados."
        for idx in orden:
            if sims[idx] >= 0.18:
                det = _detalles_incidente(G, incs[idx])
                det["similitud"] = round(float(sims[idx]), 2)
                incidentes_res.append(det)

    # Agrupar soluciones y procedimientos
    sol_map = {}
    for det in incidentes_res:
        sid = det["solucion"]
        if sid != "Sin solución aún":
            if sid not in sol_map:
                sol_map[sid] = {
                    "id": sid,
                    "descripcion": det["solucion_desc"],
                    "procedimiento": det["procedimiento"],
                    "casos": 0,
                }
            sol_map[sid]["casos"] += 1
    soluciones_res = sorted(sol_map.values(), key=lambda x: x["casos"], reverse=True)

    # Identificar técnicos y expertos (R4)
    fallas_inv = {det["falla_id"] for det in incidentes_res if det["falla_id"]}
    tecs_inv = {det["tecnico_id"] for det in incidentes_res if det["tecnico_id"]}
    tecnicos_res = []
    for tid in tecs_inv:
        t_data = G.nodes[tid]
        es_experto = False
        casos_cerrados = 0
        for fid in fallas_inv:
            # Contar casos cerrados del técnico en esa falla
            c = sum(
                1
                for i in nodos_de(G, "Incidente")
                if G.nodes[i].get("estado") == "Cerrado"
                and tid in vecinos(G, i, "atendido_por")
                and fid in vecinos(G, i, "clasificado_como")
            )
            casos_cerrados += c
            for _, dest, edata in G.out_edges(tid, data=True):
                if dest == fid and edata.get("relacion") == "experto_en":
                    es_experto = True
        tecnicos_res.append({
            "id": tid,
            "nombre": t_data.get("nombre", tid),
            "area": t_data.get("area", ""),
            "casos_cerrados": casos_cerrados,
            "experto": es_experto,
        })
    tecnicos_res.sort(key=lambda x: (x["experto"], x["casos_cerrados"]), reverse=True)

    # Nodos para el subgrafo
    nodos_sub = set()
    for det in incidentes_res:
        inc = det["id"]
        nodos_sub.add(inc)
        for rel in ["ocurre_en", "presenta_sintoma", "clasificado_como", "resuelto_con", "atendido_por"]:
            for v in vecinos(G, inc, rel):
                nodos_sub.add(v)
                if rel == "resuelto_con":
                    for p in vecinos(G, v, "sigue_procedimiento"):
                        if G.nodes[p].get("estado", "").lower() != "obsoleto":
                            nodos_sub.add(p)

    ms = (time.perf_counter() - t0) * 1000
    return {
        "estado": estado,
        "mensaje": mensaje,
        "filtros": filtros,
        "incidentes": incidentes_res,
        "soluciones": soluciones_res,
        "tecnicos": tecnicos_res,
        "nodos_subgrafo": list(nodos_sub),
        "tiempo_ms": ms,
    }


def dibujar_grafo(G: nx.MultiDiGraph, ruta_salida: str, nodos_filtro: list = None, titulo: str = "Grafo de conocimiento"):
    sub = G.subgraph(nodos_filtro) if nodos_filtro else G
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
    colores = [colores_clase.get(sub.nodes[n].get("clase"), "#eeeeee") for n in sub.nodes()]
    etiquetas = {n: sub.nodes[n].get("etiqueta", n) for n in sub.nodes()}

    plt.figure(figsize=(13, 8))
    pos = nx.spring_layout(sub, seed=42, k=1.4)
    nx.draw_networkx_nodes(sub, pos, node_color=colores, node_size=1800, edgecolors="#333333")
    nx.draw_networkx_labels(sub, pos, labels=etiquetas, font_size=8, font_weight="bold")

    aristas_normales = [(u, v) for u, v, d in sub.edges(data=True) if not d.get("derivada")]
    aristas_derivadas = [(u, v) for u, v, d in sub.edges(data=True) if d.get("derivada")]

    nx.draw_networkx_edges(sub, pos, edgelist=aristas_normales, edge_color="#5d6d7e", arrows=True, arrowsize=15)
    if aristas_derivadas:
        nx.draw_networkx_edges(
            sub, pos, edgelist=aristas_derivadas, edge_color="red", style="dashed", width=2, arrows=True, arrowsize=18
        )

    edge_labels = {(u, v): d.get("relacion", "") for u, v, d in sub.edges(data=True)}
    nx.draw_networkx_edge_labels(sub, pos, edge_labels=edge_labels, font_size=6)

    plt.title(titulo)
    plt.axis("off")
    plt.tight_layout()
    os.makedirs(os.path.dirname(ruta_salida), exist_ok=True)
    plt.savefig(ruta_salida, dpi=150)
    plt.close()


if __name__ == "__main__":
    G, info = cargar_grafo("data")
    print(f"{info['nodos']} nodos, {info['relaciones']} relaciones")
    print("Violaciones de reglas:", "ninguna" if not info["violaciones"] else info["violaciones"])
    print(f"Correcciones de limpieza registradas: {len(info['correcciones'])}")