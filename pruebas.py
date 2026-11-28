import os
import json
import time
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from graphsupport import (
    cargar_grafo,
    responder,
    nodos_de,
    vecinos,
    validar_reglas,
    dibujar_grafo,
)


def evaluar_leave_one_out(G):
    cerrados = [i for i in nodos_de(G, "Incidente") if G.nodes[i].get("estado") == "Cerrado"]
    cerrados.sort()
    hit1 = 0
    hit3 = 0
    detalles = []

    for i_eval in cerrados:
        sol_real = vecinos(G, i_eval, "resuelto_con")[0]
        otros = [i for i in cerrados if i != i_eval]
        desc_otros = [G.nodes[i]["descripcion"] for i in otros]
        desc_eval = G.nodes[i_eval]["descripcion"]

        stop_es = ["el", "la", "los", "las", "un", "una", "de", "del", "en", "con", "por", "para", "y", "a", "es", "esta", "no", "se", "tengo", "problema", "servidor"]
        vec = TfidfVectorizer(strip_accents="unicode", lowercase=True, ngram_range=(1, 2), sublinear_tf=True, stop_words=stop_es)
        m = vec.fit_transform(desc_otros + [desc_eval])
        sims = cosine_similarity(m[-1], m[:-1]).ravel()
        orden = sims.argsort()[::-1]

        top3_incs = [otros[idx] for idx in orden[:3]]
        top3_sols = [vecinos(G, inc, "resuelto_con")[0] for inc in top3_incs]

        acierto1 = top3_sols[0] == sol_real
        acierto3 = sol_real in top3_sols
        if acierto1:
            hit1 += 1
        if acierto3:
            hit3 += 1

        detalles.append({
            "incidente": i_eval,
            "solucion_real": sol_real,
            "caso_mas_parecido": top3_incs[0],
            "top3_soluciones": top3_sols,
            "hit1": acierto1,
        })

    return hit1, hit3, len(cerrados), detalles


def main():
    t_carga_ini = time.perf_counter()
    G, info = cargar_grafo("data")
    t_carga_ms = (time.perf_counter() - t_carga_ini) * 1000

    print(f"Grafo: {info['nodos']} nodos, {info['relaciones']} relaciones ({info['derivadas']} derivadas)")
    print("Violaciones de reglas en los datos:", "ninguna" if not info["violaciones"] else info["violaciones"])

    # Generar figuras estáticas para el reporte
    dibujar_grafo(G, "figuras/grafo_completo.png", titulo="Grafo de conocimiento completo (35 nodos, 75 relaciones)")
    res_srv12 = responder(G, "Mostrar incidentes de conectividad relacionados con el servidor SRV-12")
    dibujar_grafo(G, "figuras/subgrafo_srv12.png", res_srv12["nodos_subgrafo"], "Resultado de la consulta: incidentes de conectividad en SRV-12")
    res_srv07 = responder(G, "¿Quién puede ayudarme con disco lleno en SRV-07 y cómo se resolvió antes?")
    dibujar_grafo(G, "figuras/subgrafo_srv07.png", res_srv07["nodos_subgrafo"], "Resultado de la consulta: disco lleno en SRV-07")

    pruebas = []

    # Prueba 1
    r1 = responder(G, "Mostrar incidentes de conectividad relacionados con el servidor SRV-12")
    ids1 = [x["id"] for x in r1["incidentes"]]
    ok1 = ids1 == ["INC-2041", "INC-2063", "INC-2087", "INC-2115", "INC-2175"]
    pruebas.append(("Prueba 1: Consulta válida (ejemplo obligatorio)", ok1))

    # Prueba 2
    r2 = responder(G, "Mostrar incidentes de red del servidor srv12")
    ids2 = [x["id"] for x in r2["incidentes"]]
    ok2 = ids2 == ["INC-2041", "INC-2063", "INC-2087", "INC-2115", "INC-2175"]
    pruebas.append(("Prueba 2: Consulta similar (otra redacción y 'srv12')", ok2))

    # Prueba 3
    r3 = responder(G, "el sistema de facturación no funciona y el servicio está caído")
    ids3 = [x["id"] for x in r3["incidentes"]]
    ok3 = r3["estado"] == "similares" and len(ids3) > 0 and ids3[0] == "INC-2140"
    pruebas.append(("Prueba 3: Consulta similar en texto libre (sin servidor ni falla reconocibles)", ok3))

    # Prueba 4
    r4 = responder(G, "Tengo un problema con un servidor")
    ok4 = r4["estado"] == "ambigua"
    pruebas.append(("Prueba 4: Consulta ambigua", ok4))

    # Prueba 5
    r5 = responder(G, "Mostrar incidentes del servidor SRV-99")
    ok5 = r5["estado"] == "inexistente" and "SRV-99" in r5["mensaje"]
    pruebas.append(("Prueba 5: Información inexistente", ok5))

    # Prueba 6
    r6 = responder(G, "¿Quién puede ayudarme con disco lleno en SRV-07 y cómo se resolvió antes?")
    ids6 = [x["id"] for x in r6["incidentes"]]
    ok6 = ids6 == ["INC-2102", "INC-2124"] and any(t["nombre"] == "Luis Herrera" and t["experto"] for t in r6["tecnicos"])
    pruebas.append(("Prueba 6: Caso de mayor complejidad (falla + servidor + técnico + procedimiento)", ok6))

    # Prueba 7 (Situación de fallo esperada)
    r7 = responder(G, "expira el tiempo de espera y la latencia es muy alta en el servidor de aplicaciones")
    ids7 = [x["id"] for x in r7["incidentes"]]
    ok7 = "INC-2063" in ids7  # Debe dar False porque la consulta cae en ambigua
    pruebas.append(("Prueba 7: Situación de fallo: sinónimo no cubierto", ok7))

    # Prueba 8 (Integridad de la ontología)
    G_test = G.copy()
    G_test.add_node("INC-9999", clase="Incidente", etiqueta="INC-9999", prioridad="Urgente", estado="Abierto")
    viol8 = validar_reglas(G_test)
    ok8 = any("R1:" in v for v in viol8) and any("R5:" in v for v in viol8)
    pruebas.append(("Prueba 8: Integridad: la ontología rechaza datos incorrectos", ok8))

    exitosas = 0
    for nombre, cumplio in pruebas:
        marca = "Sí" if cumplio else "No"
        if cumplio:
            exitosas += 1
        print(f"[{marca}] {nombre}")

    hit1, hit3, total_eval, detalles_loo = evaluar_leave_one_out(G)

    # Tiempos (200 repeticiones)
    tiempos_filtros = []
    tiempos_sim = []
    for _ in range(200):
        res_f = responder(G, "Mostrar incidentes de conectividad relacionados con el servidor SRV-12")
        tiempos_filtros.append(res_f["tiempo_ms"])
        res_s = responder(G, "el sistema de facturación no funciona y el servicio está caído")
        tiempos_sim.append(res_s["tiempo_ms"])

    print(f"Consultas exitosas: {exitosas}/{len(pruebas)}")
    print(f"Recuperación de soluciones (leave-one-out): Hit@1 {hit1}/{total_eval}, Hit@3 {hit3}/{total_eval}")
    print(f"Tiempo medio de consulta: {np.mean(tiempos_filtros):.2f} ms")

    resultados_json = {
        "grafo": info,
        "consultas_exitosas": f"{exitosas}/{len(pruebas)}",
        "hit_at_1": f"{hit1}/{total_eval}",
        "hit_at_3": f"{hit3}/{total_eval}",
        "detalle_leave_one_out": detalles_loo,
        "tiempos_ms": {
            "carga_grafo": round(t_carga_ms, 2),
            "filtros_media": round(float(np.mean(tiempos_filtros)), 2),
            "filtros_p95": round(float(np.percentile(tiempos_filtros, 95)), 2),
            "similares_media": round(float(np.mean(tiempos_sim)), 2),
            "similares_p95": round(float(np.percentile(tiempos_sim, 95)), 2),
        },
    }
    with open("resultados.json", "w", encoding="utf-8") as f:
        json.dump(resultados_json, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()