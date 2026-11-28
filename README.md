# GraphSupport – Sistema Inteligente de Soporte Técnico

Prototipo funcional de un sistema de gestión del conocimiento para soporte técnico e infraestructura TI (**TechSupport Solutions**), basado en un grafo de conocimiento en memoria, reglas de consistencia ontológica y recuperación por similitud textual.

**Equipo 03** — *Sistemas y Tecnologías de Administración del Conocimiento*  
- Francisco Aram Rodríguez García  
- Axcel Francisco Salazar Alejo  
- Viker Alberto Guajardo Diaz  
- Jesús Gabriel Abrego Tello  

---

## Características principales

- **Construcción y limpieza del grafo (`graphsupport.py`):** Carga 9 archivos CSV (35 nodos de 8 clases y 73 relaciones base), normaliza identificadores (`srv12` → `SRV-12`) y valida reglas de integridad ontológica (`R1` a `R6`).
- **Razonamiento e inferencia (Regla R4):** Deriva automáticamente la relación `experto_en` entre un técnico y un tipo de falla cuando el técnico acumula al menos 3 incidentes cerrados de esa categoría.
- **Consultas en lenguaje natural y casos similares:** Interpreta consultas escritas libremente mediante reconocimiento de entidades y sinónimos, recorre el grafo para recuperar soluciones y procedimientos vigentes (`R6`), y utiliza **TF-IDF + similitud del coseno** (`scikit-learn`) cuando no hay filtros explícitos.
- **Interfaz web interactiva (`app.py`):** Desarrollada con **Streamlit** y **PyVis** para filtrar incidentes, consultar soluciones/expertos y explorar el subgrafo de conocimiento de forma visual.
- **Suite de evaluación (`pruebas.py`):** Ejecuta 8 casos de prueba funcionales, validación *leave-one-out* (`Hit@1` y `Hit@3`) y medición de tiempos de respuesta.

---

## Estructura del proyecto

```text
graphsupport/
├── data/                   # Base de conocimiento en formato CSV (8 de nodos + 1 de relaciones)
│   ├── activos.csv
│   ├── clientes.csv
│   ├── fallas.csv
│   ├── incidentes.csv
│   ├── procedimientos.csv
│   ├── relaciones.csv
│   ├── sintomas.csv
│   ├── soluciones.csv
│   └── tecnicos.csv
├── figuras/                # Gráficas estáticas generadas automáticamente por pruebas.py
├── app.py                  # Interfaz web interactiva (Streamlit + PyVis)
├── graphsupport.py         # Núcleo: carga, limpieza, ontología, reglas y motor de consulta
├── pruebas.py              # Casos de prueba automatizados y cálculo de métricas
├── requirements.txt        # Dependencias del proyecto
└── README.md
```

---

## Requisitos e instalación

Se requiere **Python 3.10 o superior**.

1. **Clonar o descargar el repositorio** y entrar a la carpeta del proyecto:
   ```bash
   cd graphsupport
   ```

2. **Crear y activar un entorno virtual:**
   - **Windows (CMD / PowerShell):**
     ```bash
     python -m venv .venv
     .venv\Scripts\activate
     ```
   - **Windows (Git Bash):**
     ```bash
     python -m venv .venv
     source .venv/Scripts/activate
     ```
   - **Linux / macOS:**
     ```bash
     python3 -m venv .venv
     source .venv/bin/activate
     ```

3. **Instalar las dependencias:**
   ```bash
   pip install -r requirements.txt
   ```

---

## Ejecución

### 1. Verificar carga del grafo y validación de reglas
```bash
python graphsupport.py
```
Salida esperada: `35 nodos, 75 relaciones` y `Violaciones de reglas: ninguna`.

### 2. Ejecutar las pruebas automatizadas y métricas
```bash
python pruebas.py
```
Ejecuta los 8 escenarios de prueba, calcula `Hit@1` / `Hit@3` y guarda las métricas en `resultados.json` junto con las figuras en `figuras/`.

### 3. Iniciar la interfaz web interactiva
```bash
streamlit run app.py
```
La aplicación se abrirá automáticamente en el navegador en `http://localhost:8501`.

---

## Consultas de ejemplo para probar en la interfaz

- `Mostrar incidentes de conectividad relacionados con el servidor SRV-12`
- `¿Quién puede ayudarme con disco lleno en SRV-07 y cómo se resolvió antes?`
- `el sistema de facturación no funciona y el servicio está caído` *(búsqueda por similitud TF-IDF)*
- `Tengo un problema con un servidor` *(detección de consulta ambigua)*
- `Mostrar incidentes del servidor SRV-99` *(manejo de entidad inexistente)*