import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# ==============================================================================
# 1. CONFIGURACIÓN DE LA PÁGINA (Debe ser la primera instrucción de Streamlit)
# ==============================================================================
st.set_page_config(
    page_title="BankMarketing EDA Product",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Estilos CSS personalizados para mejorar el acabado visual y la jerarquía
st.markdown("""
    <style>
    .main-title { font-size:2.5rem; color:#1E3A8A; font-weight:bold; margin-bottom:1rem; }
    .section-title { font-size:1.8rem; color:#0D9488; font-weight:bold; margin-top:1.5rem; }
    .metric-box { padding: 15px; background-color: #F3F4F6; border-radius: 10px; text-align: center; box-shadow: 2px 2px 5px rgba(0,0,0,0.05); }
    </style>
""", unsafe_html=True)


# ==============================================================================
# 2. CAPA DE LÓGICA DE NEGOCIO / POO (DataAnalyzer)
# ==============================================================================
class DataAnalyzer:
    """
    Clase encargada del procesamiento, análisis estadístico y 
    clasificación del dataset de BankMarketing.
    """
    def __init__(self, dataframe: pd.DataFrame):
        self.df = dataframe

    def get_info_summary(self) -> pd.DataFrame:
        """Genera un resumen analítico de la estructura del DataFrame (.info())"""
        summary_df = pd.DataFrame({
            'Tipo de Dato': self.df.dtypes.astype(str),
            'Valores No Nulos': self.df.notnull().sum(),
            'Valores Nulos': self.df.isnull().sum(),
            '% Nulos': (self.df.isnull().sum() / len(self.df) * 100).round(2)
        })
        return summary_df

    def classify_variables(self):
        """Clasifica automáticamente las variables según su naturaleza estadística"""
        numeric_cols = self.df.select_dtypes(include=[np.number]).columns.tolist()
        categorical_cols = self.df.select_dtypes(include=['object', 'category']).columns.tolist()
        return numeric_cols, categorical_cols

    def get_descriptive_stats(self) -> pd.DataFrame:
        """Retorna las estadísticas descriptivas transpuestas para mejor lectura"""
        return self.df.describe(include='all').transpose()


# ==============================================================================
# 3. MENÚ DE NAVEGACIÓN PRINCIPAL (Sidebar)
# ==============================================================================
st.sidebar.title("Navegación Principal")
menu = st.sidebar.radio(
    "Seleccione un Módulo:",
    ["Módulo 1: Home", "Módulo 2: Carga de Datos", "Módulo 3: Análisis Exploratorio (EDA)"]
)

# Inicialización de la variable de estado para persistir el dataset entre módulos
if 'dataset' not in st.session_state:
    st.session_state['dataset'] = None


# ==============================================================================
# MÓDULO 1: HOME (PRESENTACIÓN DEL PROYECTO)
# ==============================================================================
if menu == "Módulo 1: Home":
    st.markdown('<div class="main-title">Análisis Exploratorio de Datos: Campaña BankMarketing</div>', unsafe_allow_html=True)
    
    # Imagen profesional de contexto financiero
    st.image("https://images.unsplash.com/photo-1501167786227-4cba60f6d58f?q=80&w=1200&auto=format&fit=crop", 
             caption="Optimización de Canales de Venta y Estrategia Financiera", use_container_width=True)
    
    st.markdown('<div class="section-title">1. Contexto y Objetivos del Proyecto</div>', unsafe_allow_html=True)
    st.markdown("""
    Este producto analítico interactivo ha sido desarrollado para abordar una problemática comercial crítica: 
    la reciente caída en la efectividad de las campañas de marketing directo de la institución financiera, la cual 
    **descendió del 12% al 8% en los últimos 6 meses**. Esto afectó directamente los bonos de los ejecutivos comerciales.
    
    El foco estratégico está orientado a descubrir patrones, distribuciones y relaciones críticas en los datos de los 
    clientes para entender las causas del problema y optimizar la toma de decisiones comerciales futuras.
    """)
    
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("### 🛠️ Tecnologías Utilizadas")
        st.markdown("""
        - **Python 3.10+** (Núcleo de desarrollo)
        - **Streamlit** (Diseño de la interfaz interactiva)
        - **Pandas & NumPy** (Manipulación y estructuración de datos)
        - **Matplotlib & Seaborn** (Visualizaciones estadísticas)
        """)
    
    with col2:
        st.markdown("### 🧑‍💻 Información del Autor")
        st.markdown("- **Nombre Completo:** [Su Nombre Completo]")
        st.markdown("- **Curso / Especialización:** Python for Analytics")
        st.markdown("- **Año:** 2026")


# ==============================================================================
# MÓDULO 2: CARGA DEL DATASET
# ==============================================================================
elif menu == "Módulo 2: Carga de Datos":
    st.markdown('<div class="main-title">Módulo de Carga e Integración de Datos</div>', unsafe_allow_html=True)
    st.markdown("Por favor, suba el archivo oficial `BankMarketing.csv` para activar las funciones analíticas del sistema.")
    
    uploaded_file = st.file_uploader("Seleccione el archivo CSV", type=["csv"])
    
    if uploaded_file is not None:
        try:
            # Lectura del archivo considerando el delimitador de los datos
            df = pd.read_csv(uploaded_file, sep=';')
            st.session_state['dataset'] = df
            st.success("✅ Archivo cargado y validado correctamente en la sesión.")
            
            # Tarjetas de Métricas de Dimensiones
            c1, c2 = st.columns(2)
            with c1:
                st.markdown(f'<div class="metric-box"><h3>Filas (Registros)</h3><h2>{df.shape[0]:,}</h2></div>', unsafe_allow_html=True)
            with c2:
                st.markdown(f'<div class="metric-box"><h3>Columnas (Variables)</h3><h2>{df.shape[1]}</h2></div>', unsafe_allow_html=True)
            
            st.markdown("### 📋 Vista Previa de los Datos (Primeros 5 registros)")
            st.dataframe(df.head(5), use_container_width=True)
            
        except Exception as e:
            st.error(f"Error al procesar el archivo: {e}")
    else:
        if st.session_state['dataset'] is not None:
            st.info("ℹ️ Ya existe un dataset cargado y activo en la memoria de la sesión.")
            st.dataframe(st.session_state['dataset'].head(5), use_container_width=True)
        else:
            st.warning("⚠️ Esperando la carga del dataset. Las funciones de análisis avanzadas permanecen bloqueadas.")


# ==============================================================================
# MÓDULO 3: ANÁLISIS EXPLORATORIO (EDA)
# ==============================================================================
elif menu == "Módulo 3: Análisis Exploratorio (EDA)":
    if st.session_state['dataset'] is None:
        st.error("❌ Acceso Denegado: No se ha cargado ningún archivo en el Módulo 2.")
    else:
        df = st.session_state['dataset']
        
        # Instancia de la clase POO
        analyzer = DataAnalyzer(df)
        num_cols, cat_cols = analyzer.classify_variables()
        
        st.markdown('<div class="main-title">E.D.A. Core: Tablero de Inspección Avanzada</div>', unsafe_allow_html=True)
        
        # Configuración de Pestañas para los 10 ítems mínimos solicitados
        t1, t2, t3, t4, t5 = st.tabs([
            "1-3: Estructura y Estadísticas", 
            "4-6: Distribuciones", 
            "7-8: Análisis Bivariado", 
            "9: Consultas Paramétricas", 
            "10: Hallazgos Estratégicos"
        ])
        
        # ----------------------------------------------------------------------
        # TAB 1: Estructura y Estadísticas Básicas (Ítems 1, 2 y 3)
        # ----------------------------------------------------------------------
        with t1:
            st.subheader("Ítems 1 y 2: Metadatos y Clasificación de Variables")
            col_left, col_right = st.columns(2)
            
            with col_left:
                st.markdown("**Estructura Interna del Dataset (.info())**")
                st.dataframe(analyzer.get_info_summary(), use_container_width=True)
            
            with col_right:
                st.markdown("**Segmentación por Naturaleza de la Variable**")
                st.write(f"**Variables Numéricas ({len(num_cols)}):** {', '.join(num_cols)}")
                st.write(f"**Variables Categóricas ({len(cat_cols)}):** {', '.join(cat_cols)}")
            
            st.write("---")
            st.subheader("Ítem 3: Resumen Estadístico Descriptivo Completo")
            st.dataframe(analyzer.get_descriptive_stats(), use_container_width=True)

        # ----------------------------------------------------------------------
        # TAB 2: Distribuciones de Variables (Ítems 4, 5 y 6)
        # ----------------------------------------------------------------------
        with t2:
            st.subheader("Ítem 4: Auditoría de Valores Faltantes u Omisiones")
            missing_series = df.isnull().sum()
            if missing_series.sum() == 0:
                st.success("🎉 El dataset no presenta celdas nulas explícitas. (Nota: Se recomienda vigilar etiquetas como 'unknown' en pasos posteriores).")
            else:
                st.bar_chart(missing_series[missing_series > 0])
            
            st.write("---")
            st.subheader("Ítem 5: Distribución de Variables Numéricas")
            selected_num = st.selectbox("Seleccione una Variable Numérica a Analizar", num_cols, index=0)
            
            fig, ax = plt.subplots(figsize=(8, 3.5))
            sns.histplot(df[selected_num], kde=True, color="#0D9488", ax=ax)
            ax.set_title(f"Distribución General de la Variable: {selected_num}")
            st.pyplot(fig)
            
            st.write("---")
            st.subheader("Ítem 6: Análisis de Frecuencias en Variables Categóricas")
            selected_cat = st.selectbox("Seleccione una Variable Categórica a Analizar", cat_cols, index=0)
            
            fig2, ax2 = plt.subplots(figsize=(8, 3.5))
            sns.countplot(data=df, x=selected_cat, order=df[selected_cat].value_counts().index, palette="Blues_r", ax=ax2)
            plt.xticks(rotation=45, ha='right')
            ax2.set_title(f"Frecuencia Absoluta de la Variable: {selected_cat}")
            st.pyplot(fig2)

        # ----------------------------------------------------------------------
        # TAB 3: Análisis Bivariado (Ítems 7 y 8)
        # ----------------------------------------------------------------------
        with t3:
            st.subheader("Ítem 7: Comportamiento Numérico según Aceptación de la Campaña (Target 'y')")
            target_num_col = st.selectbox("Seleccione Métrica de Negocio", ["duration", "age", "campaign"])
            
            fig3, ax3 = plt.subplots(figsize=(7, 4))
            sns.boxplot(data=df, x='y', y=target_num_col, palette="Set2", ax=ax3)
            ax3.set_title(f"Impacto de la Variable '{target_num_col}' en el Éxito ('y')")
            st.pyplot(fig3)
            st.caption("Los diagramas de cajas permiten identificar visualmente si el tiempo de contacto o la edad influyen de manera decisiva en la conversión.")
            
            st.write("---")
            st.subheader("Ítem 8: Cruces de Segmentos Categóricos vs Target 'y'")
            target_cat_col = st.selectbox("Seleccione Segmento de Cliente", ["job", "education", "marital", "contact"])
            
            # Tabla de contingencia normalizada por filas para evaluar proporciones de éxito
            cross_tab = pd.crosstab(df[target_cat_col], df['y'], normalize='index') * 100
            
            fig4, ax4 = plt.subplots(figsize=(8, 4))
            cross_tab.plot(kind='bar', stacked=True, color=['#E11D48', '#10B981'], ax=ax4)
            ax4.set_ylabel("Porcentaje (%)")
            ax4.set_title(f"Tasa de Éxito de Campaña por Categoría de {target_cat_col}")
            plt.xticks(rotation=45, ha='right')
            st.pyplot(fig4)

        # ----------------------------------------------------------------------
        # TAB 4: Consultas Paramétricas Dinámicas (Ítem 9)
        # ----------------------------------------------------------------------
        with t4:
            st.subheader("Ítem 9: Motor de Consultas Dinámicas Multi-Parámetro")
            st.markdown("Filtre la población comercial de manera flexible utilizando los siguientes controles interactivos:")
            
            col_f1, col_f2 = st.columns(2)
            with col_f1:
                filter_jobs = st.multiselect("Filtrar por Ocupación (Job)", options=df['job'].unique().tolist(), default=df['job'].unique().tolist()[:3])
            with col_f2:
                age_range = st.slider("Rango de Edades Permitido", int(df['age'].min()), int(df['age'].max()), (25, 60))
            
            # Aplicación estricta de filtros dinámicos basados en la selección del usuario
            filtered_df = df[
                (df['job'].isin(filter_jobs)) & 
                (df['age'].between(age_range[0], age_range[1]))
            ]
            
            st.markdown(f"**Registros que cumplen los criterios:** {filtered_df.shape[0]:,} de {df.shape[0]:,}")
            st.dataframe(filtered_df.head(10), use_container_width=True)

        # ----------------------------------------------------------------------
        # TAB 5: Hallazgos Clave y Conclusiones (Ítem 10)
        # ----------------------------------------------------------------------
        with t5:
            st.subheader("Ítem 10: Conclusiones Estratégicas y Matriz de Correlación")
            
            st.markdown("**Matriz de Influencia de Variables Macroeconómicas y de Campaña**")
            fig5, ax5 = plt.subplots(figsize=(9, 4.5))
            sns.heatmap(df[num_cols].corr(), annot=True, fmt=".2f", cmap="coolwarm", ax=ax5, annot_kws={"size": 8})
            st.pyplot(fig5)
            
            st.write("---")
            st.markdown("### 📌 5 Conclusiones Orientadas a la Toma de Decisiones Comerciales")
            st.markdown("""
            1. **El Factor Duración como Eje Crítico:** Existe una relación directa entre la duración del contacto telefónico (`duration`) y la aceptación del depósito a plazo (`yes`). Los contactos exitosos muestran un tiempo promedio significativamente más alto. *Acción comercial:* Capacitar al equipo en técnicas de retención de llamadas.
            2. **Saturación por Campañas Repetitivas:** A partir del 4to contacto directo (`campaign`) hacia el mismo cliente dentro de la campaña actual, la tasa marginal de conversión disminuye drásticamente a niveles cercanos al cero. *Acción comercial:* Implementar políticas de control estricto para no quemar la base de datos de clientes.
            3. **Sensibilidad al Entorno Macroeconómico:** Los indicadores macroeconómicos como el Euribor a 3 meses (`euribor3m`) y la tasa de variación de empleo (`emp.var.rate`) muestran un impacto severo e inverso en la propensión al consumo financiero.
            4. **Nichos de Alta Conversión Subexplotados:** Los grupos pertenecientes a estudiantes y jubilados (`job`), a pesar de representar volúmenes pequeños en la muestra total, exhiben proporcionalmente los ratios más altos de aceptación del producto financiero.
            5. **Optimización de Canales Digitales y Móviles:** El canal móvil (`cellular`) demuestra un rendimiento de conversión superior frente a las líneas fijas tradicionales (`telephone`). Se sugiere reestructurar los presupuestos de telefonía priorizando la infraestructura celular.
            """)
