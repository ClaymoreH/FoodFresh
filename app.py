# app.py - Aplicação Web Streamlit
# Analisador de Frescor de Alimentos Baseado em Cores

import streamlit as st
import cv2
import numpy as np
import tensorflow as tf
from tensorflow import keras
import pickle
from PIL import Image
import matplotlib.pyplot as plt
import io

# ============================================================================
# CONFIGURAÇÃO DA PÁGINA
# ============================================================================

st.set_page_config(
    page_title="Analisador de Frescor de Alimentos",
    page_icon="🍎",
    layout="wide",
    initial_sidebar_state="expanded"
)

# CSS Customizado
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        text-align: center;
        color: #2ecc71;
        margin-bottom: 1rem;
    }
    .sub-header {
        font-size: 1.2rem;
        text-align: center;
        color: #7f8c8d;
        margin-bottom: 2rem;
    }
    .result-fresh {
        background: linear-gradient(135deg, #2ecc71, #27ae60);
        padding: 2rem;
        border-radius: 15px;
        color: white;
        text-align: center;
        font-size: 1.5rem;
        font-weight: bold;
        margin: 1rem 0;
    }
    .result-rotten {
        background: linear-gradient(135deg, #e74c3c, #c0392b);
        padding: 2rem;
        border-radius: 15px;
        color: white;
        text-align: center;
        font-size: 1.5rem;
        font-weight: bold;
        margin: 1rem 0;
    }
    .confidence-box {
        background: #ecf0f1;
        padding: 1rem;
        border-radius: 10px;
        margin: 1rem 0;
    }
    .feature-card {
        background: white;
        padding: 1rem;
        border-radius: 10px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        margin: 0.5rem 0;
    }
</style>
""", unsafe_allow_html=True)

# ============================================================================
# CLASSE: EXTRATOR DE CARACTERÍSTICAS
# ============================================================================

class ExtractorCaracteristicasCor:
    """Mesma classe usada no treinamento"""
    
    def extrair_features(self, imagem):
        """
        Extrai características de cor de uma imagem PIL ou numpy array
        """
        # Converter PIL para numpy se necessário
        if isinstance(imagem, Image.Image):
            img = np.array(imagem)
            img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        else:
            img = imagem
        
        # Redimensionar
        img = cv2.resize(img, (128, 128))
        
        # Espaços de cor
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
        
        features = []
        
        # 1. RGB (9 features)
        for i in range(3):
            features.extend([
                np.mean(img[:, :, i]),
                np.std(img[:, :, i]),
                np.median(img[:, :, i])
            ])
        
        # 2. HSV (6 features)
        for i in range(3):
            features.extend([
                np.mean(hsv[:, :, i]),
                np.std(hsv[:, :, i])
            ])
        
        # 3. LAB (6 features)
        for i in range(3):
            features.extend([
                np.mean(lab[:, :, i]),
                np.std(lab[:, :, i])
            ])
        
        # 4. Histograma de Matiz (12 features)
        hist_hue = cv2.calcHist([hsv], [0], None, [12], [0, 180])
        features.extend(hist_hue.flatten() / (hist_hue.sum() + 1e-7))
        
        # 5. Razões (2 features)
        mean_r, mean_g, mean_b = [np.mean(img[:, :, i]) for i in range(3)]
        features.append(mean_r / (mean_g + 1e-7))
        features.append(mean_g / (mean_b + 1e-7))
        
        # 6. Pixels escuros (1 feature)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        features.append(np.sum(gray < 50) / gray.size)
        
        # 7-10. Outras features (4 features)
        features.append(np.var(hsv[:, :, 0]))
        features.append(np.mean(hsv[:, :, 2]))
        features.append(np.mean(hsv[:, :, 1]))
        features.append(np.std(gray))
        
        return np.array(features)
    
    def visualizar_analise(self, imagem):
        """Cria visualização da análise de cores"""
        if isinstance(imagem, Image.Image):
            img = np.array(imagem)
            img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        else:
            img = imagem
        
        img = cv2.resize(img, (128, 128))
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
        
        fig, axes = plt.subplots(2, 3, figsize=(12, 8))
        
        # Imagem original
        axes[0, 0].imshow(img_rgb)
        axes[0, 0].set_title('Imagem Original', fontweight='bold')
        axes[0, 0].axis('off')
        
        # Canal Matiz
        axes[0, 1].imshow(hsv[:, :, 0], cmap='hsv')
        axes[0, 1].set_title('Canal Matiz (Hue)', fontweight='bold')
        axes[0, 1].axis('off')
        
        # Canal Saturação
        axes[0, 2].imshow(hsv[:, :, 1], cmap='gray')
        axes[0, 2].set_title('Canal Saturação', fontweight='bold')
        axes[0, 2].axis('off')
        
        # Histograma RGB
        colors = ('r', 'g', 'b')
        for i, color in enumerate(colors):
            hist = cv2.calcHist([img], [i], None, [256], [0, 256])
            axes[1, 0].plot(hist, color=color, alpha=0.7, linewidth=2)
        axes[1, 0].set_title('Histograma RGB', fontweight='bold')
        axes[1, 0].set_xlim([0, 256])
        axes[1, 0].grid(True, alpha=0.3)
        
        # Histograma Matiz
        hist_hue = cv2.calcHist([hsv], [0], None, [180], [0, 180])
        axes[1, 1].plot(hist_hue, color='orange', linewidth=2)
        axes[1, 1].set_title('Histograma de Matiz', fontweight='bold')
        axes[1, 1].set_xlim([0, 180])
        axes[1, 1].grid(True, alpha=0.3)
        
        # Cor dominante
        pixels = img_rgb.reshape(-1, 3)
        dominant_color = np.mean(pixels, axis=0).astype(int)
        axes[1, 2].add_patch(plt.Rectangle((0, 0), 1, 1, color=dominant_color/255))
        axes[1, 2].set_title(f'Cor Dominante\nRGB: {dominant_color}', fontweight='bold')
        axes[1, 2].set_xlim([0, 1])
        axes[1, 2].set_ylim([0, 1])
        axes[1, 2].axis('off')
        
        plt.tight_layout()
        return fig

# ============================================================================
# CARREGAMENTO DO MODELO
# ============================================================================

@st.cache_resource
def carregar_modelo():
    """Carrega o modelo treinado (cache para não recarregar sempre)"""
    try:
        modelo = keras.models.load_model('modelo_frescor_final.h5')
        with open('config_modelo.pkl', 'rb') as f:
            config = pickle.load(f)
        return modelo, config, None
    except Exception as e:
        return None, None, str(e)

# ============================================================================
# FUNÇÃO DE PREDIÇÃO
# ============================================================================

def prever_frescor(modelo, features):
    """Faz predição usando o modelo"""
    features = np.array(features).reshape(1, -1)
    predicao = modelo.predict(features, verbose=0)
    classe = np.argmax(predicao)
    confianca = np.max(predicao) * 100
    
    labels = ['Fresco ✓', 'Deteriorado ✗']
    
    return {
        'classe': labels[classe],
        'classe_id': int(classe),
        'confianca': confianca,
        'prob_fresco': float(predicao[0][0] * 100),
        'prob_deteriorado': float(predicao[0][1] * 100)
    }

# ============================================================================
# INTERFACE PRINCIPAL
# ============================================================================

def main():
    # Header
    st.markdown('<p class="main-header">🍎 Analisador de Frescor de Alimentos</p>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Análise baseada em características de cor usando Deep Learning</p>', unsafe_allow_html=True)
    
    # Carregar modelo
    modelo, config, erro = carregar_modelo()
    
    if erro:
        st.error(f"""
        ❌ **Erro ao carregar o modelo!**
        
        **Detalhes:** {erro}
        
        **Solução:**
        1. Certifique-se que os arquivos estão na mesma pasta:
           - `app.py`
           - `modelo_frescor_final.h5`
           - `config_modelo.pkl`
        2. Verifique se os arquivos foram baixados corretamente do Kaggle
        """)
        return
    
    st.success("✅ Modelo carregado com sucesso!")
    
    # Sidebar - Informações
    with st.sidebar:
        st.header("ℹ️ Sobre o Projeto")
        st.markdown("""
        Este aplicativo analisa fotografias de alimentos e determina se estão 
        **frescos** ou **deteriorados** baseado em características de cor.
        
        ### 📊 Tecnologias
        - **OpenCV**: Extração de características de cor
        - **TensorFlow/Keras**: Rede Neural de classificação
        - **Streamlit**: Interface web
        
        ### 🎯 Como funciona
        1. **Upload**: Envie uma foto do alimento
        2. **Análise**: Extrai 41 características de cor
        3. **Predição**: Classifica usando rede neural
        4. **Resultado**: Mostra frescor + confiança
        
        ### 🍎 Alimentos suportados
        - Maçã
        - Banana
        - Pimentão
        - Cenoura
        - Pepino
        - Manga
        - Laranja
        - Batata
        - Morango
        - Tomate
        - E outros!
        """)
        
        st.markdown("---")
        st.markdown("**Desenvolvido com ❤️**")
    
    # Tabs principais
    tab1, tab2, tab3 = st.tabs(["📸 Análise de Imagem", "📊 Como Funciona", "🧪 Exemplos"])
    
    # ========================================================================
    # TAB 1: ANÁLISE DE IMAGEM
    # ========================================================================
    with tab1:
        st.header("Faça o Upload de uma Imagem")
        
        uploaded_file = st.file_uploader(
            "Escolha uma imagem do alimento",
            type=['jpg', 'jpeg', 'png'],
            help="Formatos aceitos: JPG, JPEG, PNG"
        )
        
        if uploaded_file is not None:
            # Carregar imagem
            imagem = Image.open(uploaded_file)
            
            # Layout em colunas
            col1, col2 = st.columns(2)
            
            with col1:
                st.subheader("🖼️ Imagem Original")
                st.image(imagem, use_container_width=True)
            
            with col2:
                st.subheader("🔍 Análise")
                
                with st.spinner("Analisando imagem..."):
                    # Extrair features
                    extrator = ExtractorCaracteristicasCor()
                    features = extrator.extrair_features(imagem)
                    
                    # Fazer predição
                    resultado = prever_frescor(modelo, features)
                    
                    # Mostrar resultado
                    if resultado['classe_id'] == 0:  # Fresco
                        st.markdown(f"""
                        <div class="result-fresh">
                            ✅ ALIMENTO FRESCO<br>
                            <span style="font-size: 2rem;">{resultado['confianca']:.1f}%</span>
                        </div>
                        """, unsafe_allow_html=True)
                    else:  # Deteriorado
                        st.markdown(f"""
                        <div class="result-rotten">
                            ⚠️ ALIMENTO DETERIORADO<br>
                            <span style="font-size: 2rem;">{resultado['confianca']:.1f}%</span>
                        </div>
                        """, unsafe_allow_html=True)
                    
                    # Detalhes das probabilidades
                    st.markdown("### 📊 Probabilidades")
                    col_a, col_b = st.columns(2)
                    
                    with col_a:
                        st.metric(
                            "🟢 Fresco",
                            f"{resultado['prob_fresco']:.1f}%",
                            delta=None
                        )
                    
                    with col_b:
                        st.metric(
                            "🔴 Deteriorado",
                            f"{resultado['prob_deteriorado']:.1f}%",
                            delta=None
                        )
                    
                    # Barra de progresso
                    st.progress(resultado['prob_fresco'] / 100)
            
            # Análise detalhada de cores
            st.markdown("---")
            st.subheader("🎨 Análise Detalhada das Cores")
            
            with st.spinner("Gerando visualizações..."):
                fig = extrator.visualizar_analise(imagem)
                st.pyplot(fig)
                plt.close()
            
            # Interpretação
            st.markdown("### 💡 Interpretação")
            st.info("""
            **Como a análise funciona:**
            
            1. **Canais de Cor**: Analisa os canais RGB, HSV e LAB da imagem
            2. **Histogramas**: Verifica a distribuição das cores
            3. **Características Extraídas**: 41 features numéricas de cor
            4. **Rede Neural**: Processa as features e classifica
            
            **Indicadores de deterioração:**
            - Cores escurecidas ou acastanhadas
            - Perda de saturação
            - Manchas ou descoloração irregular
            - Brilho reduzido
            """)
    
    # ========================================================================
    # TAB 2: COMO FUNCIONA
    # ========================================================================
    with tab2:
        st.header("🔬 Metodologia")
        
        st.markdown("""
        ## 📐 Arquitetura do Sistema
        
        O sistema utiliza uma abordagem híbrida combinando **Visão Computacional** 
        e **Deep Learning**:
        """)
        
        # Diagrama
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.markdown("""
            ### 1️⃣ Extração de Features
            **OpenCV**
            
            - Espaços de cor: RGB, HSV, LAB
            - Estatísticas: média, desvio, mediana
            - Histogramas de cor
            - Razões e proporções
            - Detecção de áreas escuras
            
            **Output:** 41 features numéricas
            """)
        
        with col2:
            st.markdown("""
            ### 2️⃣ Classificação
            **TensorFlow/Keras**
            
            - Rede Neural Densa
            - 4 camadas ocultas
            - Dropout e Batch Norm
            - Otimizador: Adam
            - Loss: Categorical Crossentropy
            
            **Output:** Probabilidades
            """)
        
        with col3:
            st.markdown("""
            ### 3️⃣ Resultado
            **Interface Web**
            
            - Classificação final
            - Nível de confiança
            - Visualizações
            - Interpretação
            
            **Output:** Decisão + análise
            """)
        
        st.markdown("---")
        
        st.markdown("""
        ## 🧮 Features Extraídas (41 características)
        
        | Categoria | Quantidade | Descrição |
        |-----------|-----------|-----------|
        | RGB Stats | 9 | Média, desvio padrão e mediana para R, G, B |
        | HSV Stats | 6 | Média e desvio para Matiz, Saturação, Valor |
        | LAB Stats | 6 | Média e desvio para L, A, B |
        | Histograma | 12 | 12 bins do histograma de matiz |
        | Razões | 2 | R/G e G/B |
        | Outros | 6 | Pixels escuros, variância, brilho, saturação, contraste |
        
        ## 🎯 Precisão do Modelo
        
        - **Acurácia de Treino:** ~95-99%
        - **Acurácia de Validação:** ~90-96%
        - **Dataset:** ~13.000+ imagens
        - **Classes:** Fresh (fresco) e Rotten (deteriorado)
        """)
    
    # ========================================================================
    # TAB 3: EXEMPLOS
    # ========================================================================
    with tab3:
        st.header("🧪 Exemplos de Análise")
        
        st.markdown("""
        Aqui estão alguns exemplos de como o sistema classifica diferentes alimentos.
        
        **Dica:** Tire fotos com boa iluminação e foco no alimento para melhores resultados!
        """)
        
        # Dicas
        col1, col2 = st.columns(2)
        
        with col1:
            st.success("""
            ### ✅ Boas Práticas
            
            - ✓ Iluminação natural ou clara
            - ✓ Foco no alimento
            - ✓ Fundo neutro
            - ✓ Foto nítida
            - ✓ Alimento centralizado
            """)
        
        with col2:
            st.warning("""
            ### ⚠️ Evite
            
            - ✗ Fotos muito escuras
            - ✗ Desfocadas ou tremidas
            - ✗ Com muitos objetos
            - ✗ Filtros ou edições
            - ✗ Ângulos muito inclinados
            """)
        
        st.markdown("---")
        
        st.info("""
        **📸 Sugestão para testes:**
        
        Tire fotos de frutas e vegetais que você tem em casa! O modelo foi treinado com:
        maçã, banana, pimentão, cenoura, pepino, manga, laranja, batata, morango e tomate.
        """)

# ============================================================================
# EXECUTAR APLICAÇÃO
# ============================================================================

if __name__ == "__main__":
    main()
