# 🍎 Food Fresh - Analisador de Alimentos

[![Kaggle](https://img.shields.io/badge/Kaggle-Notebook_de_Treino-blue?style=for-the-badge&logo=kaggle)](https://www.kaggle.com/code/claymoreh/foodfresh-detection)
[![Live Demo](https://img.shields.io/badge/Web-Acessar_Projeto_Online-green?style=for-the-badge&logo=flask)](https://foodfresh-jwpz.onrender.com)

---
Sistema inteligente que utiliza **Visão Computacional** e **Deep Learning** para identificar se frutas e vegetais estão frescos ou estragados. Com um Modelo Híbrido que combina a análise clássica de imagem (cor e textura) com redes neurais convolucionais (CNN) treinado em mais de 20.000 imagens.

## Como funciona

O projeto utiliza um Modelo desenvolvido no TensorFlow/Keras, o sistema analisa dois caminhos simultâneos:

1.  **Extração de Features (74 características):**
    * **Cor:** Estatísticas nos espaços RGB, HSV e LAB.
    * **Textura:** Matriz de Coocorrência de Níveis de Cinza (GLCM) e Local Binary Patterns (LBP).
    * **Bordas:** Densidade de bordas via Canny para checar a integridade da casca.
2.  **Rede Neural (CNN):**
    * Quatro blocos de convolução para extrair padrões visuais.

---

## Tecnologias

* **Linguagem:** Python
* **IA:** TensorFlow, Keras, Scikit-Image
* **Visão Computacional:** OpenCV (CV2)
* **Web:** Flask
* **Treinamento:** Kaggle (GPU Tesla T4)

---

## Instalação e Execução

### 1. Clonar o repositório
```bash
git clone https://github.com/ClaymoreH/FoodFresh.git
cd FoodFresh
```

### 2. Instalar dependências
```bash
pip install -r requirements.txt
```
### 3. Rodar a aplicação
```bash
python app.py
```
Acesse no navegador em: http://localhost:5000
