# 🍎 Food Fresh - Analisador de Alimentos
[![GitHub](https://img.shields.io/badge/GitHub-Repositório-black?style=for-the-badge&logo=github)](https://github.com/ClaymoreH/FoodFresh)
[![Kaggle](https://img.shields.io/badge/Kaggle-Notebook_de_Treino-blue?style=for-the-badge&logo=kaggle)](https://www.kaggle.com/code/claymoreh/foodfresh-detection)
[![Live Demo](https://img.shields.io/badge/Web-Acessar_Projeto_Online-green?style=for-the-badge&logo=flask)](https://foodfresh-jwpz.onrender.com)

---
Sistema inteligente que utiliza **Visão Computacional** e **Deep Learning** para identificar se frutas e vegetais estão frescos ou estragados. Com um Modelo Híbrido que combina a análise clássica de imagem (cor e textura) com redes neurais convolucionais (CNN) treinado em mais de 20.000 imagens.

## Disciplina
* **Processamento de Imagens 2025.2**

## Integrantes
* **Maria Helena de Sousa Costa**
* **Danilo Nava Soares Lima**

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

### Clonar o Repositório

```bash
git clone https://github.com/ClaymoreH/FoodFresh.git
cd FoodFresh
```

---
<details>
<summary><strong>Windows</strong></summary>

### Instalar dependências

```bash
pip install -r requirements.txt
```

### Executar

```bash
python app.py
```

Acesse: http://localhost:5000

</details>

---


<details>
<summary><strong>Linux</strong></summary>

### Pré-requisitos

```bash
sudo apt update
sudo apt install git python3 python3-pip python3-venv -y
```

### Criar e ativar ambiente virtual

```bash
python3 -m venv venv
source venv/bin/activate
```

### Instalar dependências

```bash
pip install -r requirements.txt
```

### Executar

```bash
python app.py
```

Acesse: http://localhost:5000

</details>

---
