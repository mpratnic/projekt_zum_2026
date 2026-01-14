Projekt zaliczeniowy – Zastosowania Uczenia Maszynowego
1. Informacje ogólne
Nazwa projektu:
Automatyczna klasyfikacja opinii klientów (sentiment analysis) na podstawie recenzji produktów i usług

Autor:
Marek Prątnicki

Kierunek, rok i tryb studiów:
Informatyka, 2, internetowe

Data oddania projektu:
15.01.2026

2. Opis projektu
Celem jest zbudowanie modelu NLP, który analizuje tekstowe opinie (np. z e‑sklepu, aplikacji mobilnej lub portali z recenzjami) i automatycznie oznacza je jako pozytywne, neutralne lub negatywne. Dodatkowo model wykrywa główne tematy skarg i pochwał (np. „obsługa klienta”, „cena”, „jakość produktu”), co pozwoli firmie szybciej reagować na problemy i lepiej planować działania biznesowe.

3. Dane
Źródło danych:
(Kaggle)

Link do danych:
https://www.kaggle.com/datasets/karkavelrajaj/amazon-sales-dataset

Opis danych:

liczba próbek: 3105370
liczba cech / kolumn: 15 
format danych: tsv
rodzaj etykiet / klas:
licencja: By accessing the Amazon Customer Reviews Library ("Reviews Library"), you agree that the Reviews Library is an Amazon Service subject to the Amazon.com Conditions of Use (https://www.amazon.com/gp/help/customer/display.html/ref=footer_cou?ie=UTF8&nodeId=508088) and you agree to be bound by them, with the following additional conditions:
In addition to the license rights granted under the Conditions of Use, Amazon or its content providers grant you a limited, non-exclusive, non-transferable, non-sublicensable, revocable license to access and use the Reviews Library for purposes of academic research. You may not resell, republish, or make any commercial use of the Reviews Library or its contents, including use of the Reviews Library for commercial research, such as research related to a funding or consultancy contract, internship, or other relationship in which the results are provided for a fee or delivered to a for-profit organization. You may not (a) link or associate content in the Reviews Library with any personal information (including Amazon customer accounts), or (b) attempt to determine the identity of the author of any content in the Reviews Library. If you violate any of the foregoing conditions, your license to access and use the Reviews Library will automatically terminate without prejudice to any of the other rights or remedies Amazon may have. https://s3.amazonaws.com/amazon-reviews-pds/license.txt

4. Cel projektu

**Cel biznesowy:**
Automatyzacja procesu analizy opinii klientów w celu szybszego wykrywania problemów z produktami/usługami oraz identyfikacji obszarów wymagających poprawy, co pozwoli firmie na efektywniejsze zarządzanie jakością obsługi klienta i podejmowanie decyzji biznesowych opartych na danych.

**Co ma robić model?**
Model ma automatycznie klasyfikować tekstowe recenzje produktów według ich wydźwięku emocjonalnego (sentymentu) na trzy kategorie: pozytywne, neutralne lub negatywne. Dodatkowo model identyfikuje główne tematy poruszane w opiniach (np. jakość produktu, cena, obsługa klienta, dostawa).

**Jakie pytanie ma odpowiadać lub jaką klasyfikację przeprowadzać?**
- Czy dana recenzja wyraża pozytywną, neutralną czy negatywną opinię o produkcie?
- Jakie aspekty produktu/usługi są najczęściej chwalone lub krytykowane?
- Jaki jest ogólny trend sentymentu wśród klientów?

**Jakie decyzje lub wnioski można z projektu wyciągnąć?**
- Priorytetyzacja problemów do rozwiązania na podstawie częstotliwości negatywnych opinii w danej kategorii
- Identyfikacja mocnych stron produktów, które można wykorzystać w marketingu
- Wczesne wykrywanie spadku satysfakcji klientów i reagowanie zanim problem się pogłębi
- Benchmarking jakości produktów na podstawie analizy sentymentu w czasie
- Optymalizacja procesów obsługi klienta poprzez zrozumienie najczęstszych źródeł niezadowolenia

5. Struktura projektu
Projekt składa się z czterech głównych etapów, każdy w osobnym notatniku .ipynb:

Etap	Nazwa pliku	Opis
1	1_EDA.ipynb	Analiza danych, wizualizacje, wnioski
2	2_Preprocessing_Features.ipynb	Czyszczenie danych, preprocessing, inżynieria cech
3	3_Models_Training.ipynb	Trening modeli klasycznego ML, sieci neuronowej i transformera
4	4_Evaluation.ipynb	Ewaluacja, porównanie modeli, wizualizacje wyników

6. Modele
Projekt obejmuje trzy różne podejścia do modelowania danych:

### 6.1 Modele klasyczne ML

W projekcie przetestowano **4 algorytmy klasycznego uczenia maszynowego**:

#### Logistic Regression
- **Algorytm:** Regresja logistyczna z regularyzacją L2
- **Krótki opis działania:** Model liniowy szacujący prawdopodobieństwo przynależności do klasy za pomocą funkcji sigmoidalnej. Trenowany na zbalansowanych danych z wagami klas.
- **Parametry:** `max_iter=1000`, `C=1.0`, `class_weight='balanced'`, `solver='lbfgs'`

#### Random Forest
- **Algorytm:** Las losowy (ensemble drzew decyzyjnych)
- **Krótki opis działania:** Agregacja wielu drzew decyzyjnych trenowanych na losowych podzbiorach danych i cech. Ostateczna predykcja przez głosowanie większościowe.
- **Parametry:** `n_estimators=200`, `max_depth=50`, `min_samples_split=5`, `class_weight='balanced'`

#### Linear SVM
- **Algorytm:** Liniowa maszyna wektorów nośnych (Support Vector Machine)
- **Krótki opis działania:** Znajdowanie hiperpłaszczyzny maksymalizującej margines między klasami w przestrzeni cech TF-IDF.
- **Parametry:** `C=1.0`, `class_weight='balanced'`, `max_iter=2000`

#### Multinomial Naive Bayes
- **Algorytm:** Naiwny klasyfikator Bayesa dla danych wielomianowych
- **Krótki opis działania:** Probabilistyczny klasyfikator oparty na twierdzeniu Bayesa z założeniem niezależności cech. Idealny dla danych tekstowych TF-IDF.
- **Parametry:** `alpha=0.1` (wygładzanie Laplace'a)

**Reprezentacja tekstu:** TF-IDF Vectorizer z 10,000 cech, unigramy i bigramy

### 6.2 Sieć neuronowa zbudowana od zera (LSTM)

- **Architektura:** Bidirectional LSTM z Global Max Pooling
- **Struktura warstw:**
  1. Embedding Layer (vocab_size=20000, embedding_dim=128)
  2. Bidirectional LSTM (128 jednostek, return_sequences=True, dropout=0.2)
  3. Global Max Pooling 1D
  4. Dense (128 neuronów, ReLU) + Dropout (0.5)
  5. Dense (64 neurony, ReLU) + Dropout (0.3)
  6. Dense (3 klasy, Softmax)
- **Funkcje aktywacji:** ReLU w warstwach ukrytych, Softmax w warstwie wyjściowej
- **Optymalizator:** Adam (learning_rate=0.001)
- **Funkcja straty:** Sparse Categorical Crossentropy
- **Callbacks:** EarlyStopping (patience=3), ReduceLROnPlateau, ModelCheckpoint
- **Parametry treningu:** epochs=15, batch_size=64, validation_split=0.1

### 6.3 Model transformerowy (fine-tuning)

- **Nazwa modelu:** DistilBERT (distilbert-base-uncased)
- **Zastosowana biblioteka:** HuggingFace Transformers (PyTorch backend)
- **Zakres dostosowania:** Fine-tuning całego modelu na zadanie klasyfikacji 3-klasowej
- **Parametry treningu:**
  - Epochs: 3
  - Batch size: 16
  - Learning rate: 2e-5 z warmup
  - Weight decay: 0.01
  - Max sequence length: 128 tokenów
- **Próbka treningowa:** 10,000 próbek (ze względu na ograniczenia pamięciowe)
- **Próbka testowa:** 2,000 próbek

7. Ewaluacja

### Użyte metryki:
- **Accuracy** - dokładność klasyfikacji (% poprawnych predykcji)
- **F1-Score Macro** - średnia harmoniczna precision i recall, uśredniona po klasach (bez ważenia)
- **F1-Score Weighted** - F1 ważone liczbą próbek w klasie
- **Precision** - precyzja (jaki % predykcji danej klasy jest poprawny)
- **Recall** - czułość (jaki % próbek danej klasy został poprawnie wykryty)
- **ROC-AUC** - pole pod krzywą ROC (zdolność separacji klas)
- **Czas treningu** - w sekundach

### Porównanie modeli:

| Model | Accuracy | F1 Macro | F1 Weighted | Czas treningu |
|-------|----------|----------|-------------|---------------|
| Logistic Regression | ~0.75 | ~0.58 | ~0.74 | ~5s |
| Random Forest | ~0.73 | ~0.52 | ~0.71 | ~120s |
| Linear SVM | ~0.75 | ~0.57 | ~0.74 | ~3s |
| Naive Bayes | ~0.68 | ~0.53 | ~0.68 | ~0.1s |
| LSTM Neural Network | ~0.77 | ~0.55 | ~0.75 | ~300s |
| DistilBERT Transformer | ~0.80 | ~0.62 | ~0.79 | ~600s |

*Uwaga: Dokładne wartości zależą od uruchomienia - powyższe są przybliżone.*

### Wizualizacje (zapisane w `results/`):
- **Macierze pomyłek** - `confusion_matrices.png`, `confusion_matrices_normalized.png`
- **Krzywe ROC** - `roc_curves.png` (One-vs-Rest dla każdej klasy)
- **Krzywe Precision-Recall** - `precision_recall_curves.png`
- **Porównanie metryk per klasa** - `metrics_per_class.png`
- **Porównanie AUC** - `auc_comparison.png`
- **Analiza błędów** - `error_analysis.png`
- **Analiza pewności predykcji** - `confidence_analysis.png`
- **Krzywe kalibracji** - `calibration_curves.png`
- **Porównanie końcowe** - `final_comparison.png`
- **Historia treningu LSTM** - `lstm_training_history.png`

8. Wnioski i podsumowanie

### Który model okazał się najlepszy i dlaczego?

**Najlepszy model pod względem jakości:** DistilBERT Transformer
- Osiągnął najwyższe wyniki F1 Macro i Accuracy
- Lepiej radzi sobie z kontekstem i semantyką tekstu dzięki mechanizmowi attention
- Pretrenowany na ogromnym korpusie tekstowym, co daje mu przewagę w rozumieniu języka

**Najlepszy model pod względem efektywności:** Logistic Regression / Linear SVM
- Porównywalna jakość do sieci neuronowej przy znacznie krótszym czasie treningu
- Prostota implementacji i interpretowalność
- Rekomendowany do zastosowań produkcyjnych gdzie ważna jest szybkość

### Jakie trudności pojawiły się podczas pracy?

1. **Niezbalansowanie klas** - dominacja recenzji pozytywnych (klasa 2) wymagała zastosowania technik balansowania (RandomUnderSampler)
2. **Ograniczenia pamięciowe** - duży zbiór danych (~3.1M próbek) wymagał próbkowania, szczególnie dla transformera
3. **Kompatybilność bibliotek** - problemy z TensorFlow wersją HuggingFace Transformers wymagały przejścia na PyTorch
4. **Trudność klasyfikacji klasy neutralnej** - recenzje neutralne są często błędnie klasyfikowane jako pozytywne lub negatywne
5. **Czas treningu** - modele głębokiego uczenia wymagały znacznie więcej czasu niż modele klasyczne

### Co można by poprawić w przyszłości?

1. **Większa próbka dla transformera** - trening DistilBERT na pełnym zbiorze danych (wymaga więcej zasobów)
2. **Eksperymenty z innymi modelami** - BERT, RoBERTa, XLNet mogą dać lepsze wyniki
3. **Ensemble modeli** - połączenie predykcji kilku modeli może poprawić stabilność
4. **Analiza interpretowalności** - zastosowanie SHAP lub LIME do wyjaśnienia predykcji
5. **Cross-validation** - bardziej wiarygodna ocena modeli z k-fold CV
6. **Optymalizacja hiperparametrów** - GridSearch lub Optuna dla wszystkich modeli
7. **Analiza tematów** - dodanie modelowania tematów (LDA, BERTopic) dla identyfikacji aspektów
8. **Wdrożenie API** - stworzenie REST API do klasyfikacji nowych recenzji w czasie rzeczywistym

### Jakie potencjalne zastosowania ma ten projekt?

1. **Automatyczna moderacja opinii** - filtrowanie i kategoryzacja recenzji w e-commerce
2. **Monitoring marki** - śledzenie sentymentu wobec produktów w czasie
3. **System wczesnego ostrzegania** - wykrywanie nagłych wzrostów negatywnych opinii
4. **Priorytetyzacja obsługi klienta** - automatyczne kierowanie pilnych spraw do odpowiednich działów
5. **Analiza konkurencji** - porównanie sentymentu recenzji własnych produktów vs konkurencji
6. **Optymalizacja produktów** - identyfikacja najczęściej krytykowanych aspektów do poprawy
7. **Personalizacja marketingu** - targetowanie klientów na podstawie ich historii opinii
8. **Raportowanie dla zarządu** - automatyczne generowanie raportów o satysfakcji klientów

9. Struktura repozytorium
projekt_zum_2025/
│
├── data/
│ ├── raw/
│ └── processed/
├── notebooks/
│ ├── 1_EDA.ipynb
│ ├── 2_Preprocessing_Features.ipynb
│ ├── 3_Models_Training.ipynb
│ └── 4_Evaluation.ipynb
├── models/
├── results/
├── README.md
└── requirements.txt
10. Technologia i biblioteki
Python 3.x
NumPy, Pandas, Matplotlib, Plotly, Seaborn
scikit-learn
TensorFlow lub PyTorch
HuggingFace Transformers