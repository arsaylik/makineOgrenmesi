# Fosillerden Yas ve Cinsiyet Tahmini

Bu proje, makine ogrenmesi dersi final odevi icin hazirlanmistir. Veri seti olarak `test_data.csv` kullanilir. Veri setinde yalnizca `age` hedefi bulundugu icin:

- `age` degiskeni 3 sinifli `age_group` hedefine donusturulmustur.
- `gender` hedefi veri setinde bulunmadigindan, aciklanmis ve tekrar uretilebilir bir sentetik etiket uretilmistir.

Bu yaklasim hem ders rubrigindeki siniflandirma kosulunu saglar hem de projeye ozgunluk katar.

## Kurulum

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Calistirma

Butun analizleri, modelleri ve artefaktlari uretmek icin:

```bash
python run_pipeline.py
```

Streamlit arayuzunu acmak icin:

```bash
streamlit run app.py
```

Testleri calistirmak icin:

```bash
pytest
```

## Proje Kapsami

- Veri on isleme ve ozellik muhendisligi
- EDA gorselleri
- Cross-validation ile cok sinifli ve ikili siniflandirma
- Random Forest, Gradient Boosting ve Logistic Regression karsilastirmasi
- Accuracy, Precision, Recall, F1 ve ROC-AUC metrikleri
- Confusion matrix ve ROC egri cizimleri
- SHAP ve LIME ile aciklanabilir yapay zeka
- K-Means kumeleme analizi
- Apriori birliktelik analizi
- Streamlit ile web arayuzu
- `pytest` ile test edilebilirlik

## Uretilen Artefaktlar

- `artifacts/processed_dataset.csv`
- `artifacts/models/`
- `artifacts/metrics/`
- `artifacts/plots/`
- `artifacts/reports/project_summary.md`
