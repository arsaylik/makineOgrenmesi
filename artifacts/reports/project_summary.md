# Makine Ogrenmesi Final Projesi Ozeti

## Problem Tanimi
Bu proje, fosil olcumlerinden iki farkli hedefi tahmin eder:
- `age_group`: sayisal yas bilgisinin uc sinifa ayrilmis hali
- `gender`: veri setinde bulunmadigi icin tekrar uretilebilir sentetik etiket

## Veri On Isleme
- Sayisal degiskenler median ile doldurulup StandardScaler ile olceklendirildi.
- Kategorik degiskenler en sik gozlem ile doldurulup One-Hot Encoding ile sayisallastirildi.
- Age degiskeni qcut ile uc dengeli sinifa ayrildi: Genc, Orta, Yasli.
- Size/weight ratio, decay-depth interaction, isotope balance ve rock density signal turetilmis ozellikler olarak eklendi.
- Gender etiketi veri setinde olmadigi icin sabit tohumlu, tekrar uretilebilir bir sentetik skor fonksiyonuyla uretildi.

## EDA Bulgulari
- Veri seti gozlem sayisi: 1100
- Ozellik sayisi: 19
- Age gruplari: {'Yasli': 367, 'Genc': 367, 'Orta': 366}
- Gender dagilimi: {'Female': 550, 'Male': 550}

## Cross Validation ve Ana Sonuclar
- Age group test metrikleri: {'accuracy': 0.9636, 'precision': 0.9636, 'recall': 0.9637, 'f1': 0.9635, 'roc_auc': 0.9959}
- Age group cross-validation: {'accuracy': {'mean': 0.9455, 'std': 0.0152}, 'precision': {'mean': 0.9466, 'std': 0.0148}, 'recall': {'mean': 0.9454, 'std': 0.0153}, 'f1': {'mean': 0.9454, 'std': 0.0153}, 'roc_auc': {'mean': 0.9946, 'std': 0.0018}}
- Gender test metrikleri: {'accuracy': 0.9318, 'precision': 0.9439, 'recall': 0.9182, 'f1': 0.9309, 'roc_auc': 0.9787}
- Gender cross-validation: {'accuracy': {'mean': 0.9236, 'std': 0.0156}, 'precision': {'mean': 0.9253, 'std': 0.0095}, 'recall': {'mean': 0.9218, 'std': 0.0318}, 'f1': {'mean': 0.9232, 'std': 0.0168}, 'roc_auc': {'mean': 0.9815, 'std': 0.0041}}

## Model Karsilastirmasi
- Age group benchmark: [{'model': 'LogisticRegression', 'test_accuracy': 0.9636, 'test_precision': 0.9636, 'test_recall': 0.9637, 'test_f1': 0.9635, 'test_roc_auc': 0.9959, 'cv_accuracy_mean': 0.9455, 'cv_f1_mean': 0.9454, 'cv_roc_auc_mean': 0.9946}, {'model': 'GradientBoosting', 'test_accuracy': 0.8909, 'test_precision': 0.8964, 'test_recall': 0.891, 'test_f1': 0.8922, 'test_roc_auc': 0.9701, 'cv_accuracy_mean': 0.8927, 'cv_f1_mean': 0.8931, 'cv_roc_auc_mean': 0.9756}, {'model': 'RandomForest', 'test_accuracy': 0.8727, 'test_precision': 0.8764, 'test_recall': 0.8727, 'test_f1': 0.8734, 'test_roc_auc': 0.9668, 'cv_accuracy_mean': 0.8664, 'cv_f1_mean': 0.8655, 'cv_roc_auc_mean': 0.9652}]
- Gender benchmark: [{'model': 'LogisticRegression', 'test_accuracy': 0.9318, 'test_precision': 0.9439, 'test_recall': 0.9182, 'test_f1': 0.9309, 'test_roc_auc': 0.9787, 'cv_accuracy_mean': 0.9236, 'cv_f1_mean': 0.9232, 'cv_roc_auc_mean': 0.9815}, {'model': 'GradientBoosting', 'test_accuracy': 0.8909, 'test_precision': 0.8839, 'test_recall': 0.9, 'test_f1': 0.8919, 'test_roc_auc': 0.9681, 'cv_accuracy_mean': 0.9082, 'cv_f1_mean': 0.9079, 'cv_roc_auc_mean': 0.972}, {'model': 'RandomForest', 'test_accuracy': 0.8682, 'test_precision': 0.8584, 'test_recall': 0.8818, 'test_f1': 0.87, 'test_roc_auc': 0.9625, 'cv_accuracy_mean': 0.9018, 'cv_f1_mean': 0.9016, 'cv_roc_auc_mean': 0.9709}]
- Logistic Regression binary problemde sigmoid, cok sinifli problemde softmax mantigini temsil eder.
- Random Forest ve Gradient Boosting, dogrusal olmayan iliskileri daha guclu yakalayabilen alternatiflerdir.

## Metrik Yorumlari
- Accuracy genel dogrulugu gosterir ancak dengesiz siniflarda tek basina yeterli degildir.
- Precision, modelin pozitif tahminlerinde ne kadar guvenilir oldugunu anlatir.
- Recall, gercek pozitiflerin ne kadarinin yakalandigini gosterir.
- F1 skoru precision ve recall dengesini toplu olarak yorumlamayi saglar.
- ROC egri ve AUC, siniflarin ayristirilabilirligini karar esiginden bagimsiz olarak gosterdigi icin ozellikle onemlidir.

## Aciklanabilir Yapay Zeka
- SHAP genel model davranisini aciklar; tum veri uzerindeki ozellik etkilerini toplar.
- LIME yerel aciklama uretir; tek bir tahminin neden o sekilde ciktigini gosterir.
- En etkili SHAP ozellikleri: [{'feature': 'numeric__fossil_size', 'mean_abs_shap': 3.6301}, {'feature': 'numeric__fossil_weight', 'mean_abs_shap': 3.2686}, {'feature': 'numeric__stratigraphic_layer_depth', 'mean_abs_shap': 0.8615}, {'feature': 'numeric__isotope_balance', 'mean_abs_shap': 0.4204}, {'feature': 'numeric__radioactive_decay_series', 'mean_abs_shap': 0.4011}, {'feature': 'numeric__decay_depth_interaction', 'mean_abs_shap': 0.355}, {'feature': 'numeric__isotopic_composition', 'mean_abs_shap': 0.3158}, {'feature': 'numeric__uranium_lead_ratio', 'mean_abs_shap': 0.3139}, {'feature': 'categorical__inclusion_of_other_fossils_True', 'mean_abs_shap': 0.195}, {'feature': 'numeric__rock_density_signal', 'mean_abs_shap': 0.1848}]
- LIME ornek aciklamasi: [{'feature': 'numeric__fossil_size <= -0.81', 'weight': 0.4664}, {'feature': '-0.92 < numeric__fossil_weight <= -0.09', 'weight': 0.1824}, {'feature': 'categorical__geological_period_Permian > 0.00', 'weight': 0.0548}, {'feature': '-0.80 < numeric__decay_depth_interaction <= -0.14', 'weight': 0.0452}, {'feature': '-0.74 < numeric__stratigraphic_layer_depth <= -0.14', 'weight': 0.0448}, {'feature': 'categorical__inclusion_of_other_fossils_True <= 0.00', 'weight': 0.0346}, {'feature': 'numeric__uranium_lead_ratio <= -0.75', 'weight': 0.0333}, {'feature': 'categorical__stratigraphic_position_Top <= 0.00', 'weight': 0.0276}, {'feature': 'categorical__geological_period_Carboniferous <= 0.00', 'weight': -0.0247}, {'feature': 'numeric__isotope_balance > 0.60', 'weight': -0.0781}]

## Yardimci Analizler
- Regresyon ozeti: {'selected_model': 'LinearRegression', 'benchmark': [{'model': 'LinearRegression', 'test_rmse': 1869.3469, 'test_mae': 1456.5114, 'test_r2': 0.9849, 'cv_rmse_mean': 1906.5488, 'cv_mae_mean': 1470.9612, 'cv_r2_mean': 0.9848}, {'model': 'GradientBoostingRegressor', 'test_rmse': 2090.3675, 'test_mae': 1623.3863, 'test_r2': 0.9811, 'cv_rmse_mean': 2395.6591, 'cv_mae_mean': 1785.1985, 'cv_r2_mean': 0.9764}], 'comparison_plot': '/Users/arsaylik/Desktop/siber/fossil_ml_project/artifacts/analysis/regression_model_comparison.png', 'scatter_plot': '/Users/arsaylik/Desktop/siber/fossil_ml_project/artifacts/analysis/regression_actual_vs_predicted.png'}
- Kumeleme ozeti: {'best_k': 2, 'best_silhouette_score': 0.1371, 'silhouette_scores': [{'k': 2, 'silhouette_score': 0.1371}, {'k': 3, 'silhouette_score': 0.1268}, {'k': 4, 'silhouette_score': 0.1009}, {'k': 5, 'silhouette_score': 0.0876}, {'k': 6, 'silhouette_score': 0.0909}], 'cluster_counts': {'0': 484, '1': 616}, 'silhouette_plot': '/Users/arsaylik/Desktop/siber/fossil_ml_project/artifacts/analysis/clustering_silhouette.png', 'cluster_plot': '/Users/arsaylik/Desktop/siber/fossil_ml_project/artifacts/analysis/clustering_projection.png'}
- Apriori ozeti: {'rule_count': 190, 'top_rules': [{'antecedents': 'inclusion_of_other_fossils=True, size_bin=Large', 'consequents': 'gender=Male, paleomagnetic_data=Normal polarity', 'support': 0.1418, 'confidence': 0.6667, 'lift': 1.7713}, {'antecedents': 'gender=Female, stratigraphic_position=Bottom', 'consequents': 'size_bin=Small', 'support': 0.16, 'confidence': 0.5847, 'lift': 1.7526}, {'antecedents': 'inclusion_of_other_fossils=True, size_bin=Large', 'consequents': 'gender=Male', 'support': 0.1864, 'confidence': 0.8761, 'lift': 1.7521}, {'antecedents': 'inclusion_of_other_fossils=True, size_bin=Small', 'consequents': 'gender=Female, paleomagnetic_data=Normal polarity', 'support': 0.1345, 'confidence': 0.6435, 'lift': 1.7349}, {'antecedents': 'inclusion_of_other_fossils=True, paleomagnetic_data=Normal polarity, size_bin=Large', 'consequents': 'gender=Male', 'support': 0.1418, 'confidence': 0.8667, 'lift': 1.7333}, {'antecedents': 'gender=Female, inclusion_of_other_fossils=True, paleomagnetic_data=Normal polarity', 'consequents': 'size_bin=Small', 'support': 0.1345, 'confidence': 0.567, 'lift': 1.6996}, {'antecedents': 'size_bin=Large', 'consequents': 'gender=Male', 'support': 0.2827, 'confidence': 0.8497, 'lift': 1.6995}, {'antecedents': 'gender=Male', 'consequents': 'size_bin=Large', 'support': 0.2827, 'confidence': 0.5655, 'lift': 1.6995}, {'antecedents': 'inclusion_of_other_fossils=True, paleomagnetic_data=Normal polarity, size_bin=Small', 'consequents': 'gender=Female', 'support': 0.1345, 'confidence': 0.8457, 'lift': 1.6914}, {'antecedents': 'paleomagnetic_data=Normal polarity, size_bin=Large', 'consequents': 'gender=Male', 'support': 0.2109, 'confidence': 0.8436, 'lift': 1.6873}], 'csv_path': '/Users/arsaylik/Desktop/siber/fossil_ml_project/artifacts/analysis/apriori_top_rules.csv', 'plot_path': '/Users/arsaylik/Desktop/siber/fossil_ml_project/artifacts/analysis/apriori_top_rules.png'}
- Apriori birliktelik analizi icin, K-Means ise gozetimsiz desen kesfi icin kullanilmistir.

## Regresyonun Rolü
- Regresyon, sayisal age tahmini icin yardimci bir analiz olarak eklendi.
- Bu teslimin merkezi hedefi yine siniflandirmadir; rubrikte cross-validation ile ikili veya coklu siniflandirma acikca istenmektedir.
- Bu nedenle regresyon ana model yerine karsilastirma ve yorumlama amacli sunuldu.