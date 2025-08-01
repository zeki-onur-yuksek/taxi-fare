Merhaba,

Taksi ücretlendirmesi üzerine gerçekleştirdiğim bu projede, fiyat tahmini (price forecasting) amacıyla LightGBM algoritmasını kullandım. Çalışmaya başlamadan önce veri setini detaylı biçimde analiz ettim. Özellikle regresyon modeline geçmeden önce korelasyon analizleri yaparak, ücretlendirmeyi en çok etkileyen değişkenleri belirledim. Bu, modelin daha anlamlı ve açıklayıcı bir şekilde öğrenmesini sağladı.

Modeli optimize etmek amacıyla hiperparametre seçimini Bayesian Optimization yöntemi ile gerçekleştirdim. İlk model çıktıları aşağıdaki gibiydi:

MAE: 8.33

RMSE: 44.63

R²: 0.734

Daha yüksek doğruluk elde etmek için, son zamanlarda sıkça kullandığım anomaly detection yöntemlerinden faydalandım. İlk olarak DBSCAN algoritmasını denedim; ancak veri boyutunun büyük olması nedeniyle bellek (memory) hataları ile karşılaştım. Bunun üzerine, daha verimli ve büyük veri setleriyle uyumlu çalışan Histogram-Based Outlier Score (HBOS) algoritmasını tercih ettim. Anomali olarak işaretlenen örnekleri veri setinden çıkardıktan sonra modeli yeniden eğittim. Sonuçlar kayda değer biçimde iyileşti:

MAE: 5.64

RMSE: 19.28

R²: 0.911

Kullanılan Model Parametreleri:
Max Depth: 14

Num Leaves: 49

n_estimators: 252

Learning Rate: 0.027

Bu yapılandırma, modelin yüksek öğrenme kapasitesine sahip olmasını sağlarken, overfitting riskini de sınırlı tutmuştur. Özellikle düşük learning rate değeri sayesinde, model daha dengeli ve istikrarlı bir şekilde öğrenmiştir.

İlerleyen süreçte, daha güçlü bir donanım veya bulut ortamında DBSCAN + Silhouette Score ile daha hassas bir anomali tespiti gerçekleştirilebilir. Buna ek olarak, projenin literatür araştırması kapsamında son 3 yılda taksi sistemleri için geliştirilen dinamik fiyatlandırma ve tahmin modellerini inceledim. Bu çalışmaların sonuçları, projenin hem kapsamını genişletmek hem de yeni modüller geliştirmek adına birer yol haritası olabilir.

Projeye dair görüş ve önerilerinizi paylaşırsanız çok memnun olurum.

Saygılarımla,