# Literatür taraması: Futbol maç sonucu tahmini ve yapay sinir ağları

Bu dosya, dönem projesinin yöntemsel dayanağını oluşturan seçilmiş akademik çalışmaları listeler. Makalelerin tam metinleri açık erişimli yayıncı sayfalarından indirilebilir; yayıncı lisans koşulları korunmalıdır.

## 1. Rodrigues ve Pinto (2022)

**Rodrigues, F. ve Pinto, Â. (2022).** Prediction of football match results with Machine Learning. *Procedia Computer Science, 204*, 463–470. https://doi.org/10.1016/j.procs.2022.08.057

Çalışma, geçmiş maç istatistikleri ve iki takımın oyuncu özelliklerini kullanarak futbol karşılaşmalarının sonuçlarını sınıflandırmayı inceler. Birden fazla makine öğrenmesi yöntemi karşılaştırılır. Bu çalışma, maç öncesi takım formu ve oyuncu geçmişi gibi göstergelerin ortak bir tahmin probleminde kullanılabileceğini göstermesi bakımından bu projeye yakındır.

Açık erişim: https://www.sciencedirect.com/science/article/pii/S1877050922007955

## 2. Berrar, Lopes ve Dubitzky (2024)

**Berrar, D., Lopes, P. ve Dubitzky, W. (2024).** A data- and knowledge-driven framework for developing machine learning models to predict soccer match outcomes. *Machine Learning, 113*, 8165–8204. https://doi.org/10.1007/s10994-024-06625-9

Makale, 2023 Soccer Prediction Challenge kapsamında 736 gelecek maç için skor ve üç sınıflı sonuç olasılığı tahminini ele alır. K-en yakın komşu, yapay sinir ağları, Naive Bayes ve ordinal forest türü yöntemler incelenir. Yazarlar, model karmaşıklığının tek başına başarı getirmediğini; spor alanına özgü bilginin ve rakip takımların zaman içindeki bağımlı performanslarının doğru temsil edilmesinin önemli olduğunu vurgular.

Bu projenin son beş maç formu, Elo güç farkı ve zaman sıralı test yaklaşımı, bu metodolojik çerçeveyle ilişkilidir.

Açık erişim: https://link.springer.com/article/10.1007/s10994-024-06625-9

## 3. Luo, Quan ve Cao (2025)

**Luo, Y., Quan, T. ve Cao, Y. (2025).** Predicting football match outcomes: a multilayer perceptron neural network model based on technical statistics indicators of the FIFA world Cup. *Frontiers in Sports and Active Living, 7*, 1705198. https://doi.org/10.3389/fspor.2025.1705198

Çalışma, FIFA Dünya Kupası maçlarının teknik istatistik göstergelerinden hareketle üç sınıflı sonuç tahmini için MLP kullanır. Girdi değişkeni seçimi için PCA ve 24-4-3 MLP mimarisi raporlanmıştır. Genel doğruluk %86,7 olarak verilmesine karşın beraberlik sınıfındaki başarının galibiyet/mağlubiyet sınıflarına göre belirgin biçimde düşük olduğu belirtilir.

Bu bulgu, Premier Lig projemizdeki beraberlik sınıfı zayıflığının yalnızca bizim modelimize özgü olmayabileceğini düşündürür. Bununla birlikte turnuva, örneklem, girdi türü ve veri ayrımı farklı olduğundan iki çalışmanın doğruluk oranları doğrudan karşılaştırılamaz.

Açık erişim: https://www.frontiersin.org/journals/sports-and-active-living/articles/10.3389/fspor.2025.1705198/full

## 4. Horvat ve Job (2020)

**Horvat, T. ve Job, J. (2020).** The use of machine learning in sport outcome prediction: A review. *WIREs Data Mining and Knowledge Discovery, 10*(5), e1380. https://doi.org/10.1002/widm.1380

Bu derleme, spor karşılaşması sonuçlarını tahmin etmede makine öğrenmesinin kullanımını genel çerçevede ele alır. Projenin spor analitiği bağlamını ve model performansının uygun veri/ölçüt seçimiyle değerlendirilmesi gereğini destekleyen genel bir kaynaktır.

Yayıncı sayfası: https://wires.onlinelibrary.wiley.com/doi/10.1002/widm.1380

## Literatürden çıkarılan yöntemsel sonuçlar

1. Futbol maç sonucu tahmini, ev sahibi galibiyeti, beraberlik ve deplasman galibiyeti biçiminde üç sınıflı bir problemdir.
2. Geçmiş maç formu ve takım/oyuncu göstergeleri, maç öncesi tahmin girdileri olarak kullanılabilir; ancak maç başladıktan sonra bilinen istatistikler özelliklere sızdırılmamalıdır.
3. Beraberlik sınıfı birçok çalışmada zor ayrıştırılan bir sınıftır. Bu nedenle yalnızca genel doğruluk raporlamak yeterli değildir.
4. Model, zaman sıralı test ve basit referans yöntemlerle karşılaştırılmalıdır. Tek bir test sezonu, başka sezonlarda aynı başarının elde edileceğini kanıtlamaz.
5. Bu çalışma MLP tabanlı tek bir üç sınıflı tahmin uygulamasına odaklanır. Diğer yayınlardaki farklı ağlar ve yarışma sonuçları, doğrudan performans iddiası değil, yöntemsel bağlam ve gelecek karşılaştırma önerisi olarak kullanılır.
