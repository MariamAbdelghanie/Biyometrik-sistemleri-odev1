import numpy as np
import matplotlib.pyplot as plt
from scipy.spatial.distance import cdist

# 1. VERİ YÜKLEME VE ÖN İŞLEME
# Features.npz dosyasını yüklüyoruz [cite: 30]
data = np.load('Features.npz')
features = data['Features']  # Boyut: (10, 110, 6) 

# Ödev kuralı: Sadece ilk 100 kişinin verilerini kullan [cite: 36, 37]
features = features[:, :100, :] 

# 2. NORMALİZASYON [0, 1] [cite: 38]
f_min = features.min()
f_max = features.max()
features_norm = (features - f_min) / (f_max - f_min)

# 3. SKOR HESAPLAMA FONKSİYONU
# Formül: 1 / (1 + Öklid Mesafesi) [cite: 39]
def calculate_score(v1, v2):
    dist = np.linalg.norm(v1 - v2)
    return 1 / (1 + dist)

genuine_scores = []
imposter_scores = []

# 4. GERÇEK VE SAHTECİ SKORLARIN ELDE EDİLMESİ [cite: 41, 42]
for i in range(100):
    person_data = features_norm[:, i, :]
    
    # Gerçek Skorlar (Aynı kişinin farklı zamanlardaki verileri)
    for t1 in range(10):
        for t2 in range(t1 + 1, 10):
            s = calculate_score(person_data[t1], person_data[t2])
            genuine_scores.append(s)
            
    # Sahteci Skorlar (Farklı kişilerin karşılaştırılması)
    for j in range(i + 1, 100):
        other_person_data = features_norm[:, j, :]
        # Basitlik için her iki kişinin ilk örneklerini karşılaştırıyoruz
        s = calculate_score(person_data[0], other_person_data[0])
        imposter_scores.append(s)

genuine_scores = np.array(genuine_scores)
imposter_scores = np.array(imposter_scores)

# 5. FAR, FRR VE EER HESAPLAMALARI [cite: 44, 45, 46]
thresholds = np.linspace(0, 1, 1000)
far_list = []
frr_list = []

for t in thresholds:
    far = np.sum(imposter_scores >= t) / len(imposter_scores)
    frr = np.sum(genuine_scores < t) / len(genuine_scores)
    far_list.append(far)
    frr_list.append(frr)

far_list = np.array(far_list)
frr_list = np.array(frr_list)

# EER Noktasını bulma (FAR ve FRR'nin eşit olduğu yer)
idx = np.nanargmin(np.abs(far_list - frr_list))
eer = (far_list[idx] + frr_list[idx]) / 2
eer_threshold = thresholds[idx]

print(f"Equal Error Rate (EER): {eer}")

# 6. GÖRSELLEŞTİRME (GRAFİKLER)

# Grafik 1: Gerçek ve Sahteci Skor Dağılımı [cite: 43]
plt.figure(figsize=(10, 5))
plt.hist(genuine_scores, bins=50, alpha=0.5, label='Gerçek (Genuine)', color='blue', density=True)
plt.hist(imposter_scores, bins=50, alpha=0.5, label='Sahteci (Imposter)', color='red', density=True)
plt.title('Skor Dağılımları')
plt.xlabel('Skor')
plt.ylabel('Frekans')
plt.legend()
plt.show()

# Grafik 2: FAR-FRR Değişimi ve EER Noktası [cite: 47]
plt.figure(figsize=(10, 5))
plt.plot(thresholds, far_list, label='FAR', color='red')
plt.plot(thresholds, frr_list, label='FRR', color='blue')
plt.axvline(eer_threshold, color='green', linestyle='--', label=f'EER: {eer:.4f}')
plt.title('FAR, FRR ve EER')
plt.xlabel('Eşik Değeri')
plt.ylabel('Hata Oranı')
plt.legend()
plt.show()

# Grafik 3: FAR vs FRR (DET Eğrisi) [cite: 48]
plt.figure(figsize=(8, 8))
plt.plot(far_list, frr_list, color='darkorange', lw=2)
plt.title('FAR vs FRR Değişimi')
plt.xlabel('FAR')
plt.ylabel('FRR')
plt.grid(True)
plt.show()




