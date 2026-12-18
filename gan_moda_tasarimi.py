# -*- coding: utf-8 -*-
# GAN ile Fashion-MNIST ürün görseli üretimi.

# %% 1. Kütüphaneler ve veri seti
import tensorflow as tf
from tensorflow.keras import layers
import matplotlib.pyplot as plt

tf.keras.utils.set_random_seed(42)
EPOCH = 30
BATCH_SIZE = 256

(resimler, _), (_, _) = tf.keras.datasets.fashion_mnist.load_data()
resimler = resimler.reshape(-1, 28, 28, 1).astype("float32")
resimler = (resimler - 127.5) / 127.5
veri = tf.data.Dataset.from_tensor_slices(resimler)
veri = veri.shuffle(60000).batch(BATCH_SIZE).prefetch(tf.data.AUTOTUNE)

# %% 2. Generator: Görsel üreten model
generator = tf.keras.Sequential([
    tf.keras.Input(shape=(100,)),
    layers.Dense(128),
    layers.LeakyReLU(negative_slope=0.2),
    layers.Dense(256),
    layers.LeakyReLU(negative_slope=0.2),
    layers.Dense(28 * 28, activation="tanh"),
    layers.Reshape((28, 28, 1))
])

# %% 3. Discriminator: Gerçek ve üretilmiş görseli ayıran model
discriminator = tf.keras.Sequential([
    tf.keras.Input(shape=(28, 28, 1)),
    layers.Flatten(),
    layers.Dense(256),
    layers.LeakyReLU(negative_slope=0.2),
    layers.Dropout(0.3),
    layers.Dense(128),
    layers.LeakyReLU(negative_slope=0.2),
    layers.Dense(1)
])

# %% 4. Kayıp fonksiyonu ve optimizer
kayip = tf.keras.losses.BinaryCrossentropy(from_logits=True)
g_optimizer = tf.keras.optimizers.Adam(0.0002, beta_1=0.5)
d_optimizer = tf.keras.optimizers.Adam(0.0002, beta_1=0.5)

# %% 5. Bir eğitim adımı
@tf.function
def egitim_adimi(gercek_resimler):
    gurultu = tf.random.normal([tf.shape(gercek_resimler)[0], 100])

    with tf.GradientTape() as g_tape, tf.GradientTape() as d_tape:
        sahte_resimler = generator(gurultu, training=True)
        gercek_sonuc = discriminator(gercek_resimler, training=True)
        sahte_sonuc = discriminator(sahte_resimler, training=True)
        g_kayip = kayip(tf.ones_like(sahte_sonuc), sahte_sonuc)
        d_kayip = kayip(tf.ones_like(gercek_sonuc), gercek_sonuc)
        d_kayip += kayip(tf.zeros_like(sahte_sonuc), sahte_sonuc)

    g_degiskenler = generator.trainable_variables
    d_degiskenler = discriminator.trainable_variables
    g_gradyanlar = g_tape.gradient(g_kayip, g_degiskenler)
    d_gradyanlar = d_tape.gradient(d_kayip, d_degiskenler)
    g_optimizer.apply_gradients(zip(g_gradyanlar, g_degiskenler))
    d_optimizer.apply_gradients(zip(d_gradyanlar, d_degiskenler))
    return g_kayip, d_kayip

# %% 6. Üretilen görselleri göster
def urunleri_goster(model, gurultu, dosya_adi):
    urunler = model(gurultu, training=False)
    fig, eksenler = plt.subplots(4, 4, figsize=(5, 5))
    for i, eksen in enumerate(eksenler.flat):
        eksen.imshow((urunler[i, :, :, 0] + 1) / 2,
                     cmap="gray", vmin=0, vmax=1)
        eksen.axis("off")
    fig.tight_layout()
    fig.savefig(dosya_adi, dpi=150)
    plt.show()
    plt.close(fig)

# %% 7. Modelleri eğit ve kaydet
sabit_gurultu = tf.random.normal([16, 100])

for epoch in range(1, EPOCH + 1):
    g_toplam, d_toplam, ornek_sayisi = 0.0, 0.0, 0
    for gercek_resimler in veri:
        g_kayip, d_kayip = egitim_adimi(gercek_resimler)
        adet = int(tf.shape(gercek_resimler)[0])
        g_toplam += float(g_kayip) * adet
        d_toplam += float(d_kayip) * adet
        ornek_sayisi += adet
    print(f"Epoch {epoch}/{EPOCH} | G kaybı: {g_toplam / ornek_sayisi:.3f}"
          f" | D kaybı: {d_toplam / ornek_sayisi:.3f}")

    if epoch == 1 or epoch % 5 == 0 or epoch == EPOCH:
        urunleri_goster(generator, sabit_gurultu, f"gan_epoch_{epoch:03d}.png")

generator.save("moda_generator.keras")
discriminator.save("moda_discriminator.keras")

# %% 8. Kaydedilen modelle yeni örnekler üret
yuklenen_model = tf.keras.models.load_model("moda_generator.keras", compile=False)
yeni_gurultu = tf.random.normal([16, 100])
urunleri_goster(yuklenen_model, yeni_gurultu, "yeni_moda_ornekleri.png")
