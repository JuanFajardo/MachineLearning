import warnings
warnings.simplefilter('ignore')

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
import joblib

import nltk
from nltk.corpus import stopwords
nltk.download('stopwords')
spanish_stopwords = stopwords.words('spanish')

# Cargar datos
data = pd.read_csv("spanish.csv")

# Eliminar duplicados
data.drop_duplicates(inplace=True)

# Reemplazar categorias
data['tipo'] = data['tipo'].replace(['ham', 'spam'], ['No Spam', 'Spam'])
    
# Variables
mess = data['mensaje']
cat = data['tipo']

# Dividir datos en entrenamiento y prueba
mess_train, mess_test, cat_train, cat_test = train_test_split(mess, cat, test_size=0.2, random_state=42)

# Vectorizacion
#cv = CountVectorizer(stop_words='english')
cv = CountVectorizer(stop_words=spanish_stopwords)
features = cv.fit_transform(mess_train)

# Entrenar modelo
model = MultinomialNB()
model.fit(features, cat_train)

# Transformar mensajes de prueba
features_test = cv.transform(mess_test)

# Guardar modelo y vectorizador
joblib.dump(model, "modelo_spam.pkl")
joblib.dump(cv, "vectorizador.pkl")

print("✅ Modelo entrenado y guardado")