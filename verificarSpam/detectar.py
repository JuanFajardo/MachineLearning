import joblib

model = joblib.load("modelo_spam.pkl")
cv = joblib.load("vectorizador.pkl")

mensaje = input("Escriba el correo: ")

mensaje_vector = cv.transform([mensaje])
resultado = model.predict(mensaje_vector)

print("\nEl correo es:", resultado[0])
