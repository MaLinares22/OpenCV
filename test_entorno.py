import cv2

print(f"Versión de OpenCV: {cv2.__version__}")

# Verificar el modulo ArUco
diccionario = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
print("Módulo ArUco cargado correctamente:", diccionario is not None)

# Probar el uso de la camara web
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Error: No se pudo abrir la camara. Prueba cambiar el 0 por 1.")
else:
    print("Camara activa. Presiona la tecla 'q' en la ventana de video para salir.")
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        cv2.imshow("Prueba OpenCV", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

cap.release()
cv2.destroyAllWindows()