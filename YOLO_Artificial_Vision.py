from ultralytics import YOLO
import cv2
 
# Cargar el modelo
model = YOLO('U1-T1\\Final\\train2\\weights\\best.pt')
 
# Cargar una fuente de video (cámara web en este caso)
cap = cv2.VideoCapture(0)
 
while True:
    # Leer un frame del video
    ret, frame = cap.read()
 
    if not ret:
        break
 
    # Realizar la detección en el frame
    results = model.predict(frame)
 
    # Mostrar los resultados directamente en la ventana de video
    annotated_frame = results[0].plot()  # Dibuja los resultados sobre el frame original
 
    # Mostrar el frame en una ventana
    cv2.imshow("Video", annotated_frame)  # "Video" es el nombre de la ventana
 
    # Salir si se presiona la tecla 'q'
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break
 
# Liberar el video y cerrar ventanas
cap.release()
cv2.destroyAllWindows()