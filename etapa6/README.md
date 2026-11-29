# Etapa 6: Despliegue

Archivos para lanzar el tablero en un contenedor Docker en AWS EC2.

## Archivos
- `Dockerfile`: instrucciones para armar el contenedor.
- `requirements.txt`: librerías que necesita el tablero.
- `app.py`, `assets/estilo.css`, modelos y datos: los mismos de la etapa 5.

## Cómo lanzarlo en la máquina de AWS
```
git clone https://github.com/mserna004/P2---Anal-tica-de-Airbnb.git
cd P2---Anal-tica-de-Airbnb/etapa6
sudo docker build -t tablero .
sudo docker run -d --restart always -p 8050:8050 tablero
```
Luego abrir en el navegador: http://IP-PUBLICA:8050
