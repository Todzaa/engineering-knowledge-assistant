# /frontend/Dockerfile
FROM node:20-alpine

WORKDIR /app

# Kopiujemy definicje paczek i instalujemy je
COPY package*.json ./
RUN npm install

# Kopiujemy resztę kodu frontendu
COPY . .

EXPOSE 5173

# Uruchamiamy serwer developerski Vite
# Flaga --host jest kluczowa, by Docker wypuścił port na zewnątrz kontenera
CMD ["npm", "run", "dev", "--", "--host"]
