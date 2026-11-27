FROM node:20-alpine AS build
WORKDIR /web
COPY package*.json ./
RUN npm ci || npm install
COPY . .
ARG API_URL=http://api:8000
ENV API_URL=$API_URL
RUN npm run build

FROM node:20-alpine
WORKDIR /web
COPY --from=build /web ./
ENV NODE_ENV=production
EXPOSE 3000
CMD ["npm", "start"]
