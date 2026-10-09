FROM node:24.19-alpine AS build
RUN npm install --global npm@12.0.2
WORKDIR /ui
COPY src/ui/package.json src/ui/package-lock.json src/ui/.npmrc ./
RUN npm ci
COPY src/ui ./
RUN npm run build

FROM caddy:2.10-alpine
RUN cp /usr/bin/caddy /usr/local/bin/caddy
EXPOSE 8080
COPY docker/web/Caddyfile /etc/caddy/Caddyfile
COPY --from=build /ui/dist /srv/www
CMD ["/usr/local/bin/caddy", "run", "--config", "/etc/caddy/Caddyfile", "--adapter", "caddyfile"]
