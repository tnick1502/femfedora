FROM node:22-alpine
WORKDIR /app
COPY --chown=node:node *.cjs ./
COPY --chown=node:node server server
COPY --chown=node:node public public
USER node
CMD ["node", "gateway.cjs"]
