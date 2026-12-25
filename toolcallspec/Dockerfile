FROM python:3.11-slim AS python-build
RUN python -m pip install --no-cache-dir pytest==8.3.5 packaging==25.0

FROM node:20-alpine AS node-build
RUN npm install --prefix /opt/toolcallspec-node --no-audit --no-fund typescript@5.8.3 esbuild@0.25.5

FROM mcr.microsoft.com/playwright/python:v1.53.0-noble AS browser-playwright
RUN python -m pip install --no-cache-dir playwright==1.53.0
