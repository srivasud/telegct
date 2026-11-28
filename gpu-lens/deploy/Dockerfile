# Server image (collector / API). The node agent normally runs on the GPU host
# itself (pip install gpu-lens[amd]) or in a ROCm base image - see roadmap P1-OPS-04.
FROM python:3.12-slim
WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir ".[viewer,s3]"
ENV GPULENS_HOTDB=sqlite:////data/hot.db
VOLUME ["/data"]
EXPOSE 8686 8687
ENTRYPOINT ["gpulens"]
CMD ["serve"]
