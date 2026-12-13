# Default image: CUDA. See docker/Dockerfile.rocm for AMD.
FROM pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime
WORKDIR /app
COPY . .
RUN pip install --no-cache-dir -e ".[model,serve]"
EXPOSE 8000
ENTRYPOINT ["int4kit"]
