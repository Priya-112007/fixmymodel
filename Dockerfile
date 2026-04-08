FROM python:3.9-slim

# Create a non-root user (Hugging Face Spaces requirement)
RUN useradd -m -u 1000 user
USER user
ENV PATH="/home/user/.local/bin:$PATH"

WORKDIR /app

# Copy requirements first for better caching
COPY --chown=user:user requirements.txt .

# Install dependencies
RUN pip install --no-cache-dir -r requirements.txt gunicorn

# Copy the rest of the application
COPY --chown=user:user . .

# Expose port (default for HF Spaces)
EXPOSE 7860

# Run the app using python app.py
CMD ["python", "app.py"]
