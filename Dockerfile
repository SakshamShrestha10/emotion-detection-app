# Use a base Python image
FROM emotion-detection-base:latest

# Set working directory
WORKDIR /app

# Copy the app source code
COPY . .

# Download necessary NLTK data
RUN python -m nltk.downloader punkt wordnet stopwords omw-1.4

# Expose the port Flask runs on
EXPOSE 5000

# Set environment variables for Flask
ENV FLASK_APP=app.py
ENV FLASK_RUN_HOST=0.0.0.0

# Run the app
CMD ["flask", "run"]
