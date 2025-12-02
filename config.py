import os

# MongoDB Configuration
# Using local MongoDB instance
MONGO_URI = "mongodb://localhost:27017/blueprint_designer"

# Override with environment variable if set
MONGO_URI = os.getenv('MONGO_URI', MONGO_URI)
