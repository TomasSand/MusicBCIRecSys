#!/bin/bash

# This script generates a self-signed SSL certificate for local development.

# Create a directory for the certificates if it doesn't exist
mkdir -p certs

# Generate a self-signed certificate and private key
# The -subj argument provides the necessary information without interactive prompts.
openssl req -x509 -newkey rsa:4096 -nodes \
  -out certs/cert.pem \
  -keyout certs/key.pem \
  -days 365 \
  -subj "/C=US/ST=California/L=Mountain View/O=MusicBCIRecSys/OU=Dev/CN=localhost"

echo "Certificates generated in the 'certs/' directory."
echo "  - Private key: certs/key.pem"
echo "  - Certificate: certs/cert.pem"

echo "You can now run the server with HTTPS enabled."
